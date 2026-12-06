"""Compress only the selected source-view activations of the frozen native DPT."""
from collections import Counter
from dataclasses import dataclass
import weakref

import torch
from torch.autograd.function import once_differentiable
from torch.multiprocessing.reductions import StorageWeakRef
from tco_frontier_depth_vjp import TAPS, active_views, tap_list


def forecast_source(device, views=5):
    if device.type=="cuda":
        state=torch.cuda.get_rng_state(device)
    elif device.type=="cpu":
        state=torch.get_rng_state()
    else:
        raise ValueError("Unknown forecast device")
    local=torch.Generator(device=device)
    local.set_state(state)
    return int(torch.randperm(views,generator=local,device=device)[0].item())


def dense_permutation(x):
    """A dense nonoverlapping layout, including channels-last; reject holes, overlap and offsets."""
    if x.storage_offset()!=0:
        return False
    extent=1
    for stride,size in sorted((s,n) for s,n in zip(x.stride(),x.shape) if n>1):
        if stride!=extent:
            return False
        extent*=size
    return True


@dataclass
class Slice:
    value: torch.Tensor
    shape: tuple
    stride: tuple
    axis: int
    source: int


class SourceTape:
    def __init__(self, source, protected, minimum_bytes, trace, views=5):
        self.source=source
        self.views=views
        self.protected={x.untyped_storage()._cdata for x in protected}
        self.minimum=minimum_bytes
        self.trace=trace
        self.weak_storage={}
        self.copies=weakref.WeakValueDictionary()
        self.counts=Counter()
        self.layouts=Counter()

    def pack(self,x):
        axis=0 if x.ndim>=2 and x.size(0)==self.views else 1 if x.ndim>=3 and tuple(x.shape[:2])==(1,self.views) else None
        if (axis is None or not x.is_floating_point() or x.layout!=torch.strided or
                x.numel()*x.element_size()<self.minimum or not dense_permutation(x)):
            return x.detach()
        st=x.untyped_storage()
        if st._cdata in self.protected:
            self.counts["protected_saves"]+=1
            return x.detach()
        # A weak StorageImpl reference prevents recycling its identity during
        # forward without retaining its potentially large data allocation.
        ptr=st._cdata
        if ptr not in self.weak_storage:
            self.weak_storage[ptr]=StorageWeakRef(st)
            self.counts["distinct_candidate_storage_bytes"]+=st.nbytes()
        layout=(ptr,tuple(x.shape),x.stride(),x.dtype,x._version)
        saved=self.copies.get(layout)
        self.counts["packed_saves"]+=1
        if saved is None:
            value=x.select(axis,self.source).detach().clone(memory_format=torch.contiguous_format)
            saved=Slice(value,tuple(x.shape),x.stride(),axis,self.source)
            self.copies[layout]=saved
            self.counts["allocated_slice_bytes"]+=value.numel()*value.element_size()
            self.counts["unique_packed_layouts"]+=1
            if self.trace:
                self.layouts[str((tuple(x.shape),x.stride(),axis,str(x.dtype)))]+=1
        return saved

    def unpack(self,saved):
        if not isinstance(saved,Slice):
            return saved
        data=saved.value
        out=torch.empty_strided(saved.shape,saved.stride,dtype=data.dtype,device=data.device)
        out.zero_()
        out.select(saved.axis,saved.source).copy_(data)
        self.counts["native_unpacks"]+=1
        return out


class NativeSourceStorage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, native, head, source, minimum, trace, observe, start, images, *taps):
        ctx.native=native
        ctx.observe=observe
        ctx.start=start
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(images,*taps)
        ctx.device_type=images.device.type
        ctx.amp=torch.is_autocast_enabled(ctx.device_type)
        ctx.dtype=torch.get_autocast_dtype(ctx.device_type)
        ctx.amp_cache=torch.is_autocast_cache_enabled()
        internal=[t.detach().requires_grad_(n) for t,n in zip(taps,ctx.needs_input_grad[8:])]
        tape=SourceTape(source,[images,*taps,*head.parameters(),*head.buffers()],minimum,trace,images.shape[1])
        with torch.enable_grad(),torch.autograd.graph.saved_tensors_hooks(tape.pack,tape.unpack):
            outputs=native(tap_list(internal),images,start)
        ctx.internal=(internal,outputs)
        ctx.tape=tape
        return tuple(x.detach() for x in outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx,*derivatives):
        images,*taps=ctx.saved_tensors
        supported=active_views(derivatives,images)
        required=ctx.needs_input_grad[8:]
        tape=ctx.tape
        audit=dict(forecast=tape.source,actual=supported,native_views=tape.views)
        if not supported:
            audit["path"]="zero"
            result=[torch.zeros_like(t) if n else None for t,n in zip(taps,required)]
        else:
            if supported==[tape.source] and ctx.internal is not None:
                audit["path"]="compressed"
                internal,outputs=ctx.internal
            else:
                audit["path"]="dense_fallback"
                ctx.internal=None
                internal=[t.detach().requires_grad_(n) for t,n in zip(taps,required)]
                with torch.enable_grad(),torch.autocast(ctx.device_type,enabled=ctx.amp,dtype=ctx.dtype,cache_enabled=ctx.amp_cache):
                    outputs=ctx.native(tap_list(internal),images,ctx.start)
            selected=[(out,g) for out,g in zip(outputs,derivatives) if g is not None]
            values=iter(torch.autograd.grad([o for o,_ in selected],[t for t in internal if t.requires_grad],
                                            grad_outputs=[g for _,g in selected]))
            result=[next(values) if n else None for n in required]
        ctx.internal=None
        audit.update(dict(tape.counts))
        if tape.trace:
            audit["layouts"]=dict(tape.layouts)
        if ctx.observe is not None:
            ctx.observe(audit)
        return (None,)*8+tuple(result)


def install_storage_backward(head,observe=None,*,predict=None,minimum_bytes=65536,trace=False,views=5):
    if (type(head).__name__!="DPTHead" or type(head).__module__!="vggt.heads.dpt_head" or
            tuple(head.intermediate_layer_idx)!=TAPS or head.feature_only):
        raise ValueError("Expected frozen VGGT per-view depth and confidence head")
    native=head.forward
    def forward(aggregated_tokens_list,images,patch_start_idx,frames_chunk_size=8):
        taps=tuple(aggregated_tokens_list[i] for i in TAPS)
        if (not torch.is_grad_enabled() or head.training or images.requires_grad or images.shape[:2]!=(1,views)
                or frames_chunk_size!=8 or not any(t.requires_grad for t in taps) or any(p.requires_grad for p in head.parameters())):
            return native(aggregated_tokens_list,images,patch_start_idx,frames_chunk_size)
        source=forecast_source(images.device,views) if predict is None else predict(images.device)
        if type(source) is not int or not 0<=source<views:
            raise ValueError("Invalid forecasted source")
        return NativeSourceStorage.apply(native,head,source,minimum_bytes,trace,observe,patch_start_idx,images,*taps)
    head.forward=forward
