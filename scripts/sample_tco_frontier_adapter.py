"""Bounded passive Windows adapter-level sampling during an existing original TCO worker."""
import argparse
from ctypes import Structure,Union,byref,c_double,c_int32,c_longlong,c_size_t,c_uint32,c_ulonglong,c_void_p,c_wchar,c_wchar_p,cast,sizeof
from datetime import datetime,timezone
import json
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import time
from uuid import UUID

from tco_final_ln_protocol import ROOT,read,seal,sha
import tco_frontier_stage1_gpu as first
import tco_frontier_projection_stage as packed


SCOPES={"Full10":(first.PRIVATE,first.LEDGER,first.WORKER),"PackedDirect10":(packed.PRIVATE,packed.REGISTER,packed.WORKER)}
PUBLIC=first.PUBLIC/"adapter_telemetry"
PRIVATE=first.PRIVATE.parent/"adapter_telemetry"
FIELDS=("dedicated_mib","shared_mib","total_committed_mib")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Luid(Structure):
    _fields_=[("low",c_uint32),("high",c_int32)]


class Adapter(Structure):
    _fields_=[("description",c_wchar*128),("vendor",c_uint32),("device",c_uint32),("subsystem",c_uint32),("revision",c_uint32),
              ("dedicated_video",c_size_t),("dedicated_system",c_size_t),("shared_system",c_size_t),("luid",Luid),("flags",c_uint32)]


class Value(Union):
    _fields_=[("integer",c_longlong),("real",c_double)]


class Formatted(Structure):
    _fields_=[("status",c_uint32),("value",Value)]


def windows_device():
    import ctypes as c
    dll=c.WinDLL("dxgi")
    table=lambda obj,slot,ret,*args:c.WINFUNCTYPE(ret,c_void_p,*args)(cast(obj,c.POINTER(c.POINTER(c_void_p))).contents[slot])
    iid=(c.c_ubyte*16).from_buffer_copy(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    factory=c_void_p()
    if dll.CreateDXGIFactory1(byref(iid),byref(factory))!=0:
        raise RuntimeError("DXGI adapter enumeration failed")
    matches=[]
    try:
        for i in range(16):
            adapter=c_void_p()
            result=table(factory,12,c_int32,c_uint32,c.POINTER(c_void_p))(factory,i,byref(adapter))
            if result & 0xffffffff==0x887a0002:
                break
            if result:
                raise RuntimeError("Unexpected DXGI enumeration result")
            try:
                desc=Adapter()
                if table(adapter,10,c_int32,c.POINTER(Adapter))(adapter,byref(desc))!=0:
                    raise RuntimeError("DXGI adapter description unavailable")
                if desc.vendor==0x10de and desc.description=="NVIDIA GeForce RTX 3080":
                    instance=f"luid_0x{desc.luid.high & 0xffffffff:08x}_0x{desc.luid.low:08x}_phys_0"
                    matches.append((desc.description,desc.dedicated_video/2**20,instance))
            finally:
                table(adapter,2,c_uint32)(adapter)
    finally:
        table(factory,2,c_uint32)(factory)
    if len(matches)!=1:
        raise ValueError("Expected one matching dedicated NVIDIA RTX 3080 in DXGI")
    return matches[0]


class AdapterCounters:
    def __init__(self,instance):
        import ctypes as c
        self.api=c.WinDLL("pdh")
        self.query=c_void_p()
        self.handles=[]
        self.check(self.api.PdhOpenQueryW(None,0,byref(self.query)))
        try:
            for name in ("Dedicated Usage","Shared Usage","Total Committed"):
                counter=c_void_p()
                path="\\GPU Adapter Memory("+instance+")\\"+name
                self.check(self.api.PdhAddEnglishCounterW(self.query,c_wchar_p(path),0,byref(counter)))
                self.handles.append(counter)
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"Windows PDH counter error 0x{status & 0xffffffff:08x}")

    def collect(self):
        self.check(self.api.PdhCollectQueryData(self.query))
        result={}
        for key,counter in zip(FIELDS,self.handles):
            v=Formatted()
            self.check(self.api.PdhGetFormattedCounterValue(counter,0x400,None,byref(v)))
            if v.status not in (0,1) or v.value.integer<0:
                raise RuntimeError("Windows adapter counter lacks a valid sample")
            result[key]=v.value.integer/2**20
        return result

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query=c_void_p()


def nvidia(name):
    query="name,driver_version,memory.total,memory.used,memory.free,utilization.gpu"
    result=subprocess.check_output(["nvidia-smi","--query-gpu="+query,"--format=csv,noheader,nounits"],text=True,timeout=4)
    found=[[s.strip() for s in l.split(",")] for l in result.splitlines() if l.split(",")[0].strip()==name]
    if len(found)!=1:
        raise ValueError("NVIDIA-SMI and DXGI adapter matches disagree")
    _,driver,total,used,free,util=found[0]
    return driver,dict(nvidia_total_mib=int(total),nvidia_used_mib=int(used),nvidia_free_mib=int(free),nvidia_gpu_utilization_pct=int(util))


def update_seen(folder):
    path=folder/"stdout.log"
    if not path.is_file():
        return None
    content=path.read_bytes()
    log=re.findall(rb"(?m)^\s*(\d+)\s*\|",content)
    return int(log[-1]) if log else None


def current(job,private,ledger,worker):
    folders=sorted((private/"cases"/job["id"]).glob("attempt[0-9][0-9]"))
    if not folders:
        return None
    folder=folders[-1]
    if (folder/"terminal.json").exists() or (folder/"model/complete.json").exists() or not (folder/"container.json").is_file():
        return None
    s=read(folder/"start.json")
    if read(folder/"job.json")!=job or s["registration_sha256"]!=sha(ledger) or s["worker_sha256"]!=sha(worker) or s["timeout_seconds"]!=1200:
        raise ValueError("Only registered original 1200-second jobs may be sampled")
    return folder


def summary(values):
    return dict(min=min(values),median=median(values),max=max(values))


def sample(arm,room,seed,wait,period,n):
    if not 1<=n<=12 or not 3<=period<=10 or not 0<=wait<=100:
        raise ValueError("Use 1–12 observations at 3–10 seconds with a bounded discovery window")
    private,ledger,worker=SCOPES[arm]
    job,=[j for j in read(ledger)["jobs"] if j["arm"]==arm and j["room"]==room and j["seed"]==seed and j["steps"]==10 and j["phase"]=="clean"]
    start=time.monotonic()
    while True:
        f=current(job,private,ledger,worker)
        if f and update_seen(f) is not None:
            break
        if time.monotonic()-start>=wait:
            print("No active original update window before bounded wait ended")
            return
        time.sleep(2)
    device,video,instance=windows_device()
    windows=AdapterCounters(instance)
    readings=[]
    clock0=time.monotonic()
    driver=None
    try:
        for i in range(n):
            if i:
                time.sleep(max(0,clock0+i*period-time.monotonic()))
            if current(job,private,ledger,worker)!=f:
                break
            known=update_seen(f)
            t=time.monotonic()
            first_utc=utc()
            w=windows.collect()
            d,nv=nvidia(device)
            if current(job,private,ledger,worker)!=f:
                break
            if driver is not None and d!=driver:
                raise ValueError("Driver changed during sample")
            driver=d
            readings.append(dict(utc_start=first_utc,utc_end=utc(),elapsed_start_seconds=t-clock0,
                                paired_query_span_ms=(time.monotonic()-t)*1000,last_logged_update=known,**w,**nv))
    finally:
        windows.close()
    if not readings:
        print("Original case ended before a valid paired observation")
        return
    source=dict(arm=arm,dataset=job["dataset"],room=room,seed=seed,case_id=job["id"],attempt=f.name,
                registration_sha256=sha(ledger),worker_sha256=sha(worker),start_receipt_sha256=sha(f/"start.json"))
    stamp=readings[0]["utc_start"].replace(":","").replace("-","").replace("+","").replace(".","")
    name=job["id"]+"_"+stamp+".json"
    raw=PRIVATE/name
    seal(raw,dict(source=source,readings=readings))
    intervals=[b["elapsed_start_seconds"]-a["elapsed_start_seconds"] for a,b in zip(readings,readings[1:])]
    s=dict(source=source,raw_sha256=sha(raw),sampler_sha256=sha(Path(__file__)),samples=len(readings),target_samples=n,
           target_interval_seconds=period,observed_interval_seconds=summary(intervals) if intervals else None,
           observed_duration_seconds=readings[-1]["elapsed_start_seconds"]-readings[0]["elapsed_start_seconds"],
           utc_first=readings[0]["utc_start"],utc_last=readings[-1]["utc_end"],start_update=readings[0]["last_logged_update"],
           end_update=readings[-1]["last_logged_update"],device=device,dxgi_dedicated_video_mib=video,driver=driver,windows_build=platform.version(),
           provenance="Matched the exact RTX 3080 DXGI adapter LUID privately against WDDM GPU Adapter Memory's physical adapter zero. NVIDIA-SMI query independently matches the one adapter with that model name. No process-level counters or adapter identifiers published.",
           interpretation="Passive adapter-wide readings include all users of that adapter. PDH and NVIDIA-SMI are sequential unsynchronized queries, and the GPU work is asynchronous. Last logged update only labels a partial observation window. Neither allocation commitment, shared usage, nor utilization proves paging or its cause. This sample is separate from the registered CUDA peak and scene timer.",
           window={k:summary([x[k] for x in readings]) for k in (*FIELDS,"nvidia_total_mib","nvidia_used_mib","nvidia_free_mib","nvidia_gpu_utilization_pct","paired_query_span_ms")},rental_compute_usd=0)
    seal(PUBLIC/name,s)
    print(name,len(readings),s["window"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=SCOPES)
    p.add_argument("room",choices=first.ROOMS)
    p.add_argument("seed",type=int,choices=first.SEEDS)
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--period",type=int,default=4)
    p.add_argument("--samples",type=int,default=7)
    o=p.parse_args()
    sample(o.arm,o.room,o.seed,o.wait,o.period,o.samples)
