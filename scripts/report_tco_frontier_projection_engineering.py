"""Export auditable execution-state and optimizer receipts from the GPU projection fixture."""
from unittest.mock import patch

from tco_final_ln_protocol import read, seal, sha
from tco_frontier_projection_stage import PUBLIC, PRIVATE, REGISTER, gpu


def main():
    q = read(PUBLIC/"gpu_qualification.json")
    if not q["passed"] or q["registration_sha256"]!=sha(REGISTER):
        raise ValueError("Missing GPU projection qualification")
    rows=[]
    with patch.object(gpu,"PRIVATE",PRIVATE):
        for job in read(REGISTER)["jobs"]:
            if job["batch"]!="engineering":
                continue
            folder, terminal=gpu.terminal_rows(job)[-1]
            packet=read(folder/"model/complete.json")
            if terminal["complete_sha256"]!=sha(folder/"model/complete.json"):
                raise ValueError("Changed case")
            keys=("id","arm","output_sha256","fixed_signed_gradients_sha256","runtime","active_counts",
                  "adam_state_counts","completed_adam_updates","view_permutations","losses","projection_policy")
            row={k:packet[k] for k in keys}
            states=packet["projection_policy"]["representative_projection_calls"]
            for site in ("first_frame_qkv","last_global_fc2"):
                first=[k for k in states if k.startswith(site+"/before_LoRA/no_grad/")]
                train=[k for k in states if k.startswith(site+"/with_LoRA/grad/frozen_base/")]
                inference=[k for k in states if k.startswith(site+"/with_LoRA/no_grad/frozen_base/")]
                if (list(map(len,(first,train,inference)))!=[1,1,1] or
                        [states[k[0]] for k in (first,train,inference)]!=[1,4,1]
                        or not all(k.endswith("/torch.bfloat16/amp") for k in (*first,*train,*inference))):
                    raise ValueError("Missing expected forward or recomputation call under BF16 autocast")
            rows.append(row)
    seal(PUBLIC/"engineering_state.json",dict(registration_sha256=sha(REGISTER),
         qualification_sha256=sha(PUBLIC/"gpu_qualification.json"),cases=rows,
         scope="Two deterministic probe-gradient updates. Performance is measured only by separate production jobs."))


if __name__=="__main__":
    main()
