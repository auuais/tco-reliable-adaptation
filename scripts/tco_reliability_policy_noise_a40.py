"""Run one registered camera reliability policy or noise prediction on the A40."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from tco_final_ln_protocol import read, sha


def run(job, packet, output, checkpoint):
    import run_experiment  # Initialize upstream import paths.
    import run_tco_fixed_camera as native
    import run_tco_spacing_294_worker as smaller
    import run_tco_spacing_frozen as frozen
    import tco_frontier_40step_worker as forty
    from tco_reliability_a40_worker import warm_a40

    if job["raster"] == [224, 294]:
        worker = smaller
    elif job["raster"] == [392, 518]:
        worker = frozen if job["method"] == "FrozenVGGT" else forty
    else:
        raise ValueError("Unregistered prediction raster")
    if sha(worker.__file__) != job["model_worker_sha256"] or sha(packet) != job["input_file_sha256"]:
        raise ValueError("Worker executable or model packet does not match the frozen job")
    output.mkdir(parents=True, exist_ok=False)
    write_native = native.write_new
    write_frozen = frozen.write_new

    def writer(write):
        def checked(path, receipt):
            if path.name == "complete.json":
                receipt = dict(receipt, rental_compute_usd=None,
                               billing_scope="Separate RunPod session receipt")
            return write(path, receipt)
        return checked

    with ExitStack() as stack:
        for module, writer_fn in ((native, write_native), (frozen, write_frozen)):
            stack.enter_context(patch.multiple(module, warm_local=warm_a40, CHECKPOINT=str(checkpoint),
                                              write_new=writer(writer_fn)))
        worker.run(job, packet, output)
    receipt = read(output / "complete.json")
    if (receipt["runtime"]["gpu"] != "NVIDIA A40" or receipt["cap_mib"] != 8960
            or receipt["completed_adam_updates"] != job["steps"]
            or sha(output/"prediction.npz") != receipt["predictions_sha256"]):
        raise ValueError("A40 prediction receipt failed checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("job", "packet", "output", "checkpoint"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    run(read(args.job), args.packet, args.output, args.checkpoint)


if __name__ == "__main__":
    main()
