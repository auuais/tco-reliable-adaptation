"""Run and score the registered precision component fits on the local RTX 3080."""

import run_tco_precision_fresh_sites as runner
import run_tco_precision_independent_scans as prior
from run_tco_camera_reliability_policy_noise import checked_file
from run_tco_coordinate_queue import admitted
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha


STUDY = "tco_precision_components_v1"
MANIFEST = ROOT / "manifests" / f"{STUDY}.json"
SCRATCH = runner.DATA / "runs" / STUDY
PREP = prior.PREP
ARCHIVE = ROOT / "results" / prior.STUDY / "fits.json"
WORKER = "scripts/run_tco_precision_components_model.py"
LAUNCHER = "scripts/run_tco_precision_components.py"
PROTOCOL = "docs/TCO_PRECISION_COMPONENTS.md"
SITES = ["467306", "466849", "469021", "470811"]
ARMS = ["target_only", "pose_only"]
CONTROLS = ["stock", "stable"]
RUNTIME_FIELDS = (
    "image", "upstream", "gpu", "model_allocator_cap_mib", "checkpoint_sha256", "origin_m",
    "first_attempt_seconds", "recovery_seconds", "raster_hw", "views", "updates", "rate",
    "lora_rank", "lora_alpha", "seeds", "runpod_usd",
)
original_validate_model = runner.validate_model


def archive_files(plan, ancestor):
    required = {path.relative_to(ROOT).as_posix() for path in (
        ARCHIVE, prior.MANIFEST, ROOT / ancestor["source_packets"],
    )}
    if not required <= plan["archive_files"].keys():
        raise ValueError("Missing independent-scan archive file pins")
    paths = []
    for name, digest in plan["archive_files"].items():
        path = runner.locked_path({"archive": name}, "archive")
        checked_file(path, digest)
        paths.append(path)
    return paths


def registration():
    plan = read(MANIFEST)
    ancestor, prior_rows, _ = prior.registration()
    archive_files(plan, ancestor)
    expected = dict(study=STUDY, sites=SITES, arms=ARMS, primary_fits=24, frozen_fits=0,
                    controls=dict(seed=7, arms=CONTROLS, fits=8))
    expected.update({key: ancestor[key] for key in RUNTIME_FIELDS})
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Component campaign differs from registration")
    by_visit = {row["room"].split("/")[1]: row for row in prior_rows.values()}
    ordered = [by_visit[visit] for visit in SITES]
    jobs = []
    for index, row in enumerate(ordered):
        arms = CONTROLS[::(-1 if index % 2 else 1)]
        jobs.extend(runner.model_job(row, 7, arm, "repeat") for arm in arms)
    for seed_index, seed in enumerate(plan["seeds"]):
        for index, row in enumerate(ordered):
            arms = ARMS[::(-1 if (index + seed_index) % 2 else 1)]
            jobs.extend(runner.model_job(row, seed, arm, "primary") for arm in arms)
    for job in jobs:
        job["study"] = STUDY
    return plan, {row["slug"]: row for row in ordered}, jobs


def code_provenance(plan, launch_commit):
    ancestor = read(prior.MANIFEST)
    ancestor_launch = read(ARCHIVE)["launch_commit"]
    old = prior.code_provenance(ancestor, ancestor_launch)
    commit = runner.git("rev-parse", f"{launch_commit}^{{commit}}")
    runner.git("merge-base", "--is-ancestor", ancestor_launch, commit)
    paths = {
        MANIFEST, ROOT / WORKER, ROOT / LAUNCHER, ROOT / PROTOCOL, ROOT / prior.LAUNCHER,
        *archive_files(plan, ancestor), *(ROOT / path for path in old["source_files"]),
    }
    for path in sorted(paths):
        runner.bytes_at(path, commit)
    old.update(launch_commit=commit,
               source_files={path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(paths)})
    return old


def frozen_paths(job, attempts):
    root = prior.SCRATCH
    attempt = root / "fits" / job["id"] / attempts
    return attempt, root / "scores" / f"{job['id']}.json"


def frozen_input(archive, row):
    identifier = f"{row['slug']}_frozen"
    entry = archive["runs"][identifier]
    job = entry["job"]
    if job != {**runner.model_job(row, 7, "frozen", "frozen"), "study": prior.STUDY}:
        raise ValueError(f"Archived frozen job differs from the packet: {identifier}")
    terminals = [item for item in entry["attempts"] if item["status"] == "completed"]
    terminal, = terminals
    attempt, baseline = frozen_paths(job, terminal["attempt"])
    model = attempt / "model"
    checked_file(attempt / "terminal.json", terminal["terminal_sha256"])
    checked_file(model / "complete.json", entry["model_receipt_sha256"])
    if terminal["receipt_sha256"] != entry["model_receipt_sha256"]:
        raise ValueError(f"Archived frozen terminal differs from completion: {identifier}")
    receipt = runner.validate_model(model, job)
    for key in ("predictions_sha256", "readouts_sha256"):
        if receipt[key] != entry["model"][key]:
            raise ValueError(f"Archived frozen payload differs: {identifier}")
    checked_file(baseline, entry["score_sha256"])
    score_spec = read(baseline)["spec"]
    if score_spec["row"] != row or score_spec["job"] != job:
        raise ValueError(f"Archived frozen score differs from the packet: {identifier}")
    return dict(job=job, attempt=terminal["attempt"], model_receipt_sha256=entry["model_receipt_sha256"],
                terminal_sha256=terminal["terminal_sha256"], score_sha256=entry["score_sha256"],
                predictions_sha256=receipt["predictions_sha256"], readouts_sha256=receipt["readouts_sha256"])


def preflight(plan, rows, scratch, launch_commit):
    provenance = code_provenance(plan, launch_commit)
    remote = runner.git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0]
    runner.git("merge-base", "--is-ancestor", provenance["launch_commit"], remote)
    runner.git("merge-base", "--is-ancestor", plan["baseline_commit"], provenance["launch_commit"])
    image, = runner.docker_json(["image", "inspect", IMAGE])
    if image["Id"] != IMAGE:
        raise ValueError("Incorrect historical image")
    archive = read(ARCHIVE)
    if (archive["study"] != prior.STUDY or archive["registration_sha256"] != sha(prior.MANIFEST)
            or archive["source_packets_sha256"] != sha(ROOT / read(prior.MANIFEST)["source_packets"])):
        raise ValueError("Archive linkage differs from the admitted independent-scan registration")
    fields = ("input_sha256", "input_file_sha256", "reference_sha256", "reference_file_sha256")
    for slug, row in rows.items():
        checked_file(PREP / "model" / f"{slug}.npz", row["input_file_sha256"])
        checked_file(PREP / "reference" / f"{slug}.npz", row["reference_file_sha256"])
    checked_file(runner.WEIGHTS / "model.safetensors", runner.WEIGHT_SHA)
    checked_file(runner.WEIGHTS / "config.json", runner.CONFIG_SHA)
    provenance.update(
        image=IMAGE, manifest_sha256=sha(MANIFEST), checkpoint_sha256=runner.WEIGHT_SHA,
        checkpoint_config_sha256=runner.CONFIG_SHA, rental_compute_usd=0, archive_files=plan["archive_files"],
        sites={slug: {key: row[key] for key in fields} for slug, row in rows.items()},
        frozen={slug: frozen_input(archive, row) for slug, row in rows.items()},
    )
    seal(scratch / "input_provenance.json", provenance)
    print(runner.utc(), "Verified launch files, local weights, packets and archived frozen baselines", flush=True)
    return provenance


def validate_model(model, job):
    receipt = original_validate_model(model, job)
    if job["role"] != "frozen":
        checked_file(model / "component_boundaries.npz", receipt["component_boundaries_sha256"])
    return receipt


def score(scratch, provenance, row, job):
    model = admitted(scratch, job)
    if model is None:
        return False
    model_receipt = validate_model(model, job)
    archived = provenance["frozen"][job["slug"]]
    frozen_job = archived["job"]
    attempt, baseline = frozen_paths(frozen_job, archived["attempt"])
    frozen = attempt / "model"
    checked_file(baseline, archived["score_sha256"])
    checked_file(frozen / "complete.json", archived["model_receipt_sha256"])
    sources = runner.pinned_sources(provenance, runner.SCORE_SOURCES)
    spec = dict(row=row, job=job, frozen_job=frozen_job, manifest_sha256=provenance["manifest_sha256"],
                scorer_sha256=sources[runner.SCORER], metric_sha256=sources[runner.METRIC], score_source_files=sources,
                frozen_receipt_sha256=archived["model_receipt_sha256"], model_receipt_sha256=sha(model / "complete.json"),
                baseline_sha256=archived["score_sha256"], image=IMAGE)
    output = scratch / "scores" / f"{job['id']}.json"

    def validate(path):
        value = read(path)
        if (value["spec"] != spec or value["frozen_prediction_sha256"] != archived["predictions_sha256"]
                or value["prediction_sha256"] != model_receipt["predictions_sha256"]):
            raise ValueError(f"CPU score provenance differs: {job['id']}")
        return value

    previous = runner.score_attempts(scratch, job)
    matching = [folder for folder in previous if (folder / "spec.json").is_file()
                and read(folder / "spec.json") == spec]
    for folder in matching:
        terminal = read(folder / "terminal.json")
        if terminal["status"] == "completed":
            checked_file(folder / "score.json", terminal["receipt_sha256"])
            seal(output, validate(folder / "score.json"))
            return True
    if output.is_file():
        raise ValueError(f"Published CPU score has no matching attempt: {job['id']}")
    if len(matching) >= runner.SCORE_ATTEMPTS:
        return False
    folder = scratch / "scoring" / job["id"] / f"attempt_{len(previous) + 1:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    seal(folder / "spec.json", spec)
    name = "tco-components-score-" + runner.uuid4().hex
    command = runner.docker_run(name, gpu=False)
    for source, target in (
        (PREP / "model" / f"{job['slug']}.npz", "/inputs/room.npz"),
        (PREP / "reference" / f"{job['slug']}.npz", "/inputs/reference.npz"),
        (frozen, "/predictions/frozen"), (model, "/predictions/adapted"), (baseline, "/frozen-baseline.json"),
    ):
        command += runner.mount(source, target)
    command += runner.mount(folder, "/scoring", writable=True)
    command += [IMAGE, "python", "-B", "-u", runner.SCORER]
    seal(folder / "start.json", dict(container=name, command=command, started_at_utc=runner.utc(),
         spec_sha256=sha(folder / "spec.json"), timeout_seconds=runner.SCORE_SECONDS, rental_compute_usd=0))
    value = folder / "score.json"
    terminal = runner.terminal_result(command, folder, name, runner.SCORE_SECONDS, lambda: validate(value),
                                      value, cpu=True)
    if terminal["status"] != "completed":
        print(runner.utc(), "CPU", terminal["status"].upper(), job["id"], folder.name, flush=True)
        return False
    seal(output, validate(value))
    print(runner.utc(), "SCORED", job["id"], flush=True)
    return True


def watch_scores(scratch, provenance, rows, jobs, gpu_done):
    pending = list(jobs)
    while pending:
        done = gpu_done.is_set()
        for job in pending[:]:
            if score(scratch, provenance, rows[job["slug"]], job):
                pending.remove(job)
        if done:
            for job in pending:
                score(scratch, provenance, rows[job["slug"]], job)
            return
        gpu_done.wait(10)


def main():
    runner.__doc__ = __doc__
    runner.STUDY = STUDY
    runner.MANIFEST = MANIFEST
    runner.PREP = PREP
    runner.SCRATCH = SCRATCH
    runner.MODEL_SOURCES = (*runner.MODEL_SOURCES, WORKER)
    runner.registration = registration
    runner.preflight = preflight
    runner.validate_model = validate_model
    runner.watch_scores = watch_scores
    # The historical provenance check still uses the original worker constant.
    def fit(*args):
        original_model = runner.MODEL
        runner.MODEL = WORKER
        try:
            return original_fit(*args)
        finally:
            runner.MODEL = original_model

    original_fit = runner.fit
    runner.fit = fit
    runner.main()


if __name__ == "__main__":
    main()
