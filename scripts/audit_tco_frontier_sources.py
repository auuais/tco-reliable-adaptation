"""Reproduce the exploratory Office source-coverage observation and its counterexamples."""
from collections import Counter, defaultdict
from tco_final_ln_protocol import ROOT, read, seal, sha


def replay(source):
    pairs = defaultdict(dict)
    for row in read(source)["rows"]:
        if row["status"] == "completed" and row["phase"] == "clean" and (
                row["arm"] in {"Cache10","Full10"} and row["readout"] == "supplied"):
            key = (row["dataset"], row["room"], row["seed"])
            if row["arm"] in pairs[key]:
                raise ValueError("Duplicate arm")
            pairs[key][row["arm"]] = row
    records = []
    for (dataset, room, seed), arms in sorted(pairs.items()):
        full, cache = arms["Full10"], arms["Cache10"]
        for field in ("input_sha256","reference_sha256","valid_points","view_permutations","frames"):
            if full[field] != cache[field]:
                raise ValueError("Mismatched pair: " + field)
        orders = full["view_permutations"]
        if len(orders) != 10 or any(sorted(row) != list(range(5)) for row in orders):
            raise ValueError("Malformed view order")
        count = Counter(o[0] for o in orders)
        records.append(dict(dataset=dataset,room=room,seed=seed,source_counts=[count[i] for i in range(5)],
                            distinct_sources=len(count), target_count_per_view=len(orders),
                            **{k+"_change_percent":100*(cache[k]/full[k]-1) for k in ("accuracy_mm","completeness_mm")}))
    if len(records) != 15:
        raise ValueError("Missing registered exposed pairs")
    return dict(source_sha256=sha(source), observations=records, design="Exploratory, identical ten renderer draws in both arms; each draw includes all five targets. Matched outcomes by room, seed and support. Repeated source schedules across rooms are not independent observations.", rental_usd=0)


if __name__ == "__main__":
    source = ROOT / "results/tco_fixed_camera_cache10_v1/gpu_rows.json"
    result = replay(source)
    seal(ROOT / "results/tco_frontier_v1/exposed_source_coverage.json", result)
    for r in result["observations"]:
        print(r["room"], r["seed"], r["source_counts"], round(r["accuracy_mm_change_percent"],2),
              round(r["completeness_mm_change_percent"],2))
