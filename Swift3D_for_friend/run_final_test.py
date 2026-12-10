"""ONE-SHOT evaluation of the frozen model on the fresh independent test suite. Requires explicit approval.

Refuses to run unless:
  * --approved-by "<name/date>" is given (the user's approval, recorded in the output manifest);
  * exactly one frozen package exists in final_model/ and its SHA256SUMS verify;
  * tracks/final_test_v1 files match MANIFEST.json hashes and SUITE_SHA256.txt;
  * results/final_test_v1/ does not already exist (no re-runs after looking at test results).
Protocol: reports/FINAL_TEST_PROTOCOL.md
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch

from evalkit.protocol import PROJECT_ROOT
from evalkit.runner import LoadedPolicy, run_episodes, OUTCOME_NAMES, CRASH_TYPES
from evalkit.metrics import summarize_run, bootstrap_ci

SUITE = PROJECT_ROOT / "tracks/final_test_v1"
OUT = PROJECT_ROOT / "results/final_test_v1"
TEST_SEEDS = (101, 102, 103)
EPISODES = 512
START_STRESS_CONFIG = "configs/final_test_start_stress.yaml"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    pk = [d for d in (PROJECT_ROOT / "final_model").iterdir() if d.is_dir()]
    if len(pk) != 1:
        sys.exit(f"expected exactly one frozen package, found {pk}")
    pkg = pk[0]
    for line in (pkg / "SHA256SUMS").read_text().splitlines():
        h, f = line.split()
        if sha(pkg / f) != h:
            sys.exit(f"frozen package file changed: {f}")
    man = json.loads((SUITE / "MANIFEST.json").read_text())
    for f, v in man["files"].items():
        if sha(PROJECT_ROOT / f) != v["sha256"]:
            sys.exit(f"test track changed: {f}")
    h = hashlib.sha256(json.dumps({f: v["sha256"] for f, v in sorted(man["files"].items())}).encode()).hexdigest()
    if h != (SUITE / "SUITE_SHA256.txt").read_text().strip():
        sys.exit("suite hash mismatch")
    return pkg, man, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved-by", required=True)
    a = ap.parse_args()
    if OUT.exists():
        sys.exit(f"{OUT} exists: the test suite has already been evaluated; refusing to re-run.")
    pkg, man, suite_hash = verify()
    device = torch.device("cuda")
    policy = LoadedPolicy(str((pkg / "checkpoint.pt").relative_to(PROJECT_ROOT)), device)
    OUT.mkdir(parents=True)
    plan = [(cat, f, "configs/final_eval_base.yaml") for cat, v in man["categories"].items() for f in v["files"]]
    plan += [("start_stress_" + cat, f, START_STRESS_CONFIG) for cat, v in man["categories"].items()
             if v["split"] == "in_distribution" for f in v["files"]]
    meta = {"approved_by": a.approved_by, "package": pkg.name, "checkpoint_sha256": sha(pkg / "checkpoint.pt"),
            "suite_sha256": suite_hash, "seeds": TEST_SEEDS, "episodes": EPISODES, "started": time.strftime("%F %T")}
    runs = []
    with open(OUT / "runs.jsonl", "w") as fr, open(OUT / "episodes.csv", "w", newline="") as fe:
        w = csv.writer(fe); w.writerow(["category", "track", "seed", "episode", "outcome", "crash_type", "lap_time_s", "gates_passed"])
        for cat, f, cfgp in plan:
            for s in TEST_SEEDS:
                r = run_episodes(policy, f, s, EPISODES, device, config_path=cfgp)
                rec = {"category": cat, "track": f, "seed": s, "config": cfgp, **summarize_run(r)}
                runs.append(rec); fr.write(json.dumps(rec) + "\n"); fr.flush()
                for i in range(EPISODES):
                    ls = int(r["lap_step"][i])
                    w.writerow([cat, Path(f).stem, s, i, OUTCOME_NAMES[int(r["outcome"][i])], CRASH_TYPES[int(r["crash_type"][i])],
                                f"{ls*r['dt']:.2f}" if ls >= 0 else "", int(r["gates_passed"][i])])
                print(cat, Path(f).stem, s, f"lap={rec['lap_completion_rate']:.4f} crash={rec['crash_rate']:.4f}", flush=True)
    summary = {}
    for cat in dict.fromkeys(r["category"] for r in runs):
        per_track = {}
        for r in runs:
            if r["category"] == cat:
                per_track.setdefault(r["track"], []).append(r)
        lc = [np.mean([x["lap_completion_rate"] for x in v]) for v in per_track.values()]
        summary[cat] = {"tracks": len(lc), "lap_completion": float(np.mean(lc)), "lap_ci95_tracks": bootstrap_ci(lc),
                        **{m: float(np.mean([np.mean([x[m] for x in v]) for v in per_track.values()]))
                           for m in ("crash_rate", "pre_lap_crash_rate", "post_lap_crash_rate", "timeout_rate",
                                     "gate_frame_crash_rate", "mean_gates_passed")}}
    meta["finished"] = time.strftime("%F %T")
    (OUT / "summary.json").write_text(json.dumps({"meta": meta, "per_category": summary}, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
