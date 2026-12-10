"""Run the frozen validation protocol for one or more policies (GPU; submit via Slurm).

Outputs (one directory per policy):
  results/final_validation/<policy>/runs.jsonl          one JSON summary per (category, track, seed)
  results/final_validation/<policy>/episodes.csv        one row per episode (for lap-time distributions)
  results/final_validation/<policy>/manifest.json       checkpoint SHA-256, versions, protocol, timings

Usage:
  python run_validation_suite.py --policies aug190m ccw190m [--seeds 1 2 3] [--categories ccw cw mixed]
  python run_validation_suite.py --reproduce-legacy      # protocol-identity check vs legacy evaluate.py results
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, sys, time
from pathlib import Path
import torch

from evalkit.protocol import (PROJECT_ROOT, POLICIES, VALIDATION_CATEGORIES, VALIDATION_SEEDS,
                              EPISODES_PER_TRACK_SEED, WRAPPER_ALLOWED_CATEGORIES, CANONICAL_CONFIG,
                              check_track_allowed)
from evalkit.runner import LoadedPolicy, run_episodes, canonical_config, sim_signature, OUTCOME_NAMES, CRASH_TYPES
from evalkit.metrics import summarize_run
from src.swift3d.config import load_config

OUT_ROOT = PROJECT_ROOT / "results" / "final_validation"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions():
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def protocol_checks(policy: LoadedPolicy):
    """Canonical simulator == simulator the checkpoint was trained with == every legacy eval config."""
    canon = sim_signature(canonical_config("x"))
    issues = []
    if sim_signature(policy.train_config) != canon:
        issues.append("checkpoint training config differs from canonical sim/vehicle/observation/robustness")
    for p in sorted((PROJECT_ROOT / "configs" / "eval_mixed_calibrated").glob("*.yaml")) + \
             sorted((PROJECT_ROOT / "configs" / "eval_additional").glob("*180m_*.yaml")):
        if sim_signature(load_config(p)) != canon:
            issues.append(f"legacy config differs: {p.relative_to(PROJECT_ROOT)}")
    return issues


def run_policy(name, seeds, categories, device, episodes):
    ckpt, wrapper, role = POLICIES[name]
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    policy = LoadedPolicy(ckpt, device, wrapper)
    issues = protocol_checks(policy)
    if issues:
        print("PROTOCOL ISSUES:", *issues, sep="\n  ")
    if any("checkpoint" in i for i in issues):
        raise SystemExit("Refusing to evaluate: simulator mismatch with training config")
    allowed = WRAPPER_ALLOWED_CATEGORIES.get(wrapper) if wrapper else None
    cats = [c for c in categories if allowed is None or c in allowed]
    manifest = {"policy": name, "checkpoint": ckpt, "checkpoint_sha256": sha256(PROJECT_ROOT / ckpt),
                "checkpoint_step": policy.step, "wrapper": wrapper, "role": role,
                "canonical_config": CANONICAL_CONFIG, "seeds": list(seeds), "categories": cats,
                "episodes_per_track_seed": episodes, "deterministic_actions": True, "training_mode_env": False,
                "protocol_issues": issues, "versions": versions(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t_all = time.time()
    with open(out / "runs.jsonl", "w") as fr, open(out / "episodes.csv", "w", newline="") as fe:
        w = csv.writer(fe)
        w.writerow(["category", "track", "seed", "episode", "start_gate", "outcome", "crash_type",
                    "lap_time_s", "end_step", "gates_passed", "episode_return"])
        for cat in cats:
            for track in VALIDATION_CATEGORIES[cat]:
                check_track_allowed(track, "validation")
                for seed in seeds:
                    r = run_episodes(policy, track, seed, episodes, device)
                    s = summarize_run(r)
                    rec = {"policy": name, "category": cat, "track": track, "seed": seed, **s}
                    fr.write(json.dumps(rec) + "\n"); fr.flush()
                    tid = Path(track).stem
                    for i in range(episodes):
                        ls = int(r["lap_step"][i])
                        w.writerow([cat, tid, seed, i, int(r["start_gate"][i]), OUTCOME_NAMES[int(r["outcome"][i])],
                                    CRASH_TYPES[int(r["crash_type"][i])], f"{ls * r['dt']:.2f}" if ls >= 0 else "",
                                    int(r["end_step"][i]), int(r["gates_passed"][i]), f"{float(r['episode_return'][i]):.4f}"])
                    print(f"{name} {cat} {tid} seed={seed} lap={s['lap_completion_rate']:.4f} "
                          f"crash={s['crash_rate']:.4f} pre={s['pre_lap_crash_rate']:.4f} t={s['runtime_s']:.1f}s", flush=True)
    manifest["total_runtime_s"] = time.time() - t_all
    manifest["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE {name} in {manifest['total_runtime_s']:.0f}s")


def reproduce_legacy(device):
    """Compare framework (seed='legacy', fresh process) to legacy evaluate.py outputs on 3 known files."""
    cases = [("aug190m", "tracks/validation/mixed_calibrated/validation_mixed_00.yaml",
              "results/validation/mixed_calibrated/augmented190m_00.txt"),
             ("baseline180m", "tracks/validation/additional/validation_new_03.yaml",
              "results/validation/additional/baseline180m_03.txt"),
             ("ccw190m", "tracks/validation/mirrored/validation_mirror_05.yaml",
              "results/validation/directional190m/ccw_control_cw_05.txt")]
    print("CUDA default seed captured at process start:", LEGACY_CUDA_SEED[0])
    report = []
    for i, (pol, track, legacy) in enumerate(cases):
        text = (PROJECT_ROOT / legacy).read_text()
        old = json.loads(text[text.index("{"):])
        policy = LoadedPolicy(POLICIES[pol][0], device)
        # Each legacy number came from a fresh process; emulate by resetting the CUDA generator to its default.
        torch.cuda.manual_seed_all(LEGACY_CUDA_SEED[0])
        r = run_episodes(policy, track, "legacy", 512, device)
        s = summarize_run(r)
        row = {"policy": pol, "track": track, "legacy_file": legacy,
               "legacy_lap": old["one_lap_completion_rate"], "new_lap": s["lap_completion_rate"],
               "legacy_crash": old["crash_rate"], "new_crash": s["crash_rate"],
               "legacy_return": old["mean_return"], "new_return": s["mean_return"]}
        row["identical_lap_and_crash"] = (abs(row["legacy_lap"] - row["new_lap"]) < 1e-9 and
                                          abs(row["legacy_crash"] - row["new_crash"]) < 1e-9)
        report.append(row)
        print(json.dumps(row))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "legacy_reproduction_check.json").write_text(json.dumps(
        {"cuda_default_seed": LEGACY_CUDA_SEED[0], "cases": report, "versions": versions()}, indent=2))


LEGACY_CUDA_SEED = [None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=list(VALIDATION_SEEDS))
    ap.add_argument("--categories", nargs="*", default=list(VALIDATION_CATEGORIES))
    ap.add_argument("--episodes", type=int, default=EPISODES_PER_TRACK_SEED)
    ap.add_argument("--reproduce-legacy", action="store_true")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (run through Slurm)")
    device = torch.device("cuda")
    if a.reproduce_legacy:
        LEGACY_CUDA_SEED[0] = torch.cuda.initial_seed()
        reproduce_legacy(device)
    for name in a.policies:
        run_policy(name, a.seeds, a.categories, device, a.episodes)


if __name__ == "__main__":
    main()
