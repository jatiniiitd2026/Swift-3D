"""Generate the fresh independent final test suite (CPU only, deterministic).

Protocol: reports/FINAL_TEST_PROTOCOL.md (written before any model sees these tracks).
Master seed 20261126; each category gets its own child seed via numpy SeedSequence.spawn, in the fixed
order of CATEGORY_SPECS. Every candidate track is checked for:
  * validity: inside world bounds with margin, heights in [0.8, 8.5] m, consecutive gate spacing >= 3.0 m,
    gate centres pairwise >= 3.0 m apart, required turn pattern (path-turn signs);
  * novelty: max-gate-centre distance (best cyclic shift, both traversal orders, identity / x-mirror / y-mirror)
    >= 1.0 m to EVERY training, validation and previously used test track, and to every already accepted test track.
Rejected draws are counted and recorded in the manifest. The suite is written once; re-running refuses to
overwrite an existing suite (delete deliberately if a generation bug is found BEFORE evaluation).
"""
from __future__ import annotations
import hashlib, json, math, sys
from pathlib import Path
import numpy as np
import yaml

from evalkit.track_audit import centre_distance, reflections, describe, expand, TRAIN_GLOBS, VAL_GLOBS, OLD_TEST_GLOBS
from evalkit.protocol import PROJECT_ROOT

MASTER_SEED = 20261126
OUT = PROJECT_ROOT / "tracks" / "final_test_v1"
N_PER_CATEGORY = 10
MIN_NOVELTY_M = 1.0
WORLD_XY = 18.0 - 2.0   # 2 m margin from world bounds

# ---- generator families -------------------------------------------------------------------------------
# base (in-distribution) family, matched to tracks/validation/additional + train_diverse:
#   approach-angle limit (gate normal vs incoming segment): id_* <= 80 deg (validation max ~76 deg),
#   ood_* <= 85 deg, ood_orientation <= 100 deg.
#   7 gates, angular step 360/7 + U(-8,8) deg, radius U(5.8, 9.0) m, height U(2.5, 5.0) m,
#   gate yaw = CCW tangent + U(8, 40) deg, gates 2.4 x 2.4 m.
# mixed family, matched to tracks/validation/mixed_calibrated:
#   as base but two non-adjacent gates on an inner radius U(3.8, 4.4) m (outer U(7.0, 8.6) m),
#   yaw offset U(-8, 44) deg; accepted only if path turns are exactly 5 L + 2 R.
BASE = dict(r=(5.8, 9.0), z=(2.5, 5.0), yaw=(8.0, 40.0), size=2.4, inner=None)
CATEGORY_SPECS = [
    # name, family overrides, direction, split, description
    ("id_ccw",          {}, "ccw", "in_distribution", "unseen CCW courses, base family"),
    ("id_cw",           {}, "cw",  "in_distribution", "unseen CW courses: fresh base-family draws reflected in x"),
    ("id_mixed",        {"mixed": True}, "ccw", "in_distribution", "unseen mixed courses, 5 L + 2 R path turns"),
    ("id_mixed_cwdom",  {"mixed": True}, "cw",  "in_distribution", "unseen mixed courses, 5 R + 2 L (x-reflected draws)"),
    ("ood_spacing_tight", {"r": (4.0, 5.0)}, "both", "ood_stress", "gate spacing ~4.4-5.5 m (tighter than training)"),
    ("ood_spacing_wide",  {"r": (10.5, 13.0)}, "both", "ood_stress", "gate spacing ~11-14 m (wider than training)"),
    ("ood_height",      {"z_alt": ((1.2, 1.8), (6.0, 7.5))}, "both", "ood_stress", "alternating low/high gates, 4-6 m height changes"),
    ("ood_orientation", {"yaw": (45.0, 65.0)}, "both", "ood_stress", "gate yaw offsets 45-65 deg (training <= ~45)"),
    ("ood_small_gates", {"size": 1.8}, "both", "ood_stress", "1.8 x 1.8 m gates (training 2.4 m)"),
]
# Starting-position stress uses the id_* tracks with a modified spawn distribution (config only, see
# configs/final_test/start_stress.yaml); it needs no extra track geometry.


def draw(rng, spec):
    n = 7
    fam = {**BASE, **spec}
    th = np.radians(np.arange(n) * 360.0 / n + rng.uniform(-8, 8, n) + rng.uniform(0, 360))
    if fam.get("mixed"):
        r = rng.uniform(7.0, 8.6, n)
        i = rng.integers(0, n); j = (i + rng.integers(2, n - 1)) % n      # two non-adjacent inner gates
        r[[i, j]] = rng.uniform(3.8, 4.4, 2)
        yaw_off = rng.uniform(-8.0, 44.0, n)
    else:
        r = rng.uniform(*fam["r"], n)
        yaw_off = rng.uniform(*fam["yaw"], n)
    if "z_alt" in fam:
        lo, hi = fam["z_alt"]
        z = np.array([rng.uniform(*(lo if k % 2 == 0 else hi)) for k in range(n)])
    else:
        z = rng.uniform(*fam["z"], n)
    c = np.stack([r * np.cos(th), r * np.sin(th), z], 1)
    yaw = th + np.pi / 2 + np.radians(yaw_off)
    nrm = np.stack([np.cos(yaw), np.sin(yaw), np.zeros(n)], 1)
    return c, nrm, float(fam["size"])


def reflect_x(c, nrm):
    s = np.array([-1.0, 1.0, 1.0])
    return c * s, nrm * s


def path_turns(c):
    seg = np.roll(c, -1, 0) - c
    return "".join("L" if seg[i - 1][0] * seg[i][1] - seg[i - 1][1] * seg[i][0] > 0 else "R" for i in range(len(c)))


def approach_angles(c, nrm):
    seg = c - np.roll(c, 1, 0)                     # incoming segment at each gate
    a, b = seg[:, :2], nrm[:, :2]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def max_approach(name):
    return 100.0 if name == "ood_orientation" else (80.0 if name.startswith("id_") else 85.0)


def valid(c, mixed, direction, nrm=None, name=""):
    if nrm is not None and approach_angles(c, nrm).max() > max_approach(name):
        return False, "approach_angle"
    if np.abs(c[:, :2]).max() > WORLD_XY or c[:, 2].min() < 0.8 or c[:, 2].max() > 8.5:
        return False, "bounds"
    d = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=-1) + np.eye(len(c)) * 99
    if d.min() < 3.0:
        return False, "spacing"
    t = path_turns(c)
    want_left = 5 if mixed else 7
    if direction == "cw":
        want_left = 7 - want_left
    if t.count("L") != want_left:
        return False, "turn_pattern"
    return True, "ok"


def to_yaml(c, nrm, size):
    return {"gates": [{"center": [float(x) for x in c[k]], "normal": [float(x) for x in nrm[k]],
                       "up": [0.0, 0.0, 1.0], "width": size, "height": size} for k in range(len(c))]}


def main():
    if OUT.exists() and any(OUT.rglob("*.yaml")):
        sys.exit(f"{OUT} already exists; refusing to overwrite a generated test suite.")
    refs = {p: np.array([g["center"] for g in yaml.safe_load(open(PROJECT_ROOT / p))["gates"]], float)
            for p in expand(TRAIN_GLOBS) + expand(VAL_GLOBS) + expand(OLD_TEST_GLOBS)}
    children = np.random.SeedSequence(MASTER_SEED).spawn(len(CATEGORY_SPECS))
    accepted_all = {}
    manifest = {"master_seed": MASTER_SEED, "min_novelty_m": MIN_NOVELTY_M, "n_reference_tracks": len(refs),
                "categories": {}, "files": {}}
    for (name, spec, direction, split, desc), ss in zip(CATEGORY_SPECS, children):
        rng = np.random.default_rng(ss)
        rejects = {"approach_angle": 0, "bounds": 0, "spacing": 0, "turn_pattern": 0, "novelty": 0}
        files = []
        k = 0
        while len(files) < N_PER_CATEGORY:
            c, nrm, size = draw(rng, spec)
            d = direction if direction != "both" else ("ccw" if len(files) % 2 == 0 else "cw")
            if d == "cw":
                c, nrm = reflect_x(c, nrm)
            ok, why = valid(c, spec.get("mixed", False), d, nrm, name)
            k += 1
            if not ok:
                rejects[why] += 1; continue
            nearest = math.inf
            for rc in list(refs.values()) + list(accepted_all.values()):
                for _, rr in reflections(rc):
                    nearest = min(nearest, centre_distance(c, rr))
            if nearest < MIN_NOVELTY_M:
                rejects["novelty"] += 1; continue
            rel = f"tracks/final_test_v1/{name}/{name}_{len(files):02d}_{d}.yaml"
            (PROJECT_ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
            (PROJECT_ROOT / rel).write_text(yaml.safe_dump(to_yaml(c, nrm, size), sort_keys=False))
            accepted_all[rel] = c
            files.append(rel)
            manifest["files"][rel] = {"sha256": hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest(),
                                      "direction": d, "nearest_existing_distance_m": round(nearest, 3),
                                      **describe(PROJECT_ROOT / rel)}
        manifest["categories"][name] = {"split": split, "description": desc, "direction": direction,
                                        "files": files, "draws": k, "rejected": rejects}
        print(f"{name:<18} {split:<16} accepted {len(files)}/{k} draws, rejects {rejects}")
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    h = hashlib.sha256(json.dumps({f: v["sha256"] for f, v in sorted(manifest["files"].items())}).encode()).hexdigest()
    (OUT / "SUITE_SHA256.txt").write_text(h + "\n")
    print("suite hash", h)


if __name__ == "__main__":
    main()
