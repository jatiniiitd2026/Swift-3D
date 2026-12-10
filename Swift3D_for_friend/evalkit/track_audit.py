"""Track geometry utilities: duplicate / mirrored-duplicate detection and course descriptors.

Distance between two tracks with the same gate count = min over cyclic shifts and traversal order of the
maximum gate-centre distance (m). A track is flagged as a duplicate if that distance is < DUP_TOL, as a
near-duplicate if < NEAR_TOL. Mirrored duplicates are checked against x-, y- reflections of the reference.
"""
from __future__ import annotations
import glob, math
from pathlib import Path
import numpy as np
import yaml

DUP_TOL = 0.05
NEAR_TOL = 1.0


def load(path):
    g = yaml.safe_load(open(path))["gates"]
    return {"c": np.array([x["center"] for x in g], float), "n": np.array([x["normal"] for x in g], float),
            "w": np.array([x["width"] for x in g], float), "h": np.array([x["height"] for x in g], float)}


def centre_distance(a, b):
    if len(a) != len(b):
        return math.inf
    best = math.inf
    for seq in (b, b[::-1]):
        for k in range(len(b)):
            best = min(best, np.max(np.linalg.norm(a - np.roll(seq, k, axis=0), axis=1)))
    return float(best)


def reflections(c):
    yield "identity", c
    yield "mirror_x", c * np.array([-1, 1, 1])
    yield "mirror_y", c * np.array([1, -1, 1])


def describe(path):
    t = load(path); c = t["c"]; n = len(c)
    seg = np.roll(c, -1, axis=0) - c
    turns = []
    for i in range(n):
        a, b = seg[i - 1], seg[i]
        turns.append("L" if a[0] * b[1] - a[1] * b[0] > 0 else "R")
    seglen = np.linalg.norm(seg[:, :2], axis=1)
    incoming = seg[np.arange(n) - 1]
    cosang = np.sum(incoming[:, :2] * t["n"][:, :2], 1) / (np.linalg.norm(incoming[:, :2], axis=1) * np.linalg.norm(t["n"][:, :2], axis=1))
    return {"gates": n, "turns": "".join(turns), "left": turns.count("L"), "right": turns.count("R"),
            "spacing_min": float(seglen.min()), "spacing_max": float(seglen.max()),
            "height_min": float(c[:, 2].min()), "height_max": float(c[:, 2].max()),
            "normal_vs_approach_deg_max": float(np.degrees(np.arccos(np.clip(cosang, -1, 1))).max()),
            "gate_sizes": sorted({(float(w), float(h)) for w, h in zip(t["w"], t["h"])}),
            "within_world_xy": bool(np.abs(c[:, :2]).max() < 18.0), "z_range_ok": bool((c[:, 2] > 0.05).all() and (c[:, 2] < 10).all())}


def audit(candidates, references):
    """For every candidate track, nearest reference under identity and reflections."""
    refs = {r: load(r)["c"] for r in references}
    rows = []
    for p in candidates:
        c = load(p)["c"]
        best = (math.inf, None, None)
        for r, rc in refs.items():
            for name, rr in reflections(rc):
                d = centre_distance(c, rr)
                if d < best[0]:
                    best = (d, r, name)
        rows.append({"track": p, "nearest_ref": best[1], "transform": best[2], "distance_m": best[0],
                     "duplicate": best[0] < DUP_TOL, "near_duplicate": best[0] < NEAR_TOL})
    return rows


TRAIN_GLOBS = ["tracks/train/*.yaml", "tracks/train/mirrored/*.yaml", "tracks/train_diverse/*.yaml",
               "tracks/train_diverse/mirrored/*.yaml"]
VAL_GLOBS = ["tracks/validation/additional/*.yaml", "tracks/validation/mirrored/*.yaml",
             "tracks/validation/mixed_calibrated/*.yaml", "tracks/validation/mixed/*.yaml",
             "tracks/validation/*.yaml"]
OLD_TEST_GLOBS = ["tracks/test/*.yaml", "tracks/*.yaml"]


def expand(globs):
    out = []
    for g in globs:
        out += sorted(glob.glob(g))
    return out
