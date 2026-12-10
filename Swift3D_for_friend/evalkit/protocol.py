"""Frozen definitions for the final evaluation framework: policies, track categories, seeds.

Nothing in this file may be changed after final-validation results exist without a dated note in
reports/FINAL_EVALUATION_PROGRESS.md.
"""
from __future__ import annotations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_CONFIG = "configs/final_eval_base.yaml"

EPISODES_PER_TRACK_SEED = 512
VALIDATION_SEEDS = (1, 2, 3)          # predetermined; identical for every policy
LEGACY_SEED = "legacy"                # = no explicit seeding in a fresh process (old evaluate.py behaviour)

# name -> (checkpoint path, wrapper or None, role)
POLICIES = {
    "baseline180m": ("saved_models/swift3d_180m_baseline.pt", None, "candidate"),
    "ccw190m":      ("checkpoints/swift3d_190m_ccw_control/final.pt", None, "candidate"),
    "aug190m":      ("checkpoints/swift3d_190m_cw_augmented/final.pt", None, "candidate"),
    "ccw200m":      ("checkpoints/swift3d_200m_ccw_control/final.pt", None, "candidate"),
    "aug200m":      ("checkpoints/swift3d_200m_cw_augmented/final.pt", None, "candidate"),
    "noperc180m":   ("saved_models/swift3d_180m_no_perception.pt", None, "ablation"),
    "mirror180m":   ("saved_models/swift3d_180m_baseline.pt", "mirror_x", "direction_aware"),
}
CANDIDATES = [k for k, v in POLICIES.items() if v[2] == "candidate"]

VALIDATION_CATEGORIES = {
    "ccw":   [f"tracks/validation/additional/validation_new_{i:02d}.yaml" for i in range(10)],
    "cw":    [f"tracks/validation/mirrored/validation_mirror_{i:02d}.yaml" for i in range(10)],
    "mixed": [f"tracks/validation/mixed_calibrated/validation_mixed_{i:02d}.yaml" for i in range(10)],
}

# The mirror wrapper is only valid where the course is a known x-reflection of a CCW course.
WRAPPER_ALLOWED_CATEGORIES = {"mirror_x": {"cw"}}

FORBIDDEN_PREFIXES_FOR_VALIDATION = ("tracks/test", "tracks/final_test")


def check_track_allowed(track: str, purpose: str):
    if purpose == "validation" and track.startswith(FORBIDDEN_PREFIXES_FOR_VALIDATION):
        raise RuntimeError(f"Test track {track} requested for validation; refused.")
