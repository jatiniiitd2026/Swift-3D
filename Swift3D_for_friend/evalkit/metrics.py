"""Metric definitions. Every rate states its denominator explicitly.

Per (policy, track, seed) run with N episodes:
  lap_completion_rate          = #first laps completed / N
  crash_rate                   = #episodes that crashed (any time) / N
  pre_lap_crash_rate           = #crashed before completing the first lap / N
  post_lap_crash_rate          = #crashed after completing the first lap / N          (per episode)
  post_lap_crash_given_lap     = #crashed after completing the first lap / #laps      (conditional; None if no laps)
  timeout_rate                 = #reached step limit without crashing / N   (= lap_then_timeout + timeout_no_lap)
  timeout_no_lap_rate          = #reached step limit without crash and without a lap / N
  gate_frame_crash_rate        = #episodes terminated by a gate-frame collision / N
  pre_lap_gate_frame_crash_rate= #gate-frame terminations before the first lap / N
  lap time stats               = over completed first laps only (seconds from spawn)
  mean_gates_passed            = mean gates passed before episode end (all episodes)
  mean_first_lap_progress      = mean of min(gates_passed, num_gates)/num_gates
  mean_return                  = mean undiscounted training reward accumulated until episode end
"""
from __future__ import annotations
import numpy as np


def summarize_run(r: dict) -> dict:
    out = np.asarray(r["outcome"]); ct = np.asarray(r["crash_type"]); N = len(out)
    lap = (out == 0) | (out == 1)
    laps = int(lap.sum())
    lap_t = np.asarray(r["lap_step"])[lap] * r["dt"]
    gp = np.asarray(r["gates_passed"])
    frame = ct == 1
    return {
        "episodes": N,
        "successful_laps": laps,
        "lap_completion_rate": laps / N,
        "crash_rate": float(((out == 1) | (out == 2)).mean()),
        "pre_lap_crash_rate": float((out == 2).mean()),
        "post_lap_crash_rate": float((out == 1).mean()),
        "post_lap_crash_given_lap": (float((out == 1).sum() / laps) if laps else None),
        "timeout_rate": float(((out == 0) | (out == 3)).mean()),
        "timeout_no_lap_rate": float((out == 3).mean()),
        "lap_then_timeout_rate": float((out == 0).mean()),
        "gate_frame_crash_rate": float(frame.mean()),
        "pre_lap_gate_frame_crash_rate": float((frame & (out == 2)).mean()),
        "ground_crash_rate": float((ct == 2).mean()),
        "out_of_bounds_crash_rate": float((ct == 3).mean()),
        "nonfinite_crash_rate": float((ct == 4).mean()),
        "lap_time_mean_s": float(lap_t.mean()) if laps else None,
        "lap_time_median_s": float(np.median(lap_t)) if laps else None,
        "lap_time_std_s": float(lap_t.std(ddof=1)) if laps > 1 else None,
        "mean_gates_passed": float(gp.mean()),
        "mean_first_lap_progress": float(np.minimum(gp, r["num_gates"]).mean() / r["num_gates"]),
        "mean_return": float(np.asarray(r["episode_return"]).mean()),
        "runtime_s": float(r["runtime_s"]),
    }


def bootstrap_ci(values, n_boot=10000, seed=0, alpha=0.05):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(1)
    return (float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2)))


def sign_test_p(diffs):
    """Exact two-sided sign test; zero differences dropped."""
    from math import comb
    d = np.asarray(diffs, dtype=float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    k = int((d > 0).sum())
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))
