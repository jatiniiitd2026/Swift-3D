"""Aggregate final-validation runs, apply the pre-registered selection rule, and draw figures (CPU only).

Inputs : results/final_validation/<policy>/{runs.jsonl,episodes.csv,manifest.json}
Outputs: results/final_validation/summary/*.csv|json, results/final_validation/figures/*.pdf|png
Rule   : reports/MODEL_SELECTION_PROTOCOL.md
"""
from __future__ import annotations
import csv, json, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np

from evalkit.protocol import PROJECT_ROOT, POLICIES, CANDIDATES, VALIDATION_CATEGORIES, VALIDATION_SEEDS
from evalkit.metrics import bootstrap_ci, sign_test_p

ROOT = PROJECT_ROOT / "results" / "final_validation"
SUM = ROOT / "summary"; FIG = ROOT / "figures"
CATS = ["ccw", "cw", "mixed"]
CAT_LABEL = {"ccw": "CCW (left-turn)", "cw": "CW (mirrored)", "mixed": "Mixed-turn"}
METRICS = ["lap_completion_rate", "crash_rate", "pre_lap_crash_rate", "post_lap_crash_rate",
           "post_lap_crash_given_lap", "timeout_rate", "timeout_no_lap_rate", "gate_frame_crash_rate",
           "pre_lap_gate_frame_crash_rate", "lap_time_mean_s", "lap_time_median_s", "mean_gates_passed",
           "mean_first_lap_progress", "mean_return", "runtime_s"]
LABEL = {"baseline180m": "180M baseline", "ccw190m": "190M CCW-only", "aug190m": "190M CW/CCW aug.",
         "ccw200m": "200M CCW-only", "aug200m": "200M CW/CCW aug.", "noperc180m": "180M no-perception",
         "mirror180m": "180M + mirror wrapper"}
# Okabe-Ito, fixed per entity (never by rank); control lineage = blues, augmented lineage = orange/vermilion
COLOR = {"baseline180m": "#6E6E6E", "ccw190m": "#56B4E9", "ccw200m": "#0072B2", "aug190m": "#E69F00",
         "aug200m": "#D55E00", "noperc180m": "#CC79A7", "mirror180m": "#009E73"}
SHORT = {"baseline180m": "180", "ccw190m": "190C", "aug190m": "190A", "ccw200m": "200C", "aug200m": "200A",
         "noperc180m": "180NP", "mirror180m": "180M"}
KEY = "180 = 180M baseline; 190C/200C = CCW-only control; 190A/200A = CW/CCW augmented"
HATCH = {"baseline180m": "", "ccw190m": "", "ccw200m": "", "aug190m": "//", "aug200m": "//",
         "noperc180m": "..", "mirror180m": "xx"}
CONTRASTS = [("aug190m", "ccw190m", "augmentation effect at 190M (matched steps)"),
             ("aug200m", "ccw200m", "augmentation effect at 200M (matched steps)"),
             ("ccw190m", "baseline180m", "+10M CCW-only training"),
             ("ccw200m", "ccw190m", "+10M further CCW-only training"),
             ("aug200m", "aug190m", "+10M further augmented training"),
             ("baseline180m", "noperc180m", "perception reward (with − without), 180M")]


def load_runs():
    runs, manifests = [], {}
    for pol in POLICIES:
        f = ROOT / pol / "runs.jsonl"
        if f.exists():
            runs += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            m = ROOT / pol / "manifest.json"
            manifests[pol] = json.loads(m.read_text()) if m.exists() else {"incomplete": True}
    return runs, manifests


def nanmean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def per_track(runs):
    g = defaultdict(list)
    for r in runs:
        g[(r["policy"], r["category"], r["track"])].append(r)
    rows = []
    for (pol, cat, tr), rs in sorted(g.items()):
        row = {"policy": pol, "category": cat, "track": Path(tr).stem, "seeds": len(rs),
               "episodes": sum(r["episodes"] for r in rs), "successful_laps": sum(r["successful_laps"] for r in rs)}
        for m in METRICS:
            row[m] = nanmean([r[m] for r in rs])
        rows.append(row)
    return rows


def per_category(runs, tracks):
    out = []
    for pol in POLICIES:
        for cat in CATS:
            tr = [t for t in tracks if t["policy"] == pol and t["category"] == cat]
            if not tr:
                continue
            row = {"policy": pol, "category": cat, "tracks": len(tr), "episodes": sum(t["episodes"] for t in tr),
                   "successful_laps": sum(t["successful_laps"] for t in tr)}
            for m in METRICS:
                vals = [t[m] for t in tr if t[m] is not None]
                row[m] = float(np.mean(vals)) if vals else None
            lc = [t["lap_completion_rate"] for t in tr]
            row["lap_ci95_tracks"] = bootstrap_ci(lc)
            row["lap_sd_tracks"] = float(np.std(lc, ddof=1)) if len(lc) > 1 else None
            cr = [t["crash_rate"] for t in tr]
            row["crash_ci95_tracks"] = bootstrap_ci(cr)
            seed_means = []
            for s in VALIDATION_SEEDS:
                v = [r["lap_completion_rate"] for r in runs if r["policy"] == pol and r["category"] == cat and r["seed"] == s]
                if v:
                    seed_means.append(float(np.mean(v)))
            row["lap_seed_means"] = seed_means
            row["lap_sd_seeds"] = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else None
            out.append(row)
    return out


def pooled_lap_times(pol, cats=CATS):
    f = ROOT / pol / "episodes.csv"
    if not f.exists():
        return {}
    out = defaultdict(list)
    with open(f) as fh:
        for r in csv.DictReader(fh):
            if r["lap_time_s"] and r["category"] in cats:
                out[r["category"]].append(float(r["lap_time_s"]))
    return out


def track_vector(tracks, pol, metric, cats=CATS):
    d = {(t["category"], t["track"]): t[metric] for t in tracks if t["policy"] == pol}
    keys = [(c, Path(p).stem) for c in cats for p in VALIDATION_CATEGORIES[c]]
    return keys, [d.get(k) for k in keys]


def contrasts(tracks):
    rows = []
    for a, b, desc in CONTRASTS:
        for cats, name in [(["ccw"], "ccw"), (["cw"], "cw"), (["mixed"], "mixed"), (CATS, "all30")]:
            _, va = track_vector(tracks, a, "lap_completion_rate", cats)
            _, vb = track_vector(tracks, b, "lap_completion_rate", cats)
            if any(v is None for v in va + vb):
                continue
            d = np.array(va) - np.array(vb)
            lo, hi = bootstrap_ci(d)
            rows.append({"a": a, "b": b, "description": desc, "scope": name, "n_tracks": len(d),
                         "mean_diff_pp": 100 * float(d.mean()), "ci95_lo_pp": 100 * lo, "ci95_hi_pp": 100 * hi,
                         "tracks_improved": int((d > 0).sum()), "tracks_worse": int((d < 0).sum()),
                         "sign_test_p": sign_test_p(d)})
    return rows


def select(cat_rows, tracks):
    """Apply the pre-registered rule exactly as written in reports/MODEL_SELECTION_PROTOCOL.md."""
    info = {}
    for pol in CANDIDATES:
        rows = {r["category"]: r for r in cat_rows if r["policy"] == pol}
        if set(rows) != set(CATS):
            return {"status": "incomplete", "missing": pol}
        lt = pooled_lap_times(pol)
        all_t = [x for c in CATS for x in lt.get(c, [])]
        _, lc30 = track_vector(tracks, pol, "lap_completion_rate")
        # CI for S: resample tracks within each category
        rng = np.random.default_rng(0); boots = []
        per = {c: np.array([t["lap_completion_rate"] for t in tracks if t["policy"] == pol and t["category"] == c]) for c in CATS}
        for _ in range(10000):
            boots.append(np.mean([per[c][rng.integers(0, len(per[c]), len(per[c]))].mean() for c in CATS]))
        info[pol] = {
            "S": float(np.mean([rows[c]["lap_completion_rate"] for c in CATS])),
            "S_ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            **{f"L_{c}": rows[c]["lap_completion_rate"] for c in CATS},
            "pre_lap_crash": float(np.mean([rows[c]["pre_lap_crash_rate"] for c in CATS])),
            "crash": float(np.mean([rows[c]["crash_rate"] for c in CATS])),
            "median_lap_time_s": float(np.median(all_t)) if all_t else None,
            "track_sd": float(np.std(lc30, ddof=1)),
            "step": POLICIES[pol][0],
        }
    ranked = sorted(info, key=lambda p: -info[p]["S"])
    best = info[ranked[0]]["S"]
    tied = [p for p in ranked if best - info[p]["S"] < 0.010]
    trail = [f"Primary: highest S = {ranked[0]} ({100*best:.2f}%). Within 1.0 pp: {tied}"]
    chosen = ranked[0] if len(tied) == 1 else None
    if chosen is None:
        for key, margin, lower_better, desc in [("pre_lap_crash", 0.010, True, "pre-lap crash"),
                                                 ("crash", 0.010, True, "overall crash"),
                                                 ("median_lap_time_s", 0.1, True, "median lap time"),
                                                 ("track_sd", 0.0, True, "across-track SD")]:
            vals = sorted(tied, key=lambda p: info[p][key])
            if info[vals[1]][key] - info[vals[0]][key] > margin or (margin == 0.0 and info[vals[1]][key] != info[vals[0]][key]):
                chosen = vals[0]
                trail.append(f"Tie broken by {desc}: {chosen} ({info[chosen][key]:.4f} vs next {info[vals[1]][key]:.4f})")
                break
            trail.append(f"{desc} does not separate tied candidates by the required margin")
        if chosen is None:
            order = ["baseline180m", "ccw190m", "aug190m", "ccw200m", "aug200m"]
            chosen = min(tied, key=order.index)
            trail.append(f"Fallback: fewest training steps -> {chosen}")
    return {"status": "complete", "selected": chosen, "ranking": ranked, "trail": trail, "candidates": info}


# ------------------------------------------------------------------ figures
def figures(cat_rows, tracks, contr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "errorbar.capsize": 2})
    FIG.mkdir(parents=True, exist_ok=True)
    have = [p for p in POLICIES if any(r["policy"] == p for r in cat_rows)]
    C = {(r["policy"], r["category"]): r for r in cat_rows}

    def save(fig, name):
        fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=200); plt.close(fig)

    def grouped(metric, ci_key, ylabel, name, pols, title):
        fig, ax = plt.subplots(figsize=(6.5, 2.9))
        w = 0.8 / len(pols)
        for i, p in enumerate(pols):
            xs, ys, lo, hi = [], [], [], []
            for j, c in enumerate(CATS):
                r = C.get((p, c))
                if not r:
                    continue
                xs.append(j - 0.4 + w * (i + 0.5)); ys.append(100 * r[metric])
                if ci_key:
                    lo.append(100 * (r[metric] - r[ci_key][0])); hi.append(100 * (r[ci_key][1] - r[metric]))
            ax.bar(xs, ys, w * 0.92, color=COLOR[p], hatch=HATCH[p], edgecolor="white", linewidth=0.5, label=LABEL[p],
                   yerr=[lo, hi] if ci_key else None, error_kw={"elinewidth": 0.8, "ecolor": "#333"})
        ax.set_xticks(range(len(CATS))); ax.set_xticklabels([CAT_LABEL[c] for c in CATS])
        ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=9.5)
        ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        save(fig, name)

    cands = [p for p in CANDIDATES if p in have]
    grouped("lap_completion_rate", "lap_ci95_tracks", "First-lap completion (%)", "fig1_lap_completion_by_category", cands,
            "First-lap completion by policy and course category (mean over 10 tracks; 95% bootstrap CI over tracks)")
    grouped("crash_rate", "crash_ci95_tracks", "Episode crash rate (%)", "fig2_crash_rate_by_category", cands,
            "Overall crash rate by policy and course category (95% bootstrap CI over tracks)")

    # crash decomposition: pre-lap vs post-lap (stacked) per category
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6), sharey=True)
    for ax, c in zip(axs, CATS):
        for i, p in enumerate(cands):
            r = C.get((p, c))
            if not r:
                continue
            ax.bar(i, 100 * r["pre_lap_crash_rate"], 0.7, color=COLOR[p], edgecolor="white")
            ax.bar(i, 100 * r["post_lap_crash_rate"], 0.7, bottom=100 * r["pre_lap_crash_rate"], color=COLOR[p],
                   alpha=0.4, hatch="//", edgecolor="white")
        ax.set_xticks(range(len(cands))); ax.set_xticklabels([SHORT[p] for p in cands], fontsize=7.5)
        ax.set_title(CAT_LABEL[c], fontsize=9)
    axs[0].set_ylabel("% of episodes")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="#888", label="pre-lap crash (solid)"),
                        Patch(facecolor="#888", alpha=0.4, hatch="//", label="post-lap crash (light, hatched)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.10), fontsize=7.5)
    fig.text(0.5, -0.15, KEY, ha="center", fontsize=7)
    save(fig, "fig2b_crash_decomposition")

    # heatmap per track
    pols = [p for p in POLICIES if p in have and p != "mirror180m"]
    keys = [(c, Path(t).stem) for c in CATS for t in VALIDATION_CATEGORIES[c]]
    M = np.full((len(pols), len(keys)), np.nan)
    for i, p in enumerate(pols):
        _, v = track_vector(tracks, p, "lap_completion_rate")
        M[i] = [np.nan if x is None else 100 * x for x in v]
    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(pols) + 1.2))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(pols))); ax.set_yticklabels([LABEL[p] for p in pols], fontsize=7.5)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([k[1][-2:] for k in keys], fontsize=6.5)
    for b in (9.5, 19.5):
        ax.axvline(b, color="white", lw=2)
    for j, c in enumerate(CATS):
        ax.text(10 * j + 4.5, -0.9, CAT_LABEL[c], ha="center", fontsize=8)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if M[i, j] > 55 else "#222")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label="lap completion (%)")
    ax.set_xlabel("validation track id")
    save(fig, "fig3_per_track_heatmap")

    # lap-time distributions
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6), sharey=True)
    for ax, c in zip(axs, CATS):
        data, labs, cols = [], [], []
        for p in cands:
            t = pooled_lap_times(p, [c]).get(c, [])
            if t:
                data.append(t); labs.append(SHORT[p]); cols.append(COLOR[p])
        if data:
            bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops={"color": "black"})
            for patch, col in zip(bp["boxes"], cols):
                patch.set_facecolor(col); patch.set_alpha(0.75)
            ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs, fontsize=6.5)
        ax.set_title(CAT_LABEL[c], fontsize=9)
    axs[0].set_ylabel("successful first-lap time (s)")
    fig.text(0.5, -0.04, KEY + " (completed laps only; whiskers 1.5 IQR)", ha="center", fontsize=7)
    save(fig, "fig4_lap_time_distributions")

    # directional generalisation: CCW vs CW per policy
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for p in [q for q in have if q != "mirror180m"]:
        if (p, "ccw") in C and (p, "cw") in C:
            x, y = 100 * C[(p, "ccw")]["lap_completion_rate"], 100 * C[(p, "cw")]["lap_completion_rate"]
            ax.scatter(x, y, s=45, color=COLOR[p], edgecolor="white", zorder=3, label=LABEL[p])
    if ("mirror180m", "cw") in C and ("baseline180m", "ccw") in C:
        ax.scatter(100 * C[("baseline180m", "ccw")]["lap_completion_rate"], 100 * C[("mirror180m", "cw")]["lap_completion_rate"],
                   s=60, marker="D", color=COLOR["mirror180m"], edgecolor="white", zorder=3,
                   label="180M direction-aware\n(CCW raw, CW mirrored)")
    lim = ax.get_xlim()[1] if ax.collections else 60
    ax.plot([0, 100], [0, 100], color="#999", lw=0.8, ls="--"); ax.set_xlim(0, max(lim, 10) * 1.1); ax.set_ylim(0, max(lim, 10) * 1.1)
    ax.set_xlabel("CCW lap completion (%)"); ax.set_ylabel("CW lap completion (%)")
    ax.set_title("Directional generalisation (dashed: CW = CCW)", loc="left", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left")
    save(fig, "fig5_directional_generalisation")

    # training step vs validation performance
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.4), sharey=True)
    for ax, c in zip(axs, CATS):
        for lineage, pts, mk in [("CCW-only control", ["baseline180m", "ccw190m", "ccw200m"], "o"),
                                 ("CW/CCW augmented", ["baseline180m", "aug190m", "aug200m"], "s")]:
            xs, ys, lo, hi = [], [], [], []
            for p, step in zip(pts, (180, 190, 200)):
                if (p, c) in C:
                    r = C[(p, c)]; xs.append(step); ys.append(100 * r["lap_completion_rate"])
                    lo.append(100 * (r["lap_completion_rate"] - r["lap_ci95_tracks"][0])); hi.append(100 * (r["lap_ci95_tracks"][1] - r["lap_completion_rate"]))
            col = COLOR["ccw200m"] if mk == "o" else COLOR["aug200m"]
            ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, color=col, lw=1.6, ms=5, label=lineage)
        ax.set_xticks([180, 190, 200]); ax.set_xlabel("training steps (M)"); ax.set_title(CAT_LABEL[c], fontsize=9)
    axs[0].set_ylabel("lap completion (%)")
    axs[0].legend(fontsize=6.5, loc="lower left")
    save(fig, "fig6_training_steps_vs_validation")

    # perception ablation
    if all(("noperc180m", c) in C for c in CATS):
        grouped("lap_completion_rate", "lap_ci95_tracks", "First-lap completion (%)", "fig7_perception_ablation",
                ["baseline180m", "noperc180m"], "Perception-reward ablation at 180M (identical protocol)")

    # mirror wrapper
    if ("mirror180m", "cw") in C:
        fig, ax = plt.subplots(figsize=(4.5, 2.6))
        bars = [("baseline180m", "ccw", "180M on CCW\n(reference)"), ("baseline180m", "cw", "180M on CW\n(unwrapped)"),
                ("mirror180m", "cw", "180M + mirror\nwrapper on CW"), ("aug190m", "cw", "190M aug.\non CW"),
                ("aug200m", "cw", "200M aug.\non CW")]
        bars = [b for b in bars if (b[0], b[1]) in C]
        for i, (p, c, lab) in enumerate(bars):
            r = C[(p, c)]
            ax.bar(i, 100 * r["lap_completion_rate"], 0.65, color=COLOR[p], hatch=HATCH[p], edgecolor="white",
                   yerr=[[100 * (r["lap_completion_rate"] - r["lap_ci95_tracks"][0])], [100 * (r["lap_ci95_tracks"][1] - r["lap_completion_rate"])]])
        ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[2] for b in bars], fontsize=6.5)
        ax.set_ylabel("lap completion (%)"); ax.set_title("Mirrored-inference wrapper (CW tracks only)", loc="left", fontsize=9)
        save(fig, "fig8_mirror_wrapper")

    # paired contrasts forest plot
    rows = [r for r in contr if r["scope"] in CATS]
    if rows:
        fig, ax = plt.subplots(figsize=(6.5, 0.22 * len(rows) + 0.8))
        for i, r in enumerate(rows):
            col = {"ccw": "#0072B2", "cw": "#D55E00", "mixed": "#009E73"}[r["scope"]]
            ax.errorbar(r["mean_diff_pp"], i, xerr=[[r["mean_diff_pp"] - r["ci95_lo_pp"]], [r["ci95_hi_pp"] - r["mean_diff_pp"]]],
                        fmt="o", color=col, ms=4)
        ax.axvline(0, color="#666", lw=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{LABEL[r['a']]} − {LABEL[r['b']]} [{r['scope']}]" for r in rows], fontsize=6.5)
        ax.invert_yaxis(); ax.set_xlabel("paired difference in lap completion (pp), 95% bootstrap CI over 10 tracks")
        save(fig, "fig9_paired_contrasts")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, tuple)) else v) for k, v in r.items()})


def main():
    SUM.mkdir(parents=True, exist_ok=True)
    runs, manifests = load_runs()
    tracks = per_track(runs)
    cats = per_category(runs, tracks)
    contr = contrasts(tracks)
    sel = select(cats, tracks)
    write_csv(SUM / "per_run.csv", runs)
    write_csv(SUM / "per_track.csv", tracks)
    write_csv(SUM / "per_category.csv", cats)
    write_csv(SUM / "paired_contrasts.csv", contr)
    (SUM / "summary.json").write_text(json.dumps({"per_category": cats, "paired_contrasts": contr, "selection": sel,
                                                  "manifests": manifests}, indent=2))
    (SUM / "selection.json").write_text(json.dumps(sel, indent=2))
    figures(cats, tracks, contr)
    print(f"{'policy':<14}{'cat':<7}{'lap%':>7}{'CI95':>16}{'seedSD':>7}{'crash%':>8}{'pre%':>7}{'post%':>7}{'post|lap':>9}{'tmo%':>6}{'frame%':>7}{'medT':>6}")
    for r in cats:
        f = lambda x: "-" if x is None else f"{100*x:.1f}"
        print(f"{r['policy']:<14}{r['category']:<7}{100*r['lap_completion_rate']:7.2f}"
              f"  [{100*r['lap_ci95_tracks'][0]:5.1f},{100*r['lap_ci95_tracks'][1]:5.1f}]"
              f"{f(r['lap_sd_seeds']):>7}{100*r['crash_rate']:8.1f}{100*r['pre_lap_crash_rate']:7.1f}{100*r['post_lap_crash_rate']:7.1f}"
              f"{f(r['post_lap_crash_given_lap']):>9}{100*r['timeout_rate']:6.1f}{100*r['gate_frame_crash_rate']:7.1f}"
              f"{(r['lap_time_median_s'] or float('nan')):6.2f}")
    print()
    for r in contr:
        print(f"{r['a']:>12} - {r['b']:<12} {r['scope']:<6} {r['mean_diff_pp']:+6.2f}pp [{r['ci95_lo_pp']:+6.2f},{r['ci95_hi_pp']:+6.2f}] "
              f"better {r['tracks_improved']}/{r['n_tracks']} p={r['sign_test_p']:.3f}")
    print("\nSELECTION:", json.dumps({k: sel[k] for k in sel if k != "candidates"}, indent=1))


if __name__ == "__main__":
    main()
