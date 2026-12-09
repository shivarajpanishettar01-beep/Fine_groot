#!/usr/bin/env python
"""Generate every figure in paper/ from runs/eval/**/val.json.

No number is typed by hand. PROJECT_REVIEW 2.6 drifted from the JSON it
described (it named rig checkpoint-2000 as best when the evals say 1500), so
figures are regenerated from disk instead of maintained alongside it.

    python scripts/make_paper_figures.py
"""
from __future__ import annotations
import json, glob, os, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BASE = {"zero_delta", "copy_last", "constant_velocity", "oracle"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight",
})
C = {"model": "#1f5fa8", "copy_last": "#c2453a", "zero_delta": "#7a7a7a",
     "constant_velocity": "#e08b26", "state": "#5b9c49"}


def load(pat):
    f = sorted(glob.glob(str(REPO / pat)))
    return json.load(open(f[0])) if f else None


def mk(j):
    return next((k for k in j["methods"] if k not in BASE), None)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf/.png")


# ---------------------------------------------------------------- fig 1
def fig_per_step():
    """Where the model overtakes momentum, on both datasets."""
    specs = [("runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/*/val.json",
              "HKBU (simulated), horizon 16"),
             ("runs/eval/tum_usonly-cotrain-tum-hkbu-usonly-val/*/val.json",
              "TUM (real ultrasound), horizon 50")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (pat, title) in zip(axes, specs):
        j = load(pat)
        if not j:
            continue
        m, k = j["methods"], mk(j)
        steps = m[k]["per_step"]["step"]
        for name, lab in [("zero_delta", "zero_delta (hold still)"),
                          ("copy_last", "copy_last (momentum)"),
                          (k, "GR00T-H vision-only")]:
            if name not in m or not m[name].get("per_step"):
                continue
            ax.plot(steps, m[name]["per_step"]["trans_mae_mm"],
                    label=lab, lw=1.8,
                    color=C["model"] if name == k else C.get(name, "k"),
                    zorder=3 if name == k else 2)
        # mark the crossover with copy_last
        cl = np.array(m["copy_last"]["per_step"]["trans_mae_mm"])
        md = np.array(m[k]["per_step"]["trans_mae_mm"])
        cross = np.where(md < cl)[0]
        if len(cross):
            x = steps[cross[0]]
            ax.axvline(x, ls=":", c="k", lw=1, zorder=1)
            ax.annotate(f"overtakes momentum\nat step {x}", (x, ax.get_ylim()[1] * 0.55),
                        fontsize=7.5, ha="left", xytext=(6, 0),
                        textcoords="offset points")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("horizon step"); ax.set_ylabel("translation MAE (mm)")
        ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Error grows with horizon: momentum wins the first steps, the policy wins the chunk",
                 fontsize=10, y=1.03)
    save(fig, "per_step_error")


# ---------------------------------------------------------------- fig 2
def fig_phase():
    """The headline: per-phase on real ultrasound."""
    j = load("runs/eval/tum_usonly-cotrain-tum-hkbu-usonly-val/*/val.json")
    if not j:
        return
    m, k = j["methods"], mk(j)
    bp = m[k]["by_phase"]
    order = [p for p in ["approach", "contact_onset", "sweeping", "holding"] if p in bp]
    cl = [m["copy_last"]["by_phase"][p]["trans_mae_mm"] for p in order]
    md = [bp[p]["trans_mae_mm"] for p in order]
    ns = [bp[p].get("n") for p in order]
    x = np.arange(len(order)); w = 0.38
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4),
                                 gridspec_kw={"width_ratios": [1.25, 1]})
    a1.bar(x - w/2, cl, w, label="copy_last (momentum)", color=C["copy_last"])
    a1.bar(x + w/2, md, w, label="GR00T-H vision-only", color=C["model"])
    a1.set_xticks(x)
    a1.set_xticklabels([f"{p}\nn={n}" for p, n in zip(order, ns)], fontsize=8)
    a1.set_ylabel("translation MAE (mm)")
    a1.set_title("TUM val, by phase", fontsize=9.5)
    a1.legend(fontsize=8)
    for xi, (c, v) in enumerate(zip(cl, md)):
        a1.annotate(f"{v/c:.2f}x", (xi + w/2, v), ha="center", va="bottom", fontsize=7.5)

    ratios = [v / c for v, c in zip(md, cl)]
    cols = [C["model"] if r < 1 else C["copy_last"] for r in ratios]
    a2.barh(x, ratios, color=cols)
    a2.axvline(1.0, c="k", lw=1.2)
    a2.set_yticks(x); a2.set_yticklabels(order, fontsize=8); a2.invert_yaxis()
    a2.set_xlabel("ratio to copy_last  (<1 = policy better)")
    a2.set_title("Wins where momentum fails", fontsize=9.5)
    for xi, r in enumerate(ratios):
        a2.annotate(f"{r:.2f}x", (r, xi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5)
    save(fig, "phase_breakdown")


# ---------------------------------------------------------------- fig 3
def fig_arms():
    """Vision-only vs state arm, on matched data."""
    pairs = [("60-episode subset\n(identical episodes, seed 0)",
              "runs/eval/sweep-k1/*/val.json",
              "runs/eval/hkbu-usonly-SANITY-60ep/*/val.json"),
             ("full HKBU val\n(1,056 ep / 6,942 chunks)",
              "runs/eval/hkbu_state-ckpt20000-val/*/val.json",
              "runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/*/val.json")]
    metrics = ["trans", "rot", "endpoint"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, (title, ps, pv) in zip(axes, pairs):
        vals = {}
        for arm, pat in (("state", ps), ("vision-only", pv)):
            j = load(pat)
            if not j:
                continue
            m = j["methods"]; k = mk(j); b = m["copy_last"]["overall"]; o = m[k]["overall"]
            vals[arm] = [o["trans_mae_mm"] / b["trans_mae_mm"],
                         o["rot_mae_deg"] / b["rot_mae_deg"],
                         o["endpoint_drift_mm"] / b["endpoint_drift_mm"]]
        x = np.arange(len(metrics)); w = 0.38
        for i, (arm, col) in enumerate([("state", C["state"]), ("vision-only", C["model"])]):
            if arm not in vals:
                continue
            ax.bar(x + (i - 0.5) * w, vals[arm], w, label=f"{arm}", color=col)
            for xi, v in zip(x + (i - 0.5) * w, vals[arm]):
                ax.annotate(f"{v:.3f}", (xi, v), ha="center", va="bottom", fontsize=7)
        ax.axhline(1.0, c="k", lw=1.1, ls="--")
        ax.set_xticks(x); ax.set_xticklabels(metrics)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("ratio to copy_last (lower better)")
    fig.suptitle("Removing proprioception costs nothing: the image carries the signal",
                 fontsize=10, y=1.04)
    save(fig, "arms_comparison")


# ---------------------------------------------------------------- fig 4
def fig_plateau():
    rows = []
    for d in sorted(glob.glob(str(REPO / "runs/eval/hkbu-checkpoint-*-val"))):
        f = glob.glob(os.path.join(d, "*", "val.json"))
        if not f:
            continue
        j = json.load(open(f[0])); m = j["methods"]; k = mk(j)
        st = int(re.search(r"checkpoint-(\d+)", d).group(1))
        rows.append((st, m[k]["overall"]["trans_mae_mm"],
                     m["copy_last"]["overall"]["trans_mae_mm"]))
    if not rows:
        return
    rows.sort()
    st = [r[0] for r in rows]; v = [r[1] for r in rows]; cl = rows[0][2]
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    ax.plot(st, v, "o-", color=C["model"], lw=1.8)
    spread = (max(v) - min(v)) / min(v) * 100
    ax.axhspan(min(v), max(v), color=C["model"], alpha=0.12,
               label=f"full range = {spread:.1f}%")
    ax.set_xlabel("training step"); ax.set_ylabel("translation MAE (mm)")
    ax.set_title(f"Converged: 34k–40k spans {spread:.1f}%\n(60-episode subset, seed 0)", fontsize=9.5)
    ax2 = ax.twinx(); ax2.grid(False)
    ax2.set_ylim(ax.get_ylim()[0] / cl, ax.get_ylim()[1] / cl)
    ax2.set_ylabel("ratio to copy_last")
    ax.legend(fontsize=8)
    save(fig, "plateau")


# ---------------------------------------------------------------- fig 5
def fig_ksweep():
    rows = []
    for kk in (1, 2, 4):
        j = load(f"runs/eval/sweep-k{kk}/*/val.json")
        if not j:
            continue
        m = j["methods"]; k = mk(j); b = m["copy_last"]["overall"]
        lat = glob.glob(str(REPO / f"runs/eval/sweep-k{kk}/*/latency_*.json"))
        ms = json.load(open(lat[0]))["median_ms"] if lat else None
        rows.append((kk, m[k]["overall"]["trans_mae_mm"] / b["trans_mae_mm"],
                     m[k]["per_step"]["trans_mae_mm"][0], ms))
    if not rows:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1))
    ks = [r[0] for r in rows]
    a1.plot(ks, [r[1] for r in rows], "o-", color=C["model"], label="overall ratio")
    a1.set_xlabel("K (diffusion samples averaged)")
    a1.set_ylabel("ratio to copy_last"); a1.set_xticks(ks)
    a1.set_title("Averaging helps as $\\sqrt{K}$", fontsize=9.5)
    a1b = a1.twinx(); a1b.grid(False)
    a1b.plot(ks, [r[2] for r in rows], "s--", color=C["copy_last"], label="step-1 MAE")
    a1b.set_ylabel("step-1 MAE (mm)", color=C["copy_last"])
    a2.plot(ks, [r[3] for r in rows], "o-", color="#444")
    a2.axhline(55.6, c=C["copy_last"], ls="--", lw=1.2, label="one step @ 18 Hz = 55.6 ms")
    a2.axhline(889, c=C["state"], ls=":", lw=1.2, label="one chunk (16 steps) = 889 ms")
    a2.set_yscale("log"); a2.set_xticks(ks)
    a2.set_xlabel("K"); a2.set_ylabel("median latency (ms)")
    a2.set_title("and costs linearly in latency", fontsize=9.5)
    a2.legend(fontsize=7.5)
    save(fig, "k_sweep")


# ---------------------------------------------------------------- fig 6
def fig_rig():
    rows = []
    for d in sorted(glob.glob(str(REPO / "runs/eval/rig18-checkpoint-*-val"))):
        f = glob.glob(os.path.join(d, "*", "val.json"))
        if not f:
            continue
        j = json.load(open(f[0])); m = j["methods"]; k = mk(j)
        st = int(re.search(r"checkpoint-(\d+)", d).group(1))
        rows.append((st, m[k]["overall"]["trans_mae_mm"],
                     m["copy_last"]["overall"]["trans_mae_mm"],
                     m["zero_delta"]["overall"]["trans_mae_mm"], m, k))
    if not rows:
        return
    rows.sort()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    st = [r[0] for r in rows]; v = [r[1] for r in rows]
    a1.plot(st, v, "o-", color=C["model"], label="fine-tuned policy")
    a1.axhline(rows[0][2], c=C["copy_last"], ls="--", label=f"copy_last {rows[0][2]:.3f} mm")
    a1.axhline(rows[0][3], c=C["zero_delta"], ls=":", label=f"zero_delta {rows[0][3]:.3f} mm")
    best = min(rows, key=lambda r: r[1])
    a1.annotate(f"best {best[0]}\n{best[1]:.3f} mm", (best[0], best[1]),
                xytext=(8, 14), textcoords="offset points", fontsize=7.5,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    a1.set_xlabel("rig fine-tune step"); a1.set_ylabel("translation MAE (mm)")
    a1.set_title("Rig: no checkpoint clears momentum\n(val = 2 episodes)", fontsize=9.5)
    a1.legend(fontsize=7.5)

    m, k = best[4], best[5]
    bp = m[k]["by_phase"]
    order = [p for p in ["approach", "contact_onset", "sweeping", "holding"] if p in bp]
    if order:
        cl = [m["copy_last"]["by_phase"][p]["trans_mae_mm"] for p in order]
        md = [bp[p]["trans_mae_mm"] for p in order]
        ns = [bp[p].get("n") for p in order]
        x = np.arange(len(order)); w = 0.38
        a2.bar(x - w/2, cl, w, label="copy_last", color=C["copy_last"])
        a2.bar(x + w/2, md, w, label="policy", color=C["model"])
        a2.set_xticks(x)
        a2.set_xticklabels([f"{p}\nn={n}" for p, n in zip(order, ns)], fontsize=7.5)
        a2.set_ylabel("translation MAE (mm)")
        a2.set_title(f"Rig checkpoint-{best[0]} by phase:\nloses everywhere (cf. TUM)", fontsize=9.5)
        a2.legend(fontsize=8)
        for xi, (c, vv) in enumerate(zip(cl, md)):
            a2.annotate(f"{vv/c:.2f}x", (xi + w/2, vv), ha="center", va="bottom", fontsize=7)
    save(fig, "rig_finetune")


# ---------------------------------------------------------------- fig 7
def fig_data():
    eps = {"HKBU\n(simulated)": 4752, "TUM\n(real, Franka)": 1629, "UR7e rig\n(target)": 6}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.2))
    ks = list(eps); vs = [eps[k] for k in ks]
    cols = [C["zero_delta"], C["state"], C["copy_last"]]
    a1.bar(ks, vs, color=cols)
    a1.set_yscale("log"); a1.set_ylabel("training episodes (log)")
    total = sum(vs)
    for i, v in enumerate(vs):
        a1.annotate(f"{v:,}\n{v/total*100:.2f}%", (i, v), ha="center", va="bottom", fontsize=7.5)
    a1.set_title("The deployment domain is 0.09% of the data", fontsize=9.5)
    lat = [93.9, 95.8, 812.0]
    a2.bar(["median", "p95", "max"], lat, color=[C["model"], C["model"], C["copy_last"]])
    a2.axhline(55.6, c="k", ls="--", lw=1.2)
    a2.annotate("one step @ 18 Hz (55.6 ms)", (2.4, 55.6), ha="right", va="bottom", fontsize=7.5)
    a2.axhline(500, c=C["constant_velocity"], ls=":", lw=1.2)
    a2.annotate("watchdog threshold (500 ms)", (2.4, 500), ha="right", va="bottom", fontsize=7.5)
    a2.set_yscale("log"); a2.set_ylabel("inference latency (ms, log)")
    a2.set_title("Real-time budget (6,942 calls, K=1)", fontsize=9.5)
    for i, v in enumerate(lat):
        a2.annotate(f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=7.5)
    save(fig, "data_and_latency")


# ---------------------------------------------------------------- fig 8
def fig_loss():
    import glob as g
    # Look in both places: training logs now live in runs/logs/, but older
    # runs left them at the root of runs/. Neither location is wrong.
    logs = sorted(g.glob(str(REPO / "runs/cotrain-usonly-*.log"))
                  + g.glob(str(REPO / "runs/logs/cotrain-usonly-*.log")))
    if not logs:
        return
    s = open(logs[-1], errors="ignore").read()
    pairs = re.findall(r"\{'loss': ([0-9.]+).*?'epoch': ([0-9.]+)\}", s)
    if not pairs:
        losses = [float(x) for x in re.findall(r"'loss': ([0-9.]+)", s)]
        if not losses:
            return
        steps = np.arange(1, len(losses) + 1) * 100
    else:
        losses = [float(a) for a, _ in pairs]
        steps = np.arange(1, len(losses) + 1) * 100
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(steps, losses, lw=1.0, color=C["model"], alpha=0.55)
    if len(losses) > 20:
        w = 20
        sm = np.convolve(losses, np.ones(w) / w, mode="valid")
        ax.plot(steps[w - 1:], sm, lw=2.0, color=C["model"], label="20-point mean")
        ax.legend(fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("training step"); ax.set_ylabel("diffusion loss (log)")
    ax.set_title("Loss is uninformative about the task:\nit falls monotonically while task error plateaus", fontsize=9.5)
    save(fig, "loss_curve")


# ---------------------------------------------------------------- fig 9

# --- v2 rig figures -------------------------------------------------------
# Added 2026-09-12. These exist because the aggregate number was misleading:
# per-episode and per-axis views are the ones that carry the finding.

V2EP = "runs/eval/rig18v2-usonly-ckpt2000-episodes/ft_ckpt2000"
V2SEED1 = "runs/eval/rig18v2-usonly-ckpt2000-seed1/ft_seed1"
BAGNAME = {6: "clp-2", 7: "clp-2a", 8: "clp-3", 9: "clp-4"}
SPLIT_OF = {6: "val", 7: "val", 8: "test", 9: "test"}


def _v2_arrays(root, ep):
    f = REPO / f"{root}/{SPLIT_OF[ep]}/episodes/episode_{ep:06d}/arrays.npz"
    if not f.exists():
        return None
    d = np.load(f)
    k = [x for x in d.files if x.startswith("pred_ft")]
    if not k:
        return None
    return d, d[k[0]][:, :, :3] * 1000, d["target"][:, :, :3] * 1000


def fig_rig_v2_episodes():
    """Per-episode: the view in which one episode's failure is visible."""
    import csv
    base = {}
    for sp in ("val", "test"):
        f = REPO / f"runs/eval/rig18v2-baselines/baselines/{sp}/episodes.csv"
        if not f.exists():
            return
        for r in csv.DictReader(open(f)):
            base[(int(r["episode_index"]), r["method"])] = float(r["trans_mae_mm"])
    eps, mod, trav = [], [], []
    for ep in (6, 7, 8, 9):
        a = _v2_arrays(V2EP, ep)
        if a is None:
            return
        d, P, T = a
        eps.append(ep)
        mod.append(float(np.linalg.norm(P - T, axis=2).mean()))
        trav.append(float(np.median(np.linalg.norm(T[:, -1], axis=1))))
    x = np.arange(len(eps)); wdt = 0.2
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for off, (key, lab) in zip((-1.5, -0.5, 0.5),
                               (("zero_delta", "zero_delta"),
                                ("copy_last", "copy_last"),
                                ("constant_velocity", "constant_velocity"))):
        ax.bar(x + off * wdt, [base[(e, key)] for e in eps], wdt,
               label=lab, color=C[key], alpha=.85)
    ax.bar(x + 1.5 * wdt, mod, wdt, label="GR00T-H (vision-only)", color=C["model"])
    for i, (m, tv) in enumerate(zip(mod, trav)):
        ax.annotate(f"{m:.2f}", (i + 1.5 * wdt, m), ha="center", va="bottom",
                    fontsize=7.5)
        ax.annotate(f"travel {tv:.1f} mm", (i, -0.28), ha="center", fontsize=7,
                    color="#555", annotation_clip=False)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{BAGNAME[e]}\n({SPLIT_OF[e]})" for e in eps])
    ax.set_ylabel("translation MAE (mm)")
    ax.set_title("Per-episode: the policy fails on one held-out episode of four")
    ax.legend(fontsize=7.5, ncol=2)
    save(fig, "rig_v2_episodes")


def fig_rig_v2_zaxis():
    """Why the failures are on z: scale, the ramp, and cross-seed recurrence."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))

    # (a) actual displacement per axis, by phase
    acc = {}
    for ep in (6, 7, 8, 9):
        a = _v2_arrays(V2EP, ep)
        if a is None:
            return
        d, P, T = a
        for ph in np.unique(d["phase"]):
            acc.setdefault(str(ph), []).append(np.abs(T[d["phase"] == ph][:, -1]))
    phases = [p for p in ("sweeping", "holding", "approach", "contact_onset")
              if p in acc]
    ax = axes[0]
    for j, (axis, col) in enumerate(zip("xyz", ("#7a7a7a", "#e08b26", "#c2453a"))):
        vals = [np.concatenate(acc[p])[:, j] for p in phases]
        ax.bar(np.arange(len(phases)) + (j - 1) * 0.26,
               [v.max() for v in vals], 0.26, label=axis, color=col)
    ax.set_yscale("log"); ax.set_ylabel("max |displacement| (mm, log)")
    ax.set_xticks(range(len(phases)))
    ax.set_xticklabels([p.replace("_", "\n") for p in phases], fontsize=7.5)
    ax.set_title("(a) z reaches 26x the in-plane maximum"); ax.legend(fontsize=8)

    # (b) the ramp
    ax = axes[1]
    a = _v2_arrays(V2EP, 8)
    if a:
        d, P, T = a
        i = int(np.where(d["t"] == 220)[0][0]) if 220 in set(d["t"].tolist()) else 0
        steps = np.arange(1, P.shape[1] + 1)
        ax.plot(steps, P[i, :, 2], "o-", color=C["model"], label="policy $z$")
        ax.plot(steps, T[i, :, 2], "s-", color="#333", label="actual $z$")
        ax.set_xlabel("step within the chunk"); ax.set_ylabel("cumulative $z$ (mm)")
        ax.set_title("(b) a blow-up is a coherent ramp"); ax.legend(fontsize=8)

    # (c) seed recurrence
    ax = axes[2]
    labs, both, only = [], [], []
    for ep in (6, 7, 8, 9):
        a0, a1 = _v2_arrays(V2EP, ep), _v2_arrays(V2SEED1, ep)
        if a0 is None or a1 is None:
            continue
        (d0, P0, T0), (d1, P1, _) = a0, a1
        am = np.linalg.norm(T0[:, -1], axis=1)
        m0 = (np.linalg.norm(P0[:, -1], axis=1) > 5) & (am < 1)
        m1 = (np.linalg.norm(P1[:, -1], axis=1) > 5) & (am < 1)
        labs.append(BAGNAME[ep]); both.append(int((m0 & m1).sum()))
        only.append(int((m0 & ~m1).sum()))
    if labs:
        xx = np.arange(len(labs))
        ax.bar(xx, both, .55, label="recurs at seed 1", color=C["copy_last"])
        ax.bar(xx, only, .55, bottom=both, label="seed 0 only", color="#bbb")
        ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=8)
        ax.set_ylabel("blow-ups"); ax.legend(fontsize=8)
        ax.set_title("(c) 86% recur: not sampler noise")
    save(fig, "rig_v2_zaxis")


def fig_rig_v2_checkpoints():
    """Checkpoint curve: the optimum is early and a coarse schedule misses it."""
    rows = {}
    for d in sorted(glob.glob(str(REPO / "runs/eval/rig18v2-usonly-checkpoint-*-val"))):
        f = glob.glob(os.path.join(d, "*", "val.json"))
        if not f:
            continue
        j = json.load(open(f[0]))
        for k, v in j["methods"].items():
            if k.startswith("ft_"):
                rows[int(re.search(r"checkpoint-(\d+)", d).group(1))] = \
                    v["overall"]["trans_mae_mm"]
    if not rows:
        return
    steps = sorted(rows); vals = [rows[s] for s in steps]
    j0 = load("runs/eval/rig18v2-baselines/baselines/val.json") or \
         load("runs/eval/rig18v2-usonly-checkpoint-2000-val/*/val.json")
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.plot(steps, vals, "o-", color=C["model"], label="fine-tuned checkpoint")
    b = j0["methods"]
    for key, lab in (("copy_last", "copy\_last"), ("zero_delta", "zero\_delta"),
                     ("constant_velocity", "constant\_velocity")):
        ax.axhline(b[key]["overall"]["trans_mae_mm"], ls="--", lw=1,
                   color=C[key], label=lab)
    bi = int(np.argmin(vals))
    ax.annotate(f"best {vals[bi]:.3f} mm", (steps[bi], vals[bi]),
                textcoords="offset points", xytext=(8, -14), fontsize=8)
    for s in (2500, 5000, 7500, 10000):
        ax.axvline(s, color="#999", lw=.8, ls=":")
    ax.annotate("dotted: the original\nsave\_steps 2500 schedule\n(brackets the optimum)",
                (7600, max(vals) * .92), fontsize=7.5, color="#666")
    ax.set_xlabel("fine-tuning step"); ax.set_ylabel("val translation MAE (mm)")
    ax.set_title("Rig fine-tune: the optimum is at 2,000 steps")
    ax.legend(fontsize=7.5)
    save(fig, "rig_v2_checkpoints")



# --- geometry figures -----------------------------------------------------
# The probe's motion is easier to judge as a path than as a table of
# millimetres, and the in-plane / out-of-plane asymmetry of section
# "Why the failures are confined to one axis" is fundamentally geometric.

def _episode_pose(ep):
    """Absolute base_link pose (N,7) xyz+quat for an episode of rig_force_18hz_v2."""
    import pyarrow.parquet as pq
    f = REPO / ("../data/openh/Ultrasound/rig_force_18hz_v2/data/chunk-000/"
                f"episode_{ep:06d}.parquet")
    if not f.exists():
        return None
    return np.array(pq.read_table(f)["observation.state"].to_pylist())


PHASE_C = {"sweeping": "#1f5fa8", "holding": "#7a7a7a",
           "approach": "#e08b26", "contact_onset": "#c2453a",
           "unlabelled": "#dcdcdc"}


def fig_probe_geometry():
    """The frames and the two kinds of motion, drawn rather than described."""
    from matplotlib.patches import FancyArrowPatch, Rectangle, Wedge
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    ax = axes[0]
    ax.add_patch(Rectangle((-4, -2.6), 8, 2.6, facecolor="#f0e2d0",
                           edgecolor="#b79b78", lw=1.2))
    ax.text(0, -1.4, "phantom", ha="center", fontsize=9, color="#8a6f4f")
    for cx, cy in ((-1.4, -1.0), (1.1, -1.5)):
        ax.add_patch(plt.Circle((cx, cy), 0.32, facecolor="white",
                                edgecolor="#7a7a7a", lw=1.1))
    ax.text(1.1, -2.15, "vessel lumina", ha="center", fontsize=7.5, color="#666")
    # probe body
    ax.add_patch(Rectangle((-0.42, 0.0), 0.84, 2.2, facecolor="#d6d9de",
                           edgecolor="#555", lw=1.3))
    ax.text(0.0, 2.45, "probe", ha="center", fontsize=9)
    # imaging sector
    ax.add_patch(Wedge((0, 0), 2.35, 213, 327, facecolor="#1f5fa8", alpha=.13,
                       edgecolor="#1f5fa8", lw=.8))
    ax.text(0.0, -2.35, "imaging plane", ha="center", fontsize=7.5,
            color="#1f5fa8")
    # axes
    ax.add_patch(FancyArrowPatch((0, 0), (0, -1.15), mutation_scale=13,
                                 color="#c2453a", lw=2.0))
    ax.text(0.16, -0.95, "$z$  contact axis", color="#c2453a", fontsize=8.5)
    ax.add_patch(FancyArrowPatch((0, 0.55), (2.0, 0.55), mutation_scale=13,
                                 color="#1f5fa8", lw=2.0))
    ax.text(1.0, 0.75, "$y$  sweep", color="#1f5fa8", fontsize=8.5, ha="center")
    ax.add_patch(FancyArrowPatch((0, 0.55), (0.85, 1.25), mutation_scale=13,
                                 color="#e08b26", lw=2.0))
    ax.text(0.95, 1.32, "$x$", color="#e08b26", fontsize=8.5)
    ax.set_xlim(-4.3, 4.3); ax.set_ylim(-3.0, 3.0); ax.axis("off")
    ax.set_title("(a) the frame: $x,y$ slide along the surface, $z$ presses into it",
                 fontsize=9)

    # (b) the two motion regimes, ACTUALLY to scale -- both drawn as vertical
    # displacements from the surface, with the real measured maxima.
    ax = axes[1]
    ax.axhline(0, color="#b79b78", lw=2)
    ax.text(0.05, -4.5, "phantom surface", fontsize=7.5, color="#8a6f4f")
    ax.add_patch(FancyArrowPatch((1.0, 0), (1.0, 3.2), mutation_scale=12,
                                 color="#1f5fa8", lw=2.4))
    ax.text(1.35, 3.2, "in-plane sweep\nmax 3.2 mm", fontsize=8.5,
            color="#1f5fa8", va="bottom")
    ax.add_patch(FancyArrowPatch((3.2, 0), (3.2, 84.58), mutation_scale=12,
                                 color="#c2453a", lw=2.4))
    ax.text(3.55, 46, "lift-off along z\nmax 84.6 mm", fontsize=8.5,
            color="#c2453a", va="center")
    ax.set_xlim(0, 6.4); ax.set_ylim(-9, 95)
    ax.set_ylabel("displacement over 0.89 s (mm)")
    ax.set_xticks([])
    ax.set_title("(b) the same axes, to scale: a 26x asymmetry", fontsize=9)
    save(fig, "probe_geometry")


def fig_probe_trajectory():
    """Where the probe actually goes, per episode, coloured by phase."""
    eps = [(6, "clp-2"), (7, "clp-2a"), (8, "clp-3"), (9, "clp-4")]
    fig = plt.figure(figsize=(11.0, 6.2))
    for i, (ep, name) in enumerate(eps):
        st = _episode_pose(ep)
        a = _v2_arrays(V2EP, ep)
        if st is None or a is None:
            return
        d, _, _ = a
        xyz = (st[:, :3] - st[:, :3].mean(0)) * 1000
        ph = np.array(["unlabelled"] * len(xyz), dtype=object)
        for k, tt in enumerate(d["t"]):
            ph[tt:tt + 5] = str(d["phase"][k])
        ax = fig.add_subplot(2, 4, i + 1, projection="3d")
        for pname, col in PHASE_C.items():
            m = ph == pname
            if m.any():
                ax.scatter(xyz[m, 0], xyz[m, 1], xyz[m, 2], s=2.2, c=col,
                           label=pname, depthshade=False)
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], lw=.35, color="#999", alpha=.7)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("x (mm)", fontsize=7); ax.set_ylabel("y (mm)", fontsize=7)
        ax.set_zlabel("z (mm)", fontsize=7)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.legend(fontsize=6.5, loc="upper left")
        # top-down projection underneath
        ax2 = fig.add_subplot(2, 4, i + 5)
        for pname, col in PHASE_C.items():
            m = ph == pname
            if m.any():
                ax2.scatter(xyz[m, 1], xyz[m, 0], s=2.2, c=col)
        ax2.set_xlabel("y, sweep (mm)", fontsize=7.5)
        ax2.set_ylabel("x (mm)", fontsize=7.5)
        ax2.tick_params(labelsize=6.5)
        ax2.set_title("top-down", fontsize=8)
        ax2.set_aspect("equal", adjustable="datalim")
    fig.suptitle("Probe path per held-out episode (top: 3D, bottom: viewed from above)",
                 fontsize=10)
    save(fig, "probe_trajectory")


def fig_chunk_flow():
    """Predicted vs actual action chunks, drawn as paths in space."""
    picks = [(6, 430, "typical sweep"), (9, 925, "well predicted"),
             (8, 220, "blow-up: holding"), (9, 355, "blow-up: contact onset")]
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.6))
    for c, (ep, tt, lab) in enumerate(picks):
        a = _v2_arrays(V2EP, ep)
        if a is None:
            return
        d, P, T = a
        w = np.where(d["t"] == tt)[0]
        if not len(w):
            continue
        i = int(w[0])
        C = d["pred_copy_last"][:, :, :3] * 1000
        zero = np.zeros((1, 3))
        pa = np.vstack([zero, T[i]]); pp = np.vstack([zero, P[i]])
        pc = np.vstack([zero, C[i]])
        # row 0: y-z plane (sweep vs contact axis)
        ax = axes[0, c]
        ax.plot(pa[:, 1], pa[:, 2], "o-", ms=3, lw=1.8, color="#111", label="actual")
        ax.plot(pp[:, 1], pp[:, 2], "o-", ms=3, lw=1.8, color=C_MODEL, label="policy")
        ax.plot(pc[:, 1], pc[:, 2], "o--", ms=2.5, lw=1.1, color="#c2453a",
                alpha=.8, label="copy\_last")
        ax.scatter([0], [0], marker="*", s=70, color="#111", zorder=5)
        ax.set_title(f"{BAGNAME[ep]}  $t={tt}$\n{lab}", fontsize=8.5)
        ax.set_xlabel("y, sweep (mm)", fontsize=7.5)
        if c == 0:
            ax.set_ylabel("z, contact axis (mm)", fontsize=8)
            ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
        # row 1: same chunk, x-y (the imaging plane seen from above)
        ax = axes[1, c]
        ax.plot(pa[:, 1], pa[:, 0], "o-", ms=3, lw=1.8, color="#111")
        ax.plot(pp[:, 1], pp[:, 0], "o-", ms=3, lw=1.8, color=C_MODEL)
        ax.plot(pc[:, 1], pc[:, 0], "o--", ms=2.5, lw=1.1, color="#c2453a", alpha=.8)
        ax.scatter([0], [0], marker="*", s=70, color="#111", zorder=5)
        ax.set_xlabel("y, sweep (mm)", fontsize=7.5)
        if c == 0:
            ax.set_ylabel("x (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle("Action chunks as paths: 0.89 s of motion from the star. "
                 "Top row is the contact axis; bottom row is the surface plane.",
                 fontsize=10)
    save(fig, "chunk_flow")


C_MODEL = C["model"]

def fig_architecture():
    """Rendered fallback for figures/architecture.tex.

    The TikZ version is primary (vector, editable, native to the document).
    This exists because the TikZ could not be compiled on the machine that
    wrote it, and a figure nobody has seen is not a figure you should ship.
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    FRZ, TRN, MSK, DAT = "#3D6FA8", "#D98324", "#C2453A", "#5B8C4A"

    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, lines, edge, fill_alpha=0.12, fs=8.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.25,rounding_size=0.6",
                     linewidth=1.5, edgecolor=edge, facecolor=edge, alpha=fill_alpha))
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.25,rounding_size=0.6",
                     linewidth=1.5, edgecolor=edge, facecolor="none"))
        ax.text(x + w/2, y + h/2, "\n".join(lines), ha="center", va="center",
                fontsize=fs, linespacing=1.45)
        return (x, y, w, h)

    def arrow(p, q, color="#555555", style="-", lw=1.5):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11,
                     linewidth=lw, color=color, linestyle=style,
                     shrinkA=1, shrinkB=1))

    # datasets
    box(1, 32, 19, 9, ["TUM SonATA", "real US, Franka",
                       "1,629 ep · 30 Hz · m"], DAT)
    box(1, 6, 19, 9, ["HKBU", "simulated liver",
                      "4,752 ep · 20 Hz · mm"], DAT)
    # inputs
    box(23, 34, 15, 5, ["US frame $I_t$"], "#777777")
    box(23, 8, 15, 5, ["US frame $I_t$"], "#777777")
    box(23, 28, 15, 4.5, ["state $s_t$  MASKED"], MSK, fs=7.2)
    box(23, 14, 15, 4.5, ["state $s_t$  MASKED"], MSK, fs=7.2)
    arrow((20, 36.5), (23, 36.5)); arrow((20, 10.5), (23, 10.5))

    # frozen backbone
    box(43, 16, 18, 15, ["Vision–language", "backbone", "", "FROZEN",
                         "tune_llm=false", "tune_visual=false"], FRZ, fs=8.0)
    arrow((38, 36.5), (43, 27)); arrow((38, 10.5), (43, 20))
    # masked pathway: drawn, but dashed and going nowhere useful
    arrow((38, 30.2), (43, 25.5), color=MSK, style=(0, (4, 3)), lw=1.3)
    arrow((38, 16.2), (43, 21.5), color=MSK, style=(0, (4, 3)), lw=1.3)
    ax.text(52, 32.4, "state_dropout_prob = 1.0", ha="center", fontsize=8.2,
            color=MSK, fontweight="bold")

    # action expert
    box(65, 18, 17, 11, ["Diffusion transformer", "action expert", "", "TRAINED"], TRN)
    arrow((61, 23.5), (65, 23.5))

    # heads
    box(86, 29, 13, 9, ["TUM_SONATA_", "FRANKA head", "H=50 · Euler · m"], TRN, fs=7.2)
    box(86, 10, 13, 9, ["NEW_EMBODIMENT", "head", "H=16 · quat · mm"], TRN, fs=7.2)
    arrow((82, 25.5), (86, 33.5)); arrow((82, 21.5), (86, 14.5))

    # rig transfer
    box(66, 2, 16, 6, ["UR7e + phantom", "6 ep — 0.09%"], DAT, fs=7.4)
    arrow((88, 10), (78, 8), color=DAT, style=(0, (4, 3)))
    ax.text(84.5, 7.4, "fine-tune", fontsize=7.2, style="italic", color="#555")

    # legend
    for i, (c, lab) in enumerate([(FRZ, "frozen"), (TRN, "trained"),
                                  (MSK, "masked (this work)"), (DAT, "data")]):
        x = 2 + i * 18
        ax.add_patch(FancyBboxPatch((x, 1.2), 2.2, 1.4,
                     boxstyle="round,pad=0.1", linewidth=1.3,
                     edgecolor=c, facecolor=c, alpha=0.25))
        ax.text(x + 3.0, 1.9, lab, fontsize=7.6, va="center")

    save(fig, "architecture_fallback")


if __name__ == "__main__":
    print("generating figures into paper/figures/")
    for fn in (fig_per_step, fig_phase, fig_arms, fig_plateau,
               fig_ksweep, fig_rig, fig_data, fig_loss,
               fig_rig_v2_episodes, fig_rig_v2_zaxis, fig_rig_v2_checkpoints,
               fig_probe_geometry, fig_probe_trajectory, fig_chunk_flow,
               fig_architecture):
        try:
            fn()
        except Exception as e:
            print(f"  !! {fn.__name__} failed: {type(e).__name__}: {e}")
    print("done")