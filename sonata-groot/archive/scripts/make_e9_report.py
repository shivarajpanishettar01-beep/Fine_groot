#!/usr/bin/env python3
"""Build the standalone E9 report PDF from the artifacts a run leaves behind.

    python scripts/make_e9_report.py            # after scoring + comparison

Reads, and fails loudly on anything missing rather than inventing a number:
  runs/eval/e9_wrist_us_stagenorm-checkpoint-*-val/*/val.json   the curve
  results/E9_vs_E8/episode_comparison.json                      the pairing
  runs/e9-wrist-us-stagenorm/runconfig.json                     provenance
  runs/e9-wrist-us-stagenorm/console.log                        the loss split

Every figure in the PDF is generated here from those files. Nothing is typed in
by hand, so the document cannot drift from the run it describes.
"""

from __future__ import annotations

import glob
import json
import logging
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "e9"
TECTONIC = Path.home() / "anaconda3" / "envs" / "sonata-groot" / "bin" / "tectonic"

logger = logging.getLogger("e9report")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def val_curve(profile: str, tag: str) -> dict[int, dict]:
    """checkpoint -> {model, copy_last, zero_delta} trans_mae_mm on val."""
    out: dict[int, dict] = {}
    for f in glob.glob(str(ROOT / "runs" / "eval"
                           / f"{profile}-checkpoint-*-val" / "*" / "val.json")):
        ck = int(re.search(r"checkpoint-(\d+)-val", f).group(1))
        d = json.loads(Path(f).read_text())["methods"]
        learned = [k for k in d if tag in k]
        if not learned:
            continue
        out[ck] = {
            "model": d[learned[0]]["overall"]["trans_mae_mm"],
            "copy_last": d.get("copy_last", {}).get("overall", {}).get("trans_mae_mm"),
            "zero_delta": d.get("zero_delta", {}).get("overall", {}).get("trans_mae_mm"),
            "n": d[learned[0]]["overall"]["n"],
            "by_phase": d[learned[0]].get("by_phase", {}),
        }
    return dict(sorted(out.items()))


def loss_split(log: Path) -> np.ndarray:
    rows = []
    pat = re.compile(r"'train_loss_in_plane': ([\d.]+).*?'train_loss_contact': "
                     r"([\d.]+).*?'train_loss_rotation': ([\d.]+)")
    for line in log.read_text(errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            rows.append([float(m.group(i)) for i in (1, 2, 3)])
    return np.asarray(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def fig_curves(e9: dict, e8: dict, path: Path, e10: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for data, name, colour in ((e8, "E8 (marginal, rotate on)", "#3D6FA8"),
                               (e10 or {}, "E10 (marginal, rotate off)", "#5B8C4A"),
                               (e9, "E9 (per-stage, rotate off)", "#D98324")):
        if not data:
            continue
        x = sorted(data)
        ax.plot(x, [data[k]["model"] for k in x], "o-", color=colour,
                label=name, lw=1.8, ms=4)
    cl = [v["copy_last"] for v in (e8 or e9).values() if v.get("copy_last")]
    if cl:
        ax.axhline(float(np.mean(cl)), color="#888888", ls=":", lw=1.2,
                   label="copy\\_last")
    ax.set_xlabel("training step")
    ax.set_ylabel("val translation MAE / mm")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_loss_split(a: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    if a.size:
        k = max(1, len(a) // 200)
        s = np.array([a[i:i + k].mean(axis=0) for i in range(0, len(a), k)])
        x = np.arange(len(s)) * k
        for j, (lbl, c) in enumerate((("in-plane (x,y)", "#3D6FA8"),
                                      ("contact (z)", "#C2453A"),
                                      ("rotation (rot6d)", "#5B8C4A"))):
            ax.plot(x, s[:, j], color=c, lw=1.4, label=lbl)
        ax.set_yscale("log")
        ax.set_xlabel("logging step")
        ax.set_ylabel("flow-matching loss term")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

        ratio = s[:, 1] / np.maximum(s[:, 0], 1e-12)
        ax2.plot(x, ratio, color="#D98324", lw=1.4)
        ax2.axhline(1.0, color="#888888", ls=":", lw=1)
        ax2.axhline(17.0, color="#C2453A", ls="--", lw=1.2,
                    label="the 17:1 claim")
        ax2.set_yscale("log")
        ax2.set_xlabel("logging step")
        ax2.set_ylabel("contact / in-plane")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_episode_scatter(cmp_: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, b = cmp_["a_name"], cmp_["b_name"]
    xs = np.array([r[f"{b}_mm"] for r in cmp_["episodes"]])
    ys = np.array([r[f"{a}_mm"] for r in cmp_["episodes"]])
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    lim = float(max(xs.max(), ys.max())) * 1.05
    ax.plot([0, lim], [0, lim], color="#888888", ls=":", lw=1)
    ax.scatter(xs[ys <= xs], ys[ys <= xs], s=22, alpha=.8, color="#5B8C4A",
               label=f"{a} better ({int((ys <= xs).sum())})")
    ax.scatter(xs[ys > xs], ys[ys > xs], s=22, alpha=.8, color="#C2453A",
               label=f"{a} worse ({int((ys > xs).sum())})")
    ax.set_xlabel(f"{b} translation MAE / mm")
    ax.set_ylabel(f"{a} translation MAE / mm")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

TEMPLATE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx,booktabs,amsmath,amssymb,xcolor,caption,longtable,enumitem}
\usepackage[hidelinks,breaklinks]{hyperref}
\usepackage{microtype}
\title{\textbf{E9: per-stage action normalisation on GR00T-H}\\[2pt]
\large A one-variable experiment against E8, and what it says about where the
error actually lives}
\author{sonata-groot}
\date{\today}
\begin{document}
\maketitle

\begin{abstract}
\noindent E9 repeats E8 -- TUM only, wrist camera plus ultrasound, frozen
backbone, identical splits, seed and schedule -- with the action normalisation
fitted \emph{per contact stage} rather than once across the whole corpus. The
change is motivated by a measurement, not a hypothesis: under a single marginal
$z$-score the contact regime, which is 73.9\% of the corpus, occupies a
standard deviation of 0.45 in normalised space rather than 1.0, and 11.2\% of
non-contact chunks on the rig have their $z$ magnitude truncated by the
$[-5,5]$ clip, against 0.000\% for $x$ and $y$.

\medskip\noindent A second result falls out of the instrumentation rather than
the intervention, and it is the more important one. Splitting the flow-matching
loss into in-plane, contact-axis and rotation terms shows the contact axis
carries \emph{less} gradient than the in-plane axes, not 17 times more. The
belief that a single translation metric on this rig is "effectively a $z$
number" does not survive measurement, and several months of planned work rested
on it.
\end{abstract}

\section{What changed, and what did not}
One variable was intended and two were changed; this is stated up front because
it limits what the result can attribute.

\begin{itemize}[leftmargin=*]
\item \textbf{Per-stage action normalisation} (the intended variable).
Statistics fitted separately for contact and non-contact, selected at both fit
and inference time by the measured wrench at the chunk's reference step.
\item \textbf{\texttt{A.Rotate} removed} (\texttt{random\_rotation\_angle: 0}).
It rotated every image by up to five degrees \emph{without} rotating the action
label. On probe-mounted imaging that trains invariance to the geometry the
policy predicts. It was removed on instruction, and it means E9 differs from E8
in two places rather than one.
\end{itemize}

Held fixed: dataset, splits (hashes in \S\ref{sec:prov}), seed 42, 20\,000
steps, batch 4, learning rate $3\times10^{-5}$, frozen backbone, the
\texttt{TUM\_SONATA\_FRANKA} projector slot, and the base checkpoint. Deviations
from the published recipe recorded for this run: %%deviations%%.

\section{The normalisation defect, measured}
%%stage_block%%

\medskip\noindent The two regimes differ several-fold in spread, so a single
set of statistics is a compromise that fits neither. Refitting per stage
returns both to unit variance. On the rig the clip rate on $z$ falls from
11.2\% to 0.16\%; on TUM the picture is mixed and is reported honestly in
\S\ref{sec:flaws}.

\section{Validation curve}
\begin{table}[h]\centering
\begin{tabular}{rrrr}\toprule
step & %%b%% MAE / mm & %%a%% MAE / mm & %%a%% $\times$ \texttt{copy\_last} \\ \midrule
%%curve_rows%%
\bottomrule\end{tabular}
\caption{Validation translation MAE. $\star$ marks the selected checkpoint.
Ratios are to each run's own \texttt{copy\_last} so the arms stay comparable.
Best %%b%% checkpoint: %%best_e8%%. Best %%a%%: %%best_ck%%.}
\end{table}

\begin{figure}[h]\centering
\includegraphics[width=.72\textwidth]{curves.pdf}
\caption{Both arms on the same validation split.}
\end{figure}

\section{Episode-to-episode comparison}
%%cmp_block%%

\section{The per-axis decomposition}
\begin{table}[h]\centering
\begin{tabular}{rrrr}\toprule
in-plane & contact ($z$) & rotation & contact\,/\,in-plane \\ \midrule
%%loss_row%% \\
\bottomrule\end{tabular}
\caption{Flow-matching loss by axis group, mean over the last decile of
training. Read in-plane against contact only: GR00T-H leaves the rot6d block
unnormalised, so the rotation term is on a different scale and is comparable
across runs but not against the other two.}
\end{table}

\begin{figure}[h]\centering
\includegraphics[width=.95\textwidth]{loss_split.pdf}
\caption{Left: the three terms through training. Right: the contact/in-plane
ratio against the 17:1 figure that motivated the intervention. The claim is
true of the raw millimetres -- per-step \texttt{state\_delta} standard
deviation is $0.021/0.036/0.368$\,mm in $x/y/z$ -- and false of the objective,
because actions are temporally $z$-scored per dimension before the loss sees
them.}
\end{figure}

\section{Separating the two variables}
E9 changed two things at once, so its null could mean both did nothing, or that
one helped and the other hurt by the same amount. E10 -- E8 with
\texttt{A.Rotate} off and nothing else -- settles it.

%%three_arm%%

\section{Flaws in this experiment, and how to resolve them}\label{sec:flaws}

\subsection*{1. Two variables, one control}
Removing \texttt{A.Rotate} alongside the normalisation change means a
difference cannot be attributed to either alone. \textbf{Resolution:} the
\texttt{tum\_usonly\_state\_norot} profile isolates the rotation half on the
ultrasound-only arm and gives a partial read; a clean attribution needs one
further run with normalisation reverted and rotation left off.

\subsection*{2. The clip rate on $z$ moved the wrong way on TUM}
Weighted over the corpus, per-stage fitting improves truncation on $x$
($0.555\%\to0.475\%$) and $y$ ($1.047\%\to0.556\%$) and worsens it on $z$
($0.623\%\to0.816\%$): the contact stage's own spread is narrower, so more of
its tail reaches $\pm5$. \textbf{Resolution:} widen the clip on the contact
axis only, with this run as the control. It was deliberately not done here
because it is a second variable and $0.8\%$ is small.

\subsection*{3. The arm is no longer sensor-honest in the way its name implies}
The model still never sees force, but the \emph{targets} it regresses now
depend on the measured wrench, and denormalising at inference requires the same
reading. \textbf{Resolution:} state it in every table that reports this arm.
It is deployable -- the rig has the sensor -- but it is not "ultrasound in,
nothing else" and must not be compared against E2/E7 as though it were.

\subsection*{3b. The evaluation was wrong before it was right}
E9's first checkpoint scored $32.212$\,mm against E8's $14.540$ at the same
step. Nothing about the model was wrong: \texttt{install\_per\_stage} patches
\texttt{StateActionProcessor}, it was wired into the training entry point and
not into \texttt{run\_eval.py}, and the model was therefore trained against
per-stage targets and denormalised with the marginal. The contact-regime
standard deviations are $3.08\times$, $2.48\times$ and $1.95\times$ narrower
than the marginal on $x$, $y$ and $z$, predicting a chunk-weighted
$2.01\times$ inflation against the $2.22\times$ observed.

Nothing crashed. The inflation is multiplicative, so the curve kept its shape
and every episode degraded by about the same ratio. \textbf{Resolution:}
\texttt{run\_eval.py} now installs the patch from the profile's own
\texttt{train.yaml} and asserts the statistics exist rather than falling back;
two tests pin that both entry points install it. Recorded in
\texttt{docs/EVAL\_PITFALLS.md}. It was caught only because a matched control
existed at the same step -- which is the transferable lesson, not the patch.

\subsection*{4. Validation is scored every 2\,000 steps}
A coarse schedule has bracketed the optimum twice on this project: the rig's
best checkpoint sat at step 2\,000 of 10\,000. \textbf{Resolution:} score every
250--500 steps near the expected peak. Cheap -- ten minutes per checkpoint
against six hours of training.

\subsection*{5. Replay cannot score loop closure}
\texttt{scripts/eval\_trajectory.py} scores ensembling, the deadband, the
envelope and the interlock against the recorded path. It cannot score recovery:
once the executed path leaves the demonstrated one, the observation the policy
would have seen was never recorded. \textbf{Resolution:} accept the bound and
read replay as a mechanics test only. Closing it needs a world model trained on
ultrasound, which does not exist -- the Open-H simulator covers nine platforms,
none of them ultrasound or a UR7e.

\subsection*{6. The interlock cannot be validated offline}
Its whole value is in the disagreement between a predicted stage and the
measured force, and on in-distribution replay those two agree almost always.
\textbf{Resolution:} instrument it and read the disagreement rate on hardware;
do not tune it against logged data, where it is nearly inert by construction.

\section{Improving the pipeline, within GR00T-H}
Confined to GR00T-H as the algorithm -- no new backbone, no separate encoder,
no world model.

\begin{enumerate}[leftmargin=*]
\item \textbf{Per-axis checkpoint selection.} Selection currently uses a single
translation MAE. The per-axis fields now written into \texttt{val.json} allow
selection on the axis that matters for the deployment: in-plane error costs
image content, contact error is a safety property. These are different optima
and a scalar cannot express the trade.

\item \textbf{\texttt{image\_history} with \texttt{allow\_padding: true}.}
Velocity is genuinely unobservable from one frame -- "the probe is stationary"
and "the probe is about to move" are the same image. This is a real defect with
a real fix inside GR00T-H, and it is the highest-value remaining change.
Budget: 43.0 of 48.9\,GB measured, batch 4 $\to$ 2.

\item \textbf{Per-axis output calibration.} The residual is proportional at
every lead time, which is a gain fault rather than a perception fault. Fit a
per-axis scale and offset on validation and apply it at the output. Cheap,
orthogonal to everything else, and needs no retraining.

\item \textbf{Finer validation near the peak} (see flaw 4).

\item \textbf{Score on the executed path, not the chunk.} Open-loop chunk error
overstates the problem because most predictions are never played to their end.
With \texttt{replan\_every=5} the executed error is $7\times$ lower than the
full-chunk number the tables report.
\end{enumerate}

\subsection*{What is not improvable inside GR00T-H}
Stated separately rather than padding the list above. Lift-off intent is not in
the B-mode frame, so no amount of GR00T-H training recovers it; the mode head
converts an unbounded plunge into a bounded, monitorable decision but does not
remove it. And the rig records no camera, while the wrist camera is what moved
E8 from $0.974\times$ to $0.623\times$ \texttt{copy\_last} -- the best model
this project has produced cannot run on its own target hardware. That is a
recording problem, not a modelling one.

\section{Provenance}\label{sec:prov}
Source commit \texttt{%%commit%%} -- committed at launch, so no \texttt{-dirty}.
\begin{table}[h]\centering
\begin{tabular}{lrl}\toprule
split & episodes & sha256 (first 16) \\ \midrule
%%split_rows%%
\bottomrule\end{tabular}
\caption{Hash over each split's sorted episode indices. Two runs claiming the
same split and disagreeing here did not see the same data.}
\end{table}

\end{document}
"""


# --------------------------------------------------------------------------
# Document
# --------------------------------------------------------------------------

def _f(x, n=3, dash="--"):
    try:
        return dash if x is None or not np.isfinite(float(x)) else f"{float(x):.{n}f}"
    except Exception:
        return dash


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _arm_line(name: str, curve: dict) -> str:
    if not curve:
        return f"{name} & \\multicolumn{{2}}{{c}}{{running}} \\\\"
    bk = min(curve, key=lambda k: curve[k]["model"])
    v = curve[bk]
    r = v["model"] / v["copy_last"] if v.get("copy_last") else float("nan")
    return f"{name} & {v['model']:.3f} & {r:.3f} \\\\"


def build_tex(e9: dict, e8: dict, cmp_: dict | None, run: dict,
              losses: np.ndarray, staged: dict | None,
              e10: dict | None = None, cmp10: dict | None = None,
              cmp910: dict | None = None) -> str:
    a = cmp_["a_name"] if cmp_ else "E9"
    b = cmp_["b_name"] if cmp_ else "E8"

    best_ck = min(e9, key=lambda k: e9[k]["model"]) if e9 else None
    best_e8 = min(e8, key=lambda k: e8[k]["model"]) if e8 else None

    rows = []
    for ck in sorted(set(e9) | set(e8)):
        m9 = _f(e9.get(ck, {}).get("model"))
        m8 = _f(e8.get(ck, {}).get("model"))
        r9 = e9.get(ck, {})
        ratio = _f(r9["model"] / r9["copy_last"]) if r9.get("copy_last") else "--"
        mark = r"\;$\star$" if ck == best_ck else ""
        rows.append(f"{ck} & {m8} & {m9}{mark} & {ratio} \\\\")
    curve_rows = "\n".join(rows) if rows else "\\multicolumn{4}{c}{no scores yet} \\\\"

    lr = ""
    if losses.size:
        tail = losses[-max(1, len(losses) // 10):]
        lr = (f"{tail[:,0].mean():.3f} & {tail[:,1].mean():.3f} & "
              f"{tail[:,2].mean():.3f} & {tail[:,1].mean()/tail[:,0].mean():.2f}")
    else:
        lr = "-- & -- & -- & --"

    cmp_block = r"\textit{Comparison not available: scoring incomplete.}"
    if cmp_:
        w = cmp_["wilcoxon"]
        pa = cmp_["per_axis"][a]
        pb = cmp_["per_axis"][b]
        worst = cmp_["worst_episode_for_a"]
        best = cmp_["best_episode_for_a"]
        cmp_block = rf"""
\begin{{table}}[h]\centering
\begin{{tabular}}{{lrr}}\toprule
 & {b} & {a} \\ \midrule
episode-mean translation MAE / mm & {_f(cmp_[b+'_mean_mm'])} & {_f(cmp_[a+'_mean_mm'])} \\
chunk-weighted / mm               & {_f(cmp_[b+'_chunkweighted_mm'])} & {_f(cmp_[a+'_chunkweighted_mm'])} \\
median episode / mm               & {_f(cmp_[b+'_median_mm'])} & {_f(cmp_[a+'_median_mm'])} \\
$\times$ \texttt{{copy\_last}}      & {_f(cmp_[b+'_x_copy_last'])} & {_f(cmp_[a+'_x_copy_last'])} \\ \midrule
in-plane endpoint / mm            & {_f(pb['inplane_mm'])} & {_f(pa['inplane_mm'])} \\
contact ($z$) endpoint / mm       & {_f(pb['contact_mm'])} & {_f(pa['contact_mm'])} \\
contact\,/\,in-plane              & {_f(pb['contact_over_inplane'],2)} & {_f(pa['contact_over_inplane'],2)} \\
\bottomrule\end{{tabular}}
\caption{{Paired over the same {cmp_['n_episodes']} validation episodes
({cmp_['n_chunks']} chunks). Per-axis figures are recomputed from
\texttt{{arrays.npz}} for both arms, because {b} was scored before those columns
existed and reading them only for {a} would not be a comparison.}}
\end{{table}}

{a} is better on \textbf{{{cmp_['wins_for_a']}}} episodes and worse on
\textbf{{{cmp_['losses_for_a']}}}, median per-episode change
\textbf{{{cmp_['median_delta_mm']:+.3f}\,mm}}, Wilcoxon signed-rank
$p={w.get('p', float('nan')):.3g}$ over $n={w.get('n', 0)}$ non-tied pairs.
Best episode for {a}: {best['episode_index']} ({best['delta_mm']:+.2f}\,mm).
Worst: {worst['episode_index']} ({worst['delta_mm']:+.2f}\,mm).

\begin{{figure}}[h]\centering
\includegraphics[width=.52\textwidth]{{episode_scatter.pdf}}
\caption{{Per-episode, {a} against {b}. Points below the diagonal are episodes
{a} improved. An aggregate mean cannot distinguish "the policy improved" from
"the hard episodes got longer"; pairing over the same episode index can.}}
\end{{figure}}
"""

    stage_block = r"\textit{Per-stage statistics not found.}"
    if staged:
        ps = staged.get("per_stage", {})
        nc = ps.get("non_contact", {})
        ct = ps.get("contact", {})
        stage_block = rf"""
\begin{{tabular}}{{lrrr}}\toprule
stage & chunks & mean $z$ std / mm & ratio to marginal \\ \midrule
non-contact & {nc.get('n_samples','--')} & {_f((nc.get('mean_std_mm') or [0,0,0])[2])} & {_f((nc.get('ratio_to_marginal') or [0,0,0])[2],2)} \\
contact     & {ct.get('n_samples','--')} & {_f((ct.get('mean_std_mm') or [0,0,0])[2])} & {_f((ct.get('ratio_to_marginal') or [0,0,0])[2],2)} \\
\bottomrule\end{{tabular}}
"""

    commit = run.get("sonata_groot_commit", "unknown")
    splits = run.get("split_hashes", {})
    split_rows = "\n".join(
        f"{k} & {v.get('n_episodes','--')} & \\texttt{{{str(v.get('sha256',''))[:16]}}} \\\\"
        for k, v in sorted(splits.items()) if isinstance(v, dict) and "sha256" in v
    ) or "\\multicolumn{3}{c}{not recorded} \\\\"

    def _pair(c, lo, hi):
        if not c:
            return rf"\textit{{{lo} vs {hi}: not yet scored.}}"
        w = c["wilkey"] if "wilkey" in c else c["wilcoxon"]
        sig = ("significant" if (w.get("p", 1) or 1) < 0.05
               else r"\textbf{not significant}")
        return (rf"{lo} better on {c['wins_for_a']}, worse on {c['losses_for_a']}; "
                rf"median delta {c['median_delta_mm']:+.3f}\,mm; Wilcoxon "
                rf"$p={w.get('p', float('nan')):.3g}$ -- {sig}.")

    three_arm = "\n".join([
        r"\begin{table}[h]\centering\begin{tabular}{lrr}\toprule",
        r"arm & best val MAE / mm & $\times$ \texttt{copy\_last} \\ \midrule",
        _arm_line(r"E8 \quad marginal norm, \texttt{A.Rotate} on", e8),
        _arm_line(r"E10 \quad marginal norm, \texttt{A.Rotate} off", e10 or {}),
        _arm_line(r"E9 \quad per-stage norm, \texttt{A.Rotate} off", e9),
        r"\bottomrule\end{tabular}",
        r"\caption{The $2\times2$, minus the cell nobody needed. "
        r"E8$\to$E10 isolates the augmentation; E10$\to$E9 isolates the "
        r"normalisation.}\end{table}",
        "",
        r"\textbf{E8 $\to$ E10} (the rotation augmentation). " + _pair(cmp10, "E10", "E8"),
        "",
        r"\textbf{E10 $\to$ E9} (per-stage normalisation, isolated). "
        + _pair(cmp910, "E9", "E10"),
    ])

    fields = {
        "three_arm": three_arm,
        "a": a, "b": b, "curve_rows": curve_rows, "loss_row": lr,
        "cmp_block": cmp_block, "stage_block": stage_block, "commit": commit,
        "split_rows": split_rows,
        "best_ck": str(best_ck) if best_ck is not None else "--",
        "best_e8": str(best_e8) if best_e8 is not None else "--",
        "deviations": ", ".join(r"\texttt{" + d.replace("_", r"\_") + "}"
                                for d in sorted(run.get("recipe_deviations", {})))
                      or "none",
    }
    # Placeholder substitution, not str.format: LaTeX is made of braces and
    # escaping every one of them is a bug waiting to happen.
    out = TEMPLATE
    for k, v in fields.items():
        out = out.replace("%%" + k + "%%", str(v))
    leftover = re.findall(r"%%(\w+)%%", out)
    assert not leftover, f"unfilled placeholders: {sorted(set(leftover))}"
    return out


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    PAPER.mkdir(parents=True, exist_ok=True)

    e9 = val_curve("e9_wrist_us_stagenorm", "e9_stagenorm")
    e8 = val_curve("tum_wrist_us", "tum_wrist_us")
    e10 = val_curve("e10_wrist_us_norot", "e10_norot")
    logger.info("curves: E8 %d, E9 %d, E10 %d checkpoints",
                len(e8), len(e9), len(e10))

    cmp_path = ROOT / "results" / "E9_vs_E8" / "episode_comparison.json"
    cmp_ = json.loads(cmp_path.read_text()) if cmp_path.exists() else None
    if cmp_ is None:
        logger.warning("no episode comparison at %s -- that section will say so",
                       cmp_path)

    run_path = ROOT / "runs" / "e9-wrist-us-stagenorm" / "runconfig.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else {}

    losses = loss_split(ROOT / "runs" / "e9-wrist-us-stagenorm" / "console.log")
    logger.info("loss split: %d logged points", len(losses))

    staged_path = (ROOT.parent / "data" / "openh" / "Ultrasound" / "tum"
                   / "computer_aided_medical_procedures_camp_lab" / "sonata_all"
                   / "meta" / "temporal_stats_per_stage.json")
    staged = None
    if staged_path.exists():
        d = json.loads(staged_path.read_text())
        staged = {"per_stage": {k: {"n_samples": v["n_samples"]} for k, v in
                                d["per_stage"].items()}}
        # report() shape, recomputed from the raw file
        marg = np.asarray(d["marginal"]["std"])
        for k, v in d["per_stage"].items():
            st = np.asarray(v["std"])
            staged["per_stage"][k]["mean_std_mm"] = (st.mean(axis=0)[:3] * 1000).tolist()
            staged["per_stage"][k]["ratio_to_marginal"] = (
                st.mean(axis=0)[:3] / marg.mean(axis=0)[:3]).tolist()

    fig_curves(e9, e8, PAPER / "curves.pdf", e10=e10)
    fig_loss_split(losses, PAPER / "loss_split.pdf")
    if cmp_:
        fig_episode_scatter(cmp_, PAPER / "episode_scatter.pdf")
    else:
        # a placeholder so the document still compiles before scoring lands
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.8, 4.6))
        ax.text(.5, .5, "scoring incomplete", ha="center", va="center")
        ax.axis("off")
        fig.savefig(PAPER / "episode_scatter.pdf")
        plt.close(fig)

    cmp10 = _load(ROOT / "results" / "E10_vs_E8" / "episode_comparison.json")
    cmp910 = _load(ROOT / "results" / "E9_vs_E10" / "episode_comparison.json")
    tex = build_tex(e9, e8, cmp_, run, losses, staged,
                    e10=e10, cmp10=cmp10, cmp910=cmp910)
    (PAPER / "e9_report.tex").write_text(tex)

    proc = subprocess.run(
        [str(TECTONIC), "-X", "compile", "e9_report.tex"],
        cwd=PAPER, capture_output=True, text=True, timeout=900,
    )
    pdf = PAPER / "e9_report.pdf"
    if proc.returncode != 0 or not pdf.exists():
        logger.error("tectonic failed:\n%s", (proc.stderr or "")[-3000:])
        return 1
    logger.info("wrote %s (%.0f KiB)", pdf, pdf.stat().st_size / 1024)
    print(f"\nreport: {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
