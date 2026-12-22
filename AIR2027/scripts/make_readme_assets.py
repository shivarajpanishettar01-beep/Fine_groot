#!/usr/bin/env python
"""Pictures, the replay animation and the results table of the GitHub README, generated from results/.

    python scripts/make_readme_assets.py

Writes AIR2027/docs/readme/*.png and replay.gif, then fills the blocks between
<!-- AUTO:<name>:START --> and <!-- AUTO:<name>:END --> in the repository's root README.md. Numbers are never typed into
the README by hand: rerun this script after the results change. Needs pdftoppm (poppler) and the frame / feature caches.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from bifdet import methods as M
from bifdet.data.labels import task_frames, view_windows
from bifdet.data.splits import named_split
from bifdet.detection.calibrate import load_threshold
from bifdet.utils.io import LABELS, REPO, RESULTS, pilot_only, read_json, require, score_name

OUT = REPO / "docs" / "readme"
ROOT_README = REPO.parent / "README.md"
PNG_SOURCES = {
    "teaser": REPO / "paper/figures/fig_teaser.pdf",
    "confound": REPO / "paper/figures/fig_confound.pdf",
    "roc_pr": REPO / "paper/figures/fig_roc_pr.pdf",
    "degradation": REPO / "paper/figures/fig_degradation.pdf",
    "timelines": REPO / "paper/figures/fig_timelines.pdf",
    "heatmap": REPO / "paper/companion/figures/fig_score_heatmap.pdf",
    "pca": REPO / "paper/companion/figures/fig_pca.pdf",
    "bifurc": REPO / "paper/companion/figures/fig_bifurc_stages.pdf",
    "augment": REPO / "paper/companion/figures/fig_augment.pdf",
}
ROWS = [("time_only_frac", "Time-only control (sees no image)"), ("pixels", "Raw pixels + logistic head"),
        ("raw_cnn", "Raw-pixel CNN"), ("bifurc_like", "BIFURC-like classical pipeline"),
        ("act_encoder", "ACT encoder"), ("diffusion_encoder", "Diffusion Policy encoder"),
        ("groot_frozen_bmode", "GR00T-H, frozen"), ("groot_lora", "**GR00T-H, LoRA (ours)**"),
        ("groot_full", "GR00T-H, full fine-tune")]


def pngs() -> None:
    for name, pdf in PNG_SOURCES.items():
        subprocess.run(["pdftoppm", "-r", "160", "-png", "-singlefile", str(require(pdf)), str(OUT / name)], check=True)


def scores_for(lab: pd.DataFrame, method: str) -> tuple[pd.DataFrame, float]:
    m = M.get(method)
    x = M.load(m, lab, "branch_view", "s1_to_s2")
    sp = named_split(lab, "s1_to_s2")
    rows = task_frames(lab, "branch_view")
    tr = rows[sp.is_train(rows.session)]
    head = M.head_with_seed(m, 0)()
    head.fit(x[tr.index.to_numpy()], tr.label.to_numpy())
    te = lab[sp.is_test(lab.session)].copy()
    te["score"] = head.predict_proba(x[te.index.to_numpy()])[:, 1]
    return te, load_threshold(score_name(method, "branch_view", "s1_to_s2"))["theta"]


def replay_gif(lab: pd.DataFrame, episode: int = 6, step: int = 6, fps: int = 10) -> None:
    """A real S2 episode: the B-mode stream next to the scores of the time-only control and of LoRA GR00T-H."""
    z = np.load(require(RESULTS / "frames" / "ultrasound_256.npz"))
    key = pd.Series(np.arange(len(z["episode"])), index=pd.MultiIndex.from_arrays([z["episode"], z["frame_index"]]))
    tt, th_t = scores_for(lab, "time_only_elapsed")
    lo, th_l = scores_for(lab, "groot_lora")
    g = lab[lab.episode == episode].sort_values("frame_idx")
    st = tt[tt.episode == episode].sort_values("frame_idx").score.to_numpy()
    sl = lo[lo.episode == episode].sort_values("frame_idx").score.to_numpy()
    t = g.t.to_numpy()
    win = view_windows(lab).get(episode, [])
    phase_name = {"probe_lifted": "probe lifted", "scan_along": "scanning along the vein",
                  "follow_branches": "following the branches", "both_branches": "BOTH BRANCHES IN VIEW",
                  "wrong_vein": "wrong vein", "slide_across": "sliding across"}
    frames = []
    for k in range(0, len(g), step):
        fig = plt.figure(figsize=(8.4, 3.0), dpi=80)
        a0 = fig.add_axes((0.005, 0.02, 0.32, 0.9))
        a1 = fig.add_axes((0.40, 0.17, 0.58, 0.72))
        row = g.iloc[k]
        a0.imshow(z["frames"][key[(row.episode, row.frame_idx)]], cmap="gray", vmin=0, vmax=255)
        a0.axis("off")
        inside = any(a <= row.t <= b for a, b in win)
        a0.set_title(phase_name.get(row.phase, row.phase), fontsize=9, color="#2a9d8f" if inside else "0.25",
                     fontweight="bold" if inside else "normal")
        for a, b in win:
            a1.axvspan(a, b, color="#2a9d8f", alpha=0.2, lw=0)
        a1.plot(t[: k + 1], st[: k + 1], color="k", ls="--", lw=1.2, label="time-only control")
        a1.plot(t[: k + 1], sl[: k + 1], color="#d62728", lw=1.2, label="GR00T-H + LoRA")
        a1.axvline(row.t, color="0.6", lw=0.6)
        a1.set(xlim=(0, t[-1]), ylim=(-0.02, 1.02), xlabel="time in episode (s)", ylabel="detector score")
        a1.set_title(f"Real held-out episode {episode} (session S2), green = operator's branch view", fontsize=8.5)
        a1.legend(loc="upper left", fontsize=7, frameon=False)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).convert("P", palette=Image.ADAPTIVE,
                                                                                              colors=128))
        plt.close(fig)
    frames[0].save(OUT / "replay.gif", save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                   optimize=True)
    del th_t, th_l


def results_table() -> str:
    def m(meth: str, task: str, sp: str) -> dict:
        return read_json(RESULTS / "metrics" / f"{score_name(meth, task, sp)}.json")

    def rb(meth: str) -> str:
        p = RESULTS / "robot" / f"{score_name(meth, 'branch_view', 's1_to_s2')}__episodes.parquet"
        if not p.exists():
            return "–", "–"
        e = pd.read_parquet(p)
        tg, nt = e[e.target], e[~e.target]
        return f"{int((tg.n_tp > 0).sum())}/{len(tg)}", f"{int((nt.n_fp > 0).sum())}/{len(nt)}"

    lines = ["| Detector | Branch view AUROC, S1→S2 [95% CI] | Branch view AUROC, S2→S1 | Vein identity AUROC, S1→S2 | "
             "Robot replay: views found | Robot replay: false alarms on wrong-vein episodes |",
             "|---|---|---|---|---|---|"]
    for meth, name in ROWS:
        a = m(meth, "branch_view", "s1_to_s2")
        ci = a["auroc_ci"]
        meth_rb = "time_only_elapsed" if meth == "time_only_frac" else meth
        s, f = rb(meth_rb)
        lines.append(f"| {name} | {a['auroc']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | "
                     f"{m(meth, 'branch_view', 's2_to_s1')['auroc']:.2f} | {m(meth, 'vein_identity', 's1_to_s2')['auroc']:.2f} | "
                     f"{s} | {f} |")
    return "\n".join(lines)


def key_numbers() -> dict[str, str]:
    g = lambda meth, task, sp="s1_to_s2": read_json(RESULTS / "metrics" / f"{score_name(meth, task, sp)}.json")["auroc"]  # noqa: E731
    st = read_json(RESULTS / "exact_tests.json")["lora_vs"]["time_only_frac"]
    deg = read_json(RESULTS / "degradation.json")["groot_frozen_bmode"]
    fa = read_json(RESULTS / "faithfulness.json")
    return {
        "time": f"{g('time_only_frac', 'branch_view'):.2f}", "lora": f"{g('groot_lora', 'branch_view'):.2f}",
        "best_img": f"{max(g(x, 'branch_view') for x, _ in ROWS[1:]):.2f}", "p": f"{st['p']:.3f}", "p_holm": f"{st['p_holm']:.2f}",
        "vein_frozen": f"{g('groot_frozen_bmode', 'vein_identity'):.2f}", "vein_time": f"{g('time_only_frac', 'vein_identity'):.2f}",
        "same": f"{deg['other_episode_same_session']:.2f}", "new": f"{deg['new_session_mean']:.2f}",
        "faith_rows": str(len(fa["rows"])), "faith_diff": f"{max(abs(r['diff']) for r in fa['rows']):.4f}",
    }


def fill(readme: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- AUTO:{name}:START -->)(.*?)(<!-- AUTO:{name}:END -->)", re.S)
    if not pat.search(readme):
        raise SystemExit(f"README has no AUTO:{name} block")
    return pat.sub(lambda mm: f"{mm.group(1)}\n{body}\n{mm.group(3)}", readme)


def main() -> int:
    pilot_only("make_readme_assets.py")
    OUT.mkdir(parents=True, exist_ok=True)
    lab = pd.read_parquet(LABELS / "frames.parquet")
    pngs()
    replay_gif(lab)
    k = key_numbers()
    readme = ROOT_README.read_text()
    readme = fill(readme, "results", results_table())
    readme = fill(readme, "headline", (
        f"> On the pilot data, a detector that **sees no image at all** (only how long the episode has been running) "
        f"reaches a branch-view AUROC of **{k['time']}** on a held-out session. The best image-based detector reaches "
        f"{k['best_img']}, and GR00T-H adapted with LoRA reaches {k['lora']} (exact paired permutation p = {k['p']}, {k['p_holm']} after correction for seven comparisons). "
        f"On the secondary task, recognising the bifurcated vein, frozen GR00T-H features reach {k['vein_frozen']} "
        f"against {k['vein_time']} for the time-only control."))
    readme = fill(readme, "shortcut", (
        f"Image features look excellent on **unseen episodes of a session they were trained on** (frozen GR00T-H: "
        f"AUROC {k['same']}) and collapse on **a new session** ({k['new']}). An episode-level split would have reported a "
        f"working detector; the session-level split shows the opposite."))
    readme = fill(readme, "faith", (
        f"The code base reproduces all {k['faith_rows']} view-head results of the source study from its cached features "
        f"(largest difference {k['faith_diff']} AUROC) before any new claim is made."))
    ROOT_README.write_text(readme)
    print(sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
