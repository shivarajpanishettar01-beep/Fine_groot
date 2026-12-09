#!/usr/bin/env python
"""Emit LaTeX table fragments into paper/tables/ from runs/eval/**/val.json."""
from __future__ import annotations
import json, glob, os, re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TAB = REPO / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
BASE = {"zero_delta", "copy_last", "constant_velocity", "oracle"}
NICE = {"zero_delta": "\\texttt{zero\\_delta}", "copy_last": "\\texttt{copy\\_last}",
        "constant_velocity": "\\texttt{constant\\_velocity}"}


def load(pat):
    f = sorted(glob.glob(str(REPO / pat)))
    return json.load(open(f[0])) if f else None


def mk(j):
    return next((k for k in j["methods"] if k not in BASE), None)


def w(name, s):
    # The final row terminator is STRIPPED deliberately, and the .tex template
    # supplies it: "\inputtable{x} \\" before \bottomrule.
    #
    # A fragment that ends with "\\" cannot be \input inside a tabular. TeX's
    # "\\" scans ahead for an optional [len] argument, that scan crosses the
    # end-of-file boundary, and it swallows the following \bottomrule -- which
    # then raises "Misplaced \noalign". Verified against a minimal example,
    # 2026-09-12. Do not "fix" this by adding the "\\" back.
    body = s.rstrip()
    if body.endswith("\\\\"):
        body = body[:-2].rstrip()
    # Two shapes cannot be \input inside a tabular. Fail loudly rather than
    # emit a fragment that breaks the build several tables later.
    assert not body.lstrip().startswith("\\multicolumn"), (
        f"{name}: a fragment must not START with \\multicolumn -- \\input has "
        f"already begun the cell, so TeX raises 'Misplaced \\omit'. Use a "
        f"heading in column 1 with empty trailing cells instead."
    )
    assert not body.rstrip().split("\n")[-1].strip().startswith(
        ("\\addlinespace", "\\midrule", "\\cmidrule")), (
        f"{name}: a fragment must not END with a \\noalign command -- the "
        f"template appends the row terminator after it."
    )
    (TAB / f"{name}.tex").write_text(body + "\n")
    print(f"  wrote tables/{name}.tex")


def headline(pat, name):
    j = load(pat)
    if not j:
        return
    m, k = j["methods"], mk(j)
    b = m["copy_last"]["overall"]
    L = []
    for key in ["zero_delta", "copy_last", "constant_velocity", k]:
        if key not in m:
            continue
        o = m[key]["overall"]
        lab = NICE.get(key, "\\textbf{GR00T-H (vision-only)}")
        cells = [f"{o['trans_mae_mm']:.3f}", f"{o['rot_mae_deg']:.3f}",
                 f"{o['endpoint_drift_mm']:.3f}", f"{o['sign_agreement']:.3f}",
                 f"{o['trans_mae_mm']/b['trans_mae_mm']:.3f}",
                 f"{o['rot_mae_deg']/b['rot_mae_deg']:.3f}",
                 f"{o['endpoint_drift_mm']/b['endpoint_drift_mm']:.3f}"]
        if key == k:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    w(name, "\n".join(L))
    w(name + "_meta", f"{j['n_episodes']:,} episodes, {j['n_samples']:,} chunks, "
                      f"horizon {j['horizon']}")


def best_checkpoint_glob(pattern):
    """The `*/val.json` glob of the best-scoring checkpoint eval under `pattern`.

    Written so a headline table follows the val curve instead of naming a step
    that was best on the day the call was written. Returns None when nothing
    has been scored yet, which keeps `make tables` working mid-sweep.
    """
    best, best_v = None, float("inf")
    for d in sorted(glob.glob(str(REPO / pattern))):
        f = glob.glob(os.path.join(d, "*", "val.json"))
        if not f:
            continue
        j = json.load(open(f[0]))
        k = mk(j)
        v = j["methods"][k]["overall"]["trans_mae_mm"]
        if v < best_v:
            best, best_v = d, v
    if best is None:
        return None
    return os.path.relpath(best, REPO) + "/*/val.json"


def phases(pat, name):
    j = load(pat)
    if not j:
        return
    m, k = j["methods"], mk(j)
    bp = m[k].get("by_phase") or {}
    order = [p for p in ["approach", "contact_onset", "sweeping", "holding"] if p in bp]
    L = []
    for p in order:
        cl = (m["copy_last"].get("by_phase") or {}).get(p, {}).get("trans_mae_mm")
        zd = (m["zero_delta"].get("by_phase") or {}).get(p, {}).get("trans_mae_mm")
        v = bp[p]["trans_mae_mm"]
        n = bp[p].get("n")
        r = f"{v/cl:.2f}$\\times$" if (cl and v) else "--"
        verdict = ("\\textbf{wins}" if (cl and v and v / cl < 0.9)
                   else "ties" if (cl and v and v / cl <= 1.05) else "loses")
        pname = p.replace("_", "\\_")
        zds = "--" if zd is None else ("%.3f" % zd)
        cls = "--" if cl is None else ("%.3f" % cl)
        L.append("\\texttt{%s} & %s & %s & %s & %.3f & %s & %s \\\\"
                 % (pname, n, zds, cls, v, r, verdict))
    w(name, "\n".join(L))


def per_step(pat, name, picks):
    j = load(pat)
    if not j:
        return
    m, k = j["methods"], mk(j)
    steps = m[k]["per_step"]["step"]
    L = []
    for s in picks:
        if s not in steps:
            continue
        i = steps.index(s)
        row = [f"{m[x]['per_step']['trans_mae_mm'][i]:.3f}"
               for x in ["zero_delta", "copy_last", k] if m.get(x, {}).get("per_step")]
        L.append(f"{s} & " + " & ".join(row) + " \\\\")
    w(name, "\n".join(L))


def arms(name):
    rows = [("identical 60-episode subset, seed 0",
             "runs/eval/sweep-k1/*/val.json", "runs/eval/hkbu-usonly-SANITY-60ep/*/val.json"),
            ("full HKBU val (1{,}056 ep / 6{,}942 chunks)",
             "runs/eval/hkbu_state-ckpt20000-val/*/val.json",
             "runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/*/val.json")]
    L = []
    for i, (label, ps, pv) in enumerate(rows):
        # NOT \multicolumn. This fragment is \input inside a tabular, and
        # \multicolumn must be the first token of a CELL -- \input has already
        # begun the cell by the time TeX sees it, which raises "Misplaced
        # \omit". A group heading in column 1 with empty trailing cells reads
        # the same and survives \input. Verified 2026-09-12.
        if i:
            L.append("\\addlinespace")
        L.append(f"\\emph{{{label}}} & & & & & \\\\")
        for arm, pat in (("state visible", ps), ("\\textbf{state zeroed}", pv)):
            j = load(pat)
            if not j:
                continue
            m = j["methods"]; k = mk(j)
            b = m["copy_last"]["overall"]; o = m[k]["overall"]
            sv = j.get("model_state_visible")
            # Older evals predate this field. Say so rather than printing "None",
            # which reads like a measured value.
            sv = {True: "yes", False: "\\textbf{no}", None: "not recorded"}.get(sv, str(sv))
            L.append(f"\\quad {arm} & {sv} & "
                     f"{o['trans_mae_mm']/b['trans_mae_mm']:.3f} & "
                     f"{o['rot_mae_deg']/b['rot_mae_deg']:.3f} & "
                     f"{o['endpoint_drift_mm']/b['endpoint_drift_mm']:.3f} & "
                     f"{m[k]['per_step']['trans_mae_mm'][0]:.3f} \\\\")
    w(name, "\n".join(L))


def plateau(name):
    rows = []
    for d in sorted(glob.glob(str(REPO / "runs/eval/hkbu-checkpoint-*-val"))):
        f = glob.glob(os.path.join(d, "*", "val.json"))
        if not f:
            continue
        j = json.load(open(f[0])); m = j["methods"]; k = mk(j)
        st = int(re.search(r"checkpoint-(\d+)", d).group(1))
        rows.append((st, m[k]["overall"]["trans_mae_mm"],
                     m["copy_last"]["overall"]["trans_mae_mm"],
                     m[k]["overall"]["rot_mae_deg"] / m["copy_last"]["overall"]["rot_mae_deg"]))
    rows.sort()
    L = [f"{st:,} & {v:.3f} & {v/cl:.3f} & {rr:.3f} \\\\" for st, v, cl, rr in rows]
    if rows:
        sp = (max(r[1] for r in rows) - min(r[1] for r in rows)) / min(r[1] for r in rows) * 100
        w(name + "_spread", f"{sp:.1f}")
    w(name, "\n".join(L))


def rig(name, pattern="runs/eval/rig18-checkpoint-*-val"):
    """Rig fine-tune checkpoint curve.

    `pattern` is a parameter because there are now TWO rig builds with DIFFERENT
    held-out episodes, and their numbers are not comparable (docs/EXPERIMENT_PLAN.md
    section 0):

      rig18     v1 `rig_force_18hz`     3/2/1 split, val = clp-2a, clp-3
      rig18v2   v2 `rig_force_18hz_v2`  6/2/2 split, val = clp-2,  clp-2a

    Emit them as separate tables and label the split in the caption. Do not
    merge them into one table.
    """
    rows = []
    for d in sorted(glob.glob(str(REPO / pattern))):
        f = glob.glob(os.path.join(d, "*", "val.json"))
        if not f:
            continue
        j = json.load(open(f[0])); m = j["methods"]; k = mk(j)
        st = int(re.search(r"checkpoint-(\d+)", d).group(1))
        rows.append((st, m[k]["overall"]["trans_mae_mm"], m[k]["overall"]["rot_mae_deg"],
                     m["copy_last"]["overall"]["trans_mae_mm"]))
    rows.sort()
    best = min(rows, key=lambda r: r[1])[0] if rows else None
    L = []
    for st, v, rd, cl in rows:
        star = "\\textbf{" if st == best else ""
        end = "}" if st == best else ""
        L.append(f"{star}{st:,}{end} & {star}{v:.3f}{end} & {rd:.3f} & {v/cl:.2f}$\\times$ \\\\")
    w(name, "\n".join(L))


def ksweep(name):
    L = []
    for kk in (1, 2, 4):
        j = load(f"runs/eval/sweep-k{kk}/*/val.json")
        if not j:
            continue
        m = j["methods"]; k = mk(j); b = m["copy_last"]["overall"]; o = m[k]["overall"]
        lat = glob.glob(str(REPO / f"runs/eval/sweep-k{kk}/*/latency_*.json"))
        ms = json.load(open(lat[0]))["median_ms"] if lat else float("nan")
        L.append(f"{kk} & {o['trans_mae_mm']/b['trans_mae_mm']:.3f} & "
                 f"{o['rot_mae_deg']/b['rot_mae_deg']:.3f} & "
                 f"{o['endpoint_drift_mm']/b['endpoint_drift_mm']:.3f} & "
                 f"{m[k]['per_step']['trans_mae_mm'][0]:.3f} & {ms:.1f} \\\\")
    w(name, "\n".join(L))


def rig_v2_episodes(name):
    """Per-episode rig results, model beside baselines, plus the blow-up rate.

    The aggregate number hides that this policy fails on one of four episodes.
    Per-episode is the only view that shows it, which is why this table exists.
    """
    import numpy as np
    import csv as _csv
    BAG = {6: "clp-2", 7: "clp-2a", 8: "clp-3", 9: "clp-4"}
    base, mod, trav, blow = {}, {}, {}, {}
    for sp in ("val", "test"):
        b = REPO / f"runs/eval/rig18v2-baselines/baselines/{sp}/episodes.csv"
        if b.exists():
            for r in _csv.DictReader(open(b)):
                base[(int(r["episode_index"]), r["method"])] = float(r["trans_mae_mm"])
        m = REPO / f"runs/eval/rig18v2-usonly-ckpt2000-episodes/ft_ckpt2000/{sp}/episodes.csv"
        if m.exists():
            for r in _csv.DictReader(open(m)):
                if r["method"].startswith("ft_"):
                    mod[int(r["episode_index"])] = (float(r["trans_mae_mm"]),
                                                   int(r["n_chunks"]), sp)
        for f in sorted(glob.glob(str(
                REPO / f"runs/eval/rig18v2-usonly-ckpt2000-episodes/ft_ckpt2000/{sp}/episodes/*/arrays.npz"))):
            ep = int(os.path.basename(os.path.dirname(f)).split("_")[1])
            d = np.load(f)
            k = [x for x in d if x.startswith("pred_ft")][0]
            pm = np.linalg.norm(d[k][:, -1, :3], axis=1) * 1000
            am = np.linalg.norm(d["target"][:, -1, :3], axis=1) * 1000
            trav[ep] = float(np.median(am))
            blow[ep] = float(((pm > 5) & (am < 1)).mean() * 100)
    if not mod:
        return
    L = []
    for ep in sorted(mod):
        v, n, sp = mod[ep]
        z = base.get((ep, "zero_delta"), float("nan"))
        c = base.get((ep, "copy_last"), float("nan"))
        cv = base.get((ep, "constant_velocity"), float("nan"))
        L.append(f"\\texttt{{{BAG[ep]}}} & {sp} & {n} & {trav[ep]:.2f} & "
                 f"{z:.3f} & {c:.3f} & {cv:.3f} & {v:.3f} & {v/z:.2f}$\\times$ & "
                 f"{blow[ep]:.1f}\\% \\\\")
    w(name, "\n".join(L))


def rig_v2_axes(name):
    """Actual probe displacement by phase and axis -- why z is not like x or y."""
    import numpy as np
    SP = {6: "val", 7: "val", 8: "test", 9: "test"}
    A = {p: {"x": [], "y": [], "z": []}
         for p in ("sweeping", "holding", "approach", "contact_onset")}
    for ep, sp in SP.items():
        f = REPO / (f"runs/eval/rig18v2-usonly-ckpt2000-episodes/ft_ckpt2000/"
                    f"{sp}/episodes/episode_{ep:06d}/arrays.npz")
        if not f.exists():
            return
        d = np.load(f)
        T = d["target"][:, -1, :3] * 1000
        for pname in A:
            m = d["phase"] == pname
            if m.any():
                for j, ax in enumerate("xyz"):
                    A[pname][ax].append(np.abs(T[m, j]))
    L = []
    for pname in ("sweeping", "holding", "approach", "contact_onset"):
        if not A[pname]["x"]:
            continue
        x, y, z = (np.concatenate(A[pname][a]) for a in "xyz")
        L.append(f"\\texttt{{{pname.replace('_', chr(92)+'_')}}} & {len(x)} & "
                 f"{np.median(x):.2f} & {x.max():.2f} & "
                 f"{np.median(y):.2f} & {y.max():.2f} & "
                 f"{np.median(z):.2f} & {np.percentile(z, 95):.2f} & {z.max():.2f} \\\\")
    w(name, "\n".join(L))


def rig_v2_chunks(name):
    """Ten individual chunks: actual vs policy vs copy_last, over the horizon."""
    import numpy as np
    SP = {6: "val", 7: "val", 8: "test", 9: "test"}
    BAG = {6: "clp-2", 7: "clp-2a", 8: "clp-3", 9: "clp-4"}
    WANT = [(6, 230), (6, 430), (7, 140), (7, 300), (6, 190),
            (7, 725), (8, 220), (6, 880), (7, 920), (9, 355)]
    L = []
    for ep, tt in WANT:
        f = REPO / (f"runs/eval/rig18v2-usonly-ckpt2000-episodes/ft_ckpt2000/"
                    f"{SP[ep]}/episodes/episode_{ep:06d}/arrays.npz")
        if not f.exists():
            return
        d = np.load(f)
        k = [x for x in d if x.startswith("pred_ft")][0]
        w_ = np.where(d["t"] == tt)[0]
        if not len(w_):
            continue
        i = int(w_[0])
        a = d["target"][i, -1, :3] * 1000
        q = d[k][i, -1, :3] * 1000
        c = d["pred_copy_last"][i, -1, :3] * 1000
        ph = str(d["phase"][i]).replace("_", chr(92) + "_")
        miss = float(np.linalg.norm(q - a))
        cmiss = float(np.linalg.norm(c - a))
        bold = "\\bfseries " if miss > 5 else ""
        L.append(f"{bold}\\texttt{{{BAG[ep]}}} & {bold}{tt} & {bold}\\texttt{{{ph}}} & "
                 f"{bold}{a[0]:+.2f} & {bold}{a[1]:+.2f} & {bold}{a[2]:+.2f} & "
                 f"{bold}{q[0]:+.2f} & {bold}{q[1]:+.2f} & {bold}{q[2]:+.2f} & "
                 f"{bold}{miss:.2f} & {bold}{cmiss:.2f} \\\\")
    w(name, "\n".join(L))


def latency(name):
    f = glob.glob(str(REPO / "runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/*/latency_*.json"))
    if not f:
        return
    d = json.load(open(f[0]))
    w(name, f"{d['n']:,} & {d['mean_ms']:.1f} & {d['median_ms']:.1f} & "
            f"{d['p95_ms']:.1f} & {d['max_ms']:.1f} \\\\")


if __name__ == "__main__":
    print("generating tables into paper/tables/")
    headline("runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/*/val.json", "hkbu_headline")
    headline("runs/eval/tum_usonly-cotrain-tum-hkbu-usonly-val/*/val.json", "tum_headline")
    phases("runs/eval/tum_usonly-cotrain-tum-hkbu-usonly-val/*/val.json", "tum_phases")
    per_step("runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/*/val.json", "hkbu_per_step",
             [1, 2, 3, 4, 6, 8, 12, 16])
    per_step("runs/eval/tum_usonly-cotrain-tum-hkbu-usonly-val/*/val.json", "tum_per_step",
             [1, 2, 5, 10, 15, 25, 40, 50])
    arms("arms")
    plateau("plateau")
    rig("rig_checkpoints")
    # v2: vision-only fine-tune on rig_force_18hz_v2. Separate table, separate
    # val episodes -- see the docstring on rig().
    rig_v2_episodes("rig_v2_episodes")
    rig_v2_axes("rig_v2_axes")
    rig_v2_chunks("rig_v2_chunks")
    rig("rig_v2_usonly_checkpoints",
        "runs/eval/rig18v2-usonly-checkpoint-*-val")
    headline("runs/eval/rig18v2-usonly-checkpoint-2000-val/*/val.json",
             "rig_v2_usonly_headline")
    phases("runs/eval/rig18v2-usonly-checkpoint-2000-val/*/val.json",
           "rig_v2_usonly_phases")
    headline("runs/eval/rig18v2-usonly-transfer-checkpoint-40000/*/val.json",
             "rig_v2_usonly_transfer")
    # TUM-only state arm (2026-09-12). Its own checkpoint curve, and a headline
    # that tracks whichever checkpoint won on val rather than a hard-coded step.
    rig("tum_usonly_state_checkpoints",
        "runs/eval/tum_usonly_state-checkpoint-*-val")
    _best = best_checkpoint_glob("runs/eval/tum_usonly_state-checkpoint-*-val")
    if _best:
        headline(_best, "tum_usonly_state_headline")
        phases(_best, "tum_usonly_state_phases")
    ksweep("ksweep")
    latency("latency")
    print("done")
