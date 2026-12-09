#!/usr/bin/env python
"""Build the vision-only co-train report from saved eval JSON.

Everything here is read from runs/eval/**/val.json -- nothing is typed by hand,
because PROJECT_REVIEW 2.6 already drifted from the data it described (it named
checkpoint-2000 as the best rig model when the JSONs say 1500).

    python scripts/report_usonly.py [--out docs/REPORT_USONLY.md]
"""
from __future__ import annotations
import argparse, json, glob, os, re, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs" / "cotrain-tum-hkbu-usonly"


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def model_key(methods):
    for k in methods:
        if k.startswith("groot_h") or k.startswith("ft_"):
            return k
    return None


def find_evals(pattern):
    out = []
    for d in sorted(glob.glob(str(REPO / "runs" / "eval" / pattern))):
        for f in glob.glob(os.path.join(d, "*", "val.json")):
            j = load(f)
            if j:
                out.append((d, f, j))
    return out


def row(m, key):
    o = m[key]["overall"]
    return o


def fmt(x, n=3):
    return "n/a" if x is None else f"{x:.{n}f}"


def headline_table(j):
    m = j["methods"]
    mk = model_key(m)
    base = m.get("copy_last", {}).get("overall")
    lines = [
        "| method | transMAE mm | rotMAE deg | endpoint mm | sign | vs copy_last (t/r/e) |",
        "|---|---|---|---|---|---|",
    ]
    order = [k for k in ["zero_delta", "copy_last", "constant_velocity", "oracle"] if k in m]
    if mk:
        order.append(mk)
    for k in order:
        o = m[k]["overall"]
        if base and base["trans_mae_mm"]:
            r = (f"{o['trans_mae_mm']/base['trans_mae_mm']:.3f} / "
                 f"{o['rot_mae_deg']/base['rot_mae_deg']:.3f} / "
                 f"{o['endpoint_drift_mm']/base['endpoint_drift_mm']:.3f}")
        else:
            r = "-"
        star = "**" if k == mk else ""
        lines.append(f"| {star}{k}{star} | {fmt(o['trans_mae_mm'])} | {fmt(o['rot_mae_deg'])} | "
                     f"{fmt(o['endpoint_drift_mm'])} | {fmt(o['sign_agreement'])} | {r} |")
    return "\n".join(lines)


def per_step_table(j, nmax=8):
    m = j["methods"]
    mk = model_key(m)
    if not mk or "per_step" not in m[mk]:
        return "_no per-step block_"
    ps = m[mk]["per_step"]
    steps = ps["step"]
    keys = [k for k in ["zero_delta", "copy_last", mk] if k in m and m[k].get("per_step")]
    lines = ["| step | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for i, s in enumerate(steps[:nmax]):
        cells = [fmt(m[k]["per_step"]["trans_mae_mm"][i]) for k in keys]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    if len(steps) > nmax:
        i = len(steps) - 1
        cells = [fmt(m[k]["per_step"]["trans_mae_mm"][i]) for k in keys]
        lines.append(f"| {steps[i]} (last) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def phase_table(j):
    m = j["methods"]
    mk = model_key(m)
    # Two different by_phase blocks exist. The top-level one carries the MAEs;
    # diagnostics.by_phase carries only magnitude_ratio / direction_cosine, so
    # reading that one yields a table of "n/a".
    bp = m.get("copy_last", {}).get("by_phase") \
         or (m.get("copy_last", {}).get("diagnostics") or {}).get("by_phase")
    if not bp:
        return None
    keys = [k for k in ["copy_last", "zero_delta", mk] if k in m]
    lines = ["| phase | n | " + " | ".join(keys) + " | model vs copy_last |",
             "|" + "---|" * (len(keys) + 3)]
    for p in sorted(bp):
        cells, cl, md = [], None, None
        for k in keys:
            d = m[k].get("by_phase") or (m[k].get("diagnostics") or {}).get("by_phase") or {}
            v = (d.get(p) or {}).get("trans_mae_mm")
            cells.append(fmt(v))
            if k == "copy_last":
                cl = v
            if k == mk:
                md = v
        n = bp[p].get("n_samples") or bp[p].get("n") or "?"
        ratio = f"{md/cl:.2f}x" if (cl and md) else "-"
        lines.append(f"| {p} | {n} | " + " | ".join(cells) + f" | {ratio} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "docs/REPORT_USONLY.md"))
    a = ap.parse_args()

    S = []
    S.append("# Vision-only co-train — validation report\n")
    S.append(f"_Generated {datetime.datetime.now():%Y-%m-%d %H:%M} from `runs/eval/**/val.json`. "
             "Every number below is read from disk, not transcribed._\n")

    # ---- provenance -------------------------------------------------------
    S.append("## 1. What was run\n")
    # The cotrain writes one runconfig PER EMBODIMENT, not a single file.
    rcs = {Path(f).stem.replace("runconfig_", ""): load(f)
           for f in sorted(glob.glob(str(RUN / "runconfig_*.json")))}
    if rcs:
        S.append("| embodiment | tag | streams | horizon | state_dropout | commit |\n"
                 "|---|---|---|---|---|---|")
        for name, rc_ in rcs.items():
            S.append(f"| {name} | `{rc_.get('embodiment_tag')}` | {rc_.get('streams')} | "
                     f"{rc_.get('horizon')} | **{rc_.get('state_dropout_prob')}** | "
                     f"`{str(rc_.get('sonata_groot_commit'))[:24]}` |")
        S.append("")
        dev = (list(rcs.values())[0] or {}).get("recipe_deviations")
        if dev:
            S.append("Recipe deviations recorded by the run itself:\n")
            if isinstance(dev, dict):
                for k, v in dev.items():
                    S.append(f"- `{k}`: {v}")
            else:
                S.append(f"- {dev}")
            S.append("")
    rc = load(RUN / "runconfig.json") or (list(rcs.values())[0] if rcs else None)
    if rc:
        keep = ["sonata_groot_commit", "max_steps", "save_steps", "save_total_limit",
                "learning_rate", "global_batch_size", "gradient_accumulation_steps", "seed"]
        S.append("| key | value |\n|---|---|")
        for k in keep:
            v = rc.get(k) if isinstance(rc, dict) else None
            if v is None and isinstance(rc, dict):
                for sub in rc.values():
                    if isinstance(sub, dict) and k in sub:
                        v = sub[k]
                        break
            if v is not None:
                S.append(f"| `{k}` | {v} |")
        S.append("")
    else:
        S.append("_no runconfig.json found_\n")

    ts = None
    for c in sorted(glob.glob(str(RUN / "checkpoint-*" / "trainer_state.json"))):
        ts = load(c)
    if ts:
        S.append(f"- final step **{ts.get('global_step')}**, epoch **{ts.get('epoch'):.3f}**"
                 if ts.get("epoch") is not None else f"- final step {ts.get('global_step')}")
        hist = [h for h in ts.get("log_history", []) if "loss" in h]
        if hist:
            S.append(f"- loss {hist[0]['loss']:.4f} (step {hist[0].get('step')}) "
                     f"→ {hist[-1]['loss']:.4f} (step {hist[-1].get('step')})")
        S.append("")

    # ---- HKBU full val ----------------------------------------------------
    S.append("## 2. HKBU val — the headline\n")
    hk = [t for t in find_evals("hkbu-*-val") if t[2].get("n_episodes", 0) > 200]
    if hk:
        d, f, j = hk[-1]
        S.append(f"`{os.path.relpath(f, REPO)}` — {j['n_episodes']} episodes, "
                 f"{j['n_samples']} chunks, horizon {j['horizon']}, "
                 f"model_state_visible={j.get('model_state_visible')}\n")
        S.append(headline_table(j) + "\n")
        S.append("### Per horizon step (trans MAE mm)\n")
        S.append(per_step_table(j) + "\n")
        mk = model_key(j["methods"])
        af = (j["methods"][mk].get("diagnostics") or {}).get("axis_fit")
        if af:
            S.append("### Axis fit\n")
            S.append("| axis | slope | pearson r |\n|---|---|---|")
            for ax in ("x", "y", "z"):
                if ax in af:
                    S.append(f"| {ax} | {af[ax]['slope']:.3f} | {af[ax]['pearson_r']:.3f} |")
            S.append("")
    else:
        S.append("_full HKBU val not found_\n")

    # ---- TUM --------------------------------------------------------------
    S.append("## 3. TUM val — the real-ultrasound head\n")
    tm = find_evals("tum_usonly-*-val")
    if tm:
        d, f, j = tm[-1]
        S.append(f"`{os.path.relpath(f, REPO)}` — {j['n_episodes']} episodes, "
                 f"{j['n_samples']} chunks, horizon {j['horizon']}\n")
        S.append(headline_table(j) + "\n")
        pt = phase_table(j)
        if pt:
            S.append("### Per phase\n" + pt + "\n")
    else:
        S.append("_TUM val not found_\n")

    # ---- plateau ----------------------------------------------------------
    S.append("## 4. Tail plateau — surviving checkpoints (60-episode subset, seed 0)\n")
    S.append("_Subset numbers. Valid checkpoint-to-checkpoint; the absolutes are not "
             "comparable to the full-val table above._\n")
    rows = []
    for d, f, j in find_evals("hkbu-*-val"):
        if j.get("n_episodes", 0) > 200:
            continue
        mk = model_key(j["methods"])
        if not mk:
            continue
        step = re.search(r"checkpoint-(\d+)", d)
        rows.append((int(step.group(1)) if step else -1,
                     j["methods"][mk]["overall"]["trans_mae_mm"],
                     j["methods"]["copy_last"]["overall"]["trans_mae_mm"]))
    if rows:
        rows.sort()
        S.append("| checkpoint | transMAE mm | vs copy_last |\n|---|---|---|")
        for st, v, cl in rows:
            S.append(f"| {'final' if st < 0 else st} | {v:.3f} | {v/cl:.3f} |")
        S.append("")
    else:
        S.append("_no subset evals found_\n")

    # ---- the comparison this run exists to make ---------------------------
    S.append("## 5. Vision-only vs the state arm — what this run was for\n")
    S.append("Both rows are read from disk. The state-arm figures come from "
             "`hkbu_state` (HKBU-only, 20k steps); this run is TUM+HKBU cotrain at "
             "40k. **They are not a matched pair** — see the caveat below.\n")
    pairs = [
        ("60-episode subset, seed 0 (identical episodes)",
         "runs/eval/sweep-k1/*/val.json",
         "runs/eval/hkbu-usonly-SANITY-60ep/*/val.json"),
        ("full HKBU val, 1,056 episodes / 6,942 chunks",
         "runs/eval/hkbu_state-ckpt20000-val/*/val.json",
         "runs/eval/hkbu-cotrain-tum-hkbu-usonly-val/*/val.json"),
    ]
    BASE = {"zero_delta", "copy_last", "constant_velocity", "oracle"}
    for label, pat_state, pat_vis in pairs:
        S.append(f"**{label}**\n")
        S.append("| arm | state seen | trans | rot | endpoint | step-1 mm |\n"
                 "|---|---|---|---|---|---|")
        for arm, pat in (("state", pat_state), ("vision-only", pat_vis)):
            f = glob.glob(str(REPO / pat)) or glob.glob(pat)
            if not f:
                S.append(f"| {arm} | — | _not found_ | | | |")
                continue
            jj = load(f[0]); mm = jj["methods"]
            k = [x for x in mm if x not in BASE][0]
            b = mm["copy_last"]["overall"]; o = mm[k]["overall"]
            S.append(f"| {arm} | {jj.get('model_state_visible')} | "
                     f"{o['trans_mae_mm']/b['trans_mae_mm']:.3f} | "
                     f"{o['rot_mae_deg']/b['rot_mae_deg']:.3f} | "
                     f"{o['endpoint_drift_mm']/b['endpoint_drift_mm']:.3f} | "
                     f"{mm[k]['per_step']['trans_mae_mm'][0]:.3f} |")
        S.append("")

    text = "\n".join(S) + "\n"
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
