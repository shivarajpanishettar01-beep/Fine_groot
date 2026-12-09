"""Summarise per_episode.jsonl for vein_1 + vein_2: baselines per session, phase and outcome."""
import json, sys
import numpy as np

VEINS = {'vein_1', 'vein_2'}
TRAIN = {('vein_1', 'session_20261123'), ('vein_2', 'session_20261124')}
rng = np.random.default_rng(0)
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r.get('vein') in VEINS and r.get('outcome') != 'discard']
errs = [r for r in rows if 'error' in r]
rows = [r for r in rows if 'error' not in r and r.get('n_chunks', 0) > 0]


def block(rs, phase=None):
    cl, cv, rcl, rcv, per = [], [], [], [], []
    for r in rs:
        m = np.ones(r['n_chunks'], bool) if phase is None else np.array(r['phase']) == phase
        if not m.any():
            continue
        a, b = np.array(r['e_cl'])[m], np.array(r['e_cv'])[m]
        cl += a.tolist(); cv += b.tolist()
        rcl += np.array(r['r_cl'])[m].tolist(); rcv += np.array(r['r_cv'])[m].tolist()
        per.append((a.mean(), b.mean()))
    if not cl:
        return None
    per = np.array(per); d = per[:, 1] - per[:, 0]
    boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return dict(n_episodes=len(per), n_chunks=len(cl),
                copy_last_mm=round(float(np.mean(cl)), 3), constant_velocity_mm=round(float(np.mean(cv)), 3),
                cv_over_cl=round(float(np.mean(cv) / np.mean(cl)), 3),
                copy_last_deg=round(float(np.mean(rcl)), 3), constant_velocity_deg=round(float(np.mean(rcv)), 3),
                paired_cv_minus_cl_mm=round(float(d.mean()), 3),
                ci95=[round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                cv_wins_episodes=int((d < 0).sum()))


out = {'definition': 'FPS 15, H 16 (1.07 s), translation MAE mm / rotation deg, mean over horizon; '
                     'contact |F|>2 N at chunk start; onset = window contains first 2 N crossing',
       'read_errors': [r['ep'] for r in errs]}
groups = {}
for r in rows:
    split = 'train' if (r['vein'], r['session']) in TRAIN else 'test'
    groups.setdefault(f"{r['vein']}/{r['session']} ({split})", []).append(r)
pool = lambda rs: [r for r in rs if r['outcome'] in ('success', 'recovery')]
for name, rs in sorted(groups.items()):
    out[name] = {'outcomes': {o: sum(r['outcome'] == o for r in rs) for o in ('success', 'recovery', 'failure')},
                 'success+recovery': {p or 'all': block(pool(rs), p) for p in (None, 'approach', 'onset', 'contact')},
                 'failure': block([r for r in rs if r['outcome'] == 'failure']),
                 'force_over_15N_episodes': sorted(f"{r['episode']}:{r['outcome']}:{r['F_max']:.1f}N"
                                                   for r in rs if r['F_max'] > 15),
                 'median_contact_frac': round(float(np.median([r['contact_frac'] for r in rs])), 2)}
test = [r for k, v in groups.items() if '(test)' in k for r in pool(v)]
out['ALL TEST (success+recovery)'] = {p or 'all': block(test, p) for p in (None, 'approach', 'onset', 'contact')}
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(json.dumps(out, indent=1))
