"""Signal scan + open-loop baselines (copy_last, constant_velocity) on raw us_teleop bags.

Reads /robot/tcp_pose, /robot/wrench, /teleop/twist straight from the MCAP bags.
Pose is resampled to FPS on a uniform grid; a chunk starts at every grid step t
with t-1 and t+H available. Error = mean over the H future steps of the
translation error (mm) / rotation angle error (deg) against the recorded pose.

Decisions (fixed before looking at any result):
  FPS=15 (wrist camera rate), H=16 (1.07 s), contact = |F| > 2 N at the chunk start,
  onset chunk = window [t, t+H] contains the first rising crossing of 2 N.
"""
import json, sys, glob, os
from multiprocessing import Pool
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R, Slerp
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

FPS, H, F_CONTACT = 15.0, 16, 2.0
TS = get_typestore(Stores.ROS2_HUMBLE)
TOPICS = ['/robot/tcp_pose', '/robot/wrench', '/teleop/twist']


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def read(ep):
    P, Q, tp, F, tf, V, tv = [], [], [], [], [], [], []
    with AnyReader([Path(ep)], default_typestore=TS) as r:
        cons = [c for c in r.connections if c.topic in TOPICS]
        for c, _, raw in r.messages(connections=cons):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == '/robot/tcp_pose':
                p, q = m.pose.position, m.pose.orientation
                P.append([p.x, p.y, p.z]); Q.append([q.x, q.y, q.z, q.w]); tp.append(stamp(m.header))
            elif c.topic == '/robot/wrench':
                f = m.wrench.force
                F.append(np.linalg.norm([f.x, f.y, f.z])); tf.append(stamp(m.header))
            else:
                l, a = m.twist.linear, m.twist.angular
                V.append([l.x, l.y, l.z, a.x, a.y, a.z]); tv.append(stamp(m.header))
    return (np.array(tp), np.array(P), np.array(Q), np.array(tf), np.array(F),
            np.array(tv), np.array(V))


def run(ep):
    meta = json.load(open(os.path.join(ep, 'meta.json')))
    out = dict(ep=ep, vein=meta.get('vein'), session=meta.get('session'), episode=meta.get('episode'),
               outcome=meta.get('outcome'))
    try:
        tp, P, Q, tf, F, tv, V = read(ep)
    except Exception as ex:  # noqa: BLE001
        out['error'] = repr(ex); return out
    o = np.argsort(tp); tp, P, Q = tp[o], P[o], Q[o]
    keep = np.r_[True, np.diff(tp) > 0]; tp, P, Q = tp[keep], P[keep], Q[keep]
    vl = np.linalg.norm(V[:, :3], axis=1); va = np.linalg.norm(V[:, 3:], axis=1)
    out.update(F_med=float(np.median(F)), F_p95=float(np.percentile(F, 95)), F_max=float(F.max()),
               contact_frac=float((F > F_CONTACT).mean()),
               twist_active=float(((vl > 1e-4) | (va > 1e-3)).mean()),
               path_mm=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() * 1e3))
    g = np.arange(tp[0], tp[-1], 1.0 / FPS)
    n = len(g)
    if n < H + 2:
        out['n_chunks'] = 0; return out
    Pg = np.stack([np.interp(g, tp, P[:, k]) for k in range(3)], 1) * 1e3  # mm
    Rg = Slerp(tp, R.from_quat(Q))(g)
    Fg = np.interp(g, tf, F)
    con = Fg > F_CONTACT
    rise = np.where(con[1:] & ~con[:-1])[0]
    onset = int(rise[0] + 1) if len(rise) else -1
    ts = np.arange(1, n - H)
    k = np.arange(1, H + 1)
    fut = Pg[ts[:, None] + k]                      # (N,H,3)
    cur = Pg[ts][:, None]
    vel = (Pg[ts] - Pg[ts - 1])[:, None]
    e_cl = np.linalg.norm(fut - cur, axis=2).mean(1)
    e_cv = np.linalg.norm(fut - (cur + vel * k[None, :, None]), axis=2).mean(1)
    # rotation: copy_last keeps R_t; constant_velocity repeats dR = R_t R_{t-1}^-1
    rot_cl, rot_cv = [], []
    for t in ts:
        Rt = Rg[t]; dR = Rt * Rg[t - 1].inv(); dv = dR.as_rotvec()
        tgt = Rg[t + k]
        rot_cl.append(np.degrees((tgt * Rt.inv()).magnitude()).mean())
        pred = R.from_rotvec(np.outer(k, dv)) * Rt
        rot_cv.append(np.degrees((tgt * pred.inv()).magnitude()).mean())
    phase = np.where(con[ts], 'contact', 'approach').astype(object)
    if onset >= 0:
        phase[(ts <= onset) & (ts + H >= onset)] = 'onset'
    out.update(n_chunks=int(len(ts)), onset_idx=onset, e_cl=e_cl.tolist(), e_cv=e_cv.tolist(),
               r_cl=rot_cl, r_cv=rot_cv, phase=phase.tolist())
    return out


if __name__ == '__main__':
    root, dst = sys.argv[1], sys.argv[2]
    eps = sorted(glob.glob(os.path.join(root, 'vein_*', 'session_*', 'episode_*')))
    with Pool(int(os.environ.get('NPROC', 30))) as pool:
        res = pool.map(run, eps, chunksize=1)
    with open(dst, 'w') as f:
        for r in res:
            f.write(json.dumps(r) + '\n')
    print(len(res), 'episodes ->', dst)
