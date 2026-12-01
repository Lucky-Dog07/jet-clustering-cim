"""Soft-emission and collinear-splitting tests of the bisection pipeline.

Perturbations of each event (all events of each process):
  soft      add one particle with E = 1e-3 GeV in a random direction;
  collinear split the highest-energy particle into two collinear pieces
            (energy fractions z, 1-z with z = 0.5, and z = 0.1).
Exclusive Durham is IRC safe, so its partition of the original particles is
unchanged by construction (checked here). For the bisection pipeline (raw d,
same greedy solver as the per-split control, 10 starts, true-cost selection)
the observable is the fraction of ORIGINAL particles whose jet changes,
best permutation, between the unperturbed and the perturbed run. Solver
randomness alone also changes labels, so the baseline is the same pipeline
rerun on the unperturbed event with an independent seed. Float and T=127
are reported. The collinear pieces are scored as the parent (both must land
in the parent's jet for no change; a split parent counts as changed).

usage: python irc_test.py
output: results/offline/irc_test.csv
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import run_ee_bisect_wuyue as rb  # noqa: E402
from controlled_scan import bisect, durham_exclusive  # noqa: E402


def W_of(P):
    return rb.eekt_distance(P[:, 1], P[:, 2], P[:, 3], P[:, 0], compress=False)


def changed(a, b, K):
    return 1.0 - rb.jet_efficiency(b, a, K)


def main():
    rows = []
    for pi, proc in enumerate(("Z", "ZH", "ttbar")):
        K = rb.KMAP[proc]
        d = np.load(os.path.join(paths.DATA, "real_data_delphes", f"eejets_{proc}.npz"), allow_pickle=True)
        for ev in range(len(d["px"])):
            P = np.stack([np.asarray(d[k][ev], float) for k in ("E", "px", "py", "pz")], axis=1)
            N = len(P)
            g = np.random.default_rng([7, pi, ev])
            u = g.normal(size=3)
            soft = np.r_[1e-3, 1e-3 * u / np.linalg.norm(u)]
            i0 = int(np.argmax(P[:, 0]))
            variants = {"soft": (np.vstack([P, soft]), np.arange(N))}
            for z in (0.5, 0.1):
                Q = np.vstack([P, (1 - z) * P[i0]])
                Q[i0] = z * P[i0]
                variants[f"coll_z{z:g}"] = (Q, np.r_[np.arange(N)])   # parent index i0 kept
            for T in (None, 127):
                tag = "T127" if T else "flt"
                base = bisect(W_of(P), K, T, np.random.default_rng([1, pi, ev]))
                rerun = bisect(W_of(P), K, T, np.random.default_rng([2, pi, ev]))
                r = dict(process=proc, event=ev, N=N, K=K, arm=tag, seed_only=changed(base, rerun, K))
                for name, (Q, keep) in variants.items():
                    lab = bisect(W_of(Q), K, T, np.random.default_rng([1, pi, ev]))
                    sub = lab[keep].copy()
                    if name.startswith("coll") and lab[i0] != lab[-1]:
                        sub[i0] = -1                                 # parent split across jets
                    ok = sub >= 0
                    r[name] = 1.0 - (rb.jet_efficiency(sub[ok], base[keep][ok], K) * ok.sum()) / N
                    if T is None:
                        dl = durham_exclusive(Q, K)[keep]
                        r[f"durham_{name}"] = changed(durham_exclusive(P, K), dl, K)
                rows.append(r)
        print(f"[{proc}] done", flush=True)
    out = os.path.join(paths.OFFLINE, "irc_test.csv")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    print("\nmean fraction of original particles that change jet (best permutation)")
    print(f"{'proc':6s}{'arm':6s}{'seed only':>11s}{'soft':>8s}{'coll .5':>9s}{'coll .1':>9s}   events changed: soft / coll.5 / coll.1")
    for proc in ("Z", "ZH", "ttbar"):
        for arm in ("flt", "T127"):
            s = [r for r in rows if r["process"] == proc and r["arm"] == arm]
            m = lambda k: np.mean([r[k] for r in s])
            f = lambda k: np.mean([r[k] > 0 for r in s])
            print(f"{proc:6s}{arm:6s}{m('seed_only'):>11.4f}{m('soft'):>8.4f}{m('coll_z0.5'):>9.4f}{m('coll_z0.1'):>9.4f}"
                  f"   {f('soft'):.2f} / {f('coll_z0.5'):.2f} / {f('coll_z0.1'):.2f}  (seed-only {f('seed_only'):.2f})")
        s = [r for r in rows if r["process"] == proc and r["arm"] == "flt"]
        print(f"{proc:6s}Durham  soft {np.mean([r['durham_soft'] for r in s]):.4f}  "
              f"coll {np.mean([r['durham_coll_z0.5'] for r in s]):.4f}/{np.mean([r['durham_coll_z0.1'] for r in s]):.4f}")


if __name__ == "__main__":
    main()
