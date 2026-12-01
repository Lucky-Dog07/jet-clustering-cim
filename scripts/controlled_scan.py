"""Controlled N / K scan, offline, no device time.

The three samples change process, sqrt(s), N and K together. Here one factor
moves at a time on the SAME events:
  * K scan : every event of a process, all particles, K = 2..6;
  * N scan : every event, the N_sub highest-energy particles, fixed K.
For each (event, N, K) the reference is exclusive Durham (E-scheme) on exactly
those particles, computed here (validated against the stored FastJet labels at
full N). The bisection is the hardware pipeline with the device replaced by the
same greedy descent used as the per-split control (device and this control agree
to ~0.5%, offline_ablation.csv): raw d, T=127, n_start = 10 random starts per
split (the hardware returned 10 samples), selection by true within-group cost.
A float arm and the best-permutation uniform-random null are reported alongside.

usage: python controlled_scan.py
output: results/offline/controlled_scan.csv
"""
import os
import sys
import csv
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import run_ee_bisect_wuyue as rb  # noqa: E402

N_START = 10
KS = (2, 3, 4, 5, 6)
NSUBS = (20, 40, 60, 80)


def durham_exclusive(P, K):
    """Exclusive Durham with E-scheme recombination. P: (N,4) E,px,py,pz."""
    J = [p.copy() for p in P]
    mem = [[i] for i in range(len(P))]
    while len(J) > K:
        A = np.array(J)
        n = np.linalg.norm(A[:, 1:], axis=1)
        c = (A[:, 1:] @ A[:, 1:].T) / np.maximum(np.outer(n, n), 1e-12)
        E2 = np.minimum.outer(A[:, 0] ** 2, A[:, 0] ** 2)
        y = 2 * E2 * (1 - c)
        np.fill_diagonal(y, np.inf)
        i, j = np.unravel_index(np.argmin(y), y.shape)
        i, j = min(i, j), max(i, j)
        J[i] = J[i] + J[j]
        mem[i] += mem[j]
        del J[j], mem[j]
    lab = np.empty(len(P), int)
    for k, m in enumerate(mem):
        lab[m] = k
    return lab


def bisect(W, K, T, rng):
    lab = np.zeros(len(W), int)
    for _ in range(K - 1):
        mem = rb.pick_group(W, lab)
        if mem is None:
            break
        if T:
            M, _ = rb.build_split_ising(W, mem, T)
        else:
            M = W[np.ix_(mem, mem)] / 2.0
            np.fill_diagonal(M, 0.0)
        s, _ = rb.solve_split_local(M, W, mem, rng, n_restart=N_START)
        lab[mem[s > 0]] = lab.max() + 1
    return lab


def null_uniform(ref, K, rng, n=200):
    perms = np.array(list(itertools.permutations(range(K))))
    L = rng.integers(0, K, (n, len(ref)))
    cont = np.zeros((n, K, K), int)
    np.add.at(cont, (np.arange(n)[:, None], ref[None, :], L), 1)
    return float(cont[:, np.arange(K), perms].sum(axis=2).max(axis=1).mean() / len(ref))


def run_one(proc, ev, P, K, rng):
    E = P[:, 0]
    W = rb.eekt_distance(P[:, 1], P[:, 2], P[:, 3], E, compress=False)
    ref = durham_exclusive(P, K)
    return dict(process=proc, event=ev, N=len(P), K=K, sqrt_s={"Z": 91.2, "ZH": 240, "ttbar": 350}[proc],
                eff_T127=rb.jet_efficiency(bisect(W, K, 127, rng), ref, K),
                eff_float=rb.jet_efficiency(bisect(W, K, None, rng), ref, K),
                null=null_uniform(ref, K, rng))


def main():
    out = os.path.join(paths.OFFLINE, "controlled_scan.csv")
    rows = []
    for pi, proc in enumerate(("Z", "ZH", "ttbar")):
        d = np.load(os.path.join(paths.DATA, "real_data_delphes", f"eejets_{proc}.npz"), allow_pickle=True)
        n_ok = 0
        for ev in range(len(d["px"])):
            rng = np.random.default_rng([20261201, pi, ev])
            P = np.stack([np.asarray(d[k][ev], float) for k in ("E", "px", "py", "pz")], axis=1)
            K0 = rb.KMAP[proc]
            n_ok += rb.jet_efficiency(durham_exclusive(P, K0), np.asarray(d["eekt_label"][ev], int), K0) == 1.0
            for K in KS:
                rows.append(dict(scan="K", **run_one(proc, ev, P, K, rng)))
            order = np.argsort(-P[:, 0])
            for n in NSUBS:
                if n <= len(P):
                    rows.append(dict(scan="N", **run_one(proc, ev, P[order[:n]], K0, rng)))
        print(f"[{proc}] own Durham == FastJet labels in {n_ok}/{len(d['px'])} events", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")

    def show(sel, key):
        v = np.array([r[key] for r in sel])
        return f"{v.mean():.3f}+-{v.std(ddof=1) / np.sqrt(len(v)):.3f}"
    print("\nK scan (all particles; same events per column): eff_T127 / eff_float / null")
    for proc in ("Z", "ZH", "ttbar"):
        line = f"  {proc:6s}"
        for K in KS:
            s = [r for r in rows if r["scan"] == "K" and r["process"] == proc and r["K"] == K]
            line += f" K={K}: {show(s, 'eff_T127')}/{np.mean([r['eff_float'] for r in s]):.3f}/{np.mean([r['null'] for r in s]):.3f}"
        print(line)
    print("\nN scan (N highest-energy particles, process K): eff_T127 / eff_float / null [n events]")
    for proc in ("Z", "ZH", "ttbar"):
        line = f"  {proc:6s}"
        for n in NSUBS:
            s = [r for r in rows if r["scan"] == "N" and r["process"] == proc and r["N"] == n]
            if s:
                line += f" N={n}: {show(s, 'eff_T127')}/{np.mean([r['eff_float'] for r in s]):.3f}/{np.mean([r['null'] for r in s]):.3f} [{len(s)}]"
        print(line)


if __name__ == "__main__":
    main()
