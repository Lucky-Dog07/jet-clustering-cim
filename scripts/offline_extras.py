"""Offline analyses that need no device time.

  ablation            per-split, same instance, same sample count n:
              dev        device samples, best by true within-group cost
              dev+ls     same samples, each followed by greedy descent
              rnd        n uniform random spin vectors, best by true cost
              rnd+ls     n random starts + the same greedy descent
            Descent runs on the integer matrix the device received; every arm is
            scored on the true float objective. Selection never reads the reference.
  exact               (a) bisection splits with n <= 22 spins: brute-force ground
            state of the float objective and of the T=127 matrix, vs the device;
            (b) small one-hot instances (random particle subsets of real events):
            is the float / T=127 QUBO minimum feasible, and is it the true
            partition optimum, for lambda = c*max(w), Okawa N*max(w), tight max_i S_i.
  null                random-label efficiency with the same best-permutation
            statistic: uniform labels, and labels with the reference occupancies.
  d0                  bisection with w = log(1 + d/d0), d0 in GeV^2, float and T=127,
            bSB solver as bsb_offline.py; scored by efficiency and by the raw-d cost.

usage: python offline_extras.py {ablation|exact|null|d0} [args]
outputs: offline_<cmd>.csv
"""
import os
import sys
import csv
import glob
import json
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_ee_bisect_wuyue as rb                       # noqa: E402
import paths                                           # noqa: E402

KMAP = rb.KMAP
DATA = os.path.join(paths.DATA, "real_data_delphes")
STATE = os.path.join(paths.HW, "bisect_state_delphes.json")
POOLS = paths.RAW


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def se(v):
    v = np.asarray(v, float)
    return v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def descend(M, s, max_sweep=80):
    """Greedy single-flip descent on s M s (same rule as rb.solve_split_local)."""
    s = s.copy()
    for _ in range(max_sweep):
        changed = False
        for i in range(len(s)):
            if (float(M[i] @ s) - M[i, i] * s[i]) * s[i] > 0:
                s[i] *= -1
                changed = True
        if not changed:
            break
    return s


def cost_or_inf(W, mem, s):
    return rb.split_cost(W, mem, s) if len(np.unique(s)) > 1 else np.inf


def device_samples(event_key, task_id, n):
    f = glob.glob(os.path.join(POOLS, event_key, f"*_{task_id}.json"))
    if not f:
        return None
    recs = json.load(open(f[0]))["_out_data"]
    S = np.array([np.sign(np.asarray(r["solutionVector"], float)[:n]) for r in recs])
    S[S == 0] = 1
    return S


# ---------------------------------------------------------------- ablation
def cmd_ablation():
    st = json.load(open(STATE))
    rng = np.random.default_rng(20261201)
    rows, cache = [], {}
    for k, e in sorted(st.items()):
        for sp in e["splits"]:
            if not sp.get("fetched"):
                continue
            mem = np.asarray(sp["members"], int)
            n = len(mem)
            S = device_samples(k, sp["task_id"], n)
            if S is None:
                continue
            if k not in cache:
                cache = {k: rb.load_event(e["process"], e["event"])}
            W = cache[k]["W"]
            M, _ = rb.build_split_ising(W, mem)
            m = len(S)
            R = rng.choice([-1.0, 1.0], size=(m, n))
            arm = {
                "dev": min(cost_or_inf(W, mem, s) for s in S),
                "dev_ls": min(cost_or_inf(W, mem, descend(M, s)) for s in S),
                "rnd": min(cost_or_inf(W, mem, s) for s in R),
                "rnd_ls": min(cost_or_inf(W, mem, descend(M, s)) for s in R),
            }
            uni = rb.split_cost(W, mem, np.ones(n))
            rows.append(dict(process=e["process"], event=e["event"], round=sp["round"],
                             n_spin=n, n_samples=m, device=sp.get("device", "WuYue-QPU-Qboson-1000"),
                             cost_uniform=uni, **{f"cost_{a}": v for a, v in arm.items()}))
    write_csv(os.path.join(paths.OFFLINE, "offline_ablation.csv"), rows)
    print("\ncost relative to rnd+ls (n random starts + descent); <0 is better")
    print(f"{'proc':6s}{'n':>5s}{'dev':>16s}{'dev+ls':>16s}{'rnd':>16s}  dev<rnd+ls/tie/>")
    for p in KMAP:
        sub = [r for r in rows if r["process"] == p]
        ref = np.array([r["cost_rnd_ls"] for r in sub])
        line = f"{p:6s}{len(sub):>5d}"
        for a in ("dev", "dev_ls", "rnd"):
            v = (np.array([r[f"cost_{a}"] for r in sub]) - ref) / ref
            v = v[np.isfinite(v)]
            line += f"{np.mean(v):>+10.4f}+-{se(v):.4f}"
        d = (np.array([r["cost_dev"] for r in sub]) - ref) / ref
        line += f"  {(d < -1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d > 1e-9).sum()}"
        print(line)
    # removing each split's gain from the uniform state: fraction of the achievable gain
    print("\nfraction of the (uniform -> best-known) cost reduction achieved")
    for p in KMAP:
        sub = [r for r in rows if r["process"] == p]
        line = f"{p:6s}"
        for a in ("dev", "dev_ls", "rnd", "rnd_ls"):
            fr = []
            for r in sub:
                best = min(r[f"cost_{b}"] for b in ("dev", "dev_ls", "rnd", "rnd_ls"))
                g = r["cost_uniform"] - best
                if g > 0 and np.isfinite(r[f"cost_{a}"]):
                    fr.append((r["cost_uniform"] - r[f"cost_{a}"]) / g)
            line += f"  {a}={np.mean(fr):.4f}"
        print(line)


# ---------------------------------------------------------------- exact
def all_spins(n):
    """All 2^(n-1) spin vectors with s_0 = +1 (global flip symmetry), chunked."""
    total = 1 << (n - 1)
    step = 1 << 16
    for lo in range(0, total, step):
        idx = np.arange(lo, min(lo + step, total), dtype=np.int64)
        bits = (idx[:, None] >> np.arange(n - 1)) & 1
        yield np.hstack([np.ones((len(idx), 1)), 1.0 - 2.0 * bits])


def ground_states(A, n, W, mem, tol=1e-9):
    """All minimisers of s A s (A symmetric, zero diagonal), s_0 = +1, s not uniform.

    Integer A is often highly degenerate (many couplings round to 0), so a single
    argmin is an arbitrary tie-break. Returns (degeneracy, min and max TRUE cost
    over the degenerate ground states).
    """
    best_e, costs = np.inf, []
    for S in all_spins(n):
        E = np.einsum("bi,ij,bj->b", S, A, S)
        E[np.all(S == 1, axis=1)] = np.inf            # a split must split
        e = E.min()
        if e < best_e - tol:
            best_e, costs = e, []
        if e <= best_e + tol:
            costs += [rb.split_cost(W, mem, s) for s in S[E <= best_e + tol]]
    return len(costs), min(costs), max(costs)


def cmd_exact(nmax=22):
    st = json.load(open(STATE))
    rows, cache = [], {}
    for k, e in sorted(st.items()):
        for sp in e["splits"]:
            mem = np.asarray(sp["members"], int)
            n = len(mem)
            if not sp.get("fetched") or n > nmax or n < 3:
                continue
            if k not in cache:
                cache = {k: rb.load_event(e["process"], e["event"])}
            W = cache[k]["W"]
            sub = W[np.ix_(mem, mem)].copy()
            np.fill_diagonal(sub, 0.0)
            M, _ = rb.build_split_ising(W, mem)
            _, c_flt, _ = ground_states(sub, n, W, mem)
            g, c_lo, c_hi = ground_states(M, n, W, mem)
            rows.append(dict(process=e["process"], event=e["event"], round=sp["round"], n_spin=n,
                             cost_exact_float=c_flt, T127_degeneracy=g,
                             cost_exact_T127_best=c_lo, cost_exact_T127_worst=c_hi,
                             cost_device=sp["cost_device"], cost_local=sp["cost_local"]))
    write_csv(os.path.join(paths.OFFLINE, "offline_exact_bisect.csv"), rows)
    tol = 1e-9
    r = rows
    ef = np.array([x["cost_exact_float"] for x in r])
    g = np.array([x["T127_degeneracy"] for x in r])
    print(f"T127 ground-state degeneracy: median {np.median(g):.0f}, >1 in {np.mean(g > 1):.2f} of splits")
    for a, lab in (("cost_exact_T127_best", "T127 GS best"), ("cost_exact_T127_worst", "T127 GS worst"),
                   ("cost_device", "device"), ("cost_local", "local")):
        v = np.array([x[a] for x in r])
        rel = (v - ef) / np.maximum(ef, 1e-12)
        print(f"{lab:14s} hits float ground state {np.mean(rel <= tol):.3f}  "
              f"mean excess {rel.mean():+.4f}  max {rel.max():+.4f}  (n={len(r)} splits, spins 3-{nmax})")
    if "--bisect-only" not in sys.argv:
        onehot_exact()


def onehot_exact(n_trials=40, seed=7):
    """Small one-hot instances from real events: is the QUBO minimum the partition optimum?

    Particles are a random subset of a real event (raw ee-kt d). K=2 with 10 particles
    (20 variables) and K=3 with 7 particles (21 variables) keep brute force exact.
    """
    from bsb_offline import tight_lambda
    from run_ee_onehot_wuyue import build_Q
    rng = np.random.default_rng(seed)
    rows = []
    for proc, n_sub, K in (("Z", 10, 2), ("ZH", 10, 2), ("ZH", 7, 3), ("ttbar", 7, 3)):
        d = np.load(os.path.join(DATA, f"eejets_{proc}.npz"), allow_pickle=True)
        for t in range(n_trials):
            ev = int(rng.integers(len(d["px"])))
            px, py, pz, E = (np.asarray(d[k][ev], float) for k in ("px", "py", "pz", "E"))
            pick = rng.choice(len(px), size=n_sub, replace=False)
            D = rb.eekt_distance(px[pick], py[pick], pz[pick], E[pick], compress=False)
            N = n_sub
            # true optimum over all K-partitions (labels canonical up to permutation)
            best = np.inf
            for lab in itertools.product(range(K), repeat=N - 1):
                lab = (0,) + lab
                same = np.equal.outer(lab, lab)
                best = min(best, float(np.sum(np.triu(D * same, 1))))
            lams = {"c5_maxw": 5 * D.max(), "c10_maxw": 10 * D.max(),
                    "okawa": N * D.max(), "tight": tight_lambda(D, N, K)}
            for lname, lam in lams.items():
                Q = build_Q(D, K, lam)
                for T in (None, 127):
                    Qu = Q if T is None else np.rint(Q * (T / np.max(np.abs(Q))))
                    X = qubo_grounds(Qu, N * K)
                    B = X.reshape(len(X), N, K)
                    occ = B.sum(axis=2)                                  # (g, N)
                    feas = np.all(occ == 1, axis=1)
                    lab = B.argmax(axis=2)
                    c = np.array([float(np.sum(np.triu(D * np.equal.outer(l, l), 1))) for l in lab])
                    opt = feas & (c <= best * (1 + 1e-9) + 1e-12)
                    # fractions over the degenerate ground-state set (uniform tie-break)
                    rows.append(dict(process=proc, event=ev, N=N, K=K, lam=lname, T=T or 0,
                                     degeneracy=len(X), feasible=float(feas.mean()),
                                     n_unassigned=float((occ == 0).sum(axis=1).mean()),
                                     n_multi=float((occ > 1).sum(axis=1).mean()),
                                     cost_opt=best, is_opt=float(opt.mean())))
    write_csv(os.path.join(paths.OFFLINE, "offline_exact_onehot.csv"), rows)
    print(f"\none-hot brute force, {n_trials} random particle subsets per row")
    print("feasible / optimal = fraction of the degenerate ground-state set, averaged over trials")
    print(f"{'proc':6s}{'N':>3s}{'K':>3s}{'lambda':>10s}{'T':>5s}{'feasible':>10s}{'optimal':>9s}"
          f"{'unassigned':>12s}{'degen':>8s}")
    for (p, N, K) in (("Z", 10, 2), ("ZH", 10, 2), ("ZH", 7, 3), ("ttbar", 7, 3)):
        for lname in ("c5_maxw", "c10_maxw", "okawa", "tight"):
            for T in (0, 127):
                s = [r for r in rows if r["process"] == p and r["N"] == N and r["K"] == K
                     and r["lam"] == lname and r["T"] == T]
                print(f"{p:6s}{N:>3d}{K:>3d}{lname:>10s}{T or 'flt':>5}"
                      f"{np.mean([r['feasible'] for r in s]):>10.2f}"
                      f"{np.mean([r['is_opt'] for r in s]):>9.2f}"
                      f"{np.mean([r['n_unassigned'] for r in s]):>12.2f}"
                      f"{np.median([r['degeneracy'] for r in s]):>8.0f}")


def qubo_grounds(Q, n, tol=1e-9):
    """All exact minimisers of x Q x over {0,1}^n (Q upper triangular), chunked.

    Quantised Q is degenerate, so every ground state is returned rather than an
    arbitrary tie-break.
    """
    best_e, keep = np.inf, []
    step = 1 << 16
    for lo in range(0, 1 << n, step):
        idx = np.arange(lo, min(lo + step, 1 << n), dtype=np.int64)
        X = ((idx[:, None] >> np.arange(n)) & 1).astype(np.int8)
        E = np.einsum("bi,ij,bj->b", X, Q, X)
        e = E.min()
        if e < best_e - tol:
            best_e, keep = e, []
        if e <= best_e + tol:
            keep.append(X[E <= best_e + tol])
    return np.vstack(keep).astype(int)


# ---------------------------------------------------------------- null
def cmd_null(n_trial=2000):
    st = json.load(open(STATE))
    rng = np.random.default_rng(6)
    rows = []
    for p, K in KMAP.items():
        d = np.load(os.path.join(DATA, f"eejets_{p}.npz"), allow_pickle=True)
        for ev in range(len(d["px"])):
            ref = np.asarray(d["eekt_label"][ev], int)
            N = len(ref)
            perms = list(itertools.permutations(range(K)))

            def eff(lab):
                cont = np.zeros((K, K), int)
                np.add.at(cont, (ref, lab), 1)
                return max(cont[np.arange(K), list(q)].sum() for q in perms) / N
            uni = np.mean([eff(rng.integers(0, K, N)) for _ in range(n_trial)])
            occ = np.mean([eff(rng.permutation(ref)) for _ in range(n_trial)])
            e = st.get(f"{p}_ev{ev}", {})
            rows.append(dict(process=p, event=ev, N=N, K=K, null_uniform=uni,
                             null_occupancy=occ, device=e.get("jet_eff", np.nan)))
    write_csv(os.path.join(paths.OFFLINE, "offline_null.csv"), rows)
    print(f"\nbest-permutation efficiency, {n_trial} trials per event; 1/K shown for reference")
    for p, K in KMAP.items():
        s = [r for r in rows if r["process"] == p]
        print(f"{p:6s} n={len(s):3d} 1/K={1 / K:.3f}  uniform={np.mean([r['null_uniform'] for r in s]):.3f}  "
              f"occupancy={np.mean([r['null_occupancy'] for r in s]):.3f}  "
              f"device={np.nanmean([r['device'] for r in s]):.3f}")


# ---------------------------------------------------------------- d0
D0S = (None, 0.1, 1.0, 10.0, 100.0)          # None = raw d, no log


def cmd_d0(n_per=60, n_iter=30000):
    from bsb_offline import bsb, quant_joint
    out = os.path.join(paths.OFFLINE, "offline_d0.csv")
    done = set()
    if os.path.exists(out):
        done = {(r["process"], int(r["event"])) for r in csv.DictReader(open(out))}
    arms = [f"{'raw' if d0 is None else f'd0_{d0:g}'}_{t}" for d0 in D0S for t in ("flt", "T127")]
    fields = ["process", "event", "N", "K"] + [f"{a}_{m}" for a in arms for m in ("eff", "cost")]
    if not done:
        with open(out, "w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields).writeheader()
    for pi, (p, K) in enumerate(KMAP.items()):
        d = np.load(os.path.join(DATA, f"eejets_{p}.npz"), allow_pickle=True)
        for ev in range(min(n_per, len(d["px"]))):
            if (p, ev) in done:
                continue
            px, py, pz, E = (np.asarray(d[k][ev], float) for k in ("px", "py", "pz", "E"))
            ref = np.asarray(d["eekt_label"][ev], int)
            D = rb.eekt_distance(px, py, pz, E, compress=False)
            N = len(px)
            r = dict(process=p, event=ev, N=N, K=K)
            for d0 in D0S:
                Dq = D if d0 is None else np.log1p(D / d0)
                for T in (None, 127):
                    rng = np.random.default_rng([20261201, pi, ev])
                    lab = np.zeros(N, int)
                    for _ in range(K - 1):
                        groups = [np.where(lab == g)[0] for g in range(lab.max() + 1)]
                        cand = [m for m in groups if len(m) >= 2]
                        mem = cand[int(np.argmax([rb.split_cost(D, m, np.ones(len(m))) for m in cand]))]
                        J = -Dq[np.ix_(mem, mem)] / 2.0
                        np.fill_diagonal(J, 0.0)
                        h = np.zeros(len(mem))
                        if T:
                            J, h = quant_joint(J, h, T)
                        S = bsb(J, h, rng, n_iter=n_iter)
                        c = [cost_or_inf(D, mem, s) for s in S]
                        if np.all(np.isinf(c)):
                            s = np.ones(len(mem))
                            s[int(np.argmax(D[np.ix_(mem, mem)].sum(axis=1)))] = -1
                        else:
                            s = S[int(np.argmin(c))]
                        lab[mem[s > 0]] = lab.max() + 1
                    a = f"{'raw' if d0 is None else f'd0_{d0:g}'}_{'T127' if T else 'flt'}"
                    r[f"{a}_eff"] = rb.jet_efficiency(lab, ref, K)
                    r[f"{a}_cost"] = float(np.sum(np.triu(D * np.equal.outer(lab, lab), 1)))
            with open(out, "a", newline="") as fh:
                csv.DictWriter(fh, fieldnames=fields).writerow(r)
            print(f"[{p}] ev{ev} N={N} " + " ".join(f"{a}={r[a + '_eff']:.3f}" for a in arms), flush=True)
    rows = list(csv.DictReader(open(out)))
    print(f"\nbisection vs d0 (bSB {n_iter} it), mean efficiency; cost relative to raw_flt")
    for p in KMAP:
        s = [x for x in rows if x["process"] == p]
        if not s:
            continue
        base = np.array([float(x["raw_flt_cost"]) for x in s])
        line = f"{p:6s} n={len(s):3d}"
        for a in arms:
            e = np.array([float(x[a + "_eff"]) for x in s])
            c = np.array([float(x[a + "_cost"]) for x in s])
            line += f" | {a} {e.mean():.3f} ({np.mean((c - base) / base):+.3f})"
        print(line)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        sys.exit(1)
    {"ablation": cmd_ablation, "exact": cmd_exact, "null": cmd_null,
     "d0": lambda: cmd_d0(*(int(x) for x in a[1:]))}[a[0]]()
