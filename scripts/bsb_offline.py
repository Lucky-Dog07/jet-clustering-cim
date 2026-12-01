"""bSB (ballistic simulated bifurcation) offline baseline, Okawa et al. Eq. (2)-(5).

Same solver on the two formulations, float vs 8-bit (T=127) couplings:
  one-hot QUBO, Okawa Eq. (16), lambda = N*max(d) (Okawa) or max_i S_i (tight)
  penalty-free recursive bisection, J = -w/2, no field (K-1 splits, split the
      group with the largest internal cost)

bSB follows the MindQuantum QAIA BSB defaults (the package Okawa's group uses):
  minimise  E(s) = -1/2 s^T J s - h^T s
  y += [-(a0 - a(t)) x + xi (J x + h)] dt ;  x += a0 y dt
  inelastic walls |x| <= 1 ; a(t) linear 0 -> a0 ; a0 = 1, dt = 1,
  xi = 0.5 sqrt(N-1) / ||J||_F ; n_iter = 1000.
Quantised arms round (J, h) jointly to integers with max |.| = T, which is
what the device receives.

Selection is reference-independent: among the batch, keep the sample with the
lowest TRUE float objective (one-hot: float QUBO at the arm's lambda;
bisection: within-group ee-kt cost). The ee-kt labels are used only to score.

usage: python bsb_offline.py [data_dir] [n_events_per_process] [n_iter]
output: bsb_offline_<data_dir>.csv (n_iter=1000) or bsb_offline_<data_dir>_it<n_iter>.csv
Resumable: one row is appended per finished event, and events already in the
CSV are skipped on restart. Each event has its own seed, so a resumed run gives
the same numbers as an uninterrupted one.
"""
import os
import sys
import csv
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

from qubo_common import eekt_distance_matrix
from qubo_common import build_Q, labels_from_x, jet_efficiency, viol_frac

KMAP = {"Z": 2, "ZH": 4, "ttbar": 6}
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "real_data_delphes"
N_EVENTS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
T_DEVICE = 127
N_ITER = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
BATCH = 16


# ---------------------------------------------------------------- solver
def bsb(J, h, rng, n_iter=N_ITER, batch=BATCH, dt=1.0, a0=1.0):
    """Return spins (batch, n) in {-1,+1}."""
    n = J.shape[0]
    fro = np.linalg.norm(J)
    xi = 0.5 * np.sqrt(max(n - 1, 1)) / fro if fro > 0 else 1.0
    x = 0.02 * (rng.random((batch, n)) - 0.5)
    y = 0.02 * (rng.random((batch, n)) - 0.5)
    for it in range(n_iter):
        a = a0 * it / n_iter
        y += (-(a0 - a) * x + xi * (x @ J + h)) * dt
        x += a0 * y * dt
        wall = np.abs(x) > 1
        x[wall] = np.sign(x[wall])
        y[wall] = 0.0
    s = np.sign(x)
    s[s == 0] = 1
    return s


def quant_joint(J, h, T):
    m = max(np.max(np.abs(J)), np.max(np.abs(h)) if h.size else 0.0)
    if m == 0:
        return J.copy(), h.copy()
    return np.rint(J * (T / m)), np.rint(h * (T / m))


# ---------------------------------------------------------------- one-hot
def qubo_to_ising(Q):
    """x^T Q x with x=(1+s)/2  ->  -1/2 s J s - h s + const."""
    Qs = (Q + Q.T) / 2.0
    J = -0.5 * Qs
    np.fill_diagonal(J, 0.0)
    h = -0.5 * Qs.sum(axis=1)
    return J, h


def tight_lambda(D, N, K):
    m = int(np.ceil(N / K))
    worst = [np.sort(np.delete(D[i], i))[::-1][:max(m - 1, 1)].sum() for i in range(N)]
    return 1.05 * float(np.max(worst))


def solve_onehot(D, N, K, lam, T, rng):
    Q = build_Q(D, K, lam)
    J, h = qubo_to_ising(Q)
    if T:
        J, h = quant_joint(J, h, T)
    S = bsb(J, h, rng)
    X = ((1 + S) / 2).astype(int)
    E = np.einsum("bi,ij,bj->b", X, Q, X)          # true float QUBO
    x = X[int(np.argmin(E))]
    return labels_from_x(x, N, K), viol_frac(x, N, K)


# ---------------------------------------------------------------- bisection
def within_cost(W, mem, s):
    sub = W[np.ix_(mem, mem)]
    return float(np.sum(np.triu(sub * np.equal.outer(s, s), 1)))


def solve_bisect(D, Dq, N, K, T, rng):
    """D: true objective; Dq: matrix put on the solver (D or log1p(D))."""
    labels = np.zeros(N, dtype=int)
    for _ in range(K - 1):
        groups = [np.where(labels == g)[0] for g in range(labels.max() + 1)]
        cand = [m for m in groups if len(m) >= 2]
        mem = cand[int(np.argmax([within_cost(D, m, np.ones(len(m))) for m in cand]))]
        J = -Dq[np.ix_(mem, mem)] / 2.0
        np.fill_diagonal(J, 0.0)
        h = np.zeros(len(mem))
        if T:
            J, h = quant_joint(J, h, T)
        S = bsb(J, h, rng)
        costs = [within_cost(D, mem, s) if len(np.unique(s)) > 1 else np.inf for s in S]
        if np.all(np.isinf(costs)):                  # all samples refused to split
            s = np.ones(len(mem))
            s[int(np.argmax(D[np.ix_(mem, mem)].sum(axis=1)))] = -1
        else:
            s = S[int(np.argmin(costs))]
        labels[mem[s > 0]] = labels.max() + 1
    return labels


# ---------------------------------------------------------------- main
ARMS = ["oh_okawa_flt", "oh_okawa_T127", "oh_tight_flt", "oh_tight_T127",
        "bi_flt", "bi_T127", "bi_log_T127"]


def run_event(px, py, pz, E, ref, K, rng):
    N = len(px)
    D = eekt_distance_matrix(px, py, pz, E, compress=False)
    Dl = np.log1p(D)
    lam_ok = N * float(D.max())
    lam_tt = tight_lambda(D, N, K)
    out = {}
    for name, lam, T in (("oh_okawa_flt", lam_ok, None), ("oh_okawa_T127", lam_ok, T_DEVICE),
                         ("oh_tight_flt", lam_tt, None), ("oh_tight_T127", lam_tt, T_DEVICE)):
        lab, v = solve_onehot(D, N, K, lam, T, rng)
        out[name] = jet_efficiency(lab, ref, K)
        out[name + "_viol"] = v
    out["bi_flt"] = jet_efficiency(solve_bisect(D, D, N, K, None, rng), ref, K)
    out["bi_T127"] = jet_efficiency(solve_bisect(D, D, N, K, T_DEVICE, rng), ref, K)
    out["bi_log_T127"] = jet_efficiency(solve_bisect(D, Dl, N, K, T_DEVICE, rng), ref, K)
    return out


FIELDS = ["process", "event", "N", "K"] + [
    c for a in ARMS for c in ([a, a + "_viol"] if a.startswith("oh") else [a])]


def main():
    tag = "" if N_ITER == 1000 else f"_it{N_ITER}"
    out_csv = os.path.join(paths.OFFLINE, f"bsb_offline_{DATA_DIR}{tag}.csv")
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as fh:
            done = {(r["process"], int(r["event"])) for r in csv.DictReader(fh)}
        print(f"resuming: {len(done)} events already in {out_csv}", flush=True)
    else:
        with open(out_csv, "w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writeheader()

    for pi, (proc, K) in enumerate(KMAP.items()):
        d = np.load(os.path.join(paths.DATA, DATA_DIR, f"eejets_{proc}.npz"), allow_pickle=True)
        n_ev = min(N_EVENTS, len(d["px"]))
        t0 = time.time()
        for ev in range(n_ev):
            if (proc, ev) in done:
                continue
            rng = np.random.default_rng([20261126, pi, ev])
            px, py, pz, E = (np.asarray(d[k][ev], float) for k in ("px", "py", "pz", "E"))
            ref = np.asarray(d["eekt_label"][ev], int)
            r = {"process": proc, "event": ev, "N": len(px), "K": K}
            r.update(run_event(px, py, pz, E, ref, K, rng))
            with open(out_csv, "a", newline="") as fh:   # checkpoint per event
                csv.DictWriter(fh, fieldnames=FIELDS).writerow(r)
            print(f"[{proc}] ev{ev} N={len(px)} " +
                  " ".join(f"{a}={r[a]:.3f}" for a in ARMS) +
                  f"  ({time.time()-t0:.0f}s)", flush=True)

    with open(out_csv) as fh:
        rows = [{k: (v if k == "process" else float(v)) for k, v in r.items()}
                for r in csv.DictReader(fh)]
    print(f"\nwrote {out_csv} ({len(rows)} events, n_iter={N_ITER})")
    print(f"\n=== bSB mean efficiency (+- s.e.), selection by true objective ===")
    print(f"{'proc':>6s}{'n':>5s}" + "".join(f"{a:>15s}" for a in ARMS))
    for proc in KMAP:
        sub = [r for r in rows if r["process"] == proc]
        if not sub:
            continue
        line = f"{proc:>6s}{len(sub):>5d}"
        for a in ARMS:
            v = np.array([r[a] for r in sub])
            line += f"{v.mean():>9.3f}+-{v.std(ddof=1)/np.sqrt(len(v)):.3f}"
        print(line)
    print("\none-hot violation fraction (selected sample, before any repair):")
    for proc in KMAP:
        sub = [r for r in rows if r["process"] == proc]
        if sub:
            print(f"  {proc:>6s} " + "  ".join(
                f"{a}={np.mean([r[a + '_viol'] for r in sub]):.3f}" for a in ARMS if a.startswith("oh")))


if __name__ == "__main__":
    main()
