"""One-hot QUBO versus penalty-free recursive bisection at 8-bit precision (local search).

For one-hot, a set of n particles needs n*K+1 spins and the penalty sets the
largest coupling, so after rescaling to max|J| = T the objective keeps few
integer levels. Bisection needs n spins and J_ij = w_ij/2 with no fields and no
penalty, so the integer range is spent on the weights alone.

K jets are built by K-1 splits; each split is applied to the group with the
largest internal cost. Splits are chosen by objective, never by the reference.

Columns:
  eff_onehot_int8   : one-hot QUBO at T=127
  eff_bisect_int8   : recursive bisection at T=127
  eff_bisect_float  : recursive bisection in float64
  eff_onehot_float  : one-hot in float64

Usage: python test_recursive_binary.py [data_dir] [n_events]
Output: results/offline/test_recursive_binary_<data_dir>.csv
"""
import os
import sys
import csv
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

from qubo_common import eekt_distance_matrix
from qubo_common import repair_onehot, greedy_local_search
from qubo_common import build_Q, labels_from_x, jet_efficiency

KMAP = {"Z": 2, "ZH": 4, "ttbar": 6}
# usage: python test_recursive_binary.py [data_dir] [n_events]
#   default data is real_data_delphes; the paper table uses n_events=400 (all events).
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "real_data_delphes"
N_EVENTS = int(sys.argv[2]) if len(sys.argv) > 2 else 15
T_DEVICE = 127
LEVELS_WANTED = 8    # same criterion as limit_onehot_int8.py
N_RESTART = 12


def tight_lambda(D, N, K):
    m = int(np.ceil(N / K))
    worst = []
    for i in range(N):
        row = np.sort(np.delete(D[i], i))[::-1]
        worst.append(row[:max(m - 1, 1)].sum())
    return 1.05 * float(np.max(worst))


def quant_T(A, T):
    m = np.max(np.abs(A))
    if m == 0:
        return A.copy()
    return np.rint(A * (T / m))


# ---------- one-hot arm ----------
def solve_onehot(D, N, K, rng, T=None):
    lam = tight_lambda(D, N, K)
    Q = build_Q(D, K, lam)
    Qf = quant_T(Q, T) if T else Q
    best_e, best_lab = np.inf, None
    for _ in range(N_RESTART):
        lab0 = rng.integers(0, K, size=N)
        x = np.zeros(N * K, dtype=int)
        x[np.arange(N) * K + lab0] = 1
        x = repair_onehot(x, N, K, D)
        x, e = greedy_local_search(x, Qf, N, K, max_iter=80)
        if e < best_e:
            best_e, best_lab = float(e), labels_from_x(x, N, K)
    return best_lab


# ---------- bisection arm ----------
def split_cost(W, members, s):
    """Within-group cost after assigning signs s to members."""
    same = np.equal.outer(s, s)
    sub = W[np.ix_(members, members)]
    return float(np.sum(np.triu(sub * same, 1)))


def bisect_group(W, members, rng, T=None, n_restart=N_RESTART):
    """One K=2 split, penalty-free Ising. J_ij = w_ij/2, no fields.

    Quantization applies to the coupling block only, which is the whole point:
    there is no lambda to crowd out the objective.
    """
    n = len(members)
    if n < 2:
        return None, 0.0
    sub = W[np.ix_(members, members)].astype(float)
    J = sub / 2.0
    if T:
        J = quant_T(J, T)
    best_s, best_c = None, np.inf
    for _ in range(n_restart):
        s = rng.choice([-1, 1], size=n)
        if len(np.unique(s)) == 1:          # force a real split
            s[rng.integers(0, n)] *= -1
        improved = True
        it = 0
        while improved and it < 80:
            improved = False
            it += 1
            for i in range(n):
                # dE of flipping i, on the quantized J
                loc = float(J[i] @ s) - J[i, i] * s[i]
                if loc * s[i] > 0:          # flipping lowers same-group cost
                    s[i] *= -1
                    improved = True
        if len(np.unique(s)) == 1:
            continue
        c = split_cost(W, members, s)       # score on TRUE objective
        if c < best_c:
            best_c, best_s = c, s.copy()
    return best_s, best_c


def solve_bisect(D, N, K, rng, T=None):
    """Divisive clustering: K-1 splits, each chosen to cut the objective most."""
    labels = np.zeros(N, dtype=int)
    for _ in range(K - 1):
        groups = [np.where(labels == g)[0] for g in range(labels.max() + 1)]
        best = None
        for gi, mem in enumerate(groups):
            if len(mem) < 2:
                continue
            s, cost = bisect_group(D, mem, rng, T=T)
            if s is None:
                continue
            before = split_cost(D, mem, np.ones(len(mem)))
            gain = before - cost
            if best is None or gain > best[0]:
                best = (gain, gi, mem, s)
        if best is None:
            break
        _, gi, mem, s = best
        new = labels.max() + 1
        labels[mem[s > 0]] = new
    return labels


def main():
    rng = np.random.default_rng(20261025)
    rows = []
    for proc, K in KMAP.items():
        f = os.path.join(paths.DATA, DATA_DIR, f"eejets_{proc}.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f, allow_pickle=True)
        n_ev = min(N_EVENTS, len(d["px"]))
        print(f"\n=== {proc} (K={K}), T_device={T_DEVICE} ===")
        print(f"  {'ev':>4s}{'N':>5s}{'sp_1hot':>9s}{'sp_bis':>8s}"
              f"{'1hot_int8':>11s}{'bis_int8':>10s}"
              f"{'1hot_flt':>10s}{'bis_flt':>9s}")
        for ev in range(n_ev):
            px, py, pz, E = d["px"][ev], d["py"][ev], d["pz"][ev], d["E"][ev]
            ref = d["eekt_label"][ev].astype(int)
            N = len(px)
            if N < K:
                continue
            D = eekt_distance_matrix(px, py, pz, E, compress=False)

            lab_1i = solve_onehot(D, N, K, rng, T=T_DEVICE)
            lab_1f = solve_onehot(D, N, K, rng, T=None)
            lab_bi = solve_bisect(D, N, K, rng, T=T_DEVICE)
            lab_bf = solve_bisect(D, N, K, rng, T=None)

            # headroom under the tight bound, as in limit_onehot_int8.py
            wmax = float(D[np.triu_indices(N, 1)].max())
            head = (wmax * T_DEVICE / (2.0 * LEVELS_WANTED)) / (tight_lambda(D, N, K) / 1.05)

            e1i = jet_efficiency(lab_1i, ref, K)
            e1f = jet_efficiency(lab_1f, ref, K)
            ebi = jet_efficiency(lab_bi, ref, K)
            ebf = jet_efficiency(lab_bf, ref, K)

            print(f"  {ev:>4d}{N:>5d}{N*K+1:>9d}{N:>8d}"
                  f"{e1i:>11.3f}{ebi:>10.3f}{e1f:>10.3f}{ebf:>9.3f}", flush=True)
            rows.append({
                "process": proc, "event": ev, "N": N, "K": K,
                "headroom_tight": head, "posable_tight": head > 1.0,
                "spins_onehot": N * K + 1, "spins_bisect": N,
                "eff_onehot_int8": e1i, "eff_bisect_int8": ebi,
                "eff_onehot_float": e1f, "eff_bisect_float": ebf,
                "bisect_beats_onehot_int8": ebi > e1i,
            })

    if not rows:
        print("no events")
        return
    tag = f"_{DATA_DIR}"
    out = os.path.join(paths.OFFLINE, f"test_recursive_binary{tag}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}  ({len(rows)} events)")

    print(f"\n=== mean efficiency, device budget T={T_DEVICE} (8-bit) ===")
    print(f"{'proc':>7s}{'nev':>5s}{'onehot_int8':>18s}{'bisect_int8':>18s}"
          f"{'onehot_float':>18s}{'bisect_float':>18s}{'spins_1h':>10s}")
    for proc in KMAP:
        sub = [r for r in rows if r["process"] == proc]
        if not sub:
            continue
        n = len(sub)
        def ms(k):
            v = np.array([r[k] for r in sub])
            return f"{v.mean():>11.3f}+-{v.std(ddof=1)/np.sqrt(n):<5.3f}"
        sp = np.mean([r["spins_onehot"] for r in sub])
        print(f"{proc:>7s}{n:>5d}{ms('eff_onehot_int8')}{ms('eff_bisect_int8')}"
              f"{ms('eff_onehot_float')}{ms('eff_bisect_float')}{sp:>10.0f}")

    nb = sum(r["bisect_beats_onehot_int8"] for r in rows)
    print(f"\n>>> bisection beats one-hot in the SAME 8-bit budget: "
          f"{nb}/{len(rows)} events")
    print("\nBisection needs N spins instead of N*K+1 and carries no penalty,")
    print("so the 8-bit budget is spent entirely on the objective.")


if __name__ == "__main__":
    main()
