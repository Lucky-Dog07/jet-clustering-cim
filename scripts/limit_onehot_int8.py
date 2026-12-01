"""Resolution of the one-hot QUBO on a fixed-point (8-bit) Ising machine.

FEASIBILITY (lower bound on lambda).
  Okawa et al., PLB 864 (2025) 139393, Eq. (16) use
      lambda > N_input * max_ij Q_ij.
  A tighter sufficient bound is per particle: moving particle i out of its jet
  saves at most the sum of its within-jet pairwise costs, so
      lambda > max_i S_i,    S_i = sum of i's largest (ceil(N/K)-1) distances.
  Both are reported.

RESOLUTION (upper bound on lambda).
  The device accepts integers with max|J| = T. After the global rescale by
  T/max|Q|, every objective coupling becomes round(w_ij * T / max|Q|) with
  max|Q| ~ 2*lambda, so any w_ij below ~lambda/T maps to zero. The number of
  surviving objective levels is ~ max(w)*T/(2*lambda).

For each event we build Q at the feasibility bound, quantize it, and count the
objective couplings that survive. The headroom ratio
      headroom = lambda_resolution_cap / lambda_feasibility_bound
is also reported.

Usage: python limit_onehot_int8.py [data_dir] [T]   (defaults real_data_delphes, 127)
Output: results/offline/limit_onehot_int8_<data_dir>_T<T>.csv
"""
import os
import sys
import csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

from qubo_common import eekt_distance_matrix
from qubo_common import build_Q, quant

KMAP = {"Z": 2, "ZH": 4, "ttbar": 6}
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "real_data_delphes"
TMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 127   # device integer budget, max|J|
LEVELS_WANTED = 8    # how many distinct objective levels we would like to keep


def within_jet_bound(D, N, K):
    """max_i S_i and median_i S_i at occupancy ceil(N/K)."""
    m = int(np.ceil(N / K))
    worst = []
    for i in range(N):
        row = np.sort(np.delete(D[i], i))[::-1]
        worst.append(row[:max(m - 1, 1)].sum())
    return float(np.max(worst)), float(np.median(worst))


def objective_survival(D, K, lam, N):
    """Build Q at this lambda, quantize to int8, measure what is left of the
    objective. Returns (zero_fraction, n_levels) over sampled particle pairs."""
    Qi = quant(build_Q(D, K, lam), TMAX).astype(np.int16).astype(float)
    vals = []
    step = max(1, N // 60)
    for i in range(0, N, step):
        for j in range(i + 1, N, step):
            vals.append(Qi[i * K, j * K])
    v = np.array(vals, dtype=float)
    if v.size == 0:
        return float("nan"), 0
    return float(np.mean(v == 0)), int(np.unique(v).size)


def main():
    rows = []
    for proc, K in KMAP.items():
        f = os.path.join(paths.DATA, DATA_DIR, f"eejets_{proc}.npz")
        if not os.path.exists(f):
            print(f"  missing {f}")
            continue
        d = np.load(f, allow_pickle=True)
        n_ev = len(d["px"])
        print(f"\n=== {proc}  (K={K}, {n_ev} events) ===")
        print(f"  {'ev':>4s}{'N':>5s}{'max(w)':>9s}{'S_max':>9s}"
              f"{'lam_Okawa':>11s}{'lam_cap':>9s}{'headroom':>10s}"
              f"{'zero%@bound':>13s}{'lvls@bound':>11s}")
        for ev in range(n_ev):
            px, py, pz, E = d["px"][ev], d["py"][ev], d["pz"][ev], d["E"][ev]
            N = len(px)
            if N < K:
                continue
            D = eekt_distance_matrix(px, py, pz, E)
            tri = D[np.triu_indices(N, 1)]
            wmax = float(tri.max())
            S_max, S_med = within_jet_bound(D, N, K)

            lam_okawa = N * wmax                      # Eq.(16) criterion
            lam_tight = S_max                         # tighter sufficient bound
            lam_cap = wmax * TMAX / (2.0 * LEVELS_WANTED)   # resolution ceiling
            headroom_ok = lam_cap / lam_okawa
            headroom_tt = lam_cap / lam_tight

            zf, nl = objective_survival(D, K, lam_okawa, N)

            rows.append({
                "process": proc, "event": ev, "N": N, "K": K,
                "w_max": wmax, "S_max": S_max, "S_median": S_med,
                "lambda_okawa_bound": lam_okawa,
                "lambda_tight_bound": lam_tight,
                "lambda_resolution_cap": lam_cap,
                "levels_wanted": LEVELS_WANTED, "T_max": TMAX,
                "headroom_vs_okawa": headroom_ok,
                "headroom_vs_tight": headroom_tt,
                "posable_okawa": headroom_ok > 1.0,
                "posable_tight": headroom_tt > 1.0,
                "obj_zero_frac_at_okawa_bound": zf,
                "obj_levels_at_okawa_bound": nl,
            })
            if ev < 12 or ev % 25 == 0:
                print(f"  {ev:>4d}{N:>5d}{wmax:>9.3f}{S_max:>9.2f}"
                      f"{lam_okawa:>11.1f}{lam_cap:>9.2f}{headroom_ok:>10.4f}"
                      f"{zf*100:>13.1f}{nl:>11d}", flush=True)

    if not rows:
        print("no events")
        return

    tag = f"_{DATA_DIR}_T{TMAX}"
    out = os.path.join(paths.OFFLINE, f"limit_onehot_int8{tag}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}  ({len(rows)} events)")

    print(f"\n=== feasibility vs resolution, T={TMAX}, L={LEVELS_WANTED} ===")
    print(f"{'proc':>7s}{'nev':>5s}{'N':>12s}{'headroom(Okawa)':>18s}"
          f"{'headroom(tight)':>18s}{'posable':>9s}{'zero%@bound':>13s}")
    for proc in KMAP:
        sub = [r for r in rows if r["process"] == proc]
        if not sub:
            continue
        hn = np.array([r["headroom_vs_okawa"] for r in sub])
        ht = np.array([r["headroom_vs_tight"] for r in sub])
        nn = np.array([r["N"] for r in sub])
        zf = np.array([r["obj_zero_frac_at_okawa_bound"] for r in sub])
        pos = sum(r["posable_okawa"] for r in sub)
        print(f"{proc:>7s}{len(sub):>5d}{nn.mean():>7.1f}+-{nn.std():<4.1f}"
              f"{hn.mean():>18.5f}{ht.mean():>18.5f}"
              f"{pos:>5d}/{len(sub):<3d}{zf.mean()*100:>13.1f}")

    allr = rows
    pos_o = sum(r["posable_okawa"] for r in allr)
    pos_t = sum(r["posable_tight"] for r in allr)
    nbig = sum(r["N"] > TMAX / (2 * LEVELS_WANTED) for r in allr)
    print(f"\n>>> events where the one-hot QUBO is posable at all (Okawa bound): "
          f"{pos_o}/{len(allr)}")
    print(f">>> events posable under the tighter max_i S_i bound: "
          f"{pos_t}/{len(allr)}")
    print(f">>> events with N > T/(2L) = {TMAX/(2*LEVELS_WANTED):.1f} "
          f"(analytic impossibility): {nbig}/{len(allr)}")
    print("\nHeadroom < 1 means no lambda exists that is simultaneously large")
    print("enough to enforce one-hot and small enough to leave the objective")
    print("resolvable in the device's integer budget.")


if __name__ == "__main__":
    main()
