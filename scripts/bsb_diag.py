"""bSB convergence diagnostic for the one-hot QUBO on a few events.

Two questions per event, one-hot QUBO in float (no quantisation):
  1. solver or formulation?  Compare the true QUBO energy of the bSB pick with
     the energy of the ee-kt reference labels written as a one-hot x.
     E_bsb > E_ref  -> solver failed to find a state the QUBO already prefers.
     E_bsb < E_ref with low efficiency -> the QUBO minimum is not ee-kt.
  2. which knob?  Scan n_iter, dt, xi multiplier, field handling
     (field h vs auxiliary spin that absorbs h), batch.

usage: python bsb_diag.py [n_events_per_process]
output: bsb_diag.csv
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
from bsb_offline import qubo_to_ising, tight_lambda
from qubo_common import greedy_local_search

KMAP = {"Z": 2, "ZH": 4, "ttbar": 6}
N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def bsb(J, h, rng, n_iter, batch, dt, xi_mult, aux):
    """bSB as in bsb_offline.bsb, plus options. Returns spins (batch, n)."""
    if aux:                                   # absorb h into a coupling to spin n
        n = J.shape[0]
        Ja = np.zeros((n + 1, n + 1))
        Ja[:n, :n] = J
        Ja[:n, n] = h
        Ja[n, :n] = h
        J, h = Ja, np.zeros(n + 1)
    n = J.shape[0]
    fro = np.linalg.norm(J)
    xi = xi_mult * 0.5 * np.sqrt(n - 1) / fro
    x = 0.02 * (rng.random((batch, n)) - 0.5)
    y = 0.02 * (rng.random((batch, n)) - 0.5)
    for it in range(n_iter):
        a = it / n_iter
        y += (-(1.0 - a) * x + xi * (x @ J + h)) * dt
        x += y * dt
        wall = np.abs(x) > 1
        x[wall] = np.sign(x[wall])
        y[wall] = 0.0
    s = np.sign(x)
    s[s == 0] = 1
    if aux:                                   # gauge: make the auxiliary spin +1
        s = s[:, :-1] * s[:, -1:]
    return s


CONFIGS = [
    # name,            n_iter, batch, dt,  xi_mult, aux
    ("default",          1000,   16, 1.0,   1.0, False),
    ("aux",              1000,   16, 1.0,   1.0, True),
    ("iter10k",         10000,   16, 1.0,   1.0, False),
    ("dt0.25_iter4k",    4000,   16, 0.25,  1.0, False),
    ("xi0.3",            1000,   16, 1.0,   0.3, False),
    ("xi3",              1000,   16, 1.0,   3.0, False),
    ("aux_iter10k",     10000,   16, 1.0,   1.0, True),
    ("aux_xi0.3_10k",   10000,   16, 1.0,   0.3, True),
]


def main():
    rng = np.random.default_rng(7)
    rows = []
    for proc, K in KMAP.items():
        d = np.load(os.path.join(paths.DATA, "real_data_delphes", f"eejets_{proc}.npz"),
                    allow_pickle=True)
        for ev in range(N_EV):
            px, py, pz, E = (np.asarray(d[k][ev], float) for k in ("px", "py", "pz", "E"))
            ref = np.asarray(d["eekt_label"][ev], int)
            N = len(px)
            D = eekt_distance_matrix(px, py, pz, E, compress=False)
            x_ref = np.zeros(N * K, int)
            x_ref[np.arange(N) * K + ref] = 1
            for lam_name, lam in (("okawa", N * float(D.max())),
                                  ("tight", tight_lambda(D, N, K))):
                Q = build_Q(D, K, lam)
                E_ref = float(x_ref @ Q @ x_ref)
                # classical polish from the reference: is ee-kt a local min?
                x_ls, E_ls = greedy_local_search(x_ref.copy(), Q, N, K, max_iter=80)
                J, h = qubo_to_ising(Q)
                for name, it, b, dt, xm, aux in CONFIGS:
                    t0 = time.time()
                    S = bsb(J, h, rng, it, b, dt, xm, aux)
                    X = ((1 + S) / 2).astype(int)
                    En = np.einsum("bi,ij,bj->b", X, Q, X)
                    k = int(np.argmin(En))
                    x = X[k]
                    eff = jet_efficiency(labels_from_x(x, N, K), ref, K)
                    r = dict(process=proc, event=ev, N=N, lam=lam_name, config=name,
                             eff=eff, viol=viol_frac(x, N, K),
                             E_bsb=float(En[k]), E_ref=E_ref, E_ls_from_ref=float(E_ls),
                             eff_ls_from_ref=jet_efficiency(labels_from_x(x_ls, N, K), ref, K),
                             rel_gap=(float(En[k]) - E_ref) / abs(E_ref),
                             sec=time.time() - t0)
                    rows.append(r)
                    print(f"{proc:5s} ev{ev} N={N:3d} {lam_name:5s} {name:14s} "
                          f"eff={eff:.3f} viol={r['viol']:.3f} "
                          f"gap(E_bsb-E_ref)/|E_ref|={r['rel_gap']:+.3f} "
                          f"[ls@ref eff={r['eff_ls_from_ref']:.3f}] {r['sec']:.1f}s",
                          flush=True)
    out = os.path.join(paths.OFFLINE, "bsb_diag.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
    print(f"\n{'proc':6s}{'lam':>7s}{'config':>16s}{'eff':>8s}{'viol':>8s}{'rel_gap':>9s}")
    for proc in KMAP:
        for lam_name in ("okawa", "tight"):
            for c in CONFIGS:
                s = [r for r in rows if r["process"] == proc and r["lam"] == lam_name
                     and r["config"] == c[0]]
                print(f"{proc:6s}{lam_name:>7s}{c[0]:>16s}"
                      f"{np.mean([r['eff'] for r in s]):>8.3f}"
                      f"{np.mean([r['viol'] for r in s]):>8.3f}"
                      f"{np.mean([r['rel_gap'] for r in s]):>+9.3f}")


if __name__ == "__main__":
    main()
