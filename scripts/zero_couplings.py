"""Fraction of particle-pair couplings that round to zero at 8 bit (T=127).

  one-hot : same-jet-slot couplings x_{i,k} x_{j,k} of the tight-lambda one-hot
            Ising, J and h quantised jointly (as in bsb_offline.py);
  bisect  : couplings of the first split (all particles), M = d/2 (as on the device).
Raw d (compress=False), every event.

usage: python zero_couplings.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import run_ee_bisect_wuyue as rb  # noqa: E402
import bsb_offline as bo  # noqa: E402
from qubo_common import build_Q  # noqa: E402


def main():
    print("process  one-hot mean (min-max)   bisection first split mean")
    for p in ("Z", "ZH", "ttbar"):
        d = np.load(os.path.join(paths.DATA, "real_data_delphes", f"eejets_{p}.npz"), allow_pickle=True)
        K = rb.KMAP[p]
        zo, zb = [], []
        for ev in range(len(d["px"])):
            D = rb.eekt_distance(*(np.asarray(d[k][ev], float) for k in ("px", "py", "pz", "E")),
                                 compress=False)
            N = len(D)
            J, h = bo.qubo_to_ising(build_Q(D, K, bo.tight_lambda(D, N, K)))
            Jq, _ = bo.quant_joint(J, h, 127)
            iu = np.triu_indices(N, 1)
            zo.append(np.mean([(Jq[iu[0] * K + k, iu[1] * K + k] == 0).mean() for k in range(K)]))
            M, _ = rb.build_split_ising(D, np.arange(N))
            zb.append((M[iu] == 0).mean())
        print(f"{p:8s} {np.mean(zo):.2f} ({np.min(zo):.2f}-{np.max(zo):.2f})          {np.mean(zb):.2f}")


if __name__ == "__main__":
    main()
