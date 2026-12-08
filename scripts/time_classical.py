"""Per-split wall time of the classical steps of the hardware pipeline.

Replays every one of the 1228 hardware splits from bisect_state_delphes.json and
the archived raw task results, timing on this machine:
  distance   Durham distance matrix of the event (once per event, amortised per split)
  encode     group choice + 8-bit Ising block + JSON payload
  readout    parsing the returned task JSON into spin vectors
  select     decoding and scoring all returned samples by the true cost C(G,s)
The submission call itself (network, median 0.1 s) was taken from the run logs,
which are not part of this archive.

Usage:  python time_classical.py   (no credentials needed)
Output: results/offline/time_classical.csv and a summary on stdout.
"""
import os
import sys
import csv
import glob
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402
import run_ee_bisect_wuyue as rb  # noqa: E402

REP = 20


def timed(f, *a):
    t0 = time.perf_counter()
    for _ in range(REP):
        out = f(*a)
    return out, (time.perf_counter() - t0) / REP


def main():
    raw = {}
    for f in glob.glob(os.path.join(paths.RAW, "*", "*.json")):
        raw[os.path.basename(f).rsplit("_", 1)[1][:-5]] = f

    main_state = json.load(open(os.path.join(paths.HW, "bisect_state_delphes.json")))
    rows, cache = [], {}
    for k, e in main_state.items():
        for sp in e["splits"]:
            if sp["task_id"] not in raw:
                continue
            key = (e["process"], e["event"])
            if key not in cache:
                d = np.load(os.path.join(paths.DATA, rb.DATA_DIR, f"eejets_{e['process']}.npz"),
                            allow_pickle=True)
                arr = [np.asarray(d[c][e["event"]], float) for c in ("px", "py", "pz", "E")]
                W, t_dist = timed(rb.eekt_distance, *arr, rb.COMPRESS)
                cache[key] = (W, t_dist, len(e["splits"]))
            W, t_dist, n_split = cache[key]
            members = np.asarray(sp["members"], int)

            def encode():
                M, _ = rb.build_split_ising(W, members)
                return json.dumps((-M).astype(int).tolist())
            _, t_enc = timed(encode)

            path = raw[sp["task_id"]]
            def readout():
                b = json.load(open(path))
                recs = b["_out_data"]
                if isinstance(recs, str):
                    recs = json.loads(recs)
                return [r["solutionVector"] for r in recs]
            S, t_read = timed(readout)

            def select():
                best = None
                for s in S:
                    s, _ = rb.decode_split(s, W, members)
                    c = rb.split_cost(W, members, s)
                    if best is None or c < best:
                        best = c
                return best
            _, t_sel = timed(select)
            rows.append(dict(process=e["process"], event=e["event"], n_spin=len(members),
                             n_samples=len(S), t_distance=t_dist / n_split, t_encode=t_enc,
                             t_readout=t_read, t_select=t_sel))

    out = os.path.join(paths.OFFLINE, "time_classical.csv")
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} splits -> {out}")
    for c in ("t_distance", "t_encode", "t_readout", "t_select"):
        x = np.array([r[c] for r in rows]) * 1e3
        print(f"  {c:11s} median {np.median(x):7.3f} ms  5-95% {np.percentile(x, 5):.3f}-"
              f"{np.percentile(x, 95):.3f} ms")
    tot = np.array([r["t_distance"] + r["t_encode"] + r["t_readout"] + r["t_select"]
                    for r in rows]) * 1e3
    ns = np.array([r["n_spin"] for r in rows])
    print(f"  total       median {np.median(tot):7.3f} ms  max {tot.max():.3f} ms; "
          f"corr with spins {np.corrcoef(ns, tot)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
