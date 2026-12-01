"""Hardware summaries reported in the paper, read from the saved state files only.

  eff      per-process jet efficiency (mean +- s.e.), split by the device(s) each
           event's splits ran on
  vs_local per-split device cost vs the local-search cost (better / tie / worse,
           |relative difference| <= 1e-6 counts as a tie)
  pairs    identical splits run on both Qboson-1000 (main run) and Qboson-550-2
           (ttbar rerun): cross-device difference relative to the local cost

usage: python hw_summary.py
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

DEV_DEFAULT = "WuYue-QPU-Qboson-1000"   # splits without a device field ran here
TIE = 1e-6


def short(d):
    return "550-2" if "550" in d else "1000"


def main():
    st = json.load(open(os.path.join(paths.HW, "bisect_state_delphes.json")))
    rr = json.load(open(os.path.join(paths.HW, "bisect_state_delphes_tt550.json")))

    print("jet efficiency (mean +- s.e.)")
    for p in ("Z", "ZH", "ttbar"):
        groups = {}
        for e in st.values():
            if e["process"] != p or "jet_eff" not in e:
                continue
            devs = {short(s.get("device", DEV_DEFAULT)) for s in e["splits"] if s.get("fetched")}
            for g in ("all", "+".join(sorted(devs))):
                groups.setdefault(g, []).append(e["jet_eff"])
        for g, v in groups.items():
            v = np.array(v)
            print(f"  {p:6s}{g:12s}n={len(v):3d}  {v.mean():.3f} +- {v.std(ddof=1) / np.sqrt(len(v)):.3f}")

    print("\ndevice vs local search, per split (better/tie/worse)")
    for p in ("Z", "ZH", "ttbar"):
        rel = np.array([(s["cost_device"] - s["cost_local"]) / s["cost_local"]
                        for e in st.values() if e["process"] == p
                        for s in e["splits"] if s.get("fetched")])
        print(f"  {p:6s}{(rel < -TIE).sum()}/{(abs(rel) <= TIE).sum()}/{(rel > TIE).sum()}")

    d, a, b, n = [], [], [], []
    for k, e in rr.items():
        main_splits = {tuple(sorted(s["members"])): s for s in st.get(k, {}).get("splits", [])
                       if s.get("fetched") and s.get("device", DEV_DEFAULT) == DEV_DEFAULT}
        for s in e["splits"]:
            m = main_splits.get(tuple(sorted(s["members"]))) if s.get("fetched") else None
            if m is None:
                continue
            loc = s["cost_local"]
            d.append((m["cost_device"] - s["cost_device"]) / loc)
            a.append((m["cost_device"] - loc) / loc)
            b.append((s["cost_device"] - loc) / loc)
            n.append(len(s["members"]))
    d = 100 * np.array(d)
    print(f"\ncross-device pairs: {len(d)} identical splits, {min(n)}-{max(n)} spins")
    print(f"  (1000 - 550-2)/local  mean {d.mean():+.2f}%  median {np.median(d):+.2f}%  sd {d.std(ddof=1):.2f}%")
    print(f"  vs local: 1000 {100 * np.mean(a):+.2f}%   550-2 {100 * np.mean(b):+.2f}%")


if __name__ == "__main__":
    main()
