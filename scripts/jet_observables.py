"""Jet observables of the hardware bisection vs the ee-kt reference.

For every event in the main hardware run:
  * jets are the four-momentum sums of the particles carrying each label;
  * hardware jets are paired with reference jets by the same best permutation
    that defines the jet efficiency (maximal shared particle count);
  * a hardware jet inherits the b-tag of its paired reference jet (Delphes tag
    on the ee-kt exclusive jet), so both methods use one pairing rule;
  * resonances: ZH  -> H = the two b-tagged jets, Z = the two others;
                ttbar -> the four untagged jets are split into two W candidates
                and each W is joined with one b jet, choosing the assignment
                that minimises chi2 = sum (m_W - 80.4)^2/10^2 + (m_t - 172.5)^2/15^2.
                The identical rule is applied to hardware and reference jets.
Reported per process: paired relative jet-energy difference and opening angle
between paired jets; resonance mass median and resolution (half the 16-84%
interval) for both methods; median paired mass difference with a bootstrap
error; visible energy.

usage: python jet_observables.py
output: results/offline/jet_observables_events.csv, jet_observables_jets.csv
"""
import os
import sys
import csv
import json
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

KMAP = {"Z": 2, "ZH": 4, "ttbar": 6}
MW, MT, SW, ST = 80.4, 172.5, 10.0, 15.0


def mass(p):
    return float(np.sqrt(max(p[0] ** 2 - p[1] ** 2 - p[2] ** 2 - p[3] ** 2, 0.0)))


def jets_from(labels, P, K):
    return np.array([P[labels == k].sum(axis=0) if np.any(labels == k) else np.zeros(4)
                     for k in range(K)])


def best_perm(pred, ref, K):
    """perm[k_ref] = k_pred maximising shared particles."""
    cont = np.zeros((K, K), int)
    np.add.at(cont, (ref, pred), 1)
    return max(itertools.permutations(range(K)), key=lambda q: cont[np.arange(K), list(q)].sum())


def angle(a, b):
    na, nb = np.linalg.norm(a[1:]), np.linalg.norm(b[1:])
    if na == 0 or nb == 0:
        return np.pi
    return float(np.arccos(np.clip(a[1:] @ b[1:] / (na * nb), -1, 1)))


def resonances(proc, J, btag):
    """J: (K,4) jets ordered like the reference; btag: (K,) reference tags."""
    b = [k for k in range(len(J)) if btag[k]]
    q = [k for k in range(len(J)) if not btag[k]]
    if proc == "ZH":
        return {"mH": mass(J[b].sum(axis=0)), "mZ": mass(J[q].sum(axis=0))}
    if proc == "ttbar":
        best, out = np.inf, None
        for a in itertools.combinations(q, 2):
            w1, w2 = list(a), [k for k in q if k not in a]
            if w1 > w2:
                continue                                   # each W pairing once
            for b1, b2 in (b, b[::-1]):
                mw1, mw2 = mass(J[w1].sum(axis=0)), mass(J[w2].sum(axis=0))
                mt1, mt2 = mass(J[w1 + [b1]].sum(axis=0)), mass(J[w2 + [b2]].sum(axis=0))
                c = ((mw1 - MW) / SW) ** 2 + ((mw2 - MW) / SW) ** 2 \
                    + ((mt1 - MT) / ST) ** 2 + ((mt2 - MT) / ST) ** 2
                if c < best:
                    best, out = c, {"mW1": mw1, "mW2": mw2, "mt1": mt1, "mt2": mt2}
        return out
    return {}


def boot_median_err(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    return float(np.std([np.median(rng.choice(x, len(x))) for _ in range(n)]))


def res(x):
    lo, hi = np.percentile(x, [16, 84])
    return (hi - lo) / 2


def main():
    st = json.load(open(os.path.join(paths.HW, "bisect_state_delphes.json")))
    ev_rows, jet_rows = [], []
    for proc, K in KMAP.items():
        d = np.load(os.path.join(paths.DATA, "real_data_delphes", f"eejets_{proc}.npz"),
                    allow_pickle=True)
        for ev in range(len(d["px"])):
            e = st.get(f"{proc}_ev{ev}")
            if not e or not e.get("done"):
                continue
            P = np.stack([np.asarray(d[k][ev], float) for k in ("E", "px", "py", "pz")], axis=1)
            ref = np.asarray(d["eekt_label"][ev], int)
            hw = np.asarray(e["labels"], int)
            btag = np.asarray(d["jet_btag"][ev], int)
            Jr = jets_from(ref, P, K)
            perm = best_perm(hw, ref, K)
            Jh = jets_from(hw, P, K)[list(perm)]          # reorder like reference
            for k in range(K):
                jet_rows.append(dict(process=proc, event=ev, jet=k, btag=int(btag[k]),
                                     E_ref=Jr[k][0], E_hw=Jh[k][0],
                                     dE_rel=(Jh[k][0] - Jr[k][0]) / Jr[k][0],
                                     dangle=angle(Jh[k], Jr[k])))
            row = dict(process=proc, event=ev, N=len(ref), Evis=float(P[:, 0].sum()),
                       jet_eff=e["jet_eff"])
            for tag, J in (("ref", Jr), ("hw", Jh)):
                for m, v in resonances(proc, J, btag).items():
                    row[f"{m}_{tag}"] = v
            ev_rows.append(row)

    out = paths.OFFLINE
    for name, rows in (("jet_observables_events.csv", ev_rows), ("jet_observables_jets.csv", jet_rows)):
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k)
                      if k in rows[-1] else 99)
        with open(os.path.join(out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {name} ({len(rows)} rows)")

    print("\npaired jets (hardware vs reference): median |dE|/E, median opening angle [mrad]")
    for proc in KMAP:
        j = [r for r in jet_rows if r["process"] == proc]
        dE = np.abs([r["dE_rel"] for r in j])
        da = 1e3 * np.array([r["dangle"] for r in j])
        print(f"  {proc:6s}jets={len(j):4d}  |dE|/E median {np.median(dE):.4f} mean {dE.mean():.4f}  "
              f"angle median {np.median(da):.1f} 84% {np.percentile(da, 84):.1f}")

    print("\nresonance masses [GeV]: median (resolution = half 16-84%), paired hw-ref median +- boot")
    for proc, ms in (("ZH", ("mZ", "mH")), ("ttbar", ("mW1", "mW2", "mt1", "mt2"))):
        e = [r for r in ev_rows if r["process"] == proc]
        groups = {"mZ": ["mZ"], "mH": ["mH"], "mW": ["mW1", "mW2"], "mt": ["mt1", "mt2"]}
        for g, cols in groups.items():
            if cols[0] not in ms:
                continue
            r_ = np.concatenate([[x[f"{c}_ref"] for x in e] for c in cols])
            h_ = np.concatenate([[x[f"{c}_hw"] for x in e] for c in cols])
            dd = h_ - r_
            print(f"  {proc:6s}{g:3s} n={len(r_):3d}  ref {np.median(r_):6.1f} ({res(r_):5.1f})  "
                  f"hw {np.median(h_):6.1f} ({res(h_):5.1f})  diff {np.median(dd):+5.2f}+-{boot_median_err(dd):.2f}"
                  f"  |diff|<1GeV {np.mean(np.abs(dd) < 1):.2f}")
    for proc in KMAP:
        e = [r["Evis"] for r in ev_rows if r["process"] == proc]
        print(f"  {proc:6s}Evis median {np.median(e):.1f} GeV")


if __name__ == "__main__":
    main()
