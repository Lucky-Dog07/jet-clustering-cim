"""Decomposition of the shift of the reconstructed top and W masses.

The same ttbar events (those passing the Okawa selection at Delphes level) are
clustered with exclusive ee-kt, K=6, at successive levels; the same chi^2
pairing as jet_observables.py is applied at every level.

  truth_all     all stable generator particles, neutrinos included
  truth_vis     neutrinos removed
  truth_acc     visible particles inside the card acceptance |eta|<=3
                (charged particles also pT>0.1 GeV)
  delphes       Delphes particle-flow objects (the paper's clustering input)
  delphes_btag  as delphes, but with the Delphes b tag (the paper's reference)

Levels 1-4 take the b tag from the two hard-process b quarks (closest jets in
angle), so the steps isolate the kinematic effects. A separate pairing check
replaces the chi^2 assignment at truth_vis by the parton-matched assignment.

Usage (env with Delphes/ROOT/FastJet, see gen_okawa_samples.py):
    python top_mass_decomp.py analyse <delphes_ttbar.root> <tag>
    python top_mass_decomp.py generate <n_gen> <seed>    # independent sample
The paper uses the main ttbar sample (seed 303, tag main90) and an
independent sample: generate 2000 304 (489 events pass).
Output: results/offline/top_mass_decomp_<tag>.csv and a summary on stdout.
"""
import os
import sys
import csv
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402
import gen_okawa_samples as gen  # noqa: E402
from jet_observables import resonances, mass  # noqa: E402

K = 6
NU = {12, 14, 16}
LEVELS = ["truth_all", "truth_vis", "truth_acc", "delphes", "delphes_btag"]


def p4_of(objs):
    return np.array([[o.P4().E(), o.P4().Px(), o.P4().Py(), o.P4().Pz()] for o in objs])


def eta(p):
    pt = np.hypot(p[:, 1], p[:, 2])
    return np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12)), pt


def jets_of(p4):
    lab, jp4 = gen.eekt_exclusive(p4, K)
    return jp4


def cosang(a, b):
    return a[1:] @ b[1:] / max(np.linalg.norm(a[1:]) * np.linalg.norm(b[1:]), 1e-12)


def match(jets, partons):
    """Optimal one-to-one jet<->parton assignment by summed angle; returns jet index per parton."""
    best, out = np.inf, None
    for perm in itertools.permutations(range(len(jets)), len(partons)):
        c = sum(np.arccos(np.clip(cosang(jets[j], partons[i]), -1, 1)) for i, j in enumerate(perm))
        if c < best:
            best, out = c, perm
    return out


def hard_partons(parts):
    """Status-23 quarks from the two top decays: returns list of (p4, top_sign, is_b)."""
    out = []
    for p in parts:
        if p.Status != 23 or abs(p.PID) > 5:
            continue
        m, sign = p.M1, None
        while m >= 0:
            q = parts[m]
            if abs(q.PID) == 6:
                sign = int(np.sign(q.PID))
                break
            m = q.M1
        if sign is not None:
            out.append((np.array([p.P4().E(), p.P4().Px(), p.P4().Py(), p.P4().Pz()]),
                        sign, abs(p.PID) == 5))
    return out


def btag_from_partons(jets, hp):
    bq = [h[0] for h in hp if h[2]]
    tag = np.zeros(K, int)
    for j in match(jets, bq):
        tag[j] = 1
    return tag


def parton_assignment(jets, hp):
    """Top masses with each jet assigned to its matched parton's top."""
    perm = match(jets, [h[0] for h in hp])
    m = {}
    for sign in (+1, -1):
        idx = [perm[i] for i, h in enumerate(hp) if h[1] == sign]
        m[sign] = mass(jets[idx].sum(axis=0))
    return m[+1], m[-1]


def delphes_selected(e):
    """Replicates gen_okawa_samples.extract; returns (p4, jets, delphes btag) or None."""
    objs = list(e.EFlowTrack) + list(e.EFlowPhoton) + list(e.EFlowNeutralHadron)
    p4 = p4_of(objs)
    if len(p4) < K + 2:
        return None
    lab, jp4 = gen.eekt_exclusive(p4, K)
    dj = [(np.array([j.P4().E(), j.P4().Px(), j.P4().Py(), j.P4().Pz()]), int(j.BTag & 1))
          for j in e.ExclJet]
    if len(dj) != K:
        return None
    btag = np.zeros(K, int)
    for k in range(K):
        dist = [np.abs(v - jp4[k]).max() for v, _ in dj]
        m = int(np.argmin(dist))
        if dist[m] > 1e-3 * max(jp4[k][0], 1.0):
            return None
        btag[k] = dj[m][1]
    cos = np.abs(jp4[:, 3]) / np.maximum(np.linalg.norm(jp4[:, 1:], axis=1), 1e-12)
    if np.any(cos >= gen.COS_MAX):
        return None
    pt = np.hypot(jp4[:, 1], jp4[:, 2])
    lo = np.argsort(pt)[:2]
    if np.sqrt(gen.d_nm(jp4[lo[0]], jp4[lo[1]])) <= gen.SQRT_DNM_MIN:
        return None
    if btag.sum() != gen.N_BTAG["ttbar"]:
        return None
    return p4, jp4, btag


def analyse(root, tag):
    import ROOT
    ROOT.gSystem.Load("libDelphes")
    f = ROOT.TFile.Open(root)
    t = f.Get("Delphes")
    rows = []
    for iev, e in enumerate(t):
        sel = delphes_selected(e)
        if sel is None:
            continue
        p4_d, jets_d, btag_d = sel
        parts = list(e.Particle)
        hp = hard_partons(parts)
        if len(hp) != 6 or sum(h[2] for h in hp) != 2:
            continue
        st = [p for p in parts if p.Status == 1]
        p_all = p4_of(st)
        vis = np.array([abs(p.PID) not in NU for p in st])
        p_vis = p_all[vis]
        ch = np.array([p.Charge != 0 for p in st])[vis]
        et, pt = eta(p_vis)
        acc = (np.abs(et) <= 3.0) & (~ch | (pt > 0.1))
        p_acc = p_vis[acc]

        r = dict(event=iev, N_pf=len(p4_d), E_all=p_all[:, 0].sum(), E_vis=p_vis[:, 0].sum(),
                 E_acc=p_acc[:, 0].sum(), E_pf=p4_d[:, 0].sum())
        J = {"truth_all": jets_of(p_all), "truth_vis": jets_of(p_vis),
             "truth_acc": jets_of(p_acc), "delphes": jets_d}
        for lev, jets in J.items():
            m = resonances("ttbar", jets, btag_from_partons(jets, hp))
            for k, v in m.items():
                r[f"{lev}_{k}"] = v
        m = resonances("ttbar", jets_d, btag_d)
        for k, v in m.items():
            r[f"delphes_btag_{k}"] = v
        r["truth_vis_parton_mt1"], r["truth_vis_parton_mt2"] = parton_assignment(J["truth_vis"], hp)
        rows.append(r)
    out = os.path.join(paths.OFFLINE, f"top_mass_decomp_{tag}.csv")
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{tag}: {len(rows)} selected events -> {out}")
    summarise(rows)


def boot(x, f=np.median, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    return f(x), float(np.std([f(rng.choice(x, len(x))) for _ in range(n)]))


def summarise(rows):
    def col(name):
        return np.r_[[r[name + "1"] for r in rows], [r[name + "2"] for r in rows]]
    print(f"{'level':22s} {'m_t median':>16s} {'m_W median':>16s}")
    for lev in LEVELS:
        mt, mw = boot(col(f"{lev}_mt")), boot(col(f"{lev}_mW"))
        print(f"{lev:22s} {mt[0]:8.1f} ± {mt[1]:4.1f}   {mw[0]:8.1f} ± {mw[1]:4.1f}")
    mt = boot(col("truth_vis_parton_mt"))
    print(f"{'truth_vis, parton pair':22s} {mt[0]:8.1f} ± {mt[1]:4.1f}")
    print("\npaired per-candidate step (median ± bootstrap):")
    steps = [("neutrinos", "truth_all", "truth_vis"), ("acceptance", "truth_vis", "truth_acc"),
             ("detector", "truth_acc", "delphes"), ("b tag", "delphes", "delphes_btag")]
    for lab, a, b in steps:
        for m in ("mt", "mW"):
            d = boot(col(f"{b}_{m}") - col(f"{a}_{m}"))
            print(f"  {lab:11s} {m}: {d[0]:+6.2f} ± {d[1]:4.2f} GeV")
    d = boot(col("truth_vis_mt") - col("truth_vis_parton_mt"))
    print(f"  {'pairing':11s} mt (chi2 - parton): {d[0]:+6.2f} ± {d[1]:4.2f} GeV")
    ev = {k: np.median([r[k] for r in rows]) for k in ("E_all", "E_vis", "E_acc", "E_pf")}
    print("median visible energy: " + ", ".join(f"{k} {v:.1f}" for k, v in ev.items()))


def generate(n_gen, seed):
    gen.WORK = os.path.join(HERE, f"mc_topval_s{seed}")
    gen.SEED = dict(gen.SEED, ttbar=seed)
    os.makedirs(gen.WORK, exist_ok=True)
    lhe = gen.run_madgraph("ttbar", n_gen)
    root = gen.run_delphes("ttbar", lhe, n_gen)
    print("ROOT:", root)
    return root


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "analyse":
        analyse(sys.argv[2], sys.argv[3])
    elif cmd == "generate":
        root = generate(int(sys.argv[2]), int(sys.argv[3]))
        analyse(root, f"val_s{sys.argv[3]}")
