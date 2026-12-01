"""Event samples following Okawa et al. (PLB 864 (2025) 139393), Sec. 3:
MadGraph5 + Pythia8 + Delphes (CEPC card).

  * Processes: e+e- -> Z -> qq (91.2 GeV); ZH -> qq bb (240 GeV, Z to non-b quarks);
    ttbar -> bqq bqq fully hadronic (350 GeV).
  * MadGraph generates the matrix element, Pythia8 showers and hadronises,
    Delphes runs the fast detector simulation.
  * Clustering inputs are particle-flow objects
    (EFlowTrack + EFlowPhoton + EFlowNeutralHadron).
  * Selection: all jets |cos theta| < 0.9; sqrt(d_nm) > 20 GeV for the two
    lowest-pT jets; exactly two b-tagged jets for ZH and ttbar.
Known difference: the public delphes_card_CEPC.tcl (2016) is used; the CEPC 4th
detector concept card used by Okawa et al. is not public. No generator-level
cuts are applied; selection is done at reconstruction level.

b-tagging is applied to the ee-k_t exclusive K jets: for each process a derived
card switches FastJetFinder to ee_kt (algorithm 11), exclusive NJets=K, and
writes JetEnergyScale/jets directly. Reference labels are recomputed with
Python FastJet on the same EFlow input and matched to the Delphes jets by
four-momentum to obtain the b-tags; events that fail matching are dropped and
counted.

Usage:
    python gen_okawa_samples.py all  [n_gen]      # default 400 per process
    python gen_okawa_samples.py Z    [n_gen]
Environment variables:
    HEP_ENV  conda env with Delphes/ROOT/Pythia8/FastJet (provides bin/python
             and cards/delphes_card_CEPC.tcl)
    MG5_BIN  path to the mg5_aMC executable (MadGraph5_aMC@NLO 3.8.1 was used)
"""
import os
import re
import sys
import gzip
import shutil
import subprocess
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.environ.get("HEP_ENV", os.environ.get("CONDA_PREFIX", ""))
PY = os.path.join(ENV, "bin", "python")
MG5 = os.environ.get("MG5_BIN", "mg5_aMC")
BASE_CARD = os.path.join(ENV, "cards", "delphes_card_CEPC.tcl")
WORK = os.path.join(HERE, "mc_okawa")
sys.path.insert(0, HERE)
import paths  # noqa: E402
OUT = os.path.join(paths.DATA, "real_data_delphes")

PROCS = {
    #        K   sqrt(s)  MadGraph process lines
    "Z":    (2,  91.2, ["define q = u d s c b u~ d~ s~ c~ b~",
                        "generate e+ e- > z > q q"]),
    "ZH":   (4, 240.0, ["generate e+ e- > z h, z > j j, h > b b~"]),
    "ttbar": (6, 350.0, ["generate e+ e- > t t~, (t > b w+, w+ > j j), "
                         "(t~ > b~ w-, w- > j j)"]),
}
SEED = {"Z": 101, "ZH": 202, "ttbar": 303}
N_BTAG = {"Z": None, "ZH": 2, "ttbar": 2}
COS_MAX = 0.9
SQRT_DNM_MIN = 20.0   # GeV


# ---------------------------------------------------------------- stage 1: MG
def run_madgraph(name, n_gen):
    K, ecm, lines = PROCS[name]
    pdir = os.path.join(WORK, f"mg_{name}")
    lhe = os.path.join(pdir, "Events", "run_01", "unweighted_events.lhe")
    if os.path.exists(lhe):
        print(f"[{name}] LHE exists, skip MadGraph")
        return lhe
    if os.path.exists(pdir):
        shutil.rmtree(pdir)
    script = os.path.join(WORK, f"mg_{name}.mg5")
    with open(script, "w") as f:
        f.write("set auto_update 0\nset automatic_html_opening False\n"
                "import model sm\n")
        f.write("\n".join(lines) + "\n")
        f.write(f"output {pdir} -f\n")
        f.write(f"launch {pdir}\n0\n")           # no shower/detector in MG
        for k, v in [("nevents", n_gen), ("ebeam1", ecm / 2), ("ebeam2", ecm / 2),
                     ("iseed", SEED[name]),
                     ("ptj", 0), ("ptb", 0), ("etaj", -1), ("etab", -1),
                     ("drjj", 0), ("drbb", 0), ("drbj", 0),
                     ("mmjj", 0), ("mmbb", 0), ("use_syst", "False")]:
            f.write(f"set {k} {v}\n")
        f.write("done\n")
    print(f"[{name}] MadGraph: {n_gen} events at {ecm} GeV")
    subprocess.run([PY, MG5, script], check=True, cwd=WORK,
                   stdout=open(os.path.join(WORK, f"mg_{name}.log"), "w"),
                   stderr=subprocess.STDOUT)
    with gzip.open(lhe + ".gz", "rb") as fi, open(lhe, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    return lhe


# ---------------------------------------------------------------- stage 2: Delphes
def make_card(name):
    K = PROCS[name][0]
    txt = open(BASE_CARD).read()
    new_block = (
        "module FastJetFinder FastJetFinder {\n"
        "  set InputArray EFlowMerger/eflow\n"
        "  set OutputArray jets\n"
        "  # ee_kt (Durham), exclusive N-jet mode, aligned with Okawa\n"
        "  set JetAlgorithm 11\n"
        "  set ExclusiveClustering true\n"
        f"  set NJets {K}\n"
        "  set JetPTMin 0.0\n"
        "}\n")
    txt, n = re.subn(r"module FastJetFinder FastJetFinder \{.*?\n\}\n",
                     new_block, txt, count=1, flags=re.S)
    assert n == 1, "FastJetFinder block not found in CEPC card"
    txt, n = re.subn(r"(add Branch UniqueObjectFinder/jets Jet Jet\n)",
                     r"\1  add Branch JetEnergyScale/jets ExclJet Jet\n", txt, count=1)
    assert n == 1, "TreeWriter jet branch not found in CEPC card"
    path = os.path.join(WORK, f"delphes_card_CEPC_eekt{K}.tcl")
    open(path, "w").write(txt)
    return path


def run_delphes(name, lhe, n_gen):
    root = os.path.join(WORK, f"delphes_{name}.root")
    if os.path.exists(root):
        print(f"[{name}] Delphes ROOT exists, skip")
        return root
    card = make_card(name)
    cmnd = os.path.join(WORK, f"pythia_{name}.cmnd")
    open(cmnd, "w").write(
        f"Main:numberOfEvents = {n_gen}\n"
        "Beams:frameType = 4\n"
        f"Beams:LHEF = {lhe}\n"
        "Print:quiet = on\n"
        "Random:setSeed = on\n"
        f"Random:seed = {SEED[name]}\n")
    print(f"[{name}] Pythia8 + Delphes(CEPC, ee-kt K={PROCS[name][0]})")
    subprocess.run([os.path.join(ENV, "bin", "DelphesPythia8"), card, cmnd, root],
                   check=True, cwd=WORK,
                   stdout=open(os.path.join(WORK, f"delphes_{name}.log"), "w"),
                   stderr=subprocess.STDOUT)
    return root


# ---------------------------------------------------------------- stage 3: extract
def eekt_exclusive(p4, K):
    import fastjet as fj
    import fastjet_cxx as cx
    parts = []
    for i, (E, px, py, pz) in enumerate(p4):
        pj = cx.PseudoJet(float(px), float(py), float(pz), float(E))
        pj.set_user_index(i)
        parts.append(pj)
    cs = cx.ClusterSequence(parts, cx.JetDefinition(fj.ee_kt_algorithm))
    jets = cs.exclusive_jets(int(K))
    order = sorted(range(len(jets)), key=lambda k: -jets[k].e())
    lab = np.full(len(p4), -1, dtype=int)
    jp4 = []
    for newk, k in enumerate(order):
        for c in jets[k].constituents():
            lab[c.user_index()] = newk
        j = jets[k]
        jp4.append([j.e(), j.px(), j.py(), j.pz()])
    return lab, np.array(jp4)


def d_nm(a, b):
    """Durham distance between two jet four-vectors (E,px,py,pz)."""
    pa, pb = a[1:], b[1:]
    cos = pa @ pb / max(np.linalg.norm(pa) * np.linalg.norm(pb), 1e-12)
    return 2.0 * min(a[0] ** 2, b[0] ** 2) * (1.0 - cos)


def extract(name, root):
    import ROOT
    ROOT.gSystem.Load("libDelphes")
    K = PROCS[name][0]
    f = ROOT.TFile.Open(root)
    t = f.Get("Delphes")
    keep = []
    cnt = dict(total=0, match_fail=0, cos=0, dnm=0, btag=0, passed=0)
    for e in t:
        cnt["total"] += 1
        objs = list(e.EFlowTrack) + list(e.EFlowPhoton) + list(e.EFlowNeutralHadron)
        p4 = np.array([[o.P4().E(), o.P4().Px(), o.P4().Py(), o.P4().Pz()]
                       for o in objs])
        if len(p4) < K + 2:
            cnt["match_fail"] += 1
            continue
        lab, jp4 = eekt_exclusive(p4, K)

        # b-tag from Delphes jets, matched to our jets by four-momentum
        dj = [(np.array([j.P4().E(), j.P4().Px(), j.P4().Py(), j.P4().Pz()]),
               int(j.BTag & 1)) for j in e.ExclJet]
        btag = np.zeros(K, dtype=int)
        ok = len(dj) == K
        if ok:
            for k in range(K):
                dist = [np.abs(v - jp4[k]).max() for v, _ in dj]
                m = int(np.argmin(dist))
                if dist[m] > 1e-3 * max(jp4[k][0], 1.0):
                    ok = False
                    break
                btag[k] = dj[m][1]
        if not ok:
            cnt["match_fail"] += 1
            continue

        # Okawa selection
        cos = np.abs(jp4[:, 3]) / np.maximum(np.linalg.norm(jp4[:, 1:], axis=1), 1e-12)
        if np.any(cos >= COS_MAX):
            cnt["cos"] += 1
            continue
        pt = np.hypot(jp4[:, 1], jp4[:, 2])
        lo = np.argsort(pt)[:2]
        if np.sqrt(d_nm(jp4[lo[0]], jp4[lo[1]])) <= SQRT_DNM_MIN:
            cnt["dnm"] += 1
            continue
        if N_BTAG[name] is not None and btag.sum() != N_BTAG[name]:
            cnt["btag"] += 1
            continue
        cnt["passed"] += 1
        keep.append(dict(E=p4[:, 0], px=p4[:, 1], py=p4[:, 2], pz=p4[:, 3],
                         eekt_label=lab, jet_btag=btag, jet_p4=jp4,
                         K=K, n=len(p4)))
    return keep, cnt


def save(name, evs):
    os.makedirs(OUT, exist_ok=True)
    obj = lambda key: np.array([e[key] for e in evs], dtype=object)
    path = os.path.join(OUT, f"eejets_{name}.npz")
    np.savez(path, px=obj("px"), py=obj("py"), pz=obj("pz"), E=obj("E"),
             eekt_label=obj("eekt_label"), jet_btag=obj("jet_btag"),
             jet_p4=obj("jet_p4"),
             K=np.array([e["K"] for e in evs]), n=np.array([e["n"] for e in evs]))
    return path


def main(name, n_gen):
    os.makedirs(WORK, exist_ok=True)
    lhe = run_madgraph(name, n_gen)
    root = run_delphes(name, lhe, n_gen)
    evs, cnt = extract(name, root)
    path = save(name, evs)
    n = [e["n"] for e in evs]
    Ev = [e["E"].sum() for e in evs]
    print(f"[{name}] cutflow {cnt}")
    if evs:
        print(f"[{name}] saved {len(evs)} events -> {path}; "
              f"N median {int(np.median(n))} [{min(n)},{max(n)}], "
              f"Evis median {np.median(Ev):.1f} GeV")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    n_gen = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    for p in (PROCS if which == "all" else [which]):
        main(p, n_gen)
