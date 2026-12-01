"""One-hot QUBO on WuYue hardware: the 8-bit control arm.

The bisection runs show what the device does without a penalty. This file puts
the one-hot formulation (Okawa Eq. 16) on the same device so the precision wall
is measured on hardware, not only in the T=127 simulation (bsb_offline.py).

Formulation, identical to bsb_offline.oh_tight_T127:
  Q = build_Q(D, K, lam), raw ee-kt D (compress=False), tight lam = 1.05 max_i S_i
  x = (1+s)/2  ->  E(s) = -1/2 s J s - h s + const
  h is absorbed into one auxiliary spin a: J'[i,a] = h_i, so E = -1/2 s' J' s'
  with s_a = +1 (decode by gauge s_i * s_a). (J', h) are rounded jointly to
  integers with max|.| = T = 127, which is what the device receives.
  Minimising E is maximising s' J' s'; the server maximises s@J@s, so J' is
  submitted as is (no extra sign, unlike the bisection script, where we minimise
  s M s and therefore send -M).

Selection is reference-independent: among the returned samples keep the one
with the lowest TRUE float QUBO energy. The ee-kt labels are used only to score.
No repair is applied, so the violation fraction is the device's own.

usage:
  python run_ee_onehot_wuyue.py check Z 0 1 2      # offline sign/scale check, no quota
  python run_ee_onehot_wuyue.py submit Z 0-49
  python run_ee_onehot_wuyue.py fetch
  python run_ee_onehot_wuyue.py summary
env: WUYUE_DEVICE (default from credentials), WUYUE_CREDS
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402
from run_ee_bisect_wuyue import eekt_distance, jet_efficiency, make_runner  # noqa: E402

DATA_DIR = "real_data_delphes"
KMAP = {"Z": 2, "ZH": 4, "ttbar": 6}
T_DEVICE = 127
STATE_JSON = os.path.join(paths.HW, "onehot_state_delphes.json")


def build_Q(D, K, lam):
    """Upper-triangular one-hot QUBO, same as qubo_common.build_Q."""
    N = D.shape[0]
    Q = np.zeros((N * K, N * K))
    iu, ju = np.triu_indices(N, 1)
    for k in range(K):
        Q[iu * K + k, ju * K + k] += D[iu, ju]
    for i in range(N):
        b = i * K
        Q[np.arange(b, b + K), np.arange(b, b + K)] -= lam
        p, q = np.triu_indices(K, 1)
        Q[b + p, b + q] += 2 * lam
    return Q


def tight_lambda(D, N, K):
    m = int(np.ceil(N / K))
    worst = [np.sort(np.delete(D[i], i))[::-1][:max(m - 1, 1)].sum() for i in range(N)]
    return 1.05 * float(np.max(worst))


def instance(name, ev):
    d = np.load(os.path.join(paths.DATA, DATA_DIR, f"eejets_{name}.npz"), allow_pickle=True)
    px, py, pz, E = (np.asarray(d[k][ev], float) for k in ("px", "py", "pz", "E"))
    N, K = len(px), KMAP[name]
    D = eekt_distance(px, py, pz, E, compress=False)
    lam = tight_lambda(D, N, K)
    Q = build_Q(D, K, lam)
    Qs = (Q + Q.T) / 2.0
    J = -0.5 * Qs
    np.fill_diagonal(J, 0.0)
    h = -0.5 * Qs.sum(axis=1)
    n = N * K
    Ja = np.zeros((n + 1, n + 1))
    Ja[:n, :n] = J
    Ja[:n, n] = h
    Ja[n, :n] = h
    m = np.max(np.abs(Ja))
    Jint = np.rint(Ja * (T_DEVICE / m))
    return dict(N=N, K=K, D=D, Q=Q, lam=lam, Jint=Jint,
                ref=np.asarray(d["eekt_label"][ev], int),
                zero_frac=float(np.mean(Jint[np.triu_indices(n, 1)][
                    np.abs(Ja[np.triu_indices(n, 1)]) > 0] == 0)))


def decode(sv, N, K):
    s = np.sign(np.asarray(sv, float).ravel()[:N * K + 1])
    s[s == 0] = 1
    return ((1 + s[:N * K] * s[N * K]) / 2).astype(int)


def labels_viol(x, N, K):
    B = x.reshape(N, K)
    return B.argmax(axis=1), float(np.mean(B.sum(axis=1) != 1))


def parse_evs(args):
    out = []
    for a in args:
        if "-" in a:
            lo, hi = map(int, a.split("-"))
            out += list(range(lo, hi + 1))
        else:
            out.append(int(a))
    return out


def load_state():
    return json.load(open(STATE_JSON)) if os.path.exists(STATE_JSON) else {}


def save_state(st):
    json.dump(st, open(STATE_JSON, "w"), indent=1, ensure_ascii=False)


def cmd_check(name, evs):
    """Server objective s'J's must track -E_true on random and reference states."""
    rng = np.random.default_rng(1)
    for ev in evs:
        it = instance(name, ev)
        N, K, Q, J = it["N"], it["K"], it["Q"], it["Jint"]
        S = rng.choice([-1.0, 1.0], size=(200, N * K + 1))
        x_ref = np.zeros(N * K, int)
        x_ref[np.arange(N) * K + it["ref"]] = 1
        S[0, :N * K], S[0, N * K] = 2 * x_ref - 1, 1.0      # include the reference
        srv = np.einsum("bi,ij,bj->b", S, J, S)
        X = np.array([decode(s, N, K) for s in S])
        Et = np.einsum("bi,ij,bj->b", X, Q, X)
        print(f"{name} ev{ev} N={N} spins={N * K + 1} lam={it['lam']:.4g} "
              f"max|J|={np.max(np.abs(J)):.0f} corr(srv,-E)={np.corrcoef(srv, -Et)[0, 1]:.4f} "
              f"zero-rounded couplings={it['zero_frac']:.2f}")


def cmd_submit(name, evs):
    runner, c = make_runner()
    dev = c["WUYUE_DEVICE_ID"]
    st = load_state()
    for ev in evs:
        k = f"{name}_ev{ev}"
        if k in st and st[k].get("status") in ("submitted", "done"):
            continue
        it = instance(name, ev)
        n = it["N"] * it["K"] + 1
        tname = f"oh_{name[:2].upper()}_e{ev}_n{n}"[:24]
        res = runner.run(None, shots=1, qubits=n, task_name=tname, device_id=dev,
                         qboson_in_data=json.dumps(it["Jint"].astype(int).tolist()),
                         matrix_type="ising", timeout=0)
        st[k] = dict(process=name, event=ev, N=it["N"], K=it["K"], n_spin=n,
                     lam=it["lam"], zero_frac=it["zero_frac"], task_id=res.get_task_id(),
                     task_name=tname, device=dev, status="submitted",
                     submitted=time.strftime("%F %T"))
        print(f"  {tname}: task_id={st[k]['task_id']}", flush=True)
        save_state(st)


def cmd_fetch():
    runner, _ = make_runner()
    st = load_state()
    for k, e in st.items():
        if e["status"] != "submitted":
            continue
        b = runner.get_task_result(e["task_id"]).data
        b = b if isinstance(b, dict) else vars(b)
        status = b.get("_task_status")
        if status == 6:
            print(f"  {e['task_name']}: failed: {b.get('_out_data')}")
            e["status"] = "failed"
            e["error"] = str(b.get("_out_data"))
            save_state(st)
            continue
        if status != 5:
            continue
        recs = b.get("_out_data")
        recs = json.loads(recs) if isinstance(recs, str) else recs
        it = instance(e["process"], e["event"])
        N, K = it["N"], it["K"]
        X = np.array([decode(r["solutionVector"], N, K) for r in recs])
        En = np.einsum("bi,ij,bj->b", X, it["Q"], X)
        x = X[int(np.argmin(En))]
        lab, viol = labels_viol(x, N, K)
        e.update(status="done", n_samples=len(recs), E_best=float(En.min()),
                 jet_eff=jet_efficiency(lab, it["ref"], K), viol=viol,
                 viol_all=[labels_viol(xx, N, K)[1] for xx in X],
                 time_consume=b.get("_time_consume"))
        print(f"  {e['task_name']}: samples={len(recs)} eff={e['jet_eff']:.3f} viol={viol:.3f}",
              flush=True)
        save_state(st)


def cmd_summary():
    import csv
    st = load_state()
    bsb = {}
    p = os.path.join(paths.OFFLINE, "bsb_offline_real_data_delphes_it30000.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            bsb[(r["process"], int(r["event"]))] = r
    for name in KMAP:
        rows = [e for e in st.values() if e["process"] == name and e["status"] == "done"]
        if not rows:
            continue
        eff = np.array([e["jet_eff"] for e in rows])
        viol = np.array([e["viol"] for e in rows])
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        line = (f"{name:6s} n={len(rows):3d} device eff={eff.mean():.3f}+-{se(eff):.3f} "
                f"viol={viol.mean():.3f}")
        m = [bsb[(name, e["event"])] for e in rows if (name, e["event"]) in bsb]
        if m:
            for a in ("oh_tight_flt", "oh_tight_T127", "bi_T127"):
                v = np.array([float(r[a]) for r in m])
                line += f" | bSB {a}={v.mean():.3f}"
        print(line)
    nf = sum(1 for e in st.values() if e["status"] == "failed")
    if nf:
        print(f"{nf} failed tasks")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        sys.exit(1)
    if a[0] == "check":
        cmd_check(a[1], parse_evs(a[2:]))
    elif a[0] == "submit":
        cmd_submit(a[1], parse_evs(a[2:]))
    elif a[0] == "fetch":
        cmd_fetch()
    elif a[0] == "summary":
        cmd_summary()
    else:
        print(__doc__)
