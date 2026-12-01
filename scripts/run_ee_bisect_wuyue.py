"""Penalty-free recursive bisection on the WuYue coherent Ising machines
(WuYue-QPU-Qboson-1000 and WuYue-QPU-Qboson-550-2, 8-bit couplings, max|J| = 127).

Splitting a set S in two needs one spin per particle, s_i = +-1, and the
objective is the within-group cost

    H(s) = sum_{i<j in S} w_ij (1 + s_i s_j)/2
         = const + (1/2) sum_{i<j in S} w_ij s_i s_j

so J_ij = w_ij/2 with no linear fields, no penalty and no auxiliary spin. The
global flip s -> -s only relabels the two groups. Weights are the raw Durham
distances (compress=False).

K jets are built by K-1 splits. At each step the group with the largest internal
cost sum_{i<j in g} w_ij is split. Every returned spin configuration is scored on
the float objective and the lowest-cost one is kept; the ee-k_t reference labels
are read only when computing the final efficiency.

WuYue interface: dense JSON Ising matrix, asynchronous submission (timeout=0).
The server maximises s@J@s, so -J is submitted.

Usage (one split per round; each round needs the previous result):

    python run_ee_bisect_wuyue.py step  Z            # submit next pending split
    python run_ee_bisect_wuyue.py fetch              # collect, apply, score
    python run_ee_bisect_wuyue.py status             # where every event stands
    python run_ee_bisect_wuyue.py auto  400          # drive all events
    python run_ee_bisect_wuyue.py drive Z 0 --local  # full K-1 chain, local solver

Environment: WUYUE_CREDS (credentials file with WUYUE_ACCESS_KEY_ID and
WUYUE_ACCESS_KEY_SECRET), WUYUE_DEVICE, BISECT_STATE, BISECT_PROCS.
"""
import os
import sys
import json
import time
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

SAVE_DIR = paths.HW
os.makedirs(SAVE_DIR, exist_ok=True)

# Event sample (MG5 + Pythia8 + Delphes CEPC, gen_okawa_samples.py), raw ee-k_t weights.
DATA_DIR, COMPRESS = "real_data_delphes", False
STATE_JSON = os.path.join(SAVE_DIR, "bisect_state_delphes.json")
# BISECT_STATE: alternative state file (single-device rerun, repeat runs)
if os.environ.get("BISECT_STATE"):
    STATE_JSON = os.path.join(SAVE_DIR, os.environ["BISECT_STATE"])

KMAP = {"Z": 2, "ZH": 4, "ttbar": 6}
# BISECT_PROCS=ttbar restricts `auto` to the listed processes
AUTO_PROCS = os.environ.get("BISECT_PROCS", ",".join(KMAP)).split(",")
T_DEVICE = 127          # 8-bit couplings
N_LOCAL_RESTART = 12


# ---------------------------------------------------------------- weights
def eekt_distance(px, py, pz, E, compress=True):
    """Durham/ee-k_t distance, Okawa et al. Eq.(15): d = 2 min(E_i^2,E_j^2)(1-cos).

    Inlined so that this module depends only on numpy and the WuYue SDK.
    """
    p = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
    phat = np.stack([px, py, pz], axis=1) / np.maximum(p, 1e-12)[:, None]
    cos = np.clip(phat @ phat.T, -1.0, 1.0)
    Emin2 = np.minimum(E[:, None] ** 2, E[None, :] ** 2)
    d = 2.0 * Emin2 * (1.0 - cos)
    np.fill_diagonal(d, 0.0)
    if compress:
        d = np.log1p(d)
    return d


def load_event(name, ev):
    d = np.load(os.path.join(paths.DATA, DATA_DIR, f"eejets_{name}.npz"),
                allow_pickle=True)
    px, py, pz, E = (np.asarray(d[k][ev], dtype=float) for k in ("px", "py", "pz", "E"))
    return dict(W=eekt_distance(px, py, pz, E, compress=COMPRESS),
                ref=d["eekt_label"][ev].astype(int), N=len(px), K=KMAP[name])


# ---------------------------------------------------------------- Ising block
def build_split_ising(W, members, T=T_DEVICE):
    """Coupling-only Ising for one K=2 split. Returns (M_int, scale).

    H_within = const + (1/2) sum_{i<j} w_ij s_i s_j, so M = W_sub/2 with the
    diagonal zeroed (s_i^2 = 1 makes it a discarded constant) and no field row.
    """
    sub = np.asarray(W[np.ix_(members, members)], dtype=float)
    M = sub / 2.0
    np.fill_diagonal(M, 0.0)
    m = float(np.max(np.abs(M)))
    if m == 0:
        return np.zeros_like(M), 0.0
    return np.rint(M * (T / m)), T / m


def split_cost(W, members, s):
    """Within-group cost after assigning signs s. The true float objective."""
    same = np.equal.outer(s, s)
    sub = W[np.ix_(members, members)]
    return float(np.sum(np.triu(sub * same, 1)))


def pick_group(W, labels):
    """Largest-internal-cost group. Reads only W, never the reference."""
    groups = [np.where(labels == g)[0] for g in range(labels.max() + 1)]
    cand = [m for m in groups if len(m) >= 2]
    if not cand:
        return None
    key = [split_cost(W, m, np.ones(len(m))) for m in cand]
    return cand[int(np.argmax(key))]


def decode_split(s, W, members):
    """Spins -> a genuine two-way split, scored on the true objective.

    A uniform s means the device returned "do not split", which carries no
    information for a divisive step. We then flip the single particle whose
    removal lowers the within-group cost most, which is the best rank-1 move
    consistent with the same objective.
    """
    s = np.sign(np.asarray(s, dtype=float).ravel()[:len(members)])
    s[s == 0] = 1.0
    degenerate = len(np.unique(s)) == 1
    if degenerate:
        sub = W[np.ix_(members, members)]
        i = int(np.argmax(sub.sum(axis=1)))
        s = np.ones(len(members))
        s[i] = -1.0
    return s, degenerate


# ---------------------------------------------------------------- local solver
def solve_split_local(M_int, W, members, rng, n_restart=N_LOCAL_RESTART):
    """Local-search reference for the same quantized matrix the device gets.

    Not a baseline to beat the device with, just the control that tells us
    whether the hardware sample is better or worse than cheap classical effort
    on an identical input.
    """
    n = len(members)
    best_s, best_c = None, np.inf
    for _ in range(n_restart):
        s = rng.choice([-1.0, 1.0], size=n)
        if len(np.unique(s)) == 1:
            s[rng.integers(0, n)] *= -1
        improved, it = True, 0
        while improved and it < 80:
            improved, it = False, it + 1
            for i in range(n):
                loc = float(M_int[i] @ s) - M_int[i, i] * s[i]
                if loc * s[i] > 0:          # flipping lowers same-group cost
                    s[i] *= -1
                    improved = True
        if len(np.unique(s)) == 1:
            continue
        c = split_cost(W, members, s)       # score on the TRUE objective
        if c < best_c:
            best_c, best_s = c, s.copy()
    if best_s is None:
        best_s = np.ones(n)
        best_s[0] = -1.0
        best_c = split_cost(W, members, best_s)
    return best_s, best_c


def jet_efficiency(pred, ref, K):
    cont = np.zeros((K, K), dtype=int)
    for r, p in zip(ref, pred):
        cont[r, p] += 1
    return max(sum(cont[i, perm[i]] for i in range(K))
               for perm in itertools.permutations(range(K))) / len(ref)


# ---------------------------------------------------------------- state
def load_state():
    return json.load(open(STATE_JSON)) if os.path.exists(STATE_JSON) else {}


def save_state(st):
    json.dump(st, open(STATE_JSON, "w"), indent=2, ensure_ascii=False)


def ev_key(name, ev):
    return f"{name}_ev{ev}"


def get_entry(st, name, ev):
    k = ev_key(name, ev)
    if k not in st:
        inst = load_event(name, ev)
        st[k] = dict(process=name, event=ev, N=inst["N"], K=inst["K"],
                     labels=[0] * inst["N"], splits=[], done=False)
    return st[k]


def apply_split(entry, members, s):
    labels = np.asarray(entry["labels"], dtype=int)
    labels[np.asarray(members)[s > 0]] = labels.max() + 1
    entry["labels"] = labels.tolist()
    # bool(): numpy comparisons yield np.bool_, which json.dump refuses
    entry["done"] = bool((labels.max() + 1) >= entry["K"])


def score_entry(entry):
    inst = load_event(entry["process"], entry["event"])
    labels = np.asarray(entry["labels"], dtype=int)
    entry["jet_eff"] = jet_efficiency(labels, inst["ref"], inst["K"])
    entry["n_groups"] = int(labels.max() + 1)
    return entry["jet_eff"]


# ---------------------------------------------------------------- credentials
def load_creds():
    p = os.path.expanduser(os.environ.get("WUYUE_CREDS", "~/.wuyue/credentials"))
    c = {}
    for line in open(p):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            c[k.strip()] = v.strip().strip('"').strip("'")
    return c


def make_runner():
    from wuyue.plugin.runner import Runner
    c = load_creds()
    c["WUYUE_DEVICE_ID"] = os.environ.get("WUYUE_DEVICE", c["WUYUE_DEVICE_ID"])
    return Runner(access_key=c["WUYUE_ACCESS_KEY_ID"],
                  secret_key=c["WUYUE_ACCESS_KEY_SECRET"]), c


# ---------------------------------------------------------------- commands
def cmd_step(name, evs):
    """Submit the next pending split for each event. One job per event per call."""
    runner, c = make_runner()
    st = load_state()
    for ev in evs:
        entry = get_entry(st, name, ev)
        if entry["done"]:
            print(f"  {ev_key(name, ev)}: K groups reached, nothing to submit")
            continue
        if any(not sp.get("fetched") for sp in entry["splits"]):
            print(f"  {ev_key(name, ev)}: a split is still in flight, run fetch")
            continue
        inst = load_event(name, ev)
        labels = np.asarray(entry["labels"], dtype=int)
        members = pick_group(inst["W"], labels)
        if members is None:
            entry["done"] = True
            print(f"  {ev_key(name, ev)}: no splittable group left")
            continue
        M_int, scale = build_split_ising(inst["W"], members)
        n = len(members)
        if np.max(np.abs(M_int)) > T_DEVICE:
            print(f"  {ev_key(name, ev)}: max|M|={np.max(np.abs(M_int)):.0f} "
                  f"over budget {T_DEVICE}, refusing")
            continue
        rnd = len(entry["splits"])
        task_name = f"bis_{name[:2].upper()}_e{ev}_r{rnd}_n{n}"
        if len(task_name) > 24:
            task_name = task_name[:24].rstrip("_")
        # server maximizes s@J@s; we want to minimize s@M@s
        J = (-M_int).astype(int)
        print(f"\n{task_name}: group size {n}, spins {n} "
              f"(one-hot would need {inst['N'] * inst['K'] + 1})")
        t0 = time.time()
        res = runner.run(None, shots=1, qubits=n, task_name=task_name,
                         device_id=c["WUYUE_DEVICE_ID"],
                         qboson_in_data=json.dumps(J.tolist()),
                         matrix_type="ising", timeout=0)
        tid = res.get_task_id()
        print(f"  ok task_id={tid}  ({time.time() - t0:.1f}s)")
        entry["splits"].append(dict(round=rnd, members=[int(m) for m in members],
                                    n_spin=n, task_id=tid, task_name=task_name,
                                    device=c["WUYUE_DEVICE_ID"],
                                    scale=scale, fetched=False,
                                    submitted=time.strftime("%F %T")))
        save_state(st)


def cmd_fetch():
    """Collect finished splits, apply them, and score against the local control."""
    runner, _ = make_runner()
    st = load_state()
    rng = np.random.default_rng(20261025)
    quota_hit = False
    for k, entry in st.items():
        inst = None
        for sp in entry["splits"]:
            if sp.get("fetched"):
                continue
            body = runner.get_task_result(sp["task_id"]).data
            b = body if isinstance(body, dict) else vars(body)
            status = b.get("_task_status")
            # the server's "insufficient quota" message contains "\u989d\u5ea6"
            if status == 6 and "\u989d\u5ea6" in str(b.get("_out_data")):
                quota_hit = True
            if status == 6:
                # failed on the server: keep the record, drop it from the chain
                # so the next step resubmits the same group
                print(f"  {sp['task_name']}: task_status=6 failed, will resubmit")
                entry.setdefault("failed_splits", []).append(sp)
                entry["splits"].remove(sp)
                save_state(st)
                break
            if status != 5:
                print(f"  {sp['task_name']}: task_status={status} not finished")
                continue
            recs = b.get("_out_data")
            if isinstance(recs, str):
                recs = json.loads(recs)
            if inst is None:
                inst = load_event(entry["process"], entry["event"])
            members = np.asarray(sp["members"], dtype=int)
            M_int, _ = build_split_ising(inst["W"], members)

            # reference-independent selection: lowest TRUE within-group cost
            best = None
            n_degen = 0
            for rec in recs:
                s, degen = decode_split(rec["solutionVector"], inst["W"], members)
                n_degen += int(degen)
                cost = split_cost(inst["W"], members, s)
                if best is None or cost < best[1]:
                    best = (s, cost)
            s_dev, c_dev = best
            s_loc, c_loc = solve_split_local(M_int, inst["W"], members, rng)
            uniform = split_cost(inst["W"], members, np.ones(len(members)))

            sp.update(fetched=True, n_samples=int(len(recs)),
                      n_degenerate=int(n_degen),
                      cost_device=float(c_dev), cost_local=float(c_loc),
                      cost_uniform=float(uniform),
                      gain_device=float(uniform - c_dev),
                      gain_local=float(uniform - c_loc),
                      device_beats_local=bool(c_dev < c_loc),
                      spins=[int(v) for v in s_dev],
                      time_consume=b.get("_time_consume"))
            apply_split(entry, members, s_dev)
            print(f"  {sp['task_name']}: samples={len(recs)} "
                  f"cost dev={c_dev:.4g} loc={c_loc:.4g} "
                  f"{'DEV' if c_dev < c_loc else 'LOC'} wins"
                  + (f"  ({n_degen} degenerate)" if n_degen else ""))
            save_state(st)
        if entry["done"] and "jet_eff" not in entry:
            print(f"  {k}: K={entry['K']} reached, "
                  f"jet_eff={score_entry(entry):.3f}")
            save_state(st)
    if quota_hit:
        raise SystemExit("WuYue quota exhausted, stopping; state is saved")


def cmd_drive(name, evs, local=True):
    """Run the whole K-1 chain with the local solver. No quota, no network.

    Same code path as the device arm, with solve_split_local standing in for the
    submission, so the bookkeeping is validated before any quota is spent.
    """
    if not local:
        raise SystemExit("drive is the no-quota path; use step/fetch for hardware")
    rng = np.random.default_rng(20261025)
    for ev in evs:
        inst = load_event(name, ev)
        labels = np.zeros(inst["N"], dtype=int)
        print(f"\n{ev_key(name, ev)}: N={inst['N']} K={inst['K']}")
        for rnd in range(inst["K"] - 1):
            members = pick_group(inst["W"], labels)
            if members is None:
                break
            M_int, _ = build_split_ising(inst["W"], members)
            s, cost = solve_split_local(M_int, inst["W"], members, rng)
            uniform = split_cost(inst["W"], members, np.ones(len(members)))
            labels[members[s > 0]] = labels.max() + 1
            print(f"  round {rnd}: n={len(members):>4d} spins={len(members):>4d} "
                  f"cost {uniform:.4g} -> {cost:.4g}")
        eff = jet_efficiency(labels, inst["ref"], inst["K"])
        print(f"  groups={labels.max() + 1} jet_eff={eff:.3f}  "
              f"(one-hot would need {inst['N'] * inst['K'] + 1} spins, "
              f"max split used {inst['N']})")


def cmd_auto(n_per_proc, max_inflight=30, poll=60):
    """Unattended loop: submit, fetch, repeat until every event reaches K groups.

    Restart-safe: all progress lives in STATE_JSON, so rerunning resumes.
    """
    while True:
        st = load_state()
        todo = []
        n_infl = 0
        for name in AUTO_PROCS:
            n_av = len(np.load(os.path.join(paths.DATA, DATA_DIR, f"eejets_{name}.npz"),
                               allow_pickle=True)["px"])
            for ev in range(min(n_per_proc, n_av)):
                e = st.get(ev_key(name, ev))
                if e and e["done"]:
                    continue
                if e and any(not sp.get("fetched") for sp in e["splits"]):
                    n_infl += 1
                    continue
                todo.append((name, ev))
        if not todo and n_infl == 0:
            print("all events done", flush=True)
            break
        room = max(0, max_inflight - n_infl)
        batch = todo[:room]
        for name in KMAP:
            evs = [ev for p, ev in batch if p == name]
            if evs:
                cmd_step(name, evs)
        print(f"[{time.strftime('%F %T')}] submitted {len(batch)}, "
              f"in flight before {n_infl}, waiting {len(todo) - len(batch)}", flush=True)
        time.sleep(poll)
        cmd_fetch()


def cmd_status():
    st = load_state()
    if not st:
        print("no state yet")
        return
    print(f"{'event':14s}{'N':>5s}{'K':>3s}{'groups':>8s}{'splits':>8s}"
          f"{'inflight':>10s}{'jet_eff':>9s}{'dev>loc':>9s}")
    for k, e in sorted(st.items()):
        ng = max(e["labels"]) + 1 if e["labels"] else 0
        infl = sum(1 for s in e["splits"] if not s.get("fetched"))
        done = [s for s in e["splits"] if s.get("fetched")]
        wins = sum(1 for s in done if s.get("device_beats_local"))
        eff = e.get("jet_eff")
        print(f"{k:14s}{e['N']:>5d}{e['K']:>3d}{ng:>8d}{len(e['splits']):>8d}"
              f"{infl:>10d}"
              f"{(f'{eff:.3f}' if eff is not None else '-'):>9s}"
              f"{(f'{wins}/{len(done)}' if done else '-'):>9s}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        sys.exit(1)
    if a[0] == "step":
        cmd_step(a[1], [int(x) for x in a[2:]])
    elif a[0] == "fetch":
        cmd_fetch()
    elif a[0] == "status":
        cmd_status()
    elif a[0] == "auto":
        cmd_auto(int(a[1]) if len(a) > 1 else 400)
    elif a[0] == "drive":
        evs = [int(x) for x in a[2:] if not x.startswith("--")]
        cmd_drive(a[1], evs, local="--local" in a)
    else:
        print(__doc__)
