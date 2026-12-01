"""Shared helpers for the one-hot QUBO (Okawa et al., PLB 864 (2025) 139393, Eq. 16).

  eekt_distance_matrix : Durham / ee-k_t distance d_ij = 2 min(E_i^2, E_j^2)(1 - cos theta_ij)
  build_Q, quant       : upper-triangular one-hot QUBO and integer rescaling
  labels_from_x, viol_frac, jet_efficiency : decoding and scoring
  repair_onehot, greedy_local_search       : classical post-processing for one-hot samples
"""
import itertools
import numpy as np


def eekt_distance_matrix(px, py, pz, E, compress=True):
    """Durham distance matrix. compress=True applies log1p to d."""
    p = np.sqrt(px**2 + py**2 + pz**2)
    phat = np.stack([px, py, pz], axis=1) / np.maximum(p, 1e-12)[:, None]
    cos = np.clip(phat @ phat.T, -1.0, 1.0)
    Emin2 = np.minimum(E[:, None] ** 2, E[None, :] ** 2)
    d = 2.0 * Emin2 * (1.0 - cos)
    np.fill_diagonal(d, 0.0)
    if compress:
        d = np.log1p(d)
    return d


def build_Q(W, K, lam):
    """One-hot QUBO: sum of same-jet weights plus lam * sum_i (1 - sum_k x_ik)^2."""
    N = W.shape[0]
    nv = N * K
    Q = np.zeros((nv, nv))
    for i in range(N):
        for j in range(i + 1, N):
            w = W[i, j]
            if w == 0:
                continue
            for k in range(K):
                a, b = i * K + k, j * K + k
                Q[min(a, b), max(a, b)] += w
    for i in range(N):
        idx = [i * K + k for k in range(K)]
        for a in idx:
            Q[a, a] += -lam
        for p in range(K):
            for q in range(p + 1, K):
                a, b = idx[p], idx[q]
                Q[min(a, b), max(a, b)] += 2 * lam
    return Q


def quant(Q, tmax=100):
    m = np.max(np.abs(Q))
    return np.rint(Q * (tmax / m)) if m > 0 else Q.copy()


def viol_frac(x, N, K):
    return sum(1 for p in range(N) if x[p * K:(p + 1) * K].sum() != 1) / N


def labels_from_x(x, N, K):
    lab = np.zeros(N, int)
    for i in range(N):
        b = x[i * K:(i + 1) * K]
        lab[i] = int(np.argmax(b)) if b.sum() else 0
    return lab


def jet_efficiency(pred, ref, K):
    """Fraction of particles assigned as in the reference, maximised over jet relabellings."""
    cont = np.zeros((K, K), int)
    for r, p in zip(ref, pred):
        cont[r, p] += 1
    return max(sum(cont[i, perm[i]] for i in range(K))
               for perm in itertools.permutations(range(K))) / len(ref)


def repair_onehot(x, N, K, DR=None):
    """Make x one-hot feasible.

    A particle with several active jets keeps the one whose current members are
    closest on average; a particle with none joins the closest non-empty jet.
    """
    labels = np.full(N, -1, dtype=int)
    for i in range(N):
        row = x[i * K:(i + 1) * K]
        if row.sum() == 1:
            labels[i] = int(np.argmax(row))

    violated = [i for i in range(N) if labels[i] == -1]
    for i in violated:
        row = x[i * K:(i + 1) * K]
        if row.sum() > 1:
            candidates = np.where(row > 0)[0]
            if DR is not None:
                best_k, best_score = candidates[0], np.inf
                for k in candidates:
                    members = np.where(labels == k)[0]
                    if len(members) > 0:
                        score = np.mean(DR[i, members])
                        if score < best_score:
                            best_score = score
                            best_k = k
                labels[i] = best_k
            else:
                labels[i] = candidates[0]
        else:
            if DR is not None:
                best_k, best_dist = 0, np.inf
                for k in range(K):
                    members = np.where(labels == k)[0]
                    if len(members) > 0:
                        avg_dist = np.mean(DR[i, members])
                        if avg_dist < best_dist:
                            best_dist = avg_dist
                            best_k = k
                labels[i] = best_k
            else:
                sizes = [np.sum(labels == k) for k in range(K)]
                labels[i] = int(np.argmin(sizes))

    x_fixed = np.zeros(N * K, dtype=int)
    for i in range(N):
        x_fixed[i * K + labels[i]] = 1
    return x_fixed


def greedy_local_search(x, Q, N, K, max_iter=100):
    """Move single particles between jets while the QUBO energy decreases."""
    labels = np.zeros(N, dtype=int)
    for i in range(N):
        for k in range(K):
            if x[i * K + k] == 1:
                labels[i] = k
                break

    n_vars = N * K
    x_cur = x.copy()
    E_cur = float(x_cur @ Q @ x_cur)

    for _ in range(max_iter):
        improved = False
        for i in range(N):
            cur_k = labels[i]
            idx_cur = i * K + cur_k
            best_dE = 0.0
            best_new_k = cur_k
            for new_k in range(K):
                if new_k == cur_k:
                    continue
                idx_new = i * K + new_k
                dE = Q[idx_new, idx_new] - Q[idx_cur, idx_cur]
                for j in range(n_vars):
                    if j == idx_cur or j == idx_new or x_cur[j] == 0:
                        continue
                    q_new_j = Q[min(idx_new, j), max(idx_new, j)]
                    q_old_j = Q[min(idx_cur, j), max(idx_cur, j)]
                    dE += 2.0 * (q_new_j - q_old_j)
                if dE < best_dE:
                    best_dE = dE
                    best_new_k = new_k
            if best_new_k != cur_k:
                x_cur[idx_cur] = 0
                x_cur[i * K + best_new_k] = 1
                labels[i] = best_new_k
                E_cur += best_dE
                improved = True
        if not improved:
            break
    return x_cur, E_cur
