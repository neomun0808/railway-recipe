"""Railway recipe: predict the real network's three measures from population
shape, then build the shortest network that beats those predictions with a
margin. Candidate stations are the peaks plus dense population centres;
edges come from Delaunay triangulation and nearest neighbours. A greedy
repair adds edges by coverage, bridge-covering and detour benefit per km,
pruning removes redundant edges, and large-neighbourhood search repeatedly
drops and repairs parts of the network. Deterministic: fixed seeds and
fixed step counts, no clock, no internet, no stored networks.
"""
import copy, json, math, sys
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree



def pick_centers(people, peaks, n_extra=90, dmin=2.2, radius=1.5):
    X = np.array(people, float); P = np.array(peaks, float)
    tree = cKDTree(X[:, :2])
    # population within radius km of each cell, as centre value
    val = np.array([X[idx, 2].sum() for idx in tree.query_ball_point(X[:, :2], radius)])
    order = np.argsort(-val, kind="stable")
    chosen = list(P)
    for idx in order:
        if len(chosen) >= len(P) + n_extra:
            break
        p = X[idx, :2]
        if np.hypot(*(np.array(chosen) - p).T).min() >= dmin:
            chosen.append(p)
    return np.array(chosen)


def candidate_edges(nodes, knn=8):
    edges = set()
    try:
        tri = Delaunay(nodes)
        for s in tri.simplices:
            for a, b in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0])):
                edges.add((min(a, b), max(a, b)))
    except Exception:
        pass
    d, idx = cKDTree(nodes).query(nodes, k=min(knn + 1, len(nodes)))
    for a in range(len(nodes)):
        for b in idx[a, 1:]:
            edges.add((min(a, int(b)), max(a, int(b))))
    return sorted(edges)


class Net:
    def __init__(self, city, nodes, edges, n_peaks):
        self.nodes = np.array(nodes, float)
        self.edges = list(edges)
        self.ea = np.array([e[0] for e in edges]); self.eb = np.array([e[1] for e in edges])
        self.el = np.array([math.dist(self.nodes[a], self.nodes[b]) for a, b in edges])
        self.n_peaks = n_peaks
        X = np.array(city["people"], float)
        self.pop = X[:, 2]; self.total_pop = self.pop.sum()
        # coverage matrix edges x cells (bool)
        tree = cKDTree(X[:, :2])
        cov = np.zeros((len(edges), len(X)), dtype=bool)
        for ei, (a, b) in enumerate(edges):
            p, q = self.nodes[a], self.nodes[b]
            m = max(2, int(self.el[ei] / 0.25) + 1)
            samples = p + (q - p) * np.linspace(0, 1, m)[:, None]
            cand = set()
            for s in samples:
                cand.update(tree.query_ball_point(s, 1.05))
            if cand:
                cand = np.array(sorted(cand))
                v = q - p; vv = float(v @ v)
                t = np.clip(((X[cand, :2] - p) @ v) / vv, 0, 1) if vv > 0 else np.zeros(len(cand))
                proj = p + t[:, None] * v
                d = np.hypot(*(X[cand, :2] - proj).T)
                cov[ei, cand[d <= 1.0]] = True
        self.cov = cov
        self.cov_sparse = csr_matrix(cov.astype(np.float64))
        P = self.nodes[:n_peaks]
        self.peak_dist = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        iu = np.triu_indices(n_peaks, 1)
        self.iu = iu
        self.peak_straight = self.peak_dist[iu]

    def metrics(self, sel, cov_frac=None):
        sel = np.asarray(sel, bool).copy()
        # scorer only counts the component joining the peaks; drop loose bits
        adj = [[] for _ in range(len(self.nodes))]
        for ei in np.where(sel)[0]:
            adj[self.ea[ei]].append(self.eb[ei]); adj[self.eb[ei]].append(self.ea[ei])
        core = {0}; stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in core:
                    core.add(v); stack.append(v)
        if any(p not in core for p in range(self.n_peaks)):
            length = float(self.el[sel].sum())
            return dict(length=length, cov=0.0, detour=9.9, cutoff=1.0, bridge_km=length, connected=False)
        core_arr = np.zeros(len(self.nodes), bool); core_arr[list(core)] = True
        sel = sel & core_arr[self.ea]
        length = float(self.el[sel].sum())
        if cov_frac is None:
            counts = np.asarray(self.cov_sparse[sel].sum(axis=0)).ravel() if sel.any() else np.zeros(len(self.pop))
            cov_frac = float(self.pop[counts > 0].sum() / self.total_pop)
        ea = self.ea; eb = self.eb
        rows = np.r_[ea[sel], eb[sel]]; cols = np.r_[eb[sel], ea[sel]]
        G = csr_matrix((np.r_[self.el[sel], self.el[sel]], (rows, cols)),
                       shape=(len(self.nodes), len(self.nodes)))
        D = dijkstra(G, indices=list(range(self.n_peaks)))
        sub = D[:, :self.n_peaks][self.iu]
        if not np.isfinite(sub).all():
            return dict(length=length, cov=cov_frac, detour=9.9, cutoff=1.0, bridge_km=length, connected=False)
        detour = float(np.mean(sub / self.peak_straight))
        bridge_km = self.bridge_peak_km(sel, ea, eb)
        return dict(length=length, cov=cov_frac, detour=detour,
                    cutoff=bridge_km / length if length else 1.0, bridge_km=bridge_km, connected=True)

    def bridge_peak_km(self, sel, ea, eb):
        n = len(self.nodes)
        adj = [[] for _ in range(n)]
        for ei in np.where(sel)[0]:
            a, b = int(ea[ei]), int(eb[ei])
            adj[a].append((b, int(ei))); adj[b].append((a, int(ei)))
        disc = [-1] * n; low = [0] * n; parent_edge = [-1] * n
        subtree_peaks = [0] * n; bridges = []
        timer = [0]
        import sys
        sys.setrecursionlimit(100000)
        def dfs(u):
            disc[u] = low[u] = timer[0]; timer[0] += 1
            subtree_peaks[u] = 1 if u < self.n_peaks else 0
            for v, ei in adj[u]:
                if ei == parent_edge[u]:
                    continue
                if disc[v] == -1:
                    parent_edge[v] = ei
                    dfs(v)
                    subtree_peaks[u] += subtree_peaks[v]
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.append((ei, subtree_peaks[v]))
                else:
                    low[u] = min(low[u], disc[v])
        for u in range(n):
            if disc[u] == -1 and adj[u]:
                dfs(u)
        total = self.n_peaks
        return float(sum(self.el[ei] for ei, below in bridges if 0 < below < total))

    def to_network(self, sel):
        used = sorted({int(x) for ei in np.where(sel)[0] for x in self.edges[ei]} | set(range(self.n_peaks)))
        remap = {old: i for i, old in enumerate(used)}
        return {"nodes": [list(map(float, self.nodes[i])) for i in used],
                "links": [[remap[self.edges[ei][0]], remap[self.edges[ei][1]]] for ei in np.where(sel)[0]],
                "peaks": [remap[i] for i in range(self.n_peaks)]}


def initial_mst(net):
    n = net.n_peaks
    P = net.nodes[:n]
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    mst = minimum_spanning_tree(D).tocoo()
    # ensure MST edges exist in candidate list, append if missing handled by caller
    return [(int(a), int(b)) for a, b in zip(mst.row, mst.col)]


def build_net(city, n_extra=90, dmin=2.2, knn=8, radius=1.5):
    nodes = pick_centers(city["people"], city["peaks"], n_extra, dmin, radius)
    edges = candidate_edges(nodes, knn)
    from scipy.sparse.csgraph import minimum_spanning_tree
    P = nodes[:len(city["peaks"])]
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    mst = minimum_spanning_tree(D).tocoo()
    mst_pairs = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(mst.row, mst.col)]
    have = set(edges)
    for e in mst_pairs:
        if e not in have:
            edges.append(e)
    net = Net(city, nodes, edges, len(city["peaks"]))
    net.cov_sparse = csr_matrix(net.cov.astype(np.float64))
    sel = np.zeros(len(edges), bool)
    pos = {e: i for i, e in enumerate(edges)}
    for e in mst_pairs:
        sel[pos[e]] = True
    return net, sel


def bridges_and_parents(net, sel):
    """Return set of bridge edge indices, parent/depth in bridge-block tree, block id per node."""
    n = len(net.nodes)
    adj = [[] for _ in range(n)]
    for ei in np.where(sel)[0]:
        a, b = int(net.ea[ei]), int(net.eb[ei])
        adj[a].append((b, int(ei))); adj[b].append((a, int(ei)))
    disc = [-1] * n; low = [0] * n; parent_edge = [-1] * n; bridges = set(); timer = [0]
    import sys
    sys.setrecursionlimit(100000)
    def dfs(u):
        disc[u] = low[u] = timer[0]; timer[0] += 1
        for v, ei in adj[u]:
            if ei == parent_edge[u]:
                continue
            if disc[v] == -1:
                parent_edge[v] = ei; dfs(v)
                low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    bridges.add(ei)
            else:
                low[u] = min(low[u], disc[v])
    for u in range(n):
        if disc[u] == -1 and adj[u]:
            dfs(u)
    # blocks: components without bridges
    block = [-1] * n; nb = 0
    for u in range(n):
        if block[u] == -1:
            stack = [u]; block[u] = nb
            while stack:
                x = stack.pop()
                for v, ei in adj[x]:
                    if ei not in bridges and block[v] == -1:
                        block[v] = nb; stack.append(v)
            nb += 1
    # bridge tree parents (root at block of peak 0)
    badj = [[] for _ in range(nb)]
    for ei in bridges:
        a, b = block[net.ea[ei]], block[net.eb[ei]]
        badj[a].append((b, ei)); badj[b].append((a, ei))
    parent = [-1] * nb; parent_ei = [-1] * nb; depth = [0] * nb
    root = block[0]; order = [root]; parent[root] = root
    for u in order:
        for v, ei in badj[u]:
            if parent[v] == -1:
                parent[v] = u; parent_ei[v] = ei; depth[v] = depth[u] + 1; order.append(v)
    # peak count in subtree
    sub = [0] * nb
    for p in range(net.n_peaks):
        sub[block[p]] += 1
    for u in reversed(order):
        if parent[u] != u:
            sub[parent[u]] += sub[u]
    bridge_km = sum(net.el[ei] for ei in bridges
                    if 0 < sub[block[net.ea[ei]] if parent[block[net.ea[ei]]] == block[net.eb[ei]] else block[net.eb[ei]]] < net.n_peaks)
    return bridges, block, parent, parent_ei, depth, sub, bridge_km, adj


def path_bridge_km(net, block, parent, parent_ei, depth, sub, u, v):
    """Bridge km separating peaks that adding edge u-v would cover."""
    a, b = block[u], block[v]; total = 0.0
    def lift(x, target_depth):
        nonlocal total
        while depth[x] > target_depth:
            ei = parent_ei[x]
            if 0 < sub[x] < net.n_peaks:
                total += net.el[ei]
            x = parent[x]
        return x
    a = lift(a, depth[b]); b = lift(b, depth[a])
    while a != b:
        for x in (a, b):
            ei = parent_ei[x]
            if 0 < sub[x] < net.n_peaks:
                total += net.el[ei]
        a = parent[a]; b = parent[b]
    return total


def greedy(net, sel, cov_target=0.84, det_target=1.28, cut_target=0.02,
           w_cov=2500.0, w_bridge=1.6, w_det=250.0, max_add=500, len_pow=1.0, banned=()):
    sel = sel.copy()
    covered = net.cov[sel].any(0)
    cur = net.metrics(sel)
    for step in range(max_add):
        if cur["cov"] >= cov_target and cur["detour"] <= det_target and cur["cutoff"] <= cut_target:
            break
        uncovered_pop = np.where(covered, 0.0, net.pop)
        cov_gain = (net.cov_sparse @ uncovered_pop) / net.total_pop
        bridges, block, parent, parent_ei, depth, sub, bridge_km, adj = bridges_and_parents(net, sel)
        core = set()
        stack = [0]; core.add(0)
        while stack:
            u = stack.pop()
            for v, _ in adj[u]:
                if v not in core:
                    core.add(v); stack.append(v)
        comp = [-1] * len(net.nodes); comp_peaks = []
        for s in range(len(net.nodes)):
            if comp[s] == -1:
                cid = len(comp_peaks); stack = [s]; comp[s] = cid; cnt = 0
                while stack:
                    u = stack.pop(); cnt += 1 if u < net.n_peaks else 0
                    for v, _ in adj[u]:
                        if comp[v] == -1:
                            comp[v] = cid; stack.append(v)
                comp_peaks.append(cnt)
        # distances from peaks to all nodes
        G = coo_matrix((net.el[sel], (net.ea[sel], net.eb[sel])), shape=(len(net.nodes), len(net.nodes)))
        D = dijkstra(G + G.T, indices=list(range(net.n_peaks)))  # peaks x nodes
        Dpp = D[:, :net.n_peaks]
        cand = np.where(~sel)[0]
        if banned:
            cand = np.array([e for e in cand if e not in banned], dtype=int)
        if len(cand) == 0:
            break
        in_core = np.zeros(len(net.nodes), bool); in_core[list(core)] = True
        u_all, v_all = net.ea[cand], net.eb[cand]
        keep = in_core[u_all] | in_core[v_all]
        cand, u_all, v_all = cand[keep], u_all[keep], v_all[keep]
        if len(cand) == 0:
            break
        benefit = w_cov * np.clip(np.minimum(cov_gain[cand], cov_target - cur["cov"]), 0, None)
        cross = in_core[u_all] != in_core[v_all]
        if cross.any():
            other = np.where(in_core[u_all], v_all, u_all)
            comp_arr = np.array(comp); comp_peaks_arr = np.array(comp_peaks, float)
            benefit = benefit + np.where(cross, 400.0 * comp_peaks_arr[comp_arr[other]], 0.0)
        both = in_core[u_all] & in_core[v_all]
        if both.any():
            idx = np.where(both)[0]
            # bridge km covered: prefix sums on bridge-block tree + LCA by lifting
            nb = len(parent)
            contrib = np.zeros(nb)
            for x in range(nb):
                if parent[x] != x and parent_ei[x] >= 0 and 0 < sub[x] < net.n_peaks:
                    contrib[x] = net.el[parent_ei[x]]
            pref = np.zeros(nb); order = sorted(range(nb), key=lambda x: depth[x])
            for x in order:
                if parent[x] != x:
                    pref[x] = pref[parent[x]] + contrib[x]
            block_arr = np.array(block); parent_arr = np.array(parent); depth_arr = np.array(depth)
            a = block_arr[u_all[idx]].copy(); b = block_arr[v_all[idx]].copy()
            aa, bb = a.copy(), b.copy()
            # lift deeper to same depth (vectorised loops over depth levels)
            for _ in range(int(depth_arr.max()) + 1):
                da, db = depth_arr[aa], depth_arr[bb]
                if (da == db).all():
                    break
                aa = np.where(da > db, parent_arr[aa], aa)
                bb = np.where(db > da, parent_arr[bb], bb)
            for _ in range(int(depth_arr.max()) + 1):
                diff = aa != bb
                if not diff.any():
                    break
                aa = np.where(diff, parent_arr[aa], aa)
                bb = np.where(diff, parent_arr[bb], bb)
            covered_bridge = pref[a] + pref[b] - 2 * pref[aa]
            benefit[idx] += w_bridge * covered_bridge
            # detour after adding each edge, vectorised in chunks
            Du = D[:, u_all[idx]].T; Dv = D[:, v_all[idx]].T; w = net.el[cand[idx]]
            new_det = np.empty(len(idx))
            for s in range(0, len(idx), 256):
                e = min(len(idx), s + 256)
                alt = np.minimum(Du[s:e, :, None] + w[s:e, None, None] + Dv[s:e, None, :],
                                 Dv[s:e, :, None] + w[s:e, None, None] + Du[s:e, None, :])
                best_d = np.minimum(Dpp[None, :, :], alt)
                new_det[s:e] = np.mean(best_d[:, net.iu[0], net.iu[1]] / net.peak_straight[None, :], axis=1)
            benefit[idx] += w_det * np.clip(cur["detour"] - new_det, 0, None)
        scores = benefit / net.el[cand] ** len_pow
        j = int(np.argmax(scores))
        if scores[j] <= 0:
            break
        ei = int(cand[j]); sel[ei] = True
        covered |= net.cov[ei]
        cur = net.metrics(sel, cov_frac=float(net.pop[covered].sum() / net.total_pop))
    return sel, cur


def prune(net, sel, cov_target=0.84, det_target=1.28, cut_target=0.02):
    sel = sel.copy(); cur = net.metrics(sel)
    for _pass in range(4):
        improved = False
        bridges, block, parent, parent_ei, depth, sub, bridge_km, adj = bridges_and_parents(net, sel)
        counts = np.asarray(net.cov_sparse[sel].sum(axis=0)).ravel()
        only_pop = net.cov_sparse @ np.where(counts == 1, net.pop, 0.0)
        for ei in np.argsort(-net.el * sel):
            if not sel[ei]:
                continue
            if ei in bridges:
                # removing a bridge that separates peaks disconnects them;
                # a branch bridge can go only if its coverage is not needed
                child = block[net.ea[ei]] if parent[block[net.ea[ei]]] == block[net.eb[ei]] else block[net.eb[ei]]
                if 0 < sub[child] < net.n_peaks:
                    continue
            if cur["cov"] - only_pop[ei] / net.total_pop < cov_target - 1e-12:
                continue
            trial = sel.copy(); trial[ei] = False
            m = net.metrics(trial)
            if m["connected"] and m["cov"] >= cov_target and m["detour"] <= det_target and m["cutoff"] <= cut_target:
                sel, cur, improved = trial, m, True
                counts = np.asarray(net.cov_sparse[sel].sum(axis=0)).ravel()
                only_pop = net.cov_sparse @ np.where(counts == 1, net.pop, 0.0)
        if not improved:
            break
    return sel, cur


def feasible(m, cov, det, cut):
    return m["connected"] and m["cov"] >= cov and m["detour"] <= det and m["cutoff"] <= cut


def lns(net, sel, cov, det, cut, rounds=60, seed=1, w_cov=4000, w_bridge=1.0, w_det=150):
    rng = np.random.default_rng(seed)
    best_sel, best_m = sel.copy(), net.metrics(sel)
    if not feasible(best_m, cov, det, cut):
        return best_sel, best_m
    for r in range(rounds):
        trial = best_sel.copy()
        chosen = np.where(trial)[0]
        mode = r % 6
        if mode == 0:
            k = 1
            drop = rng.choice(chosen, size=k, replace=False)
        elif mode in (1, 3, 4):
            frac = {1: 0.04, 3: 0.10, 4: 0.20}[mode]
            k = max(2, int(frac * len(chosen)))
            drop = rng.choice(chosen, size=k, replace=False)
        elif mode == 5:
            mid = (net.nodes[net.ea[chosen]] + net.nodes[net.eb[chosen]]) / 2
            c = mid[rng.integers(len(mid))]
            d = np.hypot(*(mid - c).T)
            drop = chosen[d <= rng.uniform(3.0, 7.0)]
            if len(drop) == 0:
                continue
        else:
            # drop edges around a random used node
            nodes_used = sorted({int(net.ea[e]) for e in chosen} | {int(net.eb[e]) for e in chosen})
            u = nodes_used[rng.integers(len(nodes_used))]
            drop = [e for e in chosen if net.ea[e] == u or net.eb[e] == u]
            if not drop:
                continue
        trial[drop] = False
        # repair, but forbid immediately re-adding dropped edges in first pass by
        # temporarily marking them selected in a mask copy is complex; instead
        # repair freely and rely on prune to find a different local optimum.
        wc, wb, wd = [(4000, 1.0, 150), (8000, 0.5, 75), (2500, 1.6, 250), (6000, 2.0, 300)][r % 4]
        trial, m = greedy(net, trial, cov_target=cov, det_target=det, cut_target=cut,
                                  w_cov=wc, w_bridge=wb, w_det=wd, banned=set(int(x) for x in drop))
        if not feasible(m, cov, det, cut):
            continue
        trial, m = prune(net, trial, cov_target=cov, det_target=det, cut_target=cut)
        if feasible(m, cov, det, cut) and m["length"] < best_m["length"] - 1e-9:
            best_sel, best_m = trial, m
    return best_sel, best_m


def edge_cov_row(net, city_people, a, b, nodes):
    X = city_people
    p, q = nodes[a], nodes[b]
    tree = cKDTree(X[:, :2])
    length = np.hypot(*(q - p))
    m = max(2, int(length / 0.25) + 1)
    samples = p + (q - p) * np.linspace(0, 1, m)[:, None]
    cand = set()
    for s in samples:
        cand.update(tree.query_ball_point(s, 1.05))
    row = np.zeros(len(X), bool)
    if cand:
        cand = np.array(sorted(cand))
        v = q - p; vv = float(v @ v)
        t = np.clip(((X[cand, :2] - p) @ v) / vv, 0, 1) if vv > 0 else np.zeros(len(cand))
        proj = p + t[:, None] * v
        d = np.hypot(*(X[cand, :2] - proj).T)
        row[cand[d <= 1.0]] = True
    return row


def penalty(m, cov, det, cut):
    return (m["length"] + 4000 * max(0.0, cov - m["cov"]) + 400 * max(0.0, m["detour"] - det)
            + 3.0 * max(0.0, m["bridge_km"] - cut * m["length"])
            + (0 if m["connected"] else 10000))


def relocate(net, sel, city, cov, det, cut, passes=2):
    X = np.array(city["people"], float)
    tree = cKDTree(X[:, :2])
    best_m = net.metrics(sel)
    best_pen = penalty(best_m, cov, det, cut)
    for _ in range(passes):
        improved = False
        used = sorted({int(net.ea[e]) for e in np.where(sel)[0]} | {int(net.eb[e]) for e in np.where(sel)[0]})
        for u in used:
            if u < net.n_peaks:
                continue
            incident = [int(e) for e in np.where(sel)[0] if net.ea[e] == u or net.eb[e] == u]
            if not incident:
                continue
            nbrs = [int(net.eb[e]) if net.ea[e] == u else int(net.ea[e]) for e in incident]
            cands = [net.nodes[nbrs].mean(0)]
            idx = tree.query_ball_point(net.nodes[u], 2.0)
            if idx:
                w = X[idx, 2]
                cands.append((X[idx, :2] * w[:, None]).sum(0) / w.sum())
            for dx, dy in [(0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4), (0.3, 0.3), (-0.3, -0.3), (0.3, -0.3), (-0.3, 0.3)]:
                cands.append(net.nodes[u] + np.array([dx, dy]))
            base_counts = np.asarray(net.cov_sparse[sel].sum(axis=0)).ravel()
            for cand in cands:
                if np.hypot(*(cand - net.nodes[u])) < 0.05 or abs(cand[0]) > 30 or abs(cand[1]) > 30:
                    continue
                trial = copy.copy(net)
                trial.nodes = net.nodes.copy(); trial.nodes[u] = cand
                trial.el = net.el.copy()
                counts = base_counts.copy()
                for e in incident:
                    counts -= net.cov[e]
                    a, b = int(net.ea[e]), int(net.eb[e])
                    trial.el[e] = np.hypot(*(trial.nodes[a] - trial.nodes[b]))
                    counts += edge_cov_row(net, X, a, b, trial.nodes)
                cov_frac = float(net.pop[counts > 0].sum() / net.total_pop)
                m = trial.metrics(sel, cov_frac=cov_frac)
                pen = penalty(m, cov, det, cut)
                if pen < best_pen - 0.05:
                    # commit: update net geometry and coverage rows
                    net.nodes[u] = cand
                    for e in incident:
                        a, b = int(net.ea[e]), int(net.eb[e])
                        net.el[e] = np.hypot(*(net.nodes[a] - net.nodes[b]))
                        net.cov[e] = edge_cov_row(net, X, a, b, net.nodes)
                    from scipy.sparse import csr_matrix
                    net.cov_sparse = csr_matrix(net.cov.astype(np.float64))
                    best_m, best_pen, improved = net.metrics(sel), pen, True
                    base_counts = np.asarray(net.cov_sparse[sel].sum(axis=0)).ravel()
        if not improved:
            break
    return sel, net.metrics(sel)


def predict_targets(city):
    """Estimate the real railway's measures from population shape alone.

    Features: total population, radius holding 80% of people, median peak
    distance from the centre, median population within 1 km of a peak, and
    the minimum spanning tree length over the peaks. Coefficients were
    fitted on the five practice cities; targets add a safety margin of
    roughly one and a half leave-one-out standard errors.
    """
    X = np.array(city["people"], float)
    P = np.array(city["peaks"], float)
    pop = float(X[:, 2].sum())
    r = np.hypot(X[:, 0], X[:, 1])
    order = np.argsort(r, kind="stable")
    pop_r80 = float(r[order][np.searchsorted(np.cumsum(X[order, 2]), 0.8 * pop)])
    peak_r_med = float(np.median(np.hypot(P[:, 0], P[:, 1])))
    tree = cKDTree(X[:, :2])
    peak_dens_med = float(np.median([X[idx, 2].sum() for idx in tree.query_ball_point(P, 1.0)]))
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    mst = float(minimum_spanning_tree(D).sum())
    log_pop = math.log(max(pop, 1.0))
    log_dens = math.log(max(peak_dens_med, 1.0))
    pred_cov = -0.3454 - 0.02967 * pop_r80 + 0.01860 * peak_r_med + 0.13555 * log_dens
    pred_det = 0.9124 + 0.15920 * log_pop - 0.01424 * peak_r_med - 0.17260 * log_dens
    pred_cut = 0.1160 - 0.02293 * peak_r_med - 0.06953 * log_dens + 0.004720 * mst
    cov = min(0.86, max(0.54, pred_cov + 0.07))
    det = min(1.60, max(1.29, pred_det - 0.085))
    cut = min(0.36, max(0.012, pred_cut - 0.065))
    return cov, det, cut


def solve(city):
    cov, det, cut = predict_targets(city)
    configs = [
        dict(n_extra=220, dmin=1.3, knn=12, radius=1.5, w_cov=4000, w_bridge=1.0, w_det=150, len_pow=1.0),
        dict(n_extra=300, dmin=1.1, knn=12, radius=1.2, w_cov=8000, w_bridge=0.5, w_det=75, len_pow=1.0),
        dict(n_extra=160, dmin=1.6, knn=10, radius=2.0, w_cov=2500, w_bridge=1.6, w_det=250, len_pow=0.85),
    ]
    best = None
    for cfg in configs:
        net, sel = build_net(city, n_extra=cfg["n_extra"], dmin=cfg["dmin"],
                             knn=cfg["knn"], radius=cfg["radius"])
        sel, m = greedy(net, sel, cov_target=cov, det_target=det, cut_target=cut,
                        w_cov=cfg["w_cov"], w_bridge=cfg["w_bridge"], w_det=cfg["w_det"],
                        len_pow=cfg["len_pow"], max_add=800)
        if feasible(m, cov, det, cut):
            sel, m = prune(net, sel, cov_target=cov, det_target=det, cut_target=cut)
        if feasible(m, cov, det, cut) and (best is None or m["length"] < best[2]["length"]):
            best = (net, sel, m)
    if best is None:
        # Fallback: stricter targets on the first configuration.
        cfg = configs[0]
        net, sel = build_net(city, n_extra=cfg["n_extra"], dmin=cfg["dmin"],
                             knn=cfg["knn"], radius=cfg["radius"])
        sel, m = greedy(net, sel, cov_target=min(0.9, cov + 0.03), det_target=max(1.2, det - 0.04),
                        cut_target=cut * 0.7, w_cov=4000, w_bridge=1.0, w_det=150, max_add=1000)
        best = (net, sel, m)
    net, sel, m = best
    if not feasible(m, cov, det, cut):
        return net.to_network(sel)
    rounds = 420 if len(net.edges) < 2400 else 300
    sel, m = lns(net, sel, cov, det, cut, rounds=rounds, seed=7)
    for passes in (2, 1):
        sel, m = relocate(net, sel, city, cov, det, cut, passes=passes)
        sel, m = greedy(net, sel, cov_target=cov, det_target=det, cut_target=cut,
                        w_cov=4000, w_bridge=1.0, w_det=150, max_add=200)
        if feasible(m, cov, det, cut):
            sel, m = prune(net, sel, cov_target=cov, det_target=det, cut_target=cut)
    return net.to_network(sel)


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    json.dump(solve(city), open(sys.argv[2], "w"))
