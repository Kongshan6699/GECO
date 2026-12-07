"""Module 3: evidence-guided graph discovery.

The input X must be the standardized matrix produced by Module 1. The module
builds a goal-weighted geometry, constructs a signed evidence matrix, edits the
mutual-nearest-neighbor graph, compares scales, and absorbs tiny cohorts. It
returns cohort labels, the selected neighborhood size, and the evidence used."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors


def _geometric_weights(values):
    """Normalize absolute weights by their geometric mean; zero weights stay zero."""
    values = np.abs(np.asarray(values, dtype=float))
    if not np.isfinite(values).all():
        raise ValueError('weights must be finite')
    positive = values > 0
    count = positive.sum(axis=-1, keepdims=True)
    logs = np.zeros_like(values)
    np.log(values, out=logs, where=positive)
    mean_log = logs.sum(axis=-1, keepdims=True) / np.maximum(count, 1)
    return np.where(positive, values / np.exp(mean_log), 0.0)


def components(n, edges):
    e = np.asarray(sorted(edges), dtype=np.int32).reshape(-1, 2)
    if len(e) == 0:
        return np.arange(n)
    u, v = e.T
    A = coo_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    return connected_components(A, directed=False)[1]


def graph(Z, k):
    ix = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)
    nb = [set([int(j) for j in row if j != i][:k]) for i, row in enumerate(ix)]
    original = {(min(i, j), max(i, j)) for i in range(len(Z)) for j in nb[i] if i in nb[j]}
    candidates = {(min(i, j), max(i, j)) for i in range(len(Z)) for j in nb[i] if i != j}
    return (original, candidates)


def optimize(n, geo, C, k, threshold, seed=0, rounds=20):
    score = {e: float(C[e[0], e[1]] - threshold) for e in geo}
    for i in range(n):
        js = np.argpartition(C[i], min(k, n - 1))[:min(k, n - 1)]
        for j0 in js:
            j = int(j0)
            if i != j and C[i, j] < threshold:
                score[min(i, j), max(i, j)] = float(C[i, j] - threshold)
    pairs = sorted(score)
    uv = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
    w = np.array([score[e] for e in pairs])
    adj = [[] for _ in range(n)]
    positive = [set() for _ in range(n)]
    for (i, j), v in zip(pairs, w):
        adj[i].append((j, v))
        adj[j].append((i, v))
        if v > 0:
            positive[i].add(j)
            positive[j].add(i)
    neighbors = [np.array([v for v, s in a], int) for a in adj]
    weights = [np.array([s for v, s in a], float) for a in adj]
    labels = np.arange(n)
    rng = np.random.default_rng(seed)
    trace = []

    def energy(l):
        return float(w[l[uv[:, 0]] == l[uv[:, 1]]].sum())
    trace.append(energy(labels))
    for sweep in range(rounds):
        changed = 0
        nextlabel = int(labels.max()) + 1
        for i in rng.permutation(n):
            nb = neighbors[i]
            if len(nb) == 0:
                continue
            sums = np.bincount(labels[nb], weights=weights[i], minlength=nextlabel)
            cur = int(labels[i])
            current = float(sums[cur])
            options = sorted({int(labels[j]) for j in positive[i]} | {cur})
            best = cur
            gain = current
            for g in options:
                if sums[g] > gain + 1e-12:
                    best = g
                    gain = float(sums[g])
            if 0 > gain + 1e-12:
                best = nextlabel
                nextlabel += 1
            if best != cur:
                labels[i] = best
                changed += 1
        _, labels = np.unique(labels, return_inverse=True)
        totals = {}
        has_positive = set()
        for (i, j), s in zip(pairs, w):
            a, b = (int(labels[i]), int(labels[j]))
            if a == b:
                continue
            e = (min(a, b), max(a, b))
            totals[e] = totals.get(e, 0.0) + s
            if s > 0:
                has_positive.add(e)
        used = set()
        mapping = np.arange(int(labels.max()) + 1)
        for (a, b), s in sorted(totals.items(), key=lambda t: (-t[1], t[0])):
            if s > 1e-12 and (a, b) in has_positive and (a not in used) and (b not in used):
                mapping[b] = a
                used.update([a, b])
                changed += 1
        labels = mapping[labels]
        _, labels = np.unique(labels, return_inverse=True)
        now = energy(labels)
        if now < trace[-1] - 1e-08:
            raise AssertionError('objective decreased')
        trace.append(now)
        if changed == 0:
            break
    return (labels, trace, uv, w)


def edit(Z, k, evidence, optimization_seed):
    n = len(Z)
    original, geo = graph(Z, k)
    old = {e for e in original if e[0] != e[1]}
    E = evidence
    partition, trace, uv, ww = optimize(n, geo, E, k, 0.0, seed=optimization_seed)
    retained = {e for e in old if partition[e[0]] == partition[e[1]]}
    added = {e for e in geo - old if partition[e[0]] == partition[e[1]] and E[e[0], e[1]] > 0.0}
    final = retained | added
    labels = components(n, final)
    final_objective = float(ww[labels[uv[:, 0]] == labels[uv[:, 1]]].sum())
    assert final_objective >= trace[-1] - 1e-08
    return {
        'original': original,
        'new': final,
        'final_objective': final_objective,
        'evidence_pairs': uv,
    }


def _contrast_shrink(Z, C):
    n = len(C)
    means = C.mean(axis=1, keepdims=True)
    grand = float(means.mean())
    delta = means - grand
    allowed = np.ones((n, n), bool)
    np.fill_diagonal(allowed, False)
    for k in range(4, 21):
        if k >= n:
            continue
        _, pairs = graph(Z, k)
        if pairs:
            uv = np.asarray(sorted(pairs), int)
            allowed[uv[:, 0], uv[:, 1]] = False
            allowed[uv[:, 1], uv[:, 0]] = False
    counts = allowed.sum(axis=1)
    offmean = float((C.sum() - np.trace(C)) / (n * (n - 1)))
    nonlocal_mean = np.divide(np.where(allowed, C, np.float32(0)).sum(axis=1), counts, out=np.full(n, offmean), where=counts > 0)
    local_mask = ~allowed
    np.fill_diagonal(local_mask, False)
    local_counts = local_mask.sum(axis=1)
    local_mean = np.divide(np.where(local_mask, C, np.float32(0)).sum(axis=1), local_counts, out=np.full(n, offmean), where=local_counts > 0)
    alpha = np.clip((1 - local_mean) / np.maximum(1 - nonlocal_mean, 1e-12), 0, 1)
    shift = alpha * delta.ravel()
    shift -= shift.mean()
    return C - grand - shift[:, None] - shift[None, :]


def reduce_additions(n, original, final, C):
    kept = original & final
    add = final - original
    parent = np.arange(n)
    size = np.ones(n, int)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = (root(i), root(j))
        if a == b:
            return False
        if size[a] < size[b]:
            a, b = (b, a)
        parent[b] = a
        size[a] += size[b]
        return True
    for i, j in kept:
        union(i, j)
    chosen = set()
    for i, j in sorted(add, key=lambda e: (-float(C[e[0], e[1]]), e)):
        if union(i, j):
            chosen.add((i, j))
    return kept | chosen


def target_evidence(X, Z, signs=None):
    """Build target-side evidence for the decision stage."""
    s = np.ones(Z.shape[1]) if signs is None else np.asarray(signs, float)
    if s.shape != (Z.shape[1],) or not np.isfinite(s).all():
        raise ValueError('signs must be d finite entries')
    u = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    C = u @ u.T
    E0 = _contrast_shrink(Z, C)
    return E0.astype(np.float32)


@dataclass
class TNNFitResult:
    labels: np.ndarray
    selected_k: int
    n_clusters: int
    sizes: list
    diagnostics: dict
    k_grid: list


def _defragment(lab, E):
    n = len(lab)
    m = max(8, int(0.01 * n))
    lab = lab.copy()
    E = np.asarray(E, float)
    while True:
        previous = lab.copy()
        cnt = np.bincount(lab)
        small = [c for c in range(len(cnt)) if 0 < cnt[c] < m]
        if not small:
            break
        big = [c for c in range(len(cnt)) if cnt[c] >= m]
        if not big:
            big = [c for c in range(len(cnt)) if cnt[c] > 0 and c not in small] or list(range(len(cnt)))
        for c in small:
            idx = np.flatnonzero(lab == c)
            if len(idx) == 0:
                continue
            best = max(big, key=lambda d: float(E[np.ix_(idx, lab == d)].mean()) if (lab == d).any() else -np.inf)
            lab[idx] = best
        if np.array_equal(lab, previous):
            break
    _, lab = np.unique(lab, return_inverse=True)
    return lab


SEEDS = (0, 1, 2)
K_GRID_PR = list(range(4, 21))


def pol_from_ccs(E, lab, old):
    """Compute the polarization score from within- and between-cohort evidence."""
    if not old:
        return 0.0
    uvo = np.asarray(sorted(old), np.int64)
    ww = np.asarray(E[uvo[:, 0], uvo[:, 1]], float)
    m_ = lab[uvo[:, 0]] == lab[uvo[:, 1]]
    w_in = float(ww[m_].sum() / m_.sum()) if m_.any() else 0.0
    w_out = float(ww[~m_].sum() / (~m_).sum()) if (~m_).any() else 0.0
    return (w_in - w_out) / (abs(w_in) + abs(w_out) + 1e-12)


def _views_and_evidence(Z, S5, sgn, Zw):
    """Prepare weighted views and signed evidence for graph discovery."""
    E_main = target_evidence(Z, Zw, sgn)
    W = np.abs(S5)
    views = [E_main]
    return E_main, W, views


def _repair_tail(X, Zw, views, old, final, k, W, cat, sgn):
    """Apply the small-cohort absorption stage."""
    return _defragment(components(len(X), final), views[0])


def _solve_production_edits(X, Zw, views, W, cat, sgn, make_edit):
    """Run the scale sweep and select the best candidate partition."""
    n = len(X)
    evidence = views[0]
    candidates = []
    evidence_ids_by_scale = []
    for k in K_GRID_PR:
        if k >= n:
            continue
        best_edit = max(
            (make_edit(k, seed) for seed in SEEDS),
            key=lambda result: result['final_objective'],
        )
        old = {edge for edge in best_edit['original'] if edge[0] != edge[1]}
        final = reduce_additions(n, old, best_edit['new'], evidence)
        labels = components(n, final)
        pol = pol_from_ccs(evidence, labels, old) if np.unique(labels).size > 1 else -np.inf
        candidates.append((pol, k, old, final, labels))


        pairs = best_edit['evidence_pairs']
        evidence_ids_by_scale.append(pairs[:, 0].astype(np.int64) * n + pairs[:, 1])

    pair_ids, recurrence = np.unique(
        np.concatenate(evidence_ids_by_scale), return_counts=True,
    )
    left, right = pair_ids // n, pair_ids % n
    weights = evidence[left, right].astype(float) * recurrence
    positive = np.maximum(weights, 0.0)
    negative = -np.minimum(weights, 0.0)
    positive_total, negative_total = positive.sum(), negative.sum()

    p_choice = max(candidates, key=lambda candidate: candidate[0])
    scale_scores = {}
    for pol, k, _, _, labels in candidates:
        if not np.isfinite(pol) or positive_total == 0 or negative_total == 0:
            continue
        same = labels[left] == labels[right]
        positive_agreement = positive[same].sum() / positive_total
        negative_agreement = negative[~same].sum() / negative_total
        scale_scores[k] = float((positive_agreement + negative_agreement) / 2)

    chosen = max(
        candidates,
        key=lambda candidate: (scale_scores.get(candidate[1], -np.inf), candidate[0]),
    ) if scale_scores else p_choice
    _, k, old, final, _ = chosen
    labels = _repair_tail(X, Zw, views, old, final, k, W, cat, sgn)
    diagnostics = {
        'original_pol_choice_k': int(p_choice[1]),
        'shared_evidence_score_by_k': scale_scores,
    }
    return labels, k, diagnostics


class GoalGuidedTNNEngine:
    """Fit the goal-conditioned graph-discovery procedure."""

    def __init__(self):
        self.result_ = None

    def fit(self, X, five_scores, categorical_score_mask, signs=None, *, feature_types=None):
        X = np.asarray(X, float)
        if X.ndim != 2 or len(X) < 5 or X.shape[1] == 0 or not np.isfinite(X).all():
            raise ValueError('X must be a finite feature matrix with at least five samples')
        d = X.shape[1]
        S5 = np.asarray(five_scores, float)
        if S5.ndim != 2 or S5.shape[1] != d or len(S5) < 2 or not np.isfinite(S5).all():
            raise ValueError('five_scores must be a finite (R>=2) by d matrix')
        sgn = np.sign(np.median(S5, axis=0)) if signs is None else np.asarray(signs, float)
        if sgn.shape != (d,) or not np.isfinite(sgn).all():
            raise ValueError('signs must have one finite entry per feature')
        cat = np.asarray(categorical_score_mask, bool).ravel()
        if cat.shape != (d,):
            raise ValueError('categorical_score_mask must have one entry per feature')

        if feature_types is None:
            non_numeric = cat.copy()
        else:
            kinds = [_feature_kind(kind) for kind in feature_types]
            if len(kinds) != d:
                raise ValueError('feature_types must contain one type per encoded feature')
            non_numeric = np.array([kind != 'numeric' for kind in kinds], bool)
            cat = np.array([kind == 'categorical' for kind in kinds], bool)
        direction = np.where(non_numeric, 1.0, np.sign(sgn))
        Z = X.copy()

        strengths = np.median(np.abs(S5), axis=0)
        strengths = np.where(direction == 0, 0.0, strengths)
        if not np.any(strengths > 0):
            raise ValueError('all median absolute weights are zero; goal weighting is undefined')
        wmed = _geometric_weights(strengths)
        Zw = Z * (direction * np.sqrt(wmed))
        E_main, W, views = _views_and_evidence(Z, S5, direction, Zw)

        def make_edit(k, seed):
            return edit(Zw, k, E_main, seed)

        labels, k, scale_diagnostics = _solve_production_edits(X, Zw, views, W, cat, direction, make_edit)

        _, labels = np.unique(labels, return_inverse=True)
        sizes = np.bincount(labels).tolist()
        diag = {
            "chosen": "P",
            "signed_goal": bool((direction < 0).any()),
            "non_numeric_score_mask": non_numeric.tolist(),
            "effective_directions": direction.tolist(),
            **scale_diagnostics,
        }
        self.result_ = TNNFitResult(
            labels=labels,
            selected_k=int(k),
            n_clusters=int(len(sizes)),
            sizes=sizes,
            diagnostics=diag,
            k_grid=[candidate_k for candidate_k in K_GRID_PR if candidate_k < len(X)],
        )
        return self.result_

    def fit_predict(self, X, five_scores, categorical_score_mask, signs=None, *, feature_types=None):
        return self.fit(X, five_scores, categorical_score_mask, signs, feature_types=feature_types).labels


def _feature_kind(value):
    kind = str(value).strip().lower()
    if kind in {'numeric', 'numerical', 'number', 'continuous'}:
        return 'numeric'
    if kind in {'categorical', 'category'}:
        return 'categorical'
    if kind in {'text', 'string'}:
        return 'text'
    raise ValueError('unknown feature type: ' + repr(value))


def _encoded_types(feature_names, column_types):
    kinds = []
    for name in feature_names:
        source = name if name in column_types else name[:-6] if name.endswith('_score') else name
        if source not in column_types:
            raise ValueError('missing explicit feature type: ' + name)
        kinds.append(_feature_kind(column_types[source]))
    return kinds


def extract_inputs(X, feature_names, column_types, weight_package):
    names = list(feature_names)
    if len(names) != np.asarray(X).shape[1]:
        raise ValueError('M1 names must match encoded X columns')
    kinds = _encoded_types(names, column_types)
    records = weight_package.get('results')
    if records is None:
        groups = weight_package.get('weights', {})
        if len(groups) != 1:
            raise ValueError('provide a single goal weight package')
        records = next(iter(groups.values()))
    columns = []
    for name in names:
        source = name if name in records else name[:-6] if name.endswith('_score') else name
        if source not in records:
            raise ValueError('module2 feature scores missing: ' + name)
        columns.append(records[source]['round_scores'])
    raw = np.asarray(columns, float).T
    if raw.ndim != 2 or raw.shape[1] != len(names) or raw.shape[0] < 2:
        raise ValueError('>=2 real module2 rounds required')
    return raw, np.array([kind != 'numeric' for kind in kinds], bool)


def categorical_score_mask(module1_metadata, module2_metadata, dimension):
    """Return a boolean mask for categorical and text score columns."""
    kinds = module1_metadata.get('raw_column_types', module1_metadata.get('types', module1_metadata.get('column_types', {})))
    names = module2_metadata.get('encoded_feature_names', module2_metadata.get('names', module1_metadata.get('feature_names', module1_metadata.get('encoded_feature_names'))))
    if names is None or len(names) != dimension:
        raise ValueError('M1/M2 encoded feature names must match X')
    return np.array([kind != 'numeric' for kind in _encoded_types(names, kinds)], bool)


def fit_from_outputs(X, feature_names, column_types, weight_package, *, signs=None):
    """Fit the engine from cached Module 1 and Module 2 outputs."""
    scores, non_numeric = extract_inputs(X, feature_names, column_types, weight_package)
    return GoalGuidedTNNEngine().fit(
        X, scores, non_numeric, signs=signs,
        feature_types=_encoded_types(feature_names, column_types),
    )
