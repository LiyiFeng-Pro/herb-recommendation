from collections import Counter
import numpy as np
from .settings import ROOT

NEIGHBOR = dict(duplicate_power=1.0, power=4, idf=0.75, missing=2.0, extra=0.3, mass_power=0.7)
MAX_COUNT = 15
WEIGHT = 0.25


def indicators(keys, num_symptoms):
    matrix = np.zeros((len(keys), num_symptoms))
    for row, key in enumerate(keys):
        matrix[row, list(key)] = 1.0
    return matrix


class SymptomNeighbors:
    def __init__(self, features, train_labels, queries, num_symptoms, num_items):
        self.groups = {}
        for uid in sorted(train_labels):
            key = tuple(sorted(features[uid]))
            labels = tuple(sorted(train_labels[uid]))
            self.groups.setdefault(key, Counter())[labels] += 1
        self.num_items = num_items
        self.train = indicators(self.groups, num_symptoms)
        self.frequency = np.array([sum(group.values()) for group in self.groups.values()])
        self.idf = 1 + np.log((1 + self.frequency.sum()) / (1 + self.frequency @ self.train))
        self.query_ids = sorted(queries)
        query_keys = [tuple(sorted(queries[uid])) for uid in self.query_ids]
        query_rows = {key: row for row, key in enumerate(dict.fromkeys(query_keys))}
        self.queries = indicators(query_rows, num_symptoms)
        self.rows = [query_rows[key] for key in query_keys]
        train_rows = {key: row for row, key in enumerate(self.groups)}
        self.has_exact_query = np.array([key in train_rows for key in query_rows])
        self.exact_rows = np.array(
            [train_rows[key] for key in query_rows if key in train_rows], dtype=int
        )
        self.counts = {}
        self.kernels = {}

    def group_hits(self, dup_power):
        if dup_power not in self.counts:
            count = np.zeros((len(self.groups), self.num_items))
            mass = np.zeros(len(self.groups))
            for row, label_groups in enumerate(self.groups.values()):
                for labels, frequency in label_groups.items():
                    weight = frequency ** (1 - dup_power)
                    mass[row] += weight
                    # 在每条处方上，命中一味药对 F1@5 的增量。
                    count[row, list(labels)] += weight * 2 / (5 + len(labels))
            normalized_hits = count / mass[:, None]
            global_hits = count.sum(axis=0) / mass.sum()
            self.counts[dup_power] = (normalized_hits, global_hits, mass)
        return self.counts[dup_power]

    def kernel(self, idf, missing, extra):
        key = (idf, missing, extra)
        if key not in self.kernels:
            weights = self.idf**idf
            cross = (self.queries * weights) @ self.train.T
            query_only = np.maximum((self.queries @ weights)[:, None] - cross, 0)
            train_only = np.maximum((self.train @ weights)[None, :] - cross, 0)
            # Tversky 相似度允许分别惩罚查询缺失和邻居多出的症状。
            distance = cross + missing * query_only + extra * train_only
            self.kernels[key] = cross / distance
        return self.kernels[key]

    def score(self, config):
        group_hits, global_hits, mass = self.group_hits(config.get("duplicate_power", 0.0))
        similarity = self.kernel(
            config.get("idf", 0.0), config.get("missing", 1.0), config.get("extra", 1.0)
        )
        power = config.get("power", 4)
        mass_power = config.get("mass_power", 1.0)
        tau = config.get("exact_tau")
        weight = (similarity**power) * (mass**mass_power)[None, :]

        if tau is not None:
            # 对完全匹配症状，把非完全匹配邻居当作 tau 条先验处方。
            weight[self.has_exact_query, self.exact_rows] = 0
        total = weight.sum(axis=1)
        scores = weight @ group_hits
        have_neighbors = total > 0
        scores[have_neighbors] /= total[have_neighbors, None]
        scores[~have_neighbors] = global_hits
        if tau is not None:
            exact_mass = mass[self.exact_rows, None]
            scores[self.has_exact_query] = (
                exact_mass * group_hits[self.exact_rows] + tau * scores[self.has_exact_query]
            ) / (exact_mass + tau)
        return scores[self.rows]


def fit_predict(features, train_labels, queries, num_symptoms, num_items, config):
    """返回药品边际 F1 增量。行按查询 user_id 升序，列为药品 ID。"""
    return SymptomNeighbors(features, train_labels, queries, num_symptoms, num_items).score(config)


def surrogate(f, y, q, names, ni, max_count=50):
    ns = len(names)
    with np.load(ROOT / "features/symptom_bge.npz") as z:
        if z["symptom_ids"].tolist() != list(range(ns)) or z["symptom_names"].tolist() != names:
            raise ValueError("症状名称向量顺序未对齐")
        text = z["vectors"].copy()
    text -= text.mean(0)
    text /= np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-10)
    semantic = text @ text.T
    grams = [{*s, *(s[i : i + 2] for i in range(len(s) - 1))} for s in names]
    df = Counter(g for group in grams for g in group)
    idf = {g: 1 + np.log((ns + 1) / (n + 1)) for g, n in df.items()}
    masses = np.array([sum(idf[g] for g in sorted(group)) for group in grams])
    for i, group in enumerate(grams):
        common = np.array([sum(idf[g] for g in sorted(group & other)) for other in grams])
        semantic[i] = 0.7 * semantic[i] + 0.3 * 2 * common / (masses[i] + masses)
    counts = np.bincount([s for u in y for s in f[u]], minlength=ns)
    query_sets = {}
    mappings = []

    def register(sym):
        key = tuple(sorted(sym))
        return query_sets.setdefault(key, len(query_sets))

    for u in sorted(q):
        key = tuple(q[u])
        rare = min(key, key=lambda s: counts[s])
        if counts[rare] > max_count:
            mappings.append(None)
            continue
        keep = tuple(s for s in key if s != rare)
        eligible = counts >= max(12, 2 * counts[rare])
        eligible[list(key)] = False
        options = np.flatnonzero(eligible)
        near = options[np.argsort(-semantic[rare, options], kind="stable")[:3]]
        weights = np.exp(8 * (semantic[rare, near] - semantic[rare, near].max()))
        blend = weights / weights.sum()
        idx = [register((*keep, int(j))) for j in near]
        mappings.append((counts[rare], idx, blend, register(keep) if keep else None))
    out = {key: np.zeros((len(q), ni), np.float32) for key in ("replace", "omit")}
    support = np.full(len(q), max_count + 1)
    if not query_sets:
        return support, out
    # 替代查询由训练索引统一打分，可以为无训练记录的症状借到包内药味证据。
    virtual = {idx: key for key, idx in query_sets.items()}
    predictions = fit_predict(f, y, virtual, ns, ni, NEIGHBOR).astype(np.float32)
    for i, item in enumerate(mappings):
        if item is None:
            continue
        n, idx, weight, drop = item
        support[i] = n
        out["replace"][i] = weight @ predictions[idx]
        out["omit"][i] = out["replace"][i] if drop is None else predictions[drop]
    return support, out


def apply(base, f, y, q, names, ni):
    counts, alt = surrogate(f, y, q, names, ni, MAX_COUNT)
    selected = counts <= MAX_COUNT
    updated = base.copy()
    updated[selected] = (1 - WEIGHT) * base[selected] + WEIGHT * alt["replace"][selected]
    if not np.isfinite(updated).all():
        raise ValueError("融合分数包含非有限数值")
    return updated, selected
