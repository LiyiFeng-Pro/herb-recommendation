from collections import Counter
import numpy as np
from scipy.linalg import svd, cho_factor, cho_solve
from threadpoolctl import threadpool_limits


def score_design(keys, num_symptoms):
    binary = np.zeros((len(keys), num_symptoms), dtype=np.float32)
    for row, key in enumerate(keys):
        binary[row, list(key)] = 1
    return binary, np.array([key[0] for key in keys]), binary.sum(axis=1)


def kernel_parts(left, right, names):
    binary_l, first_l, size_l = left
    binary_r, first_r, size_r = right
    intersect = binary_l @ binary_r.T
    cosine = intersect / np.sqrt(size_l[:, None] * size_r)
    same_set = (intersect == size_l[:, None]) & (intersect == size_r)
    # 多项式核允许整体症状组合起作用，完全相同的集合另有一项。
    overlap = 0.40 * cosine + 0.35 * cosine**4 + 0.25 * same_set
    first = first_l[:, None] == first_r
    semantic = None
    if names is not None:
        pooled_l = binary_l @ names
        pooled_r = pooled_l if left is right else binary_r @ names
        pooled_l /= np.linalg.norm(pooled_l, axis=1, keepdims=True).clip(1e-8)
        if left is not right:
            pooled_r /= np.linalg.norm(pooled_r, axis=1, keepdims=True).clip(1e-8)
        semantic = (pooled_l @ pooled_r.T) ** 4
    return overlap, first, semantic


def weighted_targets(records, groups, num_items, duplicate_power):
    counts = np.zeros(len(groups), dtype=np.float64)
    targets = np.zeros((len(groups), num_items), dtype=np.float64)
    for (key, items), multiplicity in records.items():
        row = groups[key]
        weight = multiplicity**duplicate_power
        counts[row] += weight
        targets[row, list(items)] += weight * 2 / (5 + len(items))
    prior = targets.sum(axis=0) / counts.sum()
    centered = targets / counts[:, None] - prior
    return counts.astype(np.float32), centered.astype(np.float32), prior.astype(np.float32)


def prepare(features, train_labels, queries, num_symptoms, num_items, names, powers):
    records = Counter(
        (tuple(features[uid]), tuple(sorted(items))) for uid, items in train_labels.items()
    )
    groups = {key: i for i, key in enumerate(dict.fromkeys(key for key, _ in records))}
    ordered_queries = [tuple(queries[uid]) for uid in sorted(queries)]
    query_groups = {key: i for i, key in enumerate(dict.fromkeys(ordered_queries))}
    back = np.array([query_groups[key] for key in ordered_queries])
    train_design = score_design(groups, num_symptoms)
    query_design = score_design(query_groups, num_symptoms)
    train_parts = kernel_parts(train_design, train_design, names)
    query_parts = kernel_parts(query_design, train_design, names)
    targets = {power: weighted_targets(records, groups, num_items, power) for power in powers}
    return train_parts, query_parts, targets, back, train_design


def combine(parts, first_weight, semantic_weight):
    overlap, first, semantic = parts
    kernel = overlap * (1 - first_weight - semantic_weight)
    if first_weight:
        kernel += first_weight * first
    if semantic_weight:
        kernel += semantic_weight * semantic
    return kernel


def solve(prepared, config):
    train_parts, query_parts, targets, back, _ = prepared
    ridge, first_weight, semantic_weight, duplicate_power = config
    counts, centered, prior = targets[duplicate_power]
    kernel = np.asfortranarray(combine(train_parts, first_weight, semantic_weight))
    # 同组处方均值的方差随组大小下降，因此组越大，均值正则项越小。
    kernel[np.diag_indices_from(kernel)] += ridge / counts
    factored = cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False)
    coefficients = cho_solve(factored, centered, check_finite=False)
    predicted = combine(query_parts, first_weight, semantic_weight) @ coefficients + prior
    return np.maximum(predicted[back], 0), coefficients, prior


def profile_matrix(features, train_labels, num_symptoms, num_items, dimensions):
    records = Counter(
        (tuple(features[uid]), tuple(sorted(items))) for uid, items in train_labels.items()
    )
    groups = {key: i for i, key in enumerate(dict.fromkeys(key for key, _ in records))}
    binary, _, size = score_design(groups, num_symptoms)
    count, centered, prior = weighted_targets(records, groups, num_items, 0)
    effective = count / np.sqrt(size)
    # 低频症状的用药频率先向全局频率收缩，多症状处方的贡献分给各症状。
    exposure = binary.T @ effective
    residual = (binary.T @ (centered * effective[:, None])) / (exposure[:, None] + 25)
    # 在用药频率的尺度上比较症状，避免几个全局高频药决定所有相似度。
    residual /= np.sqrt(prior + 0.001)
    u, s, _ = svd(residual, full_matrices=False, check_finite=False)
    return np.ascontiguousarray(u[:, :dimensions] * s[:dimensions])


def fit_predict(
    features,
    train_labels,
    queries,
    num_symptoms,
    num_items,
    config,
    state_path=None,
    load_state=False,
):
    ridge, mixture, dup_power, dimensions = config
    if load_state:
        if state_path is None:
            raise ValueError("加载核回归参数时必须提供 state_path")
        with np.load(state_path, allow_pickle=False) as state:
            if state["config"].tolist() != list(config):
                raise ValueError("核回归配置与保存参数不一致")
            records = Counter(
                (tuple(features[uid]), tuple(sorted(items))) for uid, items in train_labels.items()
            )
            groups = {key: i for i, key in enumerate(dict.fromkeys(key for key, _ in records))}
            train_design = score_design(groups, num_symptoms)
            if not np.array_equal(state["binary"], train_design[0]) or not np.array_equal(
                state["first"], train_design[1]
            ):
                raise ValueError("核回归训练症状与保存参数不一致")
            query_keys = {
                key: i
                for i, key in enumerate(
                    dict.fromkeys(tuple(queries[uid]) for uid in sorted(queries))
                )
            }
            query_design = score_design(query_keys, num_symptoms)

            parts = kernel_parts(query_design, train_design, state["profiles"])
            predicted = combine(parts, 0, mixture) @ state["coefficients"] + state["prior"]
            back = np.array([query_keys[tuple(queries[uid])] for uid in sorted(queries)])
            return np.maximum(predicted[back], 0)
    with threadpool_limits(limits=2, user_api="blas"):
        names = profile_matrix(features, train_labels, num_symptoms, num_items, dimensions)
        design = prepare(
            features, train_labels, queries, num_symptoms, num_items, names, [dup_power]
        )
        scores, coefficients, prior = solve(design, (ridge, 0, mixture, dup_power))
    if state_path is not None:
        binary, first, _ = design[-1]
        np.savez_compressed(
            state_path,
            coefficients=coefficients,
            prior=prior,
            config=config,
            binary=binary,
            first=first,
            profiles=names,
        )
    return scores
