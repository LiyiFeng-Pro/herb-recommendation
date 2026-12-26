import numpy as np
from collections import Counter
from scipy import sparse
from .neural import train_symptom, train_gain
from . import profile_kernel, graph, retrieval
from .retrieval import NEIGHBOR, fit_predict as retrieve

MLP = dict(
    epochs=36,
    width=128,
    dropout=0.15,
    lr=0.002,
    weight_decay=0.001,
    seed=2026,
    threads=2,
    batch_size=256,
    average_start=12,
)
GAINS = {
    "soft_mass": dict(group_power=1.0, duplicate_power=0.0),
    "focus": dict(
        group_power=0.85, duplicate_power=0.5, name_scale=0.85, pair_min_count=8, focus=0.75
    ),
}


def group_counts(features, queries):
    count = Counter(tuple(sorted(symptoms)) for symptoms in features.values())
    return np.array([count[tuple(sorted(queries[uid]))] for uid in sorted(queries)])


def symptoms(f, ns):
    # 保持原文件顺序。编号只用于关联同一条记录，不输入模型。
    x = np.zeros((len(f), ns), np.float32)
    for i, ids in enumerate(f.values()):
        x[i, ids] = 1 / np.sqrt(len(ids))
    return x


def targets(y, ni):
    g = np.zeros((len(y), ni), np.float32)
    for j, items in enumerate(y.values()):
        g[j, list(items)] = 2 / (5 + len(items))
    return g


def summary(x, g):
    # 每张处方分给所有症状的权重之和为 1。用稀疏矩阵汇总，便于整块留出。
    a = sparse.diags(1 / np.asarray(x.sum(1)).ravel()) @ x
    return (
        x.shape[0],
        np.asarray(x.sum(0)).ravel(),
        np.asarray(x.power(2).sum(0)).ravel(),
        np.asarray(a.sum(0)).ravel(),
        np.asarray(g.sum(0)).ravel(),
        (a.T @ g).toarray(),
    )


def moments(f, y, ns, ni):
    x = sparse.csr_matrix(symptoms(f, ns), dtype=np.float64)
    g = sparse.csr_matrix(targets(y, ni), dtype=np.float64)
    return x, g, summary(x, g)


def evidence(train, batch):
    n, s1, s2, a, h, cross = train
    m, t1, t2 = batch[:3]
    p = h / n
    r = np.log((t1 / m + 0.001) / (s1 / n + 0.001))
    # B[s,i] 是症状 s 对药 i 的中心化关联。r @ B 正好给出初排截断前的校正。
    b = (cross / n - np.outer(a / n, p)) / (p + 0.001)
    # 对数频率比的一阶误差估计，保留不同样本量和多症状归一化的影响。
    var = (t2 / m - (t1 / m) ** 2) / (m * (t1 / m + 0.001) ** 2) + (s2 / n - (s1 / n) ** 2) / (
        n * (s1 / n + 0.001) ** 2
    )
    return r, b, np.maximum(var, 0), p, s1 / n


def bias(v):
    return 2.5 * np.clip(v, -0.35, 0.35)


def initial(f, y, q, syms, ni, folder):
    ns = len(syms)
    folder.mkdir(exist_ok=True, parents=True)
    near = retrieve(f, y, q, ns, ni, NEIGHBOR).astype(np.float32)
    neural = train_symptom(f, y, q, ns, ni, dict(MLP, save_state=folder / "symptom.pt"))
    gain = (
        sum(
            train_gain(f, y, q, ns, ni, cfg, folder / (name + ".pt")) for name, cfg in GAINS.items()
        )
        / 2
    )
    profile = profile_kernel.fit_predict(
        f, y, q, ns, ni, (2.0, 0.40, 0.5, 32), folder / "profile.npz"
    )
    support = group_counts(f, q)
    # 未见过的组合用直接预测命中贡献的网络，按行统一分数尺度。
    base = 0.7 * near + 0.3 * neural
    cold = support == 0
    direct = gain[cold]
    direct = direct * (neural[cold].sum(1, keepdims=True) / direct.sum(1, keepdims=True))
    base[cold] = 0.525 * near[cold] + 0.475 * direct
    middle = (support >= 10) & (support < 100)
    base[middle] = 0.8 * base[middle] + 0.2 * profile[middle]
    single = graph.fit_predict(f, y, q, ns, ni, graph.BASIC, folder / "graph.pt")
    others = (
        sum(
            graph.fit_predict(f, y, q, ns, ni, cfg, folder / (name + ".pt"))
            for name, cfg in graph.MEMBERS.items()
        )
        / 3
    )
    result = 0.7 * base + 0.3 * single
    multi = np.array([len(q[u]) > 1 for u in sorted(q)])
    result[multi] += 0.3 * (others[multi] - single[multi])
    result = retrieval.apply(result, f, y, q, syms, ni)[0]
    return calibrate(result, f, y, q, ns, ni)


def calibrate(base, f, y, q, ns, ni):
    # 从待预测批次读取症状比例，不读取任何处方标签。
    x = symptoms(f, ns).astype(float)
    g = targets(y, ni).astype(float)
    unique, counts = np.unique(symptoms(q, ns), axis=0, return_counts=True)
    shift = counts @ unique.astype(float) / len(q) - x.mean(0)
    x -= x.mean(0)
    prior = g.mean(0)
    g -= prior
    a = (x + symptoms(f, ns).mean(0, dtype=np.float64)).clip(0)
    mean = a.mean(0)
    ratio = np.log((mean + shift + 0.001) / (mean + 0.001))
    w = a @ ratio / a.sum(1)
    w -= w.mean()
    change = w @ g / len(x)
    return base * np.exp(2.5 * np.clip(change / (prior + 0.001), -0.35, 0.35))
