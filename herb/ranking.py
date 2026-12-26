from collections import Counter
import numpy as np
import torch
from torch import nn
from scipy import sparse
from .scoring import symptoms, targets, moments, evidence, bias

K = 20
SEEDS = (4661, 4663, 4679)


def attributes(f, y, q, s, ns, ni):
    """每行一张处方，每列一味候选药。只用 f,y 的处方构建用药特征。"""
    if list(f) != list(y) or set(f) & set(q):
        raise ValueError("训练数据未对齐或训练和查询有交集")
    x, g, total = moments(f, y, ns, ni)
    ids = sorted(q)
    z = symptoms({u: q[u] for u in ids}, ns).astype(float)
    r, b, _, p, _ = evidence(total, (len(z), z.sum(0), np.square(z).sum(0)))
    shift = bias(r @ b)
    top = np.argsort(-s, axis=1, kind="stable")[:, :K]
    base = np.take_along_axis(s, top, axis=1)
    log_s = np.log(base.clip(1e-8))
    n = len(y)
    presence = g.sign()
    count = np.asarray(presence.sum(0)).ravel()
    # 完全相同症状和单症状的统计量都按命中贡献计算。小组向全局频率平滑。
    group = {}
    ix = [group.setdefault(tuple(sorted(v)), len(group)) for v in f.values()]
    jx = np.array([group.get(tuple(sorted(q[u])), len(group)) for u in ids])
    mat = sparse.csr_matrix((np.ones(n), (ix, np.arange(n))), shape=(len(group) + 1, n))
    support = np.asarray(mat.sum(1)).ravel()[jx, None]
    exact = (mat @ g).toarray()[jx[:, None], top]
    cnt = (mat @ presence).toarray()[jx[:, None], top]
    h = x.sign()
    size = np.asarray(h.sum(0)).ravel()
    hist = (h.T @ g).toarray()
    cond = (hist + 12 * p) / (size[:, None] + 12)
    mean = np.asarray(sparse.csr_matrix(z > 0) @ cond)
    length = (z > 0).sum(1, keepdims=True)
    mean = np.take_along_axis(mean, top, axis=1) / length
    largest, smallest = mean.copy(), mean.copy()
    for i in np.flatnonzero(length[:, 0] > 1):
        a = cond[np.ix_(q[ids[i]], top[i])]
        largest[i] = a.max(0)
        smallest[i] = a.min(0)

    # 其他高分候选与此药是否常共同出现。去掉对角线，排除药品与自身的共现。
    co = (presence.T @ presence).toarray()
    expected = np.outer(count, count) / n
    lift = np.log((co + 4) / (expected + 4))
    np.fill_diagonal(lift, 0)
    affinity = lift[top[:, :, None], top[:, None, :]]
    compat = (affinity @ base[:, :, None])[:, :, 0] / (base.sum(1, keepdims=True) - base).clip(1e-8)
    prior = p[top]
    exact_rate = (exact + 12 * prior) / (support + 12)

    def ratio(a):
        return np.log((a + 0.0005) / (base + 0.0005))

    features = [
        log_s + 3.8,
        log_s - log_s[:, 4:5],
        np.log1p(support) / 3,
        np.log(length),
        np.log1p(cnt) / 2,
        np.log1p(count[top]) / 3,
        shift[top] * 4,
        ratio(prior),
        ratio(exact_rate),
        ratio(mean),
        ratio(largest),
        ratio(smallest),
        (exact + 0.2) / (cnt + 1) * 10 - 2,
        (n * prior + 1) / (count[top] + 5) * 10 - 2,
        compat,
        affinity.max(2),
        affinity.min(2),
        np.log((mean + 0.0005) / (prior + 0.0005)),
        (support == 0).astype(float),
    ]
    a = np.stack(np.broadcast_arrays(*features), axis=2).clip(-4, 4)
    if not np.isfinite(a).all():
        raise ValueError("非有限输入")
    return top, torch.from_numpy(a.astype("float32")), torch.from_numpy(log_s.astype("float32"))


class CrossRank(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.cross = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        self.deep = nn.Sequential(
            nn.Linear(d, 32), nn.SiLU(), nn.Dropout(0.15), nn.Linear(32, 16), nn.SiLU()
        )
        self.out = nn.Linear(d + 16, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        h = x
        for layer in self.cross:
            h = h + x * layer(h)
        v = self.out(torch.cat([h, self.deep(x)], dim=-1)).squeeze(-1)
        # 同一处方加常数不会影响排序。限制幅度，防止稀有组合过拟合。
        return 0.45 * torch.tanh(v - v.mean(1, keepdim=True))


def train(rows, seed):
    x, log_s, y = rows
    torch.manual_seed(seed)
    net = CrossRank(x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
    for _ in range(5):
        for j in torch.randperm(len(x)).split(512):
            delta = net(x[j])
            # 列表交叉熵。正样本保留实际命中权重，避免把只有一次命中的处方权重放大。
            log_p = (log_s[j] + delta).log_softmax(1)
            loss = -(y[j] * log_p).sum(1).mean() + 0.06 * delta.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def fit_repeat(f, y, ns, ni):
    keys = [(tuple(sorted(f[u])), tuple(sorted(y[u]))) for u in f]
    counts = Counter(keys)
    # 只在第二组统计量中让每类完全相同的症状和方剂合计权重为 1。
    weight = np.array([1 / counts[k] for k in keys])
    h = sparse.csr_matrix(symptoms(f, ns) > 0, dtype=float)
    g = sparse.csr_matrix(targets({u: y[u] for u in f}, ni), dtype=float)
    p = np.asarray(g.mean(0)).ravel()

    def rate(w):
        a = h.T.multiply(w)
        return ((a @ g).toarray() + 10 * p) / (np.asarray(a.sum(1)) + 10)

    return dict(regular=rate(np.ones(len(y))), distinct=rate(weight))


def change(model, q, top):
    h = sparse.csr_matrix(
        symptoms({u: q[u] for u in sorted(q)}, len(model["regular"])) > 0, dtype=float
    )

    def pool(mat):
        return np.take_along_axis(h @ mat, top, axis=1) / np.asarray(h.sum(1))

    raw = pool(model["regular"])
    new = pool(model["distinct"])
    return (3 * np.log((new + 0.0005) / (raw + 0.0005))).clip(-4, 4).astype(np.float32)


def fit(f, y, ns, ni):
    m = sparse.csr_matrix(targets({u: y[u] for u in f}, ni), dtype=float).sign()

    def lift(a):
        p = np.asarray(a.mean(0)).ravel()
        # 比较实际共同出现次数与独立假设下的次数。对角线去掉药物自身。
        v = np.log(((a.T @ a).toarray() + 5) / (a.shape[0] * np.outer(p, p) + 5))
        np.fill_diagonal(v, 0.0)
        return v

    short = np.asarray(m.sum(1)).ravel() <= 4
    return dict(full=lift(m), short=lift(m[short]), **fit_repeat(f, y, ns, ni))


def standardized(value):
    a = value - value.mean(1, keepdims=True)
    return a / max(0.001, a.std())


def pair_gain(s, top, model):
    # 每味药的得分由其余 29 个候选共同给出，分母排除当前药。
    score = np.take_along_axis(s, top, axis=1)

    def average(lift, w, eps):
        c = lift[top[:, :, None], top[:, None, :]]
        return (c @ w[:, :, None])[:, :, 0] / (w.sum(1, keepdims=True) - w + eps)

    base = average(model["full"], score, 0.0)
    focused = standardized(average(model["full"], score**2, 0.001) - base)
    short = standardized(average(model["short"], score, 0.0) - base)
    return np.clip(0.018 * (2 * focused + short) / 3, -0.25, 0.25)


def refine(f, y, q, s, ns, ni, networks):
    # 交叉层只调整初排前20名，其他药保留分数，仍可进入前五。
    top, x, _ = attributes(f, y, q, s, ns, ni)
    with torch.inference_mode():
        delta = np.mean([net(x).numpy() for net in networks], axis=0)
    rows = np.arange(len(s))[:, None]
    scores = s.copy()
    scores[rows, top] *= np.exp(delta)
    stats = fit(f, y, ns, ni)
    # 共现校正使用重排后的前30名；重复校正始终用初排的20味。
    pool = np.argsort(-scores, axis=1, kind="stable")[:, :30]
    scores[rows, pool] *= np.exp(0.5 * pair_gain(scores, pool, stats))
    adjustment = change(stats, q, top)
    scores[rows, top] *= np.exp(0.075 * adjustment)
    multi = np.array([len(q[u]) > 1 for u in sorted(q)])[:, None]
    scores[rows, top] *= np.exp(0.075 * multi * adjustment)
    if not np.isfinite(scores).all():
        raise ValueError("存在无效分数")
    return scores
