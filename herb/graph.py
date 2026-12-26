from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .settings import ROOT
from scipy import sparse
from scipy.linalg import eigh, svd
from threadpoolctl import threadpool_limits

BASIC = dict(group_power=0.85, duplicate_power=0.65, corruption=0.15, ordered=False)
MEMBERS = {
    "seed1103": dict(BASIC, seed=1103),
    "hetero": dict(
        BASIC,
        seed=683,
        spectral_dims=42,
        spectral_strength=0.50,
        duplicate_power=0.75,
        group_power=0.90,
        corruption=0.10,
    ),
    "ordered": dict(group_power=0.88, duplicate_power=0.55, corruption=0.0, ordered=True),
}


def key(symptoms):
    return tuple(sorted(symptoms))


def fit_encoder(features, labels, num_symptoms):
    symptoms = np.zeros((num_symptoms, num_symptoms), dtype=np.float32)
    for uid in labels:
        items = features[uid]
        for i in items:
            symptoms[i, items] += 1 / len(items)
    marginal = symptoms.diagonal()
    normalizer = np.sqrt((marginal[:, None] + 16) * (marginal + 16))
    symptoms /= normalizer
    np.fill_diagonal(symptoms, 0)
    return symptoms


def group_targets(features, labels, num_items, duplicate_power, ordered):
    group = defaultdict(Counter)
    for uid in labels:
        prepared = tuple(features[uid]) if ordered else key(features[uid])
        group[prepared][tuple(sorted(labels[uid]))] += 1
    x = sorted(group)
    y = np.zeros((len(x), num_items), dtype=np.float32)
    weight = np.zeros(len(x), dtype=np.float32)
    indices, counts, edges = [], [0], []
    for i, symptoms in enumerate(x):
        for medicines, n in group[symptoms].items():
            mass = n ** (1 - duplicate_power)
            y[i, list(medicines)] += mass * 2 / (5 + len(medicines))
            weight[i] += mass
            indices.extend(medicines)
            counts.append(len(indices))
            # 短处方中，每个共现的药对能更直接地代表典型搭配。
            edges.extend([np.sqrt(mass / len(medicines))] * len(medicines))
    graph_data = sparse.csr_matrix(
        (np.array(edges, np.float32), indices, counts), shape=(len(counts) - 1, num_items)
    )
    return x, y / weight[:, None], weight, graph_data


def graph_factors(graph_input, dims=48):
    # 将每味药的历史处方共现投影到一个共享的低维空间。
    gram = (graph_input.T @ graph_input).toarray()
    diagonal = gram.diagonal().copy()
    mass = np.asarray(graph_input.sum(axis=0)).reshape(-1)
    gram -= np.outer(mass, mass) / graph_input.shape[0]
    scale = np.sqrt(diagonal + 10)
    gram /= scale[:, None] * scale
    with threadpool_limits(limits=2, user_api="blas"):
        eig, vec = eigh(gram, subset_by_index=(gram.shape[0] - dims, gram.shape[0] - 1))
    factors = vec * np.maximum(eig, 0) ** 0.5
    return factors * (0.6 / np.sqrt(np.square(factors).sum(axis=1).mean()))


def pad(keys, maximum=None):
    extent = max(map(len, keys)) if maximum is None else maximum
    rows = torch.zeros(len(keys), extent, dtype=torch.long)
    for i, current in enumerate(keys):
        rows[i, : len(current)] = torch.tensor(current) + 1
    return rows


class GraphTower(nn.Module):
    def __init__(self, symptoms, herbs, symptom_graph, herb_factors, prior, width, ordered):
        super().__init__()
        self.register_buffer("symptoms", F.pad(symptoms, (0, 0, 1, 0)))
        self.register_buffer("herbs", herbs)
        self.register_buffer("symptom_graph", F.pad(symptom_graph, (0, 0, 1, 0)))
        self.register_buffer("herb_graph", herb_factors)
        self.ordered = ordered

        self.s_embed = nn.Embedding(len(symptoms) + 1, width, padding_idx=0)
        self.s_text = nn.Linear(symptoms.shape[1], width, bias=False)
        self.s_graph = nn.Linear(symptom_graph.shape[1], width, bias=False)
        self.s_att = nn.Linear(width, 1)
        self.s_hidden = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(width, width),
        )
        self.h_embed = nn.Parameter(torch.empty(len(herbs), width))
        self.h_text = nn.Linear(herbs.shape[1], width, bias=False)
        self.h_graph = nn.Linear(herb_factors.shape[1], width, bias=False)
        self.bias = nn.Parameter(torch.logit(prior))
        with torch.no_grad():
            self.s_embed.weight.mul_(0.16)
            self.h_embed.normal_(std=0.22)

    def forward(self, group):
        keep = group > 0
        encoded = (
            self.s_embed(group)
            + self.s_text(self.symptoms[group])
            + self.s_graph(self.symptom_graph[group])
        )
        attention = self.s_att(encoded).squeeze(-1)
        if self.ordered:
            # 首个症状额外保留，模型仍可利用其他有上下文信息的症状。
            attention = attention + 0.35 * (torch.arange(group.shape[1], device=group.device) == 0)
        weights = attention.masked_fill(~keep, -1e6).softmax(dim=1)
        mean = (encoded * weights[:, :, None]).sum(dim=1)
        peak = encoded.masked_fill(~keep[:, :, None], -1e6).amax(dim=1)
        representation = self.s_hidden(torch.cat((mean, peak), dim=1)) + mean
        drug = self.h_embed + self.h_text(self.herbs) + self.h_graph(self.herb_graph)
        return representation @ drug.T + self.bias


def assets():
    arrays = []
    for name in ("symptom_bge.npz", "herb_bge.npz"):
        with np.load(ROOT / "features" / name, allow_pickle=False) as source:
            arrays.append(torch.from_numpy(source["vectors"].astype(np.float32)))
    return arrays


def basic_tower(
    features,
    train_labels,
    queries,
    num_symptoms,
    num_items,
    config,
    weights_path=None,
    load_weights=False,
):
    seed = config.get("seed", 2026)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    grouped, targets, mass, graph_input = group_targets(
        features, train_labels, num_items, config["duplicate_power"], config["ordered"]
    )
    symptom_names, herb_names = assets()
    symptom_graph = torch.from_numpy(fit_encoder(features, train_labels, num_symptoms))
    drug_factors = torch.from_numpy(graph_factors(graph_input))
    raw = pad(grouped)
    targets = torch.from_numpy(targets)
    mass = torch.from_numpy(mass) ** config["group_power"]
    prior = (mass @ targets / mass.sum()).clamp(2e-5, 0.3)
    width = config.get("width", 96)
    model = GraphTower(
        symptom_names, herb_names, symptom_graph, drug_factors, prior, width, config["ordered"]
    )
    if load_weights:
        if weights_path is None:
            raise ValueError("加载图双塔参数时必须提供 weights_path")
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if state["config"] != config or state["width"] != width:
            raise ValueError("图双塔配置与保存参数不一致")
        model.load_state_dict(state["state_dict"], strict=True)
        result = model
    else:
        avg = torch.optim.swa_utils.AveragedModel(model)
        adam = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.008)
        rng = torch.Generator().manual_seed(seed + 1)
        for epoch in range(1, config.get("epochs", 42) + 1):
            model.train()
            sampled = torch.multinomial(mass, len(raw), replacement=True, generator=rng)
            for batch in sampled.split(192):
                inp = raw[batch]
                if config["corruption"]:
                    multi = inp.count_nonzero(dim=1) > 1
                    bad = (torch.rand(len(inp), generator=rng) < config["corruption"]) & multi
                    row = bad.nonzero(as_tuple=True)[0]
                    count = inp[row].count_nonzero(dim=1)
                    column = (torch.rand(len(row), generator=rng) * count).long()
                    inp[row, column] = 0
                adam.zero_grad(set_to_none=True)
                logits = model(inp)
                y = targets[batch]
                # 对处于前列的分数施加适度集中，保留完整药品分布约束。
                raw_loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
                with torch.no_grad():
                    probability = logits.sigmoid()
                    reference = probability.topk(8, dim=1).values[:, -1:].clamp_min(1e-5)
                    factor = 0.65 + (probability / reference).sqrt().clamp(max=1.4)
                loss = (factor * raw_loss).mean() / factor.mean()
                loss.backward()
                adam.step()
            if epoch >= config.get("average_start", 22):
                avg.update_parameters(model)
        result = avg.module
        if weights_path is not None:
            torch.save(
                {"state_dict": result.state_dict(), "config": config, "width": width}, weights_path
            )
    reverse = tuple if config["ordered"] else key
    req = pad([reverse(queries[uid]) for uid in sorted(queries)])
    result.eval()
    with torch.inference_mode():
        return result(req).sigmoid().numpy().copy()


def cross_factors(groups, y, mass, symptom_count, dims, strength):
    # 每个症状从其关联的处方组借用评分信息，多症状处方采用平方根归一化。
    incidence = np.zeros((len(groups), symptom_count), dtype=np.float32)
    for row, symptoms in enumerate(groups):
        incidence[row, list(symptoms)] = 1 / np.sqrt(len(symptoms))
    weight = mass**0.75
    prior = (weight @ y) / weight.sum()
    exposure = incidence.T @ weight
    contrast = incidence.T @ ((y - prior) * weight[:, None])
    contrast /= np.sqrt(exposure[:, None] + 24) * np.sqrt(prior + 0.006)
    # 低秩分解提供共享的关联方向。对小奇异值再做收缩，减弱低频噪声。
    left, strength_s, right = svd(contrast, full_matrices=False)
    factors = (strength_s[:dims] / (strength_s[0] + 1e-12)).clip(0, 1) ** 0.75
    s = left[:, :dims] * factors
    h = right[:dims].T * factors
    normalized = []
    for matrix in (s, h):
        scale = strength / np.sqrt(np.square(matrix).sum(axis=1).mean() + 1e-12)
        normalized.append(np.asarray(matrix * scale, dtype=np.float32))
    return normalized


def fit_predict(
    features,
    train_labels,
    queries,
    num_symptoms,
    num_items,
    config,
    weights_path=None,
    load_weights=False,
):
    if "spectral_dims" not in config:
        return basic_tower(
            features,
            train_labels,
            queries,
            num_symptoms,
            num_items,
            config,
            weights_path,
            load_weights,
        )

    seed = config["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    grouped, targets, mass, use_graph = group_targets(
        features, train_labels, num_items, config["duplicate_power"], config["ordered"]
    )
    symptom_names, herb_names = assets()
    with threadpool_limits(limits=2, user_api="blas"):
        symptom_cross, herb_cross = cross_factors(
            grouped,
            targets,
            mass,
            num_symptoms,
            config["spectral_dims"],
            config["spectral_strength"],
        )
        symptom_graph = np.concatenate(
            [fit_encoder(features, train_labels, num_symptoms), symptom_cross], axis=1
        )
        herb_graph = np.concatenate([graph_factors(use_graph), herb_cross], axis=1)

    raw = pad(grouped)
    targets = torch.from_numpy(targets)
    mass = torch.from_numpy(mass) ** config["group_power"]
    prior = (mass @ targets / mass.sum()).clamp(2e-5, 0.3)
    width = config.get("width", 96)
    model = GraphTower(
        symptom_names,
        herb_names,
        torch.from_numpy(symptom_graph),
        torch.from_numpy(herb_graph),
        prior,
        width,
        config["ordered"],
    )
    if load_weights:
        if weights_path is None:
            raise ValueError("加载图双塔参数时必须提供 weights_path")
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if state["config"] != config or state["width"] != width:
            raise ValueError("图双塔配置与保存参数不一致")
        model.load_state_dict(state["state_dict"], strict=True)
        fitted = model
    else:
        averaged = torch.optim.swa_utils.AveragedModel(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.008)
        rng = torch.Generator().manual_seed(seed + 1)
        for epoch in range(1, config.get("epochs", 42) + 1):
            model.train()
            order = torch.multinomial(mass, len(raw), replacement=True, generator=rng)
            for batch in order.split(192):
                inp = raw[batch]
                multi = inp.count_nonzero(dim=1) > 1
                choose = multi & (torch.rand(len(inp), generator=rng) < config["corruption"])
                row = choose.nonzero(as_tuple=True)[0]
                count = inp[row].count_nonzero(dim=1)
                column = (torch.rand(len(row), generator=rng) * count).long()
                inp[row, column] = 0
                optimizer.zero_grad(set_to_none=True)
                logits = model(inp)
                y = targets[batch]
                losses = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
                with torch.no_grad():
                    probabilities = logits.sigmoid()
                    boundary = probabilities.topk(8, dim=1).values[:, -1:].clamp_min(1e-5)
                    rank_weight = 0.65 + (probabilities / boundary).sqrt().clamp(max=1.4)
                loss = (rank_weight * losses).mean() / rank_weight.mean()
                loss.backward()
                optimizer.step()
            if epoch >= config.get("average_start", 22):
                averaged.update_parameters(model)
        fitted = averaged.module
        if weights_path is not None:
            torch.save(
                {"state_dict": fitted.state_dict(), "config": config, "width": width}, weights_path
            )
    rows = pad([key(queries[uid]) for uid in sorted(queries)])
    fitted.eval()
    with torch.inference_mode():
        return fitted(rows).sigmoid().numpy().copy()
