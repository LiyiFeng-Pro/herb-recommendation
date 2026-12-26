from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .settings import ROOT
import math
from itertools import combinations


def symptom_pairs(features, user_ids, minimum):
    if not minimum:
        return {}
    counts = Counter(pair for uid in user_ids for pair in combinations(sorted(features[uid]), 2))
    retained = sorted(pair for pair, count in counts.items() if count >= minimum)
    return {pair: i for i, pair in enumerate(retained)}


def prepare_inputs(features, user_ids, num_symptoms, pair_columns, names):
    inputs = torch.zeros((len(user_ids), num_symptoms + len(pair_columns)))
    for row, uid in enumerate(user_ids):
        symptoms = features[uid]
        scale = 1 / math.sqrt(len(symptoms))
        # 用症状数量的平方根归一化，保留多个症状提供的信息。
        inputs[row, symptoms] = scale
        if pair_columns:
            # 仅编码在当前训练划分中有足够样本的症状对。
            columns = [
                num_symptoms + pair_columns[pair]
                for pair in combinations(sorted(symptoms), 2)
                if pair in pair_columns
            ]
            if columns:
                inputs[row, columns] = 0.6 / math.sqrt(len(columns))
    if names is not None:
        pooled_names = inputs[:, :num_symptoms] @ names
        inputs = torch.cat((inputs, pooled_names), dim=1)
    return inputs


class SymptomMLP(nn.Module):
    def __init__(self, num_symptoms, num_items, width, dropout, initial_prob):
        super().__init__()
        self.project = nn.Linear(num_symptoms, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Linear(width, width)
        self.output = nn.Linear(width, num_items)
        self.linear_output = nn.Linear(width, num_items, bias=False)
        self.dropout = nn.Dropout(dropout)
        with torch.no_grad():
            self.output.bias.copy_(torch.logit(initial_prob))
            self.output.weight.mul_(0.1)
            self.linear_output.weight.mul_(0.1)

    def forward(self, symptoms):
        latent = self.project(symptoms)
        with_interactions = F.gelu(self.hidden(self.norm(latent)))
        # 线性支路拟合症状的一阶效应，非线性支路学习症状组合。
        return self.linear_output(latent) + self.output(self.dropout(with_interactions))


def train_symptom(features, train_labels, queries, num_symptoms, num_items, config):
    """返回按查询 user_id 和候选药品 ID 排列的 F1 命中贡献预测。"""
    epochs = config.get("epochs", 24)
    width = config.get("width", 128)
    dropout = config.get("dropout", 0.15)
    seed = config.get("seed", 2026)
    batch_size = config.get("batch_size", 256)
    lr = config.get("lr", 0.002)
    weight_decay = config.get("weight_decay", 0.001)
    torch.set_num_threads(config.get("threads", 3))
    torch.manual_seed(seed)
    train_ids = sorted(train_labels)
    pairs = symptom_pairs(features, train_ids, config.get("pair_min_count", 0))
    names = None
    if config.get("name_scale"):
        with np.load(ROOT / "features" / "symptom_bge.npz", allow_pickle=False) as artifact:
            ids = artifact["symptom_ids"]
            if not np.array_equal(ids, np.arange(num_symptoms)):
                raise ValueError("症状名称向量与症状编号不一致")
            values = artifact["vectors"].astype(np.float32)
        names = torch.from_numpy(values) * config["name_scale"]
    x_train = prepare_inputs(features, train_ids, num_symptoms, pairs, names)
    target = torch.zeros((len(train_ids), num_items))
    weights = torch.empty(len(train_ids))
    duplicate_power = config.get("duplicate_power", 0)
    if duplicate_power:
        signatures = {
            uid: (tuple(sorted(features[uid])), tuple(sorted(train_labels[uid])))
            for uid in train_ids
        }
        multiplicities = Counter(signatures.values())
    for row, uid in enumerate(train_ids):
        items = train_labels[uid]
        target[row, sorted(items)] = 1
        weights[row] = 2 / (5 + len(items))
        # 对完全重复的训练处方减少单条贡献，保留症状相同而药品不同的区别。
        if duplicate_power:
            weights[row] /= multiplicities[signatures[uid]] ** duplicate_power

    # 取全局药品频率初始化偏置，训练初期即能覆盖长尾药品。
    average_weight = weights.mean().item()
    initial_prob = (weights @ target / weights.sum()).clamp(5e-5, 0.8)
    model = SymptomMLP(x_train.shape[1], num_items, width, dropout, initial_prob)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed + 1)
    x_query = None
    average_start = config.get("average_start", 0)
    averaged = torch.optim.swa_utils.AveragedModel(model) if average_start else None
    current_model = model
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in torch.randperm(len(train_ids), generator=generator).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_train[batch])
            # 每条处方每命中一味药，对 F1 的增量是 2/(5+真实药品数)。
            # 加权二元交叉熵学得 E[wY|症状]/E[w|症状]，其排名与 E[wY|症状] 一致。
            per_item = F.binary_cross_entropy_with_logits(logits, target[batch], reduction="none")
            loss = (per_item.mean(dim=1) * (weights[batch] / average_weight)).mean()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)

        # 在参数变化趋稳后，对各轮权重取平均，减少单轮波动。
        if averaged is not None and epoch >= average_start:
            averaged.update_parameters(model)
            current_model = averaged.module
    if config.get("save_state"):
        torch.save(
            {
                "state_dict": current_model.state_dict(),
                "num_input_features": x_train.shape[1],
                "num_items": num_items,
                "pair_columns": pairs,
                "name_scale": config.get("name_scale", 0),
                "average_start": average_start,
                "duplicate_power": duplicate_power,
                "width": width,
                "dropout": dropout,
                "average_weight": average_weight,
                "epochs": epochs,
                "seed": seed,
            },
            config["save_state"],
        )
    if x_query is None:
        x_query = prepare_inputs(queries, sorted(queries), num_symptoms, pairs, names)
    return predict(current_model, x_query, average_weight)


@torch.inference_mode()
def predict(model, queries, average_weight):
    model.eval()
    # 用训练平均权重恢复分数尺度。融合前可将每条样本的分数按行归一化。
    return (torch.sigmoid(model(queries)) * average_weight).numpy().copy()


class GroupGainMLP(nn.Module):
    def __init__(self, input_size, item_count, width, dropout, prior):
        super().__init__()
        self.encode = nn.Linear(input_size, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.interaction = nn.Linear(width, width)
        self.output = nn.Linear(width, item_count)
        self.direct = nn.Linear(width, item_count, bias=False)
        self.dropout = nn.Dropout(dropout)
        with torch.no_grad():
            self.output.bias.copy_(torch.logit(prior))
            self.output.weight.mul_(0.1)
            self.direct.weight.mul_(0.1)

    def forward(self, x):
        hidden = self.encode(x)
        interaction = F.gelu(self.interaction(self.norm(hidden)))
        # 线性支路保留边际症状效应，非线性支路拟合症状组合。
        logits = self.direct(hidden) + self.output(self.dropout(interaction))
        return logits


def group_key(items, use_first):
    ordered = tuple(sorted(items))
    return (items[0], ordered) if use_first else (None, ordered)


def groups_from_training(features, train_labels, use_first, duplicate_power, num_items):
    counts = defaultdict(Counter)
    for uid in sorted(train_labels):
        key = group_key(features[uid], use_first)
        counts[key][tuple(sorted(train_labels[uid]))] += 1
    keys = sorted(counts)
    means = np.zeros((len(keys), num_items), dtype=np.float32)
    masses = np.empty(len(keys), dtype=np.float32)
    for row, key in enumerate(keys):
        mass = 0.0
        for label, frequency in counts[key].items():
            weight = frequency ** (1 - duplicate_power)
            # 对固定推荐长度 5，F1 可按每味命中的贡献求和。
            means[row, list(label)] += weight * 2 / (5 + len(label))
            mass += weight
        means[row] /= mass
        masses[row] = mass
    return keys, means, masses


def make_inputs(keys, num_symptoms, pair_columns, name_vectors, first_scale):
    width = num_symptoms + len(pair_columns) + (num_symptoms if first_scale else 0)
    inputs = torch.zeros((len(keys), width))
    for row, (first, symptoms) in enumerate(keys):
        inputs[row, list(symptoms)] = 1 / math.sqrt(len(symptoms))
        if pair_columns:
            columns = [
                num_symptoms + pair_columns[pair]
                for pair in combinations(symptoms, 2)
                if pair in pair_columns
            ]
            if columns:
                inputs[row, columns] = 0.6 / math.sqrt(len(columns))
        if first_scale:
            inputs[row, num_symptoms + len(pair_columns) + first] = first_scale
    if name_vectors is not None:
        inputs = torch.cat((inputs, inputs[:, :num_symptoms] @ name_vectors), dim=1)
    return inputs


def train_gain(features, train_labels, queries, num_symptoms, num_items, config, weights_path=None):
    """只拟合有标签训练处方，返回按查询 ID 升序排列的直接 F1 增量。"""
    duplicate_power = config.get("duplicate_power", 0.0)
    group_power = config.get("group_power", 1.0)
    epochs = config.get("epochs", 60)
    average_start = config.get("average_start", 30)
    focus = config.get("focus", 0.0)
    seed = config.get("seed", 2026)
    first_scale = config.get("first_scale", 0.0)
    name_scale = config.get("name_scale", 0.0)
    pair_min_count = config.get("pair_min_count", 0)
    width = config.get("width", 128)
    dropout = config.get("dropout", 0.20)
    torch.set_num_threads(config.get("threads", 2))
    torch.manual_seed(seed)

    keys, means, masses = groups_from_training(
        features, train_labels, bool(first_scale), duplicate_power, num_items
    )
    pair_count = Counter()
    if pair_min_count:
        for (_, symptoms), mass in zip(keys, masses):
            for pair in combinations(symptoms, 2):
                pair_count[pair] += float(mass)
    pair_columns = {
        pair: i
        for i, pair in enumerate(
            pair for pair in sorted(pair_count) if pair_count[pair] >= pair_min_count
        )
    }
    name_vectors = None
    if name_scale:
        with np.load(ROOT / "features" / "symptom_bge.npz", allow_pickle=False) as item:
            if not np.array_equal(item["symptom_ids"], np.arange(num_symptoms)):
                raise ValueError("症状向量与编号不一致")
            name_vectors = torch.from_numpy(item["vectors"].astype(np.float32)) * name_scale

    x_train = make_inputs(keys, num_symptoms, pair_columns, name_vectors, first_scale)
    targets = torch.from_numpy(means)
    sample_weight = torch.from_numpy(masses) ** group_power
    prior = (sample_weight @ targets / sample_weight.sum()).clamp(2e-5, 0.35)
    model = GroupGainMLP(x_train.shape[1], num_items, width, dropout, prior)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get("lr", 0.002),
        weight_decay=config.get("weight_decay", 0.003),
    )
    rng = torch.Generator().manual_seed(seed + 1)
    averaged = torch.optim.swa_utils.AveragedModel(model)
    batch_size = config.get("batch_size", 256)
    batch_n = config.get("sample_number", len(keys))
    for epoch in range(1, epochs + 1):
        model.train()
        # 按有效组大小抽样。指数小于 1 时，减轻高频症状组对训练的主导。
        draws = torch.multinomial(sample_weight, batch_n, replacement=True, generator=rng)
        for batch in draws.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            output = model(x_train[batch])
            target = targets[batch]
            per_item = F.binary_cross_entropy_with_logits(output, target, reduction="none")
            if focus:
                with torch.no_grad():
                    belief = torch.sigmoid(output)
                    cutoff = belief.topk(min(8, num_items), dim=1).values[:, -1:]
                    scale = 0.2 + (belief / cutoff.clamp_min(1e-5)).clamp(max=2).pow(focus)
                # 候选前列误差对 Top-5 影响更大，按当前概率调节梯度分配。
                loss = (per_item * scale).mean() / scale.mean()
            else:
                loss = per_item.mean()
            loss.backward()
            optimizer.step()
        if epoch >= average_start:
            averaged.update_parameters(model)

    fitted = averaged.module if int(averaged.n_averaged) else model
    if weights_path is not None:
        torch.save(
            {
                "state_dict": fitted.state_dict(),
                "config": config,
                "input_size": x_train.shape[1],
                "num_items": num_items,
                "pair_columns": pair_columns,
            },
            weights_path,
        )
    query_keys = [group_key(queries[uid], bool(first_scale)) for uid in sorted(queries)]
    x_query = make_inputs(query_keys, num_symptoms, pair_columns, name_vectors, first_scale)
    fitted.eval()
    with torch.inference_mode():
        output = fitted(x_query)
        return torch.sigmoid(output).numpy().copy()
