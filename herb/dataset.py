"""只读取课程数据包中的五个 CSV 和两份冻结名称向量。"""

import csv
import hashlib
import json
from .settings import ROOT
from pathlib import Path


def verify_inputs():
    manifest = Path(__file__).with_name("inputs.sha256")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        path = ROOT / name
        if not path.is_file():
            raise SystemExit(f"未找到 {path}，请按 README 设置 HERB_DATA。")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"课程包与复现环境不一致，请检查 {path}")


def load_data(folder):
    def rows(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)

    def names(name, key, value):
        mapping = {int(r[key]): r[value] for r in rows(name)}
        return [mapping[i] for i in range(len(mapping))]

    def queries(name):
        return {int(r["user_id"]): json.loads(r["symptom_ids"]) for r in rows(name)}

    labels = {}
    for row in rows("train_interactions.csv"):
        labels.setdefault(int(row["user_id"]), set()).add(int(row["item_id"]))
    features = queries("user_features.csv")
    test = queries("test.csv")
    herbs = names("items.csv", "item_id", "herb_name")
    syms = names("symptoms.csv", "symptom_id", "symptom_name")
    if set(test) & set(labels) or len(labels) != 27012 or len(test) != 6753:
        raise ValueError("训练和测试记录划分不符合赛题")
    return features, labels, test, herbs, syms


def write_submission(path, predictions):
    # 保留平台要求的 BOM、列名与数组格式，以便逐字节比较。
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("user_id", "item_ids"))
        for uid, ids in predictions.items():
            if len(ids) != 5 or len(set(ids)) != 5 or not all(0 <= i < 805 for i in ids):
                raise ValueError(f"记录 {uid} 的推荐无效")
            writer.writerow((uid, json.dumps(ids, separators=(",", ":"))))
