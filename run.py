"""按四折训练初排和重排，生成提交文件并核对归档指纹。"""

import argparse
import hashlib
from herb.prepare import CACHE, ROOT, prepare, split, load_data
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from herb.dataset import write_submission, verify_inputs
from concurrent.futures import ProcessPoolExecutor
from herb.ranking import attributes, train, refine, SEEDS

EXPECTED = "784da9aad02aabdf82fd64164b5bd3de8ca64c5b461a844b8df78862089828a9"


def load_scores(k, q):
    with np.load(CACHE / f"{k}.npz") as saved:
        assert saved["uids"].tolist() == sorted(q)
        return saved["scores"]


def finish():
    features, labels, test, herbs, syms = load_data(ROOT / "data")
    ns, ni = len(syms), len(herbs)
    pieces = []
    for k in range(4):
        f, y, q = split(features, labels, test, k)
        top, x, log_s = attributes(f, y, q, load_scores(k, q), ns, ni)
        # 每条记录的特征由另外三折产生，当前折只提供监督信号。
        target = [
            [2 / (5 + len(labels[u])) if j in labels[u] else 0.0 for j in row]
            for u, row in zip(sorted(q), top)
        ]
        pieces.append((x, log_s, torch.tensor(target, dtype=torch.float32)))
    rows = tuple(torch.cat(a) for a in zip(*pieces))
    networks = []
    for seed in SEEDS:
        net = train(rows, seed)
        torch.save(net.state_dict(), CACHE / f"cross_{seed}.pt")
        networks.append(net)
    f, y, q = split(features, labels, test, 4)
    scores = refine(f, y, q, load_scores(4, q), ns, ni, networks)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    pred = dict(zip(sorted(q), top.tolist()))
    file = CACHE / "submission.csv"
    write_submission(file, pred)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    print(file, len(pred), "条记录，SHA256", digest)
    if digest != EXPECTED:
        raise SystemExit("与存档字节不一致，请检查课程包、依赖及 CPU 环境。")
    print("校验通过，与比赛归档完全一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish", action="store_true", help="复用本次已完成的五份初排分数")
    parser.add_argument(
        "--jobs", type=int, choices=range(1, 6), default=1, help="初排同时训练的进程数"
    )
    args = parser.parse_args()
    verify_inputs()
    if not args.finish:
        # 每次拟合独立启动一个进程，避免折间共用随机状态。
        with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
            list(pool.map(prepare, range(5)))
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        finish()
