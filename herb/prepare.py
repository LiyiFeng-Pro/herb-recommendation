"""按连续编号分块，再随机分折。各折的查询不参与本折训练。"""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
import sys
from .settings import ROOT

from .dataset import load_data, verify_inputs
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .scoring import initial
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "work"


def split(features, labels, test, k):
    ids = sorted(labels)
    if k == 4:
        q = test
    else:
        blocks = np.array_split(ids, 100)
        order = np.random.default_rng(46171).permutation(100)
        held = sorted(int(u) for j in order[k::4] for u in blocks[j])
        ids = sorted(set(ids) - set(held))
        q = {u: features[u] for u in held}
    return {u: features[u] for u in ids}, {u: labels[u] for u in ids}, q


def prepare(k):
    features, labels, test, herbs, syms = load_data(ROOT / "data")
    f, y, q = split(features, labels, test, k)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        scores = initial(f, y, q, syms, len(herbs), CACHE / str(k))
    np.savez(CACHE / f"{k}.npz", scores=scores, uids=sorted(q))
    print("已完成", k, scores.shape, flush=True)


if __name__ == "__main__":
    verify_inputs()
    prepare(int(sys.argv[1]))
