"""指定课程包根目录。保留官方文件的原始目录结构。"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("HERB_DATA", Path(__file__).resolve().parents[1] / "course")).resolve()
