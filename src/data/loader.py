"""
统一数据集加载器
支持缓存、最大样本数控制、数据集注册表
"""
import json
import logging
import pickle
from pathlib import Path
from typing import Optional

from src.data.converters import (
    convert_elecbench, convert_pqd, convert_hai,
    convert_uci, convert_ett,
    convert_sst2, convert_cola, convert_boolq,
    convert_rte, convert_arc_easy, convert_openbookqa,
)

logger = logging.getLogger(__name__)

# 转换器路由表
_CONVERTERS = {
    "elecbench_general":    convert_elecbench,
    "elecbench_monitoring": convert_elecbench,
    "elecbench_dispatch":   convert_elecbench,
    "elecbench_blackstart": convert_elecbench,
    "pqd":                  convert_pqd,
    "hai":                  convert_hai,
    "uci_power":            convert_uci,
    "ett":                  convert_ett,
    "sst2":                 convert_sst2,
    "cola":                 convert_cola,
    "boolq":                convert_boolq,
    "rte":                  convert_rte,
    "arc_easy":             convert_arc_easy,
    "openbookqa":           convert_openbookqa,
}


class DatasetLoader:
    """
    统一数据加载器，支持磁盘缓存。
    首次调用时执行转换并缓存，后续直接读取 pkl。
    """

    def __init__(self, datasets_cfg: dict, cache_dir: Optional[Path] = None,
                 seed: int = 42):
        self.datasets_cfg = datasets_cfg
        self.cache_dir    = cache_dir or Path(__file__).parents[2] / "results" / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self._loaded: dict[str, list[dict]] = {}

    def load(self, name: str, max_n: int = 200) -> list[dict]:
        """加载并缓存数据集。"""
        cache_key  = f"{name}_n{max_n}_seed{self.seed}"
        cache_file = self.cache_dir / f"{cache_key}.pkl"

        if cache_file.exists():
            logger.info(f"[{name}] Loading from cache: {cache_file}")
            with open(cache_file, "rb") as f:
                tasks = pickle.load(f)
            self._loaded[name] = tasks
            return tasks

        cfg  = self.datasets_cfg.get(name)
        if not cfg:
            logger.error(f"Unknown dataset: {name}")
            return []

        path = cfg["path"]
        if not Path(path).exists():
            logger.error(f"[{name}] Path not found: {path}")
            return []

        converter = _CONVERTERS.get(name)
        if not converter:
            logger.error(f"No converter for: {name}")
            return []

        logger.info(f"[{name}] Converting dataset (max_n={max_n})...")
        tasks = converter(Path(path), max_n=max_n, seed=self.seed)

        with open(cache_file, "wb") as f:
            pickle.dump(tasks, f)
        logger.info(f"[{name}] Cached {len(tasks)} samples → {cache_file}")

        self._loaded[name] = tasks
        return tasks

    def load_many(self, names: list[str], max_n: int = 200) -> dict[str, list[dict]]:
        return {name: self.load(name, max_n) for name in names}

    def stats(self) -> dict:
        return {k: len(v) for k, v in self._loaded.items()}
