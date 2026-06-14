"""
SEMAC-E 实验全局配置
Enhanced Semantic Multi-Agent Collaboration for Power System Intelligence
"""
from pathlib import Path

# ── 路径 ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── 本地模型（Ollama）────────────────────────────────────────────────────────
# SEMAC-E 核心异构智能体（4 个，多架构，使用非思考模式模型以提高效率）
SEMAC_AGENTS = [
    "qwen2.5:1.5b",    # Qwen2.5  986MB  快速（无思考模式）
    "gemma2:2b",       # Gemma2   1.6GB  多样架构
    "qwen2.5:3b",      # Qwen2.5  1.9GB  均衡（无思考模式）
    "phi4-mini:3.8b",  # Phi4     2.5GB  技术推理
]

# A-CCR 级联分层（tier 内并发，tier 间顺序）
CCR_TIERS = [
    ["qwen2.5:1.5b"],                   # Tier-1: 最快
    ["gemma2:2b", "qwen2.5:3b"],        # Tier-2: 中速
    ["phi4-mini:3.8b"],                 # Tier-3: 最准
]

# Exp-1 单模型基线（从小到大，全为非思考模式以保证效率可比性）
SINGLE_MODELS = [
    "qwen2.5:1.5b",    # 986MB  最小基线
    "gemma2:2b",       # 1.6GB  多架构基线
    "qwen2.5:3b",      # 1.9GB  中小基线
    "phi4-mini:3.8b",  # 2.5GB  技术推理基线
    "qwen2.5:14b",     # 9.0GB  本地大模型上限（论文称：Single-14B）
]
# 注：qwen3.5:9b 因 thinking 模式导致延迟达 7000+ms/sample（比 14b 慢 10x），
#     已从 Exp-1 基线中移除。仅保留为 Exp-8（边缘vs云端）的可选对比项。

# 大模型上限（本地）
LARGE_LOCAL_MODEL = "qwen2.5:14b"

# 嵌入模型（用于 E-CER 能力向量）
EMBEDDING_MODEL = "bge-m3:latest"

# ── 云端 API ──────────────────────────────────────────────────────────────────
CLOUD_APIS = {
    "deepseek": {
        "api_key":  "<YOUR_DEEPSEEK_API_KEY>",
        "base_url": "https://api.deepseek.com",
        "model":    "deepseek-chat",
        "cost_per_1k_tokens": 0.001,   # ¥/1k tokens（估算）
    },
    "kimi": {
        "api_key":  "<YOUR_OPENAI_API_KEY>",
        "base_url": "https://api.moonshot.cn/v1",
        "model":    "moonshot-v1-8k",
        "cost_per_1k_tokens": 0.012,
    },
}
PRIMARY_CLOUD = "deepseek"
CLOUD_BUDGET_CNY = 80.0   # 全实验云端预算上限（元）

# ── 推理控制 ──────────────────────────────────────────────────────────────────
MAX_SAMPLES_PER_DATASET = 200   # 每数据集最大样本数
ABLATION_SAMPLES        = 100   # 消融实验（节省时间）
SCALE_EXP_SAMPLES       = 150
RANDOM_SEED             = 42
INFERENCE_TIMEOUT       = 90    # 单次推理超时（秒）
MAX_RETRIES             = 3
RETRY_DELAY             = 2.0   # 重试间隔（秒）
TEMPERATURE             = 0.0   # 确定性推理

# A-CCR 置信度阈值（默认，可按数据集校准）
CCR_THRESHOLDS = {
    "accept":   0.85,   # 高置信：直接返回
    "consult":  0.62,   # 中置信：继续下一层
    "escalate": 0.45,   # 低置信：升级到云端
}

# ── 数据集注册表 ──────────────────────────────────────────────────────────────
DATASETS = {
    # 电力领域
    "elecbench_general":    {"domain": "power", "path": DATA_DIR / "ElecBench" / "general.jsonl",    "max_classes": 24},
    "elecbench_monitoring": {"domain": "power", "path": DATA_DIR / "ElecBench" / "monitoring.jsonl", "max_classes": 24},
    "elecbench_dispatch":   {"domain": "power", "path": DATA_DIR / "ElecBench" / "dispatch.jsonl",   "max_classes": 24},
    "elecbench_blackstart": {"domain": "power", "path": DATA_DIR / "ElecBench" / "blackstart.jsonl", "max_classes": 24},
    "pqd":        {"domain": "power", "path": DATA_DIR / "PQD" / "PQDs-CNN-Classifier" / "16PQDs_480_NoNoise.mat"},
    "hai":        {"domain": "power", "path": DATA_DIR / "HAI" / "hai-21.03"},
    "uci_power":  {"domain": "power", "path": DATA_DIR / "UCI" / "household_power_consumption.txt"},
    "ett":        {"domain": "power", "path": DATA_DIR / "ETT" / "ETT-small" / "ETTh1.csv"},
    # 通用 NLP
    "sst2":       {"domain": "general", "path": DATA_DIR / "HuggingFace" / "sst2.jsonl"},
    "cola":       {"domain": "general", "path": DATA_DIR / "HuggingFace" / "cola.jsonl"},
    "boolq":      {"domain": "general", "path": DATA_DIR / "HuggingFace" / "boolq.jsonl"},
    "rte":        {"domain": "general", "path": DATA_DIR / "HuggingFace" / "rte.jsonl"},
    "arc_easy":   {"domain": "general", "path": DATA_DIR / "HuggingFace" / "arc_easy.jsonl"},
    "openbookqa": {"domain": "general", "path": DATA_DIR / "HuggingFace" / "openbookqa.jsonl"},
}

# 各实验使用的数据集子集
# 电力域优先，通用域补充
POWER_DATASETS   = [d for d,v in DATASETS.items() if v["domain"]=="power"]
GENERAL_DATASETS = [d for d,v in DATASETS.items() if v["domain"]=="general"]
ALL_DATASETS     = POWER_DATASETS + GENERAL_DATASETS

EXP_DATASETS = {
    "exp1": ALL_DATASETS,   # 单模型基线：全部14个
    "exp2": ALL_DATASETS,   # 主对比：全部14个
    "exp3": ALL_DATASETS,   # 消融：全部（但样本数减半）
    "exp4": ["elecbench_general", "sst2"],
    "exp5": list(DATASETS.keys()),
    "exp6": ["elecbench_general", "elecbench_dispatch", "hai",
             "sst2", "boolq", "arc_easy"],
    "exp7_train": ["elecbench_general", "elecbench_monitoring",
                   "elecbench_dispatch", "elecbench_blackstart", "pqd", "hai"],
    "exp7_test":  ["sst2", "cola", "boolq", "rte"],
    "exp8": ["elecbench_general", "hai", "pqd"],
}

# Exp-6 异构 vs 同构配置
HETERO_CONFIGS = {
    "homo_same":    ["qwen2.5:1.5b", "qwen2.5:1.5b", "qwen2.5:1.5b", "qwen2.5:1.5b"],
    "homo_qwen":    ["qwen2.5:1.5b", "qwen2.5:3b",   "qwen2.5:14b",  "qwen2.5:3b"],
    "hetero_ours":  ["qwen2.5:1.5b", "gemma2:2b",    "qwen2.5:3b",   "phi4-mini:3.8b"],
    "hetero_large": ["qwen3.5:9b",   "llama3.1:8b",  "qwen2.5:14b",  "gemma2:2b"],
}

# Exp-4 规模曲线配置
SCALE_CONFIGS = [
    {"n": 1, "agents": ["qwen2.5:1.5b"]},
    {"n": 2, "agents": ["qwen2.5:1.5b", "gemma2:2b"]},
    {"n": 3, "agents": ["qwen2.5:1.5b", "gemma2:2b", "qwen2.5:3b"]},
    {"n": 4, "agents": ["qwen2.5:1.5b", "gemma2:2b", "qwen2.5:3b", "phi4-mini:3.8b"]},
    {"n": 5, "agents": ["qwen2.5:1.5b", "gemma2:2b", "qwen2.5:3b", "phi4-mini:3.8b", "llama3.2:3b"]},
]
