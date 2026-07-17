"""猫咪动作预标注流水线（第一版：检测 + 跟踪 + 轨迹规则）。"""
from .config import Config, ROI
from .detect import CatDetector
from .track import build_tracks, id_switch_report
from .features import compute_features
from .rules import label_track, Interval
from . import export

__all__ = [
    "Config", "ROI", "CatDetector", "build_tracks", "id_switch_report",
    "compute_features", "label_track", "Interval", "export", "get_vlm_refiner",
]


def get_vlm_refiner(cfg):
    """延迟加载 VLM 细分器（避免没装 anthropic 时导入整个包就报错）。"""
    from .vlm import VLMRefiner

    return VLMRefiner(cfg)
