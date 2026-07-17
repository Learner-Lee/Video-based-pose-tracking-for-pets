"""全局配置。

所有阈值都可调；第一版给的是经验默认值，等有了人工纠错数据后，
用真实标注把速度分界、最短持续时间等拟合出来再回填这里。
"""
from __future__ import annotations

from dataclasses import dataclass, field


# COCO 数据集里 "cat" 的类别 id
COCO_CAT_CLASS = 15


@dataclass
class ROI:
    """一个矩形感兴趣区域（像素坐标，左上到右下）。

    固定机位下，食盆/水盆/猫爬架等位置不变，人工框一次即可长期复用。
    """
    name: str          # 语义名，如 "food" / "water"
    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, cx: float, cy: float) -> bool:
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2


@dataclass
class Config:
    # ---- 检测 / 跟踪 ----
    # 夜视红外灰度实测：yolo11n 完全瞎（0 检测），yolo11m 漏检明显，必须用 yolo11x。
    model_path: str = "yolo11x.pt"      # 首版用 COCO 预训练；微调后换成自己的权重
    # 用调过的 BoT-SORT 参数（固定机位/夜视）。见 botsort_yard.yaml 的注释。
    tracker: str = "pipeline/botsort_yard.yaml"
    cat_class: int = COCO_CAT_CLASS
    conf: float = 0.25                  # 夜视下猫常是低对比剪影，阈值放低些
    iou: float = 0.5
    device: str | None = None           # None=自动；"mps"/"cpu"/"0"
    # 实测：放大到 960/1280 反而丢远处小猫，640 召回最好且最快。别想当然调大。
    imgsz: int = 640

    # 抽帧：固定机位下不必逐帧，隔帧能大幅提速。stride=1 表示每帧都处理
    frame_stride: int = 2

    # ---- 运动特征 ----
    # 速度以"身长/秒"为单位（用检测框长边归一化），对镜头远近稳定
    smooth_window_s: float = 0.5        # 速度平滑窗口（秒）
    body_size_use: str = "long_side"    # long_side | diag | width

    # ---- 动作分界（身长/秒）----
    v_static: float = 0.20              # < 此值判为静止态
    v_run: float = 1.30                 # > 此值判为奔跑

    # 抗抖动护栏：一个时间窗内中心移动跨度（身长）小于此值，强制判静止。
    # 静止的猫检测框会有几像素抖动，会被误算成低速移动，用空间跨度压制。
    static_window_s: float = 1.0
    static_extent_bl: float = 0.40

    # 踱步：在窗口内低速移动 + 轨迹往返
    pace_window_s: float = 4.0
    pace_min_reversals: int = 2         # 主轴方向反转次数下限
    pace_max_net_ratio: float = 0.35    # 净位移/路径总长 < 此值 → 原地往返
    pace_min_extent_bl: float = 1.0     # 主轴跨度下限（身长），滤掉抖动伪踱步

    # 跳跃：短时垂直位移（身长）超过阈值
    # 默认关闭：本项目是俯视斜角机位，图像 y 轴主要对应「地面纵深」而非高度，
    # 猫在地上走动就会大幅改变 cy，规则法必然误判成跳跃。跳跃交给 VLM 判。
    # 侧视机位（y 轴≈真实高度）可以打开。
    jump_enabled: bool = False
    jump_window_s: float = 0.6
    jump_min_vertical_bl: float = 0.8

    # ---- ROI 行为（进食/饮水）----
    roi_min_dwell_s: float = 1.5        # 在 ROI 内低速停留时长下限
    rois: list[ROI] = field(default_factory=list)

    # ---- 区间合并 ----
    min_action_duration_s: float = 1.0  # 短于此的动作段并入相邻段/丢弃
    merge_gap_s: float = 0.5            # 同标签间小于此间隔则合并
    # 整条 track 短于此视为检测噪声（夜视误检、一闪而过的影子），整条丢弃
    min_track_duration_s: float = 1.0

    # ---- 轨迹缝合（把被 ID 切换打断的同一只猫接回去）----
    # 依据：一条 track 断、另一条立刻在几乎同一位置续上 = 同一只猫。
    # 只缝时间上不重叠的（重叠说明是同时在场的两只猫，绝不能合并）。
    stitch_enabled: bool = True
    stitch_max_gap_s: float = 3.0      # 断-续时间间隔上限
    stitch_max_dist_bl: float = 2.5    # 断点与续点的距离上限（身长）
    stitch_max_overlap_s: float = 0.5  # 容许的轻微时间重叠（跟踪器交接常见）

    # ---- 外观身份识别（按毛色把 track 归并成个体）----
    # 白天彩色素材才有意义；夜视灰度会自动跳过（见 appearance.is_grayscale）。
    appear_enabled: bool = True
    appear_samples: int = 8         # 每条 track 采样几帧算毛色
    appear_center_frac: float = 0.6  # 只取检测框中心区域，避开背景污染毛色
    # 余弦距离上限，超过就认为是不同的猫。实测（多猫院子 output_016）：
    # 同一只猫两条 track ≤0.13，不同猫 ≥0.19，0.15 卡在中间最干净。
    # 0.25 太松，会把橘白猫和三花猫错并。宁可偏保守（多分几个ID，人工合并很容易）。
    appear_max_dist: float = 0.15
    # 猫咪档案库（开放集识别）：认得的给真名，认不出的标「未知猫N」等人工命名。
    # 院子里除了常驻猫还会来野猫，所以绝不能用固定 N 分类器——见 registry.py。
    registry_path: str = "cats.json"

    # ---- 身份分组（占位）----
    # 首版无法区分个体，只能按花色粗分组。track_id -> 显示名 的映射
    # 后续训练个体分类器后在此接入。
    identity_map: dict[int, str] = field(default_factory=dict)

    # ---- VLM 零样本细分 ----
    # 用多模态大模型把规则判不了的粗态（need_vision）细分成具体动作。
    # 后端可换：anthropic(Claude 原生) 或 OpenAI 兼容接口的国产厂商。
    # 预设厂商见 vlm_backends.PROVIDERS：qwen/glm/doubao/kimi/stepfun/siliconflow
    vlm_provider: str = "anthropic"
    vlm_base_url: str | None = None      # 留空则用厂商预设
    vlm_api_key_env: str | None = None   # 留空则用厂商预设的环境变量名
    vlm_model: str = "claude-opus-4-8"   # 换厂商时会自动切成该厂商的默认视觉模型
    vlm_effort: str = "medium"           # low | medium | high | xhigh | max（仅 Claude）
    vlm_frames: int = 4                  # 每个待细分区间采样的关键帧数
    vlm_crop_pad: float = 1.6            # 裁剪时在检测框基础上的外扩倍数
    vlm_max_side: int = 768             # 裁剪图长边上限（像素），控制 token 成本
    vlm_min_interval_s: float = 0.6      # 短于此的区间不送 VLM（信息不足）
    # 长区间必须切窗口再分类：粗态「静止」可能持续几百秒，期间猫会
    # 躺→坐→舔毛→趴 地换动作，整段只给一个标签毫无意义。
    vlm_window_s: float = 8.0            # 细分窗口长度

    # ---- 自学习 ROI ----
    # 食盆/水盆区域从 VLM 的高置信度确认里自动长出来，无需手工框坐标。
    # 学到后用来缩小 VLM 候选（猫不在食盆区就不可能是「进食」），双向增强。
    roi_learn_enabled: bool = True
    roi_store_path: str = "rois.json"
    roi_learn_min_conf: float = 0.7      # 置信度低于此的确认不用于学习
    roi_pad: float = 60.0                # 判断点是否在区域内时的余量（像素）
    vlm_max_tokens: int = 2048           # 给自适应思考 + 小 JSON 留余量

    # 粗态"静止"可细分到的候选动作（bbox 几乎不动、需细粒度视觉）
    static_sublabels: list[str] = field(default_factory=lambda: [
        "躺姿", "趴姿", "坐姿", "低头嗅闻", "舔舐", "啃咬",
        "抓挠", "甩头", "打滚/翻滚", "呕吐/反流", "进食", "饮水", "无法判断",
    ])
