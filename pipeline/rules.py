"""规则层：运动特征 → 每帧动作标签 → 合并成区间。

首版只覆盖"用轨迹/几何就能判"的动作；细粒度视觉动作（舔舐/啃咬/抓挠/
甩头/呕吐/躺趴坐的区分）标记为 need_vision，留给后续 VLM / 视频模型。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .config import Config
from .features import TrackFeatures
from .track import Track


# 规则可判的动作。躺/趴/坐无法靠运动区分，统一先给粗标签 "静止"
IDLE = "静止"        # 躺/趴/坐 的合并态，待视觉细分
WALK = "走动"
PACE = "来回踱步"
RUN = "奔跑"
JUMP = "跳跃/上下楼"
EAT = "进食"
DRINK = "饮水"

# 需要视觉细分的粗态标签集合（导出时标 need_vision=True）
NEED_VISION = {IDLE}


@dataclass
class Interval:
    track_id: int
    cat: str
    action: str
    start: float
    end: float
    confidence: float
    need_vision: bool
    source: str = "rules"      # rules | vlm，标注该区间是谁给的

    def to_dict(self) -> dict:
        return asdict(self)


def _win_frames(feat: TrackFeatures, seconds: float, minimum: int = 2) -> int:
    n = feat.t.size
    span = feat.t[-1] - feat.t[0]
    fs = n / span if span > 0 else 1.0
    return max(minimum, int(round(seconds * fs)))


def _windowed_extent_bl(feat: TrackFeatures, i: int, win: int) -> float:
    """第 i 帧附近窗口内，中心移动的空间跨度（身长归一化）。

    静止时跨度接近 0（只剩检测框抖动），走动/踱步时明显更大。
    """
    lo = max(0, i - win // 2)
    hi = min(feat.t.size, i + win // 2)
    xs, ys = feat.cx[lo:hi], feat.cy[lo:hi]
    if xs.size < 2:
        return 0.0
    body = max(float(np.median(feat.body_px[lo:hi])), 1.0)
    extent = np.hypot(xs.max() - xs.min(), ys.max() - ys.min())
    return float(extent / body)


def _coarse_state(feat: TrackFeatures, cfg: Config) -> np.ndarray:
    """逐帧粗态：0=静止 1=走动 2=奔跑。

    先按平滑速度分档，再用空间跨度护栏把"抖动伪移动"拉回静止。
    """
    speed = feat.speed_bl
    st = np.full(speed.shape, 1, dtype=int)
    st[speed < cfg.v_static] = 0
    st[speed > cfg.v_run] = 2

    win = _win_frames(feat, cfg.static_window_s)
    for i in range(speed.size):
        if st[i] == 1 and _windowed_extent_bl(feat, i, win) < cfg.static_extent_bl:
            st[i] = 0  # 跨度太小 → 实为静止的框抖动
    return st


def _detect_pacing(feat: TrackFeatures, state: np.ndarray, cfg: Config) -> np.ndarray:
    """在"走动"帧上检测来回踱步：滑窗内沿主轴反复往返。

    返回布尔掩码，True 表示该帧属于踱步。
    """
    n = feat.t.size
    mask = np.zeros(n, dtype=bool)
    if n < 3:
        return mask
    fs = n / (feat.t[-1] - feat.t[0]) if (feat.t[-1] - feat.t[0]) > 0 else 1.0
    win = max(3, int(round(cfg.pace_window_s * fs)))

    for i in range(n):
        if state[i] != 1:      # 只在走动态上判踱步
            continue
        lo = max(0, i - win // 2)
        hi = min(n, i + win // 2)
        xs = feat.cx[lo:hi]
        ys = feat.cy[lo:hi]
        if xs.size < 3:
            continue

        # 主轴 = 位移最大的方向（PCA 简化版：直接取方差大的轴）
        pts = np.stack([xs - xs.mean(), ys - ys.mean()], axis=1)
        # 沿最大方差方向投影
        cov = pts.T @ pts
        evals, evecs = np.linalg.eigh(cov)
        axis = evecs[:, -1]
        proj = pts @ axis

        path_len = np.sum(np.abs(np.diff(proj)))
        net = abs(proj[-1] - proj[0])
        # 方向反转次数
        dsign = np.sign(np.diff(proj))
        dsign = dsign[dsign != 0]
        reversals = int(np.sum(np.diff(dsign) != 0)) if dsign.size > 1 else 0

        # 主轴跨度（身长归一化）：滤掉抖动伪踱步
        body = max(float(np.median(feat.body_px[lo:hi])), 1.0)
        extent_bl = (proj.max() - proj.min()) / body

        if (path_len > 1e-3 and net / path_len < cfg.pace_max_net_ratio
                and reversals >= cfg.pace_min_reversals
                and extent_bl >= cfg.pace_min_extent_bl):
            mask[i] = True
    return mask


def _detect_jump(feat: TrackFeatures, cfg: Config) -> np.ndarray:
    """检测跳跃：短窗内垂直位移超过阈值（身长）。

    两个坑（都踩过）：
    1) 必须用「cy 的位移 / 稳定身长基准」，不能用 cy/body_px 逐帧相除——后者
       归一化的是绝对位置，检测框一波动（夜视遮挡时很常见）比值就剧烈变化，
       静止的猫会被凭空判成跳跃。
    2) 俯视斜角机位下，图像 y 轴主要是地面纵深而非高度，走路也会大幅改变 cy。
       所以本函数默认关闭（cfg.jump_enabled=False），跳跃交给 VLM 判。
    """
    n = feat.t.size
    mask = np.zeros(n, dtype=bool)
    if n < 2 or not cfg.jump_enabled:
        return mask
    win = _win_frames(feat, cfg.jump_window_s)

    for i in range(n):
        lo = max(0, i - win // 2)
        hi = min(n, i + win // 2)
        seg = feat.cy[lo:hi]
        if seg.size < 2:
            continue
        # 位移用像素算，再除以窗口内稳定的身长基准（中位数）
        body = max(float(np.median(feat.body_px[lo:hi])), 1.0)
        if (seg.max() - seg.min()) / body >= cfg.jump_min_vertical_bl:
            mask[i] = True
    return mask


def _detect_roi(feat: TrackFeatures, state: np.ndarray, cfg: Config) -> list[str | None]:
    """ROI 行为：低速停留在食盆/水盆区 → 进食/饮水候选。

    固定机位下 ROI 位置不变，这是很强的先验。真正的进食/饮水还需头部下探
    姿态确认（后续姿态模型补），首版先给候选。
    """
    n = feat.t.size
    labels: list[str | None] = [None] * n
    if not cfg.rois:
        return labels
    for i in range(n):
        if state[i] == 2:      # 奔跑时不算
            continue
        for roi in cfg.rois:
            if roi.contains(feat.cx[i], feat.cy[i]):
                if roi.name.lower() in ("food", "食盆", "进食"):
                    labels[i] = EAT
                elif roi.name.lower() in ("water", "水盆", "饮水"):
                    labels[i] = DRINK
                break
    return labels


def _per_frame_labels(tr: Track, feat: TrackFeatures, cfg: Config) -> list[str]:
    state = _coarse_state(feat, cfg)
    pacing = _detect_pacing(feat, state, cfg)
    jumping = _detect_jump(feat, cfg)
    roi = _detect_roi(feat, state, cfg)

    labels: list[str] = []
    for i in range(feat.t.size):
        # 优先级：跳跃 > ROI进食/饮水 > 踱步 > 粗态(静/走/跑)
        if jumping[i]:
            labels.append(JUMP)
        elif roi[i] is not None:
            labels.append(roi[i])
        elif state[i] == 0:
            labels.append(IDLE)
        elif state[i] == 2:
            labels.append(RUN)
        elif pacing[i]:
            labels.append(PACE)
        else:
            labels.append(WALK)
    return labels


def _labels_to_intervals(tr: Track, feat: TrackFeatures,
                         labels: list[str], cfg: Config) -> list[Interval]:
    """游程编码 + 短段清理 + 同标签合并 → 区间列表。"""
    t = feat.t
    n = len(labels)
    if n == 0:
        return []

    # 1) 游程编码成 (label, start_idx, end_idx)
    runs: list[list] = []
    for i, lab in enumerate(labels):
        if runs and runs[-1][0] == lab:
            runs[-1][2] = i
        else:
            runs.append([lab, i, i])

    # 2) 丢弃过短段：并入较长的相邻段
    def seg_dur(r):
        return t[r[2]] - t[r[1]]

    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k, r in enumerate(runs):
            if seg_dur(r) >= cfg.min_action_duration_s:
                continue
            # 选更长的邻居吸收
            left = runs[k - 1] if k > 0 else None
            right = runs[k + 1] if k < len(runs) - 1 else None
            if left and (not right or seg_dur(left) >= seg_dur(right)):
                left[2] = r[2]
                runs.pop(k)
            elif right:
                right[1] = r[1]
                runs.pop(k)
            changed = True
            break

    # 3) 合并相邻同标签（清理后可能相邻同名）
    merged: list[list] = []
    for r in runs:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(r)

    # 4) 兜底：丢掉仍然过短的段。
    #    步骤 2 的 while 条件是 len(runs)>1，所以「整条 track 只有一个 run」时
    #    再短也清理不掉，会漏出 0.1s 级的垃圾区间。这里做最后一道过滤。
    merged = [r for r in merged if (t[r[2]] - t[r[1]]) >= cfg.min_action_duration_s]

    # 5) 转 Interval，置信度用该段平均检测置信度
    conf_arr = tr.as_arrays()["conf"]
    intervals: list[Interval] = []
    for lab, i0, i1 in merged:
        seg_conf = float(np.mean(conf_arr[i0:i1 + 1])) if i1 >= i0 else 0.0
        intervals.append(Interval(
            track_id=tr.track_id,
            cat=tr.display_name,
            action=lab,
            start=round(float(t[i0]), 2),
            end=round(float(t[i1]), 2),
            confidence=round(seg_conf, 3),
            need_vision=lab in NEED_VISION,
        ))
    return intervals


def label_track(tr: Track, feat: TrackFeatures, cfg: Config) -> list[Interval]:
    labels = _per_frame_labels(tr, feat, cfg)
    return _labels_to_intervals(tr, feat, labels, cfg)
