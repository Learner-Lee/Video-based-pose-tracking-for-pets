"""运动特征层：从轨迹计算每帧的运动学特征。

所有位移都用检测框长边（身长代理）归一化成"身长/秒"，对镜头远近稳定。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .track import Track


@dataclass
class TrackFeatures:
    t: np.ndarray            # 时间戳
    speed_bl: np.ndarray     # 平滑后的速度（身长/秒）
    vy_bl: np.ndarray        # 垂直速度（身长/秒，向上为正）
    body_px: np.ndarray      # 每帧身长（像素）
    cx: np.ndarray
    cy: np.ndarray


def _body_size(w: np.ndarray, h: np.ndarray, mode: str) -> np.ndarray:
    if mode == "diag":
        return np.sqrt(w * w + h * h)
    if mode == "width":
        return np.maximum(w, 1.0)
    return np.maximum(w, h)  # long_side


def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    """居中滑动平均，边缘用 'edge' 填充避免衰减。"""
    if win <= 1 or x.size == 0:
        return x
    win = min(win, x.size)
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    kernel = np.ones(win) / win
    return np.convolve(xp, kernel, mode="same")[pad:pad + x.size]


def compute_features(tr: Track, cfg: Config) -> TrackFeatures:
    a = tr.as_arrays()
    t, cx, cy = a["t"], a["cx"], a["cy"]
    body = _body_size(a["w"], a["h"], cfg.body_size_use)

    n = t.size
    if n < 2:
        z = np.zeros(n)
        return TrackFeatures(t=t, speed_bl=z, vy_bl=z.copy(),
                             body_px=body, cx=cx, cy=cy)

    dt = np.diff(t)
    dt[dt <= 0] = 1e-6  # 防除零（重复时间戳）

    # 逐帧位移（像素）→ 用相邻两帧身长均值归一化
    dx = np.diff(cx)
    dy = np.diff(cy)
    body_mid = (body[:-1] + body[1:]) / 2.0
    body_mid = np.maximum(body_mid, 1.0)

    disp_bl = np.sqrt(dx * dx + dy * dy) / body_mid
    speed = disp_bl / dt                       # 身长/秒
    # 图像 y 轴向下为正，取负得到"向上为正"
    vy = (-dy / body_mid) / dt

    # 对齐回 n 个采样点（首帧补第一个差分值）
    speed = np.concatenate([[speed[0]], speed])
    vy = np.concatenate([[vy[0]], vy])

    # 平滑：窗口按秒换算成帧数
    fs = n / (t[-1] - t[0]) if (t[-1] - t[0]) > 0 else 1.0
    win = max(1, int(round(cfg.smooth_window_s * fs)))
    speed = _moving_average(speed, win)

    return TrackFeatures(t=t, speed_bl=speed, vy_bl=vy,
                         body_px=body, cx=cx, cy=cy)
