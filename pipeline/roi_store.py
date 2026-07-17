"""自学习 ROI：让食盆/水盆区域从 VLM 的确认里自己长出来。

固定机位下食盆位置不变，但手工框坐标既麻烦又只是目测。
更好的办法是：每当 VLM 高置信度确认「进食」，就记下当时猫的位置；
攒够样本后，食盆区域自动从数据里浮现——它天然贴合猫实际吃饭的位置。

学到的 ROI 有两个用途：
  1. 缩小 VLM 候选：猫不在食盆区时，候选标签里直接删掉「进食/饮水」，
     VLM 就不可能把别处误判成进食（提高准确率）
  2. 规则直判：置信度够高时可以完全跳过 VLM（省钱，但区分力弱——
     见 README 的取舍说明）

样本用分位数聚成框，天然抗离群点（偶尔的误判不会把框撑大）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

# 哪些动作会喂给 ROI 学习
LEARNABLE = {"进食": "food", "饮水": "water"}


@dataclass
class LearnedROIs:
    path: str
    # {区域名: [[cx, cy], ...]}  确认事件发生时猫的中心点
    samples: dict[str, list[list[float]]] = field(default_factory=dict)
    min_samples: int = 5      # 少于此不足以定框，不参与缩小候选
    pct: float = 5.0          # 剔除离群点后再取 5~95 分位聚框
    mad_k: float = 4.0        # 离群判据：偏离中位数超过 mad_k×MAD 即剔除
    # MAD 下限必须是「猫体型」量级。猫在一个位置连吃 95 秒时 MAD≈2px，
    # 若下限只有 8px，几十像素外的真实进食位置会被当离群点剔掉，
    # 框最后缩成 5×6 像素（实测踩过）。猫身长约 60~100px，故取 60。
    mad_floor: float = 60.0
    # 空间去重：同一顿饭的连续窗口会产出几乎相同的点，
    # 它们是「1 次观测重复 N 遍」而非 N 次独立观测，会虚假压缩框。
    dedup_px: float = 15.0
    max_samples: int = 500

    @classmethod
    def load(cls, path: str) -> "LearnedROIs":
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return cls(path=path, samples=d.get("samples", {}),
                       min_samples=d.get("min_samples", 5))
        return cls(path=path)

    def save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"min_samples": self.min_samples,
                       "boxes": {k: self.box(k) for k in self.samples},
                       "samples": self.samples}, f, ensure_ascii=False, indent=2)

    def add(self, name: str, cx: float, cy: float) -> None:
        """记一个确认位置。跟已有点太近的跳过（同一顿饭的重复观测）。"""
        s = self.samples.setdefault(name, [])
        for px, py in s:
            if abs(px - cx) < self.dedup_px and abs(py - cy) < self.dedup_px:
                return
        s.append([round(float(cx), 1), round(float(cy), 1)])
        if len(s) > self.max_samples:
            del s[0]

    def box(self, name: str) -> list[float] | None:
        """把样本点聚成矩形；样本不够时返回 None。

        先用 MAD（中位数绝对偏差）剔除离群点，再取分位数聚框。
        只用分位数是不够的：样本量少时（比如 7 个）5 分位几乎等于最小值，
        一次 VLM 误判就能把框撑大好几倍（实测踩过）。MAD 有 50% 崩溃点，
        少量误判撼动不了它。
        """
        s = self.samples.get(name, [])
        if len(s) < self.min_samples:
            return None
        a = np.asarray(s, dtype=float)

        med = np.median(a, axis=0)
        mad = np.median(np.abs(a - med), axis=0)
        # 下限取猫体型量级：样本高度集中时 MAD≈0，下限太小会把真实位置误剔
        scale = np.maximum(mad * self.mad_k, self.mad_floor)
        inlier = np.all(np.abs(a - med) <= scale, axis=1)
        if inlier.sum() < self.min_samples:
            inlier = np.ones(len(a), dtype=bool)   # 剔太狠就退回全量
        a = a[inlier]

        x1, y1 = np.percentile(a, self.pct, axis=0)
        x2, y2 = np.percentile(a, 100 - self.pct, axis=0)
        return [float(x1), float(y1), float(x2), float(y2)]

    def contains(self, name: str, cx: float, cy: float, pad: float = 60.0) -> bool:
        """点是否落在学到的区域内（pad 给一点余量，猫体型有大小）。"""
        b = self.box(name)
        if b is None:
            return False
        return (b[0] - pad <= cx <= b[2] + pad) and (b[1] - pad <= cy <= b[3] + pad)

    def is_ready(self, name: str) -> bool:
        """样本是否已经够多，可以拿来缩小候选。"""
        return self.box(name) is not None

    def narrow(self, labels: list[str], cx: float, cy: float) -> list[str]:
        """按位置缩小候选标签：猫不在某区域内就删掉对应动作。

        只在该区域样本足够多（is_ready）时才生效——冷启动阶段不干预，
        让 VLM 自由判断以积累样本。
        """
        out = []
        for l in labels:
            region = LEARNABLE.get(l)
            if region and self.is_ready(region) and not self.contains(region, cx, cy):
                continue      # 学到的食盆区在别处，这只猫不可能在进食
            out.append(l)
        return out
