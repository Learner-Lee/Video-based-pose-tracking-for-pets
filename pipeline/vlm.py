"""VLM 零样本细分层：用多模态大模型把规则判不了的粗态细分成具体动作。

处理 rules 层标了 need_vision=True 的区间（首版即粗态"静止"）：
对每个区间采样几帧、裁到该猫的检测框、送 Claude 从候选标签里选一个。
不需要任何训练数据，这就是冷启动的第一轮细粒度标注。
"""
from __future__ import annotations

import base64
import json
from dataclasses import replace

import numpy as np

from .config import Config
from .rules import Interval
from .track import Track


class VLMRefiner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        from .vlm_backends import make_backend

        # 后端可换：Claude 原生，或 OpenAI 兼容接口（通义千问/智谱/豆包/Kimi…）
        self.backend = make_backend(cfg)

    # ---- 帧采样 & 裁剪 ----
    def _sample_indices(self, tr: Track, start: float, end: float) -> list[int]:
        """在 [start,end] 内均匀取 vlm_frames 个采样点的数组下标。"""
        t = np.asarray(tr.t)
        lo = np.searchsorted(t, start, side="left")
        hi = np.searchsorted(t, end, side="right") - 1
        lo = max(0, min(lo, t.size - 1))
        hi = max(lo, min(hi, t.size - 1))
        if hi <= lo:
            return [lo]
        n = min(self.cfg.vlm_frames, hi - lo + 1)
        return list(np.linspace(lo, hi, n).round().astype(int))

    def _crop_b64(self, cap, tr: Track, idx: int) -> str | None:
        """读取该采样点对应的视频帧，裁到外扩后的检测框，返回 base64 JPEG。"""
        import cv2

        frame_no = tr.frame[idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            return None

        h_img, w_img = frame.shape[:2]
        pad = self.cfg.vlm_crop_pad
        cw, ch = tr.w[idx] * pad, tr.h[idx] * pad
        x1 = int(max(0, tr.cx[idx] - cw / 2))
        y1 = int(max(0, tr.cy[idx] - ch / 2))
        x2 = int(min(w_img, tr.cx[idx] + cw / 2))
        y2 = int(min(h_img, tr.cy[idx] + ch / 2))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]

        # 限制长边，控制 token 成本
        long_side = max(crop.shape[:2])
        if long_side > self.cfg.vlm_max_side:
            scale = self.cfg.vlm_max_side / long_side
            crop = cv2.resize(crop, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        return base64.standard_b64encode(buf.tobytes()).decode("utf-8")

    # ---- 单窗分类 ----
    def _classify(self, frames_b64: list[str],
                  labels: list[str] | None = None) -> tuple[str, float, str]:
        return self.backend.classify(frames_b64, labels or self.cfg.static_sublabels)

    @staticmethod
    def _mean_pos(tr: Track, idxs: list[int]) -> tuple[float, float]:
        """窗口内猫的平均中心点，用于 ROI 判定与学习。"""
        return (float(np.mean([tr.cx[i] for i in idxs])),
                float(np.mean([tr.cy[i] for i in idxs])))

    def _windows(self, iv: Interval) -> list[tuple[float, float]]:
        """把长区间切成 vlm_window_s 的窗口。

        粗态「静止」可能长达几百秒，期间猫会换好几个细分动作，
        整段只给一个标签没有意义，必须切窗分别判。
        """
        dur = iv.end - iv.start
        w = self.cfg.vlm_window_s
        if dur <= w:
            return [(iv.start, iv.end)]
        n = int(np.ceil(dur / w))
        edges = np.linspace(iv.start, iv.end, n + 1)
        return [(float(edges[i]), float(edges[i + 1])) for i in range(n)]

    def count_windows(self, intervals: list[Interval]) -> int:
        """预估会送 VLM 的窗口总数（给进度条用）。"""
        return sum(len(self._windows(iv)) for iv in intervals
                   if iv.need_vision and (iv.end - iv.start) >= self.cfg.vlm_min_interval_s)

    # ---- 对外入口 ----
    def refine(self, video_path: str, tracks: dict[int, Track],
               intervals: list[Interval], progress=None) -> tuple[list[Interval], int]:
        """细化 need_vision 区间（长的会切窗分别判）。

        返回 (新的区间列表, 成功细化的窗口数)。长区间会被拆成多个细分区间，
        相邻同标签的窗口会重新合并，所以返回的是一个新列表而非就地修改。
        progress(done, total) 每处理完一个窗口回调一次。
        """
        import cv2

        from .roi_store import LEARNABLE, LearnedROIs

        rois = (LearnedROIs.load(self.cfg.roi_store_path)
                if self.cfg.roi_learn_enabled else None)
        learned = 0
        total_w = self.count_windows(intervals)
        done_w = 0

        cap = cv2.VideoCapture(video_path)
        out: list[Interval] = []
        refined = 0
        try:
            for iv in intervals:
                tr = tracks.get(iv.track_id)
                if (not iv.need_vision or tr is None
                        or (iv.end - iv.start) < self.cfg.vlm_min_interval_s):
                    out.append(iv)
                    continue

                pieces: list[Interval] = []
                for (ws, we) in self._windows(iv):
                    idxs = self._sample_indices(tr, ws, we)
                    frames = []
                    for idx in idxs:
                        b64 = self._crop_b64(cap, tr, idx)
                        if b64:
                            frames.append(b64)
                    done_w += 1
                    if progress:
                        progress(done_w, total_w)
                    if not frames:
                        pieces.append(replace(iv, start=round(ws, 2), end=round(we, 2)))
                        continue

                    # 按位置缩小候选：猫不在学到的食盆区，就不给「进食」这个选项
                    cx, cy = self._mean_pos(tr, idxs)
                    labels = self.cfg.static_sublabels
                    if rois is not None:
                        labels = rois.narrow(labels, cx, cy)

                    try:
                        action, conf, _reason = self._classify(frames, labels)
                    except Exception as e:  # 单窗失败不影响整体，保留粗态
                        print(f"  [VLM] {iv.cat} {ws:.1f}-{we:.1f}s 失败: {e}")
                        pieces.append(replace(iv, start=round(ws, 2), end=round(we, 2)))
                        continue

                    # 高置信度的进食/饮水确认 → 喂给 ROI 学习
                    if (rois is not None and action in LEARNABLE
                            and conf >= self.cfg.roi_learn_min_conf):
                        rois.add(LEARNABLE[action], cx, cy)
                        learned += 1

                    if action == "无法判断":
                        pieces.append(replace(iv, start=round(ws, 2), end=round(we, 2)))
                    else:
                        refined += 1
                        pieces.append(replace(
                            iv, action=action, start=round(ws, 2), end=round(we, 2),
                            confidence=round(conf, 3), need_vision=False, source="vlm"))

                # 相邻同标签窗口合并回长区间
                merged: list[Interval] = []
                for p in pieces:
                    if (merged and merged[-1].action == p.action
                            and merged[-1].need_vision == p.need_vision):
                        merged[-1].end = p.end
                        merged[-1].confidence = round(
                            (merged[-1].confidence + p.confidence) / 2, 3)
                    else:
                        merged.append(p)
                out.extend(merged)
        finally:
            cap.release()

        if rois is not None and learned:
            rois.save()
            ready = [n for n in rois.samples if rois.is_ready(n)]
            print(f"      [ROI] 本次学到 {learned} 个进食/饮水位置样本 → "
                  f"{self.cfg.roi_store_path}"
                  + (f"（{', '.join(ready)} 区域已可用于缩小候选）" if ready else
                     "（样本还不够，暂不参与缩小候选）"))
        return out, refined
