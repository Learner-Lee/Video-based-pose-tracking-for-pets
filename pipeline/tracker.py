"""SAM2 视频追踪：给起止两个框，自动补出中间每一帧。

为什么不用线性插值：
  插值假设猫「匀速走直线」。实测中猫会加速、停顿、拐弯，还会趴下把身子伸长
  （检测框从 139x125 变成 289x136）——插值对这些一概无能为力。
  SAM2 是像素级掩码传播，形变也跟得住。

为什么要「结束框」：
  单目标跟踪只给起始提示时会越追越飘。SAM2 支持在多个帧上加提示，
  结束框就是消除漂移的锚点——这正是用户要的交互方式。

速度：SAM2-tiny 在 MPS 上约 1.5 fps。所以默认对帧做抽样追踪（track_stride），
      再在抽样点之间插值——猫在 0.3 秒内的运动足够平滑，几乎不损精度，却快数倍。
"""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np


class SAM2Tracker:
    _predictor = None      # 进程内复用，避免每次请求重新加载模型（加载要 ~10s+）

    def __init__(self, model: str = "facebook/sam2.1-hiera-tiny", device: str = "mps"):
        self.model, self.device = model, device

    def _get(self):
        if SAM2Tracker._predictor is None:
            from sam2.sam2_video_predictor import SAM2VideoPredictor

            SAM2Tracker._predictor = SAM2VideoPredictor.from_pretrained(
                self.model, device=self.device)
        return SAM2Tracker._predictor

    @staticmethod
    def _mask_to_box(m: np.ndarray) -> list[float] | None:
        ys, xs = np.nonzero(m)
        if not len(xs):
            return None
        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]   # cx,cy,w,h

    def track(self, video_path: str, t0: float, t1: float,
              box0: list[float], box1: list[float] | None = None,
              track_stride: int = 3, progress=None) -> list[dict]:
        """在 [t0,t1] 区间追踪，返回 [{t, box:[cx,cy,w,h]}, ...]。

        box0/box1 为 [cx,cy,w,h]（视频像素坐标）。box1 可选，给了就作为
        结束锚点一并提示给 SAM2，消除漂移。

        progress(done, total) 每帧回调；返回 False 即中断（用户点了停止）。
        已追踪的部分仍会返回，不至于白等。
        """
        import cv2

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        f0, f1 = int(round(t0 * fps)), int(round(t1 * fps))
        if f1 <= f0:
            cap.release()
            return []

        # SAM2 的 video predictor 要求一个 JPEG 帧目录
        tmp = tempfile.mkdtemp(prefix="sam2_")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            idx_map = []          # 抽样序号 -> 原始帧号
            n = 0
            for i in range(f1 - f0 + 1):
                ok, fr = cap.read()
                if not ok:
                    break
                if i % track_stride == 0:
                    cv2.imwrite(os.path.join(tmp, f"{n:05d}.jpg"), fr)
                    idx_map.append(f0 + i)
                    n += 1
            cap.release()
            if n < 2:
                return []

            def to_xyxy(b):
                cx, cy, w, h = b
                return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float32)

            p = self._get()
            st = p.init_state(video_path=tmp)
            p.add_new_points_or_box(st, frame_idx=0, obj_id=1, box=to_xyxy(box0))
            if box1 is not None:
                # 结束框作为第二个提示 —— SAM2 内部 memory 会同时考虑两端，
                # 这是它比「单向追踪 + 事后拉回」更好的地方。
                p.add_new_points_or_box(st, frame_idx=n - 1, obj_id=1, box=to_xyxy(box1))

            out = []
            done = 0
            for fi, _oids, logits in p.propagate_in_video(st):
                m = (logits[0] > 0).cpu().numpy()[0]
                b = self._mask_to_box(m)
                if b is not None and fi < len(idx_map):
                    out.append({"t": round(idx_map[fi] / fps, 3), "box": [round(x, 1) for x in b]})
                done += 1
                # 回调返回 False = 用户中断。已追踪的部分照样返回，不白等。
                if progress and progress(done, n) is False:
                    break
            out.sort(key=lambda x: x["t"])
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def available() -> tuple[bool, str]:
    try:
        import sam2  # noqa: F401
        return True, "sam2"
    except ImportError:
        return False, "未安装 sam2（pip install sam2）"
