"""检测层：封装 YOLO，逐帧输出带 track_id 的猫检测框。

Ultralytics 的 model.track() 内部同时完成检测和跟踪，所以这里一并处理，
track.py 只负责把逐帧结果聚合成每只猫的时序轨迹。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from .config import Config


@dataclass
class Detection:
    track_id: int          # BoT-SORT 分配的持续 id；-1 表示未成功跟踪
    cx: float              # 框中心 x（像素）
    cy: float              # 框中心 y（像素）
    w: float
    h: float
    conf: float


@dataclass
class FrameResult:
    frame_idx: int
    timestamp: float       # 秒
    detections: list[Detection]


class CatDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        # 延迟导入，避免没装 ultralytics 时导入整个包就报错
        from ultralytics import YOLO

        self.model = YOLO(cfg.model_path)

    def track_stream(self, video_path: str) -> Iterator[FrameResult]:
        """流式产出每一（抽样）帧的检测+跟踪结果。"""
        cfg = self.cfg
        fps = self._probe_fps(video_path)

        results = self.model.track(
            source=video_path,
            stream=True,                 # 生成器模式，省内存
            persist=True,                # 跨帧保持 track 状态
            tracker=cfg.tracker,
            classes=[cfg.cat_class],
            conf=cfg.conf,
            iou=cfg.iou,
            imgsz=cfg.imgsz,
            device=cfg.device,
            vid_stride=cfg.frame_stride,
            verbose=False,
        )

        for i, r in enumerate(results):
            frame_idx = i * cfg.frame_stride
            timestamp = frame_idx / fps if fps else 0.0
            dets: list[Detection] = []

            boxes = getattr(r, "boxes", None)
            if boxes is not None and boxes.id is not None:
                xywh = boxes.xywh.cpu().numpy()
                ids = boxes.id.int().cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for (cx, cy, w, h), tid, c in zip(xywh, ids, confs):
                    dets.append(
                        Detection(int(tid), float(cx), float(cy),
                                  float(w), float(h), float(c))
                    )

            yield FrameResult(frame_idx, timestamp, dets)

    @staticmethod
    def _probe_fps(video_path: str) -> float:
        import cv2

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps if fps and fps > 0 else 30.0
