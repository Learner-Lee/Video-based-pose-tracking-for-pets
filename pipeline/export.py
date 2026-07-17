"""导出层：区间列表 → JSON（自有格式 + Label Studio 预标注格式）。"""
from __future__ import annotations

import json

from .rules import Interval


def tracks_payload(tracks: dict) -> dict:
    """把每帧检测框导出给纠错界面画框用。

    没有这个，人在视频里根本分不清哪只是橘猫、哪只是灰虎斑，
    只能靠泳道猜——标注体验会很差。
    """
    out = {}
    for tid, tr in tracks.items():
        if len(tr.t) < 2:
            continue
        out[str(tid)] = {
            "cat": tr.display_name,
            # 压成并列数组而非对象数组，体积小很多
            "t": [round(float(x), 2) for x in tr.t],
            "box": [[round(float(a)), round(float(b)), round(float(c)), round(float(d))]
                    for a, b, c, d in zip(tr.cx, tr.cy, tr.w, tr.h)],
        }
    return out


def to_json(intervals: list[Interval], out_path: str, meta: dict | None = None,
            tracks: dict | None = None) -> None:
    """自有结构化格式，人工纠错工具/后续微调都从这里读。"""
    data = {
        "meta": meta or {},
        "intervals": [iv.to_dict() for iv in intervals],
    }
    if tracks:
        data["tracks"] = tracks_payload(tracks)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def to_label_studio(intervals: list[Interval], out_path: str,
                    video_url: str, fps: float) -> None:
    """Label Studio 视频时间轴预标注格式（predictions）。

    导入后人工只需修正区间边界、改错标签、合并/拆分 ID。
    """
    labels = sorted({iv.action for iv in intervals})
    regions = []
    for i, iv in enumerate(intervals):
        regions.append({
            "id": f"region_{i}",
            "type": "timelinelabels",
            "from_name": "action",
            "to_name": "video",
            "value": {
                "ranges": [{"start": iv.start, "end": iv.end}],
                "timelinelabels": [iv.action],
            },
            "score": iv.confidence,
            "meta": {"track_id": iv.track_id, "cat": iv.cat,
                     "need_vision": iv.need_vision, "source": iv.source},
        })

    task = [{
        "data": {"video": video_url},
        "predictions": [{
            "model_version": "rules_v1",
            "result": regions,
        }],
    }]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(task, f, ensure_ascii=False, indent=2)
    _ = labels  # 标签集合可用于生成 labeling config，此处留存
