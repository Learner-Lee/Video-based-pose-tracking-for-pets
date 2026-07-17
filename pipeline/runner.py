"""端到端预标注编排，做成生成器，边跑边吐进度。

CLI（run.py）和 Web（app.py）共用这一套，避免两处重复编排逻辑。
生成器每步 yield 一个 dict：
    {"stage": "detect"|"vlm"|..., "done": int, "total": int, "msg": str}
最后 yield：
    {"done_all": True, "report": {...}, "out": path, "n_intervals": int}
"""
from __future__ import annotations

import json
import time

from . import (
    Config, ROI, CatDetector, build_tracks, id_switch_report,
    compute_features, label_track, export, get_vlm_refiner,
)


def parse_rois(spec: str | None) -> list[ROI]:
    rois: list[ROI] = []
    if not spec:
        return rois
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        name, coords = item.split(":")
        x1, y1, x2, y2 = (int(v) for v in coords.split(","))
        rois.append(ROI(name.strip(), x1, y1, x2, y2))
    return rois


def build_config(model="yolo11x.pt", stride=2, device=None, roi=None,
                 vlm_provider="anthropic", vlm_model=None, vlm_base_url=None) -> Config:
    cfg = Config(model_path=model, frame_stride=stride, device=device,
                 rois=parse_rois(roi))
    cfg.vlm_provider = vlm_provider
    cfg.vlm_base_url = vlm_base_url
    if vlm_provider != "anthropic":
        from .vlm_backends import PROVIDERS
        if vlm_provider not in PROVIDERS:
            raise ValueError(f"未知厂商 {vlm_provider}")
        _url, dmodel, denv = PROVIDERS[vlm_provider]
        cfg.vlm_model = vlm_model or dmodel
        cfg.vlm_api_key_env = denv
    elif vlm_model:
        cfg.vlm_model = vlm_model
    return cfg


def _frame_total(video_path: str, stride: int) -> int:
    import cv2
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    return max(1, n // max(1, stride))


def run_pipeline(video_path: str, cfg: Config, do_vlm: bool, out_path: str):
    """跑完整流水线，生成器形式流式吐进度。"""
    t0 = time.time()

    # 1) 检测 + 跟踪（最耗时，按帧报进度）
    total = _frame_total(video_path, cfg.frame_stride)
    yield {"stage": "detect", "done": 0, "total": total, "msg": "加载模型…"}
    detector = CatDetector(cfg)

    # track_stream 是生成器；为了边消费边报进度，手动迭代累积后再交给 build_tracks。
    frames = []
    for i, fr in enumerate(detector.track_stream(video_path)):
        frames.append(fr)
        if i % 10 == 0:
            yield {"stage": "detect", "done": i, "total": total,
                   "msg": f"检测+跟踪 {i}/{total} 帧"}

    yield {"stage": "identity", "done": 0, "total": 1, "msg": "聚合轨迹 + 身份归并（缝合/毛色）…"}
    tracks = build_tracks(iter(frames), cfg, video_path=video_path)
    report = id_switch_report(tracks, cfg)

    # 2) 规则标注
    yield {"stage": "rules", "done": 0, "total": 1, "msg": "特征 + 规则标注…"}
    all_intervals = []
    for tid, tr in tracks.items():
        if tr.as_arrays()["t"].size < 2 or tr.duration < cfg.min_track_duration_s:
            continue
        feat = compute_features(tr, cfg)
        all_intervals.extend(label_track(tr, feat, cfg))
    all_intervals.sort(key=lambda iv: (iv.start, iv.track_id))

    # 3) VLM 细分（可选，按窗口报进度）
    if do_vlm:
        refiner = get_vlm_refiner(cfg)
        total_w = refiner.count_windows(all_intervals)
        yield {"stage": "vlm", "done": 0, "total": total_w,
               "msg": f"VLM 细分 0/{total_w} 窗口（{cfg.vlm_model}）"}
        # refine 的回调不能直接 yield（不在生成器栈里），所以用后台线程跑 refine，
        # 回调只写共享盒子，主线程轮询盒子对外 yield 进度。
        prog_box = {"done": 0, "total": total_w}

        def on_prog(done, tot):
            prog_box["done"] = done
            prog_box["total"] = tot

        # 用线程跑 refine，主线程轮询 prog_box 报进度
        import threading
        result_box = {}

        def work():
            result_box["r"] = refiner.refine(video_path, tracks, all_intervals, progress=on_prog)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        while th.is_alive():
            th.join(timeout=0.5)
            yield {"stage": "vlm", "done": prog_box["done"], "total": prog_box["total"],
                   "msg": f"VLM 细分 {prog_box['done']}/{prog_box['total']} 窗口"}
        all_intervals, _n = result_box["r"]
        all_intervals.sort(key=lambda iv: (iv.start, iv.track_id))

    # 4) 导出
    yield {"stage": "export", "done": 0, "total": 1, "msg": "导出结果…"}
    fps = CatDetector._probe_fps(video_path)
    report["elapsed_s"] = round(time.time() - t0, 1)
    export.to_json(all_intervals, out_path, meta={
        "video": video_path, "fps": fps, "id_report": report,
        "elapsed_s": report["elapsed_s"],
    }, tracks=tracks)

    yield {"done_all": True, "report": report, "out": out_path,
           "n_intervals": len(all_intervals)}
