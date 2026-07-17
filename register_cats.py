"""猫咪档案库管理：把纠错后确认的猫名登记进 cats.json。

开放集闭环：
  1. run.py 跑出预标注，认不出的猫标成「未知猫1/2/…」
  2. 你在 annotate.py 界面里把它改成真名（如「橘猫」「灰虎斑」）
  3. 跑本脚本，从纠错结果里提取该猫的外观原型入库
  4. 下次再跑，这只猫就被自动认出来了；没见过的新野猫仍会标「未知猫N」

用法：
    # 列出档案库里已有的猫
    python register_cats.py --list

    # 从纠错结果里学习（视频 + 纠错后的 json）
    python register_cats.py video/output_019.mp4 result_019.corrected.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pipeline import Config
from pipeline.registry import CatRegistry


def main() -> None:
    ap = argparse.ArgumentParser(description="猫咪档案库管理（开放集个体识别）")
    ap.add_argument("video", nargs="?", help="视频文件")
    ap.add_argument("data", nargs="?", help="人工纠错后的 json")
    ap.add_argument("--registry", default="cats.json")
    ap.add_argument("--list", action="store_true", help="只列出已登记的猫")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = Config(model_path=args.model, device=args.device,
                 registry_path=args.registry)
    reg = CatRegistry.load(args.registry, cfg.appear_max_dist)

    if args.list or not args.video:
        if not reg.cats:
            print(f"档案库 {args.registry} 还是空的。")
            print("先跑 run.py 出预标注 → annotate.py 里给猫命名 → 再跑本脚本学习。")
        else:
            print(f"档案库 {args.registry}（accept_dist={reg.accept_dist}）:")
            for name in reg.known_names:
                print(f"  {name:12s}  {len(reg.cats[name])} 个外观原型")
        return

    if not args.data:
        raise SystemExit("需要提供纠错后的 json：python register_cats.py 视频 纠错.json")
    for p in (args.video, args.data):
        if not os.path.exists(p):
            raise SystemExit(f"找不到文件: {p}")

    from pipeline.appearance import is_grayscale

    if is_grayscale(args.video):
        raise SystemExit("这是夜视灰度视频，没有毛色信息，无法登记外观原型。\n"
                         "请用白天彩色素材建档案库。")

    with open(args.data, encoding="utf-8") as f:
        ivs = json.load(f).get("intervals", [])
    # 只学人工确认过的名字，跳过还没命名的
    named = [iv for iv in ivs if not iv["cat"].startswith(("未知猫", "cat"))]
    if not named:
        raise SystemExit("纠错文件里没有已命名的猫（都还是「未知猫N」或「catN」）。\n"
                         "请先在 annotate.py 界面里把猫改成真名。")

    print(f"[1/3] 重跑检测+跟踪以提取外观：{args.video}")
    from pipeline import CatDetector, build_tracks
    from pipeline.appearance import _descriptor

    det = CatDetector(cfg)
    tracks = build_tracks(det.track_stream(args.video), cfg)

    print("[2/3] 按纠错后的猫名归集外观原型")
    import cv2

    # 必须用 track_id 精确匹配，不能用时间范围！
    # 两只猫同时在场时它们的区间时间完全重叠，按时间匹配会让每只猫都学到
    # 对方的外观原型，档案库直接被污染（曾经踩过：两只猫都被认成同一只）。
    track_name: dict[int, str] = {}
    for iv in named:
        tid = iv.get("track_id")
        if tid is not None and tid >= 0:
            track_name[tid] = iv["cat"]
    if not track_name:
        raise SystemExit("纠错文件里的区间没有可用的 track_id，无法精确归属到猫。")

    cap = cv2.VideoCapture(args.video)
    added: dict[str, int] = {}
    try:
        for tid, tr in tracks.items():
            name = track_name.get(tid)
            if name is None or len(tr.t) < 2:
                continue
            d = _descriptor(cap, tr, cfg)
            if d is not None:
                before = len(reg.cats.get(name, []))
                reg.register(name, d)
                added[name] = added.get(name, 0) + (len(reg.cats[name]) - before)
    finally:
        cap.release()

    reg.save()
    print(f"[3/3] 已写入 {args.registry}")
    for name in reg.known_names:
        n = added.get(name, 0)
        print(f"  {name:12s}  {len(reg.cats[name])} 个原型" + (f"（本次 +{n}）" if n else ""))


if __name__ == "__main__":
    main()
