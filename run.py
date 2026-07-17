"""端到端跑一条视频，输出区间标注 JSON（命令行）。

Web 界面见 app.py。二者共用 pipeline/runner.py 的编排逻辑。

用法：
    python run.py 视频.mp4 --out result.json
    python run.py 视频.mp4 --vlm --vlm-provider qwen --out result.json
"""
from __future__ import annotations

import argparse

from pipeline.runner import build_config, run_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="猫咪动作预标注")
    ap.add_argument("video")
    ap.add_argument("--out", default="result.json")
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--stride", type=int, default=2, help="抽帧间隔")
    ap.add_argument("--device", default=None, help="mps / cpu / 0")
    ap.add_argument("--roi", default=None,
                    help='食盆/水盆区，如 "food:100,200,300,400;water:500,200,650,340"')
    ap.add_argument("--vlm", action="store_true", help="用多模态大模型细分粗态")
    ap.add_argument("--vlm-provider", default="anthropic",
                    help="anthropic | qwen | glm | doubao | kimi | stepfun | siliconflow")
    ap.add_argument("--vlm-model", default=None)
    ap.add_argument("--vlm-base-url", default=None)
    args = ap.parse_args()

    cfg = build_config(model=args.model, stride=args.stride, device=args.device,
                       roi=args.roi, vlm_provider=args.vlm_provider,
                       vlm_model=args.vlm_model, vlm_base_url=args.vlm_base_url)

    last_stage = None
    for ev in run_pipeline(args.video, cfg, args.vlm, args.out):
        if ev.get("done_all"):
            r = ev["report"]
            print(f"\n完成：{ev['n_intervals']} 个区间 -> {ev['out']}")
            print("ID 体检:", r.get("hint", ""))
            print(f"  同时在场下界 {r.get('max_concurrent_tracks')} · "
                  f"最终身份 {r.get('final_identities')} · 用时 {r.get('elapsed_s')}s")
        elif ev["stage"] != last_stage or ev.get("done", 0) % 50 == 0:
            last_stage = ev["stage"]
            print(f"[{ev['stage']}] {ev['msg']}")


if __name__ == "__main__":
    main()
