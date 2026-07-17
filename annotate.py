"""本地人工纠错界面服务器（零第三方依赖）。

用法：
    python annotate.py 视频.mp4 result.json
    python annotate.py 视频.mp4 result.json --port 8000 --out result.corrected.json

浏览器打开 http://localhost:8000：
  - 四条彩色泳道时间轴，与视频联动
  - 点色块改标签 / 拖边界调时间 / 拆分 / 合并 / 删除 / 新建
  - 斜纹块 = 低置信度或待细分，优先纠
  - 「保存纠错」写回 *.corrected.json，可直接用于微调
"""
from __future__ import annotations

import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = os.path.join(HERE, "annotator", "index.html")

# 常见视频容器的 MIME
MIME = {".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
        ".webm": "video/webm", ".avi": "video/x-msvideo"}


def make_handler(video_path: str, data_path: str, out_path: str):
    video_mime = MIME.get(os.path.splitext(video_path)[1].lower(), "video/mp4")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 静默访问日志
            pass

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index"):
                self._send_file(INDEX, "text/html; charset=utf-8")
            elif self.path == "/data":
                with open(data_path, "rb") as f:
                    body = f.read()
                self._send_bytes(body, "application/json; charset=utf-8")
            elif self.path == "/video":
                self._serve_video()
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/save":
                self._save()
            elif self.path == "/track":
                self._track()
            else:
                self.send_error(404)

        def _save(self):
            length = int(self.headers.get("content-length", 0))
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                resp = {"ok": True, "path": os.path.basename(out_path)}
            except Exception as e:  # noqa: BLE001
                resp = {"ok": False, "error": str(e)}
            self._send_bytes(json.dumps(resp).encode(), "application/json")

        def _track(self):
            """SAM2 追踪：流式返回进度，最后一行是结果。

            用流式而非「起任务 + 轮询」：客户端点停止时直接 abort 掉 fetch，
            连接一断，服务端下一次写进度就会 BrokenPipe，据此立即停止追踪。
            不需要任务表、不需要 job id、也不会有僵尸任务。
            """
            length = int(self.headers.get("content-length", 0))
            req = json.loads(self.rfile.read(length))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def emit(obj) -> bool:
                try:
                    self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError):
                    return False        # 客户端断开 = 用户中断

            aborted = {"v": False}

            def prog(done, total):
                if not emit({"progress": {"done": done, "total": total}}):
                    aborted["v"] = True
                    return False
                return True

            try:
                from pipeline.tracker import SAM2Tracker, available

                ok, why = available()
                if not ok:
                    raise RuntimeError(why)
                emit({"progress": {"done": 0, "total": 0, "stage": "加载模型/抽帧"}})
                tr = SAM2Tracker(device=req.get("device", "mps"))
                keys = tr.track(video_path, float(req["t0"]), float(req["t1"]),
                                req["box0"], req.get("box1"),
                                track_stride=int(req.get("stride", 3)), progress=prog)
                if not aborted["v"]:
                    emit({"result": {"ok": True, "keys": keys}})
            except Exception as e:  # noqa: BLE001
                emit({"result": {"ok": False, "error": f"{type(e).__name__}: {e}"}})

        # ---- 视频：支持 HTTP Range，浏览器才能拖动进度条 ----
        def _serve_video(self):
            size = os.path.getsize(video_path)
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            status = 200
            if rng:
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                    status = 206
            end = min(end, size - 1)
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", video_mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(video_path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    remaining -= len(chunk)

        def _send_file(self, path, ctype):
            with open(path, "rb") as f:
                self._send_bytes(f.read(), ctype)

        def _send_bytes(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="猫咪动作纠错界面")
    ap.add_argument("video")
    ap.add_argument("data", help="预标注 result.json")
    ap.add_argument("--out", default=None, help="纠错保存路径（默认 <data>.corrected.json）")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    for p in (args.video, args.data):
        if not os.path.exists(p):
            raise SystemExit(f"找不到文件: {p}")

    out = args.out or (os.path.splitext(args.data)[0] + ".corrected.json")
    handler = make_handler(os.path.abspath(args.video),
                           os.path.abspath(args.data), os.path.abspath(out))
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"纠错界面已启动：http://localhost:{args.port}")
    print(f"  视频: {args.video}")
    print(f"  预标注: {args.data}")
    print(f"  保存到: {out}")
    print("  按 Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
