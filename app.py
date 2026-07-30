"""统一 Web 界面：导入视频 → 预标注 → 人工标注，全在浏览器里。

零第三方依赖（Python 标准库 http.server）。约定：
    video/<name>.mp4              输入视频
    results/<name>.json           预标注结果
    results/<name>.corrected.json 人工纠错结果

用法：
    python app.py            # 打开 http://localhost:8000
    python app.py --port 8080
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(HERE, "video")
RESULT_DIR = os.path.join(HERE, "results")
WEBUI = os.path.join(HERE, "webui")
EDITOR = os.path.join(HERE, "annotator", "index.html")

MIME = {".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
        ".webm": "video/webm", ".avi": "video/x-msvideo"}
# 能被 <video> 直接播的容器就服务这些 MIME；其它上传时转成 mp4
SERVE_EXT = tuple(MIME)
# 浏览器 <video> 播不了的容器，导入时必须转成 mp4（否则标注界面黑屏）
CONVERT_EXT = (".ts", ".mkv", ".avi", ".flv", ".wmv", ".m2ts", ".mts")
# 允许上传的所有后缀
UPLOAD_EXT = SERVE_EXT + CONVERT_EXT

_run_lock = threading.Lock()   # 一次只跑一个预标注，避免抢 GPU


def _have_ffmpeg() -> bool:
    import shutil
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _video_codec(path: str) -> str:
    """ffprobe 取视频流编码名（h264 / hevc / …），失败返回空串。"""
    import subprocess
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name", "-of", "default=nk=1:nw=1", path],
            capture_output=True, text=True, timeout=30)
        return out.stdout.strip().lower()
    except Exception:  # noqa: BLE001
        return ""


def _to_mp4(src: str, dst: str) -> None:
    """转成浏览器友好的 mp4。H.264 只 remux（秒级、无损）；其它重编码。"""
    import subprocess
    codec = _video_codec(src)
    if codec == "h264":
        # 只换容器，视频流不动；音频也 copy（有就带上）
        cmd = ["ffmpeg", "-y", "-i", src, "-c", "copy",
               "-movflags", "+faststart", dst]
    else:
        # H.265/其它 → 重编码为 H.264（慢，但浏览器才能播）
        cmd = ["ffmpeg", "-y", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "23", "-c:a", "aac", "-movflags", "+faststart", dst]
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=1800)


def safe_video(name: str) -> str | None:
    """把 ?v= 解析成实际视频路径，只允许 video/ 下已存在的文件。"""
    if not name:
        return None
    base = os.path.basename(unquote(name))
    p = os.path.join(VIDEO_DIR, base)
    return p if os.path.exists(p) else None


def result_path(video_name: str, corrected=False) -> str:
    stem = os.path.splitext(os.path.basename(video_name))[0]
    suf = ".corrected.json" if corrected else ".json"
    return os.path.join(RESULT_DIR, stem + suf)


def list_videos() -> list[dict]:
    os.makedirs(VIDEO_DIR, exist_ok=True)
    out = []
    for f in sorted(os.listdir(VIDEO_DIR)):
        if not f.lower().endswith(SERVE_EXT):   # 目录里只会有转好的可播文件
            continue
        p = os.path.join(VIDEO_DIR, f)
        out.append({
            "name": f,
            "size_mb": round(os.path.getsize(p) / 1e6, 1),
            "has_result": os.path.exists(result_path(f)),
            "has_corrected": os.path.exists(result_path(f, corrected=True)),
        })
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    # ---------- 路由 ----------
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        v = (q.get("v") or [None])[0]
        if u.path in ("/", "/index.html"):
            self._file(os.path.join(WEBUI, "home.html"), "text/html; charset=utf-8")
        elif u.path == "/editor":
            self._file(EDITOR, "text/html; charset=utf-8")
        elif u.path == "/api/videos":
            self._json({"videos": list_videos()})
        elif u.path == "/video":
            self._serve_video(safe_video(v))
        elif u.path == "/data":
            self._serve_data(v)
        else:
            self.send_error(404)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        v = (q.get("v") or [None])[0]
        if u.path == "/api/upload":
            self._upload((q.get("name") or [None])[0])
        elif u.path == "/api/import_result":
            self._import_result(v)
        elif u.path == "/api/run":
            self._run(v, q)
        elif u.path == "/save":
            self._save(v)
        elif u.path == "/track":
            self._track(v)
        else:
            self.send_error(404)

    # ---------- 数据 ----------
    def _serve_data(self, v):
        vp = safe_video(v)
        if not vp:
            self.send_error(404); return
        # 有纠错结果就加载纠错版（可续标），否则加载预标注
        rp = result_path(v, corrected=True)
        if not os.path.exists(rp):
            rp = result_path(v)
        if not os.path.exists(rp):
            self._json({"meta": {}, "intervals": [], "tracks": {}}); return
        with open(rp, "rb") as f:
            self._bytes(f.read(), "application/json; charset=utf-8")

    def _save(self, v):
        vp = safe_video(v)
        if not vp:
            self.send_error(404); return
        raw = self.rfile.read(int(self.headers.get("content-length", 0)))
        try:
            os.makedirs(RESULT_DIR, exist_ok=True)
            with open(result_path(v, corrected=True), "w", encoding="utf-8") as f:
                json.dump(json.loads(raw), f, ensure_ascii=False, indent=2)
            self._json({"ok": True, "path": os.path.basename(result_path(v, corrected=True))})
        except Exception as e:  # noqa: BLE001
            self._json({"ok": False, "error": str(e)})

    def _import_result(self, v):
        """导入一份预标注/纠错 JSON，配对到已有视频，直接可标注。"""
        vp = safe_video(v)
        if not vp:
            self._json({"ok": False, "error": "请先导入对应视频"}); return
        raw = self.rfile.read(int(self.headers.get("content-length", 0)))
        try:
            data = json.loads(raw)
            # 带 corrected 标记的存成 .corrected.json（首页显示「已纠错」），
            # 否则当预标注存成 .json（显示「已预标注」）。语义与状态一致。
            corrected = bool((data.get("meta") or {}).get("corrected"))
            os.makedirs(RESULT_DIR, exist_ok=True)
            with open(result_path(v, corrected=corrected), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self._json({"ok": True, "corrected": corrected,
                        "n": len(data.get("intervals", []))})
        except Exception as e:  # noqa: BLE001
            self._json({"ok": False, "error": f"不是有效的标注 JSON：{e}"})

    def _upload(self, name):
        if not name or not name.lower().endswith(UPLOAD_EXT):
            self._json({"ok": False, "error": "支持 .mp4/.mov/.webm 及 .ts/.mkv/.avi 等"}); return
        base = os.path.basename(unquote(name))
        ext = os.path.splitext(base)[1].lower()
        os.makedirs(VIDEO_DIR, exist_ok=True)
        need_convert = ext in CONVERT_EXT
        if need_convert and not _have_ffmpeg():
            self._json({"ok": False, "error": f"{ext} 需要转码，但没装 ffmpeg（brew install ffmpeg）"})
            return

        # 需要转码的先落到临时文件，转完再删；否则直接写目标
        tmp = os.path.join(VIDEO_DIR, ".uploading_" + base) if need_convert \
            else os.path.join(VIDEO_DIR, base)
        n = int(self.headers.get("content-length", 0))
        try:
            with open(tmp, "wb") as f:
                remaining = n
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            if need_convert:
                final = os.path.join(VIDEO_DIR, os.path.splitext(base)[0] + ".mp4")
                _to_mp4(tmp, final)          # H.264→秒级 remux；其它→重编码
                os.remove(tmp)
                self._json({"ok": True, "name": os.path.basename(final), "converted": True})
            else:
                self._json({"ok": True, "name": base})
        except Exception as e:  # noqa: BLE001
            if os.path.exists(tmp) and need_convert:
                os.remove(tmp)
            self._json({"ok": False, "error": str(e)})

    # ---------- 预标注（流式进度）----------
    def _run(self, v, q):
        vp = safe_video(v)
        if not vp:
            self.send_error(404); return
        do_vlm = (q.get("vlm") or ["0"])[0] == "1"
        provider = (q.get("provider") or ["anthropic"])[0]
        model = (q.get("model") or [None])[0]
        device = (q.get("device") or ["mps"])[0]
        stride = int((q.get("stride") or ["2"])[0])

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(obj):
            try:
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        if not _run_lock.acquire(blocking=False):
            emit({"error": "已有预标注在运行，请等它结束"}); return
        try:
            from pipeline.runner import build_config, run_pipeline
            cfg = build_config(model=model or "yolo11x.pt", stride=stride, device=device,
                               vlm_provider=provider,
                               vlm_model=(model if provider != "anthropic" else None))
            os.makedirs(RESULT_DIR, exist_ok=True)
            out = result_path(v)
            for ev in run_pipeline(vp, cfg, do_vlm, out):
                if not emit(ev):
                    return       # 客户端断开
        except Exception as e:  # noqa: BLE001
            emit({"error": f"{type(e).__name__}: {e}"})
        finally:
            _run_lock.release()

    # ---------- SAM2 追踪（复用 annotate 的逻辑）----------
    def _track(self, v):
        vp = safe_video(v)
        if not vp:
            self.send_error(404); return
        req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.end_headers()

        def emit(obj):
            try:
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                self.wfile.flush(); return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        aborted = {"v": False}

        def prog(done, total):
            if not emit({"progress": {"done": done, "total": total}}):
                aborted["v"] = True; return False
            return True

        try:
            from pipeline.tracker import SAM2Tracker, available
            ok, why = available()
            if not ok:
                raise RuntimeError(why)
            emit({"progress": {"done": 0, "total": 0, "stage": "加载模型/抽帧"}})
            tr = SAM2Tracker(device=req.get("device", "mps"))
            keys = tr.track(vp, float(req["t0"]), float(req["t1"]),
                            req["box0"], req.get("box1"),
                            track_stride=int(req.get("stride", 3)), progress=prog)
            if not aborted["v"]:
                emit({"result": {"ok": True, "keys": keys}})
        except Exception as e:  # noqa: BLE001
            emit({"result": {"ok": False, "error": f"{type(e).__name__}: {e}"}})

    # ---------- 视频（Range）----------
    def _serve_video(self, path):
        if not path:
            self.send_error(404); return
        mime = MIME.get(os.path.splitext(path)[1].lower(), "video/mp4")
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        start, end, status = 0, size - 1, 200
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
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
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

    # ---------- 小工具 ----------
    def _file(self, path, ctype):
        try:
            with open(path, "rb") as f:
                self._bytes(f.read(), ctype)
        except FileNotFoundError:
            self.send_error(404)

    def _json(self, obj):
        self._bytes(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _bytes(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser(description="猫咪动作标注 Web 界面")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"猫咪动作标注界面：http://localhost:{args.port}")
    print(f"  视频目录: {VIDEO_DIR}")
    print(f"  结果目录: {RESULT_DIR}")
    print("  Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
