"""外观特征层：用毛色把 track 归并成猫的个体身份。

轨迹缝合只能靠「断点-续点」的时空邻近来接碎片，猫走开几分钟后从别处回来
就无能为力了——那是「跨出现的身份识别」，必须看外观。

本模块对每条 track 采样若干帧、裁到猫身中心区域、算 HSV 色相-饱和度直方图
作为描述子，再做带约束的聚类：
  - 外观足够像 → 同一只猫
  - 但时间上明显重叠的两条 track 绝不合并（同时在场必然是不同的猫）

夜视红外是灰度的，色相无意义，本模块在灰度视频上会自动退化（见 is_grayscale）。
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .track import Track


def is_grayscale(video_path: str, samples: int = 5) -> bool:
    """判断视频是否为灰度/夜视（BGR 三通道几乎相同）。"""
    import cv2

    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    diffs = []
    for i in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (i + 0.5) / samples))
        ok, img = cap.read()
        if not ok:
            continue
        b, g, r = cv2.split(img.astype(np.int16))
        diffs.append((np.abs(b - g).mean() + np.abs(g - r).mean()) / 2)
    cap.release()
    return (float(np.mean(diffs)) if diffs else 0.0) < 3.0


def _descriptor(cap, tr: Track, cfg: Config) -> np.ndarray | None:
    """对一条 track 采样多帧，算平均 HSV 色相-饱和度直方图作为外观描述子。"""
    import cv2

    n = len(tr.t)
    if n == 0:
        return None
    idxs = np.linspace(0, n - 1, min(cfg.appear_samples, n)).round().astype(int)
    hists = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, tr.frame[i])
        ok, frame = cap.read()
        if not ok:
            continue
        h_img, w_img = frame.shape[:2]
        # 只取检测框中心区域，避开背景（地面/垫子）污染毛色
        cw, ch = tr.w[i] * cfg.appear_center_frac, tr.h[i] * cfg.appear_center_frac
        x1 = int(max(0, tr.cx[i] - cw / 2)); x2 = int(min(w_img, tr.cx[i] + cw / 2))
        y1 = int(max(0, tr.cy[i] - ch / 2)); y2 = int(min(h_img, tr.cy[i] + ch / 2))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        crop = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 2D 直方图：色相 x 饱和度。忽略过暗像素（阴影里色相不可靠）
        mask = (hsv[:, :, 2] > 40).astype(np.uint8)
        hist = cv2.calcHist([hsv], [0, 1], mask, [12, 4], [0, 180, 0, 256])
        s = hist.sum()
        if s > 0:
            hists.append((hist / s).flatten())
    if not hists:
        return None
    d = np.mean(hists, axis=0)
    nrm = np.linalg.norm(d)
    return d / nrm if nrm > 0 else d


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    """余弦距离，0=一模一样，1=完全不同。"""
    return float(1.0 - np.dot(a, b))


def group_descriptors(video_path: str, tracks: dict[int, Track], cfg: Config,
                      groups: dict[int, int]) -> dict[int, np.ndarray]:
    """算每个身份组的平均外观描述子（组代表 id -> 描述子）。"""
    import cv2

    cap = cv2.VideoCapture(video_path)
    try:
        per_track = {}
        for tid, tr in tracks.items():
            if len(tr.t) < 2:
                continue
            d = _descriptor(cap, tr, cfg)
            if d is not None:
                per_track[tid] = d
    finally:
        cap.release()

    bucket: dict[int, list[np.ndarray]] = {}
    for tid, d in per_track.items():
        bucket.setdefault(groups.get(tid, tid), []).append(d)

    out = {}
    for root, ds in bucket.items():
        m = np.mean(ds, axis=0)
        n = np.linalg.norm(m)
        out[root] = m / n if n > 0 else m
    return out


def appearance_pairs(video_path: str, tracks: dict[int, Track],
                     cfg: Config) -> list[tuple[float, int, int]]:
    """算出所有「外观足够像」的候选对 (距离, a, b)，按距离从近到远排序。

    只生成候选，不做合并——合并统一交给 track.py 的并查集，配全局并存校验。
    这样缝合和外观走同一套约束，不会像以前那样各算各的再折叠、绕过约束。
    """
    import cv2

    ids = [i for i in sorted(tracks) if len(tracks[i].t) >= 2]
    if not ids:
        return []
    cap = cv2.VideoCapture(video_path)
    try:
        desc = {}
        for i in ids:
            d = _descriptor(cap, tracks[i], cfg)
            if d is not None:
                desc[i] = d
    finally:
        cap.release()

    ids = [i for i in ids if i in desc]
    pairs = []
    for x, a in enumerate(ids):
        for b in ids[x + 1:]:
            d = _dist(desc[a], desc[b])
            if d <= cfg.appear_max_dist:
                pairs.append((d, a, b))
    pairs.sort()
    return pairs


def group_by_appearance(video_path: str, tracks: dict[int, Track],
                        cfg: Config) -> dict[int, int]:
    """（保留给单元测试/独立调用）只按毛色聚类，带并存约束。

    生产路径已改用 track.merge_identities 的统一并查集；这里仅供测试。
    """
    ids = [i for i in sorted(tracks) if len(tracks[i].t) >= 2]
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def overlaps(ga, gb):
        for a in ga:
            for b in gb:
                ov = min(tracks[a].t[-1], tracks[b].t[-1]) - max(tracks[a].t[0], tracks[b].t[0])
                if ov > cfg.stitch_max_overlap_s:
                    return True
        return False

    for d, a, b in appearance_pairs(video_path, tracks, cfg):
        if a not in parent or b not in parent:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        ga = [i for i in ids if find(i) == ra]
        gb = [i for i in ids if find(i) == rb]
        if overlaps(ga, gb):
            continue
        parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}
