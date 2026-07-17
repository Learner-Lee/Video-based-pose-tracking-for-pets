"""跟踪聚合层：把逐帧检测结果整理成每只猫的时序轨迹。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .config import Config
from .detect import FrameResult


@dataclass
class Track:
    """单只猫（单条 track_id）的完整时序轨迹。"""
    track_id: int
    t: list[float] = field(default_factory=list)      # 时间戳（秒）
    frame: list[int] = field(default_factory=list)
    cx: list[float] = field(default_factory=list)
    cy: list[float] = field(default_factory=list)
    w: list[float] = field(default_factory=list)
    h: list[float] = field(default_factory=list)
    conf: list[float] = field(default_factory=list)

    def as_arrays(self) -> dict[str, np.ndarray]:
        return {
            "t": np.asarray(self.t),
            "frame": np.asarray(self.frame),
            "cx": np.asarray(self.cx),
            "cy": np.asarray(self.cy),
            "w": np.asarray(self.w),
            "h": np.asarray(self.h),
            "conf": np.asarray(self.conf),
        }

    @property
    def duration(self) -> float:
        return (self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    @property
    def display_name(self) -> str:
        return self._name

    _name: str = "?"


def build_tracks(frames: Iterable[FrameResult], cfg: Config,
                 video_path: str | None = None) -> dict[int, Track]:
    """聚合逐帧结果 → {track_id: Track}。

    传入 video_path 时，会在时空缝合之外再按毛色做外观归并（白天彩色素材有效）。
    """
    tracks: dict[int, Track] = {}
    for fr in frames:
        for d in fr.detections:
            tr = tracks.get(d.track_id)
            if tr is None:
                tr = Track(track_id=d.track_id)
                tracks[d.track_id] = tr
            tr.t.append(fr.timestamp)
            tr.frame.append(fr.frame_idx)
            tr.cx.append(d.cx)
            tr.cy.append(d.cy)
            tr.w.append(d.w)
            tr.h.append(d.h)
            tr.conf.append(d.conf)

    assign_identity(tracks, cfg, video_path)
    return tracks


def stitch_tracks(tracks: dict[int, Track], cfg: Config) -> dict[int, int]:
    """轨迹缝合：把被 ID 切换打断的同一只猫接回同一身份。

    判据：track A 结束后不久，track B 在几乎同一位置开始 → 同一只猫。
    硬约束：时间上明显重叠的两条 track 绝不合并（那是同时在场的两只猫）。

    返回 {track_id: 身份组代表 track_id}（并查集的根）。
    """
    ids = sorted(tracks.keys())
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)  # 用较小的 track_id 当代表

    if not cfg.stitch_enabled:
        return {i: i for i in ids}

    for _gap, _dist, a, b in stitch_candidates(tracks, cfg):
        if not _concurrent_safe(find, tracks, a, b, cfg.stitch_max_overlap_s):
            continue
        union(a, b)
    return {i: find(i) for i in ids}


def stitch_candidates(tracks: dict[int, Track], cfg: Config) -> list:
    """缝合候选对 (间隔, 距离, a, b)，按间隔从小到大。只生成不合并。"""
    ids = sorted(tracks.keys())
    cands = []
    for a in ids:
        ta = tracks[a]
        for b in ids:
            if a == b:
                continue
            tb = tracks[b]
            gap = tb.t[0] - ta.t[-1]
            if gap < -cfg.stitch_max_overlap_s or gap > cfg.stitch_max_gap_s:
                continue
            body = max((ta.w[-1] + ta.h[-1] + tb.w[0] + tb.h[0]) / 4.0, 1.0)
            dist = float(np.hypot(tb.cx[0] - ta.cx[-1], tb.cy[0] - ta.cy[-1])) / body
            if dist <= cfg.stitch_max_dist_bl:
                cands.append((abs(gap), dist, a, b))
    return sorted(cands)


def _concurrent_safe(find, tracks, a, b, max_ov) -> bool:
    """合并 a、b 所在的两组后，组内不会出现「时间重叠」的一对 track。

    精确到全体成员两两比较（不是用组的包络区间近似）——这是修复
    「桥接 track 把并存的猫串起来」那个 bug 的关键：任何一步合并都必须
    保证结果组里没有同时在场的两条 track。
    """
    ra, rb = find(a), find(b)
    ga = [i for i in tracks if find(i) == ra]
    gb = [i for i in tracks if find(i) == rb]
    for x in ga:
        for y in gb:
            ov = min(tracks[x].t[-1], tracks[y].t[-1]) - max(tracks[x].t[0], tracks[y].t[0])
            if ov > max_ov:
                return False
    return True


def merge_identities(tracks: dict[int, Track], cfg: Config,
                     video_path: str | None) -> dict[int, int]:
    """统一并查集：缝合候选 + 外观候选走同一套全局并存校验，返回 {tid: 组代表}。

    以前是「缝合分组」和「外观分组」各自算完再折叠，折叠时不再校验并存，
    导致一条桥接 track 能把两组并存的猫串成一个 ID（output_016 踩过）。
    现在所有合并都经过 _concurrent_safe 的全体成员校验，从根上杜绝。
    优先级：先应用缝合（时空邻近，最可靠），再应用外观（毛色，较弱）。
    """
    ids = sorted(tracks.keys())
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if cfg.stitch_enabled:
        for _gap, _dist, a, b in stitch_candidates(tracks, cfg):
            if _concurrent_safe(find, tracks, a, b, cfg.stitch_max_overlap_s):
                union(a, b)

    if video_path and cfg.appear_enabled:
        from .appearance import appearance_pairs, is_grayscale
        if not is_grayscale(video_path):
            for _d, a, b in appearance_pairs(video_path, tracks, cfg):
                if a in parent and b in parent and \
                        _concurrent_safe(find, tracks, a, b, cfg.stitch_max_overlap_s):
                    union(a, b)

    return {i: find(i) for i in ids}


def assign_identity(tracks: dict[int, Track], cfg: Config,
                    video_path: str | None = None) -> None:
    """把 track_id 映射成显示名（A/B/C/D 或橘猫、灰虎斑…）。

    两级归并：
      1) 轨迹缝合——接回被 ID 切换打断的碎片（靠断点/续点时空邻近）
      2) 外观归并——按毛色认回「走开后又回来」的同一只猫（需白天彩色素材）
    优先用 config.identity_map 把身份组映射成真名；否则退化为 "cat{组代表 id}"。
    """
    # 缝合 + 外观统一并查集，全程带并存校验（不再各算各的再折叠）
    groups = merge_identities(tracks, cfg, video_path)
    names: dict[int, str] = {}

    if video_path and cfg.appear_enabled:
        from .appearance import group_descriptors, is_grayscale

        if not is_grayscale(video_path):
            # 开放集识别：比对猫咪档案库，认得的给真名，认不出的叫「未知猫N」
            if cfg.registry_path:
                from .registry import CatRegistry

                reg = CatRegistry.load(cfg.registry_path, cfg.appear_max_dist)
                descs = group_descriptors(video_path, tracks, cfg, groups)

                # 每个身份组在档案库里的最佳匹配，按距离从近到远贪心认领
                cands = []
                for root in sorted(set(groups.values())):
                    d = descs.get(root)
                    if d is None:
                        continue
                    name, dist = reg.identify(d)
                    cands.append((dist if name else 1e9, root, name))
                cands.sort()

                # 组内成员的时间范围，用于判断两组是否同时在场
                span: dict[int, tuple[float, float]] = {}
                for root in {c[1] for c in cands}:
                    ms = [tracks[t] for t in tracks if groups.get(t, t) == root and len(tracks[t].t) >= 2]
                    if ms:
                        span[root] = (min(m.t[0] for m in ms), max(m.t[-1] for m in ms))

                taken: dict[str, list[int]] = {}
                unknown = 0
                for _dist, root, name in cands:
                    # 同名冲突检查：同时在场的两只猫绝不能是同一只
                    if name is not None:
                        conflict = False
                        for other in taken.get(name, []):
                            a, b = span.get(root, (0, 0)), span.get(other, (0, 0))
                            if min(a[1], b[1]) - max(a[0], b[0]) > cfg.stitch_max_overlap_s:
                                conflict = True
                                break
                        if conflict:
                            name = None      # 让给距离更近的那组，本组转未知
                    if name is None:
                        unknown += 1
                        name = f"未知猫{unknown}"   # 等人工在纠错界面命名
                    else:
                        taken.setdefault(name, []).append(root)
                    names[root] = name

    for tid, tr in tracks.items():
        root = groups.get(tid, tid)
        tr._name = cfg.identity_map.get(root) or names.get(root) or f"cat{root}"


def max_concurrent(tracks: dict[int, Track]) -> tuple[int, float]:
    """任意时刻同时在场的最大 track 数，以及发生时刻。

    这是「真实猫数」的下界：同时在场的必然是不同的猫。
    track 总数远大于这个下界，说明多出来的是 ID 切换造出的重复身份。
    """
    events = []
    for tr in tracks.values():
        if len(tr.t) < 2:
            continue
        events.append((tr.t[0], 1))
        events.append((tr.t[-1], -1))
    if not events:
        return 0, 0.0
    events.sort()
    cur = mx = 0
    at = 0.0
    for t, d in events:
        cur += d
        if cur > mx:
            mx, at = cur, t
    return mx, at


def id_switch_report(tracks: dict[int, Track], cfg: Config) -> dict:
    """ID 串扰体检报告。

    核心思路：拿「同时在场的最大 track 数」当真实猫数的下界，
    再跟缝合后的身份组数比。两者接近说明 ID 基本干净。
    """
    durations = [tr.duration for tr in tracks.values()]
    short = [d for d in durations if d < 2.0]
    concurrent, at = max_concurrent(tracks)
    stitched = len(set(stitch_tracks(tracks, cfg).values()))
    # 最终身份 = 缝合 + 外观归并之后的结果（display_name 已在 assign_identity 里定好）
    final = len({tr.display_name for tr in tracks.values()})

    if not tracks:
        hint = "没检测到任何猫"
    elif final <= max(concurrent, 1) * 1.5:
        hint = f"最终 {final} 个身份 ≈ 同时在场下界 {concurrent}，ID 基本干净"
    else:
        hint = (f"最终仍有 {final} 个身份，多于同时在场下界 {concurrent} → "
                f"猫离开画面再回来时认不回同一只。白天彩色素材可靠毛色归并；"
                f"夜视红外没有颜色信息，需要训练个体分类器(ReID)，"
                f"或用不同形状/反光标记（彩色项圈在夜视下无效）")
    return {
        "num_tracks": len(tracks),
        "identity_groups_after_stitch": stitched,
        "final_identities": final,
        "max_concurrent_tracks": concurrent,
        "max_concurrent_at_s": round(at, 1),
        "short_tracks(<2s)": len(short),
        "median_track_duration_s": round(float(np.median(durations)), 2) if durations else 0.0,
        "max_track_duration_s": round(float(np.max(durations)), 2) if durations else 0.0,
        "hint": hint,
    }
