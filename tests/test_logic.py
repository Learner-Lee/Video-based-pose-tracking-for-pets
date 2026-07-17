"""不依赖 YOLO / 视频的逻辑冒烟测试：伪造轨迹，验证特征+规则。

跑法：python -m tests.test_logic
"""
from __future__ import annotations

import numpy as np

from pipeline.config import Config, ROI
from pipeline.track import Track
from pipeline.features import compute_features
from pipeline.rules import label_track, IDLE, WALK, RUN, PACE, EAT


def make_track(tid: int, xs, ys, w=40.0, h=40.0, fps=10.0) -> Track:
    tr = Track(track_id=tid)
    n = len(xs)
    for i in range(n):
        tr.t.append(i / fps)
        tr.frame.append(i)
        tr.cx.append(float(xs[i]))
        tr.cy.append(float(ys[i]))
        tr.w.append(w)
        tr.h.append(h)
        tr.conf.append(0.9)
    tr._name = f"cat{tid}"
    return tr


def dominant_action(tr, cfg):
    feat = compute_features(tr, cfg)
    ivs = label_track(tr, feat, cfg)
    # 取总时长最长的动作
    dur = {}
    for iv in ivs:
        dur[iv.action] = dur.get(iv.action, 0.0) + (iv.end - iv.start)
    return max(dur, key=dur.get) if dur else None, ivs


def test_idle():
    cfg = Config()
    xs = 100 + np.random.RandomState(0).randn(50) * 0.5  # 几乎不动
    ys = 100 + np.random.RandomState(1).randn(50) * 0.5
    act, _ = dominant_action(make_track(1, xs, ys), cfg)
    assert act == IDLE, f"expected 静止, got {act}"


def test_walk():
    cfg = Config()
    # 身长40px，走动 ~0.5 身长/秒 = 20px/s，fps10 -> 2px/帧
    xs = 100 + np.arange(50) * 2.0
    ys = np.full(50, 100.0)
    act, _ = dominant_action(make_track(2, xs, ys), cfg)
    assert act == WALK, f"expected 走动, got {act}"


def test_run():
    cfg = Config()
    # 奔跑 ~2 身长/秒 = 80px/s，fps10 -> 8px/帧
    xs = 100 + np.arange(50) * 8.0
    ys = np.full(50, 100.0)
    act, _ = dominant_action(make_track(3, xs, ys), cfg)
    assert act == RUN, f"expected 奔跑, got {act}"


def test_pace():
    cfg = Config()
    # 在 100~180 之间来回走（三角波），低速 → 踱步
    tri = np.abs(((np.arange(120) % 40) - 20)) * 2.0  # 0..40 三角
    xs = 100 + tri
    ys = np.full(120, 100.0)
    act, ivs = dominant_action(make_track(4, xs, ys), cfg)
    labels = {iv.action for iv in ivs}
    assert PACE in labels, f"expected 踱步 present, got {labels}"


def test_eat_roi():
    cfg = Config(rois=[ROI("food", 90, 90, 130, 130)])
    xs = 100 + np.random.RandomState(2).randn(40) * 0.5  # 静止在食盆内
    ys = 100 + np.random.RandomState(3).randn(40) * 0.5
    act, _ = dominant_action(make_track(5, xs, ys), cfg)
    assert act == EAT, f"expected 进食, got {act}"


def test_jump_not_fooled_by_box_jitter():
    """回归测试：静止的猫 + 检测框尺寸波动，不得被判成跳跃。

    曾经的 bug：用 cy/body_px 逐帧相除做归一化，框一缩小比值就暴涨，
    纹丝不动的猫被判成跳跃。夜视遮挡下框尺寸波动极常见。
    """
    from pipeline.rules import _detect_jump

    cfg = Config(jump_enabled=True)   # 显式打开，专测检测逻辑本身
    tr = Track(track_id=99)
    for i in range(40):
        tr.t.append(i / 10); tr.frame.append(i)
        tr.cx.append(300.0)
        tr.cy.append(600.0)                    # 中心恒定不动
        s = 200.0 if i < 20 else 150.0         # 框尺寸波动
        tr.w.append(s); tr.h.append(s); tr.conf.append(0.8)
    feat = compute_features(tr, cfg)
    assert _detect_jump(feat, cfg).sum() == 0, "框尺寸波动被误判成跳跃"


def test_jump_detects_real_vertical_move():
    """真实垂直位移仍应被检出（确保上面的修复没把功能改废）。"""
    from pipeline.rules import _detect_jump

    cfg = Config(jump_enabled=True)
    tr = Track(track_id=98)
    for i in range(40):
        tr.t.append(i / 10); tr.frame.append(i)
        tr.cx.append(300.0)
        # 身长 100px，中间真的向上窜了 150px（1.5 身长）再落回
        tr.cy.append(600.0 - (150.0 if 18 <= i <= 22 else 0.0))
        tr.w.append(100.0); tr.h.append(100.0); tr.conf.append(0.8)
    feat = compute_features(tr, cfg)
    assert _detect_jump(feat, cfg).sum() > 0, "真实跳跃没被检出"


def _mk(tid, t0, t1, cx, cy, fps=10.0):
    tr = Track(track_id=tid)
    n = int((t1 - t0) * fps)
    for i in range(max(n, 2)):
        tr.t.append(t0 + i / fps); tr.frame.append(int((t0 + i / fps) * fps))
        tr.cx.append(cx); tr.cy.append(cy)
        tr.w.append(40.0); tr.h.append(40.0); tr.conf.append(0.9)
    return tr


def test_stitch_joins_id_switch():
    """交接签名：A 断后 0.3s，B 在几乎同位置续上 → 应缝成同一只猫。"""
    from pipeline.track import stitch_tracks

    cfg = Config()
    tracks = {1: _mk(1, 0.0, 10.0, 300, 400), 2: _mk(2, 10.3, 20.0, 305, 402)}
    g = stitch_tracks(tracks, cfg)
    assert g[1] == g[2], "明显的 ID 交接没有被缝合"


def test_stitch_never_merges_concurrent_cats():
    """安全性：两只猫同时在场（时间大幅重叠），绝不能被合并。"""
    from pipeline.track import stitch_tracks

    cfg = Config()
    tracks = {1: _mk(1, 0.0, 20.0, 300, 400), 2: _mk(2, 0.0, 20.0, 305, 402)}
    g = stitch_tracks(tracks, cfg)
    assert g[1] != g[2], "同时在场的两只猫被错误合并了！"


def test_stitch_respects_distance():
    """时间接得上但位置差很远 → 是另一只猫，不该缝。"""
    from pipeline.track import stitch_tracks

    cfg = Config()
    tracks = {1: _mk(1, 0.0, 10.0, 100, 100), 2: _mk(2, 10.3, 20.0, 1100, 650)}
    g = stitch_tracks(tracks, cfg)
    assert g[1] != g[2], "距离很远的两条 track 被错误缝合"


def test_bridge_track_never_merges_concurrent():
    """回归：桥接 track 不得把两组并存的猫串成一个 ID（output_016 的 bug）。

    构造：A(0-100) 与 B(50-150) 并存（重叠 50s，是两只猫）；
    C(101-200) 与 A 时空相接可缝合，但外观上 C 像 B。
    以前折叠时 C 会把 A、B 串起来；现在统一并查集必须挡住。
    """
    from pipeline import track as tk

    cfg = Config()
    tracks = {
        1: _mk(1, 0.0, 100.0, 300, 400),    # A
        2: _mk(2, 50.0, 150.0, 900, 400),   # B，与 A 并存
        3: _mk(3, 101.0, 200.0, 305, 402),  # C，接 A 之后、位置也接近 A
    }
    # 伪造外观候选：让 C 跟 B 最像（模拟毛色误判），A/B 之间也“像”
    def fake_pairs(video_path, trks, c):
        return [(0.01, 2, 3), (0.02, 1, 2)]   # C~B 最近、A~B 次之
    import pipeline.appearance as ap
    orig = ap.appearance_pairs
    ap.appearance_pairs = fake_pairs
    ap._orig_is_gray = ap.is_grayscale
    ap.is_grayscale = lambda p, samples=5: False
    try:
        g = tk.merge_identities(tracks, cfg, "dummy.mp4")
    finally:
        ap.appearance_pairs = orig
        ap.is_grayscale = ap._orig_is_gray
    # A(1) 和 B(2) 并存，绝不能同组；C 可以缝到 A
    assert g[1] != g[2], "并存的 A、B 被桥接 track 串成一个 ID（bug 重现）"
    grp = {}
    for tid, root in g.items():
        grp.setdefault(root, []).append(tid)
    for mem in grp.values():
        for i in range(len(mem)):
            for j in range(i + 1, len(mem)):
                a, b = tracks[mem[i]], tracks[mem[j]]
                ov = min(a.t[-1], b.t[-1]) - max(a.t[0], b.t[0])
                assert ov <= cfg.stitch_max_overlap_s, f"组内 {mem[i]}&{mem[j]} 并存"


if __name__ == "__main__":
    tests = [test_idle, test_walk, test_run, test_pace, test_eat_roi,
             test_jump_not_fooled_by_box_jitter, test_jump_detects_real_vertical_move,
             test_stitch_joins_id_switch, test_stitch_never_merges_concurrent_cats,
             test_stitch_respects_distance, test_bridge_track_never_merges_concurrent]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
