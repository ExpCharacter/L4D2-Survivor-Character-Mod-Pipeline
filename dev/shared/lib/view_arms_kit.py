# -*- coding: utf-8 -*-
"""
L4D2 1P 第一人称手模纯数学、指骨建帧、2D 掌面 TPS、裸手折痕保形 Loop 细分、
指蹼/虎口抗拉伸、腕部防反撬与零延展原肩口微拱封堵公共库
====================================================================================
路径：dev/shared/lib/view_arms_kit.py
定位：只读通用公共底座（零单角色硬编码；手臂/袖口/指甲切分、袖型流派选择与掌宽/指骨
      微调参数由单角色脚本结合当前模型实测传参）。
"""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = LIB_DIR.parents[2]
SOURCEIO_PARENT = WORKSPACE_ROOT / "tools" / "_sourceio"
for _p in (LIB_DIR, SOURCEIO_PARENT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mesh_smd_kit as msk  # noqa: E402
from config_8in1 import inspect_mdl_bytes  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402

P = "ValveBiped.Bip01_"
SIDES: tuple[tuple[str, str], ...] = (("l", "L"), ("r", "R"))
FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")


# ---------------------------------------------------------------------------
# 一、基础数学、指骨正交建帧与腕部防反撬曲线（04 手册 §6.3）
# ---------------------------------------------------------------------------
def smoothstep01(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def norm_vec(v: np.ndarray) -> np.ndarray:
    ln = float(np.linalg.norm(v))
    return v / ln if ln > 1e-10 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def key_finger(side_u: str, digit: int, seg: int) -> str:
    return f"{P}{side_u}_Finger{digit}{seg if seg else ''}"


def build_frame(axis: np.ndarray, across: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    x = norm_vec(axis)
    proj = across - x * float(np.dot(x, across))
    if float(np.linalg.norm(proj)) < 1e-4 and fallback is not None:
        proj = fallback - x * float(np.dot(x, fallback))
    y = norm_vec(proj)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def palm_frame(pts: dict[str, np.ndarray], side_u: str) -> np.ndarray:
    b = f"{P}{side_u}_"
    return build_frame(pts[b + "Finger2"] - pts[b + "Hand"], pts[b + "Finger1"] - pts[b + "Finger4"])


def reduced_weights_list(wdict: dict[str, float], max_w: int = 3) -> list[tuple[str, float]]:
    top = sorted(((n, float(w)) for n, w in wdict.items() if float(w) > 1e-6), key=lambda kv: (-kv[1], kv[0]))[:max_w]
    tot = sum(w for _, w in top)
    if tot <= 1e-9:
        return []
    return [(n, w / tot) for n, w in top]


def pchip_smooth(t: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    if t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= t <= xs[i + 1]:
            u = (t - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + (ys[i + 1] - ys[i]) * smoothstep01(u)
    return ys[-1]


def forearm_wrist_blend(
    t: float,
    hand_ctrl_ts: Sequence[float] = (0.78, 0.850, 0.883, 0.940, 1.000, 1.056, 1.120),
    hand_ctrl_ws: Sequence[float] = (0.00, 0.05, 0.10, 0.24, 0.50, 0.78, 1.00),
) -> tuple[float, float, float, float]:
    """标准腕部防反撬宽缓旋前权重曲线：Forearm -> Forearm_driven -> Driven_ulna -> Hand。"""
    t = float(t)
    if t <= 0.15:
        return 1.0, 0.0, 0.0, 0.0
    if t >= hand_ctrl_ts[-1]:
        return 0.0, 0.0, 0.0, 1.0
    w_ha = pchip_smooth(t, hand_ctrl_ts, hand_ctrl_ws)
    rem = max(0.0, 1.0 - w_ha)
    if rem <= 1e-6:
        return 0.0, 0.0, 0.0, 1.0
    r_fa = max(0.0, 1.0 - smoothstep01((t - 0.15) / 0.50)) * 0.85
    r_fd = math.sin(max(0.0, min(1.0, (t - 0.12) / 0.72)) * math.pi) * 0.45
    r_du = smoothstep01((t - 0.18) / 0.56) * 0.90
    s = r_fa + r_fd + r_du
    if s < 1e-8:
        return 0.0, 0.0, 0.0, 1.0
    return rem * (r_fa / s), rem * (r_fd / s), rem * (r_du / s), w_ha


# ---------------------------------------------------------------------------
# 二、远端四指 2D 掌平面薄板样条（TPS）+ 笔直手腕护盾
# ---------------------------------------------------------------------------
def eval_tps(p: np.ndarray, rbf: dict, wrist_lock_u: float = 0.75, fade_span: float = 0.55) -> np.ndarray:
    dv = p - rbf["p0"]
    u, v = float(dv @ rbf["e_u"]), float(dv @ rbf["e_v"])
    if u <= wrist_lock_u:
        return np.zeros(3)
    diff = np.array([u, v]) - rbf["C2"]
    r2 = np.sum(diff * diff, axis=1)
    phi = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
    d = phi @ rbf["w"] + rbf["a"][0] + u * rbf["a"][1] + v * rbf["a"][2]
    fade = smoothstep01((u - wrist_lock_u) / fade_span)
    return d * fade


# ---------------------------------------------------------------------------
# 三、手掌/手指宽幅解剖权重重构 & 跨指隔离平滑 & 腕区反距离拓扑平滑
# ---------------------------------------------------------------------------
def smooth_hand_palm_finger_weights(
    out_pos: np.ndarray,
    tris: Sequence,
    is_sleeve: np.ndarray,
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    nail_vids: set[int] | None = None,
    skin_mat_name: str = "skin",
    smooth_iters: int = 3,
) -> dict:
    """宽幅解剖 MCP + 对称 PIP/DIP 权重重构 + 跨指隔离平滑 + 拇指根居中对称修复。"""
    nail_vids = nail_vids or set()

    def _finger_digit(bn: str) -> int | None:
        idx = bn.find("_Finger")
        if idx < 0:
            return None
        ch = bn[idx + 7 : idx + 8]
        return int(ch) if ch.isdigit() else None

    adj = defaultdict(set)
    hand_vs = set()
    for mname, (v0, v1, v2), _, _ in tris:
        if mname != skin_mat_name or is_sleeve[v0]:
            continue
        hand_vs.update((v0, v1, v2))
        adj[v0].update((v1, v2))
        adj[v1].update((v0, v2))
        adj[v2].update((v0, v1))

    mcp_ranges = {1: (-0.20, 0.78), 2: (-0.18, 0.90), 3: (-0.18, 0.88), 4: (-0.18, 0.80)}
    finger_invs, finger_lens, pip_invs, dip_invs, seg1_lens = {}, {}, {}, {}, {}
    thumb_invs = {}
    for _, side_u in SIDES:
        thumb_invs[side_u] = np.linalg.inv(off_world[key_finger(side_u, 0, 0)])
        for d in (1, 2, 3, 4):
            fn0, fn1, fn2 = key_finger(side_u, d, 0), key_finger(side_u, d, 1), key_finger(side_u, d, 2)
            finger_invs[(side_u, d)] = np.linalg.inv(off_world[fn0])
            pip_invs[(side_u, d)] = np.linalg.inv(off_world[fn1])
            dip_invs[(side_u, d)] = np.linalg.inv(off_world[fn2])
            finger_lens[(side_u, d)] = float(np.linalg.norm(off_world[fn1][:3, 3] - off_world[fn0][:3, 3]))
            seg1_lens[(side_u, d)] = float(np.linalg.norm(off_world[fn2][:3, 3] - off_world[fn1][:3, 3]))

    thumb_trimmed = 0
    for vi in hand_vs:
        if vi in nail_vids:
            continue
        wmap = dict(skin_weights[vi])
        side_u = "L" if out_pos[vi, 0] >= 0.0 else "R"
        f0 = key_finger(side_u, 0, 0)
        f01 = key_finger(side_u, 0, 1)
        hb = f"{P}{side_u}_Hand"
        if f0 in wmap and wmap[f0] > 0.05 and not any(k in wmap for k in (f01, key_finger(side_u, 0, 2))):
            Mi = thumb_invs[side_u]
            lp = Mi[:3, :3] @ out_pos[vi] + Mi[:3, 3]
            if lp[0] < 0.05 and abs(lp[2]) > 0.35:
                t_keep = smoothstep01((lp[0] + 0.30) / 0.35)
                wf = wmap[f0] * t_keep
                rem = wmap[f0] - wf
                wmap[f0] = wf
                wmap[hb] = wmap.get(hb, 0.0) + rem
                skin_weights[vi] = reduced_weights_list(wmap)
                thumb_trimmed += 1
        elif f0 in wmap and f01 in wmap and wmap[f0] >= 0.40:
            Mi = thumb_invs[side_u]
            lp = Mi[:3, :3] @ out_pos[vi] + Mi[:3, 3]
            if lp[0] > 1.25 and abs(lp[2]) > 0.45:
                shift = min(wmap[f0] - 0.36, 0.14)
                if shift > 0:
                    wmap[f0] -= shift
                    wmap[f01] += shift
                    skin_weights[vi] = reduced_weights_list(wmap)
                    thumb_trimmed += 1

    mcp_rebuilt = 0
    for vi in hand_vs:
        if vi in nail_vids:
            continue
        wmap = dict(skin_weights[vi])
        side_u = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{side_u}_"
        if any(bn in wmap for bn in (b + "UpperArm", b + "Forearm", b + "Forearm_driven", b + "Driven_ulna")):
            continue
        if any(bn.startswith(b + "Finger0") for bn in wmap):
            continue
        if any(bn.startswith(b + "Finger") and (bn.endswith("1") or bn.endswith("2")) and wmap[bn] > 1e-4 for bn in wmap):
            continue
        p = out_pos[vi]
        existing_d = {d: wmap[key_finger(side_u, d, 0)] for d in (1, 2, 3, 4) if wmap.get(key_finger(side_u, d, 0), 0.0) > 1e-4}
        chosen_d = None
        is_pure_hand = False
        if existing_d:
            chosen_d = max(existing_d.items(), key=lambda kv: kv[1])[0]
        elif wmap.get(b + "Hand", 0.0) >= 0.98:
            best_lat = 1e9
            best_cand = None
            for d in (1, 2, 3, 4):
                Mi = finger_invs[(side_u, d)]
                lp = Mi[:3, :3] @ p + Mi[:3, 3]
                x0_d, _ = mcp_ranges[d]
                if x0_d < lp[0] < finger_lens[(side_u, d)] - 0.15 and abs(lp[2]) <= 0.54 and abs(lp[1]) <= 0.82:
                    lat = math.hypot(lp[2], 0.55 * lp[1])
                    if lat < best_lat:
                        best_lat = lat
                        best_cand = d
            if best_cand is not None:
                chosen_d = best_cand
                is_pure_hand = True
        if chosen_d is not None:
            Mi = finger_invs[(side_u, chosen_d)]
            lp = Mi[:3, :3] @ p + Mi[:3, 3]
            x0_d, x1_d = mcp_ranges[chosen_d]
            if lp[0] < finger_lens[(side_u, chosen_d)] - 0.12:
                w_f = smoothstep01((lp[0] - x0_d) / (x1_d - x0_d))
                if is_pure_hand:
                    w_f *= 1.0 - smoothstep01((abs(lp[2]) - 0.34) / 0.22)
                w_f = float(np.clip(w_f, 0.0, 1.0))
                fn0 = key_finger(side_u, chosen_d, 0)
                if w_f <= 1e-4:
                    skin_weights[vi] = [(b + "Hand", 1.0)]
                elif w_f >= 1.0 - 1e-4:
                    skin_weights[vi] = [(fn0, 1.0)]
                else:
                    skin_weights[vi] = reduced_weights_list({b + "Hand": 1.0 - w_f, fn0: w_f})
                mcp_rebuilt += 1

    pip_rebuilt = 0
    dip_rebuilt = 0
    for vi in hand_vs:
        if vi in nail_vids:
            continue
        wmap = dict(skin_weights[vi])
        side_u = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{side_u}_"
        if any(bn in wmap for bn in (b + "UpperArm", b + "Forearm", b + "Forearm_driven", b + "Driven_ulna", b + "Hand")):
            continue
        digits = {_finger_digit(bn) for bn, w in wmap.items() if w > 1e-4}
        digits.discard(None)
        if len(digits) != 1:
            continue
        d = next(iter(digits))
        if d not in (1, 2, 3, 4):
            continue
        p = out_pos[vi]
        fn0, fn1, fn2 = key_finger(side_u, d, 0), key_finger(side_u, d, 1), key_finger(side_u, d, 2)
        L0, L1 = finger_lens[(side_u, d)], seg1_lens[(side_u, d)]
        hw_pip = min(0.45, 0.25 * L0, 0.44 * L1)
        hw_dip = min(0.34, 0.36 * L1)
        M1_inv, M2_inv = pip_invs[(side_u, d)], dip_invs[(side_u, d)]
        x_pip = float((M1_inv[:3, :3] @ p + M1_inv[:3, 3])[0])
        x_dip = float((M2_inv[:3, :3] @ p + M2_inv[:3, 3])[0])
        if -hw_pip < x_pip < hw_pip and x_dip <= -hw_dip:
            wf1 = smoothstep01((x_pip + hw_pip) / (2.0 * hw_pip))
            skin_weights[vi] = [(fn0, 1.0)] if wf1 <= 1e-4 else ([(fn1, 1.0)] if wf1 >= 1.0 - 1e-4 else reduced_weights_list({fn0: 1.0 - wf1, fn1: wf1}))
            pip_rebuilt += 1
        elif -hw_dip < x_dip < hw_dip and x_pip >= hw_pip:
            wf2 = smoothstep01((x_dip + hw_dip) / (2.0 * hw_dip))
            skin_weights[vi] = [(fn1, 1.0)] if wf2 <= 1e-4 else ([(fn2, 1.0)] if wf2 >= 1.0 - 1e-4 else reduced_weights_list({fn1: 1.0 - wf2, fn2: wf2}))
            dip_rebuilt += 1

    dom_digit = {}
    for vi in hand_vs:
        ds = defaultdict(float)
        for bn, w in skin_weights[vi]:
            d = _finger_digit(bn)
            if d is not None:
                ds[d] += w
        dom_digit[vi] = max(ds.items(), key=lambda kv: kv[1])[0] if ds else None

    smooth_set = [vi for vi in hand_vs if vi not in nail_vids and dom_digit[vi] in (1, 2, 3, 4)]
    for _ in range(smooth_iters):
        nxt = {}
        for vi in smooth_set:
            d0 = dom_digit[vi]
            nbs = [nb for nb in adj[vi] if nb not in nail_vids and dom_digit.get(nb) in (None, d0)]
            if not nbs:
                continue
            acc = defaultdict(float)
            for bn, w in skin_weights[vi]:
                acc[bn] += 0.65 * w
            f_nb = 0.35 / len(nbs)
            for nb in nbs:
                for bn, w in skin_weights[nb]:
                    if _finger_digit(bn) in (None, d0):
                        acc[bn] += f_nb * w
            wl = reduced_weights_list(acc)
            if wl:
                nxt[vi] = wl
        for vi, wl in nxt.items():
            skin_weights[vi] = wl
    return {
        "thumb_trimmed": thumb_trimmed,
        "mcp_rebuilt": mcp_rebuilt,
        "pip_rebuilt": pip_rebuilt,
        "dip_rebuilt": dip_rebuilt,
        "smoothed": len(smooth_set),
    }


def smooth_wrist_weights_topo(
    out_pos: np.ndarray,
    tris: Sequence,
    is_sleeve: np.ndarray,
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    iters: int = 2,
    lam: float = 0.30,
    skin_mat_name: str = "skin",
    t_range: tuple[float, float] = (0.72, 1.13),
) -> dict:
    """腕区反距离拓扑权重平滑（仅作用于连续腕部非手指非上臂节点，按 04 手册 §6.3 规范）。"""
    fa_axes = {}
    for _, side_u in SIDES:
        fa_pt = off_world[f"{P}{side_u}_Forearm"][:3, 3]
        ha_pt = off_world[f"{P}{side_u}_Hand"][:3, 3]
        ax = ha_pt - fa_pt
        fa_axes[side_u] = (fa_pt, ax, float(np.dot(ax, ax)))

    def _rkey(p: np.ndarray) -> tuple[float, float, float]:
        return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))

    def _red_dict(wdict: dict[str, float]) -> dict[str, float]:
        return dict(reduced_weights_list(wdict))

    pos_verts: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    pos_coord: dict[tuple[float, float, float], np.ndarray] = {}
    adj: dict[tuple[float, float, float], set[tuple[float, float, float]]] = defaultdict(set)
    for mname, (v0, v1, v2), _, _ in tris:
        if mname != skin_mat_name or is_sleeve[v0]:
            continue
        ks = [_rkey(out_pos[v]) for v in (v0, v1, v2)]
        for k, v in zip(ks, (v0, v1, v2)):
            pos_verts[k].append(v)
            pos_coord.setdefault(k, out_pos[v])
        for i in range(3):
            a, b = ks[i], ks[(i + 1) % 3]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)

    cur_w: dict[tuple[float, float, float], dict[str, float]] = {}
    for k, vs in pos_verts.items():
        mg = defaultdict(float)
        for vi in vs:
            for bn, w in skin_weights[vi]:
                mg[bn] += w
        cur_w[k] = _red_dict(mg)

    t_lo, t_hi = t_range
    eligible: set[tuple[float, float, float]] = set()
    for k, wmap in cur_w.items():
        p = pos_coord[k]
        side_u = "L" if float(p[0]) >= 0.0 else "R"
        fa_pt, ax, len2 = fa_axes[side_u]
        t = float(np.dot(p - fa_pt, ax) / (len2 + 1e-12))
        if not (t_lo <= t <= t_hi):
            continue
        if any("_Finger" in bn or "_UpperArm" in bn for bn in wmap):
            continue
        eligible.add(k)

    for _ in range(iters):
        nxt_w = dict(cur_w)
        for k in eligible:
            nbs = [
                nb for nb in adj[k]
                if nb in cur_w and not any("_Finger" in bn or "_UpperArm" in bn for bn in cur_w[nb])
            ]
            if not nbs:
                continue
            acc = defaultdict(float)
            for bn, w in cur_w[k].items():
                acc[bn] += (1.0 - lam) * w
            p0 = pos_coord[k]
            iws = [1.0 / max(0.05, float(np.linalg.norm(pos_coord[nb] - p0))) for nb in nbs]
            s_iw = sum(iws)
            for nb, iw in zip(nbs, iws):
                f = lam * iw / s_iw
                for bn, w in cur_w[nb].items():
                    acc[bn] += f * w
            nxt_w[k] = _red_dict(acc)
        cur_w = nxt_w

    for k in eligible:
        uni = sorted(cur_w[k].items(), key=lambda kv: (-kv[1], kv[0]))
        for vi in pos_verts[k]:
            skin_weights[vi] = list(uni)
    return {"smoothed_nodes": len(eligible), "iters": iters, "lam": lam}


# ---------------------------------------------------------------------------
# 三.5、指蹼/虎口抗拉伸（§3.1 标配）与裸手折痕保形 Loop 细分（§7.2 测试项）
# ---------------------------------------------------------------------------
def subdivide_hand_loop_crease_preserving(
    pos_src: np.ndarray,
    out_pos: np.ndarray,
    tris_x: Sequence,
    is_sleeve: np.ndarray,
    wdicts: Sequence[dict[str, float]],
    nail_vids: set[int],
    main_sleeve_vids: set[int],
    skin_mat_name: str = "skin",
    relax_factor: float = 0.98,
    taubin_iters: int = 4,
    crease_angle_deg: float = 18.0,
):
    """
    04 手册 §7.2 测试项原语：仅对裸手 (skin_mat_name) 执行 1 级 Hoppe-DeRose 折痕保形
    Loop 曲面细分（4× 面数）+ 保体积 Taubin 平滑 (+0.35 / -0.36)：
    - 按 3D 坐标焊接消除 UV 岛切缝，精准保护单层/双面独立指甲交界折痕边与腕口开放边界环；
    - 显著消除低模/直尺折棱线条（不缩水、按夹角加权光滑法线重算、UV 面内线性插值零拉花）；
    - 完全不触碰袖身、袖口与饰件材质。
    """
    skin_tri_indices = [i for i, t in enumerate(tris_x) if t[0] == skin_mat_name]
    other_tris = [t for i, t in enumerate(tris_x) if t[0] != skin_mat_name]

    skin_orig_vs = sorted({v for i in skin_tri_indices for v in tris_x[i][1]})
    k2w: dict[tuple[float, float, float], int] = {}
    v2w: dict[int, int] = {}
    w_out_pos_list: list[np.ndarray] = []
    w_src_pos_list: list[np.ndarray] = []
    w_wd_list: list[dict[str, float]] = []
    for v in skin_orig_vs:
        p = pos_src[v]
        k = (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))
        if k not in k2w:
            k2w[k] = len(w_out_pos_list)
            w_out_pos_list.append(out_pos[v].copy())
            w_src_pos_list.append(pos_src[v].copy())
            w_wd_list.append(dict(wdicts[v]))
        v2w[v] = k2w[k]
    n_w = len(w_out_pos_list)
    w_out_pos = np.array(w_out_pos_list, dtype=np.float64)
    w_src_pos = np.array(w_src_pos_list, dtype=np.float64)

    h_tris = []
    is_nail_tri = []
    edge_adj: dict[tuple[int, int], list[tuple[int, np.ndarray, np.ndarray, int, bool]]] = defaultdict(list)
    for hi, ti in enumerate(skin_tri_indices):
        mnm, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) = tris_x[ti]
        ws = (v2w[v0], v2w[v1], v2w[v2])
        ns = (norm_vec(n0), norm_vec(n1), norm_vec(n2))
        us = (u0.copy(), u1.copy(), u2.copy())
        nt = (v0 in nail_vids) and (v1 in nail_vids) and (v2 in nail_vids)
        h_tris.append((mnm, ws, ns, us))
        is_nail_tri.append(nt)
        for ei in range(3):
            a, b_i, c = ei, (ei + 1) % 3, (ei + 2) % 3
            wa, wb, wc = ws[a], ws[b_i], ws[c]
            if wa < wb:
                edge_adj[(wa, wb)].append((hi, ns[a], ns[b_i], wc, nt))
            else:
                edge_adj[(wb, wa)].append((hi, ns[b_i], ns[a], wc, nt))

    boundary_edges: set[tuple[int, int]] = set()
    crease_edges: set[tuple[int, int]] = set()
    for ek, lst in edge_adj.items():
        if len(lst) == 1:
            boundary_edges.add(ek)
        elif len(lst) == 2:
            if lst[0][4] != lst[1][4]:
                crease_edges.add(ek)
            else:
                ang_a = math.degrees(math.acos(np.clip(float(np.dot(lst[0][1], lst[1][1])), -1.0, 1.0)))
                ang_b = math.degrees(math.acos(np.clip(float(np.dot(lst[0][2], lst[1][2])), -1.0, 1.0)))
                if max(ang_a, ang_b) > crease_angle_deg:
                    crease_edges.add(ek)
    feature_edges = boundary_edges | crease_edges

    tri_adj_sm = defaultdict(set)
    for ek, lst in edge_adj.items():
        if len(lst) == 2 and ek not in crease_edges:
            tri_adj_sm[lst[0][0]].add(lst[1][0])
            tri_adj_sm[lst[1][0]].add(lst[0][0])
    tri_patch = [-1] * len(h_tris)
    patch_is_nail = []
    for hi in range(len(h_tris)):
        if tri_patch[hi] >= 0:
            continue
        pid = len(patch_is_nail)
        st = [hi]
        tri_patch[hi] = pid
        n_cnt = 0
        tot = 0
        while st:
            cur = st.pop()
            tot += 1
            if is_nail_tri[cur]:
                n_cnt += 1
            for nb in tri_adj_sm[cur]:
                if tri_patch[nb] < 0:
                    tri_patch[nb] = pid
                    st.append(nb)
        patch_is_nail.append(n_cnt > tot * 0.5)

    all_nbs = defaultdict(set)
    feat_nbs = defaultdict(set)
    edge_vid: dict[tuple[int, int], int] = {}
    edge_pos_list: list[np.ndarray] = []
    edge_src_list: list[np.ndarray] = []
    edge_wd_list: list[dict[str, float]] = []

    for ek, lst in edge_adj.items():
        wa, wb = ek
        all_nbs[wa].add(wb)
        all_nbs[wb].add(wa)
        if ek in feature_edges or len(lst) != 2:
            feat_nbs[wa].add(wb)
            feat_nbs[wb].add(wa)
            ep = 0.5 * (w_out_pos[wa] + w_out_pos[wb])
        else:
            wl, wr = lst[0][3], lst[1][3]
            ep_loop = 0.375 * (w_out_pos[wa] + w_out_pos[wb]) + 0.125 * (w_out_pos[wl] + w_out_pos[wr])
            ep_mid = 0.5 * (w_out_pos[wa] + w_out_pos[wb])
            ep = relax_factor * ep_loop + (1.0 - relax_factor) * ep_mid
        es = 0.5 * (w_src_pos[wa] + w_src_pos[wb])
        mw = defaultdict(float)
        for bn, wval in w_wd_list[wa].items():
            mw[bn] += 0.5 * wval
        for bn, wval in w_wd_list[wb].items():
            mw[bn] += 0.5 * wval
        edge_vid[ek] = n_w + len(edge_pos_list)
        edge_pos_list.append(ep)
        edge_src_list.append(es)
        edge_wd_list.append(dict(reduced_weights_list(mw, max_w=6)))

    old_pos_new = np.zeros_like(w_out_pos)
    for w in range(n_w):
        fn = list(feat_nbs[w])
        if len(fn) == 0:
            nbs = list(all_nbs[w])
            n = len(nbs)
            beta = (1.0 / n) * (0.625 - (0.375 + 0.25 * math.cos(2.0 * math.pi / n)) ** 2)
            p_loop = (1.0 - n * beta) * w_out_pos[w] + beta * np.sum(w_out_pos[nbs], axis=0)
            old_pos_new[w] = relax_factor * p_loop + (1.0 - relax_factor) * w_out_pos[w]
        elif len(fn) == 2:
            p_cr = 0.75 * w_out_pos[w] + 0.125 * (w_out_pos[fn[0]] + w_out_pos[fn[1]])
            old_pos_new[w] = relax_factor * p_cr + (1.0 - relax_factor) * w_out_pos[w]
        else:
            old_pos_new[w] = w_out_pos[w].copy()

    sub_pos = np.vstack([old_pos_new, np.array(edge_pos_list, dtype=np.float64)])
    sub_src = np.vstack([w_src_pos, np.array(edge_src_list, dtype=np.float64)])
    sub_wd = w_wd_list + edge_wd_list

    def _ev(a: int, b_: int) -> int:
        return edge_vid[(a, b_) if a < b_ else (b_, a)]

    sub_adj = defaultdict(set)
    pinned_sub: set[int] = set()
    for hi, (_, (w0, w1, w2), _, _) in enumerate(h_tris):
        pid = tri_patch[hi]
        m01, m12, m20 = _ev(w0, w1), _ev(w1, w2), _ev(w2, w0)
        for a, b_, c in ((w0, m01, m20), (m01, w1, m12), (m20, m12, w2), (m01, m12, m20)):
            sub_adj[a].update((b_, c))
            sub_adj[b_].update((a, c))
            sub_adj[c].update((a, b_))
            if patch_is_nail[pid]:
                pinned_sub.update((a, b_, c))
    for ek in feature_edges:
        wa, wb = ek
        pinned_sub.add(wa)
        pinned_sub.add(wb)
        pinned_sub.add(edge_vid[ek])
    ring1 = set()
    for pv in pinned_sub:
        ring1.update(sub_adj[pv])
    pinned_sub.update(ring1)

    taubin_vs = [v for v in range(len(sub_pos)) if v not in pinned_sub and len(sub_adj[v]) >= 3]
    for _ in range(taubin_iters):
        for step_lam in (0.35, -0.36):
            nxt_p = sub_pos.copy()
            for v in taubin_vs:
                nbs = list(sub_adj[v])
                nxt_p[v] = sub_pos[v] + step_lam * (np.mean(sub_pos[nbs], axis=0) - sub_pos[v])
            sub_pos = nxt_p

    sub_tris_meta = []
    nrm_acc = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    local_nails: set[int] = set()
    for hi, (mnm, (w0, w1, w2), _, (u0, u1, u2)) in enumerate(h_tris):
        pid = tri_patch[hi]
        m01, m12, m20 = _ev(w0, w1), _ev(w1, w2), _ev(w2, w0)
        u01, u12, u20 = 0.5 * (u0 + u1), 0.5 * (u1 + u2), 0.5 * (u2 + u0)
        for (a, b_, c), us_q in (
            ((w0, m01, m20), (u0, u01, u20)),
            ((m01, w1, m12), (u01, u1, u12)),
            ((m20, m12, w2), (u20, u12, u2)),
            ((m01, m12, m20), (u01, u12, u20)),
        ):
            pa, pb, pc = sub_pos[a], sub_pos[b_], sub_pos[c]
            fn = np.cross(pb - pa, pc - pa)
            fl = float(np.linalg.norm(fn))
            if fl > 1e-12:
                fnu = fn / fl
                for vi_c, p_cur, p_n1, p_n2 in ((a, pa, pb, pc), (b_, pb, pc, pa), (c, pc, pa, pb)):
                    e1 = norm_vec(p_n1 - p_cur)
                    e2 = norm_vec(p_n2 - p_cur)
                    ang = math.acos(float(np.clip(np.dot(e1, e2), -1.0, 1.0)))
                    nrm_acc[(pid, vi_c)] = nrm_acc[(pid, vi_c)] + fnu * ang
            sub_tris_meta.append((mnm, pid, (a, b_, c), us_q))
            if patch_is_nail[pid]:
                local_nails.update((a, b_, c))

    other_vs = sorted({v for _, vs, _, _ in other_tris for v in vs})
    old_to_new = {}
    m_pos, m_src, m_slv, m_wd = [], [], [], []
    new_main_sleeve = set()
    for ov in other_vs:
        nv = len(m_pos)
        old_to_new[ov] = nv
        m_pos.append(out_pos[ov].copy())
        m_src.append(pos_src[ov].copy())
        m_slv.append(bool(is_sleeve[ov]))
        m_wd.append(dict(wdicts[ov]))
        if ov in main_sleeve_vids:
            new_main_sleeve.add(nv)

    skin_off = len(m_pos)
    for i in range(len(sub_pos)):
        m_pos.append(sub_pos[i])
        m_src.append(sub_src[i])
        m_slv.append(False)
        m_wd.append(sub_wd[i])

    m_tris = []
    for mnm, (v0, v1, v2), nrms, uvs in other_tris:
        m_tris.append((mnm, (old_to_new[v0], old_to_new[v1], old_to_new[v2]), nrms, uvs))
    for mnm, pid, (a, b_, c), uvs in sub_tris_meta:
        m_tris.append((
            mnm,
            (skin_off + a, skin_off + b_, skin_off + c),
            (norm_vec(nrm_acc[(pid, a)]), norm_vec(nrm_acc[(pid, b_)]), norm_vec(nrm_acc[(pid, c)])),
            uvs,
        ))
    new_nails = {skin_off + v for v in local_nails}
    stats = {
        "skin_welded_before": n_w,
        "skin_verts_after": len(sub_pos),
        "skin_tris_before": len(h_tris),
        "skin_tris_after": len(sub_tris_meta),
        "boundary_edges": len(boundary_edges),
        "crease_edges": len(crease_edges),
        "relax_factor": relax_factor,
        "taubin_iters": taubin_iters,
        "taubin_verts": len(taubin_vs),
        "nail_verts_protected": len(new_nails),
    }
    return (
        np.array(m_src, dtype=np.float64),
        np.array(m_pos, dtype=np.float64),
        np.array(m_slv, dtype=bool),
        m_wd,
        new_nails,
        new_main_sleeve,
        m_tris,
        stats,
    )


def fix_interdigital_webbing_weights(
    out_pos: np.ndarray,
    tris: Sequence,
    is_sleeve: np.ndarray,
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    nail_vids: set[int],
    targets: dict[str, np.ndarray] | None = None,
    skin_mat_name: str = "skin",
    hand_anchor_palm: float = 0.64,
    hand_anchor_back: float = 0.36,
    u_above_crest: float = 0.44,
    smooth_iters: int = 12,
    fix_thumb_cleft: bool = True,
) -> dict:
    """
    04 手册 §3.1 标配：1P 四指指蹼（F1-F2 / F2-F3 / F3-F4）背腹分层抗拉伸权重回锚
    + 虎口（大拇指 Finger0* 与四指 Finger1..4）跨指污染清零隔离回补 Hand：
    - 仅作用于裸手 (skin_mat_name) 指蹼槽谷与虎口交界带，严格保护腕部、PIP/DIP 核心指节、独立指甲与袖口；
    - 掌心侧/指蹼游离缘锚定于 Hand + 严格 50/50 对称两指过渡，根治 Hand Tester 外展拉伸连带拽起指根皮肤；
    - 掌背侧按背腹法线克制，保障紧握拳时手背圆润光滑零凹坑；
    - 可选同步清理虎口 F0-F1 跨指污染权重并隔离平滑，消除五指大张开与握拳虎口拉扯折痕，硬保 coincident_diff_w == 0。
    """
    def rkey(p: np.ndarray) -> tuple[float, float, float]:
        return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))

    def _is_pip_or_dip(wm: dict[str, float]) -> bool:
        return any(
            "_Finger" in bn and bn.endswith(("01", "11", "21", "31", "41", "02", "12", "22", "32", "42")) and w > 0.22
            for bn, w in wm.items()
        )

    pos_groups: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    key_pos: dict[tuple[float, float, float], np.ndarray] = {}
    key_is_nail: set[tuple[float, float, float]] = set()
    adj: dict[tuple[float, float, float], set[tuple[float, float, float]]] = defaultdict(set)
    for mname, (v0, v1, v2), _, _ in tris:
        if mname != skin_mat_name or is_sleeve[v0]:
            continue
        ks = [rkey(out_pos[v]) for v in (v0, v1, v2)]
        for k, v in zip(ks, (v0, v1, v2)):
            pos_groups[k].append(v)
            key_pos.setdefault(k, out_pos[v])
            if v in nail_vids:
                key_is_nail.add(k)
        for i in range(3):
            a, b = ks[i], ks[(i + 1) % 3]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)

    node_w: dict[tuple[float, float, float], dict[str, float]] = {}
    for k, vs in pos_groups.items():
        acc = defaultdict(float)
        for vi in vs:
            for bn, w in skin_weights[vi]:
                acc[bn] += w
        node_w[k] = dict(reduced_weights_list(acc))

    ref_pts = targets if targets is not None else {k: m[:3, 3] for k, m in off_world.items()}
    touched_nodes: set[tuple[float, float, float]] = set()
    cleft_reports = {}

    for _, side_u in SIDES:
        hb = f"{P}{side_u}_Hand"
        p_ha = ref_pts[hb]
        p_f1 = ref_pts[f"{P}{side_u}_Finger1"]
        p_f2 = ref_pts[f"{P}{side_u}_Finger2"]
        p_f4 = ref_pts[f"{P}{side_u}_Finger4"]
        back_dir = norm_vec(np.cross(p_f2 - p_ha, p_f1 - p_f4))
        if float(np.dot(off_world[f"{P}{side_u}_Finger01"][:3, 3] - p_ha, back_dir)) > 0.0:
            back_dir = -back_dir

        side_keys = []
        for k, p in key_pos.items():
            if k in key_is_nail:
                continue
            if (side_u == "L" and p[0] <= 0.0) or (side_u == "R" and p[0] >= 0.0):
                continue
            wm = node_w[k]
            if any(tag in bn for bn in wm for tag in ("UpperArm", "Forearm", "Driven_ulna", "Finger0")):
                continue
            if _is_pip_or_dip(wm):
                continue
            side_keys.append(k)

        for dA, dB in ((1, 2), (2, 3), (3, 4)):
            fA0, fA1 = f"{P}{side_u}_Finger{dA}", f"{P}{side_u}_Finger{dA}1"
            fB0, fB1 = f"{P}{side_u}_Finger{dB}", f"{P}{side_u}_Finger{dB}1"
            pA, pA1 = ref_pts[fA0], ref_pts[fA1]
            pB, pB1 = ref_pts[fB0], ref_pts[fB1]

            ax = norm_vec(0.5 * (norm_vec(pA1 - pA) + norm_vec(pB1 - pB)))
            vAB = pB - pA
            vAB_perp = vAB - ax * float(np.dot(vAB, ax))
            span = float(np.linalg.norm(vAB_perp))
            e_lat = vAB_perp / max(1e-8, span)
            e_back = norm_vec(back_dir - ax * float(np.dot(back_dir, ax)) - e_lat * float(np.dot(back_dir, e_lat)))
            u_pip_max = min(float(np.dot(pA1 - pA, ax)), float(np.dot(pB1 - pB, ax))) - 0.28

            crest_us = []
            proj_cache = {}
            for k in side_keys:
                p = key_pos[k]
                s_val = float(np.dot(p - pA, e_lat)) / max(1e-8, span)
                if not (-0.15 <= s_val <= 1.15):
                    continue
                s_cl = max(0.0, min(1.0, s_val))
                p_base = (1.0 - s_cl) * pA + s_cl * pB
                u_val = float(np.dot(p - p_base, ax))
                h_back = float(np.dot(p - p_base, e_back))
                if abs(h_back) > 0.85:
                    continue
                proj_cache[k] = (s_val, u_val, h_back)
                if 0.34 <= s_val <= 0.66 and -0.35 <= u_val <= min(1.45, u_pip_max):
                    crest_us.append(u_val)

            if not crest_us:
                continue
            u_web = float(max(crest_us))
            u_fade_span = min(u_above_crest, max(0.18, u_pip_max - (u_web - 0.02)))
            cnt = 0
            ha_palm_eff = hand_anchor_palm - (0.06 if (dA, dB) == (3, 4) else 0.0)
            for k, (s_val, u_val, h_back) in proj_cache.items():
                if u_val >= u_pip_max:
                    continue
                w_lat = smoothstep01((s_val - 0.16) / 0.24) * (1.0 - smoothstep01((s_val - 0.60) / 0.24))
                if w_lat <= 1e-5:
                    continue
                w_ax = smoothstep01((u_val - (-0.45)) / 0.35) * (1.0 - smoothstep01((u_val - (u_web - 0.02)) / u_fade_span))
                alpha = w_lat * w_ax
                if alpha <= 1e-5:
                    continue

                wm = dict(node_w[k])
                w_pool = wm.get(hb, 0.0) + wm.get(fA0, 0.0) + wm.get(fB0, 0.0)
                if w_pool < 0.55:
                    continue

                t_back = smoothstep01((h_back - (-0.10)) / 0.35)
                ha_base = ha_palm_eff * (1.0 - t_back) + hand_anchor_back * t_back
                u_norm = max(0.0, min(1.0, (u_val + 0.35) / max(0.35, u_web + 0.40)))
                w_hand_tgt = ha_base + (1.0 - ha_base) * (1.0 - smoothstep01(u_norm)) * 0.60
                rem_f = max(0.0, 1.0 - w_hand_tgt)
                frac_B = smoothstep01((s_val - 0.20) / 0.60)

                new_wm = {bn: val for bn, val in wm.items() if bn not in (hb, fA0, fB0)}
                new_wm[hb] = (1.0 - alpha) * wm.get(hb, 0.0) + alpha * (w_pool * w_hand_tgt)
                new_wm[fA0] = (1.0 - alpha) * wm.get(fA0, 0.0) + alpha * (w_pool * rem_f * (1.0 - frac_B))
                new_wm[fB0] = (1.0 - alpha) * wm.get(fB0, 0.0) + alpha * (w_pool * rem_f * frac_B)

                node_w[k] = dict(reduced_weights_list(new_wm))
                touched_nodes.add(k)
                cnt += 1
            cleft_reports[f"{side_u}_F{dA}F{dB}"] = {"u_web": round(u_web, 3), "adjusted_nodes": cnt}

    smooth_ring = set(touched_nodes)
    for _expand in range(2):
        for k in list(smooth_ring):
            for nb in adj[k]:
                if nb in key_is_nail:
                    continue
                wm = node_w[nb]
                if not any(tag in bn for bn in wm for tag in ("UpperArm", "Forearm", "Driven_ulna", "Finger0")) and not _is_pip_or_dip(wm):
                    smooth_ring.add(nb)

    for _ in range(smooth_iters):
        nxt = {}
        for k in smooth_ring:
            nbs = [nb for nb in adj[k] if nb in node_w and nb not in key_is_nail and not _is_pip_or_dip(node_w[nb])]
            if not nbs:
                continue
            acc = defaultdict(float)
            lam = 0.42 if k in touched_nodes else 0.28
            for bn, w in node_w[k].items():
                acc[bn] += (1.0 - lam) * w
            p0 = key_pos[k]
            iws = [1.0 / max(0.03, float(np.linalg.norm(key_pos[nb] - p0))) for nb in nbs]
            s_iw = sum(iws)
            for nb, iw in zip(nbs, iws):
                f = lam * iw / s_iw
                for bn, w in node_w[nb].items():
                    acc[bn] += f * w
            nxt[k] = dict(reduced_weights_list(acc))
        for k, wm in nxt.items():
            node_w[k] = wm

    for k in smooth_ring:
        wl = sorted(node_w[k].items(), key=lambda kv: (-kv[1], kv[0]))
        for vi in pos_groups[k]:
            skin_weights[vi] = list(wl)

    thumb_cleft_fixed = 0
    if fix_thumb_cleft:
        thumb_cleft_nodes: set[tuple[float, float, float]] = set()
        for k in pos_groups:
            if k in key_is_nail:
                continue
            p = key_pos[k]
            side_u = "L" if float(p[0]) >= 0.0 else "R"
            hb = f"{P}{side_u}_Hand"
            wm = dict(node_w[k])
            if any(tag in bn for bn in wm for tag in ("UpperArm", "Forearm", "Driven_ulna")):
                continue
            w_f0_items = [(bn, w) for bn, w in wm.items() if bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4]
            w_f14_items = [
                (bn, w) for bn, w in wm.items()
                if bn.startswith(f"{P}{side_u}_Finger") and not bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4
            ]
            if w_f0_items and w_f14_items:
                s0 = sum(w for _, w in w_f0_items)
                s14 = sum(w for _, w in w_f14_items)
                if s0 >= s14:
                    for bn, w in w_f14_items:
                        wm.pop(bn, None)
                        wm[hb] = wm.get(hb, 0.0) + w
                else:
                    for bn, w in w_f0_items:
                        wm.pop(bn, None)
                        wm[hb] = wm.get(hb, 0.0) + w
                node_w[k] = dict(reduced_weights_list(wm))
                thumb_cleft_nodes.add(k)
                thumb_cleft_fixed += 1

        if thumb_cleft_nodes:
            tc_ring = set(thumb_cleft_nodes)
            for _ in range(2):
                for k in list(tc_ring):
                    for nb in adj[k]:
                        if nb not in key_is_nail and not any(
                            t in bn for bn in node_w[nb] for t in ("UpperArm", "Forearm", "Driven_ulna")
                        ):
                            tc_ring.add(nb)
            for _ in range(6):
                nxt_tc = {}
                for k in tc_ring:
                    cur_m = node_w[k]
                    has0 = any("_Finger0" in bn and w > 1e-4 for bn, w in cur_m.items())
                    has14 = any("_Finger" in bn and "_Finger0" not in bn and w > 1e-4 for bn, w in cur_m.items())
                    nbs = []
                    for nb in adj[k]:
                        if nb not in node_w or nb in key_is_nail:
                            continue
                        nm = node_w[nb]
                        if any(t in bn for bn in nm for t in ("UpperArm", "Forearm", "Driven_ulna")):
                            continue
                        nb0 = any("_Finger0" in bn and w > 1e-4 for bn, w in nm.items())
                        nb14 = any("_Finger" in bn and "_Finger0" not in bn and w > 1e-4 for bn, w in nm.items())
                        if (has0 and nb14) or (has14 and nb0):
                            continue
                        nbs.append(nb)
                    if not nbs:
                        continue
                    acc = defaultdict(float)
                    lam = 0.35 if k in thumb_cleft_nodes else 0.22
                    for bn, w in cur_m.items():
                        acc[bn] += (1.0 - lam) * w
                    p0 = key_pos[k]
                    iws = [1.0 / max(0.03, float(np.linalg.norm(key_pos[nb] - p0))) for nb in nbs]
                    s_iw = sum(iws)
                    for nb, iw in zip(nbs, iws):
                        f = lam * iw / s_iw
                        for bn, w in node_w[nb].items():
                            acc[bn] += f * w
                    nxt_tc[k] = dict(reduced_weights_list(acc))
                for k, wm in nxt_tc.items():
                    node_w[k] = wm
            for k in tc_ring:
                wl = sorted(node_w[k].items(), key=lambda kv: (-kv[1], kv[0]))
                for vi in pos_groups[k]:
                    skin_weights[vi] = list(wl)

    return {
        "hand_anchor_palm": hand_anchor_palm,
        "hand_anchor_back": hand_anchor_back,
        "touched_nodes": len(touched_nodes),
        "thumb_cleft_fixed": thumb_cleft_fixed,
        "clefts": cleft_reports,
    }


# ---------------------------------------------------------------------------
# 四、1P 纯 UpperArm 肩口零延展微拱封堵（标配）、历史延展接口与编译态 1P 门禁
# ---------------------------------------------------------------------------
def cap_shoulder_open_loops(
    out_pos: np.ndarray,
    arm_tris: Sequence,
    skin_weights: Sequence[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    sleeve_vids: set[int],
    sleeve_mat_name: str = "body",
    uv_anchor: tuple[float, float] = (0.05, 0.96),
    mid_scale: float = 0.58,
    mid_bump: float = 0.14,
    tip_bump: float = 0.24,
    min_loop_verts: int = 10,
) -> tuple[np.ndarray, list, list, dict]:
    """
    04 手册 §2 正式标配：零延展原肩口微拱封堵（不向内横折延展，保留自然上臂/袖口形态）。
    定位主袖管/裸臂最靠近中线的真实肩口开放闭环，顺原切口截面法线 + 上臂轴向做 2 阶段微拱封口
    （原环 -> 过渡环 +mid_bump/mid_scale -> 封顶点 +tip_bump），全部封口顶点 100% 纯绑定
    ValveBiped.Bip01_{L,R}_UpperArm，UV 锚定调用方实测的不透明有效像素防 $alphatest 镂空。
    """
    ec = Counter()
    edge_dir = {}
    coord_pos, coord_nrm_acc = {}, defaultdict(lambda: np.zeros(3, dtype=np.float64))
    for mn, (v0, v1, v2), (n0, n1, n2), _ in arm_tris:
        if mn != sleeve_mat_name or not (v0 in sleeve_vids and v1 in sleeve_vids and v2 in sleeve_vids):
            continue
        ks = []
        for vi, ni in ((v0, n0), (v1, n1), (v2, n2)):
            p = out_pos[vi]
            k = (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
            ks.append(k)
            coord_pos.setdefault(k, p.copy())
            coord_nrm_acc[k] = coord_nrm_acc[k] + ni
        for i in range(3):
            ka, kb = ks[i], ks[(i + 1) % 3]
            if ka != kb:
                e = tuple(sorted((ka, kb)))
                ec[e] += 1
                edge_dir[e] = (ka, kb)

    open_edges = [e for e, c in ec.items() if c == 1]
    assert open_edges, "No shoulder open edges found on target sleeve/arm mesh!"

    pos_list = list(out_pos)
    links_list = list(skin_weights)
    tris_list = list(arm_tris)
    uv_anc_arr = np.array(uv_anchor, dtype=np.float64)
    stats = {}

    for _, side_u in SIDES:
        sx = 1.0 if side_u == "L" else -1.0
        ua_bn = f"{P}{side_u}_UpperArm"
        p_ua_off = off_world[ua_bn][:3, 3]
        p_fa_off = off_world[f"{P}{side_u}_Forearm"][:3, 3]
        u_up = norm_vec(p_ua_off - p_fa_off)

        side_open = [e for e in open_edges if coord_pos[e[0]][0] * sx > 0.0]
        dir_next = {edge_dir[e][0]: edge_dir[e][1] for e in side_open}
        vis = set()
        loops = []
        for sk in sorted(dir_next):
            if sk in vis:
                continue
            lp = [sk]
            vis.add(sk)
            cur = sk
            while cur in dir_next and dir_next[cur] not in vis:
                cur = dir_next[cur]
                vis.add(cur)
                lp.append(cur)
            if cur in dir_next and dir_next[cur] == sk and len(lp) >= min_loop_verts:
                loops.append(lp)
        assert loops, f"No closed shoulder loop found on {side_u} sleeve/arm!"
        loop = min(loops, key=lambda lp: abs(float(np.mean([coord_pos[k][0] for k in lp]))))
        n_v = len(loop)
        ring0_pts = [coord_pos[k] for k in loop]
        ring0_nrms = [norm_vec(coord_nrm_acc[k]) for k in loop]
        c0 = np.mean(ring0_pts, axis=0)

        # 用环截面自身法线并对齐上臂朝肩方向，确保微拱自然外凸、绝不内凹或向内横折
        area_n = np.zeros(3, dtype=np.float64)
        for i in range(n_v):
            area_n += np.cross(ring0_pts[i] - c0, ring0_pts[(i + 1) % n_v] - c0)
        if float(np.dot(area_n, u_up)) < 0.0:
            area_n = -area_n
        cap_out = norm_vec(0.65 * norm_vec(area_n) + 0.35 * u_up)

        ring0_vi, ring0_n = [], []
        ring1_vi, ring1_n = [], []
        for p0, n0 in zip(ring0_pts, ring0_nrms):
            ring0_vi.append(len(pos_list))
            ring0_n.append(n0.copy())
            pos_list.append(p0.copy())
            links_list.append([(ua_bn, 1.0)])

            p1 = c0 + (p0 - c0) * float(mid_scale) + cap_out * float(mid_bump)
            n1 = norm_vec(0.45 * n0 + 0.55 * cap_out)
            ring1_vi.append(len(pos_list))
            ring1_n.append(n1)
            pos_list.append(p1)
            links_list.append([(ua_bn, 1.0)])

        p_tip = c0 + cap_out * float(tip_bump)
        tip_vi = len(pos_list)
        pos_list.append(p_tip)
        links_list.append([(ua_bn, 1.0)])

        for i in range(n_v):
            j = (i + 1) % n_v
            uvs = (uv_anc_arr.copy(), uv_anc_arr.copy(), uv_anc_arr.copy())
            tris_list.append((sleeve_mat_name, (ring0_vi[j], ring0_vi[i], ring1_vi[i]), (ring0_n[j], ring0_n[i], ring1_n[i]), uvs))
            tris_list.append((sleeve_mat_name, (ring0_vi[j], ring1_vi[i], ring1_vi[j]), (ring0_n[j], ring1_n[i], ring1_n[j]), uvs))
            tris_list.append((sleeve_mat_name, (ring1_vi[j], ring1_vi[i], tip_vi), (ring1_n[j], ring1_n[i], cap_out.copy()), uvs))

        stats[side_u] = {
            "mode": "flat_micro_cap_no_extension",
            "ring_verts": n_v,
            "c0": [round(float(x), 3) for x in c0],
            "p_tip": [round(float(x), 3) for x in p_tip],
            "cap_bump_in": round(float(tip_bump), 4),
            "uv_anchor": [round(float(x), 4) for x in uv_anc_arr],
        }
    return np.array(pos_list, dtype=np.float64), tris_list, links_list, stats


def extend_shoulder_domes_to_x(
    out_pos: np.ndarray,
    arm_tris: Sequence,
    skin_weights: Sequence[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    sleeve_vids: set[int],
    sleeve_mat_name: str = "body",
    uv_anchor: tuple[float, float] = (0.05, 0.96),
    target_abs_x: float = 2.45,
) -> tuple[np.ndarray, list, list, dict]:
    """[Legacy 历史兼容] 沿三次贝塞尔向内收口延展至 |X| = target_abs_x（新工程默认改用零延展 cap_shoulder_open_loops）。"""
    ec = Counter()
    edge_dir = {}
    coord_pos, coord_nrm_acc, coord_uv = {}, defaultdict(lambda: np.zeros(3, dtype=np.float64)), {}
    for mn, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) in arm_tris:
        if mn != sleeve_mat_name or not (v0 in sleeve_vids and v1 in sleeve_vids and v2 in sleeve_vids):
            continue
        ks = []
        for vi, ni, ui in ((v0, n0, u0), (v1, n1, u1), (v2, n2, u2)):
            p = out_pos[vi]
            k = (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
            ks.append(k)
            coord_pos.setdefault(k, p.copy())
            coord_nrm_acc[k] = coord_nrm_acc[k] + ni
            coord_uv.setdefault(k, ui.copy())
        for i in range(3):
            ka, kb = ks[i], ks[(i + 1) % 3]
            if ka != kb:
                e = tuple(sorted((ka, kb)))
                ec[e] += 1
                edge_dir[e] = (ka, kb)

    open_edges = [e for e, c in ec.items() if c == 1]
    assert open_edges, "No shoulder open edges found on target sleeve mesh!"

    pos_list = list(out_pos)
    links_list = list(skin_weights)
    tris_list = list(arm_tris)
    uv_anc_arr = np.array(uv_anchor, dtype=np.float64)
    stats = {}

    for _, side_u in SIDES:
        sx = 1.0 if side_u == "L" else -1.0
        ua_bn = f"{P}{side_u}_UpperArm"
        p_ua_off = off_world[ua_bn][:3, 3]
        p_fa_off = off_world[f"{P}{side_u}_Forearm"][:3, 3]
        side_open = [e for e in open_edges if coord_pos[e[0]][0] * sx > 0.0]
        dir_next = {edge_dir[e][0]: edge_dir[e][1] for e in side_open}
        vis = set()
        loops = []
        for sk in sorted(dir_next):
            if sk in vis:
                continue
            lp = [sk]
            vis.add(sk)
            cur = sk
            while cur in dir_next and dir_next[cur] not in vis:
                cur = dir_next[cur]
                vis.add(cur)
                lp.append(cur)
            if cur in dir_next and dir_next[cur] == sk and len(lp) >= 10:
                loops.append(lp)
        assert loops, f"No closed shoulder loop found on {side_u} sleeve!"
        loop = min(loops, key=lambda lp: abs(float(np.mean([coord_pos[k][0] for k in lp]))))
        n_v = len(loop)
        ring0_pts = [coord_pos[k] for k in loop]
        ring0_nrms = [norm_vec(coord_nrm_acc[k]) for k in loop]
        c0 = np.mean(ring0_pts, axis=0)

        u_up = norm_vec(p_ua_off - p_fa_off)
        p_tip = np.array([sx * target_abs_x, float(c0[1]) + 0.95, float(c0[2]) - 0.35], dtype=np.float64)
        span = float(np.linalg.norm(p_tip - c0))
        B0 = c0.copy()
        B1 = c0 + u_up * min(0.65, span * 0.20) + np.array([0.0, 0.35, -0.10], dtype=np.float64)
        B2 = np.array(
            [sx * (0.35 * abs(float(c0[0])) + 0.65 * target_abs_x), float(c0[1]) + 0.85, float(B1[2]) - 0.20],
            dtype=np.float64,
        )
        B3 = p_tip.copy()

        def _bezier(t: float):
            u = 1.0 - t
            pt = (u**3) * B0 + 3 * (u**2) * t * B1 + 3 * u * (t**2) * B2 + (t**3) * B3
            tan = 3 * (u**2) * (B1 - B0) + 6 * u * t * (B2 - B1) + 3 * (t**2) * (B3 - B2)
            return pt, norm_vec(tan)

        t_stages = ((0.00, 1.00, 0.00), (0.24, 0.92, 0.25), (0.50, 0.74, 0.55), (0.76, 0.48, 0.80), (0.93, 0.22, 0.95))
        rings_vi, rings_nrm = [], []
        for s_idx, (tb, sc, tn) in enumerate(t_stages):
            cs, tans = _bezier(tb)
            R_sec = msk.rot_between_vectors(u_up, tans) if s_idx > 0 else np.eye(3)
            rv, rn = [], []
            for p0, n0 in zip(ring0_pts, ring0_nrms):
                if s_idx == 0:
                    pt, nrm = p0.copy(), n0.copy()
                else:
                    pt = cs + (R_sec @ (p0 - c0)) * sc
                    nrm = norm_vec((1.0 - 0.45 * tn) * norm_vec(R_sec @ n0) + (0.45 * tn) * tans)
                rv.append(len(pos_list))
                rn.append(nrm)
                pos_list.append(pt)
                links_list.append([(ua_bn, 1.0)])
            rings_vi.append(rv)
            rings_nrm.append(rn)
        tip_vi = len(pos_list)
        tip_nrm = norm_vec(B3 - B2)
        pos_list.append(p_tip)
        links_list.append([(ua_bn, 1.0)])

        for ri in range(len(rings_vi) - 1):
            vA, vB = rings_vi[ri], rings_vi[ri + 1]
            nA, nB = rings_nrm[ri], rings_nrm[ri + 1]
            for i in range(n_v):
                j = (i + 1) % n_v
                uvs = (uv_anc_arr.copy(), uv_anc_arr.copy(), uv_anc_arr.copy())
                tris_list.append((sleeve_mat_name, (vA[j], vA[i], vB[i]), (nA[j], nA[i], nB[i]), uvs))
                tris_list.append((sleeve_mat_name, (vA[j], vB[i], vB[j]), (nA[j], nB[i], nB[j]), uvs))
        vL, nL = rings_vi[-1], rings_nrm[-1]
        for i in range(n_v):
            j = (i + 1) % n_v
            tris_list.append((
                sleeve_mat_name,
                (vL[j], vL[i], tip_vi),
                (nL[j], nL[i], tip_nrm.copy()),
                (uv_anc_arr.copy(), uv_anc_arr.copy(), uv_anc_arr.copy()),
            ))
        stats[side_u] = {
            "ring_verts": n_v,
            "c0": [round(float(x), 3) for x in c0],
            "p_tip": [round(float(x), 3) for x in p_tip],
            "uv_anchor": [round(float(x), 4) for x in uv_anc_arr],
        }
    return np.array(pos_list, dtype=np.float64), tris_list, links_list, stats


def verify_compiled_1p_arms(
    mdl_b: bytes,
    vvd_b: bytes,
    expected_bones: int = 59,
    forbidden_bone_tags: Sequence[str] = ("Clavicle", "Spine", "Neck", "Pelvis", "thumbroot"),
) -> dict:
    """编译态 1P 手模二进制硬门禁：验骨数、idle 0x0 无 loop、coincident_diff_w==0、零禁用骨权重。"""
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.source1.vvd import Vvd
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    info1 = inspect_mdl_bytes(mdl_b)
    vvd1_rep = verify_vvd_bytes(vvd_b, info1["checksum"])
    mdl1 = MdlV49(ByteIO(mdl_b))
    mdl1.read()
    vvd1 = Vvd(ByteIO(vvd_b))
    vvd1.read()
    assert len(mdl1.bones) == expected_bones, f"1P bones={len(mdl1.bones)} != {expected_bones}"
    assert mdl1.sequences[0].flags == 0, f"1P idle flags={mdl1.sequences[0].flags:#x} != 0x0"
    assert vvd1_rep["coincident_vertices_with_different_weights"] == 0, "1P coincident diff weights != 0"
    vd1 = vvd1.lod_data[0]
    for i in range(len(vd1["vertex"])):
        for k in range(3):
            if vd1["weight"][i, k] > 1e-5:
                bn = mdl1.bones[int(vd1["bone_id"][i, k])].name
                assert not any(tag in bn for tag in forbidden_bone_tags), f"Forbidden 1P bone weight: {bn}"
    del mdl1, vvd1
    return {
        "1p_bones": expected_bones,
        "1p_idle_flags": "0x0",
        "1p_vvd_verts": vvd1_rep["vertices"],
        "1p_diff_w": vvd1_rep["coincident_vertices_with_different_weights"],
    }
