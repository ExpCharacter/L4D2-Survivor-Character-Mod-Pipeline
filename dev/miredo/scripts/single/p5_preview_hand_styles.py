# -*- coding: utf-8 -*-
"""
1P 手模双风格对比预览构建脚本（方案 A：圆润手 vs 方案 B：纤细手）— 米蕾朵（Miredo）

根因修复（彻底清除历史 Bug，严格回归 dev/alf + 04 手册标准纯净管线）：
1. 根治手指歪斜/指根畸变核心 Bug：此前 eval_tps 漏乘 w_hand，把掌面 2D TPS 外推场 100% 错误叠到了
   四根手指从根到指尖的每一个顶点！现严格改为仅乘以 w_hand（手指顶点 0 TPS 外推污染），
   删除一切破坏解剖比例的硬拉 Z 居中、r^1.40 压扁和末节乱拉长，使 30 节指骨 100% 笔直贴合官方 59 骨轴心；
2. 保留 beta1 原版宽袖口 (rad_scale=1.00) 并稳移至手腕 (shift_in=2.48") + 逐方位净空守护 >= +0.14"；
3. 根治袖子后端穿模：slv_ua=ratio*1.08, slv_fa=ratio*1.04 + 袖内上臂皮肤微收 + 全段 3D 净空守护 >= +0.22"；
4. 使用真实工坊 Hand Tester (workshop/469986973.vpk -> v_hand_inspect.mdl) 1:1 渲染双方案高清对比图。
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p5_build_1p_arms as p5orig
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import mesh_smd_kit as msk  # noqa: E402
import pack_pipeline_kit as ppk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import view_arms_kit as vak  # noqa: E402

P = vak.P
SIDES = vak.SIDES
smoothstep01 = vak.smoothstep01
norm_vec = vak.norm_vec
key_finger = vak.key_finger
build_frame = vak.build_frame
palm_frame = vak.palm_frame
reduced_weights_list = vak.reduced_weights_list

PREVIEW_ROOT = cfg.QA_DIR / "hand_style_preview"

# 纯净双风格预设（0 改官骨、齐整拱弧指根、保留 beta1 宽袖口、全段零穿模、原生过 <=0.15" 居中门禁）
STYLE_PRESETS = {
    "round": {
        "label": "方案A·圆润手 (齐整指根+饱满)",
        "width_ratio": 0.945,
        "thick_to_lat": 1.14,
        "finger_rad_mult": 1.12,
        "pinky_rad_boost": 1.04,
    },
    "slender": {
        "label": "方案B·纤细手 (齐整指根+纤长)",
        "width_ratio": 0.912,
        "thick_to_lat": 1.00,
        "finger_rad_mult": 0.94,
        "pinky_rad_boost": 1.00,
    },
}

# 针对官方 59 骨 MCP 斜坡 (F1=3.82, F2=3.60, F3=3.23, F4=2.81) 的逆向齐平补偿：
# 严守非负零小指切块，抬齐 F3/F4 指根形成整齐浅拱弧 (F1 ≈ F3 < F2，小指柔和过渡)
ARCH_WEBBING_SHIFTS = (0.00, 0.00, 0.12, 0.30, 0.38)
ARCH_MCP_RANGES = {
    1: (-0.28, 0.56),   # F1 (MCP=3.82) 中点 +0.14" -> 绝对 ~3.96"
    2: (-0.12, 0.92),   # F2 (MCP=3.60) 中点 +0.40" -> 绝对 ~4.00"
    3: (+0.12, 1.16),   # F3 (MCP=3.23) 中点 +0.64" -> 绝对 ~3.87" (与 F1 齐平拱弧)
    4: (+0.16, 1.06),   # F4 (MCP=2.81) 中点 +0.61" -> 绝对 ~3.42" (柔和过渡，告别大陡坡)
}


def extract_1p_with_wrist_cuff(meta: dict, d_npz, p1_rep: dict, shift_in: float = 2.48, rad_scale: float = 1.00):
    scale = float(p1_rep["scale"])
    shift = np.array([0.0, float(p1_rep["y_shift0"]), float(p1_rep["z_shift0"])], dtype=np.float64)
    pos_s1 = d_npz["v_pos"].astype(np.float64) * scale + shift
    tri_v = d_npz["tri_v"].astype(np.int32)
    tri_n = d_npz["tri_n"].astype(np.float64)
    tri_uv = d_npz["tri_uv"].astype(np.float64)
    tri_mat = d_npz["tri_mat"].astype(np.int32)
    tri_mesh = d_npz["tri_mesh"].astype(np.int32)
    v_bidx = d_npz["v_bidx"].astype(np.int32)
    v_bwgt = d_npz["v_bwgt"].astype(np.float64)
    bnames = meta["bone_names"]
    mat_names = meta["material_names"]
    ms = {m["name"]: m for m in meta["meshes"]}

    bone_mats = d_npz["bone_mats"].astype(np.float64)
    src_bpos = {bn: bone_mats[i, :3, 3] * scale + shift for i, bn in enumerate(bnames)}
    pos_s1, slv_trim = cfg.shorten_miredo_sleeves_to_wrist(
        pos_s1, tri_v, tri_mat, tri_mesh, meta, src_bpos, shift_in=shift_in, rad_scale=rad_scale
    )

    nail_local = set(json.loads((cfg.ORIG_SRC_DIR / "body2_nail_vids.json").read_text(encoding="utf-8")))
    b2_m = ms["Body2"]
    cs_m = ms["ClothSleeves"]
    nail_glob = {b2_m["v_start"] + lv for lv in nail_local}
    amap = p5orig.build_miredo_arm_bone_map()

    kept_tris: list[tuple[str, bool, int]] = []
    b2_mat_id = mat_names.index("Body2")
    for ti in np.flatnonzero(tri_mesh == b2_m["index"]):
        if int(tri_mat[ti]) != b2_mat_id:
            continue
        vs = [int(tri_v[ti, c]) for c in range(3)]
        if all(abs(float(pos_s1[v, 0])) >= 4.1 for v in vs):
            if min(float(pos_s1[v, 2]) for v in vs) > 42.0 and max(float(pos_s1[v, 2]) for v in vs) < 58.0:
                kept_tris.append(("body2", False, int(ti)))

    cs_tris = np.flatnonzero(tri_mesh == cs_m["index"])
    adj = defaultdict(set); v2t = defaultdict(list)
    for ti in cs_tris:
        a, b, c = int(tri_v[ti, 0]), int(tri_v[ti, 1]), int(tri_v[ti, 2])
        adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))
        v2t[a].append(int(ti))
    seen = set(); main_sleeve_orig = set()
    for v0 in sorted(adj.keys()):
        if v0 in seen:
            continue
        q = deque([v0]); seen.add(v0); cv = []; ct = []
        while q:
            u = q.popleft(); cv.append(u); ct.extend(v2t[u])
            for w in adj[u]:
                if w not in seen:
                    seen.add(w); q.append(w)
        if float(np.abs(pos_s1[cv, 0]).min()) > 4.5:
            for ti in ct:
                mn_raw = mat_names[int(tri_mat[ti])]
                mat_alias = "cloth2_trans" if mn_raw == "Cloth2Transparent" else "cloth2"
                if mat_alias == "cloth2_trans":
                    main_sleeve_orig.update(cv)
                kept_tris.append((mat_alias, True, int(ti)))

    orig_to_new: dict[tuple[int, bool], int] = {}
    new_pos, new_is_sleeve, new_wdicts = [], [], []
    new_nails, new_main_sleeve = set(), set()
    tris_out = []
    for mat_alias, is_slv, ti in kept_tris:
        vs, ns, uvs = [], [], []
        for c in range(3):
            ov = int(tri_v[ti, c])
            key = (ov, is_slv)
            if key not in orig_to_new:
                nv = len(new_pos)
                orig_to_new[key] = nv
                new_pos.append(pos_s1[ov].copy())
                new_is_sleeve.append(is_slv)
                if (not is_slv) and (ov in nail_glob):
                    new_nails.add(nv)
                if is_slv and (ov in main_sleeve_orig):
                    new_main_sleeve.add(nv)
                su = "L" if pos_s1[ov, 0] >= 0.0 else "R"
                wd = defaultdict(float)
                for k in range(8):
                    bi = int(v_bidx[ov, k]); wt = float(v_bwgt[ov, k])
                    if bi < 0 or wt <= 1e-6:
                        continue
                    sbn = bnames[bi]
                    if is_slv:
                        if "UpperArm" in sbn or "Shoulder" in sbn or "Cape" in sbn:
                            wd[f"{P}{su}_UpperArm"] += wt
                        elif "Hand" in sbn:
                            wd[f"{P}{su}_Hand"] += wt
                        else:
                            wd[f"{P}{su}_Forearm"] += wt
                    else:
                        wd[amap.get(sbn, f"{P}{su}_UpperArm")] += wt
                tot = sum(wd.values())
                new_wdicts.append({k: v / tot for k, v in wd.items()} if tot > 1e-9 else {f"{P}{su}_Forearm" if is_slv else f"{P}{su}_Hand": 1.0})
            vs.append(orig_to_new[key])
            ns.append(norm_vec(tri_n[ti, c]))
            uvs.append(tri_uv[ti, c].copy())
        tris_out.append((mat_alias, tuple(vs), tuple(ns), tuple(uvs)))

    src_tips: dict[tuple[str, int], np.ndarray] = {}
    for su in ("L", "R"):
        for d_i, fn in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            end_nm = f"{fn}_Distal_{su}_end"
            if end_nm in src_bpos:
                src_tips[(su, d_i)] = src_bpos[end_nm].copy()
            else:
                p1_ = src_bpos[f"{fn}_Intermediate_{su}"]; p2_ = src_bpos[f"{fn}_Distal_{su}"]
                src_tips[(su, d_i)] = p2_ + 0.7 * (p2_ - p1_)

    return (
        np.array(new_pos, dtype=np.float64),
        np.array(new_is_sleeve, dtype=bool),
        new_wdicts, new_nails, new_main_sleeve, tris_out, src_bpos, src_tips, slv_trim,
    )


def fit_style_maps(
    src_bpos: dict[str, np.ndarray],
    src_tips: dict[tuple[str, int], np.ndarray],
    off_world: dict[str, np.ndarray],
    preset: dict,
):
    """严格对齐 dev/alf + 04 手册标准 36 关节仿射 + 数据驱动解剖指蹼微调。"""
    width_ratio = float(preset["width_ratio"])
    thick_to_lat = float(preset["thick_to_lat"])
    finger_rad_mult = float(preset["finger_rad_mult"])
    pinky_rad_boost = float(preset["pinky_rad_boost"])

    src_pts: dict[str, np.ndarray] = {}
    stk_pts: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}
    targets: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}

    for _, su in SIDES:
        b = f"{P}{su}_"
        src_pts[b + "UpperArm"] = src_bpos[f"UpperArm_{su}"].copy()
        src_pts[b + "Forearm"] = src_bpos[f"LowerArm_{su}"].copy()
        src_pts[b + "Hand"] = src_bpos[f"Hand_{su}"].copy()
        for d_i, fn in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            src_pts[key_finger(su, d_i, 0)] = src_bpos[f"{fn}_Proximal_{su}"].copy()
            src_pts[key_finger(su, d_i, 1)] = src_bpos[f"{fn}_Intermediate_{su}"].copy()
            src_pts[key_finger(su, d_i, 2)] = src_bpos[f"{fn}_Distal_{su}"].copy()

    profiles = {}
    for _, side_u in SIDES:
        pre = f"{P}{side_u}_"
        wrist, elbow = pre + "Hand", pre + "Forearm"
        across = lambda pts: float(np.linalg.norm(pts[pre + "Finger1"] - pts[pre + "Finger4"]))
        ratio = float(np.linalg.norm(stk_pts[wrist] - stk_pts[elbow])) / float(np.linalg.norm(src_pts[wrist] - src_pts[elbow]))

        right = palm_frame(stk_pts, side_u)[:, 1]
        spread = stk_pts[pre + "Finger1"] - stk_pts[pre + "Finger4"]
        cur_lat = float(np.dot(spread, right))
        rem = float(np.sum((spread - right * cur_lat) ** 2))
        target_w = max(across(src_pts) * ratio, width_ratio * across(stk_pts))
        lateral = math.sqrt(max(0.01, target_w ** 2 - rem)) / abs(cur_lat)
        # 以四指横向中点为对称微收中心（避免小指因远离腕心而单侧偏心超过 0.15"！）
        lat_center = 0.5 * (
            float(np.dot(stk_pts[pre + "Finger1"] - stk_pts[wrist], right))
            + float(np.dot(stk_pts[pre + "Finger4"] - stk_pts[wrist], right))
        )
        for digit in (1, 2, 3, 4):
            root = key_finger(side_u, digit, 0)
            offset = (float(np.dot(stk_pts[root] - stk_pts[wrist], right)) - lat_center) * (lateral - 1.0) * right
            for seg in range(3):
                targets[key_finger(side_u, digit, seg)] = targets[key_finger(side_u, digit, seg)] + offset
        profiles[side_u] = {"view_scale": round(ratio, 5), "target_width": round(target_w, 4)}

    base_targets = {k: v.copy() for k, v in targets.items()}

    # 逆向齐平指根拱弧补偿（严格非负 0 切块，将 F3/F4 抬齐匹配 F1/F2 形成整齐浅拱弧！）
    webbing_applied = {}
    for _, side_u in SIDES:
        ws_list = []
        for digit, w_shift in enumerate(ARCH_WEBBING_SHIFTS):
            k0, k1 = key_finger(side_u, digit, 0), key_finger(side_u, digit, 1)
            if w_shift > 1e-4:
                targets[k0] = targets[k0] + w_shift * norm_vec(targets[k1] - targets[k0])
            ws_list.append(round(w_shift, 3))
        webbing_applied[side_u] = ws_list
    print(f"  [ARCH WEBBING SHIFT] {webbing_applied}")

    old, new = src_pts, targets
    maps: dict[str, np.ndarray] = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        old_hand = palm_frame(old, side_u)
        new_hand = palm_frame(base_targets, side_u)
        old_e_ax = old[b + "Hand"] - old[b + "Forearm"]
        new_e_ax = base_targets[b + "Hand"] - base_targets[b + "Forearm"]
        old_u_ax = old[b + "Forearm"] - old[b + "UpperArm"]
        new_u_ax = base_targets[b + "Forearm"] - base_targets[b + "UpperArm"]

        elbow_map = build_frame(new_e_ax, new_hand[:, 1]) @ build_frame(old_e_ax, old_hand[:, 1]).T
        upper_map = build_frame(new_u_ax, new_hand[:, 1]) @ build_frame(old_u_ax, old_hand[:, 1]).T
        ratio = float(profiles[side_u]["view_scale"])

        for name, ax, new_ax, rot in (
            (b + "UpperArm", old_u_ax, new_u_ax, upper_map),
            (b + "Forearm", old_e_ax, new_e_ax, elbow_map),
            (b + "Hand", old[b + "Finger2"] - old[b + "Hand"], base_targets[b + "Finger2"] - base_targets[b + "Hand"], new_hand @ old_hand.T),
        ):
            u = norm_vec(ax)
            lr = float(np.linalg.norm(new_ax)) / max(1e-6, float(np.linalg.norm(ax)))
            stretch = np.eye(3) + (lr - 1.0) * np.outer(u, u)
            if name.endswith("_Hand"):
                lat_scale = float(np.linalg.norm(base_targets[b + "Finger1"] - base_targets[b + "Finger4"])) / max(1e-6, float(np.linalg.norm(old[b + "Finger1"] - old[b + "Finger4"])))
                thick_scale = lat_scale * thick_to_lat
                rotation = new_hand @ np.diag([lr, lat_scale, thick_scale]) @ old_hand.T
                profiles[side_u]["lat_scale"] = round(lat_scale, 4)
                profiles[side_u]["thick_scale"] = round(thick_scale, 4)
            else:
                c_skin = ratio * (0.94 if name.endswith("_UpperArm") else 0.98)
                cross_s = np.eye(3) + (c_skin - 1.0) * (np.eye(3) - np.outer(u, u))
                rotation = rot @ stretch @ cross_s
            assert np.linalg.det(rotation) > 0.0
            M = np.eye(4); M[:3, :3] = rotation; M[:3, 3] = new[name] - rotation @ old[name]
            maps[name] = M

        # 白纱袖管横截面严格大于内部皮肤（根治袖子后端穿模）
        for s_tag, name, ax, new_ax, rot, c_scale in (
            ("slv_ua", b + "UpperArm", old_u_ax, new_u_ax, upper_map, ratio * 1.08),
            ("slv_fa", b + "Forearm",  old_e_ax, new_e_ax, elbow_map, ratio * 1.04),
        ):
            u = norm_vec(ax)
            lr = float(np.linalg.norm(new_ax)) / max(1e-6, float(np.linalg.norm(ax)))
            stretch = np.eye(3) + (lr - 1.0) * np.outer(u, u)
            cross_s = np.eye(3) + (c_scale - 1.0) * (np.eye(3) - np.outer(u, u))
            rotation = rot @ stretch @ cross_s
            assert np.linalg.det(rotation) > 0.0
            M = np.eye(4); M[:3, :3] = rotation; M[:3, 3] = new[name] - rotation @ old[name]
            maps[f"{s_tag}_{side_u}"] = M

        s_back = -1.0 if side_u == "L" else +1.0
        for digit in range(5):
            for seg in range(3):
                name = key_finger(side_u, digit, seg)
                if seg < 2:
                    ch = key_finger(side_u, digit, seg + 1)
                    x = old[ch] - old[name]; y = new[ch] - new[name]
                    lr = float(np.linalg.norm(y)) / max(1e-6, float(np.linalg.norm(x)))
                else:
                    x = src_tips[(side_u, digit)] - old[name]
                    px = old[name] - old[key_finger(side_u, digit, seg - 1)]
                    py = new[name] - new[key_finger(side_u, digit, seg - 1)]
                    lr = 0.5 * (float(np.linalg.norm(py)) / max(1e-6, float(np.linalg.norm(px))) + ratio)
                old_f = build_frame(x, old_hand[:, 1], old_hand[:, 2]) if digit == 0 else build_frame(x, s_back * old_hand[:, 2], old_hand[:, 1])
                new_f = off_world[name][:3, :3].copy()
                u = norm_vec(x)
                f_rad = ratio * finger_rad_mult * (pinky_rad_boost if digit == 4 else 1.0)
                cross_s = np.eye(3) + (f_rad - 1.0) * (np.eye(3) - np.outer(u, u))
                mat = new_f @ np.diag([lr, 1.0, 1.0]) @ old_f.T @ cross_s
                assert np.linalg.det(mat) > 0.0
                M = np.eye(4); M[:3, :3] = mat; M[:3, 3] = new[name] - mat @ old[name]
                maps[name] = M

    # 远端四指 2D 掌平面 TPS（仅用于 Hand 权重分量！）
    palm_rbfs = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        M_h = maps[b + "Hand"]
        oh = palm_frame(old, side_u)
        p0_h = old[b + "Hand"].copy()
        e_u, e_v = oh[:, 0].copy(), oh[:, 1].copy()
        ctrl_uv = [np.array([0.0, 0.0]), np.array([0.75, 0.0]), np.array([0.75, -0.75]), np.array([0.75, 0.75])]
        ctrl_d = [np.zeros(3) for _ in ctrl_uv]
        for digit in (1, 2, 3, 4):
            fn = key_finger(side_u, digit, 0)
            p_old_f = old[fn]
            p_by_h = (M_h[:3, :3] @ p_old_f) + M_h[:3, 3]
            dv = p_old_f - p0_h
            ctrl_uv.append(np.array([float(dv @ e_u), float(dv @ e_v)]))
            ctrl_d.append(new[fn] - p_by_h)
        C2 = np.array(ctrl_uv); D = np.array(ctrl_d)
        n_c = len(C2)
        r2 = np.sum((C2[:, None, :] - C2[None, :, :]) ** 2, axis=2)
        Phi = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
        Pp = np.hstack([np.ones((n_c, 1)), C2])
        A = np.zeros((n_c + 3, n_c + 3))
        A[:n_c, :n_c] = Phi; A[:n_c, n_c:] = Pp; A[n_c:, :n_c] = Pp.T
        rhs = np.zeros((n_c + 3, 3)); rhs[:n_c] = D
        sol = np.linalg.solve(A, rhs)
        palm_rbfs[side_u] = {"p0": p0_h, "e_u": e_u, "e_v": e_v, "C2": C2, "w": sol[:n_c], "a": sol[n_c:], "hand_bone": b + "Hand"}
    return maps, targets, profiles, palm_rbfs, src_pts


def enforce_sleeve_and_cuff_clearance(
    out_pos: np.ndarray,
    tris_x: list,
    off_world: dict[str, np.ndarray],
    cuff_clearance: float = 0.14,
    sleeve_clearance: float = 0.22,
) -> dict:
    b2_vids = sorted({v for mn, vs, _, _ in tris_x if mn == "body2" for v in vs})
    c2_vids = sorted({v for mn, vs, _, _ in tris_x if mn == "cloth2" for v in vs})
    c2t_vids = sorted({v for mn, vs, _, _ in tris_x if mn == "cloth2_trans" for v in vs})
    b2_arr = np.array(b2_vids, dtype=np.int32)
    pushed_cuff = pushed_slv = 0
    max_push_cuff = max_push_slv = 0.0

    for su in ("L", "R"):
        sgn = +1.0 if su == "L" else -1.0
        UA = off_world[f"{P}{su}_UpperArm"][:3, 3]
        FA = off_world[f"{P}{su}_Forearm"][:3, 3]
        HA = off_world[f"{P}{su}_Hand"][:3, 3]
        segs = [("UA", UA, FA, float(np.linalg.norm(FA - UA))), ("FA", FA, HA, float(np.linalg.norm(HA - FA)))]
        b2_s = b2_arr[out_pos[b2_arr, 0] * sgn > 2.0]
        pb2 = out_pos[b2_s]

        for is_cuff, vids, min_clr in ((True, c2_vids, cuff_clearance), (False, c2t_vids, sleeve_clearance)):
            for vi in (v for v in vids if out_pos[v, 0] * sgn > 2.8):
                p = out_pos[vi]
                best = None
                for tag, A, B, L in segs:
                    u = (B - A) / L
                    s_val = float(np.dot(p - A, u))
                    s_cl = max(0.0, min(L, s_val))
                    d_ax = float(np.linalg.norm(p - (A + s_cl * u)))
                    if best is None or d_ax < best[0]:
                        best = (d_ax, A, u, L, s_val)
                _, A, u, L, s_val = best
                perp = p - (A + s_val * u)
                r_v = float(np.linalg.norm(perp))
                if r_v < 1e-4:
                    continue
                dir_r = perp / r_v
                s_b2 = np.dot(pb2 - A, u)
                m_slice = np.abs(s_b2 - s_val) <= 0.65
                if not np.any(m_slice):
                    continue
                ps_b2 = pb2[m_slice]
                perp_b2 = ps_b2 - (A + np.outer(s_b2[m_slice], u))
                r_b2 = np.linalg.norm(perp_b2, axis=1)
                m_ang = ((perp_b2 @ dir_r) / np.maximum(r_b2, 1e-6)) >= 0.88
                if not np.any(m_ang):
                    continue
                req_r = float(r_b2[m_ang].max()) + min_clr
                if r_v < req_r:
                    delta = req_r - r_v
                    out_pos[vi] = p + delta * dir_r
                    if is_cuff:
                        pushed_cuff += 1; max_push_cuff = max(max_push_cuff, delta)
                    else:
                        pushed_slv += 1; max_push_slv = max(max_push_slv, delta)
    return {
        "pushed_cuff_verts": pushed_cuff, "max_push_cuff_in": round(max_push_cuff, 3),
        "pushed_sleeve_verts": pushed_slv, "max_push_sleeve_in": round(max_push_slv, 3),
    }


def build_style_variant(style_key: str, meta: dict, d_npz, p1_rep: dict) -> dict:
    preset = STYLE_PRESETS[style_key]
    print(f"\n=== [PREVIEW BUILD] {style_key} ({preset['label']}) ===")
    st_dir = PREVIEW_ROOT / f"game_{style_key}"
    arms_dir = PREVIEW_ROOT / f"arms_{style_key}"
    st_dir.mkdir(parents=True, exist_ok=True)
    arms_dir.mkdir(parents=True, exist_ok=True)

    dst_mat_3p = st_dir / "materials" / cfg.MAT_ROOT_3P
    if not dst_mat_3p.exists():
        dst_mat_3p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cfg.GAME_REMAKE_DIR / "materials" / cfg.MAT_ROOT_3P, dst_mat_3p)

    nodes, off_world, _, _ = rpk.load_official_59_arms_zup()
    name_to_id = {n: i for i, n, _ in nodes}

    pos_src, is_sleeve, wdicts, nail_vids, main_sleeve_vids, tris_x, src_bpos, src_tips, slv_trim = (
        extract_1p_with_wrist_cuff(meta, d_npz, p1_rep, shift_in=2.48, rad_scale=1.00)
    )
    maps, targets, profiles, palm_rbfs, src_pts = fit_style_maps(src_bpos, src_tips, off_world, preset)

    # 核心修复：eval_tps 严格仅乘以 Hand 权重 (w_hand)，绝不污染四根手指！
    out_pos = np.zeros_like(pos_src)
    for vi in range(len(pos_src)):
        p = pos_src[vi]
        su = "L" if p[0] >= 0.0 else "R"
        b = f"{P}{su}_"
        wd = wdicts[vi]
        if is_sleeve[vi]:
            w_ua = wd.get(b + "UpperArm", 0.0)
            w_fa = wd.get(b + "Forearm", 0.0) + wd.get(b + "Hand", 0.0)
            ws = w_ua + w_fa
            if ws < 1e-6:
                w_ua, w_fa, ws = 0.0, 1.0, 1.0
            M_ua = maps[f"slv_ua_{su}"]; M_fa = maps[f"slv_fa_{su}"]
            out_pos[vi] = (w_ua / ws) * ((M_ua[:3, :3] @ p) + M_ua[:3, 3]) + (w_fa / ws) * ((M_fa[:3, :3] @ p) + M_fa[:3, 3])
        else:
            p_fa = src_pts[b + "Forearm"]; p_ha = src_pts[b + "Hand"]
            ax = p_ha - p_fa
            t_s = float(np.dot(p - p_fa, ax) / (np.dot(ax, ax) + 1e-12))
            has_f = any("_Finger" in bn and wt > 1e-4 for bn, wt in wd.items())
            if (not has_f) and (0.60 <= t_s <= 1.12) and wd.get(b + "UpperArm", 0.0) < 0.25:
                s_h = smoothstep01((t_s - 0.84) / (1.08 - 0.84))
                p_by_fa = (maps[b + "Forearm"][:3, :3] @ p) + maps[b + "Forearm"][:3, 3]
                p_by_ha = (maps[b + "Hand"][:3, :3] @ p) + maps[b + "Hand"][:3, 3]
                out_pos[vi] = (1.0 - s_h) * p_by_fa + s_h * p_by_ha
                w_hand_eff = s_h
            else:
                acc = np.zeros(3, dtype=np.float64)
                for bn, wt in wd.items():
                    M = maps.get(bn, maps[b + "Hand"])
                    acc += wt * ((M[:3, :3] @ p) + M[:3, 3])
                out_pos[vi] = acc
                w_hand_eff = wd.get(b + "Hand", 0.0)
            # 严格仅按 Hand 权重施加 2D 掌面 TPS（手指顶点 w_hand_eff == 0 -> 零外推歪斜！）
            if w_hand_eff > 1e-5:
                rbf = palm_rbfs[su]
                out_pos[vi] += w_hand_eff * vak.eval_tps(p, rbf, wrist_lock_u=0.75, fade_span=0.55)

    # 裸手 1 级折痕保形 Loop 细分 + 4 轮 Taubin 平滑
    pos_src, out_pos, is_sleeve, wdicts, nail_vids, main_sleeve_vids, tris_x, _ = vak.subdivide_hand_loop_crease_preserving(
        pos_src, out_pos, tris_x, is_sleeve, wdicts, nail_vids, main_sleeve_vids,
        skin_mat_name="body2", relax_factor=0.98, taubin_iters=4, crease_angle_deg=18.0
    )

    # 袖口与白纱袖全段 3D 防穿模净空守护
    clr_stats = enforce_sleeve_and_cuff_clearance(out_pos, tris_x, off_world, cuff_clearance=0.14, sleeve_clearance=0.22)
    print(f"  [CLEARANCE] {clr_stats}")

    skin_weights = [reduced_weights_list(wd) for wd in wdicts]
    vak.smooth_hand_palm_finger_weights(
        out_pos, tris_x, is_sleeve, skin_weights, off_world,
        nail_vids=nail_vids, skin_mat_name="body2", smooth_iters=6
    )

    # 按逆向齐平拱弧 ARCH_MCP_RANGES 精调纯 Hand<->Finger1..4 指根过渡带（与网格拱弧协同对齐！）
    for vi in range(len(out_pos)):
        if is_sleeve[vi] or vi in nail_vids:
            continue
        wm = dict(skin_weights[vi])
        su = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{su}_"
        if any(bn in wm for bn in (b + "UpperArm", b + "Forearm", b + "Forearm_driven", b + "Driven_ulna")):
            continue
        if any(bn.startswith(b + "Finger0") for bn in wm):
            continue
        if any(bn.startswith(b + "Finger") and (bn.endswith("1") or bn.endswith("2")) and wm[bn] > 1e-4 for bn in wm):
            continue
        f_ds = [d for d in (1, 2, 3, 4) if wm.get(key_finger(su, d, 0), 0.0) > 1e-4]
        if len(f_ds) == 1:
            d = f_ds[0]
            fn0, fn1 = key_finger(su, d, 0), key_finger(su, d, 1)
            L0 = float(np.linalg.norm(off_world[fn1][:3, 3] - off_world[fn0][:3, 3]))
            Minv = np.linalg.inv(off_world[fn0])
            lp = Minv[:3, :3] @ out_pos[vi] + Minv[:3, 3]
            if lp[0] < L0 - 0.14:
                x0_d, x1_d = ARCH_MCP_RANGES[d]
                wf = smoothstep01((lp[0] - x0_d) / (x1_d - x0_d))
                if wf <= 1e-4:
                    skin_weights[vi] = [(b + "Hand", 1.0)]
                elif wf >= 1.0 - 1e-4:
                    skin_weights[vi] = [(fn0, 1.0)]
                else:
                    skin_weights[vi] = reduced_weights_list({b + "Hand": 1.0 - wf, fn0: wf})

    _HAND_WS = (0.00, 0.05, 0.10, 0.24, 0.50, 0.81, 1.00)
    for vi in range(len(out_pos)):
        if is_sleeve[vi] or vi in nail_vids:
            continue
        p = out_pos[vi]
        su = "L" if p[0] >= 0.0 else "R"
        b = f"{P}{su}_"
        wm = dict(skin_weights[vi])
        w_fa_orig = wm.get(b + "Forearm", 0.0)
        w_fd = wm.get(b + "Forearm_driven", 0.0)
        w_du = wm.get(b + "Driven_ulna", 0.0)
        w_ha = wm.get(b + "Hand", 0.0)
        w_ua = wm.get(b + "UpperArm", 0.0)
        w_span = w_fa_orig + w_fd + w_du + w_ha
        has_finger = any("_Finger" in bn and wt > 1e-4 for bn, wt in wm.items())
        F = off_world[b + "Forearm"][:3, 3]; H = off_world[b + "Hand"][:3, 3]
        ax = H - F
        t = float(np.dot(p - F, ax) / (np.dot(ax, ax) + 1e-12))
        if w_span > 1e-4 and 0.15 < t < 1.12 and w_ua <= 0.35 and (w_fa_orig > 1e-4 or (not has_finger and w_span > 0.50)):
            r_fa, r_fd, r_du, r_ha = vak.forearm_wrist_blend(t, hand_ctrl_ws=_HAND_WS)
            for k in (b + "Forearm", b + "Forearm_driven", b + "Driven_ulna", b + "Hand"):
                wm.pop(k, None)
            if r_fa > 1e-6: wm[b + "Forearm"] = w_span * r_fa
            if r_fd > 1e-6: wm[b + "Forearm_driven"] = w_span * r_fd
            if r_du > 1e-6: wm[b + "Driven_ulna"] = w_span * r_du
            if r_ha > 1e-6: wm[b + "Hand"] = w_span * r_ha
            skin_weights[vi] = reduced_weights_list(wm)

    for vi in range(len(out_pos)):
        if not is_sleeve[vi]:
            continue
        p = out_pos[vi]
        su = "L" if p[0] >= 0.0 else "R"
        b = f"{P}{su}_"
        wm0 = dict(skin_weights[vi])
        w_ua = wm0.get(b + "UpperArm", 0.0)
        w_rem = max(0.0, 1.0 - w_ua)
        F = off_world[b + "Forearm"][:3, 3]; H = off_world[b + "Hand"][:3, 3]
        ax = H - F
        t = float(np.dot(p - F, ax) / (np.dot(ax, ax) + 1e-12))
        if t > 0.15 and w_rem > 1e-4:
            r_fa, r_fd, r_du, r_ha = vak.forearm_wrist_blend(t, hand_ctrl_ws=_HAND_WS)
            wm = {}
            if w_ua > 1e-6: wm[b + "UpperArm"] = w_ua
            if r_fa > 1e-6: wm[b + "Forearm"] = w_rem * r_fa
            if r_fd > 1e-6: wm[b + "Forearm_driven"] = w_rem * r_fd
            if r_du > 1e-6: wm[b + "Driven_ulna"] = w_rem * r_du
            if r_ha > 1e-6: wm[b + "Hand"] = w_rem * r_ha
            skin_weights[vi] = reduced_weights_list(wm)

    vak.fix_interdigital_webbing_weights(
        out_pos, tris_x, is_sleeve, skin_weights, off_world, nail_vids,
        targets=targets, skin_mat_name="body2",
        hand_anchor_palm=0.64, hand_anchor_back=0.36, u_above_crest=0.44,
        smooth_iters=12, fix_thumb_cleft=True,
    )
    vak.smooth_wrist_weights_topo(
        out_pos, tris_x, is_sleeve, skin_weights, off_world,
        iters=4, lam=0.30, skin_mat_name="body2", t_range=(0.72, 1.13)
    )

    body2_vids = {v for mn, vs, _, _ in tris_x if mn == "body2" for v in vs}
    b2_uv_sample = next(uvs[0] for mn, vs, _, uvs in tris_x if mn == "body2" and abs(float(out_pos[vs[0], 0])) < 8.0)
    n_pre_b2 = len(out_pos)
    out_pos, tris_x, skin_weights, _ = vak.extend_shoulder_domes_to_x(
        out_pos, tris_x, skin_weights, off_world, body2_vids,
        sleeve_mat_name="body2", uv_anchor=(float(b2_uv_sample[0]), float(b2_uv_sample[1])), target_abs_x=2.45
    )
    n_post_b2 = len(out_pos)
    c2t_vids = {v for mn, vs, _, _ in tris_x if mn == "cloth2_trans" for v in vs}
    out_pos, tris_x, skin_weights, dome_c2t = vak.extend_shoulder_domes_to_x(
        out_pos, tris_x, skin_weights, off_world, c2t_vids,
        sleeve_mat_name="cloth2_trans", uv_anchor=(0.984375, 0.875), target_abs_x=2.45
    )
    for vi in range(n_pre_b2, n_post_b2):
        su = "L" if out_pos[vi, 0] >= 0.0 else "R"
        c0 = np.asarray(dome_c2t[su]["c0"], dtype=np.float64)
        pt = np.asarray(dome_c2t[su]["p_tip"], dtype=np.float64)
        denom = abs(float(c0[0] - pt[0]))
        if denom > 1e-4:
            u = float(np.clip((abs(float(out_pos[vi, 0])) - abs(float(pt[0]))) / denom, 0.0, 1.0))
            axis_pt = pt + u * (c0 - pt)
            pull = 0.90 * (1.0 - 0.15 * u)
            out_pos[vi, 1] = float(out_pos[vi, 1] * (1.0 - pull) + axis_pt[1] * pull)
            out_pos[vi, 2] = float(out_pos[vi, 2] * (1.0 - pull) + axis_pt[2] * pull)

    FORBID = ("Clavicle", "Spine", "Neck", "Pelvis", "thumbroot")
    for vi in range(len(skin_weights)):
        wl = [(bn, wt) for bn, wt in skin_weights[vi] if not any(tg in bn for tg in FORBID)]
        if not wl:
            su = "L" if out_pos[vi, 0] >= 0.0 else "R"
            wl = [(f"{P}{su}_UpperArm", 1.0)]
        s = sum(wt for _, wt in wl)
        skin_weights[vi] = [(bn, wt / s) for bn, wt in wl]

    vert_links = {vi: [(name_to_id[bn], wt) for bn, wt in wl] for vi, wl in enumerate(skin_weights)}
    active_v = sorted({v for _, vs, _, _ in tris_x for v in vs})
    msk.unify_coincident_weights(out_pos, active_v, vert_links, max_w=3)
    mat_order = {"body2": 0, "cloth2": 1, "cloth2_trans": 2}
    tris_x.sort(key=lambda t: mat_order[t[0]])

    tris_smd = []
    for mn, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) in tris_x:
        verts3 = [
            (0, out_pos[v0], n0, u0, vert_links[v0]),
            (0, out_pos[v1], n1, u1, vert_links[v1]),
            (0, out_pos[v2], n2, u2, vert_links[v2]),
        ]
        tris_smd.append((mn, verts3))
    msk.write_bodypart_smd(arms_dir / "miredo_arms.smd", nodes, off_world, tris_smd)
    rpk.write_skeleton_smd(arms_dir / "miredo_arms_idle.smd", nodes, off_world)
    shutil.copy2(rpk.ARMS_BONEMERGE_59_QCI, arms_dir / "arms_bonemerge_59.qci")

    qc_p = arms_dir / "v_arms_zoey.qc"
    qc_p.write_text("\n".join([
        '$modelname "weapons/arms/v_arms_zoey.mdl"',
        '$bodygroup "studio"',
        "{",
        '\tstudio "miredo_arms.smd"',
        "}",
        '$surfaceprop "flesh"',
        '$contents "solid"',
        "$mostlyopaque",
        f'$cdmaterials "{cfg.MAT_ROOT_1P}/"',
        '$include "arms_bonemerge_59.qci"',
        '$sequence "idle" "miredo_arms_idle.smd" fps 30',
    ]) + "\n", encoding="utf-8")

    p5orig.write_1p_vmts(st_dir)
    ppk.compile_qc_nekomdl(qc_p, st_dir, PREVIEW_ROOT / f"compile_{style_key}.log", nekomdl_exe=cfg.NEKOMDL_EXE)

    mdl_p = st_dir / "models" / "weapons" / "arms" / "v_arms_zoey.mdl"
    mdl_b = mdl_p.read_bytes()
    vvd_b = mdl_p.with_suffix(".vvd").read_bytes()
    v1_rep = vak.verify_compiled_1p_arms(mdl_b, vvd_b, expected_bones=59)
    wf_rep = p5orig.audit_wrist_slices_and_fingers(mdl_b, vvd_b)

    rep = {
        "style": style_key,
        "label": preset["label"],
        "verify": v1_rep,
        "profiles": profiles,
        "clearance": clr_stats,
        "max_finger_center_err_in": wf_rep["max_finger_center_err_in"],
        "wrist_L": wf_rep["wrist_slices"]["L"]["windows"],
    }
    print(f"  [METRICS {style_key}] max_finger_center_err={rep['max_finger_center_err_in']}\" (NO forced Z-shift!), wrist_L_10.42={rep['wrist_L']['10.42']}")
    return rep


def main() -> None:
    PREVIEW_ROOT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cfg.ORIG_SRC_DIR / "meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(cfg.ORIG_SRC_DIR / "data.npz", allow_pickle=True)
    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))

    all_rep = {}
    for sk in ("round", "slender"):
        all_rep[sk] = build_style_variant(sk, meta, d_npz, p1_rep)

    (PREVIEW_ROOT / "preview_metrics.json").write_text(json.dumps(all_rep, indent=2, ensure_ascii=False), encoding="utf-8")

    render_py = SCRIPT_DIR / "p5_preview_render.py"
    res = subprocess.run(
        [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(render_py)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    print(res.stdout[-1500:])
    if res.returncode != 0:
        print(res.stderr[-2000:])
        raise RuntimeError(f"Preview render failed rc={res.returncode}")

    rd = PREVIEW_ROOT / "renders"
    # 拼图 1：4 格真实 Hand Tester 五指张开对照（原模型 vs 尼克_Miredo参考 vs 方案A圆润手 vs 方案B纤细手）
    p4 = [
        (rd / "palm_01_orig.png",    "01. 原模型 Miredo.fbx 原始左手 (基准参考)"),
        (rd / "palm_02_nick.png",    "02. 参考 尼克_Miredo (模板手指根齐整 | 袖口盖掌穿模)"),
        (rd / "palm_03_round.png",   f"03. 方案A·圆润手 (齐整拱弧指根+原模美甲 | err={all_rep['round']['max_finger_center_err_in']}\")"),
        (rd / "palm_04_slender.png", f"04. 方案B·纤细手 (齐整拱弧指根+原模美甲 | err={all_rep['slender']['max_finger_center_err_in']}\")"),
    ]
    qah.stitch_grid(p4, PREVIEW_ROOT / "compare_4way_palm.png", cols=2, cell_size=(760, 560))

    # 拼图 2：100% 真实 Hand Tester 469986973.vpk + M16 10 格同机位对比
    p10 = [
        (rd / "round_01_ht_spread.png",   "A. 圆润手 — 实机 HandTester 五指张开 (a_fingers f=760)"),
        (rd / "slender_01_ht_spread.png", "B. 纤细手 — 实机 HandTester 五指张开 (a_fingers f=760)"),
        (rd / "round_02_ht_palm80.png",   "A. 圆润手 — 实机 HandTester 掌心屈指 (a_fingers f=80)"),
        (rd / "slender_02_ht_palm80.png", "B. 纤细手 — 实机 HandTester 掌心屈指 (a_fingers f=80)"),
        (rd / "round_03_ht_fist.png",     "A. 圆润手 — 实机 HandTester 常态握拳 (a_idle f=0)"),
        (rd / "slender_03_ht_fist.png",   "B. 纤细手 — 实机 HandTester 常态握拳 (a_idle f=0)"),
        (rd / "round_04_ht_flex690.png",  "A. 圆润手 — 实机 HandTester 极限屈腕 (a_armsout f=690)"),
        (rd / "slender_04_ht_flex690.png","B. 纤细手 — 实机 HandTester 极限屈腕 (a_armsout f=690)"),
        (rd / "round_05_m16.png",         "A. 圆润手 — 91° FOV M16 实景"),
        (rd / "slender_05_m16.png",       "B. 纤细手 — 91° FOV M16 实景"),
    ]
    qah.stitch_grid(p10, PREVIEW_ROOT / "compare_round_vs_slender.png", cols=2, cell_size=(720, 480))
    print(f"=== [PREVIEW DONE] -> {PREVIEW_ROOT / 'compare_4way_palm.png'} & {PREVIEW_ROOT / 'compare_round_vs_slender.png'} ===")


if __name__ == "__main__":
    main()
