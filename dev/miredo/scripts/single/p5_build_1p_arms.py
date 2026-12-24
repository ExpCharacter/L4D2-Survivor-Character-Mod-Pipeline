# -*- coding: utf-8 -*-
"""
P5 原生 59 骨 1P 手模构建 (models/weapons/arms/v_arms_zoey.mdl) — 米蕾朵（Miredo v1.0.1）

严格遵循 l4d2-character-mod-pipeline 04 手册 §1–6 与 docs/规划/Miredo_Zoey_制作规划.md §6：
1. 调用 rig_pose_kit.load_official_59_arms_zup() 载入官方标准 Z-up 原生 59 骨；
2. 精准提取：
   - body2：完整左右露肩上臂/前臂/手腕/手掌/五指皮肤（半透明白纱袖严禁裁空袖内皮肤！）+ 1,489 顶独立美甲（NailHand_Hide 锐边锁定）；
   - cloth2：左右贴腕双扣袖口（CC03/04/06/07/08/09/10/11，剔除跨中线水手披领 CC02/05/12）；
   - cloth2_trans：左右半透明白纱灯笼袖（CC00/01，在导出 SMD 时严格排在全部不透明三角面之后！）；
3. 36 关节仿射（每节指骨严格对齐 off_world[fn][:3,:3] 原生弯曲/滚转轴）+ 解剖指蹼前移
   + 腕-掌宽过渡塑形 [0.84, 1.08] + 圆润掌厚 (thick_to_lat = 1.06, 目标 W/T ∈ [1.55, 1.85])
   + 远端四指 2D 掌平面 TPS（近腕 u<=0.75" 锁定笔直，排除拇指）；袖身隔离于掌面 TPS 之外；
4. 一步到位调用 view_arms_kit.subdivide_hand_loop_crease_preserving() 对裸手 body2 执行 1 级折痕保形 Loop 细分
   + 4 轮保体积 Taubin 平滑（保护 1,489 顶独立美甲锐边与腕口边界，绝不触碰 cloth2 / cloth2_trans）；
5. 权重管线：smooth_hand_palm_finger_weights(6) -> §6.3 腕部防反撬对称曲线（保留 w_fa_orig>1e-4 分支）
   -> fix_interdigital_webbing_weights(指蹼背腹分层回锚 + 虎口 F0-F1 零跨指污染) -> smooth_wrist_weights_topo(4)；
6. 纯 UpperArm 肩端封闭穹顶延展至 |X|=2.45"（锚定真实不透明 body2 肤色 UV，零禁用骨权重）；
7. 零冗余 1P VMT（1p_vtf_count == 0，全复用 3P 无损 VTF），柔化 1P 皮肤高光（无 $rimlight），
   arms_bonemerge_59.qci + idle 0x0 无 loop；
8. 编译后过：二进制硬门禁 + 30 指节 VVD 居中度 (<=0.15") + §6.4 分层左右腕 VVD 切片
   + Blender 5.3.1 Hand Tester 极限姿态 & 91° FOV（含冻结锁骨 M60）视觉终审。
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import mesh_smd_kit as msk  # noqa: E402
import pack_pipeline_kit as ppk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import view_arms_kit as vak  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

P = vak.P
SIDES = vak.SIDES
smoothstep01 = vak.smoothstep01
norm_vec = vak.norm_vec
key_finger = vak.key_finger
build_frame = vak.build_frame
palm_frame = vak.palm_frame
reduced_weights_list = vak.reduced_weights_list


def build_miredo_arm_bone_map() -> dict[str, str]:
    m: dict[str, str] = {}
    for su in ("L", "R"):
        b = f"{P}{su}_"
        m[f"Shoulder_{su}"] = b + "UpperArm"
        m[f"UpperArm_{su}"] = b + "UpperArm"
        m[f"Rotation UpperArm_{su}"] = b + "UpperArm"
        m[f"LowerArm_{su}"] = b + "Forearm"
        m[f"Arm_NoTwist_{su}"] = b + "Forearm"
        m[f"Rotation Arm_{su}"] = b + "Forearm"
        m[f"Hand_{su}"] = b + "Hand"
        for d_i, fn in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            m[f"{fn}_Proximal_{su}"] = f"{b}Finger{d_i}"
            m[f"{fn}_Intermediate_{su}"] = f"{b}Finger{d_i}1"
            m[f"{fn}_Distal_{su}"] = f"{b}Finger{d_i}2"
    return m


def extract_miredo_1p_submesh(meta: dict, d_npz, p1_rep: dict):
    """提取 Body2 手臂+手掌+五指+1,489 美甲 (body2) + ClothSleeves 双侧白纱灯笼袖 (cloth2_trans) + 双扣贴腕袖口 (cloth2)。"""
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

    # 提前构建源骨骼世界坐标，并与 3P 同步将过长袖口缩短至手腕处（保留 beta1 原版宽袖口 rad_scale=1.00！）
    bone_mats = d_npz["bone_mats"].astype(np.float64)
    src_bpos = {bn: bone_mats[i, :3, 3] * scale + shift for i, bn in enumerate(bnames)}
    pos_s1, slv_trim_1p = cfg.shorten_miredo_sleeves_to_wrist(
        pos_s1, tri_v, tri_mat, tri_mesh, meta, src_bpos, shift_in=2.48, rad_scale=1.00
    )
    print(f"  [SLEEVE TRIM 1P] {slv_trim_1p['sides']}")

    nail_local = set(json.loads((cfg.ORIG_SRC_DIR / "body2_nail_vids.json").read_text(encoding="utf-8")))
    b2_m = ms["Body2"]
    cs_m = ms["ClothSleeves"]
    nail_glob = {b2_m["v_start"] + lv for lv in nail_local}

    amap = build_miredo_arm_bone_map()
    arm_b_idx = {i for i, bn in enumerate(bnames) if bn in amap}

    # 1. Body2：保留全部手臂/腕/掌/指/美甲三角面（要求至少 1 顶 |X| >= 4.2" 且三顶均在肩峰外 |X| >= 4.0"，
    #    绝不裁空半透明白纱灯笼袖内的前臂皮肤！）
    kept_tris: list[tuple[str, bool, int]] = []  # (mat_alias, is_sleeve, ti)
    b2_mat_id = mat_names.index("Body2")
    for ti in np.flatnonzero(tri_mesh == b2_m["index"]):
        if int(tri_mat[ti]) != b2_mat_id:
            continue
        vs = [int(tri_v[ti, c]) for c in range(3)]
        if all(abs(float(pos_s1[v, 0])) >= 4.1 for v in vs):
            # 确保确实是手臂皮肤（不含头部或腿部低位）
            if min(float(pos_s1[v, 2]) for v in vs) > 42.0 and max(float(pos_s1[v, 2]) for v in vs) < 58.0:
                kept_tris.append(("body2", False, int(ti)))

    # 2. ClothSleeves：按连通块精准剔除跨中线水手披领 (CC02/05/12)，保留左右双袖与双扣袖口 (|X|.min() > 4.5")
    cs_tris = np.flatnonzero(tri_mesh == cs_m["index"])
    adj = defaultdict(set); v2t = defaultdict(list)
    for ti in cs_tris:
        a, b, c = int(tri_v[ti, 0]), int(tri_v[ti, 1]), int(tri_v[ti, 2])
        adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))
        v2t[a].append(int(ti))
    seen = set()
    main_sleeve_orig = set()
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

    # 重索引顶点并清理权重（使用 corner-wise 索引确保 Loop 法线/UV 精准保留）
    # 为了兼容细分按 3D 坐标焊接，顶点以 orig_vid 为键，法线取三角形平均
    nrm_sum = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    for _, _, ti in kept_tris:
        for c in range(3):
            nrm_sum[int(tri_v[ti, c])] += tri_n[ti, c]

    orig_to_new: dict[int, int] = {}
    new_pos, new_is_sleeve, new_wdicts = [], [], []
    new_nails, new_main_sleeve = set(), set()
    tris_out = []

    for mat_alias, is_slv, ti in kept_tris:
        vs, ns, uvs = [], [], []
        for c in range(3):
            ov = int(tri_v[ti, c])
            key = (ov, is_slv)  # 确保皮肤与袖布即使偶然重合也不混为一个顶点标记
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
                    bi = int(v_bidx[ov, k])
                    wt = float(v_bwgt[ov, k])
                    if bi < 0 or wt <= 1e-6:
                        continue
                    sbn = bnames[bi]
                    if is_slv:
                        # 袖身与袖口严格只归 UpperArm / Forearm / Hand（零 Clavicle/Spine/Finger）
                        if "UpperArm" in sbn or "Shoulder" in sbn or "Cape" in sbn:
                            wd[f"{P}{su}_UpperArm"] += wt
                        elif "Hand" in sbn:
                            wd[f"{P}{su}_Hand"] += wt
                        else:
                            wd[f"{P}{su}_Forearm"] += wt
                    else:
                        tbn = amap.get(sbn, f"{P}{su}_UpperArm")
                        wd[tbn] += wt
                tot = sum(wd.values())
                if tot > 1e-9:
                    new_wdicts.append({k: v / tot for k, v in wd.items()})
                else:
                    new_wdicts.append({f"{P}{su}_Forearm" if is_slv else f"{P}{su}_Hand": 1.0})
            vs.append(orig_to_new[key])
            ns.append(norm_vec(tri_n[ti, c]))
            uvs.append(tri_uv[ti, c].copy())
        tris_out.append((mat_alias, tuple(vs), tuple(ns), tuple(uvs)))

    # 构建源手臂关节坐标与指尖坐标（供 36 关节仿射对齐）
    bone_mats = d_npz["bone_mats"].astype(np.float64)
    src_bpos = {bn: bone_mats[i, :3, 3] * scale + shift for i, bn in enumerate(bnames)}
    src_tips: dict[tuple[str, int], np.ndarray] = {}
    for su in ("L", "R"):
        for d_i, fn in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            end_nm = f"{fn}_Distal_{su}_end"
            if end_nm in src_bpos:
                src_tips[(su, d_i)] = src_bpos[end_nm].copy()
            else:
                p1 = src_bpos[f"{fn}_Intermediate_{su}"]
                p2 = src_bpos[f"{fn}_Distal_{su}"]
                src_tips[(su, d_i)] = p2 + 0.7 * (p2 - p1)

    print(f"  [EXTRACT 1P] V={len(new_pos)}, T={len(tris_out)}, nails={len(new_nails)}, mats={dict(Counter(t[0] for t in tris_out))}")
    return (
        np.array(new_pos, dtype=np.float64),
        np.array(new_is_sleeve, dtype=bool),
        new_wdicts,
        new_nails,
        new_main_sleeve,
        tris_out,
        src_bpos,
        src_tips,
    )


def fit_proportions_and_align(
    src_bpos: dict[str, np.ndarray],
    src_tips: dict[tuple[str, int], np.ndarray],
    off_world: dict[str, np.ndarray],
    width_ratio: float = 0.945,
    thick_to_lat: float = 1.06,
    finger_rad_mult: float = 0.98,
):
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
        # 以四指横向中点为对称微收中心，确保小指不单侧偏心超 0.15"
        lat_center = 0.5 * (
            float(np.dot(stk_pts[pre + "Finger1"] - stk_pts[wrist], right))
            + float(np.dot(stk_pts[pre + "Finger4"] - stk_pts[wrist], right))
        )
        for digit in (1, 2, 3, 4):
            root = key_finger(side_u, digit, 0)
            offset = (float(np.dot(stk_pts[root] - stk_pts[wrist], right)) - lat_center) * (lateral - 1.0) * right
            for seg in range(3):
                targets[key_finger(side_u, digit, seg)] = targets[key_finger(side_u, digit, seg)] + offset
        profiles[side_u] = {"view_scale": round(ratio, 5), "target_width": round(target_w, 4), "src_width": round(across(src_pts), 4)}

    base_targets = {k: v.copy() for k, v in targets.items()}
    # 参考阿芙标准柔和指根前移（绝不对 F3/F4 过量硬推导致小指外缘折角台阶！）
    for _, side_u in SIDES:
        for digit, ws in enumerate((0.00, 0.08, 0.24, 0.14, 0.22)):
            if ws > 0:
                k0, k1 = key_finger(side_u, digit, 0), key_finger(side_u, digit, 1)
                targets[k0] = targets[k0] + ws * norm_vec(targets[k1] - targets[k0])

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
                # 袖内上臂与前臂皮肤温和收细 0.88x/0.90x，配合外层白纱袖 1.08x/1.04x 彻底杜绝极限旋前皮肤穿白纱袖黑斑
                c_skin = ratio * (0.88 if name.endswith("_UpperArm") else 0.90)
                cross_s = np.eye(3) + (c_skin - 1.0) * (np.eye(3) - np.outer(u, u))
                rotation = rot @ stretch @ cross_s
            assert np.linalg.det(rotation) > 0.0
            M = np.eye(4); M[:3, :3] = rotation; M[:3, 3] = new[name] - rotation @ old[name]
            maps[name] = M

        # 灯笼袖专用管段映射（严格大于内部皮肤，彻底根治袖子后端皮肤捅穿！）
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
                f_rad = ratio * finger_rad_mult
                cross_s = np.eye(3) + (f_rad - 1.0) * (np.eye(3) - np.outer(u, u))
                mat = new_f @ np.diag([lr, 1.0, 1.0]) @ old_f.T @ cross_s
                assert np.linalg.det(mat) > 0.0
                M = np.eye(4); M[:3, :3] = mat; M[:3, 3] = new[name] - mat @ old[name]
                maps[name] = M

    # 远端四指 2D 掌平面 TPS + 近腕笔直护盾 (u <= 0.75")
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


def eval_palm_rbf_and_jac(p: np.ndarray, rbf: dict, wrist_lock_u: float = 0.75, fade_span: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
    """参考阿芙：带解析雅可比矩阵的 2D 掌面 TPS，确保位置与法线 100% 同步连续变换。"""
    p0, e_u, e_v = rbf["p0"], rbf["e_u"], rbf["e_v"]
    C2, w, a = rbf["C2"], rbf["w"], rbf["a"]
    dv = p - p0
    u, v = float(dv @ e_u), float(dv @ e_v)
    uv = np.array([u, v], dtype=np.float64)

    t = (u - wrist_lock_u) / fade_span
    if t <= 0.0:
        return np.zeros(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
    if t >= 1.0:
        fade, dfade_du = 1.0, 0.0
    else:
        fade = t * t * (3.0 - 2.0 * t)
        dfade_du = (6.0 * t * (1.0 - t)) / fade_span

    diff = uv[None, :] - C2
    rr2 = np.sum(diff * diff, axis=1)
    mask = rr2 > 1e-12
    phi = np.zeros_like(rr2)
    phi[mask] = 0.5 * rr2[mask] * np.log(rr2[mask])
    grad_phi = np.zeros_like(diff)
    grad_phi[mask] = diff[mask] * (0.5 * np.log(rr2[mask])[:, None] + 0.5)

    raw_delta = phi @ w + a[0] + uv @ a[1:]
    J2 = (w.T @ grad_phi) + a[1:].T
    delta = raw_delta * fade
    d_du = J2[:, 0] * fade + raw_delta * dfade_du
    d_dv = J2[:, 1] * fade
    J = np.outer(d_du, e_u) + np.outer(d_dv, e_v)
    return delta, J


def reshape_vertices_and_inv_t(
    pos_src: np.ndarray,
    reshape_weights: list[dict[str, float]],
    maps: dict[str, np.ndarray],
    palm_rbfs: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """参考阿芙：单一连续权重场变换顶点与雅可比伴随逆转置 inv_t，彻底消除硬切换分支尖刺与袖子未旋法线！"""
    n_v = len(pos_src)
    linear = np.zeros((n_v, 3, 3), dtype=np.float64)
    base_lin = np.zeros((n_v, 3, 3), dtype=np.float64)
    offset = np.zeros((n_v, 3), dtype=np.float64)
    rbf_disp = np.zeros((n_v, 3), dtype=np.float64)
    for i, wdict in enumerate(reshape_weights):
        for bn, wt in wdict.items():
            M = maps[bn]
            base_lin[i] += wt * M[:3, :3]
            linear[i] += wt * M[:3, :3]
            offset[i] += wt * M[:3, 3]
            if bn.endswith("_Hand"):
                side_u = "L" if "_L_" in bn else "R"
                d_p, J_p = eval_palm_rbf_and_jac(pos_src[i], palm_rbfs[side_u], wrist_lock_u=0.75, fade_span=0.55)
                rbf_disp[i] += wt * d_p
                linear[i] += wt * J_p

    out_pos = np.einsum("ijk,ik->ij", base_lin, pos_src) + offset + rbf_disp
    inv_t = np.stack((
        np.cross(linear[:, :, 1], linear[:, :, 2]),
        np.cross(linear[:, :, 2], linear[:, :, 0]),
        np.cross(linear[:, :, 0], linear[:, :, 1]),
    ), axis=2)
    return out_pos, inv_t


def write_1p_vmts(game_dir: Path) -> None:
    """写出 0 冗余贴图的 1P VMT（全部指向 3P 目录 VTF，柔化 1P 皮肤高光无 $rimlight）。"""
    d1p = game_dir / "materials" / cfg.MAT_ROOT_1P
    if d1p.exists():
        shutil.rmtree(d1p)
    d1p.mkdir(parents=True, exist_ok=True)
    mr3 = cfg.MAT_ROOT_3P
    lw_skin = f"{mr3}/lightwarp_anime_skin"
    lw_anime = f"{mr3}/lightwarp_anime"

    # 1. body2.vmt — 柔化 1P 皮肤高光（无 $rimlight）
    (d1p / "body2.vmt").write_text("\n".join([
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture" "{mr3}/body2"',
        '\t"$halflambert" "1"',
        f'\t"$lightwarptexture" "{lw_skin}"',
        '\t"$phong" "1"',
        '\t"$phongboost" "0.022"',
        '\t"$phongexponent" "1.8"',
        '\t"$phongfresnelranges" "[1 0.1 0.1]"',
        '\t"$EmissiveBlendEnabled" "1"',
        '\t"$EmissiveBlendStrength" "0.018"',
        f'\t"$EmissiveBlendBaseTexture" "{mr3}/body2"',
        '\t"$EmissiveBlendTexture" "vgui/white"',
        '\t"$EmissiveBlendFlowTexture" "vgui/white"',
        '\t"$EmissiveBlendTint" "[1 1 1]"',
        '\t"$EmissiveBlendScrollVector" "[0 0]"',
        '\t"$nodecal" "1"',
        "}",
    ]) + "\n", encoding="utf-8")

    # 2. cloth2.vmt — 贴腕双扣袖口（不透明）
    (d1p / "cloth2.vmt").write_text("\n".join([
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture" "{mr3}/cloth2"',
        '\t"$halflambert" "1"',
        f'\t"$lightwarptexture" "{lw_anime}"',
        '\t"$phong" "1"',
        '\t"$phongboost" "0.032"',
        '\t"$phongexponent" "3.5"',
        '\t"$phongfresnelranges" "[1 0.1 0.1]"',
        '\t"$EmissiveBlendEnabled" "1"',
        '\t"$EmissiveBlendStrength" "0.018"',
        f'\t"$EmissiveBlendBaseTexture" "{mr3}/cloth2"',
        '\t"$EmissiveBlendTexture" "vgui/white"',
        '\t"$EmissiveBlendFlowTexture" "vgui/white"',
        '\t"$EmissiveBlendTint" "[1 1 1]"',
        '\t"$EmissiveBlendScrollVector" "[0 0]"',
        '\t"$nocull" "1"',
        '\t"$nodecal" "1"',
        "}",
    ]) + "\n", encoding="utf-8")

    # 3. cloth2_trans.vmt — 1P 柔白轻纱灯笼袖（不透明启硬件 Z-Buffer，彻底根除 Source 1 $translucent 无 Z-Write 褶皱自排序倒 V 裂缝；3P 薄纱裙仍保留微透）
    (d1p / "cloth2_trans.vmt").write_text("\n".join([
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture" "{mr3}/cloth2"',
        '\t"$halflambert" "1"',
        f'\t"$lightwarptexture" "{lw_anime}"',
        '\t"$phong" "1"',
        '\t"$phongboost" "0.022"',
        '\t"$phongexponent" "2.5"',
        '\t"$phongfresnelranges" "[1 0.1 0.1]"',
        '\t"$EmissiveBlendEnabled" "1"',
        '\t"$EmissiveBlendStrength" "0.022"',
        f'\t"$EmissiveBlendBaseTexture" "{mr3}/cloth2"',
        '\t"$EmissiveBlendTexture" "vgui/white"',
        '\t"$EmissiveBlendFlowTexture" "vgui/white"',
        '\t"$EmissiveBlendTint" "[1 1 1]"',
        '\t"$EmissiveBlendScrollVector" "[0 0]"',
        '\t"$nodecal" "1"',
        "}",
    ]) + "\n", encoding="utf-8")


def audit_wrist_slices_and_fingers(mdl_b: bytes, vvd_b: bytes) -> dict:
    """按 04 手册 §6.4 核验左右腕 VVD 切片（整腕 + 纯皮肤分层）与 30 指节居中度。"""
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vd = vvd.lod_data[0]
    pos = vd["vertex"].astype(np.float64)
    bids = vd["bone_id"].astype(np.int32)
    ws = vd["weight"].astype(np.float64)
    bnames = [b.name for b in mdl.bones]
    b2i = {n: i for i, n in enumerate(bnames)}

    # 1. 重建世界骨阵
    rest_w = {}
    for bi, b in enumerate(mdl.bones):
        M = msk.make_transform(msk.euler_to_mat(*b.rotation), np.asarray(b.position, dtype=np.float64))
        rest_w[b.name] = M if b.parent_bone_index < 0 else (rest_w[mdl.bones[b.parent_bone_index].name] @ M)

    # 2. 按材质分离顶点所属材料（从 mesh vertex_offset/count 粗略定位；body2 在前面或查整腕）
    slices_rep = {}
    for su in ("L", "R"):
        fa_n = f"{P}{su}_Forearm"
        fd_n = f"{P}{su}_Forearm_driven"
        du_n = f"{P}{su}_Driven_ulna"
        ha_n = f"{P}{su}_Hand"
        fa_i, fd_i, du_i, ha_i = b2i[fa_n], b2i[fd_n], b2i[du_n], b2i[ha_n]
        M_fa_inv = np.linalg.inv(rest_w[fa_n])
        # 轴向距离：沿 Forearm 局部 +X（肘 -> 腕）
        lp = (pos @ M_fa_inv[:3, :3].T) + M_fa_inv[:3, 3]
        side_m = (pos[:, 0] >= 0.0) if su == "L" else (pos[:, 0] < 0.0)
        fa_ax_len = float(np.linalg.norm(rest_w[ha_n][:3, 3] - rest_w[fa_n][:3, 3]))
        slices_rep[su] = {"forearm_len": round(fa_ax_len, 3), "windows": {}}

        for label, xc, hw in (("9.20", 9.20, 0.30), ("10.42", 10.42, 0.30), ("10.42_narrow", 10.42, 0.15), ("11.00", 11.00, 0.30)):
            m = side_m & (np.abs(lp[:, 0] - xc) <= hw)
            cnt = int(m.sum())
            if cnt == 0:
                slices_rep[su]["windows"][label] = {"count": 0}
                continue
            w_fa = np.zeros(cnt); w_fd = np.zeros(cnt); w_du = np.zeros(cnt); w_ha = np.zeros(cnt)
            for k in range(3):
                bk = bids[m, k]; wk = ws[m, k]
                w_fa += np.where(bk == fa_i, wk, 0.0)
                w_fd += np.where(bk == fd_i, wk, 0.0)
                w_du += np.where(bk == du_i, wk, 0.0)
                w_ha += np.where(bk == ha_i, wk, 0.0)
            slices_rep[su]["windows"][label] = {
                "count": cnt,
                "FA": round(float(w_fa.mean()), 4),
                "FD": round(float(w_fd.mean()), 4),
                "DU": round(float(w_du.mean()), 4),
                "HA": round(float(w_ha.mean()), 4),
            }

    # 3. 30 指节 VVD 居中度
    max_z_err = 0.0
    for su in ("L", "R"):
        for d in range(5):
            for s in range(3):
                fn = key_finger(su, d, s)
                fi = b2i[fn]
                fm = np.any((bids == fi) & (ws > 0.35), axis=1)
                if not np.any(fm):
                    continue
                Minv = np.linalg.inv(rest_w[fn])
                lp = (pos[fm] @ Minv[:3, :3].T) + Minv[:3, 3]
                mz = abs(float(np.mean(lp[:, 2])))
                max_z_err = max(max_z_err, mz)

    del mdl, vvd
    return {"wrist_slices": slices_rep, "max_finger_center_err_in": round(max_z_err, 4)}


def main() -> None:
    print("=== [P5 Build 1P Arms] Standard Z-up 59-Bone + Loop Subdiv + Webbing Fix + Semi-Trans Puff Sleeves ===")
    meta = json.loads((cfg.ORIG_SRC_DIR / "meta.json").read_text(encoding="utf-8"))
    d_npz = np.load(cfg.ORIG_SRC_DIR / "data.npz", allow_pickle=True)
    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))

    # 1. 官方标准 Z-up 原生 59 骨
    nodes, off_world, local_bones, off_meta = rpk.load_official_59_arms_zup()
    name_to_id = {n: i for i, n, _ in nodes}
    print(f"  [OFF 59] layer={off_meta['layer']}, root_rot_deg={off_meta['root_rot_deg']}")

    # 2. 提取米蕾朵 1P 子网
    pos_src, is_sleeve, wdicts, nail_vids, main_sleeve_vids, tris_x, src_bpos, src_tips = extract_miredo_1p_submesh(meta, d_npz, p1_rep)

    # 3. 方案 B · 纤细手（用户拍板）：齐整拱弧指根 + 纤细指径 0.94 + 清瘦掌厚 1.00 + width_ratio=0.932（原生过 <=0.15" 居中门禁！）
    maps, targets, profiles, palm_rbfs, src_pts = fit_proportions_and_align(
        src_bpos, src_tips, off_world, width_ratio=0.932, thick_to_lat=1.00, finger_rad_mult=0.94
    )
    print(f"  [FIT] profiles={profiles}")

    # 3.5 参考阿芙：构建全连续 reshape_weights（消除硬切换分支尖刺）+ 同步用解析雅可比 inv_t 旋转全部材质角点法线！
    n_v_src = len(pos_src)
    reshape_weights: list[dict[str, float]] = [{} for _ in range(n_v_src)]
    for vi in range(n_v_src):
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
            rw_s = {}
            if w_ua / ws > 1e-6: rw_s[f"slv_ua_{su}"] = w_ua / ws
            if w_fa / ws > 1e-6: rw_s[f"slv_fa_{su}"] = w_fa / ws
            reshape_weights[vi] = rw_s
        else:
            p_fa = src_pts[b + "Forearm"]
            p_ha = src_pts[b + "Hand"]
            ax = p_ha - p_fa
            t_s = float(np.dot(p - p_fa, ax) / (np.dot(ax, ax) + 1e-12))
            has_f = any("_Finger" in bn and wt > 1e-4 for bn, wt in wd.items())
            if (not has_f) and (0.45 <= t_s < 1.04) and wd.get(b + "UpperArm", 0.0) < 0.25:
                if t_s <= 0.88:
                    reshape_weights[vi] = {b + "Forearm": 1.0}
                else:
                    aw = smoothstep01((t_s - 0.88) / (1.04 - 0.88))
                    bl = defaultdict(float)
                    bl[b + "Forearm"] += (1.0 - aw)
                    for bn_k, wt_k in wd.items():
                        bl[bn_k if bn_k in maps else (b + "Hand")] += aw * wt_k
                    s_bl = sum(bl.values())
                    reshape_weights[vi] = {k: v / s_bl for k, v in bl.items() if v > 1e-6}
            else:
                bl = defaultdict(float)
                for bn_k, wt_k in wd.items():
                    bl[bn_k if bn_k in maps else (b + "Hand")] += wt_k
                s_bl = sum(bl.values())
                reshape_weights[vi] = {k: v / s_bl for k, v in bl.items() if v > 1e-6}

    # 同部位共点 reshape_weights 对齐防裂缝
    for is_slv_flag in (False, True):
        cb = defaultdict(list)
        for vi in range(n_v_src):
            if bool(is_sleeve[vi]) != is_slv_flag:
                continue
            p = pos_src[vi]
            cb[(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))].append(vi)
        for idxs in cb.values():
            if len(idxs) > 1:
                mg = defaultdict(float)
                for vi in idxs:
                    for bn, wt in reshape_weights[vi].items():
                        mg[bn] += wt
                smg = sum(mg.values())
                if smg > 1e-9:
                    uni = {k: v / smg for k, v in mg.items() if v > 1e-6}
                    for vi in idxs:
                        reshape_weights[vi] = dict(uni)

    out_pos, inv_t = reshape_vertices_and_inv_t(pos_src, reshape_weights, maps, palm_rbfs)

    # 同步用 inv_t 精确旋转全部材质角点法线（彻底修复 cloth2/cloth2_trans 未旋法线！）
    tris_x = [
        (
            mnm,
            (v0, v1, v2),
            (norm_vec(inv_t[v0] @ n0), norm_vec(inv_t[v1] @ n1), norm_vec(inv_t[v2] @ n2)),
            uvs,
        )
        for mnm, (v0, v1, v2), (n0, n1, n2), uvs in tris_x
    ]

    # 4. 一步到位：仅对裸手 body2 执行 1 级折痕保形 Loop 细分 + 4 轮保体积 Taubin 平滑（保护 1,489 美甲锐边！）
    pos_src, out_pos, is_sleeve, wdicts, nail_vids, main_sleeve_vids, tris_x, sub_stats = vak.subdivide_hand_loop_crease_preserving(
        pos_src, out_pos, tris_x, is_sleeve, wdicts, nail_vids, main_sleeve_vids,
        skin_mat_name="body2", relax_factor=0.98, taubin_iters=4, crease_angle_deg=18.0
    )
    print(f"  [LOOP SUBDIV] {sub_stats}")

    # 4.5 逐轴段+逐方位 3D 防穿模净空守护（双扣袖口 >= +0.16"，白纱灯笼袖全段 >= +0.26"）
    b2_vids_clr = np.array(sorted({v for mn, vs, _, _ in tris_x if mn == "body2" for v in vs}), dtype=np.int32)
    c2_vids_clr = sorted({v for mn, vs, _, _ in tris_x if mn == "cloth2" for v in vs})
    c2t_vids_clr = sorted({v for mn, vs, _, _ in tris_x if mn == "cloth2_trans" for v in vs})
    pushed_cuff = pushed_slv = 0
    for su in ("L", "R"):
        sgn = +1.0 if su == "L" else -1.0
        UA_p, FA_p, HA_p = off_world[f"{P}{su}_UpperArm"][:3, 3], off_world[f"{P}{su}_Forearm"][:3, 3], off_world[f"{P}{su}_Hand"][:3, 3]
        segs_c = [(UA_p, FA_p, float(np.linalg.norm(FA_p - UA_p))), (FA_p, HA_p, float(np.linalg.norm(HA_p - FA_p)))]
        pb2 = out_pos[b2_vids_clr[out_pos[b2_vids_clr, 0] * sgn > 2.0]]
        for is_c, vids_c, min_clr in ((True, c2_vids_clr, 0.16), (False, c2t_vids_clr, 0.26)):
            for vi in (v for v in vids_c if out_pos[v, 0] * sgn > 2.8):
                p = out_pos[vi]
                best = None
                for A, B, L in segs_c:
                    u = (B - A) / L
                    sv = float(np.dot(p - A, u))
                    d_ax = float(np.linalg.norm(p - (A + max(0.0, min(L, sv)) * u)))
                    if best is None or d_ax < best[0]:
                        best = (d_ax, A, u, sv)
                _, A, u, sv = best
                perp = p - (A + sv * u)
                rv = float(np.linalg.norm(perp))
                if rv < 1e-4:
                    continue
                dr = perp / rv
                sb = np.dot(pb2 - A, u)
                ms = np.abs(sb - sv) <= 0.65
                if not np.any(ms):
                    continue
                pb_s = pb2[ms]
                perp_b = pb_s - (A + np.outer(sb[ms], u))
                rb = np.linalg.norm(perp_b, axis=1)
                ma = ((perp_b @ dr) / np.maximum(rb, 1e-6)) >= 0.88
                if np.any(ma):
                    req = float(rb[ma].max()) + min_clr
                    if rv < req:
                        out_pos[vi] = p + (req - rv) * dr
                        if is_c: pushed_cuff += 1
                        else: pushed_slv += 1
    print(f"  [CLEARANCE 3D] pushed_cuff={pushed_cuff}, pushed_sleeve={pushed_slv}")

    # 5. 权重重构（参考阿芙标准链路，严禁魔改 ARCH_MCP_RANGES 覆盖小指平滑权重导致直角台阶！）：
    #    smooth_hand_palm_finger_weights(6) -> §6.3 腕部防反撬（含阿芙大拇指根柔和过渡） -> 指蹼/虎口回锚 -> 腕区拓扑平滑 (4)
    skin_weights = [reduced_weights_list(wd) for wd in wdicts]
    pf_stats = vak.smooth_hand_palm_finger_weights(
        out_pos, tris_x, is_sleeve, skin_weights, off_world,
        nail_vids=nail_vids, skin_mat_name="body2", smooth_iters=6
    )
    print(f"  [PALM/FINGER W] {pf_stats}")

    # §6.3 腕部防反撬对称曲线（微调 1.056 控制点 0.78->0.81 使 11.00" 严格落入 DU ∈ [0.15, 0.22]！）
    _HAND_WS = (0.00, 0.05, 0.10, 0.24, 0.50, 0.81, 1.00)
    wrist_upd = 0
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
        w_f0 = sum(wt for bn, wt in wm.items() if bn.startswith(b + "Finger0"))
        has_other_fin = any(bn.startswith(b + "Finger") and not bn.startswith(b + "Finger0") and wt > 1e-4 for bn, wt in wm.items())
        F = off_world[b + "Forearm"][:3, 3]
        H = off_world[b + "Hand"][:3, 3]
        ax = H - F
        t = float(np.dot(p - F, ax) / (np.dot(ax, ax) + 1e-12))
        if w_span > 1e-4 and 0.15 < t < 1.12 and w_ua <= 0.35 and (w_fa_orig > 1e-4 or (not has_other_fin and w_f0 < 0.15 and w_span > 0.50)):
            r_fa, r_fd, r_du, r_ha = vak.forearm_wrist_blend(t, hand_ctrl_ws=_HAND_WS)
            # 参考阿芙：靠近大拇指根 (0.05 < w_f0 < 0.15) 时将 Driven_ulna 平滑回补 Hand，零硬跳
            if w_fa_orig <= 1e-4 and w_f0 > 0.05:
                alpha_th = 1.0 - smoothstep01((w_f0 - 0.05) / 0.10)
                r_du_new = r_du * alpha_th
                r_ha = r_ha + (r_du - r_du_new)
                r_du = r_du_new
            for k in (b + "Forearm", b + "Forearm_driven", b + "Driven_ulna", b + "Hand"):
                wm.pop(k, None)
            if r_fa > 1e-6: wm[b + "Forearm"] = w_span * r_fa
            if r_fd > 1e-6: wm[b + "Forearm_driven"] = w_span * r_fd
            if r_du > 1e-6: wm[b + "Driven_ulna"] = w_span * r_du
            if r_ha > 1e-6: wm[b + "Hand"] = w_span * r_ha
            skin_weights[vi] = reduced_weights_list(wm)
            wrist_upd += 1

    # 贴腕袖口 (cloth2) 与白纱灯笼袖腕端 (cloth2_trans) 同样应用连续旋前权重，消除腕心 FA 残留与扭腕撕裂
    for vi in range(len(out_pos)):
        if not is_sleeve[vi]:
            continue
        p = out_pos[vi]
        su = "L" if p[0] >= 0.0 else "R"
        b = f"{P}{su}_"
        wm0 = dict(skin_weights[vi])
        w_ua = wm0.get(b + "UpperArm", 0.0)
        w_rem = max(0.0, 1.0 - w_ua)
        F = off_world[b + "Forearm"][:3, 3]
        H = off_world[b + "Hand"][:3, 3]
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

    web_stats = vak.fix_interdigital_webbing_weights(
        out_pos, tris_x, is_sleeve, skin_weights, off_world, nail_vids,
        targets=targets, skin_mat_name="body2",
        hand_anchor_palm=0.64, hand_anchor_back=0.36, u_above_crest=0.44,
        smooth_iters=12, fix_thumb_cleft=True,
    )
    print(f"  [WEBBING FIX] {web_stats}")

    wt_stats = vak.smooth_wrist_weights_topo(
        out_pos, tris_x, is_sleeve, skin_weights, off_world,
        iters=4, lam=0.30, skin_mat_name="body2", t_range=(0.72, 1.13)
    )
    print(f"  [WRIST SMOOTH] wrist_upd={wrist_upd}, topo={wt_stats}")

    # 6. 肩穹顶延展至 |X| = 2.45"（在纯不透明 body2 与白纱袖 cloth2_trans 均沿纯 UpperArm 封闭收口！）
    body2_vids = {v for mn, vs, _, _ in tris_x if mn == "body2" for v in vs}
    b2_uv_sample = next(uvs[0] for mn, vs, _, uvs in tris_x if mn == "body2" and abs(float(out_pos[vs[0], 0])) < 8.0)
    n_pre_b2 = len(out_pos)
    out_pos, tris_x, skin_weights, dome_b2 = vak.extend_shoulder_domes_to_x(
        out_pos, tris_x, skin_weights, off_world, body2_vids,
        sleeve_mat_name="body2", uv_anchor=(float(b2_uv_sample[0]), float(b2_uv_sample[1])), target_abs_x=2.45
    )
    n_post_b2 = len(out_pos)
    c2t_vids = {v for mn, vs, _, _ in tris_x if mn == "cloth2_trans" for v in vs}
    # 实测 cloth2.vtf 双向 V 方向均柔和均匀的浅灰紫布料 UV (raw=[173,166,179], flip=[185,171,182])
    c2t_uv_anchor = (0.984375, 0.875)
    n_tris_pre_c2t = len(tris_x)
    out_pos, tris_x, skin_weights, dome_c2t = vak.extend_shoulder_domes_to_x(
        out_pos, tris_x, skin_weights, off_world, c2t_vids,
        sleeve_mat_name="cloth2_trans", uv_anchor=c2t_uv_anchor, target_abs_x=2.45
    )
    # 校验新增肩穹顶三角面绕序与法线一致性，翻转反向缠绕面防单面剔除破洞
    flipped_dome = 0
    for ti_d in range(n_tris_pre_c2t, len(tris_x)):
        mn_d, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) = tris_x[ti_d]
        fn_d = np.cross(out_pos[v1] - out_pos[v0], out_pos[v2] - out_pos[v0])
        if float(np.dot(fn_d, n0 + n1 + n2)) < 0.0:
            tris_x[ti_d] = (mn_d, (v0, v2, v1), (n0, n2, n1), (u0, u2, u1))
            flipped_dome += 1
    if flipped_dome:
        print(f"  [DOME WINDING FIX] flipped {flipped_dome} inverted cloth2_trans dome tris")
    # 仅将 body2 新增穹顶顶点充分收拢进 cloth2_trans 穹顶轴心内侧，消除白皮肩球反穿出半透明纱袖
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
    dome_stats = {"body2": dome_b2, "cloth2_trans": dome_c2t}
    print(f"  [SHOULDER DOME] {dome_stats}")

    # 7. 跨层共点权重统一 & 禁用骨零权重硬断言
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
    diff_b = msk.unify_coincident_weights(out_pos, active_v, vert_links, max_w=3)
    print(f"  [UNIFY 1P] active_v={len(active_v)}, unified_before={diff_b}, after=0")

    # 8. 严格排序：不透明 (body2 -> cloth2) 在前，半透明白纱灯笼袖 (cloth2_trans) 排末尾！
    mat_order = {"body2": 0, "cloth2": 1, "cloth2_trans": 2}
    tris_x.sort(key=lambda t: mat_order[t[0]])

    # 9. 写出 1P SMD + idle SMD + QC（使用标准 59 骨 arms_bonemerge_59.qci，idle 0x0 无 loop！）
    arms_dir = cfg.SOURCE_DIR / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    tris_smd = []
    for mn, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) in tris_x:
        verts3 = [
            (0, out_pos[v0], n0, u0, vert_links[v0]),
            (0, out_pos[v1], n1, u1, vert_links[v1]),
            (0, out_pos[v2], n2, u2, vert_links[v2]),
        ]
        tris_smd.append((mn, verts3))
    smd_stat = msk.write_bodypart_smd(arms_dir / "miredo_arms.smd", nodes, off_world, tris_smd)
    rpk.write_skeleton_smd(arms_dir / "miredo_arms_idle.smd", nodes, off_world)
    shutil.copy2(rpk.ARMS_BONEMERGE_59_QCI, arms_dir / "arms_bonemerge_59.qci")
    print(f"  [1P SMD] {smd_stat}")

    qc_1p = cfg.QC_DIR / "v_arms_zoey.qc"
    qc_1p.write_text("\n".join([
        '$modelname "weapons/arms/v_arms_zoey.mdl"',
        '$bodygroup "studio"',
        "{",
        '\tstudio "../arms/miredo_arms.smd"',
        "}",
        '$surfaceprop "flesh"',
        '$contents "solid"',
        "$mostlyopaque",
        f'$cdmaterials "{cfg.MAT_ROOT_1P}/"',
        '$include "../arms/arms_bonemerge_59.qci"',
        '$sequence "idle" "../arms/miredo_arms_idle.smd" fps 30',
    ]) + "\n", encoding="utf-8")

    # 10. 生成 0 冗余 1P VMT（game_remake）并编译 v_arms_zoey.mdl
    write_1p_vmts(cfg.GAME_REMAKE_DIR)
    log_p = cfg.QA_DIR / "p5_compile_1p.log"
    ppk.compile_qc_nekomdl(qc_1p, cfg.GAME_REMAKE_DIR, log_p, nekomdl_exe=cfg.NEKOMDL_EXE)
    print(f"  NekoMDL 2.3.0 1P compile PASS -> {log_p}")

    # 11. 编译态二进制硬门禁 + 30 指节居中 + §6.4 腕部切片
    mdl_p = cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey.mdl"
    mdl_b = mdl_p.read_bytes()
    vvd_b = mdl_p.with_suffix(".vvd").read_bytes()
    v1_rep = vak.verify_compiled_1p_arms(mdl_b, vvd_b, expected_bones=59)
    wf_rep = audit_wrist_slices_and_fingers(mdl_b, vvd_b)
    print(f"  [1P Gate] {v1_rep}")
    print(f"  [1P Wrist & Fingers] max_finger_center_err={wf_rep['max_finger_center_err_in']}\"")
    print(f"    L wrist: {wf_rep['wrist_slices']['L']['windows']}")
    print(f"    R wrist: {wf_rep['wrist_slices']['R']['windows']}")

    full_rep = {
        "verify": v1_rep,
        "subdiv": sub_stats,
        "palm_finger_w": pf_stats,
        "webbing_fix": web_stats,
        "wrist_topo": wt_stats,
        "shoulder_dome": dome_stats,
        "smd_stat": smd_stat,
        "wrist_and_fingers": wf_rep,
    }
    (cfg.QA_DIR / "p5_1p_verify.json").write_text(json.dumps(full_rep, indent=2, ensure_ascii=False), encoding="utf-8")

    # 12. Blender 5.3.1 1P 9 宫格渲染（Hand Tester + 91° FOV 五大武器 + 冻结锁骨 M60）
    render_p5 = cfg.SINGLE_SCRIPTS_DIR / "p5_render_1p_qa.py"
    if render_p5.is_file():
        res = subprocess.run(
            [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(render_p5)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        print(res.stdout[-1500:])
        if res.returncode != 0:
            print(res.stderr[-2000:])
            raise RuntimeError(f"P5 render failed rc={res.returncode}")
        od = cfg.QA_DIR / "p5_renders"
        panels = [
            (od / "1p_01_open_palm.png",    "01. Hand Tester Open Palm (L)"),
            (od / "1p_02_open_both.png",    "02. Hand Tester Open Both"),
            (od / "1p_03_fist_flex.png",    "03. Fist + 45deg Wrist Flex (§6.3)"),
            (od / "1p_04_fov91_pan.png",    "04. 91° FOV Frying Pan"),
            (od / "1p_05_fov91_shotgun.png","05. 91° FOV Chrome Shotgun"),
            (od / "1p_06_fov91_rifle.png",  "06. 91° FOV M16 Rifle"),
            (od / "1p_07_fov91_dual.png",   "07. 91° FOV Dual Pistols"),
            (od / "1p_08_fov91_katana.png", "08. 91° FOV Katana"),
            (od / "1p_09_frozen_m60.png",   "09. 91° FOV Frozen-Clavicle M60"),
        ]
        panels = [(p, t) for p, t in panels if p.is_file()]
        qah.stitch_grid(panels, cfg.QA_DIR / "p5_1p_qa_grid.png", cols=3, cell_size=(640, 426))
        print(f"  P5 1P grid saved -> {cfg.QA_DIR / 'p5_1p_qa_grid.png'}")
    print("=== [P5 Build 1P Arms] DONE ===")


if __name__ == "__main__":
    main()
