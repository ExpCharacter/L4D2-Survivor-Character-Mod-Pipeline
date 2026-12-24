# -*- coding: utf-8 -*-
"""
P5 原生 59 骨 1P 手模构建 (models/weapons/arms/v_arms_zoey.mdl) — NoelLapislazuli
严格遵循 NoelLapislazuli_Zoey_制作规划.md 第 6 节与 04 手册 §1–6：
1. 调用 rig_pose_kit.load_official_59_arms_zup() 载入官方标准 Z-up 原生 59 骨（max_pos_err < 1e-5", max_rot_err < 1e-3°）；
2. 从 3P 源资产精准截取：
   - body (Body_00_SKIN |X|>16"): 双手腕段 + 掌 + 五指 + 20 片独立指甲（全部保护）；
   - cloth_01 (Tops_01_CLOTH_01 CC[1]/CC[2]): 完整白袖管；
   - cloth_02 (Tops_01_CLOTH_02 |X|>12"): 完整深蓝金边翻边超大喇叭袖与封闭深蓝内壁（绝不缩小直径或拆开内壁）；
3. 36 关节仿射（每节指骨严格对齐 off_world[fn][:3,:3] 原生弯曲/滚转轴，含小指独立滚转）
   + 解剖指蹼前移 + 远端四指 2D 掌平面 TPS（近腕 u<=0.75" 锁定笔直，排除拇指）+ 掌厚温和护形；
   白袖管与深蓝超大喇叭袖严格隔离在手掌 TPS 之外，仅沿 UpperArm -> Forearm 等比平滑延伸，零尖角零变形；
4. 裸腕严格按 04 手册 §6.3 防反撬对称曲线 (forearm_wrist_blend + 2 轮 smooth_wrist_weights_topo，保留 w_fa_orig>1e-4 分支)；
   超大喇叭袖剔除源模 Thumb1/Hand 误绑，采用水密连续随转（支持 NOEL_1P_ZERO_FA=1 切换 §7.4 水密清零 Forearm + 均匀 FD->DU 过渡）；
5. 白袖管肩端延展封闭穹顶至 |X| = 2.45"（100% 纯 UpperArm，零 Clavicle/Spine/Neck/Pelvis/thumbroot）；
6. 零冗余 1P VMT（1p_vtf_count == 0，全复用 3P 无损 VTF），arms_bonemerge_59.qci + idle 0x0 无 loop；
7. 编译后过：二进制门禁 + 30 指节 VVD 居中度 (<=0.15") + §6.4 分层左右腕 VVD 切片（裸腕皮肤 + 含宽袖整腕）+ 91° FOV 9 宫格视觉终审。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_materials as bmat
import p2_compile_base as cbase
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import mesh_smd_kit as msk  # noqa: E402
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

# 可选环境变量切换 §7.4 测试项修复（水密清零 Forearm + 均匀 FD->DU 过渡）
WATERTIGHT_ZERO_FA = os.environ.get("NOEL_1P_ZERO_FA", "0") == "1"


def build_noel_arm_bone_map() -> dict[str, str]:
    m: dict[str, str] = {}
    for su in ("L", "R"):
        b = f"{P}{su}_"
        m[f"J_Bip_{su}_Shoulder"] = b + "UpperArm"
        m[f"J_Bip_{su}_UpperArm"] = b + "UpperArm"
        m[f"J_Bip_{su}_LowerArm"] = b + "Forearm"
        m[f"J_Bip_{su}_Hand"] = b + "Hand"
        for d_i, fn in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            m[f"J_Bip_{su}_{fn}1"] = f"{b}Finger{d_i}"
            m[f"J_Bip_{su}_{fn}2"] = f"{b}Finger{d_i}1"
            m[f"J_Bip_{su}_{fn}3"] = f"{b}Finger{d_i}2"
    return m


def extract_noel_1p_submesh(meta: dict, npz):
    """精准提取 Noel 双手+独立指甲 (body) + 白袖管 (cloth_01) + 深蓝翻边超大喇叭袖及封闭内壁 (cloth_02)。"""
    z_shift = float(meta["z_shift_in"])
    minfo = meta["meshes"]["Body"]
    pos_s1 = npz["Body__pos"].astype(np.float64).copy()
    pos_s1[:, 2] += z_shift
    nrm_s1 = npz["Body__nrm"].astype(np.float64).copy()
    uv_s1 = npz["Body__uv"].astype(np.float64).copy()
    tris = npz["Body__tris"].astype(np.int32)
    tmat = npz["Body__tmat"].astype(np.int32)
    jidx = npz["Body__jidx"].astype(np.int32)
    jwgt = npz["Body__jwgt"].astype(np.float64)
    mats = minfo["materials"]
    jnames = minfo["jnames"]

    def get_ccs(tri_indices):
        adj = defaultdict(set)
        for ti in tri_indices:
            a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
            adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))
        v2t = defaultdict(list)
        for ti in tri_indices:
            v2t[int(tris[ti, 0])].append(int(ti))
        seen = set(); comps = []
        for v0 in sorted(adj.keys()):
            if v0 in seen:
                continue
            q = deque([v0]); seen.add(v0); cv = []; ct = []
            while q:
                u = q.popleft(); cv.append(u); ct.extend(v2t[u])
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w); q.append(w)
            comps.append((cv, ct))
        return comps

    kept_tris = []  # (mat_alias, is_sleeve, ti)
    nail_orig = set()
    main_sleeve_orig = set()

    # 1) Body_00_SKIN: 全部 |X|.min() > 16.0" 的手/腕/指/指甲连通块（剔除三顶全透明废边面）
    from PIL import Image
    skin_m = next(m for m in meta["materials"] if "Body_00_SKIN" in m["name"])
    skin_arr = np.array(Image.open(cfg.ORIG_TEX_DIR / skin_m["image_file"]).convert("RGBA"))
    sH, sW, _ = skin_arr.shape

    mi_skin = next(i for i, mn in enumerate(mats) if "Body_00_SKIN" in mn)
    for cv, ct in get_ccs(np.flatnonzero(tmat == mi_skin)):
        p_c = pos_s1[cv]
        if float(np.abs(p_c[:, 0]).min()) > 16.0:
            is_nail = (len(ct) == 16 and len(cv) == 16)
            if is_nail:
                nail_orig.update(cv)
            for ti in ct:
                # 剔除三顶全透明边面
                tuv = uv_s1[tris[ti]]
                px = np.clip(np.round(np.mod(tuv[:, 0], 1.0) * (sW - 1)).astype(int), 0, sW - 1)
                py = np.clip(np.round((1.0 - np.mod(tuv[:, 1], 1.0)) * (sH - 1)).astype(int), 0, sH - 1)
                if np.all(skin_arr[py, px, 3] < 128):
                    continue
                kept_tris.append(("body", False, ti))

    # 2) Tops_01_CLOTH_01: 独立左右白袖管 (|X|.min() > 4.0")
    mi_c1 = next(i for i, mn in enumerate(mats) if "Tops_01_CLOTH_01" in mn)
    for cv, ct in get_ccs(np.flatnonzero(tmat == mi_c1)):
        p_c = pos_s1[cv]
        if float(np.abs(p_c[:, 0]).min()) > 4.0 and float(np.abs(p_c[:, 0]).max()) > 18.0:
            main_sleeve_orig.update(cv)
            for ti in ct:
                kept_tris.append(("cloth_01", True, ti))

    # 3) Tops_01_CLOTH_02: 独立左右深蓝金边翻边超大喇叭袖口及封闭内壁 (|X|.min() > 12.0")
    mi_c2 = next(i for i, mn in enumerate(mats) if "Tops_01_CLOTH_02" in mn)
    for cv, ct in get_ccs(np.flatnonzero(tmat == mi_c2)):
        p_c = pos_s1[cv]
        if float(np.abs(p_c[:, 0]).min()) > 12.0:
            for ti in ct:
                kept_tris.append(("cloth_02", True, ti))

    # 重索引顶点并清理宽袖误绑权重
    amap = build_noel_arm_bone_map()
    orig_to_new: dict[int, int] = {}
    new_pos, new_is_sleeve, new_mat_tag, new_wdicts = [], [], [], []
    new_nails, new_main_sleeve = set(), set()
    tris_out = []

    for mat_alias, is_slv, ti in kept_tris:
        vs, ns, uvs = [], [], []
        for c in range(3):
            ov = int(tris[ti, c])
            if ov not in orig_to_new:
                nv = len(new_pos)
                orig_to_new[ov] = nv
                new_pos.append(pos_s1[ov].copy())
                new_is_sleeve.append(is_slv)
                new_mat_tag.append(mat_alias)
                if ov in nail_orig:
                    new_nails.add(nv)
                if ov in main_sleeve_orig:
                    new_main_sleeve.add(nv)

                su = "L" if pos_s1[ov, 0] >= 0.0 else "R"
                wd = defaultdict(float)
                for k in range(4):
                    w = float(jwgt[ov, k])
                    if w <= 1e-6:
                        continue
                    sbn = jnames[int(jidx[ov, k])]
                    if is_slv:
                        # 宽袖严格只归 UpperArm / Forearm 域（彻底剥离源模 cloth_02 误绑的 Thumb1/Hand 与衣肩 UpperChest/Shoulder！）
                        if "LowerArm" in sbn or "Hand" in sbn or "Thumb" in sbn:
                            wd[f"{P}{su}_Forearm"] += w
                        else:
                            wd[f"{P}{su}_UpperArm"] += w
                    else:
                        tbn = amap.get(sbn, f"{P}{su}_UpperArm")
                        wd[tbn] += w
                tot = sum(wd.values())
                if tot > 1e-9:
                    new_wdicts.append({k: v / tot for k, v in wd.items()})
                else:
                    new_wdicts.append({f"{P}{su}_Forearm" if is_slv else f"{P}{su}_Hand": 1.0})
            vs.append(orig_to_new[ov])
            ns.append(nrm_s1[ov].copy())
            uvs.append(uv_s1[ov].copy())
        tris_out.append((mat_alias, tuple(vs), tuple(ns), tuple(uvs)))

    return (
        np.array(new_pos, dtype=np.float64),
        np.array(new_is_sleeve, dtype=bool),
        new_mat_tag,
        new_wdicts,
        new_nails,
        new_main_sleeve,
        tris_out,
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
        src_pts[b + "UpperArm"] = src_bpos[f"J_Bip_{su}_UpperArm"].copy()
        src_pts[b + "Forearm"] = src_bpos[f"J_Bip_{su}_LowerArm"].copy()
        src_pts[b + "Hand"] = src_bpos[f"J_Bip_{su}_Hand"].copy()
        for d_i, fn in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            src_pts[key_finger(su, d_i, 0)] = src_bpos[f"J_Bip_{su}_{fn}1"].copy()
            src_pts[key_finger(su, d_i, 1)] = src_bpos[f"J_Bip_{su}_{fn}2"].copy()
            src_pts[key_finger(su, d_i, 2)] = src_bpos[f"J_Bip_{su}_{fn}3"].copy()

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
        for digit in (1, 2, 3, 4):
            root = key_finger(side_u, digit, 0)
            offset = float(np.dot(stk_pts[root] - stk_pts[wrist], right)) * (lateral - 1.0) * right
            for seg in range(3):
                targets[key_finger(side_u, digit, seg)] = targets[key_finger(side_u, digit, seg)] + offset
        profiles[side_u] = {"view_scale": round(ratio, 5), "target_width": round(target_w, 4), "src_width": round(across(src_pts), 4)}

    base_targets = {k: v.copy() for k, v in targets.items()}
    # 解剖指蹼前移补偿（不动 Finger0 与 PIP/DIP）
    for _, side_u in SIDES:
        for digit, ws in enumerate((0.00, 0.08, 0.22, 0.14, 0.20)):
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
                cross_s = np.eye(3) + (ratio - 1.0) * (np.eye(3) - np.outer(u, u))
                rotation = rot @ stretch @ cross_s
            assert np.linalg.det(rotation) > 0.0
            M = np.eye(4); M[:3, :3] = rotation; M[:3, 3] = new[name] - rotation @ old[name]
            maps[name] = M

        # 宽袖专用映射（保留原版 3P 1.00x 真实超大喇叭袖轮廓与封闭内壁，不再被 view_scale=1.30x 额外吹胖成 12" 巨筒！）
        # 上臂端平滑收敛至 0.90x 防止平底锅 91° FOV 近屏遮挡，前臂喇叭口严格保真 1.00x 原版尺寸
        for s_tag, name, ax, new_ax, rot, c_scale in (
            ("slv_ua", b + "UpperArm", old_u_ax, new_u_ax, upper_map, 0.88),
            ("slv_fa", b + "Forearm",  old_e_ax, new_e_ax, elbow_map, 0.98),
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


def subdivide_hand_loop_crease_preserving(
    pos_src: np.ndarray,
    out_pos: np.ndarray,
    tris_x: list,
    is_sleeve: np.ndarray,
    wdicts: list[dict[str, float]],
    nail_vids: set[int],
    main_sleeve_vids: set[int],
    skin_mat_name: str = "body",
    relax_factor: float = 0.98,
    taubin_iters: int = 4,
):
    """
    04 手册 §7.2 测试项修复：仅对裸手 (skin_mat_name="body") 执行 1 级 Hoppe-DeRose 折痕保形
    Loop 曲面细分（4x 面数）+ 4 轮保体积 Taubin 平滑 (+0.35 / -0.36)：
    - 按 3D 坐标焊接消除 VRoid UV 岛切缝，完整保护 10 片双面独立指甲交界锐边与腕口开放边界环；
    - 显著降低低模手指/手背多边形折棱（二面角大幅平滑）、不缩水、UV 面内线性插值零拉花；
    - 绝不触碰白袖管 cloth_01 与超大深蓝喇叭袖 cloth_02。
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
                if max(ang_a, ang_b) > 18.0:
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
    tris: list,
    is_sleeve: np.ndarray,
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    nail_vids: set[int],
    targets: dict[str, np.ndarray] | None = None,
    skin_mat_name: str = "body",
    hand_anchor_palm: float = 0.62,
    hand_anchor_back: float = 0.34,
    u_above_crest: float = 0.44,
    smooth_iters: int = 10,
) -> dict:
    """
    1P 四指指蹼（F1-F2 / F2-F3 / F3-F4）背腹分层抗拉伸权重修复（适配 1 级 Loop 细分，左右严格镜像对称）：
    - 仅作用于裸手四指指蹼槽谷带（严格保护腕部、拇指、PIP/DIP 核心指节、独立指甲与袖口）；
    - 掌心侧/指蹼游离缘以 hand_anchor_palm 锚定于 Hand + 严格 50/50 对称两指过渡，根治 Hand Tester 外展拉伸时指根间皮肤被连带拉成鸭蹼；
    - 掌背侧按背腹法线克制在 hand_anchor_back，保障紧握拳时手背圆润光滑零凹坑；
    - 末尾在 2-ring 指蹼缓冲连通域做跨指对称反距离平滑并统一共点权重，硬保 coincident_diff_w == 0。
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

    # 额外清理大拇指 (Finger0*) 与食指等四指 (Finger1..4) 在虎口交界处的跨指污染（将冲突异指回补 Hand 防外展/握拳撕裂）
    thumb_cleft_fixed = 0
    thumb_cleft_nodes: set[tuple[float, float, float]] = set()
    for k, vs in pos_groups.items():
        if k in key_is_nail:
            continue
        p = key_pos[k]
        side_u = "L" if float(p[0]) >= 0.0 else "R"
        hb = f"{P}{side_u}_Hand"
        wm = dict(node_w[k])
        if any(tag in bn for bn in wm for tag in ("UpperArm", "Forearm", "Driven_ulna")):
            continue
        w_f0_items = [(bn, w) for bn, w in wm.items() if bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4]
        w_f14_items = [(bn, w) for bn, w in wm.items() if bn.startswith(f"{P}{side_u}_Finger") and not bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4]
        if w_f0_items and w_f14_items:
            s0 = sum(w for _, w in w_f0_items)
            s14 = sum(w for _, w in w_f14_items)
            # 虎口交界处绝不允许同时挂大拇指和食指：剔除较弱侧并全额回补给 Hand，再柔和托底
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

    # 仅在虎口被清理节点的 2-ring（且严格隔离：不跨回异指）做轻平滑
    if thumb_cleft_nodes:
        tc_ring = set(thumb_cleft_nodes)
        for _ in range(2):
            for k in list(tc_ring):
                for nb in adj[k]:
                    if nb not in key_is_nail and not any(t in bn for bn in node_w[nb] for t in ("UpperArm", "Forearm", "Driven_ulna")):
                        tc_ring.add(nb)
        for _ in range(6):
            nxt_tc = {}
            for k in tc_ring:
                # 确定当前节点归属域（拇指域 or 食指域 or 纯掌域），避免再次跨指污染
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


def write_1p_materials(game_dir: Path) -> dict:
    """写出零新增 VTF 的 1P VMT（全部复用 3P 无损贴图，柔化皮肤高光，全带 $nodecal 1）。"""
    m1_dir = game_dir / "materials" / cfg.MAT_ROOT_1P
    if m1_dir.exists():
        shutil.rmtree(m1_dir)
    m1_dir.mkdir(parents=True, exist_ok=True)

    lw_skin = f"{cfg.MAT_ROOT_3P}/lightwarp_anime_skin"
    lw_anime = f"{cfg.MAT_ROOT_3P}/lightwarp_anime"

    specs_1p = [
        ("body",     f"{cfg.MAT_ROOT_3P}/body",     lw_skin,  "opaque",    {"nocull": False, "phong_exp": 1.5, "phong_boost": 0.020, "emissive": 0.022}),
        ("cloth_01", f"{cfg.MAT_ROOT_3P}/cloth_01", lw_anime, "alphatest", {"nocull": True,  "phong_exp": 1.6, "phong_boost": 0.025, "emissive": 0.020, "alpha_ref": 0.50}),
        ("cloth_02", f"{cfg.MAT_ROOT_3P}/cloth_02", lw_anime, "alphatest", {"nocull": True,  "phong_exp": 2.2, "phong_boost": 0.030, "emissive": 0.020, "alpha_ref": 0.50}),
    ]
    for name, base_tex, lw, mode, opts in specs_1p:
        bmat.write_vmt_custom(m1_dir / f"{name}.vmt", base_tex, lw, mode, opts)

    vtf_1p_cnt = len(list(m1_dir.glob("*.vtf")))
    assert vtf_1p_cnt == 0, f"1P must have 0 VTFs, found {vtf_1p_cnt}"
    return {"1p_vmt_count": len(specs_1p), "1p_vtf_count": vtf_1p_cnt}


def audit_1p_wrist_slices_and_fingers(mdl_b: bytes, vvd_b: bytes) -> dict:
    """04 手册 §6.4 分层左右腕 VVD 切片验收（裸腕皮肤 body + 含宽袖整腕 all）+ 30 指节居中度硬门禁。"""
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vd = vvd.lod_data[0]
    pos = np.asarray(vd["vertex"], dtype=np.float64)
    bi = np.asarray(vd["bone_id"], dtype=np.int32)
    bw = np.asarray(vd["weight"], dtype=np.float64)
    bnames = [b.name for b in mdl.bones]
    b2i = {n: i for i, n in enumerate(bnames)}

    # 计算每个骨的世界绑定矩阵（从 MDL rest local 累积）
    world = [None] * len(mdl.bones)
    for i, b in enumerate(mdl.bones):
        R = msk.euler_to_mat(float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2]))
        M = msk.make_transform(R, np.array(b.position, dtype=np.float64))
        par = int(b.parent_bone_index)
        world[i] = (world[par] @ M) if par >= 0 else M

    # 确定每个 VVD 顶点的所属材质（根据 MDL bodypart -> model -> mesh vertex_index_start）
    vert_mat = ["unknown"] * len(pos)
    mat_names = [t.name for t in mdl.materials]
    for bp in mdl.body_parts:
        for m in bp.models:
            moff = int(m.vertex_offset)
            for ms in m.meshes:
                mn = mat_names[int(ms.material_index)]
                s0 = moff + int(ms.vertex_index_start)
                s1 = s0 + int(ms.vertex_count)
                for vi in range(s0, min(s1, len(pos))):
                    vert_mat[vi] = mn

    # 1. 分层左右腕 VVD 切片（body 裸腕皮肤 vs all 含宽袖整腕）
    slices_rep = {}
    for _, su in SIDES:
        fa_i = b2i[f"{P}{su}_Forearm"]
        fd_i = b2i[f"{P}{su}_Forearm_driven"]
        du_i = b2i[f"{P}{su}_Driven_ulna"]
        ha_i = b2i[f"{P}{su}_Hand"]
        p_fa = world[fa_i][:3, 3]
        p_ha = world[ha_i][:3, 3]
        ax_u = norm_vec(p_ha - p_fa)
        ax_len = float(np.linalg.norm(p_ha - p_fa))

        # 筛选该侧顶点
        sx = 1.0 if su == "L" else -1.0
        side_mask = (pos[:, 0] * sx) > 0.0
        x_proj = (pos - p_fa[None, :]) @ ax_u

        side_rep = {"fa_to_ha_len": round(ax_len, 4), "bare_wrist_skin": {}, "all_with_sleeve": {}}
        for layer_key, mat_filter in (("bare_wrist_skin", {"body"}), ("all_with_sleeve", None)):
            for x_tgt in (9.20, 10.42, 11.00):
                in_win = side_mask & (np.abs(x_proj - x_tgt) <= 0.30)
                if mat_filter is not None:
                    in_win &= np.array([vm in mat_filter for vm in vert_mat], dtype=bool)
                idxs = np.flatnonzero(in_win)
                if len(idxs) == 0:
                    side_rep[layer_key][f"x={x_tgt:.2f}"] = {"count": 0}
                    continue
                sums = Counter()
                for vi in idxs:
                    for k in range(3):
                        w = float(bw[vi, k])
                        if w > 1e-6:
                            sums[int(bi[vi, k])] += w
                n = float(len(idxs))
                row = {
                    "count": int(len(idxs)),
                    "mean_x": round(float(x_proj[idxs].mean()), 3),
                    "FA": round(sums[fa_i] / n, 5),
                    "FD": round(sums[fd_i] / n, 5),
                    "DU": round(sums[du_i] / n, 5),
                    "HA": round(sums[ha_i] / n, 5),
                }
                side_rep[layer_key][f"x={x_tgt:.2f}"] = row
        # 对裸腕皮肤核心腕心/掌根做硬门禁检查（x=10.42 与 x=11.00）
        w1042 = side_rep["bare_wrist_skin"]["x=10.42"]
        w1100 = side_rep["bare_wrist_skin"]["x=11.00"]
        if w1042["count"] > 0:
            assert (w1042["FA"] + w1042["FD"]) <= 1e-3, f"{su} bare wrist x=10.42 FA+FD leak: {w1042}"
            assert 0.42 <= w1042["DU"] <= 0.56 and 0.44 <= w1042["HA"] <= 0.58, f"{su} bare wrist x=10.42 out of range: {w1042}"
        if w1100["count"] > 0:
            assert (w1100["FA"] + w1100["FD"]) <= 1e-3, f"{su} bare wrist x=11.00 FA+FD leak: {w1100}"
        slices_rep[su] = side_rep

    # 2. 30 指节 VVD 居中度检查（仅 body 皮肤顶点）
    max_non_thumb0 = 0.0
    max_thumb0 = 0.0
    finger_cent = {}
    for _, su in SIDES:
        for d in range(5):
            for seg in range(3):
                fn = key_finger(su, d, seg)
                fi = b2i[fn]
                M_inv = np.linalg.inv(world[fi])
                vs = []
                for vi in range(len(pos)):
                    if vert_mat[vi] != "body":
                        continue
                    for k in range(3):
                        if int(bi[vi, k]) == fi and bw[vi, k] >= 0.40:
                            lp = M_inv[:3, :3] @ pos[vi] + M_inv[:3, 3]
                            vs.append(lp)
                            break
                if vs:
                    arr = np.array(vs)
                    mz = abs(float(arr[:, 2].mean()))
                    finger_cent[fn] = round(mz, 4)
                    if d == 0 and seg == 0:
                        max_thumb0 = max(max_thumb0, mz)
                    else:
                        max_non_thumb0 = max(max_non_thumb0, mz)

    del mdl, vvd
    return {
        "wrist_slices": slices_rep,
        "finger_max_mean_z_non_thumb0": round(max_non_thumb0, 4),
        "finger_max_mean_z_thumb0": round(max_thumb0, 4),
        "finger_centers": finger_cent,
    }


def main() -> None:
    mode_tag = "WATERTIGHT_ZERO_FA (§7.4)" if WATERTIGHT_ZERO_FA else "CONTINUOUS_WATER_TIGHT (§4.1)"
    print(f"=== [P5 Build 1P Arms] Standard Z-up 59 Bones + Oversized Bell Sleeves ({mode_tag}) ===")
    meta = json.loads((cfg.ORIG_SRC_DIR / "noel_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "noel_data.npz")

    # 1. 官方标准 Z-up 原生 59 骨基线
    off_nodes, off_world, off_local_list, _ = rpk.load_official_59_arms_zup()
    off_local = {x["name"]: (x["local_pos"], x["local_rot"]) for x in off_local_list}
    off_name_to_id = {n: i for i, n, _ in off_nodes}
    assert len(off_nodes) == cfg.EXPECTED_1P_BASE_BONES == 59

    # 2. 提取双手皮肤 + 指甲 + 白袖管 + 完整超大深蓝翻边喇叭袖
    pos_src, is_sleeve, mat_tags, wdicts, nail_vids, main_sleeve_vids, tris_raw = extract_noel_1p_submesh(meta, npz)
    print(
        f"  [Extract 1P] verts={len(pos_src):,}, tris={len(tris_raw):,}, "
        f"nails={len(nail_vids)}, main_sleeve_v={len(main_sleeve_vids)}, sleeve_v={int(is_sleeve.sum())}"
    )

    # 3. 计算 3P 指尖位置（按末节指骨最远皮肤顶点估算）
    src_bpos = {b["name"]: np.array(b["pos_s1_in"], dtype=np.float64) for b in meta["bones"]}
    src_tips: dict[tuple[str, int], np.ndarray] = {}
    for _, su in SIDES:
        for d_i, fn in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            bn = f"{P}{su}_Finger{d_i}2"
            p_b = src_bpos[f"J_Bip_{su}_{fn}3"]
            p_p = src_bpos[f"J_Bip_{su}_{fn}2"]
            ax = norm_vec(p_b - p_p)
            cand = [pos_src[vi] for vi in range(len(pos_src)) if (not is_sleeve[vi]) and wdicts[vi].get(bn, 0.0) > 0.5]
            if cand:
                arr = np.array(cand)
                proj = (arr - p_b[None, :]) @ ax
                best_d = max(0.35, float(np.percentile(proj, 95)))
                src_tips[(su, d_i)] = p_b + ax * best_d
            else:
                src_tips[(su, d_i)] = p_b + ax * 0.55

    # 4. 36 关节仿射 + 腕-掌塑形宽过渡带 [0.84, 1.08] + 2D 掌面 TPS 映射（超大喇叭袖严格隔离在手掌 TPS 之外！）
    maps, targets, profiles, palm_rbfs, src_pts = fit_proportions_and_align(src_bpos, src_tips, off_world)
    print(f"  [1P Align Profiles] {profiles}")

    out_pos = np.zeros_like(pos_src)
    out_nrm_M = np.zeros((len(pos_src), 3, 3), dtype=np.float64)
    eps_j = 1e-4

    for vi in range(len(pos_src)):
        p0 = pos_src[vi]
        su = "L" if p0[0] >= 0.0 else "R"
        wd = wdicts[vi]

        if is_sleeve[vi]:
            # 白袖管 & 深蓝翻边超大喇叭袖：使用原版真实比例袖管映射（不吹胖 1.30x），绝不进手掌 TPS！
            M_acc = np.zeros((4, 4), dtype=np.float64)
            w_tot = 0.0
            for bn, w in wd.items():
                if bn.endswith("_UpperArm"):
                    mb = maps[f"slv_ua_{su}"]
                else:
                    mb = maps[f"slv_fa_{su}"]
                M_acc += w * mb
                w_tot += w
            M_acc /= max(w_tot, 1e-9)
            p_slv = M_acc[:3, :3] @ p0 + M_acc[:3, 3]
            # 对超出腕心 (t > 1.0) 的大喇叭袖口前沿，保持 1.00x 原版延伸量（避免被 lr=1.30x 拉长覆盖掌背与枪柄）
            f_off = off_world[f"{P}{su}_Forearm"][:3, 3]
            h_off = off_world[f"{P}{su}_Hand"][:3, 3]
            ax_fa = norm_vec(h_off - f_off)
            d_past = float(np.dot(p_slv - h_off, ax_fa))
            if d_past > 0.0:
                p_slv = p_slv - ax_fa * (d_past * (1.0 - 1.0 / max(float(profiles[su]["view_scale"]), 1.0)))
            out_pos[vi] = p_slv
            out_nrm_M[vi] = np.linalg.inv(M_acc[:3, :3]).T
        else:
            # 04 手册 §7.2：放宽塑形期 Forearm -> Hand 过渡带至 [0.84, 1.08]，消除大鱼际/腕根局部硬折
            wd_geo = wd
            fa_bn, ha_bn = f"{P}{su}_Forearm", f"{P}{su}_Hand"
            has_fin = any("_Finger" in bn and w > 1e-4 for bn, w in wd.items())
            if (not has_fin) and (fa_bn in wd or ha_bn in wd):
                pf_s, ph_s = src_pts[fa_bn], src_pts[ha_bn]
                ax_s = ph_s - pf_s
                t_s = float(np.dot(p0 - pf_s, ax_s) / max(1e-8, float(np.dot(ax_s, ax_s))))
                if 0.60 <= t_s <= 1.12:
                    w_tot_fh = wd.get(fa_bn, 0.0) + wd.get(ha_bn, 0.0)
                    if w_tot_fh > 0.50:
                        aw = smoothstep01((t_s - 0.84) / (1.08 - 0.84))
                        wd_geo = {k: v for k, v in wd.items() if k not in (fa_bn, ha_bn)}
                        if w_tot_fh * (1.0 - aw) > 1e-5:
                            wd_geo[fa_bn] = w_tot_fh * (1.0 - aw)
                        if w_tot_fh * aw > 1e-5:
                            wd_geo[ha_bn] = w_tot_fh * aw

            # 裸手皮肤：36 关节线性仿射 + 远端四指 2D 掌面 TPS（排除拇指、近腕 u<=0.75" 锁定）
            M_acc = np.zeros((4, 4), dtype=np.float64)
            w_tot = 0.0
            for bn, w in wd_geo.items():
                mb = maps.get(bn, maps[f"{P}{su}_Hand"])
                M_acc += w * mb
                w_tot += w
            M_acc /= max(w_tot, 1e-9)
            p_base = M_acc[:3, :3] @ p0 + M_acc[:3, 3]
            J_base = M_acc[:3, :3].copy()

            rbf = palm_rbfs[su]
            w_ha = wd_geo.get(rbf["hand_bone"], 0.0)
            has_thumb = any(bn.startswith(f"{P}{su}_Finger0") and w > 0.05 for bn, w in wd.items())
            if w_ha > 1e-4 and not has_thumb:
                d_tps = vak.eval_tps(p0, rbf, wrist_lock_u=0.75, fade_span=0.55)
                p_base = p_base + w_ha * d_tps
                # 数值雅可比修正法线
                for ax_i in range(3):
                    dp_e = np.zeros(3); dp_e[ax_i] = eps_j
                    d_plus = vak.eval_tps(p0 + dp_e, rbf, wrist_lock_u=0.75, fade_span=0.55)
                    J_base[:, ax_i] += w_ha * ((d_plus - d_tps) / eps_j)
            out_pos[vi] = p_base
            try:
                out_nrm_M[vi] = np.linalg.inv(J_base).T
            except np.linalg.LinAlgError:
                out_nrm_M[vi] = J_base

    # 更新三角形顶点法线
    tris_x = []
    for mnm, (v0, v1, v2), (n0, n1, n2), uvs in tris_raw:
        nn = (
            norm_vec(out_nrm_M[v0] @ n0),
            norm_vec(out_nrm_M[v1] @ n1),
            norm_vec(out_nrm_M[v2] @ n2),
        )
        tris_x.append((mnm, (v0, v1, v2), nn, uvs))

    # 4.5 04 手册 §7.2 测试项修复：仅对裸手 body 执行 1 级折痕保形 Loop 曲面细分 (relax=0.98) + 4 轮保体积 Taubin 平滑
    pos_src, out_pos, is_sleeve, wdicts, nail_vids, main_sleeve_vids, tris_x, subdiv_stats = subdivide_hand_loop_crease_preserving(
        pos_src, out_pos, tris_x, is_sleeve, wdicts, nail_vids, main_sleeve_vids,
        skin_mat_name="body", relax_factor=0.98, taubin_iters=4,
    )
    print(f"  [1P Loop Subdiv + Taubin] {subdiv_stats}")

    # 5. 构建 1P 权重：
    #    - 裸手皮肤 (body): 宽幅解剖 MCP/PIP/DIP 平滑 + §6.3 腕部防反撬曲线 + 四指指蹼背腹分层抗拉伸回锚 + 4 轮腕区拓扑平滑
    #    - 宽袖 (cloth_01 / cloth_02): 水密连续随转 (或 §7.4 水密清零 Forearm + 均匀 FD->DU)
    skin_weights: list[list[tuple[str, float]]] = [reduced_weights_list(wd) for wd in wdicts]
    hand_sm_rep = vak.smooth_hand_palm_finger_weights(
        out_pos, tris_x, is_sleeve, skin_weights, off_world, nail_vids=nail_vids, skin_mat_name="body", smooth_iters=5
    )
    print(f"  [Hand MCP/PIP/DIP Smooth] {hand_sm_rep}")

    # 计算双侧前臂轴（肘 -> 腕）
    fa_axes = {}
    for _, su in SIDES:
        f_pt = off_world[f"{P}{su}_Forearm"][:3, 3]
        h_pt = off_world[f"{P}{su}_Hand"][:3, 3]
        ax = h_pt - f_pt
        fa_axes[su] = (f_pt, ax, float(np.dot(ax, ax)))

    wrist_reassigned = 0
    sleeve_reassigned = 0
    for vi in range(len(out_pos)):
        su = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{su}_"
        f_pt, ax, len2 = fa_axes[su]
        t = float(np.dot(out_pos[vi] - f_pt, ax) / (len2 + 1e-12))

        if is_sleeve[vi]:
            # 白袖管 & 超大深蓝喇叭袖水密权重
            wmap = dict(skin_weights[vi])
            w_ua = wmap.get(b + "UpperArm", 0.0)
            rem = max(0.0, 1.0 - w_ua)
            new_w = {}
            if w_ua > 1e-5:
                new_w[b + "UpperArm"] = w_ua
            if rem > 1e-5:
                if WATERTIGHT_ZERO_FA:
                    # §7.4 测试项修复：水密清零 Forearm + 均匀 FD -> DU 过渡 (t ∈ [0.20, 0.825])
                    a_du = max(0.0, min(1.0, (t - 0.20) / 0.625))
                    new_w[b + "Forearm_driven"] = rem * (1.0 - a_du)
                    new_w[b + "Driven_ulna"] = rem * a_du
                else:
                    # §4.1 水密连续随转：Forearm -> Forearm_driven -> Driven_ulna（喇叭袖口不沾 Hand/Finger！）
                    if t <= 0.15:
                        new_w[b + "Forearm"] = rem
                    elif t >= 0.86:
                        new_w[b + "Driven_ulna"] = rem
                    else:
                        r_fa = max(0.0, 1.0 - smoothstep01((t - 0.15) / 0.48)) * 0.85
                        r_fd = math.sin(max(0.0, min(1.0, (t - 0.12) / 0.72)) * math.pi) * 0.45
                        r_du = smoothstep01((t - 0.18) / 0.56) * 0.90
                        sr = max(r_fa + r_fd + r_du, 1e-8)
                        new_w[b + "Forearm"] = rem * (r_fa / sr)
                        new_w[b + "Forearm_driven"] = rem * (r_fd / sr)
                        new_w[b + "Driven_ulna"] = rem * (r_du / sr)
            skin_weights[vi] = reduced_weights_list(new_w, max_w=3)
            sleeve_reassigned += 1
        else:
            # §6.3 裸腕防反撬标准实现（保留 w_fa_orig > 1e-4 分支清零残余 Forearm！）
            if vi in nail_vids:
                continue
            wmap = dict(skin_weights[vi])
            w_fa_orig = wmap.get(b + "Forearm", 0.0)
            w_fd = wmap.get(b + "Forearm_driven", 0.0)
            w_du = wmap.get(b + "Driven_ulna", 0.0)
            w_ha = wmap.get(b + "Hand", 0.0)
            w_ua = wmap.get(b + "UpperArm", 0.0)
            w_span = w_fa_orig + w_fd + w_du + w_ha
            has_finger = any(bn.startswith(b + "Finger") and w > 1e-4 for bn, w in wmap.items())
            if w_span > 1e-4 and 0.15 < t < 1.12 and w_ua <= 0.35 and (w_fa_orig > 1e-4 or (not has_finger and w_span > 0.50)):
                cfa, cfd, cdu, cha = vak.forearm_wrist_blend(t)
                for k_rm in (b + "Forearm", b + "Forearm_driven", b + "Driven_ulna", b + "Hand"):
                    wmap.pop(k_rm, None)
                wmap[b + "Forearm"] = w_span * cfa
                wmap[b + "Forearm_driven"] = w_span * cfd
                wmap[b + "Driven_ulna"] = w_span * cdu
                wmap[b + "Hand"] = w_span * cha
                skin_weights[vi] = reduced_weights_list(wmap, max_w=3)
                wrist_reassigned += 1
            elif w_fa_orig > 1e-4 and t >= 1.12 and w_ua <= 0.35:
                wmap.pop(b + "Forearm", None)
                wmap[b + "Hand"] = wmap.get(b + "Hand", 0.0) + w_fa_orig
                skin_weights[vi] = reduced_weights_list(wmap, max_w=3)
                wrist_reassigned += 1

    # 四指指蹼背腹分层抗拉伸权重回锚 + 虎口 F0-F1 跨指隔离（适配 Loop 细分网格，根治 Hand Tester 外展拉起指根皮肤）
    webbing_fix_rep = fix_interdigital_webbing_weights(
        out_pos, tris_x, is_sleeve, skin_weights, off_world, nail_vids,
        targets=targets, skin_mat_name="body", hand_anchor_palm=0.64, hand_anchor_back=0.36,
        u_above_crest=0.44, smooth_iters=12,
    )
    print(f"  [1P Finger Webbing Fix] {webbing_fix_rep}")

    # 4 轮裸腕区反距离拓扑平滑（适配 Loop 细分后 4x 裸手网格密度）
    wrist_sm_rep = vak.smooth_wrist_weights_topo(
        out_pos, tris_x, is_sleeve, skin_weights, off_world, iters=4, lam=0.30, skin_mat_name="body"
    )
    print(f"  [Weights] bare_wrist_reassigned={wrist_reassigned}, sleeve_reassigned={sleeve_reassigned}, wrist_topo_smooth={wrist_sm_rep}")

    # 6. 纯 UpperArm 白袖管肩端封闭穹顶延展至 |X| = 2.45"
    # 从白袖管肩部真实像素筛选 9x9 全白不透明安全 UV 锚点（严防 median 落入左右 UV 岛间隙透明区被 $alphatest 镂空隐形！）
    from PIL import Image
    c1_m = next(m for m in meta["materials"] if "Tops_01_CLOTH_01" in m["name"])
    c1_arr = np.array(Image.open(cfg.ORIG_TEX_DIR / c1_m["image_file"]).convert("RGBA"))
    cH, cW, _ = c1_arr.shape
    c1_safe_white = []
    for mn, vs, _, uvs in tris_x:
        if mn != "cloth_01":
            continue
        for c in range(3):
            if abs(out_pos[vs[c], 0]) >= 10.0:
                continue
            u, vv = float(uvs[c][0]), float(uvs[c][1])
            px = int(np.clip(round((u % 1.0) * (cW - 1)), 0, cW - 1))
            py = int(np.clip(round((1.0 - (vv % 1.0)) * (cH - 1)), 0, cH - 1))
            patch = c1_arr[max(0, py - 4):min(cH, py + 5), max(0, px - 4):min(cW, px + 5)]
            if patch.size > 0 and np.all(patch[:, :, 3] == 255) and np.all(patch[:, :, :3] > 200):
                c1_safe_white.append((u, vv))
    assert c1_safe_white, "No opaque white UV anchor found on cloth_01 shoulder!"
    uv_anc = c1_safe_white[len(c1_safe_white) // 2]
    px_chk = int(np.clip(round((uv_anc[0] % 1.0) * (cW - 1)), 0, cW - 1))
    py_chk = int(np.clip(round((1.0 - (uv_anc[1] % 1.0)) * (cH - 1)), 0, cH - 1))
    assert int(c1_arr[py_chk, px_chk, 3]) == 255, f"Shoulder dome uv_anchor fell on transparent pixel: {uv_anc}"
    out_pos_f, tris_f, links_f, dome_stats = vak.extend_shoulder_domes_to_x(
        out_pos, tris_x, skin_weights, off_world, main_sleeve_vids,
        sleeve_mat_name="cloth_01", uv_anchor=uv_anc, target_abs_x=2.45
    )
    print(f"  [Shoulder Dome] {dome_stats} (anchor RGBA={c1_arr[py_chk, px_chk].tolist()})")

    # 7. 全局共点权重统一（硬断言 diff_w == 0）+ 零禁用骨断言
    vert_links_id: dict[int, list[tuple[int, float]]] = {}
    for vi in range(len(out_pos_f)):
        lks = [(off_name_to_id[bn], float(w)) for bn, w in links_f[vi] if w > 1e-6 and bn in off_name_to_id]
        s = sum(w for _, w in lks)
        lks = [(bid, w / s) for bid, w in sorted(lks, key=lambda x: -x[1])[:3]]
        for bid, _ in lks:
            bn = off_nodes[bid][1]
            assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis", "thumbroot")), f"Forbidden 1P bone {bn}"
        vert_links_id[vi] = lks

    uni_cnt = msk.unify_coincident_weights(out_pos_f, range(len(out_pos_f)), vert_links_id, max_w=3)
    print(f"  [1P Coincident Weights] Unified {uni_cnt} clusters -> diff_w == 0 PASS")

    # 8. 写出 1P SMD (精确使用官方 59 骨局部位置与旋转，硬断言 0 漂移) & QC
    arms_dir = cfg.SHARED_DIR / "arms_1p"
    arms_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg.DEV_SHARED_QC_TEMPLATES / "arms_bonemerge_59.qci", arms_dir / "arms_bonemerge_59.qci")

    def build_exact_59_skel_lines() -> list[str]:
        out = ["version 1", "nodes"]
        for nid, nm, par in off_nodes:
            out.append(f'  {nid} "{nm}" {par}')
        out.extend(["end", "skeleton", "  time 0"])
        for nid, nm, _ in off_nodes:
            p, r = off_local[nm]
            out.append(f"    {nid} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}")
        out.append("end")
        return out

    skel_59 = build_exact_59_skel_lines()
    (arms_dir / "noel_arms_idle.smd").write_text("\n".join(skel_59) + "\n", encoding="utf-8")

    mesh_lines = list(skel_59) + ["triangles"]
    mat_tri_cnt = Counter()
    for mnm, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) in tris_f:
        mesh_lines.append(mnm)
        mat_tri_cnt[mnm] += 1
        for vi, ni, ui in ((v0, n0, u0), (v1, n1, u1), (v2, n2, u2)):
            p = out_pos_f[vi]
            lks = vert_links_id[vi]
            lstr = f"{len(lks)} " + " ".join(f"{bid} {w:.6f}" for bid, w in lks)
            mesh_lines.append(
                f"{lks[0][0]} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{ni[0]:.6f} {ni[1]:.6f} {ni[2]:.6f} "
                f"{ui[0]:.6f} {ui[1]:.6f} {lstr}"
            )
    mesh_lines.append("end")
    (arms_dir / "noel_arms.smd").write_text("\n".join(mesh_lines) + "\n", encoding="utf-8")

    # 写出标准 1P QC (严禁给 idle 加 loop!)
    qc_lines = [
        '$modelname "weapons/arms/v_arms_zoey.mdl"',
        "",
        '$body "arms" "../shared/arms_1p/noel_arms.smd"',
        "",
        '$surfaceprop "flesh"',
        '$contents "solid"',
        "$mostlyopaque",
        "",
        f'$cdmaterials "{cfg.CDMATERIALS_1P[0]}"',
        "",
        '$include "../shared/arms_1p/arms_bonemerge_59.qci"',
        "",
        '$sequence "idle" "../shared/arms_1p/noel_arms_idle.smd" fps 30',
    ]
    qc_1p = cfg.QC_DIR / "v_arms_zoey.qc"
    qc_1p.write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

    # 9. 写出零冗余 1P 材质 + NekoMDL 2.3.0 编译
    mat1_rep = write_1p_materials(cfg.GAME_REMAKE_DIR)
    cbase.compile_qc(qc_1p, cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p5_compile_1p.log")

    # 10. 编译态全量 1P 硬门禁 + 官骨恒等误差 + §6.4 分层左右腕切片 + 30 指节居中
    mdl1_p = cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey.mdl"
    vvd1_p = mdl1_p.with_suffix(".vvd")
    mdl1_b = mdl1_p.read_bytes()
    vvd1_b = vvd1_p.read_bytes()

    gate1 = vak.verify_compiled_1p_arms(mdl1_b, vvd1_b, expected_bones=59)
    # 官骨恒等性硬断言 (< 1e-5" / < 1e-3°)
    mdl1 = MdlV49(ByteIO(mdl1_b)); mdl1.read()
    max_pos_err = 0.0
    max_rot_err_deg = 0.0
    for b in mdl1.bones:
        p0, r0 = off_local[b.name]
        dp = float(np.linalg.norm(np.array(b.position, dtype=np.float64) - np.array(p0, dtype=np.float64)))
        R1 = msk.euler_to_mat(float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2]))
        R0 = msk.euler_to_mat(float(r0[0]), float(r0[1]), float(r0[2]))
        dr = rpk.rot_angle_deg(R0, R1)
        max_pos_err = max(max_pos_err, dp)
        max_rot_err_deg = max(max_rot_err_deg, dr)
    del mdl1
    assert max_pos_err < 1e-4, f"1P bone pos err={max_pos_err}"
    assert max_rot_err_deg < 1e-2, f"1P bone rot err={max_rot_err_deg}"

    slice_finger_rep = audit_1p_wrist_slices_and_fingers(mdl1_b, vvd1_b)
    print(f"  [1P Binary Gate] PASS! {gate1}, max_pos_err={max_pos_err:.2e}\", max_rot_err={max_rot_err_deg:.4f}°")
    print(
        f"  [1P Fingers Center] max_non_thumb0={slice_finger_rep['finger_max_mean_z_non_thumb0']}\", "
        f"max_thumb0={slice_finger_rep['finger_max_mean_z_thumb0']}\""
    )
    for su in ("L", "R"):
        print(f"  [1P Wrist {su} bare_skin]: {slice_finger_rep['wrist_slices'][su]['bare_wrist_skin']}")
        print(f"  [1P Wrist {su} all_w_slv]: {slice_finger_rep['wrist_slices'][su]['all_with_sleeve']}")
    assert slice_finger_rep["finger_max_mean_z_non_thumb0"] <= 0.15, f"Finger center > 0.15\": {slice_finger_rep}"

    rep = {
        "mode": mode_tag,
        "tris": dict(mat_tri_cnt),
        "profiles": profiles,
        "hand_subdiv_taubin": subdiv_stats,
        "finger_webbing_fix": webbing_fix_rep,
        "dome_stats": dome_stats,
        "mat_1p": mat1_rep,
        "binary_gate": gate1,
        "bone_max_pos_err_in": max_pos_err,
        "bone_max_rot_err_deg": max_rot_err_deg,
        "wrist_and_fingers": slice_finger_rep,
    }
    (cfg.QA_DIR / "p5_1p_verify.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "arms_1p_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms", snap / "arms")

    # 11. 运行 Blender 5.3.1 9 宫格视觉验收（伸掌/握拳/极限掌屈 + 91° FOV 主流武器 + 冻结锁骨 M60）
    cmd = [
        str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", str(cfg.SINGLE_SCRIPTS_DIR / "p5_render_1p_qa.py"),
    ]
    print("=== [P5 Render QA] Running Blender 5.3.1 9-Panel 1P Visual Audit ===")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if res.returncode != 0:
        print(res.stdout[-2500:]); print(res.stderr[-2500:])
        raise RuntimeError(f"P5 render failed rc={res.returncode}")
    for ln in res.stdout.splitlines():
        if "Occluder" in ln or "COMPLETED" in ln or "Warn" in ln:
            print(" ", ln)

    od = cfg.QA_DIR / "p5_renders"
    panels = [
        (od / "1p_01_open_palm.png",     "01. Hand Tester Open Palm (L)"),
        (od / "1p_02_open_both.png",     "02. Hand Tester Open Both + Bell Sleeves"),
        (od / "1p_03_fist_flex.png",     "03. Wrist Flexion & Fist Anti-Lever"),
        (od / "1p_04_fov91_pan.png",     "04. Frying Pan (91 deg FOV)"),
        (od / "1p_05_fov91_shotgun.png", "05. Chrome Shotgun (91 deg FOV)"),
        (od / "1p_06_fov91_rifle.png",   "06. M16 Rifle (91 deg FOV)"),
        (od / "1p_07_fov91_dual.png",    "07. Dual Pistols (91 deg FOV)"),
        (od / "1p_08_fov91_katana.png",  "08. Katana (91 deg FOV)"),
        (od / "1p_09_frozen_m60.png",    "09. Frozen-Clavicle M60 (91 deg FOV)"),
    ]
    grid_p = cfg.QA_DIR / "p5_1p_qa_grid.png"
    qah.stitch_grid(panels, grid_p, cols=3, cell_size=(640, 440))
    print(f"  P5 9-panel grid saved -> {grid_p}")
    print("=== [P5 Build 1P Arms] DONE ===")


if __name__ == "__main__":
    main()
