# -*- coding: utf-8 -*-
"""
P5 原生 59 骨 1P 手模构建 (models/weapons/arms/v_arms_zoey.mdl)：
1. 直接从 rig_pose_kit.load_official_59_arms_zup() 载入官方 Z-up 59 骨标准 Bind Pose（0 误差复现，未来 1 转 8 零阻力通用）；
2. 完整保留阿芙双手裸皮+指甲 (MI_AlfDefault_C_Skin01_A) + 露肩上臂裸皮环 + 标志性黑白条纹灯笼泡泡袖与白翻边袖口
   (MI_AlfDefault_C_Body01_A -> body_a / body_a_sided) + 臂环与袖口花朵金属饰件
   (MI_AlfDefault_C_Body01_B01 -> body_b01 / body_b01_sided)；严格复刻 3P 双面薄壁 ($nocull 0) 与单层薄片 ($nocull 1) 拆槽；
3. 36 关节 4x4 仿射对齐（每节指骨严格采用 new_f = off_world[name][:3, :3]，实测末节指尖投影确定 src_tips）
   + 解剖指蹼前移补偿 + 远端四指 2D 掌平面 TPS 零剪切场（近腕 u <= 0.70" 锁定笔直，排除拇指）；
   大灯笼泡泡袖与袖口花饰严格排除在手掌 TPS 混合区之外，保持肘部柔和过渡；
4. 手腕裸皮、灯笼翻边袖口与袖口花饰 100% 同步 Forearm -> Forearm_driven -> Driven_ulna -> Hand 连续旋前权重，0 thumbroot 污染；
5. 宽幅解剖 MCP 权重重构 + 跨指隔离平滑 + 30 指节 VVD 居中度硬断言 (|mean_z| <= 0.15"，拇指根 <= 0.20")；
6. 左右上臂裸皮肩端 29 顶开放环向内微后微下渐缩延展 3 环封闭穹顶至 |X| = 2.45"（100% 纯 UpperArm，0 Clavicle/Spine/Neck/Pelvis/thumbroot）；
7. idle 序列严禁带 loop（编译 flags == 0x0），1P VMT 零冗余复用 3P 无损 VTF（1p_vtf_count == 0），
   经 NekoMDL 2.3.0 编译并做全量二进制硬门禁验收，保存里程碑快照至 rollback/arms_1p_v0/。
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_3p as b3p
import p1_build_materials as bmat
import p2_compile_base as cbase

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import inspect_mdl_bytes  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

P = "ValveBiped.Bip01_"
SIDES = (("l", "L"), ("r", "R"))
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def build_alf_arm_bone_map() -> dict[str, str]:
    m: dict[str, str] = {}
    for sl, su in SIDES:
        b = f"{P}{su}_"
        for k in (
            f"upperarm_{sl}", f"upperarm_ft_01_{sl}", f"upperarm_twist_01_{sl}",
            f"upperarm_in_{sl}", f"upperarm_out_{sl}",
            f"upperarm_bicep_{sl}", f"upperarm_tricep_{sl}",
        ):
            m[k] = b + "UpperArm"
        for k in (
            f"lowerarm_{sl}", f"lowerarm_twist_01_{sl}",
            f"lowerarm_fwd_{sl}", f"lowerarm_bck_{sl}",
            f"wrist_correctiveRoot_{sl}",
            f"cuff_01_f_{sl}", f"cuff_01_b_{sl}", f"cuff_01_up_{sl}", f"cuff_01_dn_{sl}",
        ):
            m[k] = b + "Forearm"
        m[f"hand_{sl}"] = b + "Hand"
        for d_i, fn in enumerate(FINGER_NAMES):
            m[f"{fn}_01_{sl}"] = f"{b}Finger{d_i}"
            m[f"{fn}_02_{sl}"] = f"{b}Finger{d_i}1"
            m[f"{fn}_03_{sl}"] = f"{b}Finger{d_i}2"
    return m


ALF_ARM_TO_VB = build_alf_arm_bone_map()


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


def reduced_weights_dict(wdict: dict[str, float]) -> dict[str, float]:
    top = sorted(((n, float(w)) for n, w in wdict.items() if float(w) > 1e-6), key=lambda kv: (-kv[1], kv[0]))[:3]
    tot = sum(w for _, w in top)
    if tot <= 1e-9:
        return {}
    return {n: w / tot for n, w in top}


def reduced_weights_list(wdict: dict[str, float]) -> list[tuple[str, float]]:
    d = reduced_weights_dict(wdict)
    return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))


def _pchip_smooth(t: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    """分段 smoothstep 保单调光滑插值（C1 连续、无过冲）。"""
    if t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= t <= xs[i + 1]:
            u = (t - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + (ys[i + 1] - ys[i]) * smoothstep01(u)
    return ys[-1]


def forearm_wrist_blend(t: float) -> tuple[float, float, float, float]:
    """方案 C (M2_WOnly) 防反撬腕心对称宽缓权重曲线（0 改官骨/0 改拓扑，Forearm -> Forearm_driven -> Driven_ulna -> Hand）。"""
    t = float(t)
    if t <= 0.15:
        return 1.0, 0.0, 0.0, 0.0
    if t >= 1.12:
        return 0.0, 0.0, 0.0, 1.0
    w_ha = _pchip_smooth(
        t,
        (0.78, 0.850, 0.883, 0.940, 1.000, 1.056, 1.120),
        (0.00, 0.05,  0.10,  0.24,  0.50,  0.78,  1.00),
    )
    rem = max(0.0, 1.0 - w_ha)
    if rem <= 1e-6:
        return 0.0, 0.0, 0.0, 1.0
    r_fa = max(0.0, 1.0 - smoothstep01((t - 0.15) / 0.50)) * 0.85
    r_fd = math.sin(max(0.0, min(1.0, (t - 0.12) / 0.72)) * math.pi) * 0.45
    r_du = smoothstep01((t - 0.18) / 0.56) * 0.90
    rs = r_fa + r_fd + r_du
    if rs <= 1e-8:
        return rem, 0.0, 0.0, w_ha
    return rem * r_fa / rs, rem * r_fd / rs, rem * r_du / rs, w_ha


def detect_single_layer_flags(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """复刻 3P 的闭合壳 + 反向近共面薄壁检测：True 表示开放单层薄片 (*_sided, $nocull 1)。"""
    if len(tris) == 0:
        return np.zeros(0, dtype=bool)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(fl > 1e-10, fn / np.maximum(fl, 1e-10), 0.0)
    cen = (p0 + p1 + p2) / 3.0

    # A) 闭合水密壳检测
    v2k = {}
    for vi in np.unique(tris.ravel()):
        p = pos[int(vi)]
        v2k[int(vi)] = (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
    edge_tris: dict[tuple, list[int]] = defaultdict(list)
    for k, (a, b, c) in enumerate(tris):
        ka, kb, kc = v2k[int(a)], v2k[int(b)], v2k[int(c)]
        for u, v in ((ka, kb), (kb, kc), (kc, ka)):
            ek = (u, v) if u < v else (v, u)
            edge_tris[ek].append(k)
    vis_c = np.zeros(len(tris), dtype=bool)
    is_closed = np.zeros(len(tris), dtype=bool)
    for t0 in range(len(tris)):
        if vis_c[t0]:
            continue
        q = [t0]
        vis_c[t0] = True
        comp = []
        while q:
            cur = q.pop()
            comp.append(cur)
            a, b, c = tris[cur]
            ka, kb, kc = v2k[int(a)], v2k[int(b)], v2k[int(c)]
            for u, v in ((ka, kb), (kb, kc), (kc, ka)):
                ek = (u, v) if u < v else (v, u)
                for nb in edge_tris[ek]:
                    if not vis_c[nb]:
                        vis_c[nb] = True
                        q.append(nb)
        b_edges = sum(
            1
            for k in comp
            for u, v in (
                (v2k[int(tris[k, 0])], v2k[int(tris[k, 1])]),
                (v2k[int(tris[k, 1])], v2k[int(tris[k, 2])]),
                (v2k[int(tris[k, 2])], v2k[int(tris[k, 0])]),
            )
            if len(edge_tris[(u, v) if u < v else (v, u)]) == 1
        )
        if b_edges == 0:
            is_closed[comp] = True

    # B) 反向近共面薄壁检测 (dist <= 0.055", dot < -0.65)
    cell_size = 0.06
    bk: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for k in range(len(tris)):
        key = (
            int(math.floor(cen[k, 0] / cell_size)),
            int(math.floor(cen[k, 1] / cell_size)),
            int(math.floor(cen[k, 2] / cell_size)),
        )
        bk[key].append(k)
    is_opp_wall = np.zeros(len(tris), dtype=bool)
    for (gx, gy, gz), grp in bk.items():
        nbrs = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nbrs.extend(bk.get((gx + dx, gy + dy, gz + dz), ()))
        for ka in grp:
            for kb in nbrs:
                if kb <= ka:
                    continue
                if float(np.linalg.norm(cen[ka] - cen[kb])) <= 0.055 and float(np.dot(fn[ka], fn[kb])) < -0.65:
                    is_opp_wall[ka] = True
                    is_opp_wall[kb] = True

    return (~is_closed) & (~is_opp_wall)


def load_alf_1p_meshes(meta: dict, npz) -> dict:
    """从 SK_AlfDefault_C_Body01 精准提取 1P 双臂几何（无损保留 Loop 法线与 UV）。"""
    m2in = cfg.METERS_TO_INCHES * cfg.MODEL_SCALE_3P
    mname = "SK_AlfDefault_C_Body01"
    pos_all = npz[f"mesh__{mname}__pos"].astype(np.float64) * m2in
    pi_all = npz[f"mesh__{mname}__pi"].astype(np.int32)
    norm_all = npz[f"mesh__{mname}__norm"].astype(np.float64)
    uv_all = npz[f"mesh__{mname}__uv0"].astype(np.float64)
    bi_all = npz[f"mesh__{mname}__bi"].astype(np.int32)
    bw_all = npz[f"mesh__{mname}__bw"].astype(np.float64)
    tmi_all = npz[f"mesh__{mname}__tri_mat_idx"].astype(np.int32)
    jlist = meta["meshes"][mname]["jlist"]
    mats = meta["meshes"][mname]["materials"]
    tris_all = pi_all.reshape(-1, 3)

    bpos = {b["name"]: np.array(b["head_w"], dtype=np.float64) * m2in for b in meta["armature"]["bones"]}

    # 精确计算每根末节指骨的真实指尖位置（严禁使用垂直于指骨的 Blender tail_w）
    src_tips: dict[tuple[str, int], np.ndarray] = {}
    for sl, su in SIDES:
        for d_i, fn in enumerate(FINGER_NAMES):
            p1 = bpos[f"{fn}_02_{sl}"]
            p2 = bpos[f"{fn}_03_{sl}"]
            u12 = norm_vec(p2 - p1)
            jid = jlist.index(f"{fn}_03_{sl}")
            w3 = np.sum(np.where(bi_all == jid, bw_all, 0.0), axis=1)
            pts3 = pos_all[w3 > 0.5]
            proj_max = float(((pts3 - p2) @ u12).max())
            assert 0.40 <= proj_max <= 1.20, f"Unexpected tip proj for {su} {fn}: {proj_max}"
            src_tips[(su, d_i)] = p2 + proj_max * u12

    arm_jids = {i for i, n in enumerate(jlist) if n in ALF_ARM_TO_VB}
    clav_jids = {i for i, n in enumerate(jlist) if n.startswith("clavicle_") or n.startswith("dyn_sleeve_")}
    w_arm = np.sum(np.where(np.isin(bi_all, list(arm_jids)), bw_all, 0.0), axis=1)
    w_clav = np.sum(np.where(np.isin(bi_all, list(clav_jids)), bw_all, 0.0), axis=1)

    def connected_components_of_mat(src_mat_name: str) -> list[np.ndarray]:
        mi = mats.index(src_mat_name)
        fi = np.flatnonzero(tmi_all == mi)
        v2k = {}
        for vi in np.unique(tris_all[fi].ravel()):
            p = pos_all[int(vi)]
            v2k[int(vi)] = (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
        adj = defaultdict(list)
        for idx_f, ti in enumerate(fi):
            for vi in tris_all[ti]:
                adj[v2k[int(vi)]].append(idx_f)
        vis = np.zeros(len(fi), dtype=bool)
        comps = []
        for k in range(len(fi)):
            if vis[k]:
                continue
            st = [k]
            vis[k] = True
            comp = []
            while st:
                cur = st.pop()
                comp.append(cur)
                for vi in tris_all[fi[cur]]:
                    for nb in adj[v2k[int(vi)]]:
                        if not vis[nb]:
                            vis[nb] = True
                            st.append(nb)
            comps.append(fi[comp])
        return comps

    # 1) Skin01_A: 左右裸手连通块 (w_arm mean > 0.90) + 左右上臂裸皮圆环 (从躯干连通块精准截取)
    hand_tri_ids = []
    torso_skin_fis = []
    for comp_fi in connected_components_of_mat("MI_AlfDefault_C_Skin01_A"):
        c_vs = np.unique(tris_all[comp_fi].ravel())
        if float(w_arm[c_vs].mean()) > 0.90:
            hand_tri_ids.append(comp_fi)
        elif float(w_arm[c_vs].max()) > 0.50:
            torso_skin_fis.append(comp_fi)
    hand_fi = np.concatenate(hand_tri_ids)
    assert len(hand_fi) == 5328, f"Expected 5328 hand tris (2664x2), got {len(hand_fi)}"

    uarm_skin_fi_list = []
    torso_fi_all = np.concatenate(torso_skin_fis)
    for sl, su in SIDES:
        sgn = 1.0 if su == "L" else -1.0
        p_ua = bpos[f"upperarm_{sl}"]
        p_fa = bpos[f"lowerarm_{sl}"]
        ax_ua = p_fa - p_ua
        len_ua = float(np.linalg.norm(ax_ua))
        u_ua = ax_ua / len_ua
        t_ua = ((pos_all - p_ua) @ u_ua) / len_ua
        kv = (pos_all[:, 0] * sgn > 2.4) & (pos_all[:, 0] * sgn < 10.0) & (t_ua >= 0.00) & (w_arm >= 0.35)
        cand_fi = torso_fi_all[np.all(kv[tris_all[torso_fi_all]], axis=1)]
        # 取最大连通块确保 100% 干净零碎面
        v2k = {
            int(v): (round(float(pos_all[int(v), 0]), 4), round(float(pos_all[int(v), 1]), 4), round(float(pos_all[int(v), 2]), 4))
            for v in np.unique(tris_all[cand_fi].ravel())
        }
        adj = defaultdict(list)
        for idx_c, ti in enumerate(cand_fi):
            for v in tris_all[ti]:
                adj[v2k[int(v)]].append(idx_c)
        vis = np.zeros(len(cand_fi), dtype=bool)
        best = []
        for k in range(len(cand_fi)):
            if vis[k]:
                continue
            st = [k]
            vis[k] = True
            comp = []
            while st:
                cur = st.pop()
                comp.append(cur)
                for v in tris_all[cand_fi[cur]]:
                    for nb in adj[v2k[int(v)]]:
                        if not vis[nb]:
                            vis[nb] = True
                            st.append(nb)
            if len(comp) > len(best):
                best = comp
        uarm_skin_fi_list.append(cand_fi[best])
    uarm_skin_fi = np.concatenate(uarm_skin_fi_list)

    # 2) Body01_A: 左右灯笼泡泡袖+白翻边袖口 (w_arm mean > 0.85, w_clav < 0.05)
    body_a_fi_list = []
    for comp_fi in connected_components_of_mat("MI_AlfDefault_C_Body01_A"):
        c_vs = np.unique(tris_all[comp_fi].ravel())
        if float(w_arm[c_vs].mean()) > 0.85 and float(w_clav[c_vs].mean()) < 0.05:
            body_a_fi_list.append(comp_fi)
    body_a_fi = np.concatenate(body_a_fi_list)
    assert len(body_a_fi) == 3986, f"Expected 3986 sleeve tris (1993x2), got {len(body_a_fi)}"
    body_a_sided = detect_single_layer_flags(pos_all, tris_all[body_a_fi])

    # 3) Body01_B01: 臂环花朵与袖口金属/蕾丝饰件 (自动排除胸口露肩托带)
    body_b01_fi_list = []
    for comp_fi in connected_components_of_mat("MI_AlfDefault_C_Body01_B01"):
        c_vs = np.unique(tris_all[comp_fi].ravel())
        if float(w_arm[c_vs].mean()) > 0.85 and float(w_clav[c_vs].mean()) < 0.05:
            body_b01_fi_list.append(comp_fi)
    body_b01_fi = np.concatenate(body_b01_fi_list)
    body_b01_sided = detect_single_layer_flags(pos_all, tris_all[body_b01_fi])

    # 组装位置级顶点池（保持同一部位拓扑连通）+ 三角形角点 Loop 法线/UV 记录
    pos_list: list[np.ndarray] = []
    bi_list: list[np.ndarray] = []
    bw_list: list[np.ndarray] = []
    vert_part: list[str] = []
    # tris_out: list of (mat_name, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2))
    tris_out: list[tuple[str, tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]] = []

    def append_part(fi_arr: np.ndarray, mat_names: list[str], ptag: str):
        v_map: dict[int, int] = {}
        for ti, mnm in zip(fi_arr, mat_names):
            ti = int(ti)
            v_loc = []
            n_loc = []
            u_loc = []
            for c in range(3):
                li = ti * 3 + c
                ov = int(pi_all[li])
                if ov not in v_map:
                    v_map[ov] = len(pos_list)
                    pos_list.append(pos_all[ov].copy())
                    bi_list.append(bi_all[ov].copy())
                    bw_list.append(bw_all[ov].copy())
                    vert_part.append(ptag)
                v_loc.append(v_map[ov])
                n_loc.append(norm_all[li].copy())
                u_loc.append(uv_all[li].copy())
            tris_out.append((mnm, (v_loc[0], v_loc[1], v_loc[2]), (n_loc[0], n_loc[1], n_loc[2]), (u_loc[0], u_loc[1], u_loc[2])))

    append_part(uarm_skin_fi, ["skin"] * len(uarm_skin_fi), "uarm_skin")
    append_part(hand_fi, ["skin"] * len(hand_fi), "hand")
    append_part(
        body_a_fi,
        ["body_a_sided" if flg else "body_a" for flg in body_a_sided],
        "sleeve",
    )
    append_part(
        body_b01_fi,
        ["body_b01_sided" if flg else "body_b01" for flg in body_b01_sided],
        "sleeve",
    )

    # 规整材质顺序：skin -> body_a -> body_a_sided -> body_b01 -> body_b01_sided
    mat_order = {"skin": 0, "body_a": 1, "body_a_sided": 2, "body_b01": 3, "body_b01_sided": 4}
    tris_out.sort(key=lambda t: mat_order[t[0]])

    mc = Counter(t[0] for t in tris_out)
    print(
        f"  Loaded Alf 1P source: verts={len(pos_list)}, tris={len(tris_out)} "
        f"(uarm_skin={len(uarm_skin_fi)}, hands={len(hand_fi)}, sleeve_a={len(body_a_fi)}, acc_b01={len(body_b01_fi)})"
    )
    print(f"  1P material split: {dict(mc)}")
    return {
        "pos": np.array(pos_list, dtype=np.float64),
        "bi": np.array(bi_list, dtype=np.int32),
        "bw": np.array(bw_list, dtype=np.float64),
        "jlist": jlist,
        "tris": tris_out,
        "vert_part": vert_part,
        "bpos": bpos,
        "src_tips": src_tips,
    }


def fit_proportions_and_align(bpos: dict[str, np.ndarray], src_tips: dict[tuple[str, int], np.ndarray], off_world: dict[str, np.ndarray]):
    src_pts: dict[str, np.ndarray] = {}
    stk_pts: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}
    targets: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}

    for sl, su in SIDES:
        b = f"{P}{su}_"
        src_pts[b + "UpperArm"] = bpos[f"upperarm_{sl}"].copy()
        src_pts[b + "Forearm"] = bpos[f"lowerarm_{sl}"].copy()
        src_pts[b + "Hand"] = bpos[f"hand_{sl}"].copy()
        for d_i, fn in enumerate(FINGER_NAMES):
            src_pts[key_finger(su, d_i, 0)] = bpos[f"{fn}_01_{sl}"].copy()
            src_pts[key_finger(su, d_i, 1)] = bpos[f"{fn}_02_{sl}"].copy()
            src_pts[key_finger(su, d_i, 2)] = bpos[f"{fn}_03_{sl}"].copy()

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
        target_w = max(across(src_pts) * ratio, 0.98 * across(stk_pts))
        lateral = math.sqrt(max(0.01, target_w ** 2 - rem)) / abs(cur_lat)
        for digit in range(5):
            root = key_finger(side_u, digit, 0)
            offset = float(np.dot(stk_pts[root] - stk_pts[wrist], right)) * (lateral - 1.0) * right
            for seg in range(3):
                targets[key_finger(side_u, digit, seg)] = targets[key_finger(side_u, digit, seg)] + offset

        profiles[side_u] = {
            "view_scale": round(ratio, 5),
            "stock_width": round(across(stk_pts), 4),
            "target_width": round(target_w, 4),
            "src_width": round(across(src_pts), 4),
            "palm_width_ratio": round(target_w / across(stk_pts), 4),
        }

    base_targets = {k: v.copy() for k, v in targets.items()}

    # 官模解剖指蹼前移补偿（消除 MCP 根部肉感堆积）
    webbing_shifts = (0.00, 0.08, 0.28, 0.14, 0.24)
    for _, side_u in SIDES:
        for digit, w_shift in enumerate(webbing_shifts):
            if w_shift <= 0.0:
                continue
            k0 = key_finger(side_u, digit, 0)
            k1 = key_finger(side_u, digit, 1)
            u_seg0 = norm_vec(targets[k1] - targets[k0])
            targets[k0] = targets[k0] + w_shift * u_seg0

    old = src_pts
    new = targets
    maps: dict[str, np.ndarray] = {}

    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        old_hand = palm_frame(old, side_u)
        new_hand = palm_frame(base_targets, side_u)
        old_elbow_ax = old[b + "Hand"] - old[b + "Forearm"]
        new_elbow_ax = base_targets[b + "Hand"] - base_targets[b + "Forearm"]
        old_upper_ax = old[b + "Forearm"] - old[b + "UpperArm"]
        new_upper_ax = base_targets[b + "Forearm"] - base_targets[b + "UpperArm"]

        src_across = old_hand[:, 1]
        dst_across = new_hand[:, 1]
        elbow_map = build_frame(new_elbow_ax, dst_across) @ build_frame(old_elbow_ax, src_across).T
        upper_map = build_frame(new_upper_ax, dst_across) @ build_frame(old_upper_ax, src_across).T

        for name, ax, new_ax, rot in (
            (b + "UpperArm", old_upper_ax, new_upper_ax, upper_map),
            (b + "Forearm", old_elbow_ax, new_elbow_ax, elbow_map),
            (b + "Hand", old[b + "Finger2"] - old[b + "Hand"], base_targets[b + "Finger2"] - base_targets[b + "Hand"], new_hand @ old_hand.T),
        ):
            u = norm_vec(ax)
            len_ratio = float(np.linalg.norm(new_ax)) / float(np.linalg.norm(ax))
            stretch = np.eye(3, dtype=np.float64) + (len_ratio - 1.0) * np.outer(u, u)
            if name.endswith("_Hand"):
                lat_scale = float(np.linalg.norm(base_targets[b + "Finger1"] - base_targets[b + "Finger4"])) / float(np.linalg.norm(old[b + "Finger1"] - old[b + "Finger4"]))
                rotation = new_hand @ np.diag([len_ratio, lat_scale, 1.0]) @ old_hand.T
            else:
                rotation = rot @ stretch
            assert np.linalg.det(rotation) > 0.0, f"Negative det on {name}"
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = rotation
            M[:3, 3] = new[name] - rotation @ old[name]
            maps[name] = M

        s_back = -1.0 if side_u == "L" else +1.0
        ratio = float(profiles[side_u]["view_scale"])
        for digit in range(5):
            for seg in range(3):
                name = key_finger(side_u, digit, seg)
                if seg < 2:
                    child = key_finger(side_u, digit, seg + 1)
                    x = old[child] - old[name]
                    y = new[child] - new[name]
                    l_ratio = float(np.linalg.norm(y)) / max(1e-6, float(np.linalg.norm(x)))
                else:
                    x = src_tips[(side_u, digit)] - old[name]
                    prev_x = old[name] - old[key_finger(side_u, digit, seg - 1)]
                    prev_y = new[name] - new[key_finger(side_u, digit, seg - 1)]
                    l_prev = float(np.linalg.norm(prev_y)) / max(1e-6, float(np.linalg.norm(prev_x)))
                    l_ratio = 0.5 * (l_prev + ratio)

                if digit == 0:
                    old_f = build_frame(x, old_hand[:, 1], old_hand[:, 2])
                else:
                    old_f = build_frame(x, s_back * old_hand[:, 2], old_hand[:, 1])

                # 严格沿用原生官骨完整三维旋转帧，严禁用统一 new_hand 导致小指侧折掌！
                new_f = off_world[name][:3, :3].copy()
                assert np.linalg.det(old_f) > 0.99 and np.linalg.det(new_f) > 0.99
                mat = new_f @ np.diag([l_ratio, 1.0, 1.0]) @ old_f.T
                assert np.linalg.det(mat) > 0.0, f"Negative det on {name}"
                M = np.eye(4, dtype=np.float64)
                M[:3, :3] = mat
                M[:3, 3] = new[name] - mat @ old[name]
                maps[name] = M

        axes = {
            b + "UpperArm": old[b + "Forearm"] - old[b + "UpperArm"],
            b + "Forearm": old[b + "Hand"] - old[b + "Forearm"],
        }
        for digit in range(5):
            for seg in range(3):
                fname = key_finger(side_u, digit, seg)
                axes[fname] = (old[key_finger(side_u, digit, seg + 1)] - old[fname]) if seg < 2 else (src_tips[(side_u, digit)] - old[fname])
        for name, ax in axes.items():
            u = norm_vec(ax)
            c_sc = ratio * (1.14 if "_Finger4" in name else (1.06 if "_Finger" in name else 1.0))
            cross_scale = np.eye(3, dtype=np.float64) + (c_sc - 1.0) * (np.eye(3, dtype=np.float64) - np.outer(u, u))
            m3 = maps[name][:3, :3] @ cross_scale
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = m3
            M[:3, 3] = new[name] - m3 @ old[name]
            maps[name] = M

        wrist = b + "Hand"
        n_palm = old_hand[:, 2]
        thickness = np.eye(3, dtype=np.float64) + (ratio - 1.0) * np.outer(n_palm, n_palm)
        m3 = maps[wrist][:3, :3] @ thickness
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = m3
        M[:3, 3] = new[wrist] - m3 @ old[wrist]
        maps[wrist] = M

    max_res = max(float(np.linalg.norm((maps[nm][:3, :3] @ pt) + maps[nm][:3, 3] - new[nm])) for nm, pt in old.items())
    assert max_res < 1e-5, f"Anchor residual too large: {max_res}"

    # 远端四指 2D 掌平面 TPS（排除拇指 Finger0，近腕 u <= 0.70" 锁定笔直）
    palm_rbfs = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        M_h = maps[b + "Hand"]
        oh = palm_frame(old, side_u)
        p0_h = old[b + "Hand"].copy()
        e_u = oh[:, 0].copy()
        e_v = oh[:, 1].copy()

        ctrl_uv = [
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([0.75, 0.0], dtype=np.float64),
            np.array([0.75, -0.75], dtype=np.float64),
            np.array([0.75, 0.75], dtype=np.float64),
        ]
        ctrl_d = [np.zeros(3, dtype=np.float64) for _ in ctrl_uv]
        for digit in (1, 2, 3, 4):
            fn = key_finger(side_u, digit, 0)
            p_old_f = old[fn]
            p_by_h = (M_h[:3, :3] @ p_old_f) + M_h[:3, 3]
            dv = p_old_f - p0_h
            ctrl_uv.append(np.array([float(dv @ e_u), float(dv @ e_v)], dtype=np.float64))
            ctrl_d.append(new[fn] - p_by_h)

        C2 = np.array(ctrl_uv, dtype=np.float64)
        D = np.array(ctrl_d, dtype=np.float64)
        n_c = len(C2)
        r2 = np.sum((C2[:, None, :] - C2[None, :, :]) ** 2, axis=2)
        Phi = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
        P_poly = np.hstack([np.ones((n_c, 1), dtype=np.float64), C2])
        A_sys = np.zeros((n_c + 3, n_c + 3), dtype=np.float64)
        A_sys[:n_c, :n_c] = Phi
        A_sys[:n_c, n_c:] = P_poly
        A_sys[n_c:, :n_c] = P_poly.T
        rhs = np.zeros((n_c + 3, 3), dtype=np.float64)
        rhs[:n_c] = D
        sol = np.linalg.solve(A_sys, rhs)
        palm_rbfs[side_u] = {
            "p0": p0_h, "e_u": e_u, "e_v": e_v,
            "C2": C2, "w": sol[:n_c], "a": sol[n_c:], "hand_bone": b + "Hand",
        }

    print(f"  fit_proportions_and_align PASS: max_anchor_residual={max_res:.2e}\", profiles={profiles}")
    return maps, targets, profiles, palm_rbfs, src_pts


def eval_palm_rbf_and_jac(p: np.ndarray, rbf: dict) -> tuple[np.ndarray, np.ndarray]:
    p0, e_u, e_v = rbf["p0"], rbf["e_u"], rbf["e_v"]
    C2, w, a = rbf["C2"], rbf["w"], rbf["a"]
    dv = p - p0
    u, v = float(dv @ e_u), float(dv @ e_v)
    uv = np.array([u, v], dtype=np.float64)

    t = (u - 0.70) / 0.95
    if t <= 0.0:
        return np.zeros(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
    if t >= 1.0:
        fade, dfade_du = 1.0, 0.0
    else:
        fade = t * t * (3.0 - 2.0 * t)
        dfade_du = (6.0 * t * (1.0 - t)) / 0.95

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


def reshape_vertices_and_inv_t(pos: np.ndarray, reshape_weights: list[dict[str, float]], maps: dict[str, np.ndarray], palm_rbfs: dict):
    n_v = len(pos)
    linear = np.zeros((n_v, 3, 3), dtype=np.float64)
    base_lin = np.zeros((n_v, 3, 3), dtype=np.float64)
    offset = np.zeros((n_v, 3), dtype=np.float64)
    rbf_disp = np.zeros((n_v, 3), dtype=np.float64)
    for i, wdict in enumerate(reshape_weights):
        for bn, w in wdict.items():
            M = maps[bn]
            base_lin[i] += w * M[:3, :3]
            linear[i] += w * M[:3, :3]
            offset[i] += w * M[:3, 3]
            if bn.endswith("_Hand"):
                side_u = "L" if "_L_" in bn else "R"
                d_p, J_p = eval_palm_rbf_and_jac(pos[i], palm_rbfs[side_u])
                rbf_disp[i] += w * d_p
                linear[i] += w * J_p

    out_pos = np.einsum("ijk,ik->ij", base_lin, pos) + offset + rbf_disp
    inv_t = np.stack((
        np.cross(linear[:, :, 1], linear[:, :, 2]),
        np.cross(linear[:, :, 2], linear[:, :, 0]),
        np.cross(linear[:, :, 0], linear[:, :, 1]),
    ), axis=2)
    return out_pos, inv_t


def expand_cuff_clearance(
    out_pos: np.ndarray,
    tris_xformed: list,
    vert_part: list[str],
    off_world: dict[str, np.ndarray],
    exp_y: float = 0.13,
    exp_z: float = 0.11,
    t_start: float = 0.82,
    t_end: float = 1.00,
) -> tuple[np.ndarray, list, dict]:
    """
    Bug 2 修复：对白色翻边袖口与袖口花饰 (vert_part == 'sleeve'，含 body_a* 与 body_b01*)
    在 t ∈ [t_start, t_end..] 区域沿手腕局部横截面方向 (掌宽 e_y +13%, 掌厚 e_z +11%)
    以裸手腕中心为基准平滑微扩，并用解析雅可比逆转置同步更新法线，
    使静止及 ±52° 极限弯腕下保持 >= +0.10" 安全净空且花饰零脱离、灯笼袖主身零改动。
    """
    stk_pts = {n: m[:3, 3].copy() for n, m in off_world.items()}
    new_pos = out_pos.copy()
    n_verts = len(out_pos)
    vert_inv_t = [np.eye(3, dtype=np.float64) for _ in range(n_verts)]
    stats = {}

    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        sgn = 1.0 if side_u == "L" else -1.0
        fa_pt = off_world[b + "Forearm"][:3, 3]
        ha_pt = off_world[b + "Hand"][:3, 3]
        ax_full = ha_pt - fa_pt
        ax_len = float(np.linalg.norm(ax_full))
        ax_l2 = ax_len * ax_len + 1e-12
        e_x = ax_full / max(1e-10, ax_len)
        pf = palm_frame(stk_pts, side_u)
        e_y = norm_vec(pf[:, 1] - e_x * float(np.dot(pf[:, 1], e_x)))
        e_z = np.cross(e_x, e_y)
        curl = (stk_pts[b + "Finger22"] - stk_pts[b + "Finger21"]) - (stk_pts[b + "Finger21"] - stk_pts[b + "Finger2"])
        if float(np.dot(curl, e_z)) < 0.0:
            e_z = -e_z

        # 以手腕裸皮在 t ∈ [0.92, 1.00] 的横截面质心为对称扩张中心（天然温和对齐袖口与手腕中心）
        h_ref = []
        for vi in range(n_verts):
            if vert_part[vi] == "hand" and out_pos[vi, 0] * sgn > 0.0:
                d = out_pos[vi] - fa_pt
                tv = float(np.dot(d, ax_full) / ax_l2)
                if 0.92 <= tv <= 1.00:
                    h_ref.append((float(np.dot(d, e_y)), float(np.dot(d, e_z))))
        cy0, cz0 = np.mean(h_ref, axis=0) if h_ref else (0.0, 0.0)

        touched = 0
        max_disp = 0.0
        span_t = max(1e-6, t_end - t_start)
        for vi in range(n_verts):
            if vert_part[vi] != "sleeve" or out_pos[vi, 0] * sgn <= 0.0:
                continue
            d = out_pos[vi] - fa_pt
            tv = float(np.dot(d, ax_full) / ax_l2)
            if tv <= t_start:
                continue
            u_t = max(0.0, min(1.0, (tv - t_start) / span_t))
            wc = u_t * u_t * (3.0 - 2.0 * u_t)
            dwc_dx = (6.0 * u_t * (1.0 - u_t)) / (span_t * ax_len) if (0.0 < u_t < 1.0) else 0.0

            ry = float(np.dot(d, e_y)) - float(cy0)
            rz = float(np.dot(d, e_z)) - float(cz0)
            disp = (ry * exp_y * wc) * e_y + (rz * exp_z * wc) * e_z
            new_pos[vi] = out_pos[vi] + disp
            max_disp = max(max_disp, float(np.linalg.norm(disp)))
            touched += 1

            # 解析雅可比 J = I + d(disp)/dp，并用 J^{-T} 精确更新法线
            J = (
                np.eye(3, dtype=np.float64)
                + (exp_y * wc) * np.outer(e_y, e_y)
                + (exp_z * wc) * np.outer(e_z, e_z)
                + (ry * exp_y * dwc_dx) * np.outer(e_y, e_x)
                + (rz * exp_z * dwc_dx) * np.outer(e_z, e_x)
            )
            vert_inv_t[vi] = np.linalg.inv(J).T

        stats[side_u] = {
            "exp_y": exp_y,
            "exp_z": exp_z,
            "wrist_ref_yz": [round(float(cy0), 4), round(float(cz0), 4)],
            "touched_sleeve_verts": touched,
            "max_disp_in": round(max_disp, 4),
        }

    new_tris = []
    for mnm, (v0, v1, v2), (n0, n1, n2), uvs in tris_xformed:
        if vert_part[v0] == "sleeve":
            nn = (
                norm_vec(vert_inv_t[v0] @ n0),
                norm_vec(vert_inv_t[v1] @ n1),
                norm_vec(vert_inv_t[v2] @ n2),
            )
            new_tris.append((mnm, (v0, v1, v2), nn, uvs))
        else:
            new_tris.append((mnm, (v0, v1, v2), (n0, n1, n2), uvs))

    print(f"  [Bug 2 Cuff Clearance] Smoothly expanded cuff & trim (ey=+{exp_y*100:.0f}%, ez=+{exp_z*100:.0f}%): {stats}")
    return new_pos, new_tris, stats


def subdivide_hand_loop_crease_preserving(
    pos_src: np.ndarray,
    out_pos: np.ndarray,
    tris_xformed: list,
    vert_part: list[str],
    base_weights: list[dict[str, float]],
    relax_factor: float = 0.88,
) -> tuple[np.ndarray, list, list[str], list[dict[str, float]], set[int], dict]:
    """
    问题 3A 修复：仅对裸手 (vert_part == 'hand') 执行 1 级 Hoppe-DeRose 折痕保形 Loop 曲面细分：
    1. 按源空间 3D 位置焊接手部流形拓扑（消除 UV 缝处的假开放边撕裂）；
    2. 精准识别腕底开放边界环与 10 片指甲的 340 条锐边 (>15° 法线分裂) 及 20 个 4 度角点：
       - 特征边中点走 0.5*(v0+v1)，2 度特征点走 0.75*v + 0.125*(c0+c1)，角点钉死 v'=v；
       - 光滑皮肤内部边/点走标准 Loop 曲面松弛（配合 relax_factor=0.88 兼顾圆润弧线与细手指防过缩）；
    3. 每个三角形角点 UV 严格按面内中点 0.5*(u_a+u_b) 独立线性插值，UV 接缝零拉花零错位；
    4. 权重沿拓扑边 0.5/0.5 插值，绝不跨指串权；
    5. 细分后按 32 个光滑片（2 手部皮肤 + 30 指甲面片）各自重算夹角加权光滑法线，保留指甲清晰硬边；
    6. 不触碰 uarm_skin 与 sleeve，返回细分后 nail_vids 供后续指节平滑严格保护指甲刚性。
    """
    hand_tri_indices = [i for i, t in enumerate(tris_xformed) if vert_part[t[1][0]] == "hand"]
    other_tris = [t for i, t in enumerate(tris_xformed) if vert_part[t[1][0]] != "hand"]

    # 1. 在源空间按 3D 位置焊接 hand 拓扑顶点
    hand_orig_vs = sorted({v for i in hand_tri_indices for v in tris_xformed[i][1]})
    k2w: dict[tuple[float, float, float], int] = {}
    v2w: dict[int, int] = {}
    w_out_pos_list: list[np.ndarray] = []
    w_bw_list: list[dict[str, float]] = []
    for v in hand_orig_vs:
        p = pos_src[v]
        k = (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))
        if k not in k2w:
            k2w[k] = len(w_out_pos_list)
            w_out_pos_list.append(out_pos[v].copy())
            w_bw_list.append(dict(base_weights[v]))
        v2w[v] = k2w[k]
    n_w = len(w_out_pos_list)
    w_out_pos = np.array(w_out_pos_list, dtype=np.float64)

    # 2. 构建焊接三角形表与边邻接，精确检测边界边与 >15° 指甲折痕边
    h_tris = []
    edge_adj: dict[tuple[int, int], list[tuple[int, np.ndarray, np.ndarray, int]]] = defaultdict(list)
    for hi, ti in enumerate(hand_tri_indices):
        mnm, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) = tris_xformed[ti]
        ws = (v2w[v0], v2w[v1], v2w[v2])
        ns = (norm_vec(n0), norm_vec(n1), norm_vec(n2))
        us = (u0.copy(), u1.copy(), u2.copy())
        h_tris.append((mnm, ws, ns, us))
        for ei in range(3):
            a, b_i, c = ei, (ei + 1) % 3, (ei + 2) % 3
            wa, wb, wc = ws[a], ws[b_i], ws[c]
            if wa < wb:
                edge_adj[(wa, wb)].append((hi, ns[a], ns[b_i], wc))
            else:
                edge_adj[(wb, wa)].append((hi, ns[b_i], ns[a], wc))

    boundary_edges: set[tuple[int, int]] = set()
    crease_edges: set[tuple[int, int]] = set()
    for ek, lst in edge_adj.items():
        if len(lst) == 1:
            boundary_edges.add(ek)
        elif len(lst) == 2:
            ang_a = math.degrees(math.acos(np.clip(float(np.dot(lst[0][1], lst[1][1])), -1.0, 1.0)))
            ang_b = math.degrees(math.acos(np.clip(float(np.dot(lst[0][2], lst[1][2])), -1.0, 1.0)))
            if max(ang_a, ang_b) > 15.0:
                crease_edges.add(ek)
    feature_edges = boundary_edges | crease_edges

    # 3. 划分光滑面片（跨过 crease_edges 断开）并识别 10 片指甲的 30 块小面片 (size < 500)
    tri_adj_sm = defaultdict(set)
    for ek, lst in edge_adj.items():
        if len(lst) == 2 and ek not in crease_edges:
            tri_adj_sm[lst[0][0]].add(lst[1][0])
            tri_adj_sm[lst[1][0]].add(lst[0][0])
    tri_patch = [-1] * len(h_tris)
    patch_sizes = []
    for hi in range(len(h_tris)):
        if tri_patch[hi] >= 0:
            continue
        pid = len(patch_sizes)
        st = [hi]
        tri_patch[hi] = pid
        cnt = 0
        while st:
            cur = st.pop()
            cnt += 1
            for nb in tri_adj_sm[cur]:
                if tri_patch[nb] < 0:
                    tri_patch[nb] = pid
                    st.append(nb)
        patch_sizes.append(cnt)
    nail_patches = {pid for pid, sz in enumerate(patch_sizes) if sz < 500}

    # 4. 计算边中点新顶点（特征边保形中点，内部光滑边标准 Loop 权重）
    all_nbs = defaultdict(set)
    feat_nbs = defaultdict(set)
    edge_vid: dict[tuple[int, int], int] = {}
    edge_pos_list: list[np.ndarray] = []
    edge_bw_list: list[dict[str, float]] = []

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
        mw = defaultdict(float)
        for bn, wval in w_bw_list[wa].items():
            mw[bn] += 0.5 * wval
        for bn, wval in w_bw_list[wb].items():
            mw[bn] += 0.5 * wval
        edge_vid[ek] = n_w + len(edge_pos_list)
        edge_pos_list.append(ep)
        edge_bw_list.append(reduced_weights_dict(mw))

    # 5. 更新旧顶点位置（Hoppe-DeRose 折痕规则）
    old_pos_new = np.zeros_like(w_out_pos)
    corner_verts = 0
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
            corner_verts += 1

    sub_pos = np.vstack([old_pos_new, np.array(edge_pos_list, dtype=np.float64)])
    sub_bw = w_bw_list + edge_bw_list

    # 6. 1-to-4 拆分三角形 + 独立面内 UV 线性中点 + 32 片夹角加权光滑法线
    def _ev(a: int, b_: int) -> int:
        return edge_vid[(a, b_) if a < b_ else (b_, a)]

    sub_tris_meta = []
    nrm_acc = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    local_nail_vids: set[int] = set()

    for hi, (mnm, (w0, w1, w2), _, (u0, u1, u2)) in enumerate(h_tris):
        pid = tri_patch[hi]
        m01, m12, m20 = _ev(w0, w1), _ev(w1, w2), _ev(w2, w0)
        u01, u12, u20 = 0.5 * (u0 + u1), 0.5 * (u1 + u2), 0.5 * (u2 + u0)
        quads = (
            ((w0, m01, m20), (u0, u01, u20)),
            ((m01, w1, m12), (u01, u1, u12)),
            ((m20, m12, w2), (u20, u12, u2)),
            ((m01, m12, m20), (u01, u12, u20)),
        )
        for (a, b_, c), us_q in quads:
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
            if pid in nail_patches:
                local_nail_vids.update((a, b_, c))

    # 7. 将非 hand 顶点压缩重排后与细分 hand 顶点合并为新的全局缓冲
    other_used_vs = sorted({v for _, vs, _, _ in other_tris for v in vs})
    old_to_new: dict[int, int] = {}
    merged_pos: list[np.ndarray] = []
    merged_part: list[str] = []
    merged_bw: list[dict[str, float]] = []
    for ov in other_used_vs:
        old_to_new[ov] = len(merged_pos)
        merged_pos.append(out_pos[ov].copy())
        merged_part.append(vert_part[ov])
        merged_bw.append(dict(base_weights[ov]))

    hand_offset = len(merged_pos)
    for i in range(len(sub_pos)):
        merged_pos.append(sub_pos[i])
        merged_part.append("hand")
        merged_bw.append(sub_bw[i])

    merged_tris = []
    for mnm, (v0, v1, v2), nrms, uvs in other_tris:
        merged_tris.append((mnm, (old_to_new[v0], old_to_new[v1], old_to_new[v2]), nrms, uvs))

    for mnm, pid, (a, b_, c), (ua, ub, uc) in sub_tris_meta:
        na = norm_vec(nrm_acc[(pid, a)])
        nb = norm_vec(nrm_acc[(pid, b_)])
        nc = norm_vec(nrm_acc[(pid, c)])
        merged_tris.append(
            (mnm, (hand_offset + a, hand_offset + b_, hand_offset + c), (na, nb, nc), (ua, ub, uc))
        )

    # 规整材质顺序：skin -> body_a -> body_a_sided -> body_b01 -> body_b01_sided
    mat_order = {"skin": 0, "body_a": 1, "body_a_sided": 2, "body_b01": 3, "body_b01_sided": 4}
    merged_tris.sort(key=lambda t: mat_order[t[0]])

    global_nail_vids = {hand_offset + vid for vid in local_nail_vids}
    sub_stats = {
        "hand_welded_verts_before": n_w,
        "hand_verts_after": len(sub_pos),
        "hand_tris_before": len(h_tris),
        "hand_tris_after": len(sub_tris_meta),
        "boundary_edges": len(boundary_edges),
        "crease_nail_edges": len(crease_edges),
        "corner_pinned_verts": corner_verts,
        "smooth_patches": len(patch_sizes),
        "nail_patches": len(nail_patches),
        "nail_verts_protected": len(global_nail_vids),
        "relax_factor": relax_factor,
    }
    print(
        f"  [Problem 3A Loop Subdiv] Hand {n_w}->{len(sub_pos)} verts, {len(h_tris)}->{len(sub_tris_meta)} tris, "
        f"protected {len(crease_edges)} nail creases / {corner_verts} corners / {len(nail_patches)} nail patches."
    )
    return (
        np.array(merged_pos, dtype=np.float64),
        merged_tris,
        merged_part,
        merged_bw,
        global_nail_vids,
        sub_stats,
    )


def smooth_hand_palm_finger_weights(
    out_pos: np.ndarray,
    tris: list,
    vert_part: list[str],
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    nail_vids: set[int] | None = None,
) -> dict:
    """宽幅解剖 MCP + 对称 PIP/DIP 权重重构 + 3 轮跨指隔离平滑（仅作用于裸手与五指，绝对保护指甲与袖子）。"""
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
        if mname != "skin":
            continue
        if vert_part[v0] != "hand":
            continue
        hand_vs.update((v0, v1, v2))
        adj[v0].update((v1, v2))
        adj[v1].update((v0, v2))
        adj[v2].update((v0, v1))

    mcp_ranges = {1: (-0.20, 0.78), 2: (-0.18, 0.90), 3: (-0.18, 0.88), 4: (-0.18, 0.80)}
    finger_invs, finger_lens = {}, {}
    pip_invs, dip_invs, seg1_lens = {}, {}, {}
    for _, side_u in SIDES:
        for d in (1, 2, 3, 4):
            fn0, fn1, fn2 = key_finger(side_u, d, 0), key_finger(side_u, d, 1), key_finger(side_u, d, 2)
            finger_invs[(side_u, d)] = np.linalg.inv(off_world[fn0])
            pip_invs[(side_u, d)] = np.linalg.inv(off_world[fn1])
            dip_invs[(side_u, d)] = np.linalg.inv(off_world[fn2])
            finger_lens[(side_u, d)] = float(np.linalg.norm(off_world[fn1][:3, 3] - off_world[fn0][:3, 3]))
            seg1_lens[(side_u, d)] = float(np.linalg.norm(off_world[fn2][:3, 3] - off_world[fn1][:3, 3]))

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
                Minv = finger_invs[(side_u, d)]
                lp = Minv[:3, :3] @ p + Minv[:3, 3]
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
            Minv = finger_invs[(side_u, chosen_d)]
            lp = Minv[:3, :3] @ p + Minv[:3, 3]
            x0_d, x1_d = mcp_ranges[chosen_d]
            if lp[0] < finger_lens[(side_u, chosen_d)] - 0.12:
                w_f = smoothstep01((lp[0] - x0_d) / (x1_d - x0_d))
                if is_pure_hand:
                    w_f *= (1.0 - smoothstep01((abs(lp[2]) - 0.34) / 0.22))
                w_f = float(np.clip(w_f, 0.0, 1.0))
                fn0 = key_finger(side_u, chosen_d, 0)
                if w_f <= 1e-4:
                    skin_weights[vi] = [(b + "Hand", 1.0)]
                elif w_f >= 1.0 - 1e-4:
                    skin_weights[vi] = [(fn0, 1.0)]
                else:
                    skin_weights[vi] = reduced_weights_list({b + "Hand": 1.0 - w_f, fn0: w_f})
                mcp_rebuilt += 1

    # 问题 3B 修复：四指 (d=1..4) 对称宽幅解剖 PIP / DIP 权重重构（严格跨指隔离 + 绝不碰大拇指与指甲）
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
        L0 = finger_lens[(side_u, d)]
        L1 = seg1_lens[(side_u, d)]
        hw_pip = min(0.45, 0.25 * L0, 0.44 * L1)
        hw_dip = min(0.34, 0.36 * L1)

        M1_inv = pip_invs[(side_u, d)]
        M2_inv = dip_invs[(side_u, d)]
        x_pip = float((M1_inv[:3, :3] @ p + M1_inv[:3, 3])[0])
        x_dip = float((M2_inv[:3, :3] @ p + M2_inv[:3, 3])[0])

        if -hw_pip < x_pip < hw_pip and x_dip <= -hw_dip:
            wf1 = smoothstep01((x_pip + hw_pip) / (2.0 * hw_pip))
            if wf1 <= 1e-4:
                skin_weights[vi] = [(fn0, 1.0)]
            elif wf1 >= 1.0 - 1e-4:
                skin_weights[vi] = [(fn1, 1.0)]
            else:
                skin_weights[vi] = reduced_weights_list({fn0: 1.0 - wf1, fn1: wf1})
            pip_rebuilt += 1
        elif -hw_dip < x_dip < hw_dip and x_pip >= hw_pip:
            wf2 = smoothstep01((x_dip + hw_dip) / (2.0 * hw_dip))
            if wf2 <= 1e-4:
                skin_weights[vi] = [(fn1, 1.0)]
            elif wf2 >= 1.0 - 1e-4:
                skin_weights[vi] = [(fn2, 1.0)]
            else:
                skin_weights[vi] = reduced_weights_list({fn1: 1.0 - wf2, fn2: wf2})
            dip_rebuilt += 1
        elif x_pip >= hw_pip and x_dip <= -hw_dip:
            skin_weights[vi] = [(fn1, 1.0)]
        elif x_dip >= hw_dip:
            skin_weights[vi] = [(fn2, 1.0)]

    dom_digit: dict[int, int | None] = {}
    for vi in hand_vs:
        ds = defaultdict(float)
        for bn, w in skin_weights[vi]:
            d = _finger_digit(bn)
            if d is not None:
                ds[d] += w
        if not ds:
            dom_digit[vi] = None
        else:
            bd, bw_ = max(ds.items(), key=lambda kv: kv[1])
            dom_digit[vi] = bd if bw_ >= 0.20 else None

    smooth_set = set()
    for vi in hand_vs:
        if vi in nail_vids:
            continue
        wmap = dict(skin_weights[vi])
        side_u = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{side_u}_"
        has_arm = sum(w for bn, w in wmap.items() if bn in (b + "UpperArm", b + "Forearm", b + "Forearm_driven", b + "Driven_ulna"))
        has_fin = sum(w for bn, w in wmap.items() if bn.startswith(b + "Finger"))
        # 严格排除指尖末段 (Finger*2 >= 0.98) 与大拇指指甲区，保护指尖刚性
        if has_arm < 0.02 and has_fin > 0.0 and not any(bn.endswith("2") and w >= 0.98 for bn, w in wmap.items()):
            smooth_set.add(vi)

    # 3 轮严格跨指隔离 Laplacian 平滑（在 1 级细分高密网格上形成柔和解剖过渡）
    for _it in range(3):
        nxt = {}
        for vi in smooth_set:
            nbs = [nb for nb in adj[vi] if nb in hand_vs]
            if not nbs:
                continue
            my_d = dom_digit.get(vi)
            p0 = out_pos[vi]
            acc = defaultdict(float)
            for bn, w in skin_weights[vi]:
                acc[bn] += 0.80 * w
            inv_sum = 0.0
            nb_w = []
            for nb in nbs:
                nb_d = dom_digit.get(nb)
                if my_d is not None and nb_d is not None and nb_d != my_d:
                    continue
                iw = 1.0 / max(0.03, float(np.linalg.norm(out_pos[nb] - p0)))
                inv_sum += iw
                nb_w.append((nb, iw))
            if inv_sum <= 1e-9:
                continue
            sc = 0.20 / inv_sum
            for nb, iw in nb_w:
                for bn, w in skin_weights[nb]:
                    d_bn = _finger_digit(bn)
                    if my_d is not None and d_bn is not None and d_bn != my_d:
                        continue
                    acc[bn] += (iw * sc) * w
            nxt[vi] = reduced_weights_list(acc)
        for vi, wl in nxt.items():
            skin_weights[vi] = wl

    # 审计左手指 PIP / DIP 实际过渡带宽度
    joint_widths = {}
    for d in (1, 2, 3, 4):
        fn0, fn1, fn2 = key_finger("L", d, 0), key_finger("L", d, 1), key_finger("L", d, 2)
        M1_inv, M2_inv = pip_invs[("L", d)], dip_invs[("L", d)]
        px, dx = [], []
        for vi in hand_vs:
            if out_pos[vi, 0] < 0.0:
                continue
            wm = dict(skin_weights[vi])
            if wm.get(fn0, 0.0) > 0.02 and wm.get(fn1, 0.0) > 0.02:
                px.append(float((M1_inv[:3, :3] @ out_pos[vi] + M1_inv[:3, 3])[0]))
            if wm.get(fn1, 0.0) > 0.02 and wm.get(fn2, 0.0) > 0.02:
                dx.append(float((M2_inv[:3, :3] @ out_pos[vi] + M2_inv[:3, 3])[0]))
        joint_widths[f"L_Finger{d}"] = {
            "pip_w": round(max(px) - min(px), 3) if px else 0.0,
            "pip_n": len(px),
            "dip_w": round(max(dx) - min(dx), 3) if dx else 0.0,
            "dip_n": len(dx),
        }

    print(
        f"  [1P Weight Isolation] MCP={mcp_rebuilt}, PIP={pip_rebuilt}, DIP={dip_rebuilt}, "
        f"isolated-smoothed(3x)={len(smooth_set)} | widths={joint_widths}"
    )
    return {
        "mcp_rebuilt": mcp_rebuilt,
        "pip_rebuilt": pip_rebuilt,
        "dip_rebuilt": dip_rebuilt,
        "isolated_smoothed": len(smooth_set),
        "joint_widths_L": joint_widths,
    }


def smooth_wrist_weights_topo(
    out_pos: np.ndarray,
    tris: list,
    vert_part: list[str],
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    iters: int = 2,
    lam: float = 0.30,
) -> dict:
    """方案 C (M2_WOnly) 腕区 2 轮反距离拓扑权重平滑（仅作用于裸手 hand 0.72 <= t <= 1.13 纯臂/掌非手指非上臂节点）。"""
    fa_axes = {}
    for _, side_u in SIDES:
        fa_pt = off_world[f"{P}{side_u}_Forearm"][:3, 3]
        ha_pt = off_world[f"{P}{side_u}_Hand"][:3, 3]
        ax = ha_pt - fa_pt
        fa_axes[side_u] = (fa_pt, ax, float(np.dot(ax, ax)))

    def _rkey(p: np.ndarray) -> tuple[float, float, float]:
        return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))

    pos_verts: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    pos_coord: dict[tuple[float, float, float], np.ndarray] = {}
    adj: dict[tuple[float, float, float], set[tuple[float, float, float]]] = defaultdict(set)
    for mname, (v0, v1, v2), _, _ in tris:
        if mname != "skin" or vert_part[v0] != "hand":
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
        cur_w[k] = reduced_weights_dict(mg)

    eligible: set[tuple[float, float, float]] = set()
    for k, wmap in cur_w.items():
        p = pos_coord[k]
        side_u = "L" if float(p[0]) >= 0.0 else "R"
        fa_pt, ax, len2 = fa_axes[side_u]
        t = float(np.dot(p - fa_pt, ax) / (len2 + 1e-12))
        if not (0.72 <= t <= 1.13):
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
            nxt_w[k] = reduced_weights_dict(acc)
        cur_w = nxt_w

    for k in eligible:
        uni = sorted(cur_w[k].items(), key=lambda kv: (-kv[1], kv[0]))
        for vi in pos_verts[k]:
            skin_weights[vi] = list(uni)
    print(f"  [1P Wrist Topo Smooth] Smoothed {len(eligible)} hand wrist nodes (iters={iters}, lam={lam:.2f})")
    return {"smoothed_nodes": len(eligible), "iters": iters, "lam": lam}


def fix_alf_saddle_webbing_and_thumb_cleft(
    out_pos: np.ndarray,
    tris: list,
    vert_part: list[str],
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    nail_vids: set[int],
    targets: dict[str, np.ndarray],
    skin_mat_name: str = "skin",
    hand_anchor_palm: float = 0.62,
    hand_anchor_back: float = 0.35,
    u_above_saddle: float = 0.16,
    smooth_iters: int = 6,
) -> dict:
    """
    04 手册 §3.1 标配（阿芙实模正中鞍点适配）：
    - 仅在两指正中鞍带 s ∈ [0.45, 0.55] 提取真实指缝分叉槽底 u_saddle（排除圆柱指干侧壁虚高 u，
      100% 保护分叉点以上独立指干单指对称权重，杜绝食指葫芦收腰）；
    - 背腹分层抗拉伸回锚（掌心侧/游离缘 ~0.62 锚定 Hand + 50/50 两指过渡，掌背侧 ~0.35 保握拳饱满无凹坑）；
    - 全量扫描裸手非指甲节点，清零全部虎口 F0-F1..4 跨指混叠并回补 Hand + 2-ring 域隔离局部平滑。
    """
    def rkey(p: np.ndarray) -> tuple[float, float, float]:
        return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))

    def _is_pip_or_dip(wm: dict[str, float]) -> bool:
        return any(
            "_Finger" in bn and bn.endswith(("01", "11", "21", "31", "41", "02", "12", "22", "32", "42")) and w > 0.20
            for bn, w in wm.items()
        )

    pos_groups: dict[tuple[float, float, float], list[int]] = defaultdict(list)
    key_pos: dict[tuple[float, float, float], np.ndarray] = {}
    key_is_nail: set[tuple[float, float, float]] = set()
    adj: dict[tuple[float, float, float], set[tuple[float, float, float]]] = defaultdict(set)
    for mname, (v0, v1, v2), _, _ in tris:
        if mname != skin_mat_name or vert_part[v0] != "hand":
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
        node_w[k] = reduced_weights_dict(acc)

    touched_nodes: set[tuple[float, float, float]] = set()
    protected_shaft_nodes: set[tuple[float, float, float]] = set()
    cleft_reports = {}

    for _, side_u in SIDES:
        hb = f"{P}{side_u}_Hand"
        p_ha = targets[hb]
        p_f1, p_f2, p_f4 = targets[f"{P}{side_u}_Finger1"], targets[f"{P}{side_u}_Finger2"], targets[f"{P}{side_u}_Finger4"]
        back_dir = norm_vec(np.cross(p_f2 - p_ha, p_f1 - p_f4))
        if float(np.dot(off_world[f"{P}{side_u}_Finger01"][:3, 3] - p_ha, back_dir)) > 0.0:
            back_dir = -back_dir

        side_keys = [
            k for k, p in key_pos.items()
            if k not in key_is_nail
            and ((side_u == "L" and p[0] > 0.0) or (side_u == "R" and p[0] < 0.0))
            and not any(tag in bn for bn in node_w[k] for tag in ("UpperArm", "Forearm", "Driven_ulna", "Finger0"))
            and not _is_pip_or_dip(node_w[k])
        ]

        for dA, dB in ((1, 2), (2, 3), (3, 4)):
            fA0, fA1 = f"{P}{side_u}_Finger{dA}", f"{P}{side_u}_Finger{dA}1"
            fB0, fB1 = f"{P}{side_u}_Finger{dB}", f"{P}{side_u}_Finger{dB}1"
            pA, pA1 = targets[fA0], targets[fA1]
            pB, pB1 = targets[fB0], targets[fB1]

            ax = norm_vec(0.5 * (norm_vec(pA1 - pA) + norm_vec(pB1 - pB)))
            vAB = pB - pA
            vAB_perp = vAB - ax * float(np.dot(vAB, ax))
            span = float(np.linalg.norm(vAB_perp))
            e_lat = vAB_perp / max(1e-8, span)
            e_back = norm_vec(back_dir - ax * float(np.dot(back_dir, ax)) - e_lat * float(np.dot(back_dir, e_lat)))
            u_pip_max = min(float(np.dot(pA1 - pA, ax)), float(np.dot(pB1 - pB, ax))) - 0.28

            saddle_us = []
            proj_cache = {}
            for k in side_keys:
                p = key_pos[k]
                s_val = float(np.dot(p - pA, e_lat)) / max(1e-8, span)
                if not (-0.10 <= s_val <= 1.10):
                    continue
                s_cl = max(0.0, min(1.0, s_val))
                p_base = (1.0 - s_cl) * pA + s_cl * pB
                u_val = float(np.dot(p - p_base, ax))
                h_back = float(np.dot(p - p_base, e_back))
                if abs(h_back) > 0.85:
                    continue
                proj_cache[k] = (s_val, u_val, h_back)
                if 0.45 <= s_val <= 0.55 and -0.35 <= u_val <= min(1.05, u_pip_max):
                    saddle_us.append(u_val)

            if not saddle_us:
                continue
            u_saddle = float(max(saddle_us))
            u_cap = u_saddle + u_above_saddle
            cnt = 0
            ha_palm_eff = hand_anchor_palm - (0.05 if (dA, dB) == (3, 4) else 0.0)
            for k, (s_val, u_val, h_back) in proj_cache.items():
                if u_val > u_cap + 0.03:
                    protected_shaft_nodes.add(k)
                    continue
                w_lat = smoothstep01((s_val - 0.25) / 0.17) * (1.0 - smoothstep01((s_val - 0.58) / 0.17))
                if w_lat <= 1e-5:
                    continue
                w_ax = smoothstep01((u_val - (-0.42)) / 0.34) * (1.0 - smoothstep01((u_val - (u_saddle - 0.03)) / (u_above_saddle + 0.03)))
                alpha = w_lat * w_ax
                if alpha <= 1e-5:
                    continue

                wm = dict(node_w[k])
                w_pool = wm.get(hb, 0.0) + wm.get(fA0, 0.0) + wm.get(fB0, 0.0)
                if w_pool < 0.55:
                    continue

                t_back = smoothstep01((h_back - (-0.10)) / 0.35)
                ha_base = ha_palm_eff * (1.0 - t_back) + hand_anchor_back * t_back
                u_norm = max(0.0, min(1.0, (u_val + 0.35) / max(0.35, u_saddle + 0.35)))
                w_hand_tgt = ha_base + (1.0 - ha_base) * (1.0 - smoothstep01(u_norm)) * 0.55
                rem_f = max(0.0, 1.0 - w_hand_tgt)
                frac_B = smoothstep01((s_val - 0.26) / 0.48)

                new_wm = {bn: val for bn, val in wm.items() if bn not in (hb, fA0, fB0)}
                new_wm[hb] = (1.0 - alpha) * wm.get(hb, 0.0) + alpha * (w_pool * w_hand_tgt)
                new_wm[fA0] = (1.0 - alpha) * wm.get(fA0, 0.0) + alpha * (w_pool * rem_f * (1.0 - frac_B))
                new_wm[fB0] = (1.0 - alpha) * wm.get(fB0, 0.0) + alpha * (w_pool * rem_f * frac_B)

                node_w[k] = reduced_weights_dict(new_wm)
                touched_nodes.add(k)
                cnt += 1
            cleft_reports[f"{side_u}_F{dA}F{dB}"] = {"u_saddle": round(u_saddle, 3), "adjusted_nodes": cnt}

    smooth_ring = set(touched_nodes)
    for k in list(touched_nodes):
        for nb in adj[k]:
            if nb in key_is_nail or nb in protected_shaft_nodes:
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
            lam = 0.36 if k in touched_nodes else 0.22
            for bn, w in node_w[k].items():
                acc[bn] += (1.0 - lam) * w
            p0 = key_pos[k]
            iws = [1.0 / max(0.03, float(np.linalg.norm(key_pos[nb] - p0))) for nb in nbs]
            s_iw = sum(iws)
            for nb, iw in zip(nbs, iws):
                f = lam * iw / s_iw
                for bn, w in node_w[nb].items():
                    acc[bn] += f * w
            nxt[k] = reduced_weights_dict(acc)
        for k, wm in nxt.items():
            node_w[k] = wm

    thumb_cleft_nodes: set[tuple[float, float, float]] = set()
    for k in pos_groups:
        if k in key_is_nail:
            continue
        p = key_pos[k]
        side_u = "L" if float(p[0]) >= 0.0 else "R"
        hb = f"{P}{side_u}_Hand"
        wm = dict(node_w[k])
        f0s = [(bn, w) for bn, w in wm.items() if bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4]
        f14s = [(bn, w) for bn, w in wm.items() if bn.startswith(f"{P}{side_u}_Finger") and not bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4]
        if f0s and f14s:
            drop = f14s if sum(w for _, w in f0s) >= sum(w for _, w in f14s) else f0s
            for bn, w in drop:
                wm.pop(bn, None)
                wm[hb] = wm.get(hb, 0.0) + w
            node_w[k] = reduced_weights_dict(wm)
            thumb_cleft_nodes.add(k)

    tc_ring: set[tuple[float, float, float]] = set()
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
                if any(t in bn for bn in node_w[k] for t in ("UpperArm", "Forearm", "Driven_ulna")):
                    continue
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
                nxt_tc[k] = reduced_weights_dict(acc)
            for k, wm in nxt_tc.items():
                node_w[k] = wm
        for k in tc_ring:
            side_u = "L" if float(key_pos[k][0]) >= 0.0 else "R"
            hb = f"{P}{side_u}_Hand"
            wm = dict(node_w[k])
            f0s = [(bn, w) for bn, w in wm.items() if bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4]
            f14s = [(bn, w) for bn, w in wm.items() if bn.startswith(f"{P}{side_u}_Finger") and not bn.startswith(f"{P}{side_u}_Finger0") and w > 1e-4]
            if f0s and f14s:
                drop = f14s if sum(w for _, w in f0s) >= sum(w for _, w in f14s) else f0s
                for bn, w in drop:
                    wm.pop(bn, None)
                    wm[hb] = wm.get(hb, 0.0) + w
                node_w[k] = reduced_weights_dict(wm)

    for k in (smooth_ring | thumb_cleft_nodes | tc_ring):
        wl = sorted(node_w[k].items(), key=lambda kv: (-kv[1], kv[0]))
        for vi in pos_groups[k]:
            skin_weights[vi] = list(wl)

    print(
        f"  [1P Webbing & Thumb Cleft Fix] saddle_nodes={len(touched_nodes)}, "
        f"thumb_cleft_fixed={len(thumb_cleft_nodes)}, clefts={cleft_reports}"
    )
    return {
        "hand_anchor_palm": hand_anchor_palm,
        "hand_anchor_back": hand_anchor_back,
        "u_above_saddle": u_above_saddle,
        "touched_webbing_nodes": len(touched_nodes),
        "thumb_cleft_fixed": len(thumb_cleft_nodes),
        "clefts": cleft_reports,
    }


def apply_watertight_puff_weights(
    records: list,
    off_world: dict[str, np.ndarray],
    t_start: float = 0.20,
    t_end: float = 0.825,
) -> tuple[list, dict]:
    """
    04 手册 §7.4 [测试项修复] 阿芙宽袖水密清零 Forearm + 均匀 FD -> DU 线性过渡：
    - 三零水密前提：0 网格切开、0 接缝收缩、0 新增封口内衬三角面；
    - 精准识别阿芙 body_a / body_a_sided 的 4 个实测 UV 面板：
      * puff_stripe (u∈[0.29,0.57], v∈[0.53,0.94]): 黑色灯笼泡泡袖主身；
      * inner_cap   (u<0.25, v<0.30): 袖口内部封底圆锥；
      * cuff_trim   (u>0.62, v>0.85): 反折袖口内沿；
      * cuff_body   (u>=0.25, v<0.30): 蓝白金纹翻边袖口外壳；
    - puff_stripe & inner_cap 保留原 UpperArm 肘部过渡，彻底清零 Forearm，
      剩余权重按肘至腕轴向投影 t ∈ [t_start, t_end] 线性过渡 Forearm_driven -> Driven_ulna（t > 0.78 保留原 Hand）；
    - cuff_body / cuff_trim 保持原 §6.3 腕部曲线并把 t≈0.645 处 0.0002 微量 Forearm 残渣归并至 Forearm_driven；
    - 接缝环逐点复用同坐标 cuff 侧最终权重，硬保编译态 coincident_diff_w == 0 且全袖体 max(w_Forearm) == 0.0。
    """
    frames = {}
    for _, side_u in SIDES:
        base = f"{P}{side_u}_"
        origin = off_world[base + "Forearm"][:3, 3]
        axis = off_world[base + "Hand"][:3, 3] - origin
        frames[side_u] = (base, origin, axis, float(np.dot(axis, axis)))

    def panel_a(uv: np.ndarray) -> str:
        u, v = float(uv[0]), float(uv[1])
        if u < 0.25 and v < 0.30:
            return "inner_cap"
        if v < 0.30:
            return "cuff_body"
        if u > 0.62 and v > 0.85:
            return "cuff_trim"
        return "puff_stripe"

    def key4(p: np.ndarray) -> tuple[float, float, float]:
        return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))

    def strip_tiny_fa(ws: list[tuple[str, float]], base: str) -> list[tuple[str, float]]:
        wd = dict(ws)
        fa_bn = base + "Forearm"
        w_fa = wd.pop(fa_bn, 0.0)
        if w_fa > 1e-8:
            wd[base + "Forearm_driven"] = wd.get(base + "Forearm_driven", 0.0) + w_fa
            return reduced_weights_list(wd)
        return list(ws)

    # Pass 1: 收集 cuff_body / cuff_trim 所有顶点位置对应的标准无 Forearm 权重，并用 3D 距离 (< 5e-4") 精准匹配左右接缝环
    cuff_w_acc: dict[tuple[float, float, float], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    cuff_pos_by_key: dict[tuple[float, float, float], np.ndarray] = {}
    for mat, corners in records:
        if not mat.startswith("body_a"):
            continue
        for p, _, uv, ws in corners:
            tag = panel_a(uv)
            if tag in ("cuff_body", "cuff_trim"):
                k = key4(p)
                side_u = "L" if float(p[0]) >= 0.0 else "R"
                base = frames[side_u][0]
                cuff_pos_by_key.setdefault(k, p.copy())
                for bn, w in strip_tiny_fa(ws, base):
                    cuff_w_acc[k][bn] += w

    cuff_keys = sorted(cuff_w_acc.keys())
    cuff_w_by_key = {k: reduced_weights_list(cuff_w_acc[k]) for k in cuff_keys}
    cuff_pts_arr = np.array([cuff_pos_by_key[k] for k in cuff_keys], dtype=np.float64)
    cuff_w_list = [cuff_w_by_key[k] for k in cuff_keys]

    def match_cuff_seam_weight(p: np.ndarray) -> list[tuple[str, float]] | None:
        k = key4(p)
        if k in cuff_w_by_key:
            return list(cuff_w_by_key[k])
        dists = np.linalg.norm(cuff_pts_arr - p[None, :], axis=1)
        idx_min = int(np.argmin(dists))
        if float(dists[idx_min]) < 5e-4:
            return list(cuff_w_list[idx_min])
        return None

    seam_puff_trim: set[tuple[float, float, float]] = set()
    seam_cuff_cap: set[tuple[float, float, float]] = set()
    for mat, corners in records:
        if not mat.startswith("body_a"):
            continue
        for p, _, uv, _ in corners:
            tag = panel_a(uv)
            if tag == "puff_stripe" and match_cuff_seam_weight(p) is not None:
                seam_puff_trim.add(key4(p))
            elif tag == "inner_cap" and match_cuff_seam_weight(p) is not None:
                seam_cuff_cap.add(key4(p))
    assert len(seam_puff_trim) == 32, f"Expected 32 Alf puff_stripe/cuff_trim seam verts (16x2), got {len(seam_puff_trim)}"
    assert len(seam_cuff_cap) == 48, f"Expected 48 Alf cuff_body/inner_cap seam verts (24x2), got {len(seam_cuff_cap)}"

    # Pass 2: 对 puff_stripe & inner_cap 执行水密清零 Forearm + 均匀 FD -> DU 过渡，接缝点逐点同权
    modified = []
    counts = Counter()
    max_non_skin_fa = 0.0
    span_t = max(1e-6, t_end - t_start)

    for mat, corners in records:
        if mat == "skin":
            modified.append((mat, corners))
            continue
        if not mat.startswith("body_a"):
            # body_b01 / body_b01_sided：同步断言零 Forearm（如有微量残渣一并归并 FD）
            nc_b = []
            for p, n, uv, ws in corners:
                side_u = "L" if float(p[0]) >= 0.0 else "R"
                ws_clean = strip_tiny_fa(ws, frames[side_u][0])
                for bn, w in ws_clean:
                    if bn.endswith("_Forearm"):
                        max_non_skin_fa = max(max_non_skin_fa, w)
                nc_b.append((p, n, uv, ws_clean))
            modified.append((mat, nc_b))
            continue

        nc = []
        for p, n, uv, ws in corners:
            side_u = "L" if float(p[0]) >= 0.0 else "R"
            base, origin, axis, ax_l2 = frames[side_u]
            tag = panel_a(uv)
            k = key4(p)
            if tag in ("puff_stripe", "inner_cap"):
                matched_w = match_cuff_seam_weight(p)
                if matched_w is not None:
                    ws_new = matched_w
                    counts[f"{side_u}_{tag}_seam_matched"] += 1
                else:
                    t = float(np.dot(p - origin, axis) / (ax_l2 + 1e-12))
                    wd = dict(ws)
                    ua = wd.get(base + "UpperArm", 0.0)
                    rem = max(0.0, 1.0 - ua)
                    if rem <= 1e-6:
                        ws_new = [(base + "UpperArm", 1.0)]
                    else:
                        a_du = float(np.clip((t - t_start) / span_t, 0.0, 1.0))
                        ha_v = wd.get(base + "Hand", 0.0) if t > 0.78 else 0.0
                        rem_fd_du = max(0.0, rem - ha_v)
                        ws_new = reduced_weights_list({
                            base + "UpperArm": ua,
                            base + "Forearm_driven": rem_fd_du * (1.0 - a_du),
                            base + "Driven_ulna": rem_fd_du * a_du,
                            base + "Hand": ha_v,
                        })
                    counts[f"{side_u}_{tag}_reweighted"] += 1
            else:
                ws_new = list(cuff_w_by_key[k])
                counts[f"{side_u}_{tag}_preserved"] += 1

            for bn, w in ws_new:
                if bn.endswith("_Forearm"):
                    max_non_skin_fa = max(max_non_skin_fa, w)
            nc.append((p, n, uv, ws_new))
        modified.append((mat, nc))

    assert max_non_skin_fa < 1e-4, f"§7.4 gate failed: non-skin sleeve max_w_Forearm={max_non_skin_fa:.6f}"
    rep = {
        "mode": "watertight_7_4_linear_zero_forearm",
        "t_range": [t_start, t_end],
        "seam_puff_trim_verts": len(seam_puff_trim),
        "seam_cuff_cap_verts": len(seam_cuff_cap),
        "added_lining_tris": 0,
        "max_non_skin_forearm_w": round(max_non_skin_fa, 6),
        "corner_counts": dict(counts),
    }
    print(f"  [§7.4 Watertight Puff Sleeve Fix] {rep}")
    return modified, rep


def extend_skin_shoulder_domes_to_245(
    out_pos: np.ndarray,
    tris_xformed: list,
    vert_part: list[str],
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
):
    """定位左右上臂裸皮 (uarm_skin) 靠近肩端的唯一内侧开放环，平滑渐缩延展 3 环封闭穹顶至 |X| = 2.45\"。"""
    ec = Counter()
    edge_dir = {}
    coord_pos, coord_nrm_acc, coord_uv = {}, defaultdict(lambda: np.zeros(3, dtype=np.float64)), {}
    for mname, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) in tris_xformed:
        if mname != "skin" or vert_part[v0] != "uarm_skin":
            continue
        ks = []
        for vi, ni, ui in ((v0, n0, u0), (v1, n1, u1), (v2, n2, u2)):
            p = out_pos[vi]
            k = (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))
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
    assert open_edges, "No shoulder open edges found on Alf 1P upperarm skin!"

    im_skin = np.array(Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Skin01_A_D.png").convert("RGB"))
    ih, iw = im_skin.shape[:2]

    pos_list = list(out_pos)
    links_list = list(skin_weights)
    tris_list = list(tris_xformed)
    dome_stats = {}

    for _, side_u in SIDES:
        s_sign = 1.0 if side_u == "L" else -1.0
        p_ua_off = off_world[f"{P}{side_u}_UpperArm"][:3, 3]
        side_open = [e for e in open_edges if coord_pos[e[0]][0] * s_sign > 0.0]
        assert side_open, f"No open edges on {side_u}"

        dir_next = {}
        for e in side_open:
            ka, kb = edge_dir[e]
            dir_next[ka] = kb

        loops = []
        vis = set()
        for sk in sorted(dir_next.keys()):
            if sk in vis:
                continue
            lp = [sk]
            vis.add(sk)
            cur = sk
            while cur in dir_next and dir_next[cur] not in vis:
                cur = dir_next[cur]
                vis.add(cur)
                lp.append(cur)
            if cur in dir_next and dir_next[cur] == sk and len(lp) >= 8:
                loops.append(lp)
        assert loops, f"No valid closed shoulder loop found on {side_u}!"
        # 取最靠近 UpperArm（即内侧肩头）的开放环，不碰插入袖口内的外环
        loop = min(loops, key=lambda lp: float(np.linalg.norm(np.mean([coord_pos[k] for k in lp], axis=0) - p_ua_off)))

        n_v = len(loop)
        ring0_pts = [coord_pos[k] for k in loop]
        ring0_nrms = [norm_vec(coord_nrm_acc[k]) for k in loop]
        ring0_uvs = [coord_uv[k] for k in loop]
        c0 = np.mean(ring0_pts, axis=0)

        best_uv = ring0_uvs[0]
        best_score = -1e9
        for uvc in ring0_uvs:
            px = int(np.clip(float(uvc[0] % 1.0) * iw, 0, iw - 1))
            py = int(np.clip((1.0 - float(uvc[1] % 1.0)) * ih, 0, ih - 1))
            r, g, b_c = im_skin[py, px].astype(np.float64)
            score = r + g + b_c - abs(r - g) * 0.5
            if score > best_score:
                best_score = score
                best_uv = uvc.copy()
        uv_anchor = best_uv

        p_fa_off = off_world[f"{P}{side_u}_Forearm"][:3, 3]
        # 顺着上臂轴向上向内 (Forearm -> UpperArm) 自然衔接三角肌圆肩，再用三次贝塞尔圆弧平滑收口至 |X| = 2.45"
        u_up = norm_vec(p_ua_off - p_fa_off)
        p_tip = np.array([s_sign * 2.45, float(c0[1]) + 0.55, float(c0[2]) - 0.10], dtype=np.float64)
        # 控制点：P0=c0, P1 沿原上臂切向自然拱起圆肩, P2 过渡到锁骨向内, P3=p_tip
        span = float(np.linalg.norm(p_tip - c0))
        B0 = c0.copy()
        B1 = c0 + u_up * min(1.85, span * 0.42)
        B2 = np.array([s_sign * (0.35 * abs(float(c0[0])) + 0.65 * 2.45), float(c0[1]) + 0.48, float(B1[2]) - 0.15], dtype=np.float64)
        B3 = p_tip.copy()

        def _bezier(t: float) -> tuple[np.ndarray, np.ndarray]:
            u = 1.0 - t
            pt = (u**3) * B0 + 3 * (u**2) * t * B1 + 3 * u * (t**2) * B2 + (t**3) * B3
            tan = 3 * (u**2) * (B1 - B0) + 6 * u * t * (B2 - B1) + 3 * (t**2) * (B3 - B2)
            return pt, norm_vec(tan)

        # 5 环顺滑圆肩过渡（t=0.0, 0.22, 0.48, 0.74, 0.92）+ 封闭顶点（t=1.0）
        t_stages = (
            (0.00, 1.00, 1.00),
            (0.22, 0.94, 0.25),
            (0.48, 0.78, 0.55),
            (0.74, 0.52, 0.80),
            (0.92, 0.24, 0.95),
        )
        inward_dir = norm_vec(B3 - B2)
        rings_vi = []
        rings_nrm = []
        for s_idx, (t_b, sc, t_n) in enumerate(t_stages):
            c_s, tan_s = _bezier(t_b)
            # 构造从初始上臂轴 u_up 到当前曲线切向 tan_s 的平滑旋转，让每一环圆截面垂直于圆肩曲线！
            R_sec = b3p.rot_between_vectors(u_up, tan_s) if s_idx > 0 else np.eye(3, dtype=np.float64)
            rv, rn = [], []
            for p0, n0 in zip(ring0_pts, ring0_nrms):
                if s_idx == 0:
                    pt, nrm = p0.copy(), n0.copy()
                else:
                    off = (R_sec @ (p0 - c0)) * sc
                    pt = c_s + off
                    n_rot = norm_vec(R_sec @ n0)
                    nrm = norm_vec((1.0 - 0.45 * t_n) * n_rot + (0.45 * t_n) * tan_s)
                rv.append(len(pos_list))
                rn.append(nrm)
                pos_list.append(pt)
                links_list.append([(f"{P}{side_u}_UpperArm", 1.0)])
            rings_vi.append(rv)
            rings_nrm.append(rn)

        tip_vi = len(pos_list)
        tip_nrm = inward_dir.copy()
        pos_list.append(p_tip)
        links_list.append([(f"{P}{side_u}_UpperArm", 1.0)])

        dome_tris = []
        for r_idx in range(len(rings_vi) - 1):
            vA, vB = rings_vi[r_idx], rings_vi[r_idx + 1]
            nA, nB = rings_nrm[r_idx], rings_nrm[r_idx + 1]
            for i in range(n_v):
                j = (i + 1) % n_v
                dome_tris.append(("skin", (vA[j], vA[i], vB[i]), (nA[j], nA[i], nB[i]), (uv_anchor.copy(), uv_anchor.copy(), uv_anchor.copy())))
                dome_tris.append(("skin", (vA[j], vB[i], vB[j]), (nA[j], nB[i], nB[j]), (uv_anchor.copy(), uv_anchor.copy(), uv_anchor.copy())))
        vL, nL = rings_vi[-1], rings_nrm[-1]
        for i in range(n_v):
            j = (i + 1) % n_v
            dome_tris.append(("skin", (vL[j], vL[i], tip_vi), (nL[j], nL[i], tip_nrm.copy()), (uv_anchor.copy(), uv_anchor.copy(), uv_anchor.copy())))

        tris_list = dome_tris + tris_list
        dome_stats[side_u] = {
            "ring_verts": n_v,
            "c0": [round(float(x), 3) for x in c0],
            "p_tip": [round(float(x), 3) for x in p_tip],
            "added_tris": len(dome_tris),
        }

    return np.array(pos_list, dtype=np.float64), tris_list, links_list, dome_stats


def build_1p_materials(game_dir: Path, used_mats: set[str]) -> dict:
    """在 game_dir/materials/models/weapons/arms/alf_zoey/ 下写出 1P VMT，100% 零冗余指向 3P 无损 VTF！"""
    mat1_dir = game_dir / "materials" / cfg.MAT_ROOT_1P
    if mat1_dir.exists():
        shutil.rmtree(mat1_dir)
    mat1_dir.mkdir(parents=True, exist_ok=True)

    r3 = cfg.MAT_ROOT_3P
    lw_skin = f"{r3}/lightwarp_skin"
    em_skin = cfg.SKIN_EMISSIVE_FLOOR
    em_tint = cfg.PBR_EMISSION_TINT

    all_vmts = {
        "skin": bmat.vmt_vlg(
            f"{r3}/skin_d", lw_skin, nocull=0, phongboost=0.05, phongexponent=6,
            phongtint="[1.00 0.92 0.88]", rimlightboost=0.12, emissive_strength=em_skin,
        ),
        "body_a": bmat.vmt_pbr(
            f"{r3}/body_a_d", f"{r3}/body_a_n", f"{r3}/body_a_mrao",
            nocull=0, alphatest=False, emissiontint=em_tint,
        ),
        "body_a_sided": bmat.vmt_pbr(
            f"{r3}/body_a_d", f"{r3}/body_a_n", f"{r3}/body_a_mrao",
            nocull=1, alphatest=False, emissiontint=em_tint,
        ),
        "body_b01": bmat.vmt_pbr(
            f"{r3}/body_b_d", f"{r3}/body_b_n", f"{r3}/body_b_mrao",
            nocull=0, alphatest=True, alphatestref=0.35, emissiontint=em_tint,
        ),
        "body_b01_sided": bmat.vmt_pbr(
            f"{r3}/body_b_d", f"{r3}/body_b_n", f"{r3}/body_b_mrao",
            nocull=1, alphatest=True, alphatestref=0.35, emissiontint=em_tint,
        ),
    }

    written = {}
    for stem in sorted(used_mats):
        assert stem in all_vmts, f"Missing 1P VMT template for {stem}"
        (mat1_dir / f"{stem}.vmt").write_text(all_vmts[stem], encoding="utf-8")
        written[stem] = True

    # 硬门禁：0 个 1P VTF、0 缺失 3P VTF、全部携带 $nodecal 1
    vtf_in_1p = list(mat1_dir.glob("*.vtf"))
    assert len(vtf_in_1p) == 0, f"1P material dir must have 0 VTFs (zero-duplicate rule), found: {vtf_in_1p}"
    ref_3p_vtfs = set()
    for vmt_p in sorted(mat1_dir.glob("*.vmt")):
        txt = vmt_p.read_text(encoding="utf-8")
        assert '"$nodecal"' in txt.lower(), f"Missing $nodecal in 1P {vmt_p.name}"
        for m in bmat.TEX_REF_RE.finditer(txt):
            ref = m.group(1).replace("\\", "/").strip("/").lower()
            if ref in bmat.BUILTIN_TEXTURES:
                continue
            vtf_p = game_dir / "materials" / (ref + ".vtf")
            assert vtf_p.is_file(), f"1P VMT {vmt_p.name} references missing 3P VTF: {vtf_p}"
            ref_3p_vtfs.add(ref)

    rep = {
        "mat_1p_dir": str(mat1_dir),
        "vmt_count": len(written),
        "vmts": sorted(written.keys()),
        "1p_vtf_count": 0,
        "reused_3p_vtfs": sorted(ref_3p_vtfs),
    }
    print(f"  [1P Materials PASS] {len(written)} VMTs, 0 duplicate VTFs, reusing {len(ref_3p_vtfs)} lossless 3P VTFs.")
    return rep


def main() -> None:
    print("=== [P5 1P Arms Native-59-Bone] Step 1: Loading Official 59-Bone Z-up Pose & Alf Arm Geometry ===")
    off_nodes, off_world, _, off_meta = rpk.load_official_59_arms_zup()
    mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"]))
    mdl_off.read()
    assert len(off_nodes) == cfg.EXPECTED_1P_BASE_BONES == 59

    # 同步公共 59 骨 bonemerge 列表到 source/shared/
    bm_qci_dst = cfg.SHARED_DIR / "arms_bonemerge_59.qci"
    shutil.copy2(cfg.DEV_SHARED_QC_TEMPLATES / "arms_bonemerge_59.qci", bm_qci_dst)

    meta = json.loads((cfg.ORIG_SRC_DIR / "alf_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "alf_data.npz")
    arm_mesh = load_alf_1p_meshes(meta, npz)
    pos, bi, bw, jlist = arm_mesh["pos"], arm_mesh["bi"], arm_mesh["bw"], arm_mesh["jlist"]
    vert_part, bpos, src_tips = arm_mesh["vert_part"], arm_mesh["bpos"], arm_mesh["src_tips"]
    n_verts = len(pos)

    maps, fitted_targets, profiles, palm_rbfs, src_pts = fit_proportions_and_align(bpos, src_tips, off_world)

    reshape_weights: list[dict[str, float]] = [{} for _ in range(n_verts)]
    base_weights: list[dict[str, float]] = [{} for _ in range(n_verts)]

    src_fa_axes = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        p_el, p_ha = src_pts[b + "Forearm"], src_pts[b + "Hand"]
        src_fa_axes[side_u] = (p_el, p_ha - p_el, float(np.dot(p_ha - p_el, p_ha - p_el)))

    for vi in range(n_verts):
        side_u = "L" if float(pos[vi, 0]) >= 0.0 else "R"
        b = f"{P}{side_u}_"
        ptag = vert_part[vi]
        p_el, ax_fa, ax_len2 = src_fa_axes[side_u]
        t_fa_src = float(np.dot(pos[vi] - p_el, ax_fa) / (ax_len2 + 1e-12))

        if ptag == "uarm_skin":
            reshape_weights[vi] = {b + "UpperArm": 1.0}
            base_weights[vi] = {b + "UpperArm": 1.0}
            continue

        wdict = defaultdict(float)
        for k in range(bw.shape[1]):
            w = float(bw[vi, k])
            b_idx = int(bi[vi, k])
            if w <= 1e-6 or b_idx < 0:
                continue
            bn_src = jlist[b_idx]
            dst = ALF_ARM_TO_VB.get(bn_src)
            if ptag == "sleeve":
                # 灯笼泡泡袖与袖口花饰严格排除在 Hand/Finger/TPS 混合区之外，只用 UpperArm & Forearm！
                if dst not in (b + "UpperArm", b + "Forearm"):
                    dst = b + ("UpperArm" if t_fa_src < 0.0 else "Forearm")
            else:
                if dst is None or dst not in maps:
                    dst = b + ("UpperArm" if t_fa_src < 0.0 else ("Forearm" if t_fa_src < 0.98 else "Hand"))
            wdict[dst] += w

        red = reduced_weights_dict(wdict) or {b + ("UpperArm" if t_fa_src < 0.0 else ("Forearm" if ptag == "sleeve" else "Hand")): 1.0}
        base_weights[vi] = dict(red)

        if ptag == "sleeve":
            reshape_weights[vi] = dict(red)
        elif 0.45 <= t_fa_src < 1.04 and all(not k.startswith(b + "Finger") for k in red):
            if t_fa_src <= 0.96:
                reshape_weights[vi] = {b + "Forearm": 1.0}
            else:
                aw = smoothstep01((t_fa_src - 0.96) / 0.08)
                bl = defaultdict(float)
                bl[b + "Forearm"] += (1.0 - aw)
                for bn_k, w_k in red.items():
                    bl[bn_k] += aw * w_k
                reshape_weights[vi] = reduced_weights_dict(bl)
        else:
            reshape_weights[vi] = dict(red)

    # 同部位共点变形权重先对齐，防局部开裂
    for ptag_cur in ("uarm_skin", "hand", "sleeve"):
        cb = defaultdict(list)
        for vi in range(n_verts):
            if vert_part[vi] != ptag_cur:
                continue
            k = (round(float(pos[vi, 0]), 4), round(float(pos[vi, 1]), 4), round(float(pos[vi, 2]), 4))
            cb[k].append(vi)
        for idxs in cb.values():
            if len(idxs) > 1:
                mg = defaultdict(float)
                for vi in idxs:
                    for bn, w in reshape_weights[vi].items():
                        mg[bn] += w
                uni = reduced_weights_dict(mg)
                if uni:
                    for vi in idxs:
                        reshape_weights[vi] = dict(uni)
                        base_weights[vi] = dict(uni)

    out_pos, inv_t = reshape_vertices_and_inv_t(pos, reshape_weights, maps, palm_rbfs)

    # 同步用 inv_t[vi] 变换每个三角形角点的无损 Loop 法线
    tris_xformed = []
    for mnm, (v0, v1, v2), (n0, n1, n2), uvs in arm_mesh["tris"]:
        nn = []
        for vi, ni in ((v0, n0), (v1, n1), (v2, n2)):
            nv = inv_t[vi] @ ni
            nn.append(norm_vec(nv))
        tris_xformed.append((mnm, (v0, v1, v2), (nn[0], nn[1], nn[2]), uvs))

    # Bug 2 修复：白翻边袖口与花饰前缘 (t >= 0.82) 平滑微扩，消除极限弯腕手背/掌丘蹭穿袖口内壁
    out_pos, tris_xformed, cuff_exp_stats = expand_cuff_clearance(
        out_pos, tris_xformed, vert_part, off_world, exp_y=0.13, exp_z=0.11, t_start=0.82, t_end=1.00
    )

    # 问题 3A 修复：仅对裸手执行 1 级 Hoppe-DeRose 折痕保形 Loop 曲面细分（保护指甲锐边与 UV，不细分袖子/上臂）
    out_pos, tris_xformed, vert_part, base_weights, nail_vids, subdiv_stats = subdivide_hand_loop_crease_preserving(
        pos, out_pos, tris_xformed, vert_part, base_weights, relax_factor=0.88
    )
    n_verts = len(out_pos)

    # 方案 C (M2_WOnly) 腕部防反撬连续权重：裸手与白翻边袖口在 0.15 < t < 1.12 同步走对称宽缓曲线
    # 直至 t = 1.12 自然归 Hand = 1.00，严防腕心残留 Forearm，并隔离大拇指 Finger0 零污染、0 thumbroot！
    skin_weights: list[list[tuple[str, float]]] = [[] for _ in range(n_verts)]
    for vi in range(n_verts):
        rw = base_weights[vi]
        side_u = "L" if float(out_pos[vi, 0]) >= 0.0 else "R"
        b = f"{P}{side_u}_"
        fa, fd, du, ha = b + "Forearm", b + "Forearm_driven", b + "Driven_ulna", b + "Hand"
        fa_pt, ha_pt = off_world[fa][:3, 3], off_world[ha][:3, 3]
        axis = ha_pt - fa_pt
        t = float(np.dot(out_pos[vi] - fa_pt, axis) / (np.dot(axis, axis) + 1e-12))

        w_fa_orig, w_ha_orig = rw.get(fa, 0.0), rw.get(ha, 0.0)
        w_span = w_fa_orig + rw.get(fd, 0.0) + rw.get(du, 0.0) + w_ha_orig
        w_ua = rw.get(b + "UpperArm", 0.0)
        w_f0 = sum(val for k, val in rw.items() if k.startswith(b + "Finger0"))
        has_other_fin = any(k.startswith(b + "Finger") and not k.startswith(b + "Finger0") and val > 1e-4 for k, val in rw.items())

        apply_wrist_blend = (
            w_span > 1e-4
            and 0.15 < t < 1.12
            and w_ua <= 0.35
            and (
                vert_part[vi] == "sleeve"
                or w_fa_orig > 1e-4
                or (w_ha_orig > 0.5 and not has_other_fin and w_f0 < 0.15)
            )
        )
        if apply_wrist_blend:
            rf, rd, ru, rh = forearm_wrist_blend(t)
            # 靠近大拇指根 (0.05 < w_f0 < 0.15) 时将 Driven_ulna 平滑衰减回补给 Hand，确保 0 拇指污染且零硬跳
            if vert_part[vi] == "hand" and w_fa_orig <= 1e-4 and w_f0 > 0.05:
                alpha_th = 1.0 - smoothstep01((w_f0 - 0.05) / 0.10)
                ru_new = ru * alpha_th
                rh = rh + (ru - ru_new)
                ru = ru_new
            acc = {k: val for k, val in rw.items() if k not in (fa, fd, du, ha)}
            if w_span * rf > 1e-5:
                acc[fa] = acc.get(fa, 0.0) + w_span * rf
            if w_span * rd > 1e-5:
                acc[fd] = acc.get(fd, 0.0) + w_span * rd
            if w_span * ru > 1e-5:
                acc[du] = acc.get(du, 0.0) + w_span * ru
            if w_span * rh > 1e-5:
                acc[ha] = acc.get(ha, 0.0) + w_span * rh
            skin_weights[vi] = reduced_weights_list(acc)
        elif w_fa_orig > 1e-4 and t >= 1.12 and w_ua <= 0.35:
            # 超过 t=1.12 掌根前沿若残留微小原生 Forearm（含袖口前沿或掌根边缘），统一归并至 Hand 防残余 Forearm
            acc = {k: val for k, val in rw.items() if k != fa}
            acc[ha] = acc.get(ha, 0.0) + w_fa_orig
            skin_weights[vi] = reduced_weights_list(acc)
        else:
            skin_weights[vi] = reduced_weights_list(rw)

    weight_iso_stats = smooth_hand_palm_finger_weights(
        out_pos, tris_xformed, vert_part, skin_weights, off_world, nail_vids=nail_vids
    )
    webbing_stats = fix_alf_saddle_webbing_and_thumb_cleft(
        out_pos, tris_xformed, vert_part, skin_weights, off_world,
        nail_vids=nail_vids, targets=fitted_targets, skin_mat_name="skin",
        hand_anchor_palm=0.62, hand_anchor_back=0.35, u_above_saddle=0.16, smooth_iters=6,
    )
    wrist_smooth_stats = smooth_wrist_weights_topo(
        out_pos, tris_xformed, vert_part, skin_weights, off_world, iters=2, lam=0.30
    )

    # 延展 3 环封闭肩穹顶至 |X| = 2.45"（纯 UpperArm，0 Clavicle）
    out_pos, arm_tris, skin_weights, dome_stats = extend_skin_shoulder_domes_to_245(
        out_pos, tris_xformed, vert_part, skin_weights, off_world
    )

    skin_vids = sorted({v for mn, vs, _, _ in arm_tris if mn == "skin" for v in vs})
    min_abs_x_l = float(min(out_pos[v, 0] for v in skin_vids if out_pos[v, 0] > 0))
    min_abs_x_r = float(min(-out_pos[v, 0] for v in skin_vids if out_pos[v, 0] < 0))
    print(f"  Shoulder dome reach: L min_x=+{min_abs_x_l:.3f}\", R min_|x|={min_abs_x_r:.3f}\" (gate <= 2.46\")")
    assert min_abs_x_l <= 2.46 and min_abs_x_r <= 2.46

    # 全局并查集共点权重统一（硬门禁 VVD coincident_diff_w == 0）
    n_all = len(out_pos)
    uf_par = list(range(n_all))

    def uf_find(x: int) -> int:
        while uf_par[x] != x:
            uf_par[x] = uf_par[uf_par[x]]
            x = uf_par[x]
        return x

    def uf_union(a: int, b: int) -> None:
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            uf_par[rb] = ra

    cell = 3e-4
    r4_map, g_map = defaultdict(list), defaultdict(list)
    for vi in range(n_all):
        p = out_pos[vi]
        r4_map[(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))].append(vi)
        g_map[(int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)), int(math.floor(p[2] / cell)))].append(vi)
    for idxs in r4_map.values():
        for j in idxs[1:]:
            uf_union(idxs[0], j)
    for vi in range(n_all):
        p0 = out_pos[vi]
        cx, cy, cz = int(math.floor(p0[0] / cell)), int(math.floor(p0[1] / cell)), int(math.floor(p0[2] / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for nb in g_map.get((cx + dx, cy + dy, cz + dz), ()):
                        if nb > vi and float(np.linalg.norm(out_pos[nb] - p0)) < 2.5e-4:
                            uf_union(vi, nb)
    clusters = defaultdict(list)
    for vi in range(n_all):
        clusters[uf_find(vi)].append(vi)
    for cl in clusters.values():
        if len(cl) > 1 and any(skin_weights[v] != skin_weights[cl[0]] for v in cl[1:]):
            mg = defaultdict(float)
            for v in cl:
                for bn, w in skin_weights[v]:
                    mg[bn] += w
            uni = reduced_weights_list(mg)
            for v in cl:
                skin_weights[v] = list(uni)

    # 门禁断言：0 Clavicle / 0 Spine / 0 Neck / 0 Pelvis / 0 thumbroot
    bone_v_cnt = Counter()
    used_v = {v for _, vs, _, _ in arm_tris for v in vs}
    for vi in sorted(used_v):
        for bn, w in skin_weights[vi]:
            if w > 1e-5:
                assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis")), f"Forbidden 1P bone: {bn}"
                bone_v_cnt[bn] += 1
    assert bone_v_cnt[f"{P}L_UpperArm"] >= 100 and bone_v_cnt[f"{P}R_UpperArm"] >= 100
    assert bone_v_cnt[f"{P}L_thumbroot"] == 0 and bone_v_cnt[f"{P}R_thumbroot"] == 0
    mat_counts = Counter(m for m, _, _, _ in arm_tris)
    print(f"  1P tris={len(arm_tris)} ({dict(mat_counts)}), UA=({bone_v_cnt[f'{P}L_UpperArm']},{bone_v_cnt[f'{P}R_UpperArm']}), thumbroot=0")

    # 写出 alf_arms.smd & alf_arms_idle.smd & v_arms_zoey.qc
    smd_records = [
        (
            mnm,
            [
                (out_pos[v0], n0, u0, skin_weights[v0]),
                (out_pos[v1], n1, u1, skin_weights[v1]),
                (out_pos[v2], n2, u2, skin_weights[v2]),
            ],
        )
        for mnm, (v0, v1, v2), (n0, n1, n2), (u0, u1, u2) in arm_tris
    ]
    smd_records, sleeve_74_stats = apply_watertight_puff_weights(smd_records, off_world, t_start=0.20, t_end=0.825)
    arms_smd = cfg.SHARED_DIR / "alf_arms.smd"
    idle_smd = cfg.SHARED_DIR / "alf_arms_idle.smd"
    b3p.write_mesh_smd(arms_smd, off_nodes, off_world, smd_records)
    idle_smd.write_text("\n".join(b3p.write_skeleton_smd_lines(off_nodes, off_world)) + "\n", encoding="utf-8")

    # 严格铁律：idle 序列严禁带 loop，编译 flags 必须 == 0x0！
    qc_lines = [
        '$modelname "weapons/arms/v_arms_zoey.mdl"',
        '$model "arms" "../shared/alf_arms.smd"',
        '$surfaceprop "flesh"',
        '$contents "solid"',
        '$mostlyopaque',
        f'$cdmaterials "{cfg.MAT_ROOT_1P}/"',
        "",
        '$include "../shared/arms_bonemerge_59.qci"',
        "",
        '$sequence "idle" "../shared/alf_arms_idle.smd" fps 30',
    ]
    qc_path = cfg.QC_DIR / "v_arms_zoey.qc"
    qc_path.write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

    print("\n=== [P5 1P Arms] Step 2: Building Zero-Duplicate Hybrid PBR 1P Materials & Compiling via NekoMDL 2.3.0 ===")
    mat1p_audit = build_1p_materials(cfg.GAME_REMAKE_DIR, set(mat_counts.keys()))
    cbase.compile_qc(qc_path, cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p5_nekomdl_1p.log")

    print("\n=== [P5 1P Arms] Step 3: Verifying Compiled 1P Binary (59 Native Bones + idle 0x0 + 30-Finger Centering) ===")
    p1_base = cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey"
    mdl_b = p1_base.with_suffix(".mdl").read_bytes()
    vvd_b = p1_base.with_suffix(".vvd").read_bytes()
    info = inspect_mdl_bytes(mdl_b)
    vvd_rep = verify_vvd_bytes(vvd_b, info["checksum"])
    mdl1 = MdlV49(ByteIO(mdl_b))
    mdl1.read()
    vvd1 = Vvd(ByteIO(vvd_b))
    vvd1.read()

    assert len(mdl1.bones) == 59, f"Expected 59 bones, got {len(mdl1.bones)}"
    assert mdl1.sequences[0].flags == 0, f"1P idle sequence must have flags==0x0 (no loop), got {mdl1.sequences[0].flags:#x}"

    max_bone_pos_err = 0.0
    max_bone_rot_err = 0.0
    for b_new, b_off in zip(mdl1.bones, mdl_off.bones):
        assert b_new.name == b_off.name and b_new.parent_bone_index == b_off.parent_bone_index
        max_bone_pos_err = max(max_bone_pos_err, float(np.linalg.norm(np.array(b_new.position) - np.array(b_off.position))))
        R1 = b3p.euler_to_mat(*b_new.rotation)
        R2 = b3p.euler_to_mat(*b_off.rotation)
        ang_err = math.degrees(math.acos(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0)))
        max_bone_rot_err = max(max_bone_rot_err, ang_err)
    print(
        f"  Native 59-bone fidelity vs official Z-up ref: max_pos_err={max_bone_pos_err:.2e}\", "
        f"max_rot_err={max_bone_rot_err:.5f} deg, idle_flags=0x{mdl1.sequences[0].flags:x}"
    )
    assert max_bone_pos_err < 1e-4 and max_bone_rot_err < 1e-3

    vd1 = vvd1.lod_data[0]
    b_cnt_vvd = Counter()
    for i in range(len(vd1["vertex"])):
        for k in range(3):
            if vd1["weight"][i, k] > 1e-5:
                bn = mdl1.bones[int(vd1["bone_id"][i, k])].name
                assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis")), f"Forbidden VVD bone: {bn}"
                b_cnt_vvd[bn] += 1
    assert b_cnt_vvd[f"{P}L_thumbroot"] == 0 and b_cnt_vvd[f"{P}R_thumbroot"] == 0
    assert vvd_rep["coincident_vertices_with_different_weights"] == 0

    # 虎口 F0-F1..4 跨指污染 == 0 硬门禁 + 非皮肤袖体 VVD Forearm == 0 硬门禁 + §6.4 腕切片审计 + 30 指节 VVD 居中度审计
    bname_by_id = [b.name for b in mdl1.bones]
    thumb_cross_vvd = 0
    for vi in range(len(vd1["vertex"])):
        p_v = vd1["vertex"][vi]
        su = "L" if float(p_v[0]) >= 0.0 else "R"
        has0 = has14 = False
        for k in range(3):
            w_k = float(vd1["weight"][vi, k])
            if w_k > 1e-4:
                bn_k = bname_by_id[int(vd1["bone_id"][vi, k])]
                if bn_k.startswith(f"{P}{su}_Finger0"):
                    has0 = True
                elif bn_k.startswith(f"{P}{su}_Finger"):
                    has14 = True
        if has0 and has14:
            thumb_cross_vvd += 1
    assert thumb_cross_vvd == 0, f"1P VVD thumb cleft F0-F1..4 cross-contamination detected: {thumb_cross_vvd} vertices!"
    print("  1P Thumb cleft F0-F1..4 zero cross-contamination audit PASS: 0 vertices")

    # 按 MDL mesh 材质范围核验编译态非皮肤袖体 max(w_Forearm) < 1e-4（§7.4 硬门禁）& §6.4 左右腕 VVD 切片
    mat_names_mdl = [m.name.lower() for m in mdl1.materials]
    vvd_mat_tags = ["unknown"] * len(vd1["vertex"])
    for bp in mdl1.body_parts:
        for mdl_m in bp.models:
            base_v = int(mdl_m.vertex_offset)
            for ms in mdl_m.meshes:
                m_tag = mat_names_mdl[int(ms.material_index)]
                st_v = base_v + int(ms.vertex_index_start)
                en_v = st_v + int(ms.vertex_count)
                for vi in range(st_v, min(en_v, len(vvd_mat_tags))):
                    vvd_mat_tags[vi] = m_tag

    sleeve_vvd_max_fa = 0.0
    for vi in range(len(vd1["vertex"])):
        if vvd_mat_tags[vi] == "skin":
            continue
        for k in range(3):
            w_k = float(vd1["weight"][vi, k])
            if w_k > 1e-6 and bname_by_id[int(vd1["bone_id"][vi, k])].endswith("_Forearm"):
                sleeve_vvd_max_fa = max(sleeve_vvd_max_fa, w_k)
    assert sleeve_vvd_max_fa < 1e-4, f"Compiled VVD sleeve max Forearm weight {sleeve_vvd_max_fa:.6f} >= 1e-4!"
    print(f"  §7.4 Compiled VVD non-skin sleeve max(w_Forearm) = {sleeve_vvd_max_fa:.6f} (< 1e-4 PASS)")

    wrist_slice_audit = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        fa_pt = off_world[b + "Forearm"][:3, 3]
        ha_pt = off_world[b + "Hand"][:3, 3]
        u_ax = norm_vec(ha_pt - fa_pt)
        side_rep = {}
        for x_tgt in (9.20, 10.42, 11.00):
            for grp_name, pred in (("all", lambda mt: True), ("skin", lambda mt: mt == "skin"), ("sleeve", lambda mt: mt != "skin")):
                acc = {"FA": 0.0, "FD": 0.0, "DU": 0.0, "HA": 0.0}
                cnt = 0
                for vi in range(len(vd1["vertex"])):
                    p_v = np.array(vd1["vertex"][vi], dtype=np.float64)
                    if (side_u == "L" and p_v[0] <= 0.0) or (side_u == "R" and p_v[0] >= 0.0):
                        continue
                    if not pred(vvd_mat_tags[vi]):
                        continue
                    x_ax = float(np.dot(p_v - fa_pt, u_ax))
                    if abs(x_ax - x_tgt) <= 0.30:
                        cnt += 1
                        for k in range(3):
                            w_k = float(vd1["weight"][vi, k])
                            if w_k > 1e-6:
                                bn_k = bname_by_id[int(vd1["bone_id"][vi, k])]
                                if bn_k == b + "Forearm": acc["FA"] += w_k
                                elif bn_k == b + "Forearm_driven": acc["FD"] += w_k
                                elif bn_k == b + "Driven_ulna": acc["DU"] += w_k
                                elif bn_k == b + "Hand": acc["HA"] += w_k
                if cnt > 0:
                    side_rep[f"x{x_tgt:.2f}_{grp_name}"] = {
                        "n": cnt,
                        "FA": round(acc["FA"] / cnt, 5),
                        "FD": round(acc["FD"] / cnt, 5),
                        "DU": round(acc["DU"] / cnt, 5),
                        "HA": round(acc["HA"] / cnt, 5),
                    }
        # 补录 10.42" ±0.15" 窄窗（04 手册 §6.4 规范）
        n_acc = {"FA": 0.0, "FD": 0.0, "DU": 0.0, "HA": 0.0, "x_sum": 0.0}
        n_cnt = 0
        for vi in range(len(vd1["vertex"])):
            p_v = np.array(vd1["vertex"][vi], dtype=np.float64)
            if (side_u == "L" and p_v[0] <= 0.0) or (side_u == "R" and p_v[0] >= 0.0):
                continue
            x_ax = float(np.dot(p_v - fa_pt, u_ax))
            if abs(x_ax - 10.42) <= 0.15:
                n_cnt += 1
                n_acc["x_sum"] += x_ax
                for k in range(3):
                    w_k = float(vd1["weight"][vi, k])
                    if w_k > 1e-6:
                        bn_k = bname_by_id[int(vd1["bone_id"][vi, k])]
                        if bn_k == b + "Forearm": n_acc["FA"] += w_k
                        elif bn_k == b + "Forearm_driven": n_acc["FD"] += w_k
                        elif bn_k == b + "Driven_ulna": n_acc["DU"] += w_k
                        elif bn_k == b + "Hand": n_acc["HA"] += w_k
        if n_cnt > 0:
            du_m, ha_m = n_acc["DU"] / n_cnt, n_acc["HA"] / n_cnt
            side_rep["x10.42_narrow_015_all"] = {
                "n": n_cnt,
                "mean_x": round(n_acc["x_sum"] / n_cnt, 4),
                "DU": round(du_m, 5),
                "HA": round(ha_m, 5),
                "HA_over_DU_HA": round(ha_m / max(1e-9, du_m + ha_m), 5),
            }
        # 硬门禁核验 §6.4 整腕与分层切片指标（因阿芙独立白翻边袖口前缘落入 10.70~11.02 窗左半侧，同步校验 skin 与 all 分层）
        s92 = side_rep["x9.20_all"]
        s104 = side_rep["x10.42_all"]
        s110_all = side_rep["x11.00_all"]
        s110_skin = side_rep["x11.00_skin"]
        assert s92["HA"] <= 0.13, f"{side_u} x=9.20 HA={s92['HA']} > 0.13"
        assert (s104["FA"] + s104["FD"]) <= 1e-4, f"{side_u} x=10.42 FA+FD={s104['FA']+s104['FD']} > 1e-4"
        assert 0.45 <= s104["DU"] <= 0.52 and 0.48 <= s104["HA"] <= 0.55, f"{side_u} x=10.42 DU/HA out of range: {s104}"
        assert (s110_all["FA"] + s110_all["FD"]) <= 1e-4 and (s110_skin["FA"] + s110_skin["FD"]) <= 1e-4
        assert 0.15 <= s110_skin["DU"] <= 0.22 and 0.15 <= s110_all["DU"] <= 0.23, f"{side_u} x=11.00 out of range: skin={s110_skin}, all={s110_all}"
        wrist_slice_audit[side_u] = side_rep
    print(f"  §6.4 Left/Right wrist VVD slice audit PASS: L@10.42={wrist_slice_audit['L']['x10.42_all']}, R@10.42={wrist_slice_audit['R']['x10.42_all']}")

    max_finger_ecc_z = 0.0
    finger_ecc_detail = {}
    for _, side_u in SIDES:
        for d_i in range(5):
            for seg in range(3):
                fn = key_finger(side_u, d_i, seg)
                bid = bname_by_id.index(fn)
                M_inv = np.linalg.inv(off_world[fn])
                lpts = []
                for vi in range(len(vd1["vertex"])):
                    for k in range(3):
                        if int(vd1["bone_id"][vi, k]) == bid and float(vd1["weight"][vi, k]) >= 0.45:
                            p_v = np.array(vd1["vertex"][vi], dtype=np.float64)
                            lpts.append((M_inv[:3, :3] @ p_v) + M_inv[:3, 3])
                            break
                if lpts:
                    mz = abs(float(np.mean([lp[2] for lp in lpts])))
                    finger_ecc_detail[fn] = round(mz, 4)
                    max_finger_ecc_z = max(max_finger_ecc_z, mz)
                    lim = 0.20 if (d_i == 0 and seg == 0) else 0.15
                    assert mz <= lim, f"1P finger {fn} lateral eccentricity too large: |mean_z|={mz:.3f}\" (>{lim}\")"
    print(f"  30-Finger VVD centering audit PASS: max |mean_z| = {max_finger_ecc_z:.4f}\"")

    rep = {
        "scheme": "native_59bone_alf_puff_sleeves_and_hands",
        "bones": len(mdl1.bones),
        "idle_flags": f"0x{mdl1.sequences[0].flags:x}",
        "native_bone_max_pos_err": round(max_bone_pos_err, 6),
        "native_bone_max_rot_err_deg": round(max_bone_rot_err, 6),
        "tris": len(arm_tris),
        "material_tris": dict(mat_counts),
        "cdmaterials": [p.replace("\\", "/") for p in mdl1.materials_paths],
        "vvd_vertices": vvd_rep["vertices"],
        "vvd_coincident_diff_w": vvd_rep["coincident_vertices_with_different_weights"],
        "max_finger_ecc_z": round(max_finger_ecc_z, 4),
        "finger_ecc_detail": finger_ecc_detail,
        "shoulder_min_abs_x": {"L": round(min_abs_x_l, 3), "R": round(min_abs_x_r, 3)},
        "L_UpperArm_vvd_verts": b_cnt_vvd[f"{P}L_UpperArm"],
        "R_UpperArm_vvd_verts": b_cnt_vvd[f"{P}R_UpperArm"],
        "thumbroot_vvd_verts": 0,
        "clavicle_spine_vvd_verts": 0,
        "profiles": profiles,
        "dome_stats": dome_stats,
        "cuff_exp_stats": cuff_exp_stats,
        "subdiv_stats": subdiv_stats,
        "weight_iso_stats": weight_iso_stats,
        "webbing_stats": webbing_stats,
        "sleeve_74_stats": sleeve_74_stats,
        "sleeve_vvd_max_forearm": round(sleeve_vvd_max_fa, 6),
        "thumb_cross_vvd": thumb_cross_vvd,
        "wrist_slice_audit": wrist_slice_audit,
        "wrist_smooth_stats": wrist_smooth_stats,
        "materials_1p": mat1p_audit,
    }
    del mdl1, vvd1, mdl_off
    (cfg.QA_DIR / "p5_1p_verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "arms_1p_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_REMAKE_DIR / "models" / "weapons", snap / "models" / "weapons")
    shutil.copytree(cfg.GAME_REMAKE_DIR / "materials" / cfg.MAT_ROOT_1P, snap / "materials" / cfg.MAT_ROOT_1P)
    shutil.copy2(arms_smd, snap / "alf_arms.smd")
    shutil.copy2(qc_path, snap / "v_arms_zoey.qc")
    print(f"=== [P5 1P Arms] ALL PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
