# -*- coding: utf-8 -*-
"""
P5 第一人称 1P 手模构建（完整和风大广袖 + 6 根串联飘动物理骨 + 标准 Z-up 原生 59 骨 · v_arms_zoey.mdl）：
1. 标准 Z-up 59 骨底座：调用 rig_pose_kit.load_official_59_arms_zup()（v_arms_mechanic_new.mdl），
   前 59 骨严格恒等（max_pos_err < 1e-5"、max_rot_err < 1e-3°、idle flags == 0x0），
   QC $bonemerge 严格仅引用纯净 59 骨 arms_bonemerge_59.qci（严禁将 6 根物理骨写入 $bonemerge）；
2. 完整保留原皮和风大广袖 + 飘动物理骨（6 骨：xy0_1p_sleeve_{l,r}_{0..2}，总 65 骨 proctype={0:59, 5:6}）：
   - 保留完整 Cloth_Sleeve[21] 外层 + Cloth_Sleevein[22] 内衬 + Prop_Sleevein[39] 袖尾半透明轻纱 + Prop_Sleeve[38] 上臂轻纱；
   - 保留 Prop_Skin[35] 上臂肩段 + 完整前臂/手掌/五指 + Prop_Nail[36] 全部 10 片粉色美甲 + 上臂红绳小花；
   - 6 根袖摆串联物理骨挂于 ValveBiped.Bip01_{L,R}_Forearm 下，按外层/内衬/尾纱联合质心严格局部 +Z 对齐
     （min(Z·dir) == 1.00000000，锁长 flags == 0x0031，无 pitch_constraint），经 8 轮拓扑平滑同步权重，
     并通过 60/20 FPS CJiggleBones 动力学仿真（收紧限角 14°->18°->24° 柔顺飘逸不甩屏遮准星）；
3. 04 手册铁律二/三：36 关节 4x4 仿射 + 30 指节逐节对齐官方正交基 + 解剖指蹼前移 + 远端四指 2D TPS
   （近腕笔直护盾）+ 宽幅 MCP 隔离平滑 + 4 环圆肩穹顶延展至 |X|=2.45"（纯 UpperArm，0 禁用骨）；
4. 零冗余 1P 材质（1p_vtf_count == 0）+ NekoMDL 2.3.0 编译 + 全量二进制门禁 + rollback/arms_1p_v0/。
"""
from __future__ import annotations

import json
import math
import re
import shutil
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import p1_build_materials as bm
import p2_compile_base as cbase

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import fix_jiggle_z_and_params as fjz  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import inspect_mdl_bytes  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

P = "ValveBiped.Bip01_"
SIDES = (("左", "L"), ("右", "R"))
FINGER_PMX = (
    ("親指０", "親指１", "親指２", "親指先"),
    ("人指１", "人指２", "人指３", "人指先"),
    ("中指１", "中指２", "中指３", "中指先"),
    ("薬指１", "薬指２", "薬指３", "薬指先"),
    ("小指１", "小指２", "小指３", "小指先"),
)
SLEEVE_1P_JIGGLE_BONES: tuple[str, ...] = tuple(
    f"xy0_1p_sleeve_{s}_{i}" for s in ("l", "r") for i in range(3)
)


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


def forearm_wrist_blend(t: float) -> tuple[float, float, float, float]:
    """官方 C1 前臂旋前连续权重曲线（Forearm / Forearm_driven / Driven_ulna / Hand）。"""
    t = float(t)
    if t <= 0.15:
        return 1.0, 0.0, 0.0, 0.0
    if t >= 1.10:
        return 0.0, 0.0, 0.0, 1.0
    w_fa = max(0.0, 1.0 - smoothstep01((t - 0.15) / 0.50)) * 0.85
    w_fd = math.sin(max(0.0, min(1.0, (t - 0.12) / 0.78)) * math.pi) * 0.52
    if t < 0.18:
        w_du = 0.0
    elif t <= 0.74:
        w_du = smoothstep01((t - 0.18) / 0.56) * 0.82
    elif t <= 1.00:
        w_du = 0.82 - smoothstep01((t - 0.74) / 0.26) * 0.42
    else:
        w_du = 0.40 * (1.0 - smoothstep01((t - 1.00) / 0.10))
    if t <= 0.70:
        w_hand = 0.0
    elif t <= 1.00:
        w_hand = smoothstep01((t - 0.70) / 0.30) * 0.62
    else:
        w_hand = 0.62 + smoothstep01((t - 1.00) / 0.10) * 0.38
    tot = w_fa + w_fd + w_du + w_hand
    if tot <= 1e-8:
        return 1.0, 0.0, 0.0, 0.0
    return w_fa / tot, w_fd / tot, w_du / tot, w_hand / tot


def _rkey(p: np.ndarray) -> tuple[float, float, float]:
    return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))


def build_pmx_arm_bone_to_vb() -> dict[str, str]:
    m: dict[str, str] = {}
    for side_jp, side_u in SIDES:
        b = f"{P}{side_u}_"
        for k in ("腕", "腕捩", "腕捩1", "腕捩2", "腕捩3", "FrontArm", "BackArm", "SideArm"):
            m[f"{side_jp}{k}"] = b + "UpperArm"
        for k in ("ひじ", "手捩", "手捩1", "手捩2", "手捩3", "FrontForeArm", "BackForeArm", "Sleeve_00"):
            m[f"{side_jp}{k}"] = b + "Forearm"
        m[f"{side_jp}手首"] = b + "Hand"
        for d_i, (s0, s1, s2, _) in enumerate(FINGER_PMX):
            m[f"{side_jp}{s0}"] = key_finger(side_u, d_i, 0)
            m[f"{side_jp}{s1}"] = key_finger(side_u, d_i, 1)
            m[f"{side_jp}{s2}"] = key_finger(side_u, d_i, 2)
    return m


# ---------------------------------------------------------------------------
# 1. 提取完整原皮手臂与完整和风大广袖（含外层/内衬/半透明尾纱/10美甲/上臂饰）
# ---------------------------------------------------------------------------
def load_orig_xiaoyu_1p_full_sleeve_meshes(meta: dict, npz) -> dict:
    sc = float(cfg.MODEL_SCALE_3P)
    pos_all = npz["pos_s1"].astype(np.float64)
    nrm_all = npz["nrm_s1"].astype(np.float64)
    uv_all = npz["uv_gl"].astype(np.float64)
    bi_all = npz["bi"].astype(np.int32)
    bw_all = npz["bw"].astype(np.float64)
    tris_all = npz["tris"].astype(np.int32)
    tmi_all = npz["tri_mat_idx"].astype(np.int32)
    pmx_bones = meta["bones"]

    arm_kw = ("腕", "ひじ", "手", "指", "Arm", "ForeArm", "Sleeve")
    arm_bone_ids = {b["index"] for b in pmx_bones if any(k in b["name_jp"] for k in arm_kw) and "肩" not in b["name_jp"]}
    w_arm = np.zeros(len(pos_all), dtype=np.float64)
    for k in range(4):
        m = np.isin(bi_all[:, k], list(arm_bone_ids)) & (bw_all[:, k] > 1e-5)
        w_arm += np.where(m, bw_all[:, k], 0.0)

    def _split_components(mt: np.ndarray) -> list[np.ndarray]:
        adj = defaultdict(set)
        for ti, (a, b, c) in enumerate(mt):
            for ov in (int(a), int(b), int(c)):
                adj[_rkey(pos_all[ov])].add(ti)
        vis = np.zeros(len(mt), dtype=bool)
        comps = []
        for ti in range(len(mt)):
            if vis[ti]:
                continue
            comp = []
            st = [ti]
            vis[ti] = True
            while st:
                cur = st.pop()
                comp.append(cur)
                for ov in mt[cur]:
                    for nt in adj[_rkey(pos_all[int(ov)])]:
                        if not vis[nt]:
                            vis[nt] = True
                            st.append(nt)
            comps.append(mt[comp])
        return comps

    # 1) Prop_Skin[35] 上臂肩段与前臂/手掌/五指整管（阈值按 MODEL_SCALE_3P 缩放）
    mt35 = tris_all[tmi_all == 35]
    upper_skin_raw: list[tuple[str, tuple[int, int, int]]] = []
    forearm_skin_raw: list[tuple[str, tuple[int, int, int]]] = []
    for _, side_u in SIDES:
        sgn = 1.0 if side_u == "L" else -1.0
        kv_up = (pos_all[:, 0] * sgn >= 4.5 * sc) & (pos_all[:, 0] * sgn < 9.0 * sc) & (pos_all[:, 2] > 47.0 * sc)
        sub_up = mt35[np.all(kv_up[mt35], axis=1)]
        assert len(sub_up) >= 120, f"Unexpected {side_u} upper skin tris: {len(sub_up)}"
        for a, b, c in sub_up:
            upper_skin_raw.append(("xy0_body_skin", (int(a), int(b), int(c))))

        kv_fa = (pos_all[:, 0] * sgn > 10.0 * sc)
        sub_fa = mt35[np.all(kv_fa[mt35], axis=1)]
        assert len(sub_fa) >= 1800, f"Unexpected {side_u} forearm/hand skin tris: {len(sub_fa)}"
        for a, b, c in sub_fa:
            forearm_skin_raw.append(("xy0_body_skin", (int(a), int(b), int(c))))

    # 2) Prop_Nail[36] 全部 10 片独立粉色美甲（10 连通块，100% 绑定末节指骨）
    mt36 = tris_all[tmi_all == 36]
    nail_comps = _split_components(mt36)
    assert len(nail_comps) == 10, f"Expected 10 nail components, got {len(nail_comps)}"
    nail_raw: list[tuple[str, tuple[int, int, int]]] = []
    nail_bone_by_orig_v: dict[int, str] = {}
    pmx_to_vb = build_pmx_arm_bone_to_vb()
    for comp in nail_comps:
        bc = Counter()
        for v in np.unique(comp):
            kmax = int(np.argmax(bw_all[v]))
            jp = pmx_bones[int(bi_all[v, kmax])]["name_jp"]
            vb = pmx_to_vb.get(jp)
            if vb:
                bc[vb] += 1
        dom_vb = bc.most_common(1)[0][0]
        assert "_Finger" in dom_vb and dom_vb.endswith("2"), f"Nail must bind distal phalanx, got {dom_vb}"
        for v in np.unique(comp):
            nail_bone_by_orig_v[int(v)] = dom_vb
        for a, b, c in comp:
            nail_raw.append(("xy0_nail", (int(a), int(b), int(c))))

    # 3) 上臂饰品 Cloth_Flower[18] + Cloth_Rope[19]
    orn_raw: list[tuple[str, tuple[int, int, int]]] = []
    for mi in (18, 19):
        for comp in _split_components(tris_all[tmi_all == mi]):
            vs = np.unique(comp)
            if float(w_arm[vs].mean()) > 0.50:
                for a, b, c in comp:
                    orn_raw.append(("xy0_cloth", (int(a), int(b), int(c))))

    # 4) 完整原貌大广袖外层 Cloth_Sleeve[21] + 内衬 Cloth_Sleevein[22]（完全保留原始优雅大袖造型！）
    sleeve_opaque_raw: list[tuple[str, tuple[int, int, int]]] = []
    for mi in (21, 22):
        for a, b, c in tris_all[tmi_all == mi]:
            sleeve_opaque_raw.append(("xy0_cloth", (int(a), int(b), int(c))))

    # 5) 半透明轻纱（严格排在最末尾由内到外：上臂褶边 Prop_Sleeve[38] -> 完整袖尾纱 Prop_Sleevein[39]）
    upper_frill_raw: list[tuple[str, tuple[int, int, int]]] = [
        ("xy0_translucent", (int(a), int(b), int(c))) for a, b, c in tris_all[tmi_all == 38]
    ]
    sleeve_tail_trans_raw: list[tuple[str, tuple[int, int, int]]] = [
        ("xy0_translucent", (int(a), int(b), int(c))) for a, b, c in tris_all[tmi_all == 39]
    ]

    pos_list, nrm_list, uv_list = [], [], []
    bi_list, bw_list = [], []
    vert_part: list[str] = []
    vert_nail_bone: dict[int, str] = {}
    tris_out: list[tuple[str, tuple[int, int, int]]] = []

    def append_part(raw_list, ptag: str, nail_map: dict[int, str] | None = None):
        v_map: dict[int, int] = {}
        for mnm, (a, b, c) in raw_list:
            lt = []
            for ov in (a, b, c):
                if ov not in v_map:
                    lvi = len(pos_list)
                    v_map[ov] = lvi
                    pos_list.append(pos_all[ov].copy())
                    nrm_list.append(nrm_all[ov].copy())
                    uv_list.append(uv_all[ov].copy())
                    bi_list.append(bi_all[ov].copy())
                    bw_list.append(bw_all[ov].copy())
                    vert_part.append(ptag)
                    if nail_map and ov in nail_map:
                        vert_nail_bone[lvi] = nail_map[ov]
                lt.append(v_map[ov])
            tris_out.append((mnm, (lt[0], lt[1], lt[2])))

    append_part(upper_skin_raw, "upper_skin")
    append_part(forearm_skin_raw, "forearm_skin")
    append_part(nail_raw, "nails", nail_map=nail_bone_by_orig_v)
    append_part(orn_raw, "upper_orn")
    append_part(sleeve_opaque_raw, "sleeve")
    append_part(upper_frill_raw, "upper_frill")
    append_part(sleeve_tail_trans_raw, "sleeve_tail_trans")

    mc = Counter(m for m, _ in tris_out)
    print(
        f"  Loaded Orig Xiaoyu 1P Full-Sleeve source (scale={sc:.4f}x): "
        f"verts={len(pos_list)}, tris={len(tris_out)} (mats={dict(mc)})"
    )
    return {
        "pos": np.array(pos_list, dtype=np.float64),
        "nrm": np.array(nrm_list, dtype=np.float64),
        "uv": np.array(uv_list, dtype=np.float64),
        "bi": np.array(bi_list, dtype=np.int32),
        "bw": np.array(bw_list, dtype=np.float64),
        "tris": tris_out,
        "vert_part": vert_part,
        "vert_nail_bone": vert_nail_bone,
    }


# ---------------------------------------------------------------------------
# 2. 36 关节 4x4 仿射对齐 + 逐节指骨对齐 + 指蹼前移 + 远端四指 2D 掌平面 TPS
# ---------------------------------------------------------------------------
def fit_proportions_and_align(
    pmx_bones_by_jp: dict[str, dict],
    off_world: dict[str, np.ndarray],
):
    src_pts: dict[str, np.ndarray] = {}
    src_tips: dict[tuple[str, int], np.ndarray] = {}
    stk_pts: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}
    targets: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}

    for side_jp, side_u in SIDES:
        b = f"{P}{side_u}_"
        src_pts[b + "UpperArm"] = np.array(pmx_bones_by_jp[f"{side_jp}腕"]["pos_s1"], dtype=np.float64)
        src_pts[b + "Forearm"] = np.array(pmx_bones_by_jp[f"{side_jp}ひじ"]["pos_s1"], dtype=np.float64)
        src_pts[b + "Hand"] = np.array(pmx_bones_by_jp[f"{side_jp}手首"]["pos_s1"], dtype=np.float64)
        for d_i, (s0, s1, s2, stip) in enumerate(FINGER_PMX):
            src_pts[key_finger(side_u, d_i, 0)] = np.array(pmx_bones_by_jp[f"{side_jp}{s0}"]["pos_s1"], dtype=np.float64)
            src_pts[key_finger(side_u, d_i, 1)] = np.array(pmx_bones_by_jp[f"{side_jp}{s1}"]["pos_s1"], dtype=np.float64)
            src_pts[key_finger(side_u, d_i, 2)] = np.array(pmx_bones_by_jp[f"{side_jp}{s2}"]["pos_s1"], dtype=np.float64)
            src_tips[(side_u, d_i)] = np.array(pmx_bones_by_jp[f"{side_jp}{stip}"]["pos_s1"], dtype=np.float64)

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
            "pmx_width": round(across(src_pts), 4),
            "palm_width_ratio": round(target_w / across(stk_pts), 4),
        }

    base_targets = {k: v.copy() for k, v in targets.items()}

    webbing_applied = {}
    for _, side_u in SIDES:
        ratio = float(profiles[side_u]["view_scale"])
        ws_list = []
        for digit in range(5):
            k0 = key_finger(side_u, digit, 0)
            k1 = key_finger(side_u, digit, 1)
            if digit == 0:
                w_shift = 0.0
            else:
                len_stk = float(np.linalg.norm(targets[k1] - targets[k0]))
                len_pmx_s = float(np.linalg.norm(src_pts[k1] - src_pts[k0])) * ratio
                w_shift = float(np.clip((len_stk - len_pmx_s) * 0.65, 0.0, 0.26))
                if w_shift > 1e-4:
                    u_seg0 = norm_vec(targets[k1] - targets[k0])
                    targets[k0] = targets[k0] + w_shift * u_seg0
            ws_list.append(round(w_shift, 3))
        webbing_applied[side_u] = ws_list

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
                lat_scale = float(np.linalg.norm(base_targets[b + "Finger1"] - base_targets[b + "Finger4"])) / float(
                    np.linalg.norm(old[b + "Finger1"] - old[b + "Finger4"])
                )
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
                axes[fname] = (
                    (old[key_finger(side_u, digit, seg + 1)] - old[fname])
                    if seg < 2
                    else (src_tips[(side_u, digit)] - old[fname])
                )
        for name, ax in axes.items():
            u = norm_vec(ax)
            c_sc = ratio * (1.16 if "_Finger4" in name else (1.06 if "_Finger" in name else 1.0))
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

    print(f"  fit_proportions_and_align PASS: max_anchor_residual={max_res:.2e}\", webbing={webbing_applied}, profiles={profiles}")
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


def reshape_mesh_and_normals(
    pos: np.ndarray,
    nrm: np.ndarray,
    reshape_weights: list[dict[str, float]],
    maps: dict[str, np.ndarray],
    palm_rbfs: dict,
    allow_palm_rbf: list[bool],
) -> tuple[np.ndarray, np.ndarray]:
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
            if allow_palm_rbf[i] and bn.endswith("_Hand"):
                side_u = "L" if "_L_" in bn else "R"
                d_p, J_p = eval_palm_rbf_and_jac(pos[i], palm_rbfs[side_u])
                rbf_disp[i] += w * d_p
                linear[i] += w * J_p

    out_pos = np.einsum("ijk,ik->ij", base_lin, pos) + offset + rbf_disp
    inv_t = np.stack(
        (
            np.cross(linear[:, :, 1], linear[:, :, 2]),
            np.cross(linear[:, :, 2], linear[:, :, 0]),
            np.cross(linear[:, :, 0], linear[:, :, 1]),
        ),
        axis=2,
    )
    out_nrm = np.einsum("ijk,ik->ij", inv_t, nrm)
    lns = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    out_nrm = np.where(lns > 1e-10, out_nrm / np.maximum(lns, 1e-10), np.array([0.0, 0.0, 1.0]))
    return out_pos, out_nrm


def reorient_full_sleeve_to_gravity_down(
    out_pos: np.ndarray,
    out_nrm: np.ndarray,
    off_world: dict[str, np.ndarray],
    vert_part: list[str],
    tris: list[tuple[str, tuple[int, int, int]]],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    保留 100% 原皮完整大广袖 + 内衬 + 半透明尾纱全部网格与华丽振袖垂摆轮廓，
    在 1P Z-up 空间将原本沿 A-Pose 侧前方向伸出(导致持枪时翻到枪顶盖住手枪)的振袖垂袋：
      1) 在肘部 t_fa in [0.05, 0.35] 平滑绕前臂轴 +X 旋垂至真实多武器持枪重力向下方向 (+Y_loc)；
      2) 将超出手腕盖住整只手掌的轴向过伸 (t_fa up to 1.85) 温和收齐至腕前缘 (t_fa <= 0.94)，
         完整露出纤细手腕、手掌与 10 片粉色美甲，同时保留宽大饱满的 9"~11" 振袖垂袋与半透明轻纱尾摆！
      3) 外层/内衬/尾纱采用同一连续保序变换，并分开重算面积加权平滑法线（0 撕裂、0 黑面）。
    """
    pos_new = out_pos.copy()
    nrm_new = out_nrm.copy()
    sl_vids = [vi for vi, pt in enumerate(vert_part) if pt in ("sleeve", "sleeve_tail_trans")]
    stats = {}

    for _, side_u in SIDES:
        sgn_z = -1.0 if side_u == "L" else +1.0  # L 原垂向偏 -Z，R 原垂向偏 +Z
        M_fa = off_world[f"{P}{side_u}_Forearm"]
        M_fa_inv = np.linalg.inv(M_fa)
        p_fa = M_fa[:3, 3]
        p_ha = off_world[f"{P}{side_u}_Hand"][:3, 3]
        fa_len = float(np.linalg.norm(p_ha - p_fa))

        # 目标绕 +X_loc 旋垂角：将原 (y≈+0.10, z≈∓0.61) 旋向真实持枪重力向下 (y≈+0.92, z≈∓0.35)
        # 实测 L 需绕 +X_loc 转 +58°，R 对称绕 +X_loc 转 -58°
        roll_rad = math.radians(+58.0 if side_u == "L" else -58.0)

        max_rad_out = 0.0
        max_t_out = 0.0
        for vi in sl_vids:
            if (out_pos[vi, 0] >= 0.0) != (side_u == "L"):
                continue
            lp = (M_fa_inv[:3, :3] @ out_pos[vi]) + M_fa_inv[:3, 3]
            t_fa = float(lp[0]) / max(fa_len, 1e-8)
            if t_fa <= 0.06:
                continue  # 严格保护上臂袖管与肘部 14-环零位移衔接！

            # 1) 轴向温和收齐腕前缘：t_fa > 0.14 丝滑单调压缩至 <= 0.94（绝不越过手腕盖住手掌与枪！）
            if t_fa <= 0.14:
                t_new = t_fa
            else:
                t_new = 0.14 + 0.80 * math.tanh((t_fa - 0.14) / 0.85)

            # 2) 绕前臂轴 +X_loc 平滑旋垂，使宽大振袖垂袋对准持枪时的真实重力下方 (+Y_loc)
            alpha_rot = smoothstep01((t_fa - 0.06) / 0.28)
            ang = roll_rad * alpha_rot
            ca, sa = math.cos(ang), math.sin(ang)
            y0, z0 = float(lp[1]), float(lp[2])
            y1 = ca * y0 - sa * z0
            z1 = sa * y0 + ca * z0

            # 3) 温和归整超大 23" 垂长至优雅宽大 1P 振袖垂深 (~9.5"~11"，保持宽大振袖与轻纱尾摆廓形但不拖地遮屏)
            rad = math.hypot(y1, z1)
            r_keep = 2.00  # 贴臂袖管半径 2.0" 以内 100% 原始尺寸不动
            if rad > r_keep:
                ex = rad - r_keep
                # 保留丰满宽大垂摆（外径可达 ~10.5"，远比紧身袖宽大华丽，同时远小于 23" 巨袋防穿枪）
                rad_comp = r_keep + 8.8 * math.tanh(ex / 15.0)
                alpha_r = smoothstep01((t_fa - 0.10) / 0.22)
                rad_new = (1.0 - alpha_r) * rad + alpha_r * rad_comp
                sc_r = rad_new / rad
                y1 *= sc_r
                z1 *= sc_r
                rad = rad_new

            lp_new = np.array([t_new * fa_len, y1, z1], dtype=np.float64)
            pos_new[vi] = (M_fa[:3, :3] @ lp_new) + M_fa[:3, 3]
            max_rad_out = max(max_rad_out, rad)
            max_t_out = max(max_t_out, t_new)

        stats[side_u] = {"max_rad_1p_in": round(max_rad_out, 3), "max_t_fa": round(max_t_out, 3)}

    # 按部件分开重算面积加权平滑法线（保护未动上臂段法线与内外壁折边清晰度）
    for ptag_cur in ("sleeve", "sleeve_tail_trans"):
        acc = defaultdict(lambda: np.zeros(3, dtype=np.float64))
        for _, (v0, v1, v2) in tris:
            if vert_part[v0] == ptag_cur:
                fn = np.cross(pos_new[v1] - pos_new[v0], pos_new[v2] - pos_new[v0])
                for v in (v0, v1, v2):
                    acc[_rkey(pos_new[v])] += fn
        for vi in sl_vids:
            if vert_part[vi] == ptag_cur:
                nv = acc.get(_rkey(pos_new[vi]))
                if nv is not None and float(np.linalg.norm(nv)) > 1e-10:
                    nrm_new[vi] = nv / float(np.linalg.norm(nv))

    print(f"  [Full-Sleeve Gravity Reorient PASS] {stats}")
    return pos_new, nrm_new, stats


# ---------------------------------------------------------------------------
# 3. 构建 6 根 1P 完整大广袖串联物理骨 (+Z 无损对齐 + 8 轮平滑权重 + 60/20 FPS 仿真)
# ---------------------------------------------------------------------------
def build_1p_sleeve_jiggle_rig(
    off_nodes: list[tuple[int, str, int]],
    off_world: dict[str, np.ndarray],
    out_pos: np.ndarray,
    bi: np.ndarray,
    bw: np.ndarray,
    pmx_bones: list[dict],
    vert_part: list[str],
    tris: list[tuple[str, tuple[int, int, int]]],
    skin_weights: list[list[tuple[str, float]]],
) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray], dict[str, tuple[float, float, float, float, float]], dict]:
    """
    在官方 59 骨后追加 6 根袖摆串联物理骨 (xy0_1p_sleeve_{l,r}_{0,1,2})，挂在 L/R_Forearm 下：
    - 仅作用于前臂垂落大广袖袋（外层 + 内衬 + 半透明尾纱），上臂紧袖与前臂上沿贴臂带保持贴臂不穿皮；
    - 严格调用 fix_jiggle_z_and_params.compute_jiggle_z_aligned_rot() 实现 min(Z·dir) == 1.00000000；
    - 执行 8 轮拓扑平滑同步外层/内衬/尾纱权重；
    - 调用 sim_chain_verify() 通过 60/20 FPS 动力学硬仿真！
    """
    sl_re = re.compile(r"^[左右]Sleeve_(\d+)_(\d+)$")
    nm_to_id_59 = {nm: idx for idx, nm, _ in off_nodes}

    # 解析每个袖子顶点(sleeve + sleeve_tail_trans)在原 PMX 中的平均垂向行 r_avg 与圆周垂度标志
    sleeve_vids = [vi for vi, pt in enumerate(vert_part) if pt in ("sleeve", "sleeve_tail_trans")]
    v_meta: dict[int, tuple[str, float, float, float]] = {}  # vi -> (side_u, r_avg, radial_1p, t_fa_1p)

    for vi in sleeve_vids:
        side_u = "L" if float(out_pos[vi, 0]) >= 0.0 else "R"
        fa_pt = off_world[f"{P}{side_u}_Forearm"][:3, 3]
        ha_pt = off_world[f"{P}{side_u}_Hand"][:3, 3]
        ax = ha_pt - fa_pt
        len_ax = float(np.linalg.norm(ax))
        u_ax = ax / max(len_ax, 1e-8)
        dv = out_pos[vi] - fa_pt
        t_fa = float(np.dot(dv, u_ax)) / max(len_ax, 1e-8)
        proj = fa_pt + float(np.clip(t_fa, 0.0, 1.0)) * ax
        rad = float(np.linalg.norm(out_pos[vi] - proj))

        r_sum = w_sl = 0.0
        for k in range(4):
            w = float(bw[vi, k])
            b_idx = int(bi[vi, k])
            if w <= 1e-5 or b_idx < 0:
                continue
            jp = pmx_bones[b_idx]["name_jp"]
            m = sl_re.match(jp)
            if m:
                r_sum += w * float(int(m.group(1)))
                w_sl += w
        r_avg = (r_sum / w_sl) if w_sl > 0.10 else -1.0
        v_meta[vi] = (side_u, r_avg, rad, t_fa)

    # 第一步：按 1P 空间真实垂袋分组质心定位 6 根物理骨原点，并为每顶点分配平滑初始物理权重
    nodes_65 = list(off_nodes)
    world_65 = {k: v.copy() for k, v in off_world.items()}
    raw_origins: dict[str, np.ndarray] = {}
    pts_for_jiggle: dict[str, list[tuple[np.ndarray, float]]] = defaultdict(list)

    for _, side_u in SIDES:
        sl = side_u.lower()
        fa_nm = f"{P}{side_u}_Forearm"
        fa_id = nm_to_id_59[fa_nm]
        b0, b1, b2 = f"xy0_1p_sleeve_{sl}_0", f"xy0_1p_sleeve_{sl}_1", f"xy0_1p_sleeve_{sl}_2"

        # 计算 3 节骨点原点：r in [0..2] (悬垂根), [3..5] (中袋), [6..8] (下袋)
        def _centroid(r_lo: float, r_hi: float, min_rad: float) -> np.ndarray:
            ps = [
                out_pos[vi] for vi in sleeve_vids
                if v_meta[vi][0] == side_u and r_lo <= v_meta[vi][1] <= r_hi and v_meta[vi][2] >= min_rad
            ]
            if not ps:
                ps = [out_pos[vi] for vi in sleeve_vids if v_meta[vi][0] == side_u and r_lo <= v_meta[vi][1] <= r_hi]
            assert ps, f"Empty sleeve jiggle region {side_u} r=[{r_lo},{r_hi}]"
            return np.mean(ps, axis=0)

        p0 = _centroid(0.0, 2.2, 2.0)
        p1 = _centroid(3.2, 5.5, 3.0)
        p2 = _centroid(6.2, 8.2, 4.2)
        raw_origins[b0], raw_origins[b1], raw_origins[b2] = p0, p1, p2

        # 分配每顶点平滑初始权重：紧贴上臂/前臂上沿留在 UpperArm/Forearm，下垂袋平滑过渡 Forearm -> b0 -> b1 -> b2
        for vi in sleeve_vids:
            s_u, r_avg, rad, t_fa = v_meta[vi]
            if s_u != side_u:
                continue
            if r_avg < 0.0 or t_fa < 0.02:
                continue  # 保持原有 UpperArm <-> Forearm 过渡
            # 径向启用门控：距前臂轴 <= 2.3" 贴臂上沿保持刚性跟随前臂不穿肉，2.3" -> 4.2" 丝滑过渡至物理垂袋
            rad_gate = smoothstep01((rad - 2.30) / 1.90)
            if vert_part[vi] == "sleeve_tail_trans":
                rad_gate = max(rad_gate, smoothstep01((rad - 1.90) / 1.50))
            if rad_gate <= 1e-4:
                continue

            # 按行号 r_avg in [0..9] 分段平滑映射到 Forearm -> b0 -> b1 -> b2
            acc = defaultdict(float)
            if r_avg <= 2.0:
                u = smoothstep01(r_avg / 2.0)
                w_phys = u * rad_gate
                acc[fa_nm] += 1.0 - w_phys
                acc[b0] += w_phys
            elif r_avg <= 5.0:
                u = smoothstep01((r_avg - 2.0) / 3.0)
                acc[fa_nm] += 1.0 - rad_gate
                acc[b0] += rad_gate * (1.0 - u)
                acc[b1] += rad_gate * u
            elif r_avg <= 8.0:
                u = smoothstep01((r_avg - 5.0) / 3.0)
                acc[fa_nm] += 1.0 - rad_gate
                acc[b1] += rad_gate * (1.0 - u)
                acc[b2] += rad_gate * u
            else:
                acc[fa_nm] += 1.0 - rad_gate
                acc[b2] += rad_gate

            skin_weights[vi] = reduced_weights_list(acc)

    # 第二步：对 sleeve + sleeve_tail_trans 合并焊接拓扑做 8 轮 Laplacian 权重平滑（同步外层/内衬/尾纱，0 撕裂！）
    sl_set = set(sleeve_vids)
    # 锁住肘部以前的上臂袖管 (t_fa <= 0.0) 不被下游物理权重倒灌
    sl_locked = {vi for vi in sleeve_vids if v_meta[vi][3] <= 0.0}
    adj_by_key = defaultdict(set)
    vids_by_key = defaultdict(list)
    for vi in sleeve_vids:
        vids_by_key[_rkey(out_pos[vi])].append(vi)
    for _, (v0, v1, v2) in tris:
        if v0 in sl_set and v1 in sl_set and v2 in sl_set:
            ks = [_rkey(out_pos[v]) for v in (v0, v1, v2)]
            for i in range(3):
                ka, kb = ks[i], ks[(i + 1) % 3]
                if ka != kb:
                    adj_by_key[ka].add(kb)
                    adj_by_key[kb].add(ka)

    for _ in range(8):
        nxt_by_key = {}
        for k, vis in vids_by_key.items():
            if any(v in sl_locked for v in vis):
                continue
            nbs = adj_by_key.get(k)
            if not nbs:
                continue
            acc = defaultdict(float)
            # 先取当前聚类均值
            c_w = defaultdict(float)
            for v in vis:
                for bn, w in skin_weights[v]:
                    c_w[bn] += w / len(vis)
            for bn, w in c_w.items():
                acc[bn] += 0.60 * w
            sc_nb = 0.40 / len(nbs)
            for nk in nbs:
                nvis = vids_by_key[nk]
                for v in nvis:
                    for bn, w in skin_weights[v]:
                        acc[bn] += (sc_nb / len(nvis)) * w
            nxt_by_key[k] = reduced_weights_list(acc)
        for k, wl in nxt_by_key.items():
            for v in vids_by_key[k]:
                skin_weights[v] = list(wl)

    # 统计平滑后各物理骨真实加权顶点（供叶骨质心 +Z 对齐与等效长度计算）
    for vi in sleeve_vids:
        for bn, w in skin_weights[vi]:
            if bn in SLEEVE_1P_JIGGLE_BONES and w > 0.05:
                pts_for_jiggle[bn].append((out_pos[vi], w))

    # 第三步：严格局部 +Z 对齐并构建 65 骨世界阵与 1P 物理骨参数
    specs: dict[str, tuple[float, float, float, float, float]] = {}
    min_dot = 1.0
    for _, side_u in SIDES:
        sl = side_u.lower()
        fa_nm = f"{P}{side_u}_Forearm"
        fa_id = nm_to_id_59[fa_nm]
        R_fa = off_world[fa_nm][:3, :3]
        chain = [f"xy0_1p_sleeve_{sl}_{i}" for i in range(3)]
        parent_ids = [fa_id, len(nodes_65), len(nodes_65) + 1]

        # 1P 柔和飘动且严防换弹甩屏挡准星的参数：逐节轻缓渐松，限角 14°->18°->24°
        param_tbl = [
            (1.8, 85.0, 8.5, 14.0),
            (2.2, 65.0, 7.2, 18.0),
            (2.6, 48.0, 6.0, 24.0),
        ]
        for seg_i, bn in enumerate(chain):
            orig = raw_origins[bn]
            if seg_i < 2:
                child_orig = raw_origins[chain[seg_i + 1]]
                R_new, seg_len = fjz.compute_jiggle_z_aligned_rot(R_fa, orig, child_origin=child_orig)
                tgt_dir = norm_vec(child_orig - orig)
                L = round(max(3.60, min(9.50, seg_len)), 2)
            else:
                pw = pts_for_jiggle[bn]
                assert pw, f"1P leaf sleeve jigglebone {bn} has 0 weighted verts!"
                pts_arr = np.array([p for p, _ in pw], dtype=np.float64)
                wts_arr = np.array([w for _, w in pw], dtype=np.float64)
                R_new, seg_len = fjz.compute_jiggle_z_aligned_rot(
                    R_fa, orig, child_origin=None, weighted_vert_positions=pts_arr, vert_weights=wts_arr
                )
                cent = (pts_arr * wts_arr[:, None]).sum(axis=0) / float(wts_arr.sum())
                tgt_dir = norm_vec(cent - orig)
                L = round(max(4.00, min(10.00, seg_len * 1.15)), 2)

            dot_z = float(np.dot(R_new[:, 2], tgt_dir))
            min_dot = min(min_dot, dot_z)
            assert dot_z > 0.999999, f"1P +Z align failed on {bn}: dot={dot_z}"
            assert float(np.linalg.norm(R_new.T @ R_new - np.eye(3))) < 1e-12
            assert abs(float(np.linalg.det(R_new)) - 1.0) < 1e-12

            M_new = rpk.make_transform(R_new, orig)
            bid = len(nodes_65)
            nodes_65.append((bid, bn, parent_ids[seg_i]))
            world_65[bn] = M_new
            tm, k, c, ang = param_tbl[seg_i]
            specs[bn] = (L, tm, k, c, ang)

    # 第四步：1:1 Source 1 CJiggleBones 60/20 FPS 动力学仿真验证
    nodes_dict = {bid: (nm, par) for bid, nm, par in nodes_65}
    n2i = {nm: bid for bid, nm, _ in nodes_65}
    for sl in ("l", "r"):
        ch = [f"xy0_1p_sleeve_{sl}_{i}" for i in range(3)]
        fjz.sim_chain_verify(world_65, nodes_dict, n2i, specs, ch, f"1P 完整大广袖({sl.upper()}) 3节")

    stats = {
        "jiggle_bones": list(SLEEVE_1P_JIGGLE_BONES),
        "min_Z_dot_target": round(min_dot, 8),
        "specs": {k: {"length": v[0], "tip_mass": v[1], "stiffness": v[2], "damping": v[3], "angle": v[4]} for k, v in specs.items()},
        "sim_60fps_20fps": "PASS",
    }
    print(f"  [1P Sleeve Jiggle PASS] 6 bones +Z aligned (min_dot={min_dot:.8f}), 60/20 FPS sim PASS")
    return nodes_65, world_65, specs, stats


def build_1p_jiggle_qci(specs: dict[str, tuple[float, float, float, float, float]]) -> str:
    lines = [
        "// Tushan Xiaoyu (Orig) 1P Full-Sleeve 6 JiggleBones (strict +Z aligned, 0x0031 length-locked, NOT in $bonemerge)",
        "",
    ]
    for bn in SLEEVE_1P_JIGGLE_BONES:
        L, tm, k, c, ang = specs[bn]
        lines.extend([
            f'$jigglebone "{bn}" {{',
            "    is_flexible {",
            f"        length {L:.2f}",
            f"        tip_mass {tm:.2f}",
            f"        pitch_stiffness {k:.2f}",
            f"        pitch_damping {c:.2f}",
            f"        yaw_stiffness {k:.2f}",
            f"        yaw_damping {c:.2f}",
            "        along_stiffness 100",
            "        along_damping 0",
            f"        angle_constraint {ang:.2f}",
            "    }",
            "}",
        ])
    return "\n".join(lines) + "\n"


def inspect_compiled_1p_jiggle_flags(mdl_bytes: bytes) -> dict[str, dict]:
    numbones, boneindex = struct.unpack_from("<2i", mdl_bytes, 156)
    res: dict[str, dict] = {}
    for i in range(numbones):
        boff = boneindex + i * 216
        sznameindex, _par = struct.unpack_from("<2i", mdl_bytes, boff)
        end = mdl_bytes.index(b"\x00", boff + sznameindex)
        name = mdl_bytes[boff + sznameindex : end].decode("ascii", errors="replace")
        proctype, procindex = struct.unpack_from("<2i", mdl_bytes, boff + 164)
        if proctype == 5:
            joff = boff + procindex
            jflags = struct.unpack_from("<i", mdl_bytes, joff)[0]
            res[name] = {"flags": int(jflags), "flags_hex": f"0x{jflags:04x}"}
    return res


# ---------------------------------------------------------------------------
# 4. 标准 Z-up 空间圆肩封闭穹顶延展至 |X| = 2.45"（4 环半椭球，纯 UpperArm）
# ---------------------------------------------------------------------------
def extend_shoulder_domes_zup_to_245(
    out_pos: np.ndarray,
    out_nrm: np.ndarray,
    out_uv: np.ndarray,
    tris: list[tuple[str, tuple[int, int, int]]],
    skin_links: list[list[tuple[str, float]]],
    vert_part: list[str],
):
    ec = Counter()
    edge_dir = {}
    coord_pos, coord_nrm, coord_uv = {}, {}, {}
    upper_tris = [t for t in tris if vert_part[t[1][0]] == "upper_skin"]
    for _, (v0, v1, v2) in upper_tris:
        ks = []
        for vi in (v0, v1, v2):
            p = out_pos[vi]
            k = _rkey(p)
            ks.append(k)
            coord_pos.setdefault(k, p.copy())
            coord_nrm.setdefault(k, out_nrm[vi].copy())
            coord_uv.setdefault(k, out_uv[vi].copy())
        for i in range(3):
            ka, kb = ks[i], ks[(i + 1) % 3]
            if ka != kb:
                e = tuple(sorted((ka, kb)))
                ec[e] += 1
                edge_dir[e] = (ka, kb)

    open_edges = [e for e, c in ec.items() if c == 1]
    assert open_edges, "No open edges found on upper_skin!"

    ct_im = np.array(Image.open(cfg.ORIG_TEX_DIR / "textures" / "clothtrans_006_d.png").convert("RGB"))
    ih, iw = ct_im.shape[:2]

    pos_list = list(out_pos)
    nrm_list = list(out_nrm)
    uv_list = list(out_uv)
    links_list = list(skin_links)
    vpart_list = list(vert_part)
    first_trans_idx = next((i for i, (mn, _) in enumerate(tris) if mn == "xy0_translucent"), len(tris))
    opaque_tris = list(tris[:first_trans_idx])
    trans_tris = list(tris[first_trans_idx:])
    dome_tris_new: list[tuple[str, tuple[int, int, int]]] = []
    dome_stats = {}

    for _, side_u in SIDES:
        s_sign = 1.0 if side_u == "L" else -1.0
        side_open = [e for e in open_edges if coord_pos[e[0]][0] * s_sign > 0.0]
        dir_next = {}
        for e in side_open:
            ka, kb = edge_dir[e]
            assert ka not in dir_next, f"Branching open edge on {side_u} upper_skin"
            dir_next[ka] = kb

        loops = []
        vis = set()
        for sk in sorted(dir_next.keys()):
            if sk in vis:
                continue
            lp = [sk]
            vis.add(sk)
            cur = sk
            while dir_next[cur] not in vis:
                cur = dir_next[cur]
                vis.add(cur)
                lp.append(cur)
            assert dir_next[cur] == sk and len(lp) >= 8
            loops.append(lp)

        assert len(loops) == 2, f"Expected 2 manifold loops on {side_u} upper_skin, got {[len(l) for l in loops]}"
        loops.sort(key=lambda lp: float(np.mean([abs(coord_pos[k][0]) for k in lp])))
        shoulder_loop = loops[0]
        outer_cuff_loop = loops[1]

        n_v = len(shoulder_loop)
        ring0_pts = [coord_pos[k] for k in shoulder_loop]
        ring0_nrms = [coord_nrm[k] for k in shoulder_loop]
        ring0_uvs = [coord_uv[k] for k in shoulder_loop]
        c0 = np.mean(ring0_pts, axis=0)

        best_uv = ring0_uvs[0]
        best_score = -1e9
        for uvc in ring0_uvs:
            px = int(np.clip((float(uvc[0]) % 1.0) * iw, 0, iw - 1))
            py = int(np.clip(((1.0 - float(uvc[1])) % 1.0) * ih, 0, ih - 1))
            r, g, b_c = ct_im[py, px].astype(np.float64)
            score = r + g + b_c - abs(r - g) * 0.5
            if score > best_score:
                best_score = score
                best_uv = uvc.copy()
        uv_anchor = best_uv

        x0 = abs(float(c0[0]))
        span_x = max(0.5, x0 - 2.45)
        c_r1 = np.array([s_sign * (x0 - 0.24 * span_x), float(c0[1]) + 0.18, float(c0[2]) + 0.42], dtype=np.float64)
        c_r2 = np.array([s_sign * (x0 - 0.52 * span_x), float(c0[1]) + 0.44, float(c0[2]) + 0.48], dtype=np.float64)
        c_r3 = np.array([s_sign * (x0 - 0.78 * span_x), float(c0[1]) + 0.70, float(c0[2]) + 0.24], dtype=np.float64)
        c_r4 = np.array([s_sign * (x0 - 0.94 * span_x), float(c0[1]) + 0.88, float(c0[2]) - 0.06], dtype=np.float64)
        p_tip = np.array([s_sign * 2.45, float(c0[1]) + 0.96, float(c0[2]) - 0.22], dtype=np.float64)
        inward_dir = norm_vec(p_tip - c0)

        stage_specs = [
            (c0, 1.00, 1.00, 1.00, 0.00),
            (c_r1, 0.95, 0.96, 0.94, 0.25),
            (c_r2, 0.82, 0.86, 0.82, 0.55),
            (c_r3, 0.58, 0.66, 0.62, 0.80),
            (c_r4, 0.30, 0.42, 0.38, 0.95),
        ]
        rings_vi = []
        for s_idx, (c_s, sc, sy_m, sz_m, t_n) in enumerate(stage_specs):
            rv = []
            for p0, n0 in zip(ring0_pts, ring0_nrms):
                if s_idx == 0:
                    pt, nrm = p0.copy(), n0.copy()
                else:
                    off = (p0 - c0) * sc
                    off[1] *= sy_m
                    off[2] *= sz_m
                    pt = c_s + off
                    nrm = norm_vec((1.0 - 0.55 * t_n) * n0 + (0.55 * t_n) * inward_dir)
                rv.append(len(pos_list))
                pos_list.append(pt)
                nrm_list.append(nrm)
                uv_list.append(uv_anchor.copy())
                links_list.append([(f"{P}{side_u}_UpperArm", 1.0)])
                vpart_list.append("upper_skin")
            rings_vi.append(rv)

        tip_vi = len(pos_list)
        pos_list.append(p_tip)
        nrm_list.append(inward_dir.copy())
        uv_list.append(uv_anchor.copy())
        links_list.append([(f"{P}{side_u}_UpperArm", 1.0)])
        vpart_list.append("upper_skin")

        for r_idx in range(len(rings_vi) - 1):
            vA, vB = rings_vi[r_idx], rings_vi[r_idx + 1]
            for i in range(n_v):
                j = (i + 1) % n_v
                dome_tris_new.append(("xy0_body_skin", (vA[j], vA[i], vB[i])))
                dome_tris_new.append(("xy0_body_skin", (vA[j], vB[i], vB[j])))
        vL = rings_vi[-1]
        for i in range(n_v):
            j = (i + 1) % n_v
            dome_tris_new.append(("xy0_body_skin", (vL[j], vL[i], tip_vi)))

        dome_stats[side_u] = {
            "shoulder_ring_verts": n_v,
            "outer_cuff_ring_verts": len(outer_cuff_loop),
            "c0": [round(float(x), 3) for x in c0],
            "p_tip": [round(float(x), 3) for x in p_tip],
            "added_tris": 2 * n_v * (len(rings_vi) - 1) + n_v,
        }

    tris_list = opaque_tris + dome_tris_new + trans_tris
    out_pos_new = np.array(pos_list, dtype=np.float64)
    out_nrm_new = np.array(nrm_list, dtype=np.float64)
    out_uv_new = np.array(uv_list, dtype=np.float64)

    ec_after = Counter()
    dir_occ = defaultdict(list)
    for _, (v0, v1, v2) in (upper_tris + dome_tris_new):
        ks = [_rkey(out_pos_new[v]) for v in (v0, v1, v2)]
        for i in range(3):
            a, b = ks[i], ks[(i + 1) % 3]
            if a != b:
                e = tuple(sorted((a, b)))
                ec_after[e] += 1
                dir_occ[e].append((a, b))
    rem_open = [e for e, c in ec_after.items() if c == 1]
    inconsistent = sum(1 for occs in dir_occ.values() if len(occs) == 2 and occs[0] == occs[1])
    expected_cuff_open = dome_stats["L"]["outer_cuff_ring_verts"] + dome_stats["R"]["outer_cuff_ring_verts"]
    assert len(rem_open) == expected_cuff_open and inconsistent == 0, (
        f"Shoulder dome closure failed: rem_open={len(rem_open)} (expected {expected_cuff_open}), inconsistent={inconsistent}"
    )
    dome_stats["shoulder_open_edges_after"] = 0
    dome_stats["inconsistent_winding_edges"] = inconsistent
    return out_pos_new, out_nrm_new, out_uv_new, tris_list, links_list, dome_stats


# ---------------------------------------------------------------------------
# 5. 宽幅解剖 MCP 权重重构 + 跨指隔离平滑（保护 10 片美甲）
# ---------------------------------------------------------------------------
def smooth_hand_palm_finger_weights(
    out_pos: np.ndarray,
    tris: list[tuple[str, tuple[int, int, int]]],
    skin_weights: list[list[tuple[str, float]]],
    off_world: dict[str, np.ndarray],
    vert_part: list[str],
):
    def _finger_digit(bn: str) -> int | None:
        idx = bn.find("_Finger")
        if idx < 0:
            return None
        ch = bn[idx + 7 : idx + 8]
        return int(ch) if ch.isdigit() else None

    adj = defaultdict(set)
    hand_vs = set()
    for _, (v0, v1, v2) in tris:
        if vert_part[v0] != "forearm_skin":
            continue
        hand_vs.update((v0, v1, v2))
        adj[v0].update((v1, v2))
        adj[v1].update((v0, v2))
        adj[v2].update((v0, v1))

    mcp_ranges = {1: (-0.20, 0.78), 2: (-0.18, 0.90), 3: (-0.18, 0.88), 4: (-0.18, 0.80)}
    finger_invs, finger_lens = {}, {}
    for _, side_u in SIDES:
        for d in (1, 2, 3, 4):
            fn0, fn1 = key_finger(side_u, d, 0), key_finger(side_u, d, 1)
            finger_invs[(side_u, d)] = np.linalg.inv(off_world[fn0])
            finger_lens[(side_u, d)] = float(np.linalg.norm(off_world[fn1][:3, 3] - off_world[fn0][:3, 3]))

    mcp_rebuilt = 0
    for vi in hand_vs:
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
        wmap = dict(skin_weights[vi])
        side_u = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{side_u}_"
        has_arm = sum(w for bn, w in wmap.items() if bn in (b + "UpperArm", b + "Forearm", b + "Forearm_driven", b + "Driven_ulna"))
        has_fin = sum(w for bn, w in wmap.items() if bn.startswith(b + "Finger"))
        if has_arm < 0.02 and has_fin > 0.0 and not any(bn.endswith("2") and w >= 0.95 for bn, w in wmap.items()):
            smooth_set.add(vi)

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
    print(f"  [1P Weight Isolation] Anatomical MCP rebuilt={mcp_rebuilt} verts, isolated-smoothed={len(smooth_set)}")


def write_mesh_smd(
    path: Path,
    nodes: list[tuple[int, str, int]],
    world_mats: dict[str, np.ndarray],
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    skin_links: list[list[tuple[str, float]]],
    tris: list[tuple[str, tuple[int, int, int]]],
) -> None:
    nm_to_id = {nm: idx for idx, nm, _ in nodes}
    lines = rpk.format_skeleton_smd_lines(nodes, world_mats)
    lines.append("triangles")
    for mat_name, (v0, v1, v2) in tris:
        lines.append(mat_name)
        for vi in (v0, v1, v2):
            p = pos[vi]
            n = nrm[vi]
            t = uv[vi]
            links = skin_links[vi]
            p_bid = nm_to_id[links[0][0]]
            l_str = " ".join(f"{nm_to_id[bn]} {w:.6f}" for bn, w in links)
            lines.append(
                f"{p_bid} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{n[0]:.6f} {n[1]:.6f} {n[2]:.6f} {t[0]:.6f} {t[1]:.6f} {len(links)} {l_str}"
            )
    lines.append("end")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== [P5 1P Arms Full-Sleeve + 6 JiggleBones · Z-up Native 59+6] Step 1: Loading Baseline & Source ===")
    off_nodes, off_world, off_local_bones, off_meta = rpk.load_official_59_arms_zup()
    print(
        f"  Loaded official Z-up 59-bone baseline: {off_meta['layer']}:{off_meta['mdl_rel']} "
        f"(root_rot_deg={off_meta['root_rot_deg']}, idle_flags=0x{off_meta['idle_flags']:x})"
    )

    local_bm59 = cfg.SHARED_DIR / "arms_bonemerge_59.qci"
    if not local_bm59.is_file():
        shutil.copy2(cfg.ARMS_BONEMERGE_59_QCI_SRC, local_bm59)

    meta = json.loads((cfg.ORIG_SRC_DIR / "orig_xiaoyu_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "orig_xiaoyu_data.npz")
    pmx_bones = meta["bones"]
    pmx_by_jp = {b["name_jp"]: b for b in pmx_bones}
    pmx_to_vb = build_pmx_arm_bone_to_vb()

    arm_mesh = load_orig_xiaoyu_1p_full_sleeve_meshes(meta, npz)
    pos, nrm, uv = arm_mesh["pos"], arm_mesh["nrm"], arm_mesh["uv"]
    bi, bw = arm_mesh["bi"], arm_mesh["bw"]
    vert_part = arm_mesh["vert_part"]
    vert_nail_bone = arm_mesh["vert_nail_bone"]
    n_verts = len(pos)

    maps, fitted_targets, profiles, palm_rbfs, src_pts = fit_proportions_and_align(pmx_by_jp, off_world)

    pmx_fa_axes = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        p_el, p_ha = src_pts[b + "Forearm"], src_pts[b + "Hand"]
        pmx_fa_axes[side_u] = (p_el, p_ha - p_el, float(np.dot(p_ha - p_el, p_ha - p_el)))

    reshape_weights: list[dict[str, float]] = [{} for _ in range(n_verts)]
    base_weights: list[dict[str, float]] = [{} for _ in range(n_verts)]
    allow_palm_rbf: list[bool] = [False] * n_verts

    for vi in range(n_verts):
        side_u = "L" if float(pos[vi, 0]) >= 0.0 else "R"
        b = f"{P}{side_u}_"
        ptag = vert_part[vi]
        p_el, ax_fa, ax_len2 = pmx_fa_axes[side_u]
        t_fa_pmx = float(np.dot(pos[vi] - p_el, ax_fa) / (ax_len2 + 1e-12))

        if ptag in ("upper_skin", "upper_orn", "upper_frill"):
            reshape_weights[vi] = {b + "UpperArm": 1.0}
            base_weights[vi] = {b + "UpperArm": 1.0}
            continue

        if ptag == "nails":
            nb = vert_nail_bone[vi]
            reshape_weights[vi] = {nb: 1.0}
            base_weights[vi] = {nb: 1.0}
            continue

        if ptag in ("sleeve", "sleeve_tail_trans"):
            # 完整大广袖与尾纱：形变期严格沿 UpperArm <-> Forearm 平滑等比映射，绝不入 Hand/TPS 畸变
            if t_fa_pmx <= -0.15:
                w_dict = {b + "UpperArm": 1.0}
            elif t_fa_pmx >= 0.15:
                w_dict = {b + "Forearm": 1.0}
            else:
                alpha = smoothstep01((t_fa_pmx + 0.15) / 0.30)
                w_dict = reduced_weights_dict({b + "UpperArm": 1.0 - alpha, b + "Forearm": alpha})
            reshape_weights[vi] = dict(w_dict)
            base_weights[vi] = dict(w_dict)
            continue

        allow_palm_rbf[vi] = True
        wdict = defaultdict(float)
        for k in range(4):
            w = float(bw[vi, k])
            b_idx = int(bi[vi, k])
            if w <= 1e-6 or b_idx < 0:
                continue
            jp = pmx_bones[b_idx]["name_jp"]
            dst = pmx_to_vb.get(jp)
            if dst is None or dst not in maps:
                dst = b + ("UpperArm" if t_fa_pmx < 0.0 else ("Forearm" if t_fa_pmx < 0.98 else "Hand"))
            wdict[dst] += w

        red = reduced_weights_dict(wdict) or {b + ("Forearm" if t_fa_pmx < 0.98 else "Hand"): 1.0}
        base_weights[vi] = dict(red)

        if 0.45 <= t_fa_pmx < 1.04 and all(not k.startswith(b + "Finger") for k in red):
            if t_fa_pmx <= 0.96:
                reshape_weights[vi] = {b + "Forearm": 1.0}
            else:
                aw = smoothstep01((t_fa_pmx - 0.96) / 0.08)
                bl = defaultdict(float)
                bl[b + "Forearm"] += (1.0 - aw)
                for bn_k, w_k in red.items():
                    bl[bn_k] += aw * w_k
                reshape_weights[vi] = reduced_weights_dict(bl)
        else:
            reshape_weights[vi] = dict(red)

    for ptag_cur in ("upper_skin", "forearm_skin", "sleeve", "upper_orn", "upper_frill", "sleeve_tail_trans"):
        cb = defaultdict(list)
        for vi in range(n_verts):
            if vert_part[vi] != ptag_cur:
                continue
            cb[_rkey(pos[vi])].append(vi)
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
                        if ptag_cur != "forearm_skin":
                            base_weights[vi] = dict(uni)

    out_pos, out_nrm = reshape_mesh_and_normals(pos, nrm, reshape_weights, maps, palm_rbfs, allow_palm_rbf)

    # 将完整大广袖+内衬+尾纱平滑旋垂至持枪真实重力向下方向 (+Y_loc)，并收齐腕前缘露手美甲
    out_pos, out_nrm, reorient_stats = reorient_full_sleeve_to_gravity_down(
        out_pos, out_nrm, off_world, vert_part, arm_mesh["tris"]
    )

    # 先构建基础前臂旋前权重（sleeve 贴臂段同步旋前；随后由 build_1p_sleeve_jiggle_rig 为垂袋分配物理骨链！）
    skin_weights: list[list[tuple[str, float]]] = [[] for _ in range(n_verts)]
    for vi in range(n_verts):
        ptag = vert_part[vi]
        side_u = "L" if float(out_pos[vi, 0]) >= 0.0 else "R"
        b = f"{P}{side_u}_"
        if ptag in ("upper_skin", "upper_orn", "upper_frill"):
            skin_weights[vi] = [(b + "UpperArm", 1.0)]
            continue
        if ptag == "nails":
            skin_weights[vi] = [(vert_nail_bone[vi], 1.0)]
            continue
        rw = base_weights[vi]
        fa, fd, du, ha = b + "Forearm", b + "Forearm_driven", b + "Driven_ulna", b + "Hand"
        fa_pt, ha_pt = off_world[fa][:3, 3], off_world[ha][:3, 3]
        axis = ha_pt - fa_pt
        t = float(np.dot(out_pos[vi] - fa_pt, axis) / (np.dot(axis, axis) + 1e-12))

        if ptag in ("sleeve", "sleeve_tail_trans"):
            # 贴臂袖上沿温和随 Forearm->Driven_ulna（不锁死给 Hand 防止大袖随腕乱翻）
            skin_weights[vi] = reduced_weights_list(rw)
            continue

        w_fa_orig, w_ha_orig = rw.get(fa, 0.0), rw.get(ha, 0.0)
        w_span = w_fa_orig + w_ha_orig
        if w_span > 1e-4 and 0.15 < t < 1.10 and (w_fa_orig > 1e-4 or (w_ha_orig > 0.5 and t <= 1.02)):
            rf, rd, ru, rh = forearm_wrist_blend(t)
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
        else:
            skin_weights[vi] = reduced_weights_list(rw)

    # 追加 6 根完整大广袖飘动物理骨 (+Z 对齐 + 8 轮平滑权重 + 60/20 FPS 仿真)
    nodes_65, world_65, jiggle_specs, jiggle_stats = build_1p_sleeve_jiggle_rig(
        off_nodes, off_world, out_pos, bi, bw, pmx_bones, vert_part, arm_mesh["tris"], skin_weights
    )

    smooth_hand_palm_finger_weights(out_pos, arm_mesh["tris"], skin_weights, off_world, vert_part)

    # 圆肩封闭穹顶延展至 |X| = 2.45"（纯 UpperArm）
    out_pos, out_nrm, out_uv, arm_tris, skin_weights, dome_stats = extend_shoulder_domes_zup_to_245(
        out_pos, out_nrm, uv, arm_mesh["tris"], skin_weights, vert_part
    )

    skin_vids = sorted({v for mn, vs in arm_tris if mn == "xy0_body_skin" for v in vs})
    min_abs_x_l = float(min(out_pos[v, 0] for v in skin_vids if out_pos[v, 0] > 0))
    min_abs_x_r = float(min(-out_pos[v, 0] for v in skin_vids if out_pos[v, 0] < 0))
    print(f"  Shoulder dome reach: L min_x=+{min_abs_x_l:.3f}\", R min_|x|={min_abs_x_r:.3f}\" (gate <= 2.46\")")
    assert min_abs_x_l <= 2.46 and min_abs_x_r <= 2.46

    seen_trans = False
    for mn, _ in arm_tris:
        if mn == "xy0_translucent":
            seen_trans = True
        else:
            assert not seen_trans, "Opaque triangle appeared after xy0_translucent!"

    # 全局并查集共点权重统一（严保 coincident_diff_w == 0）
    n_all = len(out_pos)
    pos_smd_f32 = np.round(out_pos, 6).astype(np.float32)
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
    g_map = defaultdict(list)
    for arr_ref in (pos_smd_f32, out_pos):
        r4_map = defaultdict(list)
        for vi in range(n_all):
            r4_map[_rkey(arr_ref[vi])].append(vi)
        for idxs in r4_map.values():
            for j in idxs[1:]:
                uf_union(idxs[0], j)
    for vi in range(n_all):
        p = out_pos[vi]
        g_map[(int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)), int(math.floor(p[2] / cell)))].append(vi)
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
    unified_clusters = 0
    for cl in clusters.values():
        if len(cl) > 1 and any(skin_weights[v] != skin_weights[cl[0]] for v in cl[1:]):
            mg = defaultdict(float)
            for v in cl:
                for bn, w in skin_weights[v]:
                    mg[bn] += w
            uni = reduced_weights_list(mg)
            for v in cl:
                skin_weights[v] = list(uni)
            unified_clusters += 1

    # 门禁断言：0 Clavicle / 0 Spine* / 0 Neck / 0 Pelvis / 0 thumbroot
    bone_v_cnt = Counter()
    used_v = {v for _, vs in arm_tris for v in vs}
    for vi in sorted(used_v):
        for bn, w in skin_weights[vi]:
            if w > 1e-5:
                assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis")), f"Forbidden 1P bone: {bn}"
                bone_v_cnt[bn] += 1
    assert bone_v_cnt[f"{P}L_UpperArm"] >= 200 and bone_v_cnt[f"{P}R_UpperArm"] >= 200
    assert bone_v_cnt[f"{P}L_thumbroot"] == 0 and bone_v_cnt[f"{P}R_thumbroot"] == 0
    for jb in SLEEVE_1P_JIGGLE_BONES:
        assert bone_v_cnt[jb] >= 20, f"1P jigglebone {jb} has too few weighted verts: {bone_v_cnt[jb]}"
    mat_counts = Counter(m for m, _ in arm_tris)
    print(
        f"  1P Full-Sleeve tris={len(arm_tris)} ({dict(mat_counts)}), unified_clusters={unified_clusters}, "
        f"jiggle_verts={dict((k, bone_v_cnt[k]) for k in SLEEVE_1P_JIGGLE_BONES)}"
    )

    # 写出 65 骨 SMD (前 59 官骨恒等 + 6 袖摆物理骨)、idle SMD、xy0_arms_jiggle.qci 与 v_arms_zoey.qc
    arms_smd = cfg.SHARED_DIR / "xy0_arms.smd"
    idle_smd = cfg.SHARED_DIR / "xy0_arms_idle.smd"
    jiggle_qci = cfg.SHARED_DIR / "xy0_arms_jiggle.qci"
    write_mesh_smd(arms_smd, nodes_65, world_65, out_pos, out_nrm, out_uv, skin_weights, arm_tris)
    rpk.write_skeleton_smd(idle_smd, nodes_65, world_65)
    jiggle_qci.write_text(build_1p_jiggle_qci(jiggle_specs), encoding="utf-8")

    # 严格遵守 04 手册：仅前 59 骨写入 arms_bonemerge_59.qci，6 根物理骨绝不进 $bonemerge，idle 严禁带 loop！
    qc_lines = [
        f'$modelname "{cfg.ZOEY_1P_MDL_REL.removeprefix("models/")}"',
        '$model "arms" "../shared/xy0_arms.smd"',
        '$surfaceprop "flesh"',
        '$contents "solid"',
        '$mostlyopaque',
        f'$cdmaterials "{cfg.MAT_ROOT_1P}/"',
        "",
        '$include "../shared/arms_bonemerge_59.qci"',
        '$include "../shared/xy0_arms_jiggle.qci"',
        "",
        '$sequence "idle" "../shared/xy0_arms_idle.smd" fps 30',
    ]
    qc_path = cfg.QC_DIR / "v_arms_zoey.qc"
    qc_path.write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

    print("\n=== [P5 1P Arms] Step 2: Building Zero-Duplicate 1P Materials & Compiling via NekoMDL 2.3.0 ===")
    mat1p_audit = bm.build_1p_materials(cfg.GAME_REMAKE_DIR, used_mats=set(mat_counts.keys()))
    vtf_1p_cnt = len(list((cfg.GAME_REMAKE_DIR / "materials" / cfg.MAT_ROOT_1P).glob("*.vtf")))
    assert vtf_1p_cnt == 0, f"1P directory must contain 0 VTFs, got {vtf_1p_cnt}"
    cbase.compile_qc(qc_path, cfg.GAME_REMAKE_DIR, cfg.QA_SINGLE_DIR / "p5_nekomdl_1p.log")

    print("\n=== [P5 1P Arms] Step 3: Binary Verification (59 Native + 6 Jiggle 0x0031, idle=0x0, 30-Finger Centering) ===")
    p1_base = cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey"
    mdl_b = p1_base.with_suffix(".mdl").read_bytes()
    vvd_b = p1_base.with_suffix(".vvd").read_bytes()
    info = inspect_mdl_bytes(mdl_b)
    vvd_rep = verify_vvd_bytes(vvd_b, info["checksum"])
    mdl1 = MdlV49(ByteIO(mdl_b)); mdl1.read()
    vvd1 = Vvd(ByteIO(vvd_b)); vvd1.read()

    proctype_1p = dict(Counter(p for _, _, p in info["bones"]))
    assert len(mdl1.bones) == 65, f"Expected 65 bones (59 native + 6 jiggle), got {len(mdl1.bones)}"
    assert proctype_1p == {0: 59, 5: 6}, f"Unexpected 1P proctype: {proctype_1p}"
    assert len(mdl1.sequences) == 1 and mdl1.sequences[0].label.lower() == "idle"
    assert mdl1.sequences[0].flags == 0, f"1P idle flags MUST be 0x0, got {mdl1.sequences[0].flags:#x}"
    assert mdl1.header.key_value_size == 0

    # 校验前 59 根官骨逐骨 0 误差
    max_bone_pos_err = max_bone_rot_err = 0.0
    for b_new, b_off in zip(mdl1.bones[:59], off_local_bones):
        assert b_new.name == b_off["name"]
        max_bone_pos_err = max(max_bone_pos_err, float(np.linalg.norm(np.array(b_new.position, dtype=np.float64) - b_off["local_pos"])))
        ang_err = rpk.rot_angle_deg(rpk.euler_xyz_to_mat(*b_new.rotation), b_off["local_mat"][:3, :3])
        max_bone_rot_err = max(max_bone_rot_err, ang_err)
    assert max_bone_pos_err < 1e-5 and max_bone_rot_err < 1e-3

    # 校验 6 根物理骨全为 0x0031 且未设置 BONE_ALWAYS_PROCEDURAL/BONEMERGE 错误
    jf1p = inspect_compiled_1p_jiggle_flags(mdl_b)
    assert set(jf1p.keys()) == set(SLEEVE_1P_JIGGLE_BONES), f"1P jigglebones mismatch: {jf1p}"
    assert all(v["flags"] == 0x0031 for v in jf1p.values()), f"Expected all 0x0031 on 1P jiggle: {jf1p}"
    # 校验 6 根物理骨均不含 BONE_USED_BY_BONEMERGE (0x00040000 in flags? No, $bonemerge sets BONE_FIXED_ALIGNMENT/flags; check QCI directly)
    bm_txt = local_bm59.read_text(encoding="utf-8")
    assert all(jb not in bm_txt for jb in SLEEVE_1P_JIGGLE_BONES), "1P jigglebones must NOT appear in arms_bonemerge_59.qci!"
    print(
        f"  Z-up 59+6 fidelity PASS: max_pos_err={max_bone_pos_err:.2e}\", max_rot_err={max_bone_rot_err:.5f} deg, "
        f"proctype={proctype_1p}, 6x jiggle=0x0031, idle=0x0"
    )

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

    bname_by_id = [b.name for b in mdl1.bones]
    max_finger_ecc_z = max_non_thumb0_ecc_z = 0.0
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
                    max_finger_ecc_z = max(max_finger_ecc_z, mz)
                    if not (d_i == 0 and seg == 0):
                        max_non_thumb0_ecc_z = max(max_non_thumb0_ecc_z, mz)
                    finger_ecc_detail[fn] = round(mz, 4)
                    lim = 0.20 if (d_i == 0 and seg == 0) else 0.15
                    assert mz <= lim, f"1P finger {fn} lateral eccentricity too large: {mz:.3f}\" > {lim}\""
    print(f"  30-Finger VVD centering PASS: max |mean_z|={max_finger_ecc_z:.4f}\" (fingers={max_non_thumb0_ecc_z:.4f}\" <= 0.15\")")

    rep = {
        "scheme": "full_sleeve_6jiggle_standard_zup_59plus6_10nails",
        "baseline_mdl": f"{off_meta['layer']}:{off_meta['mdl_rel']}",
        "bones": len(mdl1.bones),
        "proctype": proctype_1p,
        "idle_flags_hex": f"0x{mdl1.sequences[0].flags:x}",
        "native_59_max_pos_err_in": max_bone_pos_err,
        "native_59_max_rot_err_deg": max_bone_rot_err,
        "jiggle_1p": jiggle_stats,
        "jiggle_1p_compiled_flags": jf1p,
        "tris": len(arm_tris),
        "material_tris": dict(mat_counts),
        "cdmaterials": [p.replace("\\", "/") for p in mdl1.materials_paths],
        "vvd_vertices": vvd_rep["vertices"],
        "vvd_coincident_diff_w": vvd_rep["coincident_vertices_with_different_weights"],
        "max_finger_ecc_z_all": round(max_finger_ecc_z, 4),
        "max_finger_ecc_z_fingers": round(max_non_thumb0_ecc_z, 4),
        "shoulder_min_abs_x": {"L": round(min_abs_x_l, 3), "R": round(min_abs_x_r, 3)},
        "L_UpperArm_vvd_verts": b_cnt_vvd[f"{P}L_UpperArm"],
        "R_UpperArm_vvd_verts": b_cnt_vvd[f"{P}R_UpperArm"],
        "thumbroot_vvd_verts": 0,
        "clavicle_spine_vvd_verts": 0,
        "profiles": profiles,
        "dome_stats": dome_stats,
        "materials_1p": mat1p_audit,
        "1p_vtf_count": vtf_1p_cnt,
    }
    (cfg.QA_SINGLE_DIR / "p5_1p_verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "arms_1p_v1_fullsleeve"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_REMAKE_DIR / "models" / "weapons", snap / "models" / "weapons")
    shutil.copy2(arms_smd, snap / "xy0_arms.smd")
    shutil.copy2(jiggle_qci, snap / "xy0_arms_jiggle.qci")
    shutil.copy2(qc_path, snap / "v_arms_zoey.qc")
    print(f"=== [P5 1P Full-Sleeve + 6 Jiggle] ALL BINARY GATES PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
