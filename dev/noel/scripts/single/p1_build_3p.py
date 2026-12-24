# -*- coding: utf-8 -*-
"""
P1 3P 零减面建模与骨架管线：NoelLapislazuli (Ver 1.12) -> L4D2 Zoey

严格遵循 NoelLapislazuli_Zoey_制作规划.md 与 01/02 手册门禁：
1. 源模原生 0.00° 严格 T-Pose、垂直双腿无外八，零 DQS 强扭，仅全局平移 (0, y_shift0, z_shift)
   使 Pelvis_Y 精确对齐官方 Zoey (-1.4421")、鞋底最低点对齐 z_min = 0.0200"。
2. 排清全部源资产网格暗雷：
   - 剔除 Hair 零面积退化面与近共面同向重面；将 HAIR_02/HAIR_03 反向共面配对发片安全拆槽
     (hair_02_paired / hair_03_paired 关闭 $nocull)，彻底根治 Z-fighting 闪面；
   - 剔除 Body_00_SKIN 三顶全透明纯废边面，转纯不透明。
3. 02 站姿扶正 + 防耸肩短杠杆锁骨外移：
   - Pelvis 居中置于左右大腿根中点（倒地腿防反折底线）；
   - 高胸直立两段式脊柱（Spine==Spine1 @ 42.5", Spine2==Spine4 @ 49.0", Spine2 严格 0 权）；
   - 躯干帕累托宽均摊 Pelvis -> Spine4（跳过 Spine1/Spine2，防 12° 扭腰斜切对称前襟与斜腰带）；
   - adjust_clavicle_pivots_for_short_lever() + rebalance_clavicle_weight_to_spine4() + 压肩角。
4. 严格 126 / 128 骨架构（68 官骨含全 11 武器骨掌心对齐 + 2 足 IK Helper + 56 二级骨）：
   - 8 链左右严格对称 (±22.5°, ±67.5°, ±112.5°, ±157.5°) 合成护裙根 + 8 根下游物理骨，
     Tops_01_CLOTH_01..04 全部腿权清零 + 断崖 L1>=1.2 清零；
   - 5 节大狐狸尾巴 + 2 猫耳 + 33 重采样长发/马尾/鬓角/呆毛（短刘海/短侧翘回流 Head1 防穿眼镜）；
   - 非 Zoey 58 骨严格零 Delta (< 1e-6")。
5. 6 块固定 $body（零减面、常驻戴眼镜，bp_glasses_lens 置末尾配合 $mostlyopaque）：
   - bp_face 承载 85% 球面法线 + 口腔基态退让 (+0.22", 净距 >= +0.50") + 22 帧纯净 VTA
     （规避 Fcl_MTH_Joy/Fcl_EYE_Joy 空键与 Fcl_MTH_Angry 异常位移，颈缘位移严格 0.0000"）+ 档位 A 官模闭颌；
   - 3 权重截断 + 跨 6 块共点权重统一 (coincident_diff_w == 0)；
   - 按实测含外袍/披肩发/狐尾轮廓定制 31 标准挂点 (含 weapon_bone / L_weapon_bone)；
   - adapt_physics_smd + 本地 animation_zoey.qci 布娃娃上臂 T-Pose 限位补丁。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import mesh_smd_kit as msk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402

smoothstep = msk.smoothstep
make_transform = msk.make_transform
axis_angle_mat = msk.axis_angle_mat

# 源材质名 -> (规范目标材质名, 所属 BodyPart)
SRC_MAT_MAP: dict[str, tuple[str, str]] = {
    "N00_000_00_FaceMouth_00_FACE (Instance)":       ("mouth", "face"),
    "N00_000_00_EyeIris_00_EYE (Instance)":          ("eye_iris", "face"),
    "N00_000_00_Face_00_SKIN (Instance)":            ("face", "face"),
    "N00_000_00_EyeWhite_00_EYE (Instance)":         ("eyewhite", "face"),
    "N00_000_00_FaceBrow_00_FACE (Instance)":        ("face_brow", "face"),
    "N00_000_00_FaceEyeline_00_FACE (Instance)":     ("face_eyeline", "face"),
    "N00_000_00_Body_00_SKIN (Instance)":            ("body", "body_shoes"),
    "N00_008_01_Shoes_01_CLOTH_01 (Instance)":       ("shoes_01", "body_shoes"),
    "N00_008_01_Shoes_01_CLOTH_02 (Instance)":       ("shoes_02", "body_shoes"),
    "N00_008_01_Shoes_01_CLOTH_03 (Instance)":       ("shoes_03", "body_shoes"),
    "N00_007_01_Tops_01_CLOTH_01 (Instance)":        ("cloth_01", "coat"),
    "N00_007_01_Tops_01_CLOTH_02 (Instance)":        ("cloth_02", "coat"),
    "N00_007_01_Tops_01_CLOTH_03 (Instance)":        ("cloth_03", "coat"),
    "N00_007_01_Tops_01_CLOTH_04 (Instance)":        ("cloth_04", "coat"),
    "N00_000_00_HairBack_00_HAIR (Instance)":        ("hair_back", "hair_ears_tail"),
    "N00_000_Hair_00_HAIR_01 (Instance)":            ("hair_01", "hair_ears_tail"),
    "N00_000_Hair_00_HAIR_02 (Instance)":            ("hair_02", "hair_ears_tail"),
    "N00_000_Hair_00_HAIR_03 (Instance)":            ("hair_03", "hair_ears_tail"),
    "Accessory_CatEar_01_CLOTH (Instance)":          ("catear", "hair_ears_tail"),
    "Accessory_FoxTail_01_CLOTH (Instance)":         ("foxtail", "hair_ears_tail"),
    "Accessory_GlassesHiFrame_01_MATCAP (Instance)": ("glasses_frame", "glasses_frame"),
    "Accessory_GlassesHiLens_01_MATCAP (Instance)":  ("glasses_lens", "glasses_lens"),
}

# 8 链严格左右对称方位角 (度): 0°=-Y(正前), +90°=+X(左), 180°=+Y(正后), -90°=-X(右)
# r0..r3 在左半身 (+22.5°, +67.5°, +112.5°, +157.5° -> L_Thigh 驱动)
# r4..r7 在右半身 (-157.5°, -112.5°, -67.5°, -22.5° -> R_Thigh 驱动)
COAT_AZIMUTHS_DEG: list[float] = [22.5, 67.5, 112.5, 157.5, -157.5, -112.5, -67.5, -22.5]

LEG_BONES: frozenset[str] = frozenset({
    "ValveBiped.Bip01_L_Thigh",
    "ValveBiped.Bip01_R_Thigh",
    "ValveBiped.Bip01_L_Calf",
    "ValveBiped.Bip01_R_Calf",
})


# ---------------------------------------------------------------------------
# 1. 辅助：构建二级骨默认 +Z 指向子骨的正交矩阵
# ---------------------------------------------------------------------------
def make_sec_mat(pos: np.ndarray, child_pos: np.ndarray | None, parent_R: np.ndarray) -> np.ndarray:
    if child_pos is not None:
        d = child_pos - pos
        ln = float(np.linalg.norm(d))
        if ln > 1e-4:
            z_ax = d / ln
            ref_up = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            x_ax = np.cross(ref_up, z_ax)
            x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
            y_ax = np.cross(z_ax, x_ax)
            y_ax /= max(float(np.linalg.norm(y_ax)), 1e-12)
            R = np.column_stack([x_ax, y_ax, z_ax])
            return make_transform(R, pos)
    return make_transform(parent_R.copy(), pos)


def resample_polyline(pts: list[np.ndarray], n_segs: int) -> tuple[list[np.ndarray], np.ndarray]:
    """将一条折线按累计弧长均匀重采样为 n_segs 个骨骼起点 + 1 个末梢点，同时返回原各节点的归一化弧长参数 s∈[0,1]。"""
    segs = [float(np.linalg.norm(pts[k] - pts[k - 1])) for k in range(1, len(pts))]
    cum = np.zeros(len(pts), dtype=np.float64)
    for k, l in enumerate(segs, 1):
        cum[k] = cum[k - 1] + l
    tot = max(float(cum[-1]), 1e-6)
    s_orig = cum / tot

    # 采样点 t = 0, 1/n, 2/n, ..., 1.0 (共 n_segs+1 个点)
    out_pts: list[np.ndarray] = []
    for k in range(n_segs + 1):
        tk = k / float(n_segs)
        idx = int(np.searchsorted(s_orig, tk, side="right")) - 1
        idx = max(0, min(len(pts) - 2, idx))
        s0, s1 = float(s_orig[idx]), float(s_orig[idx + 1])
        u = (tk - s0) / max(s1 - s0, 1e-9)
        u = max(0.0, min(1.0, u))
        out_pts.append(pts[idx] * (1.0 - u) + pts[idx + 1] * u)
    return out_pts, s_orig


# ---------------------------------------------------------------------------
# 2. 构建严格 126 / 128 骨体系（68 官骨 + 2 足 IK + 56 二级骨）
# ---------------------------------------------------------------------------
def build_126_skeleton(
    zoey_vb68: list[dict],
    target_ref_world: dict[str, np.ndarray],
    src_bpos: dict[str, np.ndarray],
    coat_pos_s1: np.ndarray,
    hair_chains_pts: dict[str, list[tuple[str, np.ndarray]]],
) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray], dict[str, int], dict]:
    rig_world: dict[str, np.ndarray] = {k: v.copy() for k, v in target_ref_world.items()}
    pel_y = float(target_ref_world["ValveBiped.Bip01_Pelvis"][1, 3])

    # 1) 骨盆严格居中置于左右大腿根中点 (倒地防反折底线 L/R_Thigh local YZ == [0,0])
    p_th_l = src_bpos["J_Bip_L_UpperLeg"]
    p_th_r = src_bpos["J_Bip_R_UpperLeg"]
    th_x = 0.5 * (abs(float(p_th_l[0])) + abs(float(p_th_r[0])))
    pel_z = 0.5 * (float(p_th_l[2]) + float(p_th_r[2]))  # ~38.187"
    p_pel = np.array([0.0, pel_y, pel_z], dtype=np.float64)

    # 2) 高胸直立两段式脊柱（Spine==Spine1 @ 42.50", Spine2==Spine4 @ 49.00", X=0, Y=Pelvis_Y）
    p_sp1 = np.array([0.0, pel_y, 42.50], dtype=np.float64)
    p_sp4 = np.array([0.0, pel_y, 49.00], dtype=np.float64)
    p_nk = src_bpos["J_Bip_C_Neck"].copy(); p_nk[0] = 0.0
    p_hd = src_bpos["J_Bip_C_Head"].copy(); p_hd[0] = 0.0

    # 3) 锁骨短杠杆外移（平肩二次元防走路大幅抬肩）
    raw_cl_l = src_bpos["J_Bip_L_Shoulder"].copy()
    raw_cl_r = np.array([-raw_cl_l[0], raw_cl_l[1], raw_cl_l[2]], dtype=np.float64)
    ua_l = src_bpos["J_Bip_L_UpperArm"].copy()
    ua_r = np.array([-ua_l[0], ua_l[1], ua_l[2]], dtype=np.float64)
    cl_l, cl_r, clav_info = rpk.adjust_clavicle_pivots_for_short_lever(
        raw_cl_l, raw_cl_r, ua_l, ua_r, min_abs_x=1.60, max_lever_in=2.30
    )

    la_l = src_bpos["J_Bip_L_LowerArm"].copy()
    la_r = np.array([-la_l[0], la_l[1], la_l[2]], dtype=np.float64)
    hd_l = src_bpos["J_Bip_L_Hand"].copy()
    hd_r = np.array([-hd_l[0], hd_l[1], hd_l[2]], dtype=np.float64)

    rig_world["ValveBiped.Bip01_Pelvis"][:3, 3] = p_pel
    rig_world["ValveBiped.Bip01_Spine"][:3, 3] = p_sp1
    rig_world["ValveBiped.Bip01_Spine1"][:3, 3] = p_sp1
    rig_world["ValveBiped.Bip01_Spine2"][:3, 3] = p_sp4
    rig_world["ValveBiped.Bip01_Spine4"][:3, 3] = p_sp4
    rig_world["ValveBiped.Bip01_Neck1"][:3, 3] = p_nk
    rig_world["ValveBiped.Bip01_Head1"][:3, 3] = p_hd

    rig_world["ValveBiped.Bip01_L_Clavicle"][:3, 3] = cl_l
    rig_world["ValveBiped.Bip01_R_Clavicle"][:3, 3] = cl_r
    rig_world["ValveBiped.Bip01_L_UpperArm"][:3, 3] = ua_l
    rig_world["ValveBiped.Bip01_R_UpperArm"][:3, 3] = ua_r
    rig_world["ValveBiped.Bip01_L_Forearm"][:3, 3] = la_l
    rig_world["ValveBiped.Bip01_R_Forearm"][:3, 3] = la_r
    rig_world["ValveBiped.Bip01_L_Hand"][:3, 3] = hd_l
    rig_world["ValveBiped.Bip01_R_Hand"][:3, 3] = hd_r

    # 前臂旋前 VRD (Ulna @ 0.50, Wrist @ 0.85)
    for su, lp, hp in (("L", la_l, hd_l), ("R", la_r, hd_r)):
        rig_world[f"ValveBiped.Bip01_{su}_Ulna"][:3, 3] = lp + 0.50 * (hp - lp)
        rig_world[f"ValveBiped.Bip01_{su}_Wrist"][:3, 3] = lp + 0.85 * (hp - lp)

    # 下肢严格垂直共线，Bip01_L/R_Foot 下移至官模足 IK 高度 (2.55") 专责 $ikchain
    ca_z = 0.5 * (float(src_bpos["J_Bip_L_LowerLeg"][2]) + float(src_bpos["J_Bip_R_LowerLeg"][2]))
    ft_real_z = 0.5 * (float(src_bpos["J_Bip_L_Foot"][2]) + float(src_bpos["J_Bip_R_Foot"][2]))
    ft_real_y = 0.5 * (float(src_bpos["J_Bip_L_Foot"][1]) + float(src_bpos["J_Bip_R_Foot"][1]))
    for su, sx in (("L", 1.0), ("R", -1.0)):
        rig_world[f"ValveBiped.Bip01_{su}_Thigh"][:3, 3] = np.array([sx * th_x, pel_y, pel_z], dtype=np.float64)
        rig_world[f"ValveBiped.Bip01_{su}_Calf"][:3, 3] = np.array([sx * th_x, pel_y, ca_z], dtype=np.float64)
        rig_world[f"ValveBiped.Bip01_{su}_Foot"][:3, 3] = np.array([sx * th_x, pel_y, cfg.FOOT_IK_TARGET_Z], dtype=np.float64)
        toe_p = src_bpos[f"J_Bip_{su}_ToeBase"].copy()
        toe_p[0] = sx * th_x
        toe_p[2] = min(float(toe_p[2]), 1.35)
        rig_world[f"ValveBiped.Bip01_{su}_Toe0"][:3, 3] = toe_p

    # 30 根手指骨精确对齐源模坐标（保持 T-Pose 正交旋转）
    fmap = [
        ("Finger0", "Thumb1", "Thumb2", "Thumb3"),
        ("Finger1", "Index1", "Index2", "Index3"),
        ("Finger2", "Middle1", "Middle2", "Middle3"),
        ("Finger3", "Ring1", "Ring2", "Ring3"),
        ("Finger4", "Little1", "Little2", "Little3"),
    ]
    for su in ("L", "R"):
        for zf, s1, s2, s3 in fmap:
            rig_world[f"ValveBiped.Bip01_{su}_{zf}"][:3, 3] = src_bpos[f"J_Bip_{su}_{s1}"]
            rig_world[f"ValveBiped.Bip01_{su}_{zf}1"][:3, 3] = src_bpos[f"J_Bip_{su}_{s2}"]
            rig_world[f"ValveBiped.Bip01_{su}_{zf}2"][:3, 3] = src_bpos[f"J_Bip_{su}_{s3}"]

    # 全 11 武器骨（显式含 ValveBiped.L_weapon_bone）掌心握拳口袋精准对齐
    rpk.align_weapon_bones_to_hands(rig_world, target_ref_world, align_clip2=True, verbose=True)

    # 4) 组装严格拓扑有序的 126 骨节点列表
    z_name_to_id = {b["name"]: idx for idx, b in enumerate(zoey_vb68)}
    nodes_126: list[tuple[int, str, int]] = [
        (idx, b["name"], (z_name_to_id[b["parent"]] if b["parent"] is not None else -1))
        for idx, b in enumerate(zoey_vb68)
    ]
    name_to_id: dict[str, int] = {n: i for i, n, _ in nodes_126}

    def add_node(name: str, parent_name: str, world_mat: np.ndarray) -> None:
        assert name not in name_to_id, f"Duplicate bone {name}"
        assert parent_name in name_to_id, f"Parent {parent_name} must precede {name}"
        nid = len(nodes_126)
        nodes_126.append((nid, name, name_to_id[parent_name]))
        name_to_id[name] = nid
        rig_world[name] = world_mat.copy()

    # 2 根双骨隔离足部 IK Helper（旋转严格复制 Bip01_L/R_Foot，防 29-trigger 透传翻脚！）
    for hnm, cnm, fnm in cfg.FOOT_HELPER_BONES:
        sx = 1.0 if hnm.endswith("_l") else -1.0
        p_ank = np.array([sx * th_x, ft_real_y, ft_real_z], dtype=np.float64)
        add_node(hnm, cnm, make_transform(rig_world[fnm][:3, :3].copy(), p_ank))

    # 16 根大衣下摆合成护裙 VRD 根骨 (8) + 下游单节物理骨 (8)
    # 根骨铰链置于高腰带折弯线 Z=42.50"（高于深蹲抬腿腹缘且严格 >= 含护裙权重顶沿，零杠杆反撬且解放 Z=40~41.5" Pelvis 死锁！）
    coat_z_root = 42.50
    coat_z_hem = 33.50
    coat_z_tip = 25.20
    pel_R = rig_world["ValveBiped.Bip01_Pelvis"][:3, :3].copy()

    def sample_coat_radius(az_deg: float, z_target: float, default_r: float) -> float:
        band = coat_pos_s1[(coat_pos_s1[:, 2] >= z_target - 1.5) & (coat_pos_s1[:, 2] <= z_target + 1.5)]
        if len(band) == 0:
            return default_r
        dx = band[:, 0]
        dy = -(band[:, 1] - pel_y)  # +dy = forward (-Y)
        az = np.degrees(np.arctan2(dx, dy))
        diff = np.abs((az - az_deg + 180.0) % 360.0 - 180.0)
        sel = band[diff < 22.0]
        if len(sel) == 0:
            return default_r
        rs = np.hypot(sel[:, 0], sel[:, 1] - pel_y)
        return float(np.percentile(rs, 65))

    coat_chain_info = {}
    for i, az_deg in enumerate(COAT_AZIMUTHS_DEG):
        rad = math.radians(az_deg)
        ux, uy = math.sin(rad), -math.cos(rad)  # az=0 -> (0, -1) forward
        r_root = sample_coat_radius(az_deg, coat_z_root, 5.2)
        r_hem = sample_coat_radius(az_deg, coat_z_hem, 6.8)
        r_tip = sample_coat_radius(az_deg, coat_z_tip, 8.2)
        p_r = np.array([ux * r_root, pel_y + uy * r_root, coat_z_root], dtype=np.float64)
        p_h = np.array([ux * r_hem, pel_y + uy * r_hem, coat_z_hem], dtype=np.float64)
        p_t = np.array([ux * r_tip, pel_y + uy * r_tip, coat_z_tip], dtype=np.float64)

        rnm = cfg.COAT_ROOT_BONES[i]
        hnm = cfg.COAT_HEM_BONES[i]
        # 根骨初始沿用 Pelvis 旋转（P3 再经 skirt_vrd_tuner 归零 R'_B = I）
        add_node(rnm, "ValveBiped.Bip01_Pelvis", make_transform(pel_R, p_r))
        add_node(hnm, rnm, make_sec_mat(p_h, p_t, pel_R))
        coat_chain_info[rnm] = {
            "az_deg": az_deg,
            "r_root": round(r_root, 3),
            "r_hem": round(r_hem, 3),
            "r_tip": round(r_tip, 3),
            "p_root": np.round(p_r, 3).tolist(),
            "p_hem": np.round(p_h, 3).tolist(),
        }

    # 5 节大狐狸尾巴（完整 5 节串联于 Pelvis，沿真实尾轴）
    tail_src = [f"J_Opt_C_FoxTail{k}_01" for k in range(1, 6)] + ["J_Opt_C_FoxTail5_end_01"]
    tail_pts = [src_bpos[bn] for bn in tail_src]
    for k in range(5):
        tbn = cfg.TAIL_BONES[k]
        par = "ValveBiped.Bip01_Pelvis" if k == 0 else cfg.TAIL_BONES[k - 1]
        add_node(tbn, par, make_sec_mat(tail_pts[k], tail_pts[k + 1], rig_world[par][:3, :3]))

    # 2 根猫耳物理骨（挂 Head1，置于 CatEar2 指向 CatEar2_end）
    head_R = rig_world["ValveBiped.Bip01_Head1"][:3, :3].copy()
    for su, sl in (("L", "l"), ("R", "r")):
        p_e = src_bpos[f"J_Opt_{su}_CatEar2_01"]
        p_end = src_bpos[f"J_Opt_{su}_CatEar2_end_01"]
        add_node(f"noel_ear_{sl}", "ValveBiped.Bip01_Head1", make_sec_mat(p_e, p_end, head_R))

    # 33 根重采样头发物理骨（同时生成原发骨 -> 新重采样链的平滑插值权重表）
    hair_src_to_new_weights: dict[str, list[tuple[str, float]]] = {}
    hair_resample_info = {}
    for cname, n_segs, grp in cfg.HAIR_CHAIN_SPEC:
        cid = cname.split("_")[1]  # e.g. "06"
        chain_entries = hair_chains_pts[cid]
        orig_names = [nm for nm, _ in chain_entries]
        orig_pts = [pt for _, pt in chain_entries]
        new_pts, s_orig = resample_polyline(orig_pts, n_segs)

        new_names = [f"noel_{cname.lower()}_{k}" for k in range(1, n_segs + 1)]
        for k in range(n_segs):
            par = "ValveBiped.Bip01_Head1" if k == 0 else new_names[k - 1]
            add_node(new_names[k], par, make_sec_mat(new_pts[k], new_pts[k + 1], rig_world[par][:3, :3]))

        # 按参数位置将每根原发骨平滑映射到相邻 1~2 根新骨（根段保留合理过渡，叶段落到末节）
        for oi, onm in enumerate(orig_names):
            # 末端虚拟 end 骨本身 0 权重，但仍给映射防万一
            s = float(s_orig[oi])
            pos_seg = s * n_segs  # [0, n_segs]
            idx0 = min(n_segs - 1, int(math.floor(pos_seg)))
            frac = pos_seg - idx0
            if idx0 < n_segs - 1 and frac > 0.5:
                w1 = (frac - 0.5) * 2.0
                hair_src_to_new_weights[onm] = [(new_names[idx0], 1.0 - w1), (new_names[idx0 + 1], w1)]
            else:
                hair_src_to_new_weights[onm] = [(new_names[idx0], 1.0)]

        seg_lens = [round(float(np.linalg.norm(new_pts[k + 1] - new_pts[k])), 2) for k in range(n_segs)]
        hair_resample_info[cname] = {"group": grp, "orig_n": len(orig_names), "new_n": n_segs, "seg_lens_in": seg_lens}

    assert len(nodes_126) == cfg.EXPECTED_3P_BONES == 126, f"Expected 126 bones, got {len(nodes_126)}"
    for nid, nm, par in nodes_126:
        if par >= 0:
            assert par < nid, f"Parent >= child for {nm}: {par} >= {nid}"

    extra_info = {
        "clavicle_adjust": clav_info,
        "coat_chains": coat_chain_info,
        "hair_resample": hair_resample_info,
        "hair_src_to_new_weights": hair_src_to_new_weights,
    }
    return nodes_126, rig_world, name_to_id, extra_info


# ---------------------------------------------------------------------------
# 3. Hair 退化面清理 & 同向去重 & 反向共面配对拆槽（根治闪面）
# ---------------------------------------------------------------------------
def clean_hair_mesh_tris(
    pos: np.ndarray,
    tris: np.ndarray,
    tmat: np.ndarray,
    mat_names: list[str],
) -> tuple[np.ndarray, list[str], dict]:
    """
    清理 Hair 网格：
      1) 剔除 2*area < 1e-6 的退化面；
      2) 剔除近共面同向重叠面 (centroid < 0.006", dot > 0.99) 仅留第一份；
      3) 识别近共面反向重叠配对面 (centroid < 0.025", dot < -0.70) 并将其在 HAIR_02 / HAIR_03
         中安全拆入 hair_02_paired / hair_03_paired（VMT 关 $nocull 消除 Z-fighting）。
    """
    n = len(tris)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    a2 = np.linalg.norm(cr, axis=1)

    keep = a2 >= 1e-6
    degen_removed = int(np.sum(~keep))

    valid_idx = np.flatnonzero(keep)
    cent = (p0[valid_idx] + p1[valid_idx] + p2[valid_idx]) / 3.0
    fnrm = cr[valid_idx] / a2[valid_idx, None]

    cell_size = 0.03
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for k, ti in enumerate(valid_idx):
        key = tuple(np.floor(cent[k] / cell_size).astype(int))
        grid[key].append(k)

    # 先清理同向重叠面（检查 3x3x3 邻格防止跨格漏检）
    same_removed_local: set[int] = set()
    for k in range(len(valid_idx)):
        if k in same_removed_local:
            continue
        cx, cy, cz = np.floor(cent[k] / cell_size).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for k2 in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        if k2 <= k or k2 in same_removed_local:
                            continue
                        if float(np.linalg.norm(cent[k] - cent[k2])) < 0.006:
                            if float(np.dot(fnrm[k], fnrm[k2])) > 0.99:
                                same_removed_local.add(k2)
                                keep[valid_idx[k2]] = False

    # 再检测剩余保留面中的反向共面配对
    out_mat = [SRC_MAT_MAP[mat_names[int(tmat[i])]][0] for i in range(n)]
    paired_counts: Counter = Counter()
    paired_tris: set[int] = set()
    for k in range(len(valid_idx)):
        if k in same_removed_local:
            continue
        ti = int(valid_idx[k])
        mn = out_mat[ti]
        if mn not in ("hair_02", "hair_03"):
            continue
        cx, cy, cz = np.floor(cent[k] / cell_size).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for k2 in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        if k2 <= k or k2 in same_removed_local:
                            continue
                        ti2 = int(valid_idx[k2])
                        if out_mat[ti2] != mn:
                            continue
                        if float(np.linalg.norm(cent[k] - cent[k2])) < 0.025:
                            if float(np.dot(fnrm[k], fnrm[k2])) < -0.70:
                                paired_tris.add(ti)
                                paired_tris.add(ti2)

    for ti in paired_tris:
        out_mat[ti] = out_mat[ti] + "_paired"
        paired_counts[out_mat[ti]] += 1

    stats = {
        "input_tris": n,
        "degen_removed": degen_removed,
        "same_dup_removed": len(same_removed_local),
        "kept_tris": int(np.sum(keep)),
        "paired_split_tris": dict(paired_counts),
    }
    return keep, out_mat, stats


# ---------------------------------------------------------------------------
# 4. 22 帧纯净 VTA 烘焙（规避空键与异常大位移 + 眼球旋转 + 闭眼内收 + 颈缘严格 0 位移）
# ---------------------------------------------------------------------------
def build_22_frame_vta(
    f_pos0: np.ndarray,
    f_nrm0: np.ndarray,
    f_dp: np.ndarray,
    morph_names: list[str],
    is_mouth: np.ndarray,
    is_eye_l: np.ndarray,
    is_eye_r: np.ndarray,
    eye_l_piv: np.ndarray,
    eye_r_piv: np.ndarray,
    oral_retreat_in: float,
    neck_zero_mask: np.ndarray,
) -> tuple[list[tuple[int, str, np.ndarray, np.ndarray]], dict]:
    m_idx = {nm: i for i, nm in enumerate(morph_names)}
    nv = len(f_pos0)

    def get_dp(name: str, scale: float = 1.0) -> np.ndarray:
        assert name in m_idx, f"Missing morph {name}"
        return f_dp[m_idx[name]].astype(np.float64) * float(scale)

    # 左右软掩码（用于将双侧眉毛 Morph 拆为独立左右眉）
    x_coord = f_pos0[:, 0]
    w_left = np.array([smoothstep(-0.15, 0.15, float(x)) for x in x_coord], dtype=np.float64)[:, None]
    w_right = 1.0 - w_left

    def rot_eyes(pitch_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
        """旋转左右 EyeIris 顶点绕各自眼球中心（S1: +X 左, -Y 前, +Z 上）。
        向上看: 绕 +X 轴旋转 -pitch (使 -Y 转向 +Z) -> 检查: Rx(-a)@[0,-1,0] = [0, -cos a, +sin a] 正确!
        向左看 (+X): 绕 +Z 轴旋转 -yaw (使 -Y 转向 +X) -> Rz(-b)@[0,-1,0] = [-sin b?... wait:
          Rz(theta)@[0,-1,0] = [+sin theta, -cos theta, 0] -> 所以 theta > 0 时 -Y 转向 +X (角色左)!
        """
        dp = np.zeros((nv, 3), dtype=np.float64)
        Rx = axis_angle_mat(np.array([1.0, 0.0, 0.0]), math.radians(-pitch_deg))
        Rz = axis_angle_mat(np.array([0.0, 0.0, 1.0]), math.radians(yaw_deg))
        R = Rz @ Rx
        for mask, piv in ((is_eye_l, eye_l_piv), (is_eye_r, eye_r_piv)):
            pts = f_pos0[mask] - piv[None, :]
            dp[mask] = (pts @ R.T) - pts
        return dp

    def add_eye_retreat(dp: np.ndarray, left: bool, right: bool, retreat_y: float = 0.14) -> np.ndarray:
        out = dp.copy()
        if left:
            out[is_eye_l, 1] += retreat_y
        if right:
            out[is_eye_r, 1] += retreat_y
        return out

    def add_oral_restore(dp: np.ndarray, factor: float) -> np.ndarray:
        out = dp.copy()
        out[is_mouth, 1] -= oral_retreat_in * float(factor)
        return out

    # 精确定义 22 帧（frame 0 = neutral, frame 1..22 = STANDARD_22_VTA_FLEX_DECLS）
    raw_frames: list[tuple[int, str, np.ndarray]] = [
        (0,  "neutral",            np.zeros((nv, 3), dtype=np.float64)),
        (1,  "upper_left_lowerer", add_eye_retreat(get_dp("Fcl_EYE_Close_L", 1.0), left=True, right=False)),
        (2,  "upper_right_lowerer",add_eye_retreat(get_dp("Fcl_EYE_Close_R", 1.0), left=False, right=True)),
        (3,  "mouth_open",         add_oral_restore(get_dp("Fcl_MTH_A", 1.15), 1.00)),
        (4,  "mouth_wide",         add_oral_restore(get_dp("Fcl_MTH_E", 1.15), 0.70)),
        (5,  "mouth_round",        add_oral_restore(get_dp("Fcl_MTH_O", 0.85), 0.90)),
        (6,  "mouth_closed",       get_dp("Fcl_MTH_Close", 1.0)),
        (7,  "smile",              add_oral_restore(
                                       get_dp("Fcl_MTH_Fun", 0.65)
                                       + get_dp("Fcl_MTH_Up", 0.35)
                                       + get_dp("Fcl_EYE_Joy_L", 0.25)
                                       + get_dp("Fcl_EYE_Joy_R", 0.25),
                                       0.55,
                                   )),
        (8,  "frown",              get_dp("Fcl_MTH_Down", 0.55) + get_dp("Fcl_MTH_Sorrow", 0.35)),
        (9,  "eyes_up",            rot_eyes(pitch_deg=+14.0)),
        (10, "eyes_down",          rot_eyes(pitch_deg=-14.0)),
        (11, "brow_up_l",          get_dp("Fcl_BRW_Surprised", 1.0) * w_left),
        (12, "brow_up_r",          get_dp("Fcl_BRW_Surprised", 1.0) * w_right),
        (13, "brow_down_l",        get_dp("Fcl_BRW_Angry", 1.0) * w_left),
        (14, "brow_down_r",        get_dp("Fcl_BRW_Angry", 1.0) * w_right),
        (15, "concern",            get_dp("Fcl_BRW_Sorrow", 1.0)),
        (16, "wide_eyes",          get_dp("Fcl_EYE_Surprised", 0.65)),
        (17, "lip_tight",          get_dp("Fcl_MTH_Close", 1.0) + get_dp("Fcl_MTH_Small", 0.35)),
        (18, "phoneme_oo",         add_oral_restore(get_dp("Fcl_MTH_U", 1.10), 0.75)),
        (19, "phoneme_ee",         add_oral_restore(get_dp("Fcl_MTH_I", 1.10), 0.65)),
        (20, "mouth_sad",          get_dp("Fcl_MTH_Sorrow", 0.55)),
        (21, "eyes_left",          rot_eyes(yaw_deg=+18.0)),
        (22, "eyes_right",         rot_eyes(yaw_deg=-18.0)),
    ]

    vta_frames: list[tuple[int, str, np.ndarray, np.ndarray]] = []
    vta_stats: dict[str, dict] = {}
    max_neck_disp = 0.0
    for fidx, fname, dp in raw_frames:
        dp_clean = dp.copy()
        # 硬清零脸-颈接缝顶点位移
        dp_clean[neck_zero_mask] = 0.0
        nd = float(np.linalg.norm(dp_clean[neck_zero_mask], axis=1).max()) if np.any(neck_zero_mask) else 0.0
        max_neck_disp = max(max_neck_disp, nd)
        assert nd == 0.0, f"Neck seam disp nonzero in frame {fname}: {nd}"

        pos_f = f_pos0 + dp_clean
        vta_frames.append((fidx, fname, pos_f, f_nrm0))
        if fidx > 0:
            dn = np.linalg.norm(dp_clean, axis=1)
            moved = int(np.sum(dn > 1e-6))
            assert moved > 0, f"Empty VTA frame {fname}!"
            vta_stats[fname] = {"moved": moved, "max_disp_in": round(float(dn.max()), 4)}

    vta_stats["_neck_seam_max_disp"] = max_neck_disp
    return vta_frames, vta_stats


# ---------------------------------------------------------------------------
# 5. 定制 31 个标准挂点（基于含外袍、披肩长发与 26.74" 狐尾实测外表面轮廓）
# ---------------------------------------------------------------------------
def write_custom_attachment_qci(
    path: Path,
    rig_world: dict[str, np.ndarray],
    eye_center_w: np.ndarray,
    mouth_center_w: np.ndarray,
) -> dict:
    def w2l(bone_name: str, pt_w: np.ndarray) -> np.ndarray:
        M_inv = np.linalg.inv(rig_world[bone_name])
        return (M_inv @ np.array([pt_w[0], pt_w[1], pt_w[2], 1.0], dtype=np.float64))[:3]

    pel_y = float(rig_world["ValveBiped.Bip01_Pelvis"][1, 3])
    # 实测外表面轮廓（已含 y_shift0 ≈ -1.396"）：
    # - 腰部 Z=39~41": 白外袍 X ∈ [-7.65, +8.00], 狐尾根 Y_min ≈ +1.30"
    # - 大腿 Z=32~36": 白外袍 X ∈ [-9.02, +9.02]
    # - 上背 Z=47~52": 披肩发 Y_max ≈ +5.10" (高马尾在上方), 狐尾顶 Z_max = 44.52"
    p_eyes_w = eye_center_w.copy()
    p_mouth_w = mouth_center_w.copy()
    p_fwd_w = eye_center_w + np.array([0.0, -1.20, 0.0])

    # 5 号槽止痛药/肾上腺素（右腰外侧贴合外袍不埋衣）
    p_pills_w = np.array([-8.70, pel_y - 0.10, 40.20])
    # 3 号槽燃烧瓶（左腰前外侧）& 土雷/胆汁（左腰侧后、避开狐尾根）
    p_molotov_w = np.array([+8.85, pel_y - 0.85, 40.00])
    p_grenade_w = np.array([+8.85, pel_y + 1.60, 40.00])
    # 手枪（右大腿外袍侧缘）& 双枪副套（左大腿外袍侧缘）
    p_pistol_w = np.array([-9.60, pel_y + 0.15, 34.20])
    p_eholster_w = np.array([+9.60, pel_y + 0.15, 34.20])
    # 4 号槽急救包/电击器/弹药包（背部外侧 Z=48.2", 高于 44.5" 狐尾顶且避开披肩长发埋背）
    p_medkit_w = np.array([0.00, pel_y + 7.20, 48.20])
    p_primary_w = np.array([+2.60, pel_y + 6.70, 50.60])
    p_melee_w = np.array([-2.60, pel_y + 6.70, 50.20])

    e_loc = w2l("ValveBiped.Bip01_Head1", p_eyes_w)
    m_loc = w2l("ValveBiped.Bip01_Head1", p_mouth_w)
    f_loc = w2l("ValveBiped.Bip01_Head1", p_fwd_w)
    pil_loc = w2l("ValveBiped.Bip01_Pelvis", p_pills_w)
    mol_loc = w2l("ValveBiped.Bip01_Pelvis", p_molotov_w)
    grn_loc = w2l("ValveBiped.Bip01_Pelvis", p_grenade_w)
    pis_loc = w2l("ValveBiped.Bip01_R_Thigh", p_pistol_w)
    eho_loc = w2l("ValveBiped.Bip01_L_Thigh", p_eholster_w)
    med_loc = w2l("ValveBiped.Bip01_Spine4", p_medkit_w)
    pri_loc = w2l("ValveBiped.Bip01_Spine4", p_primary_w)
    mel_loc = w2l("ValveBiped.Bip01_Spine4", p_melee_w)

    lines = [
        "// NoelLapislazuli custom 31 attachments (outer-coat / long-hair / foxtail clearance)",
        f'$attachment "eyes" "ValveBiped.Bip01_Head1" {e_loc[0]:.3f} {e_loc[1]:.3f} {e_loc[2]:.3f} rotate 0 -89.37 -90',
        f'$attachment "mouth" "ValveBiped.Bip01_Head1" {m_loc[0]:.3f} {m_loc[1]:.3f} {m_loc[2]:.3f} rotate 0 -80 -90',
        '$attachment "legR" "ValveBiped.Bip01_R_Thigh" 0 0 0 rotate 0 0 0',
        '$attachment "legR_B" "ValveBiped.Bip01_R_Thigh" 7.054210 0.000000 0.000000 rotate -90.000000 0.000000 -90.000000',
        f'$attachment "molotov" "ValveBiped.Bip01_Pelvis" {mol_loc[0]:.3f} {mol_loc[1]:.3f} {mol_loc[2]:.3f} rotate 26.07 5.23 -89.64',
        f'$attachment "pills" "ValveBiped.Bip01_Pelvis" {pil_loc[0]:.3f} {pil_loc[1]:.3f} {pil_loc[2]:.3f} rotate -0.71 177.48 91.57',
        f'$attachment "grenade" "ValveBiped.Bip01_Pelvis" {grn_loc[0]:.3f} {grn_loc[1]:.3f} {grn_loc[2]:.3f} rotate 0 0 -90',
        f'$attachment "pistol" "ValveBiped.Bip01_R_Thigh" {pis_loc[0]:.3f} {pis_loc[1]:.3f} {pis_loc[2]:.3f} rotate -3.66 -0.47 91.7',
        f'$attachment "eholster" "ValveBiped.Bip01_L_Thigh" {eho_loc[0]:.3f} {eho_loc[1]:.3f} {eho_loc[2]:.3f} rotate 9.47 -92.11 96.80',
        f'$attachment "primary" "ValveBiped.Bip01_Spine4" {pri_loc[0]:.3f} {pri_loc[1]:.3f} {pri_loc[2]:.3f} rotate -15.77 -173.22 167.93',
        f'$attachment "medkit" "ValveBiped.Bip01_Spine4" {med_loc[0]:.3f} {med_loc[1]:.3f} {med_loc[2]:.3f} rotate 5.03 88.01 0',
        f'$attachment "melee" "ValveBiped.Bip01_Spine4" {mel_loc[0]:.3f} {mel_loc[1]:.3f} {mel_loc[2]:.3f} rotate 24 175 97',
        '$attachment "attach_R_shoulderBladeAim" "ValveBiped.Bip01_Spine4" -8.88 -1.58 -4.51 rotate -90.00 -102.85 0.00',
        '$attachment "attach_L_shoulderBladeAim" "ValveBiped.Bip01_Spine4" -8.88 -1.58 3.12 rotate -90.00 -102.85 0.00',
        '$attachment "lfoot" "ValveBiped.Bip01_L_Foot" 0 5 0 rotate 0 0 0',
        '$attachment "rfoot" "ValveBiped.Bip01_R_Foot" 0 5 0 rotate 0 0 0',
        '$attachment "muzzle_flash" "ValveBiped.Bip01_L_Hand" 0 0 0 rotate 0 0 0',
        '$attachment "survivor_neck" "ValveBiped.Bip01_Neck1" 0 0 0 rotate 0 0 0',
        f'$attachment "forward" "ValveBiped.Bip01_Head1" {f_loc[0]:.3f} {f_loc[1]:.3f} {f_loc[2]:.3f} rotate -0.000000 -75.999987 -89.999981',
        '$attachment "bleedout" "ValveBiped.Bip01_Pelvis" 9.50 10.00 5.00 rotate 0 0 0',
        '$attachment "survivor_light" "ValveBiped.Bip01_Spine2" 6 24 0 rotate 0 0 0',
        '$attachment "legL_B" "ValveBiped.Bip01_L_Thigh" -0.000001 0.000000 -0.000000 rotate -84.086646 57.233779 138.174821',
        '$attachment "armL_B" "ValveBiped.Bip01_L_Forearm" 0.000001 -0.000007 -0.000031 rotate -11.256249 -81.576501 -6.635509',
        '$attachment "armL_T" "ValveBiped.Bip01_L_Forearm" 0.000001 -0.000007 -0.000031 rotate -11.256249 -81.576501 -6.635509',
        '$attachment "armR_T" "ValveBiped.Bip01_R_Forearm" 0.000004 -0.000008 -0.000029 rotate -11.256249 -81.576501 -6.635509',
        '$attachment "armL" "ValveBiped.Bip01_L_Forearm" 0 0 0 rotate 0 0 0',
        '$attachment "legL" "ValveBiped.Bip01_L_Calf" 0 0 0 rotate 0 0 0',
        '$attachment "thighL" "ValveBiped.Bip01_L_Thigh" 0 0 0 rotate 0 0 0',
        '$attachment "spine" "ValveBiped.Bip01_Spine" 0 0 0 rotate -90 -90 0',
        '$attachment "weapon_bone" "ValveBiped.weapon_bone" 0 0 0 rotate 0 0 0',
        '$attachment "L_weapon_bone" "ValveBiped.L_weapon_bone" 0 0 0 rotate 0 0 0',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "pills_w": p_pills_w.round(3).tolist(),
        "molotov_w": p_molotov_w.round(3).tolist(),
        "grenade_w": p_grenade_w.round(3).tolist(),
        "pistol_w": p_pistol_w.round(3).tolist(),
        "eholster_w": p_eholster_w.round(3).tolist(),
        "medkit_w": p_medkit_w.round(3).tolist(),
        "primary_w": p_primary_w.round(3).tolist(),
        "melee_w": p_melee_w.round(3).tolist(),
    }


def write_3p_qc(path: Path, stage: str, eye_z: float, is_light: bool = False) -> None:
    msk.write_3p_qc(
        path=path,
        stage=stage,
        eye_z=eye_z,
        bodypart_names=cfg.BODYPARTS_3P,
        cdmaterials=cfg.CDMATERIALS_3P,
        vrd_rel="../shared/noel_correctives.vrd",
        jiggle_rel="../shared/jigglebone.qci",
        is_light=is_light,
        clean_jaw_close=cfg.CLEAN_JAW_CLOSE,
        illumposition=(0.0, 0.5, 34.0),
    )


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    clav_drop = float(os.environ.get("NOEL_CLAV_DROP", str(cfg.CLAVICLE_DROP_DEG)))
    print(f"=== [P1 Build 3P] NoelLapislazuli -> Zoey 126-Bone T-Pose (clav_drop={clav_drop:.1f}°) ===")

    meta = json.loads((cfg.ORIG_SRC_DIR / "noel_meta.json").read_text(encoding="utf-8"))
    data = np.load(cfg.ORIG_SRC_DIR / "noel_data.npz")
    z_shift = float(meta["z_shift_in"])

    # 1. 官方 68 骨基线与 T-Pose 目标骨架
    zoey_vb68, zoey_off_world = rpk.load_official_zoey_ref(drop_6_attachments=True)
    _, target_ref_world = rpk.build_ref_pose(
        zoey_vb68,
        pose_mode=cfg.POSE_MODE,
        arm_drop_deg=cfg.ARM_DROP_DEG,
        clavicle_drop_deg=clav_drop,
    )
    zoey_pel_y = float(zoey_off_world["ValveBiped.Bip01_Pelvis"][1, 3])

    # 2. 源骨骼坐标统一平移 (0, y_shift0, z_shift)
    raw_bones_pos = {b["name"]: np.array(b["pos_s1_in"], dtype=np.float64) for b in meta["bones"]}
    raw_th_mid_y = 0.5 * (float(raw_bones_pos["J_Bip_L_UpperLeg"][1]) + float(raw_bones_pos["J_Bip_R_UpperLeg"][1]))
    y_shift0 = zoey_pel_y - raw_th_mid_y
    print(f"  [Alignment] z_shift={z_shift:+.4f}\", y_shift0={y_shift0:+.4f}\" (Pelvis_Y -> {zoey_pel_y:.4f}\")")

    src_bpos: dict[str, np.ndarray] = {}
    for bn, p in raw_bones_pos.items():
        q = p.copy()
        q[1] += y_shift0  # z_shift already applied in pos_s1_in!
        src_bpos[bn] = q

    # 收集头发 21 链节点坐标
    hair_chains_pts: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for b in meta["bones"]:
        bn = b["name"]
        if bn.startswith("J_Sec_Hair"):
            cid = bn.split("_")[-1]
            hair_chains_pts[cid].append((bn, src_bpos[bn]))

    # 3. 加载并合并 Face + Body + Hair 三个源网格到统一顶点池（便于全模型共点权重统一）
    #    同时记住每个网格在统一池中的切片区间
    mesh_order = ("Face", "Body", "Hair")
    pos_parts, nrm_parts, uv_parts = [], [], []
    all_tris = []
    all_tmat_name: list[str] = []
    all_tbp: list[str] = []
    all_src_wdicts: list[dict[str, float]] = []
    all_vert_mesh: list[str] = []
    mesh_v_offsets: dict[str, int] = {}
    mesh_v_counts: dict[str, int] = {}

    # 读入 Body_00_SKIN 贴图检查三顶全透明纯废三角面
    from PIL import Image
    skin_mat_meta = next(m for m in meta["materials"] if "Body_00_SKIN" in m["name"])
    skin_img_arr = np.array(Image.open(cfg.ORIG_TEX_DIR / skin_mat_meta["image_file"]).convert("RGBA"))
    sH, sW, _ = skin_img_arr.shape

    v_off = 0
    hair_clean_stats = {}
    body_skin_dropped_tris = 0

    for mname in mesh_order:
        minfo = meta["meshes"][mname]
        p = data[f"{mname}__pos"].astype(np.float64).copy()
        p[:, 1] += y_shift0
        p[:, 2] += z_shift
        n = data[f"{mname}__nrm"].astype(np.float64).copy()
        uv = data[f"{mname}__uv"].astype(np.float64).copy()
        jidx = data[f"{mname}__jidx"]
        jwgt = data[f"{mname}__jwgt"]
        jnames = minfo["jnames"]
        tris = data[f"{mname}__tris"].astype(np.int32)
        tmat = data[f"{mname}__tmat"].astype(np.int32)
        mats = minfo["materials"]

        mesh_v_offsets[mname] = v_off
        mesh_v_counts[mname] = len(p)

        pos_parts.append(p)
        nrm_parts.append(n)
        uv_parts.append(uv)

        for vi in range(len(p)):
            wd: dict[str, float] = {}
            for k in range(jwgt.shape[1]):
                w = float(jwgt[vi, k])
                if w > 1e-6:
                    bn = jnames[int(jidx[vi, k])]
                    wd[bn] = wd.get(bn, 0.0) + w
            all_src_wdicts.append(wd)
            all_vert_mesh.append(mname)

        if mname == "Hair":
            h_keep, h_out_mat, hair_clean_stats = clean_hair_mesh_tris(p, tris, tmat, mats)
            for ti in np.flatnonzero(h_keep):
                all_tris.append(tris[ti] + v_off)
                all_tmat_name.append(h_out_mat[ti])
                all_tbp.append("hair_ears_tail")
        else:
            for ti in range(len(tris)):
                raw_mn = mats[int(tmat[ti])]
                tgt_mn, tgt_bp = SRC_MAT_MAP[raw_mn]
                if mname == "Body" and tgt_mn == "body":
                    # 剔除三顶全透明 (alpha < 128) 的纯废边面
                    tri_uv = uv[tris[ti]]
                    px = np.clip(np.round(np.mod(tri_uv[:, 0], 1.0) * (sW - 1)).astype(int), 0, sW - 1)
                    py = np.clip(np.round((1.0 - np.mod(tri_uv[:, 1], 1.0)) * (sH - 1)).astype(int), 0, sH - 1)
                    if np.all(skin_img_arr[py, px, 3] < 128):
                        body_skin_dropped_tris += 1
                        continue
                all_tris.append(tris[ti] + v_off)
                all_tmat_name.append(tgt_mn)
                all_tbp.append(tgt_bp)

        v_off += len(p)

    pos_all = np.vstack(pos_parts)
    nrm_all = np.vstack(nrm_parts)
    uv_all = np.vstack(uv_parts)
    tris_all = np.asarray(all_tris, dtype=np.int32)
    print(f"  [Clean] Hair={hair_clean_stats}, Body_skin_all3_trans_dropped={body_skin_dropped_tris}")

    # 收集大衣布料顶点供骨架测径
    coat_tri_idx = np.array([i for i, bp in enumerate(all_tbp) if bp == "coat"], dtype=np.int32)
    coat_vis = np.unique(tris_all[coat_tri_idx].ravel())
    coat_pos_s1 = pos_all[coat_vis]

    # 4. 构建严格 126 / 128 骨架
    nodes_126, rig_world, name_to_id, skel_extra = build_126_skeleton(
        zoey_vb68, target_ref_world, src_bpos, coat_pos_s1, hair_chains_pts
    )
    hair_src_wmap = skel_extra["hair_src_to_new_weights"]

    # 5. 构建基础源骨 -> 126 骨映射表
    base_map: dict[str, str] = {
        "J_Bip_C_Hips": "ValveBiped.Bip01_Pelvis",
        "J_Bip_C_Spine": "ValveBiped.Bip01_Spine",
        "J_Bip_C_Chest": "ValveBiped.Bip01_Spine1",
        "J_Bip_C_UpperChest": "ValveBiped.Bip01_Spine4",
        "J_Sec_L_Bust1": "ValveBiped.Bip01_Spine4",
        "J_Sec_L_Bust2": "ValveBiped.Bip01_Spine4",
        "J_Sec_R_Bust1": "ValveBiped.Bip01_Spine4",
        "J_Sec_R_Bust2": "ValveBiped.Bip01_Spine4",
        "J_Bip_C_Neck": "ValveBiped.Bip01_Neck1",
        "J_Bip_C_Head": "ValveBiped.Bip01_Head1",
        "J_Adj_L_FaceEye": "ValveBiped.Bip01_Head1",
        "J_Adj_R_FaceEye": "ValveBiped.Bip01_Head1",
        "J_Opt_C_Glasses_01": "ValveBiped.Bip01_Head1",
        "J_Opt_L_CatEar1_01": "ValveBiped.Bip01_Head1",
        "J_Opt_R_CatEar1_01": "ValveBiped.Bip01_Head1",
        "J_Opt_L_CatEar2_01": "noel_ear_l",
        "J_Opt_R_CatEar2_01": "noel_ear_r",
        "J_Opt_C_FoxTail1_01": "noel_tail_1",
        "J_Opt_C_FoxTail2_01": "noel_tail_2",
        "J_Opt_C_FoxTail3_01": "noel_tail_3",
        "J_Opt_C_FoxTail4_01": "noel_tail_4",
        "J_Opt_C_FoxTail5_01": "noel_tail_5",
    }
    for su, sl in (("L", "l"), ("R", "r")):
        base_map[f"J_Bip_{su}_Shoulder"] = f"ValveBiped.Bip01_{su}_Clavicle"
        base_map[f"J_Bip_{su}_UpperArm"] = f"ValveBiped.Bip01_{su}_UpperArm"
        base_map[f"J_Bip_{su}_LowerArm"] = f"ValveBiped.Bip01_{su}_Forearm"
        base_map[f"J_Bip_{su}_Hand"] = f"ValveBiped.Bip01_{su}_Hand"
        base_map[f"J_Bip_{su}_UpperLeg"] = f"ValveBiped.Bip01_{su}_Thigh"
        base_map[f"J_Bip_{su}_LowerLeg"] = f"ValveBiped.Bip01_{su}_Calf"
        # 双骨隔离足 IK：Foot & ToeBase 100% 绑定 noel_foot_l/r，官方 Bip01_L/R_Foot 严格 0 权
        base_map[f"J_Bip_{su}_Foot"] = f"noel_foot_{sl}"
        base_map[f"J_Bip_{su}_ToeBase"] = f"noel_foot_{sl}"
        for zf, s1, s2, s3 in (
            ("Finger0", "Thumb1", "Thumb2", "Thumb3"),
            ("Finger1", "Index1", "Index2", "Index3"),
            ("Finger2", "Middle1", "Middle2", "Middle3"),
            ("Finger3", "Ring1", "Ring2", "Ring3"),
            ("Finger4", "Little1", "Little2", "Little3"),
        ):
            base_map[f"J_Bip_{su}_{s1}"] = f"ValveBiped.Bip01_{su}_{zf}"
            base_map[f"J_Bip_{su}_{s2}"] = f"ValveBiped.Bip01_{su}_{zf}1"
            base_map[f"J_Bip_{su}_{s3}"] = f"ValveBiped.Bip01_{su}_{zf}2"

    # 短刘海 Hair_01..05 & 短侧翘 Hair_14..17 回流 Head1
    for cid in ("01", "02", "03", "04", "05", "14", "15", "16", "17"):
        for bn, _ in hair_chains_pts[cid]:
            base_map[bn] = "ValveBiped.Bip01_Head1"

    # 6. 顶点级权重映射：
    #    - 前臂旋前平滑拆分为 Forearm -> Ulna -> Wrist（最多占相邻 2 骨）
    #    - 锁骨外移配套 rebalance_clavicle_weight_to_spine4()
    #    - 02 帕累托宽均摊 Pelvis -> Spine4（跳过 Spine1/Spine2，Spine2 严格 0 权）
    #    - 大衣下摆 (bp_coat) 零腿权重绑至 8 链 noel_coat_r*/h* + 断崖清零
    kept_vis = np.unique(tris_all.ravel())
    coat_v_set = set(int(v) for v in coat_vis)
    pel_y = float(rig_world["ValveBiped.Bip01_Pelvis"][1, 3])
    sp_z0 = 39.20
    sp_z1 = 49.50

    la_l_x = float(rig_world["ValveBiped.Bip01_L_Forearm"][0, 3])
    hd_l_x = float(rig_world["ValveBiped.Bip01_L_Hand"][0, 3])
    cl_l_x = float(rig_world["ValveBiped.Bip01_L_Clavicle"][0, 3])
    cl_r_x = float(rig_world["ValveBiped.Bip01_R_Clavicle"][0, 3])
    ua_l_x = float(rig_world["ValveBiped.Bip01_L_UpperArm"][0, 3])
    ua_r_x = float(rig_world["ValveBiped.Bip01_R_UpperArm"][0, 3])

    def coat_az_weights(px: float, py: float, pz: float) -> dict[str, float]:
        """根据相对 Pelvis 方位角与高度 Z 计算 8 链对称护裙根/物理摆权重（最多 3 骨）。"""
        az = math.degrees(math.atan2(px, -(py - pel_y)))  # (-180, 180]
        # 8 个方位角：22.5, 67.5, 112.5, 157.5, -157.5, -112.5, -67.5, -22.5
        # 映射到连续环坐标 u ∈ [0, 8): u=0 对应 +22.5°, 步长 45°
        u = ((az - 22.5) % 360.0) / 45.0
        i0 = int(math.floor(u)) % 8
        i1 = (i0 + 1) % 8
        f = u - math.floor(u)
        w0, w1 = 1.0 - f, f

        # 高度分配：Z >= 33.4" 纯 root；Z ∈ [27.2", 33.4"] 平滑过渡 root -> hem；Z <= 27.2" 主 hem
        t_hem = smoothstep(33.4, 27.2, pz)
        # 为在 3 权重限制下绝对无缝：
        # 当 t_hem 很小时纯给 r_i0 / r_i1；当 t_hem 较大时，主链拆 r/h、次链按主相分配
        d_c: dict[str, float] = {}
        if t_hem <= 1e-4:
            if w0 > 1e-5:
                d_c[cfg.COAT_ROOT_BONES[i0]] = w0
            if w1 > 1e-5:
                d_c[cfg.COAT_ROOT_BONES[i1]] = w1
        elif t_hem >= 1.0 - 1e-4:
            if w0 > 1e-5:
                d_c[cfg.COAT_HEM_BONES[i0]] = w0
            if w1 > 1e-5:
                d_c[cfg.COAT_HEM_BONES[i1]] = w1
        else:
            # 保持最多 3 权重且光滑：主链分 r 和 h，次链走当前占优段（避免 4 权重截断断崖）
            if w0 >= w1:
                maj, mn, wm, wn = i0, i1, w0, w1
            else:
                maj, mn, wm, wn = i1, i0, w1, w0
            d_c[cfg.COAT_ROOT_BONES[maj]] = wm * (1.0 - t_hem)
            d_c[cfg.COAT_HEM_BONES[maj]] = wm * t_hem
            if wn > 1e-5:
                sec_bn = cfg.COAT_HEM_BONES[mn] if t_hem >= 0.5 else cfg.COAT_ROOT_BONES[mn]
                d_c[sec_bn] = wn
        return d_c

    vert_wdicts: list[dict[str, float]] = [{} for _ in range(len(pos_all))]
    for vi in kept_vis:
        src_d = all_src_wdicts[vi]
        p = pos_all[vi]
        d: dict[str, float] = defaultdict(float)

        for sbn, w in src_d.items():
            if w <= 1e-6:
                continue
            if sbn in hair_src_wmap:
                for nbn, fw in hair_src_wmap[sbn]:
                    d[nbn] += w * fw
            elif sbn in ("J_Bip_L_LowerArm", "J_Bip_R_LowerArm"):
                su = "L" if "_L_" in sbn else "R"
                # 沿前臂 X 进度 t ∈ [0, 1] 拆分至相邻最多 2 根前臂骨 (Forearm -> Ulna -> Wrist)
                t_fa = (abs(float(p[0])) - abs(la_l_x)) / max(abs(hd_l_x) - abs(la_l_x), 1e-4)
                t_fa = max(0.0, min(1.0, t_fa))
                if t_fa <= 0.45:
                    f_ul = smoothstep(0.10, 0.45, t_fa)
                    d[f"ValveBiped.Bip01_{su}_Forearm"] += w * (1.0 - f_ul)
                    d[f"ValveBiped.Bip01_{su}_Ulna"] += w * f_ul
                else:
                    f_wr = smoothstep(0.45, 0.85, t_fa)
                    d[f"ValveBiped.Bip01_{su}_Ulna"] += w * (1.0 - f_wr)
                    d[f"ValveBiped.Bip01_{su}_Wrist"] += w * f_wr
            elif sbn in base_map:
                d[base_map[sbn]] += w
            else:
                raise AssertionError(f"Unmapped source bone {sbn!r} at vert {vi}")

        # 锁骨外移配套：内侧胸口/衣领权重回流 Spine4
        if "ValveBiped.Bip01_L_Clavicle" in d or "ValveBiped.Bip01_R_Clavicle" in d:
            d = defaultdict(
                float,
                rpk.rebalance_clavicle_weight_to_spine4(p, dict(d), cl_l_x, cl_r_x, ua_l_x, ua_r_x),
            )

        # 02 手册帕累托宽均摊：仅对躯干核心骨合并做 Pelvis <-> Spine4 线性宽均摊（Spine2 严格 0 权）
        torso_mid = (
            d.pop("ValveBiped.Bip01_Spine", 0.0)
            + d.pop("ValveBiped.Bip01_Spine1", 0.0)
            + d.pop("ValveBiped.Bip01_Spine2", 0.0)
        )
        torso_sp4 = d.pop("ValveBiped.Bip01_Spine4", 0.0)
        if torso_mid > 1e-6:
            t_sp = smoothstep(sp_z0, sp_z1, float(p[2]))
            d["ValveBiped.Bip01_Spine4"] = torso_sp4 + torso_mid * t_sp
            d["ValveBiped.Bip01_Pelvis"] += torso_mid * (1.0 - t_sp)
        elif torso_sp4 > 1e-6:
            d["ValveBiped.Bip01_Spine4"] = torso_sp4

        # 大衣 (bp_coat) 零腿权重绑至 8 链护裙 VRD + 下游物理骨
        if int(vi) in coat_v_set:
            # 1) 无论高度如何，大衣布料绝对不允许残留任何大腿/小腿权重
            leg_w = 0.0
            for lb in LEG_BONES:
                leg_w += d.pop(lb, 0.0)
            pz = float(p[2])
            # 排除伸出袖子区域 (|X| > 11.5" 且 Z > 42")
            is_sleeve = abs(float(p[0])) > 11.0 and pz > 42.0
            if not is_sleeve and (pz < 42.5 or leg_w > 1e-6):
                # 下摆混合系数：Z <= 40.0" 为 1.0 (纯护裙), Z >= 42.5" 为 0.0 (严格不超 42.50" 铰链，零反撬!)
                f_coat = smoothstep(42.5, 40.0, pz)
                pel_w = d.pop("ValveBiped.Bip01_Pelvis", 0.0)
                pool = pel_w + leg_w
                if pool > 1e-6:
                    w_to_coat = pool * f_coat
                    w_to_pel = pool * (1.0 - f_coat)
                    if w_to_pel > 1e-6:
                        d["ValveBiped.Bip01_Pelvis"] += w_to_pel
                    if w_to_coat > 1e-6:
                        cw = coat_az_weights(float(p[0]), float(p[1]), pz)
                        for cbn, cval in cw.items():
                            d[cbn] += w_to_coat * cval
            elif leg_w > 1e-6:
                d["ValveBiped.Bip01_Pelvis"] += leg_w

        # 归一化
        s_tot = sum(v for v in d.values() if v > 1e-6)
        assert s_tot > 1e-6, f"Zero total weight at vert {vi}"
        vert_wdicts[vi] = {k: v / s_tot for k, v in d.items() if v > 1e-6}

    # 7. 大衣护裙权重断崖平滑（8 轮即清零 L1>=1.2 断崖，避免 20 轮过度扩散使左右前链 r0/r7 跨腿互串）
    coat_cliff_stats = msk.smooth_weight_cliffs(
        pos_all,
        tris_all,
        coat_tri_idx,
        vert_wdicts,
        bone_prefix="noel_coat_",
        iters=8,
        self_weight=0.50,
        l1_thresh=1.2,
        max_w=3,
        strict_prefix_only=True,
        forbidden_bones=LEG_BONES,
    )
    print(f"  [Coat Skirt Cliffs] {coat_cliff_stats}")
    assert coat_cliff_stats["cliffs_after"] == 0, f"Coat skirt cliffs remain: {coat_cliff_stats}"
    assert coat_cliff_stats["forbidden_leak_verts"] == 0, f"Coat skirt thigh/calf leak: {coat_cliff_stats}"

    # 7.5 双层衣同频权重同步（01 手册 §6.2）：
    # cloth_03 (蓝内层) 与 cloth_04 (棕色斜腰带) 紧贴 cloth_01 (白外袍, 间距仅 0.16"~0.31")，
    # 在 Z < 45" 弯曲区将 cloth_03 / cloth_04 顶点权重直接空间同步至最近 cloth_01 外袍顶点，
    # 彻底消除深蹲折腰时内衬顶穿外袍露蓝块！
    c1_tris = [i for i, m in enumerate(all_tmat_name) if m == "cloth_01"]
    c34_tris = [i for i, m in enumerate(all_tmat_name) if m in ("cloth_03", "cloth_04")]
    c1_vis = np.unique(tris_all[c1_tris].ravel())
    c34_vis = np.unique(tris_all[c34_tris].ravel())
    c1_torso_vis = c1_vis[(pos_all[c1_vis, 2] < 44.5) & (np.abs(pos_all[c1_vis, 0]) < 12.0)]
    c1_pts = pos_all[c1_torso_vis]
    synced_c34 = 0
    for vi in c34_vis:
        if pos_all[vi, 2] < 43.0 and abs(pos_all[vi, 0]) < 12.0:
            dists = np.linalg.norm(c1_pts - pos_all[vi][None, :], axis=1)
            # 反距离加权混合最近 3 个外袍顶点权重（保绝对光滑且同频！）
            k_nn = np.argsort(dists)[:3]
            if dists[k_nn[0]] < 1.5:
                acc = defaultdict(float)
                wsum = 0.0
                for j in k_nn:
                    iw = 1.0 / max(float(dists[j]), 0.05)
                    wsum += iw
                    for bn, bw in vert_wdicts[int(c1_torso_vis[j])].items():
                        acc[bn] += iw * bw
                items = sorted(acc.items(), key=lambda x: -x[1])[:3]
                stot = sum(v for _, v in items)
                if stot > 1e-8:
                    vert_wdicts[int(vi)] = {k: v / stot for k, v in items}
                    synced_c34 += 1
    print(f"  [Dual-Layer Sync] Synced {synced_c34} cloth_03/04 verts to cloth_01 outer shell weights.")

    # 硬断言：所有 bp_coat 顶点绝对零 Thigh/Calf 权重，全模型零 Spine2 与官方 Foot 权重
    for vi in coat_vis:
        bad_leg = {k: v for k, v in vert_wdicts[vi].items() if k in LEG_BONES and v > 1e-6}
        assert not bad_leg, f"Coat vert {vi} has leg weight: {bad_leg}"

    # 8. 3 权重截断归一化 + 跨 6 个 BodyPart 共点权重统一
    sp2_id = name_to_id["ValveBiped.Bip01_Spine2"]
    fl_id = name_to_id["ValveBiped.Bip01_L_Foot"]
    fr_id = name_to_id["ValveBiped.Bip01_R_Foot"]
    vert_links: dict[int, list[tuple[int, float]]] = {}
    for vi in kept_vis:
        lk = msk.truncate_and_norm_links(vert_wdicts[vi], name_to_id, max_w=3)
        for bid, w in lk:
            assert bid != sp2_id, f"Spine2 nonzero weight at vert {vi}"
            assert bid not in (fl_id, fr_id), f"Official Foot nonzero weight at vert {vi}"
        vert_links[int(vi)] = lk

    # 9. 面部专项：口腔闭嘴退让 (+0.22") + 正面 85% 球面法线 + 22 帧纯净 VTA
    f_off = mesh_v_offsets["Face"]
    f_cnt = mesh_v_counts["Face"]
    f_tris_global = [i for i, bp in enumerate(all_tbp) if bp == "face"]
    mouth_tris_global = [i for i in f_tris_global if all_tmat_name[i] == "mouth"]
    face_skin_tris_global = [i for i in f_tris_global if all_tmat_name[i] == "face"]
    iris_tris_global = [i for i in f_tris_global if all_tmat_name[i] == "eye_iris"]

    mouth_vis = np.unique(tris_all[mouth_tris_global].ravel())
    face_skin_vis = np.unique(tris_all[face_skin_tris_global].ravel())
    iris_vis = np.unique(tris_all[iris_tris_global].ravel())

    lip_vis = face_skin_vis[
        (np.abs(pos_all[face_skin_vis, 0]) < 1.3)
        & (pos_all[face_skin_vis, 2] > 57.0)
        & (pos_all[face_skin_vis, 2] < 58.2)
        & (pos_all[face_skin_vis, 1] < pel_y - 2.0)
    ]
    gap_before = float(pos_all[mouth_vis, 1].min() - pos_all[lip_vis, 1].min())
    oral_retreat_in = 0.22
    pos_all[mouth_vis, 1] += oral_retreat_in
    gap_after = float(pos_all[mouth_vis, 1].min() - pos_all[lip_vis, 1].min())
    print(f"  [Oral Retreat] gap {gap_before:+.3f}\" -> {gap_after:+.3f}\" (retreat +{oral_retreat_in:.2f}\")")
    assert gap_after >= 0.50, f"Oral closed clearance < 0.50\": {gap_after:.3f}\""

    # 脸部正面 85% 球面法线平滑（仅作用于 Face_00_SKIN，防鼻梁与面颊硬阴影）
    sphere_c = src_bpos["J_Bip_C_Head"] + np.array([0.0, -0.30, 1.40])
    for vi in face_skin_vis:
        sn = pos_all[vi] - sphere_c
        slen = float(np.linalg.norm(sn))
        if slen > 1e-6:
            sn /= slen
            bl = 0.15 * nrm_all[vi] + 0.85 * sn
            nrm_all[vi] = bl / max(float(np.linalg.norm(bl)), 1e-12)

    # 在最终位置上统一跨 6 块共点权重（硬断言 diff_w == 0）
    unified_clusters = msk.unify_coincident_weights(pos_all, set(int(v) for v in kept_vis), vert_links, max_w=3)
    print(f"  [Coincident Weights] Unified {unified_clusters} clusters -> diff_w == 0 PASS")

    # 构造 bp_face 22 帧纯净 VTA（严格使用 Face 本地索引 0..f_cnt-1）
    f_pos0 = pos_all[f_off : f_off + f_cnt].copy()
    f_nrm0 = nrm_all[f_off : f_off + f_cnt].copy()
    is_mouth_f = np.zeros(f_cnt, dtype=bool)
    is_mouth_f[mouth_vis - f_off] = True
    is_eye_l_f = np.zeros(f_cnt, dtype=bool)
    is_eye_r_f = np.zeros(f_cnt, dtype=bool)
    for gv in iris_vis:
        lv = int(gv) - f_off
        if pos_all[gv, 0] >= 0.0:
            is_eye_l_f[lv] = True
        else:
            is_eye_r_f[lv] = True

    # 识别所有脸-颈接缝顶点（Z < 56.55" 或与 Body 顶点共点重合）
    b_off = mesh_v_offsets["Body"]
    b_cnt = mesh_v_counts["Body"]
    body_pts = pos_all[b_off : b_off + b_cnt]
    body_keys = {
        (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
        for p in body_pts
        if p[2] > 55.0
    }
    neck_zero_mask = np.zeros(f_cnt, dtype=bool)
    for lv in range(f_cnt):
        p = f_pos0[lv]
        k3 = (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
        if p[2] < 56.55 or k3 in body_keys:
            neck_zero_mask[lv] = True

    eye_l_piv = src_bpos["J_Adj_L_FaceEye"].copy()
    eye_r_piv = src_bpos["J_Adj_R_FaceEye"].copy()
    vta_frames, vta_stats = build_22_frame_vta(
        f_pos0,
        f_nrm0,
        data["Face__morph_dp"],
        meta["meshes"]["Face"]["morph_names"],
        is_mouth_f,
        is_eye_l_f,
        is_eye_r_f,
        eye_l_piv,
        eye_r_piv,
        oral_retreat_in,
        neck_zero_mask,
    )
    print(f"  [VTA Bake] 22 frames PASS, neck_zero_verts={int(neck_zero_mask.sum())}, neck_max_disp={vta_stats['_neck_seam_max_disp']}")

    # 10. 非 Zoey 58 骨零 Delta 铁律 & 站姿静态体检
    ref_full_world, zd_stats = rpk.build_zero_delta_ref_with_secondary(nodes_126, rig_world, target_ref_world)
    print(
        f"  [Zero-Delta] all_126 max_rot={zd_stats['max_rot_diff_rad']:.2e} rad, "
        f"58_sec max_pos={zd_stats['max_sec_pos_in']:.2e}\", max_rot={zd_stats['max_sec_rot_rad']:.2e} rad"
    )
    standing_diag = rpk.diagnose_standing_rig(rig_world, zoey_off_world, verbose=True)

    # 11. 清理旧 pre_p4_jiggle 备份（防旧骨架回滚覆盖）
    pre_p4 = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4.exists():
        shutil.rmtree(pre_p4)

    for d in (cfg.SHARED_DIR, cfg.QC_DIR, cfg.QA_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 12. 写出骨架、碰撞体、31 挂点、本地序列 QCI 与 6 块固定 $body SMD + VTA
    eye_center_w = 0.5 * (pos_all[iris_vis[pos_all[iris_vis, 0] > 0]].mean(axis=0) + pos_all[iris_vis[pos_all[iris_vis, 0] < 0]].mean(axis=0))
    eye_z_real = float(0.5 * (eye_l_piv[2] + eye_r_piv[2]))
    mouth_center_w = np.array([0.0, float(pos_all[lip_vis, 1].min()), float(pos_all[lip_vis, 2].mean())], dtype=np.float64)

    rpk.write_skeleton_smd(cfg.SHARED_DIR / "ref.smd", nodes_126, ref_full_world)
    rpk.write_skeleton_smd(cfg.SHARED_DIR / "proportions.smd", nodes_126, rig_world)
    msk.write_definebones_qci(cfg.SHARED_DIR / "DefineBones.qci", nodes_126, rig_world, header_comment="// NoelLapislazuli 126-bone hierarchy")
    rpk.adapt_physics_smd(cfg.SHARED_DIR / "survivor_teenangst_physics.smd", rig_world)
    att_rep = write_custom_attachment_qci(cfg.SHARED_DIR / "attachment.qci", rig_world, eye_center_w, mouth_center_w)

    anim_qci_raw = (cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci").read_text(encoding="utf-8")
    anim_qci_patched = rpk.patch_ragdoll_upperarm_constraints(anim_qci_raw, pose_mode=cfg.POSE_MODE, arm_drop_deg=cfg.ARM_DROP_DEG)
    (cfg.QC_DIR / "animation_zoey.qci").write_text(anim_qci_patched, encoding="utf-8")
    shutil.copy2(cfg.DEV_SHARED_SEQUENCES / "animation_teenangst_light.qci", cfg.QC_DIR / "animation_teenangst_light.qci")

    msk.sync_qc_templates_and_anims(
        shared_dir=cfg.SHARED_DIR,
        anims_dir=cfg.ANIMS_DIR,
        light_anims_dir=cfg.LIGHT_ANIMS_DIR,
        valid_bone_names=set(name_to_id.keys()),
        ref_world=ref_full_world,
        nodes=nodes_126,
        qc_templates_dir=cfg.DEV_SHARED_QC_TEMPLATES,
        sequences_dir=cfg.DEV_SHARED_SEQUENCES,
    )
    write_3p_qc(cfg.QC_DIR / "survivor_teenangst_base.qc", stage="base", eye_z=eye_z_real, is_light=False)

    # 写出 6 块零减面 SMD
    bp_reports = {}
    total_tris_out = 0
    for bp_name in cfg.BODYPARTS_3P:
        bp_tis = [i for i, b in enumerate(all_tbp) if b == bp_name]
        if bp_name == "face":
            morder = {"face": 0, "mouth": 1, "eyewhite": 2, "eye_iris": 3, "face_brow": 4, "face_eyeline": 5}
            bp_tis.sort(key=lambda ti: morder[all_tmat_name[ti]])
        tris_data = []
        for ti in bp_tis:
            verts3 = []
            for c in range(3):
                vi = int(tris_all[ti, c])
                lk = vert_links[vi]
                verts3.append((lk[0][0], pos_all[vi], nrm_all[vi], uv_all[vi], lk))
            tris_data.append((all_tmat_name[ti], verts3))
        rep = msk.write_bodypart_smd(cfg.SHARED_DIR / f"bp_{bp_name}.smd", nodes_126, rig_world, tris_data)
        assert rep["est_verts"] < 65535, f"BodyPart {bp_name} exceeds 16-bit vertex limit!"
        bp_reports[bp_name] = rep
        total_tris_out += rep["tris"]
        print(f"  [SMD] bp_{bp_name}.smd: tris={rep['tris']:5d}, est_verts={rep['est_verts']:5d}, mats={rep['mats']}")

    msk.write_vta(cfg.SHARED_DIR / "bp_face.vta", nodes_126, rig_world, vta_frames)

    z_min_final = float(pos_all[kept_vis, 2].min())
    report = {
        "bones": len(nodes_126),
        "clavicle_drop_deg": clav_drop,
        "clavicle_adjust": skel_extra["clavicle_adjust"],
        "total_tris": total_tris_out,
        "z_min_final_in": round(z_min_final, 4),
        "eye_z_in": round(eye_z_real, 4),
        "pelvis_y_in": round(pel_y, 4),
        "y_shift0_in": round(y_shift0, 4),
        "oral_gap_before_in": round(gap_before, 4),
        "oral_gap_after_in": round(gap_after, 4),
        "hair_clean_stats": hair_clean_stats,
        "body_skin_dropped_tris": body_skin_dropped_tris,
        "coat_cliff_stats": coat_cliff_stats,
        "coat_chains": skel_extra["coat_chains"],
        "hair_resample": skel_extra["hair_resample"],
        "unified_coincident_clusters": unified_clusters,
        "zero_delta": zd_stats,
        "attachments_world": att_rep,
        "bodyparts": bp_reports,
        "vta_stats": vta_stats,
        "standing_diag_static": standing_diag,
    }
    (cfg.QA_DIR / "p1_3p_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== [P1 Build 3P] DONE: {len(nodes_126)} bones, {total_tris_out:,} tris, z_min={z_min_final:.4f}\" ===")


if __name__ == "__main__":
    main()
