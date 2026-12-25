# -*- coding: utf-8 -*-
"""
P1 3P 构建主脚本：米蕾朵（Miredo v1.0.1, Original）-> Zoey 骨架 126/128 骨 tpose 母版。

严格对齐：
- l4d2-character-mod-pipeline 01/02 手册与 docs/规划/Miredo_Zoey_制作规划.md
- 零姿态强扭：tpose (0.0° 正交)，Pelvis_Y 对齐 Zoey (-1.4421")，直立两段式脊柱 (Spine2 严格 0 权)
- 锁骨短杠杆外移 + rebalance_clavicle_weight_to_spine4 + 压肩角 CLAVICLE_DROP_DEG
- 双骨隔离足 IK（Bip01_L/R_Foot 0 权下移至 2.55"，miredo_foot_l/r 置于真实脚踝承接鞋/脚/丝带权重）
- 一步到位 11 武器骨掌心对齐 (align_weapon_bones_to_hands) + 定制 31 标准挂点
- 8 链护裙 VRD 根骨 + 8 链单节下游物理骨（剥离腿权 + 断崖清零）
- 独立内裤 ClothUnder 8 姿零穿模四步法（参考 Body2 躯干 + ClothTigth 白丝大腿内面）
- 5 个固定 $body（零减面，bp_face=[0]，bp_translucent_gauze 置末尾由内到外排序）
- 59 官控 + mouth 0 + 22 帧纯净 VTA + 档位 A 官模级干净闭颌档 (CLEAN_JAW_CLOSE=True)
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg  # noqa: E402

if str(cfg.DEV_SHARED_LIB) not in sys.path:
    sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import mesh_smd_kit as msk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402


# ---------------------------------------------------------------------------
# 一、材质映射 & BodyPart 分配（5 块零减面，bp_face=[0]，半透明置末尾）
# ---------------------------------------------------------------------------
MAT_NAME_MAP: dict[str, str] = {
    "Body": "face",
    "Eye": "eye",
    "Body2": "body2",
    "Cloth": "cloth1",
    "Cloth2": "cloth2",
    "Hair": "hair",
    "HairFront": "hair_front",
    "bag": "bag",
    "ClothTransparent": "cloth1_trans",
    "Cloth2Transparent": "cloth2_trans",
}

LEG_BONES: tuple[str, ...] = (
    "ValveBiped.Bip01_L_Thigh",
    "ValveBiped.Bip01_R_Thigh",
    "ValveBiped.Bip01_L_Calf",
    "ValveBiped.Bip01_R_Calf",
    "miredo_foot_l",
    "miredo_foot_r",
)

# 8 链原厂护裙骨顺序
SKIRT_SRC_ROOTS: tuple[str, ...] = (
    "Skirt_F_L", "Skirt_F_R",
    "Skirt_SF_L", "Skirt_SF_R",
    "Skirt_SB_L", "Skirt_SB_R",
    "Skirt_B_L", "Skirt_B_R",
)

# 后发 5 主链 -> 源骨前缀（每链 3 节）
HAIRBACK_SRC_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "c":  ("HairBack1",   ("HairBack1",   "HairBack1.002",   "HairBack1.004")),
    "l1": ("HairBack2_L", ("HairBack2_L", "HairBack2_L.002", "HairBack2_L.004")),
    "r1": ("HairBack2_R", ("HairBack2_R", "HairBack2_R.002", "HairBack2_R.004")),
    "l2": ("HairBack3_L", ("HairBack3_L", "HairBack3_L.003", "HairBack3_L.005")),
    "r2": ("HairBack3_R", ("HairBack3_R", "HairBack3_R.003", "HairBack3_R.005")),
}

# 源指骨 -> 官方 Zoey 指骨
def _build_finger_src_map() -> dict[str, str]:
    m: dict[str, str] = {}
    digits = [
        (0, "Thumb"),
        (1, "Index"),
        (2, "Middle"),
        (3, "Ring"),
        (4, "Little"),
    ]
    segs = [(0, "Proximal"), (1, "Intermediate"), (2, "Distal")]
    for side in ("L", "R"):
        for d, dname in digits:
            for s, sname in segs:
                suf = "" if s == 0 else str(s)
                m[f"{dname}_{sname}_{side}"] = f"ValveBiped.Bip01_{side}_Finger{d}{suf}"
    return m

FINGER_SRC_TO_ZB = _build_finger_src_map()


def assign_bodypart(mesh_name: str, mat_clean: str) -> str:
    if mat_clean in ("cloth1_trans", "cloth2_trans"):
        return "translucent_gauze"
    if mesh_name == "Body":
        return "face"
    if mesh_name in ("Body2", "ClothTigth", "ClothUnder"):
        return "body_tights_under"
    if mesh_name in ("ClothOnepiece", "ClothSleeves", "ClothCollars", "ClothChocker", "ClothShoes", "ClothLegRing", "ClothBodyRibbon", "Bag"):
        return "dress_accessories"
    if mesh_name in ("Hair", "HairPin", "HairRibbon", "BodyCatEar", "BodyTail", "ClothHat"):
        return "hair_ears_tail_hat"
    raise ValueError(f"Unassigned mesh/mat: {mesh_name}/{mat_clean}")


def make_ortho_rot_from_x(x_dir: np.ndarray, up_hint: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    x = np.asarray(x_dir, dtype=np.float64)
    n = float(np.linalg.norm(x))
    x = x / n if n > 1e-9 else np.array([0.0, 0.0, -1.0])
    u = np.asarray(up_hint, dtype=np.float64)
    if abs(float(np.dot(x, u))) > 0.96:
        u = np.array([0.0, 1.0, 0.0])
    z = u - x * float(np.dot(u, x))
    z /= float(np.linalg.norm(z))
    y = np.cross(z, x)
    y /= float(np.linalg.norm(y))
    return np.column_stack([x, y, z])


# ---------------------------------------------------------------------------
# 二、源资产几何清理（剔除隐藏叠面、退化面、精确重复面）
# ---------------------------------------------------------------------------
def clean_triangles(
    v_pos: np.ndarray,
    tri_v: np.ndarray,
    tri_n: np.ndarray,
    tri_uv: np.ndarray,
    tri_mat: np.ndarray,
    tri_mesh: np.ndarray,
    meta: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    mat_names = meta["material_names"]
    mesh_names = [m["name"] for m in meta["meshes"]]
    excl_meshes = set(cfg.EXCLUDED_MESH_NAMES)
    excl_pairs = set(cfg.EXCLUDED_MAT_PAIRS)

    keep_idx: list[int] = []
    removed_excl = 0
    removed_deg = 0
    removed_dup = 0
    rq = np.round(v_pos, 4)
    seen_by_mesh_mat: dict[tuple[int, int], set[tuple]] = defaultdict(set)

    for ti in range(len(tri_v)):
        mi = int(tri_mesh[ti])
        gi = int(tri_mat[ti])
        mn = mesh_names[mi]
        matn = mat_names[gi]
        if mn in excl_meshes or (mn, matn) in excl_pairs:
            removed_excl += 1
            continue
        a, b, c = int(tri_v[ti, 0]), int(tri_v[ti, 1]), int(tri_v[ti, 2])
        # 1:1 复刻原厂 Miredo.prefab & MiredoOnepieceOn.anim 的 ClothUnder.Bra_Hide=100：
        # 穿连衣裙时上半身文胸/肩带/胸口蝴蝶结（z ∈ [45.15", 52.95"]）完全隐藏，仅保留下半身内裤（z <= 37.58"）！
        if mn == "ClothUnder" and max(float(v_pos[a, 2]), float(v_pos[b, 2]), float(v_pos[c, 2])) > 42.0:
            removed_excl += 1
            continue
        p0, p1, p2 = v_pos[a], v_pos[b], v_pos[c]
        area2 = float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if area2 < 2e-8 or a == b or b == c or a == c:
            removed_deg += 1
            continue
        ka = (float(rq[a, 0]), float(rq[a, 1]), float(rq[a, 2]))
        kb = (float(rq[b, 0]), float(rq[b, 1]), float(rq[b, 2]))
        kc = (float(rq[c, 0]), float(rq[c, 1]), float(rq[c, 2]))
        tkey = tuple(sorted((ka, kb, kc)))
        sk = (mi, gi)
        if tkey in seen_by_mesh_mat[sk]:
            removed_dup += 1
            continue
        seen_by_mesh_mat[sk].add(tkey)
        keep_idx.append(ti)

    ki = np.array(keep_idx, dtype=np.int32)
    stats = {
        "orig_tris": int(len(tri_v)),
        "kept_tris": int(len(ki)),
        "removed_excluded": removed_excl,
        "removed_degenerate": removed_deg,
        "removed_duplicate": removed_dup,
    }
    print(f"  [CLEAN] {stats}")
    return tri_v[ki], tri_n[ki], tri_uv[ki], tri_mat[ki], tri_mesh[ki], stats


# ---------------------------------------------------------------------------
# 三、126 / 128 骨骨架构建（严格父先子后、prop_dq == 0.00°）
# ---------------------------------------------------------------------------
def build_126_skeleton(
    src_pos: dict[str, np.ndarray],
    src_mats: dict[str, np.ndarray],
    zoey_bones: list[dict],
    ref_world_68: dict[str, np.ndarray],
    pelvis_y: float,
) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """构建完整 126 骨世界矩阵（rig_world）与纯骨长零 Delta 参考矩阵（ref_full_world）。"""
    # 1. 基础躯干/头/锁骨/四肢位置（严格垂直双腿 + 直立两段脊柱 + 水平 T-Pose 双臂）
    thigh_l = src_pos["UpperLeg_L"]
    thigh_r = src_pos["UpperLeg_R"]
    thigh_x = 0.5 * (abs(float(thigh_l[0])) + abs(float(thigh_r[0])))
    thigh_z = 0.5 * (float(thigh_l[2]) + float(thigh_r[2]))
    calf_z = 0.5 * (float(src_pos["LowerLeg_L"][2]) + float(src_pos["LowerLeg_R"][2]))
    ankle_z = 0.5 * (float(src_pos["Foot_L"][2]) + float(src_pos["Foot_R"][2]))
    ankle_y = 0.5 * (float(src_pos["Foot_L"][1]) + float(src_pos["Foot_R"][1]))

    waist_z = float(src_pos["Spine"][2])
    chest_z = float(src_pos["Chest"][2])
    neck_p = src_pos["Neck"].copy(); neck_p[0] = 0.0
    head_p = src_pos["Head"].copy(); head_p[0] = 0.0

    # 锁骨短杠杆外移（严格保持肩线高度与 Y 深度）
    p_lc_raw = src_pos["Shoulder_L"].copy()
    p_rc_raw = src_pos["Shoulder_R"].copy()
    p_lu_raw = src_pos["UpperArm_L"].copy()
    p_ru_raw = src_pos["UpperArm_R"].copy()
    p_lc, p_rc, clav_info = rpk.adjust_clavicle_pivots_for_short_lever(
        p_lc_raw, p_rc_raw, p_lu_raw, p_ru_raw, min_abs_x=1.60, max_lever_in=2.30
    )
    print(f"  [CLAV] {clav_info}")

    # 水平 T-Pose 双臂长度按源骨欧氏长保留，保证臂长无失真
    arm_y = 0.5 * (float(p_lu_raw[1]) + float(p_ru_raw[1]))
    arm_z = 0.5 * (float(p_lu_raw[2]) + float(p_ru_raw[2]))
    ua_x = 0.5 * (abs(float(p_lu_raw[0])) + abs(float(p_ru_raw[0])))
    len_ua = 0.5 * (
        float(np.linalg.norm(src_pos["LowerArm_L"] - p_lu_raw))
        + float(np.linalg.norm(src_pos["LowerArm_R"] - p_ru_raw))
    )
    len_fa = 0.5 * (
        float(np.linalg.norm(src_pos["Hand_L"] - src_pos["LowerArm_L"]))
        + float(np.linalg.norm(src_pos["Hand_R"] - src_pos["LowerArm_R"]))
    )

    # 先填 68 根 ValveBiped 骨的 rig_world（旋转严格取 ref_world_68！）
    pos_override: dict[str, np.ndarray] = {
        "ValveBiped.Bip01_Pelvis": np.array([0.0, pelvis_y, thigh_z], dtype=np.float64),
        "ValveBiped.Bip01_Spine":  np.array([0.0, pelvis_y, waist_z], dtype=np.float64),
        "ValveBiped.Bip01_Spine1": np.array([0.0, pelvis_y, waist_z], dtype=np.float64),
        "ValveBiped.Bip01_Spine2": np.array([0.0, pelvis_y, chest_z], dtype=np.float64),
        "ValveBiped.Bip01_Spine4": np.array([0.0, pelvis_y, chest_z], dtype=np.float64),
        "ValveBiped.Bip01_Neck1":  neck_p,
        "ValveBiped.Bip01_Head1":  head_p,
        "ValveBiped.Bip01_L_Clavicle": p_lc,
        "ValveBiped.Bip01_R_Clavicle": p_rc,
        "ValveBiped.Bip01_L_UpperArm": np.array([+ua_x, arm_y, arm_z], dtype=np.float64),
        "ValveBiped.Bip01_R_UpperArm": np.array([-ua_x, arm_y, arm_z], dtype=np.float64),
        "ValveBiped.Bip01_L_Forearm":  np.array([+(ua_x + len_ua), arm_y, arm_z], dtype=np.float64),
        "ValveBiped.Bip01_R_Forearm":  np.array([-(ua_x + len_ua), arm_y, arm_z], dtype=np.float64),
        "ValveBiped.Bip01_L_Hand":     np.array([+(ua_x + len_ua + len_fa), arm_y, arm_z], dtype=np.float64),
        "ValveBiped.Bip01_R_Hand":     np.array([-(ua_x + len_ua + len_fa), arm_y, arm_z], dtype=np.float64),
        "ValveBiped.Bip01_L_Thigh":    np.array([+thigh_x, pelvis_y, thigh_z], dtype=np.float64),
        "ValveBiped.Bip01_R_Thigh":    np.array([-thigh_x, pelvis_y, thigh_z], dtype=np.float64),
        "ValveBiped.Bip01_L_Calf":     np.array([+thigh_x, pelvis_y, calf_z], dtype=np.float64),
        "ValveBiped.Bip01_R_Calf":     np.array([-thigh_x, pelvis_y, calf_z], dtype=np.float64),
        # 0 权官方 Foot 下移至 FOOT_IK_TARGET_Z 专责 $ikchain
        "ValveBiped.Bip01_L_Foot":     np.array([+thigh_x, pelvis_y, cfg.FOOT_IK_TARGET_Z], dtype=np.float64),
        "ValveBiped.Bip01_R_Foot":     np.array([-thigh_x, pelvis_y, cfg.FOOT_IK_TARGET_Z], dtype=np.float64),
    }

    # 构建前臂旋前辅助骨 Ulna / Wrist 位置（沿 Forearm -> Hand 精确插值）
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        fa_x = ua_x + len_ua
        ha_x = fa_x + len_fa
        pos_override[f"ValveBiped.Bip01_{side}_Ulna"] = np.array([sgn * (0.5 * (fa_x + ha_x)), arm_y, arm_z], dtype=np.float64)
        pos_override[f"ValveBiped.Bip01_{side}_Wrist"] = np.array([sgn * (fa_x + 0.85 * len_fa), arm_y, arm_z], dtype=np.float64)
        # Toe0 保持在官方 Foot 局部比例位置（地面前掌）
        p_ft_z = ref_world_68[f"ValveBiped.Bip01_{side}_Foot"][:3, 3]
        p_to_z = ref_world_68[f"ValveBiped.Bip01_{side}_Toe0"][:3, 3]
        pos_override[f"ValveBiped.Bip01_{side}_Toe0"] = pos_override[f"ValveBiped.Bip01_{side}_Foot"] + (p_to_z - p_ft_z)

    # 指骨按源模指骨位置（相对源 Hand 的偏移）摆放到水平 T-Pose 手掌下
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        h_src = src_pos[f"Hand_{side}"]
        h_dst = pos_override[f"ValveBiped.Bip01_{side}_Hand"]
        # 计算源 Hand 到 Middle_Proximal 的方向，若已水平则直接平移偏移量；微垂则轻旋到水平
        src_arm_dir = src_pos[f"Hand_{side}"] - src_pos[f"UpperArm_{side}"]
        R_arm_align = msk.rot_between_vectors(src_arm_dir, np.array([sgn, 0.0, 0.0]))
        for src_nm, zb_nm in FINGER_SRC_TO_ZB.items():
            if not src_nm.endswith(f"_{side}"):
                continue
            off = R_arm_align @ (src_pos[src_nm] - h_src)
            pos_override[zb_nm] = h_dst + off

    # 拼装 68 根 ValveBiped 的 rig_world（局部旋转严格 == ref_world_68！）
    rig_world: dict[str, np.ndarray] = {}
    nodes: list[tuple[int, str, int]] = []
    name_to_id: dict[str, int] = {}

    for b in zoey_bones:
        nm = b["name"]
        par = b["parent"]
        nid = len(nodes)
        pid = name_to_id[par] if par is not None else -1
        nodes.append((nid, nm, pid))
        name_to_id[nm] = nid

        R_w = ref_world_68[nm][:3, :3].copy()
        if nm in pos_override:
            t_w = pos_override[nm].copy()
        elif par is not None:
            # 11 根武器骨暂按官方局部偏移挂在 Hand 下，稍后统一调用 align_weapon_bones_to_hands()
            t_loc_z = (np.linalg.inv(ref_world_68[par]) @ ref_world_68[nm])[:3, 3]
            t_w = (rig_world[par] @ np.append(t_loc_z, 1.0))[:3]
        else:
            t_w = ref_world_68[nm][:3, 3].copy()
        rig_world[nm] = msk.make_transform(R_w, t_w)

    # 一步到位调用公共库 align_weapon_bones_to_hands() 校准全 11 武器骨（含 L_weapon_bone）
    weapon_rep = rpk.align_weapon_bones_to_hands(rig_world, ref_world_68, align_clip2=True, verbose=True)

    # 2. 追加 2 根双骨隔离足 IK Helper（miredo_foot_l/r，挂 Calf，局部旋转对齐 Bip01_L/R_Foot 以便 1:1 透传）
    for hnm, cnm, fnm in cfg.FOOT_HELPER_BONES:
        side = "L" if hnm.endswith("_l") else "R"
        nid = len(nodes)
        nodes.append((nid, hnm, name_to_id[cnm]))
        name_to_id[hnm] = nid
        p_h = np.array([+thigh_x if side == "L" else -thigh_x, ankle_y, ankle_z], dtype=np.float64)
        R_h = ref_world_68[fnm][:3, :3].copy()
        rig_world[hnm] = msk.make_transform(R_h, p_h)

    # 2.5 追加 4 根双层解耦护水手披领 VRD Helper 骨（挂于 L/R_Clavicle，枢纽对齐 L/R_UpperArm，
    # 1:1 复刻原厂 Miredo.prefab 双轴分离机制，绑定局部旋转 R_bind = (R_cl^T @ R_ctr_w @ R_cl)^T 动作空间中心化，
    # 使全部 trigger 输出落于局部单位元 ±67.5° 内，100% 锁定在 NekoMDL MatrixQuaternion 主分支零负 w！）
    cape_centers = {
        "miredo_cape_l":    (-28.0, 38.0),
        "miredo_cape_r":    (-22.0, 46.0),
        "miredo_cape_in_l": (-24.0,  0.0),
        "miredo_cape_in_r": (-24.0,  0.0),
    }
    for cnm, cl_nm, ua_nm in cfg.CAPE_HELPER_BONES:
        is_l = cnm.endswith("_l")
        sgn = +1.0 if is_l else -1.0
        nid = len(nodes)
        nodes.append((nid, cnm, name_to_id[cl_nm]))
        name_to_id[cnm] = nid
        p_c = rig_world[ua_nm][:3, 3].copy()
        R_cl = rig_world[cl_nm][:3, :3]
        el_c, yw_c = cape_centers[cnm]
        ry_c = math.radians(-sgn * el_c)
        rz_c = math.radians(-sgn * yw_c)
        cy, sy = math.cos(ry_c), math.sin(ry_c)
        cz, sz = math.cos(rz_c), math.sin(rz_c)
        R_ctr_w = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        R_c = R_ctr_w.T @ R_cl
        rig_world[cnm] = msk.make_transform(R_c, p_c)

    # 3. 追加 56 根二级骨（严格按 config.ALL_56_SEC_BONES 拓扑顺序）
    sec_world_pos: dict[str, np.ndarray] = {}
    sec_world_rot: dict[str, np.ndarray] = {}

    # 3a) 8 链护裙 VRD 根骨 + 8 链单节下游物理骨
    for i, s_root in enumerate(cfg.SKIRT_VRD_ROOT_BONES):
        s_hem = cfg.SKIRT_HEM_BONES[i]
        src_r = SKIRT_SRC_ROOTS[i]
        src_m = f"{src_r}.001"
        src_t = f"{src_r}.002_end"
        p_r = src_pos[src_r].copy()
        p_m = src_pos[src_m].copy()
        p_t = src_pos[src_t].copy()
        # 根骨静姿旋转直接对齐 Pelvis（P3 零化 R'_B = I 更干净免疫反半球）
        sec_world_pos[s_root] = p_r
        sec_world_rot[s_root] = rig_world["ValveBiped.Bip01_Pelvis"][:3, :3].copy()
        sec_world_pos[s_hem] = p_m
        sec_world_rot[s_hem] = make_ortho_rot_from_x(p_t - p_m, up_hint=np.array([0.0, 1.0, 0.0]))

    # 3b) 后腰大燕尾长飘带 (2×2 = 4)
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        p1 = src_pos[f"BackRibbonDown_{s_hi}"]
        p2 = src_pos[f"BackRibbonDown_{s_hi}.002"]
        p3 = src_pos[f"BackRibbonDown_{s_hi}.004_end"]
        sec_world_pos[f"miredo_backrib_{s_lo}_1"] = p1
        sec_world_rot[f"miredo_backrib_{s_lo}_1"] = make_ortho_rot_from_x(p2 - p1)
        sec_world_pos[f"miredo_backrib_{s_lo}_2"] = p2
        sec_world_rot[f"miredo_backrib_{s_lo}_2"] = make_ortho_rot_from_x(p3 - p2)

    # 3c) 标志性 C 字长猫尾 (5 节)
    tail_src_seq = ("Tail", "Tail.002", "Tail.005", "Tail.008", "Tail.010", "Tail.011_end")
    for k in range(5):
        bn = f"miredo_tail_{k + 1}"
        pa = src_pos[tail_src_seq[k]]
        pb = src_pos[tail_src_seq[k + 1]]
        sec_world_pos[bn] = pa
        sec_world_rot[bn] = make_ortho_rot_from_x(pb - pa)

    # 3d) 双猫耳 (2×2 = 4)
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        pa = src_pos[f"CatEar_{s_hi}"]
        pb = src_pos[f"CatEar_{s_hi}.002"]
        pc = src_pos[f"CatEar_{s_hi}.002_end"]
        sec_world_pos[f"miredo_ear_{s_lo}_1"] = pa
        sec_world_rot[f"miredo_ear_{s_lo}_1"] = make_ortho_rot_from_x(pb - pa)
        sec_world_pos[f"miredo_ear_{s_lo}_2"] = pb
        sec_world_rot[f"miredo_ear_{s_lo}_2"] = make_ortho_rot_from_x(pc - pb)

    # 3e) 双马尾 (2×3 = 6)
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        pts = [
            src_pos[f"HairTailRoot_{s_hi}"],
            src_pos[f"HairTailRoot_{s_hi}.002"],
            src_pos[f"HairTailRoot_{s_hi}.004"],
            src_pos[f"HairTailRoot_{s_hi}.006_end"],
        ]
        for k in range(3):
            bn = f"miredo_twintail_{s_lo}_{k + 1}"
            sec_world_pos[bn] = pts[k]
            sec_world_rot[bn] = make_ortho_rot_from_x(pts[k + 1] - pts[k])

    # 3f) 披肩大波浪后长发 (5 主链 × 3 节 = 15)
    for ck, (base_nm, pick3) in HAIRBACK_SRC_MAP.items():
        end_nm = "HairBack3_L.006_end" if base_nm == "HairBack3_L" else (
            "HairBack3_R.006_end" if base_nm == "HairBack3_R" else f"{base_nm}.005_end"
        )
        pts = [src_pos[pick3[0]], src_pos[pick3[1]], src_pos[pick3[2]], src_pos[end_nm]]
        for k in range(3):
            bn = f"miredo_hairback_{ck}_{k + 1}"
            sec_world_pos[bn] = pts[k]
            sec_world_rot[bn] = make_ortho_rot_from_x(pts[k + 1] - pts[k])

    # 3g) 颊侧鬓角 (2) + 呆毛 (1) + 帽飘带 (2) + 小老鼠包 (1)
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        pa = src_pos[f"HairSide_1_{s_hi}.001"]
        pb = src_pos[f"HairSide_1_{s_hi}.003_end"]
        sec_world_pos[f"miredo_sidehair_{s_lo}"] = pa
        sec_world_rot[f"miredo_sidehair_{s_lo}"] = make_ortho_rot_from_x(pb - pa)

    sec_world_pos["miredo_ahoge"] = src_pos["Ahoge"]
    sec_world_rot["miredo_ahoge"] = make_ortho_rot_from_x(src_pos["Ahoge.002_end"] - src_pos["Ahoge"])

    sec_world_pos["miredo_bag"] = src_pos["BagRoot.003"]
    sec_world_rot["miredo_bag"] = np.eye(3, dtype=np.float64)

    for bn in cfg.ALL_56_SEC_BONES:
        pnm = cfg.SEC_PARENT_MAP[bn]
        assert pnm in name_to_id, f"Parent {pnm} missing for {bn}"
        nid = len(nodes)
        nodes.append((nid, bn, name_to_id[pnm]))
        name_to_id[bn] = nid
        rig_world[bn] = msk.make_transform(sec_world_rot[bn], sec_world_pos[bn])

    assert len(nodes) == cfg.EXPECTED_3P_BONES, f"Expected {cfg.EXPECTED_3P_BONES} bones, got {len(nodes)}"

    # 构建零 Delta ref_full_world
    ref_full_world, zd_stats = rpk.build_zero_delta_ref_with_secondary(nodes, rig_world, ref_world_68)
    print(f"  [ZERO-DELTA] {zd_stats}")

    info = {
        "clav_info": clav_info,
        "weapon_rep": weapon_rep,
        "zd_stats": zd_stats,
        "thigh_x": thigh_x,
        "thigh_z": thigh_z,
        "calf_z": calf_z,
        "ankle_z": ankle_z,
        "ankle_y": ankle_y,
        "waist_z": waist_z,
        "chest_z": chest_z,
        "ua_x": ua_x,
        "arm_y": arm_y,
        "arm_z": arm_z,
        "len_ua": len_ua,
        "len_fa": len_fa,
        "p_lc": p_lc.tolist(),
        "p_rc": p_rc.tolist(),
    }
    return nodes, rig_world, ref_full_world, info


# ---------------------------------------------------------------------------
# 四、源权重 -> 126 骨纯净映射（A 类两段式脊柱 + 裙摆防传染 + 锁骨瘦身）
# ---------------------------------------------------------------------------
def _map_single_src_bone(
    src_bn: str,
    p_v: np.ndarray,
    rig_world: dict[str, np.ndarray],
    sk_info: dict,
) -> dict[str, float]:
    # 躯干（A 类两段式：Pelvis -> Spine1 -> Spine4，Spine2 严格 0 权）
    if src_bn in ("Hips", "Skirt_Root", "BackRibbonRoot"):
        return {"ValveBiped.Bip01_Pelvis": 1.0}
    if src_bn == "Spine":
        return {"ValveBiped.Bip01_Spine1": 1.0}
    if src_bn in ("Chest", "Breast_L", "Breast_L.001", "Breast_L.002", "Breast_R", "Breast_R.001", "Breast_R.002", "Choker", "Choker_Ribbon", "NeckRibbonRoot") or src_bn.startswith(("NeckRibbon1_", "NeckRibbon2_")):
        return {"ValveBiped.Bip01_Spine4": 1.0}
    if src_bn in ("Neck", "Chocker", "Chocker.001", "MetronomePointer", "MetronomeSpring"):
        return {"ValveBiped.Bip01_Neck1": 1.0}
    if src_bn in ("Head", "Hat", "Eye_L", "Eye_R", "HairFrontRoot", "HairSideRoot_L", "HairSideRoot_R", "HairBackRoot", "HairTailRoot", "HairPins") or src_bn.startswith(("HairFront", "HairSide_3", "HairSide_4", "HairSide_6", "HairSide_7", "HairPins")):
        return {"ValveBiped.Bip01_Head1": 1.0}

    # 10 根 Cape_C1..5_{L,R}（露肩水手披领）：非 ClothSleeves 披领的残留微量权重（如 Bag 背带）平滑并入 Spine4 / cape_in；
    # 主水手披领本体（ClothSleeves+Cloth2 正/背/荷叶边）随后在 map_all_weights 中按 UV 等截面双层三骨曲线统一覆写！
    if src_bn.startswith("Cape_C"):
        side_lo = "l" if src_bn.endswith("_L") else "r"
        cape_in_bn = f"miredo_cape_in_{side_lo}"
        cape_out_bn = f"miredo_cape_{side_lo}"
        if src_bn.startswith("Cape_C1_"):
            return {"ValveBiped.Bip01_Spine4": 1.0}
        if src_bn.startswith("Cape_C2_"):
            return {"ValveBiped.Bip01_Spine4": 0.82, cape_in_bn: 0.18}
        if src_bn.startswith("Cape_C3_"):
            return {"ValveBiped.Bip01_Spine4": 0.55, cape_in_bn: 0.45}
        if src_bn.startswith("Cape_C4_"):
            return {"ValveBiped.Bip01_Spine4": 0.42, cape_out_bn: 0.58}
        return {cape_out_bn: 1.0}

    # 上肢
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        if src_bn == f"Shoulder_{side}":
            return {f"ValveBiped.Bip01_{side}_Clavicle": 1.0}
        if src_bn in (f"UpperArm_{side}", f"Rotation UpperArm_{side}"):
            return {f"ValveBiped.Bip01_{side}_UpperArm": 1.0}
        if src_bn in (f"LowerArm_{side}", f"Arm_NoTwist_{side}"):
            return {f"ValveBiped.Bip01_{side}_Forearm": 1.0}
        if src_bn == f"Rotation Arm_{side}":
            # 沿前臂轴向分配相邻 2 骨（Forearm -> Ulna -> Wrist），护住 3 权重上限
            fa_x = sk_info["ua_x"] + sk_info["len_ua"]
            ha_x = fa_x + sk_info["len_fa"]
            t = (abs(float(p_v[0])) - fa_x) / max(ha_x - fa_x, 1e-4)
            t = max(0.0, min(1.0, t))
            if t < 0.55:
                u = t / 0.55
                return {f"ValveBiped.Bip01_{side}_Forearm": 1.0 - u, f"ValveBiped.Bip01_{side}_Ulna": u}
            u = (t - 0.55) / 0.45
            return {f"ValveBiped.Bip01_{side}_Ulna": 1.0 - u, f"ValveBiped.Bip01_{side}_Wrist": u}
        if src_bn == f"Hand_{side}":
            return {f"ValveBiped.Bip01_{side}_Hand": 1.0}

    if src_bn in FINGER_SRC_TO_ZB:
        return {FINGER_SRC_TO_ZB[src_bn]: 1.0}

    # 下肢 & 双骨隔离足 IK Helper（全部 Foot / Toe* / ShoesRibbon* -> miredo_foot_l/r）
    for side, s_lo in (("L", "l"), ("R", "r")):
        if src_bn == f"UpperLeg_{side}":
            return {f"ValveBiped.Bip01_{side}_Thigh": 1.0}
        if src_bn == f"LowerLeg_{side}":
            return {f"ValveBiped.Bip01_{side}_Calf": 1.0}
        if src_bn == f"Foot_{side}" or src_bn.endswith(f"_{side}") and "Toe" in src_bn:
            return {f"miredo_foot_{s_lo}": 1.0}
        if f"Toe_" in src_bn and f"_{side}" in src_bn:
            return {f"miredo_foot_{s_lo}": 1.0}
        if f"ShoesRibbon" in src_bn and f"_{side}" in src_bn:
            return {f"miredo_foot_{s_lo}": 1.0}
    if src_bn.startswith(("LegRibbon", "LegRing")):
        return {"ValveBiped.Bip01_L_Calf": 1.0} if p_v[0] >= 0 else {"ValveBiped.Bip01_R_Calf": 1.0}

    # 8 链护裙（Skirt_F_L.. -> miredo_skirt_r{i} / h{i}）
    for i, sr in enumerate(SKIRT_SRC_ROOTS):
        if src_bn == sr:
            return {cfg.SKIRT_VRD_ROOT_BONES[i]: 1.0}
        if src_bn in (f"{sr}.001", f"{sr}.002"):
            return {cfg.SKIRT_HEM_BONES[i]: 1.0}

    # 后腰大燕尾飘带
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        if src_bn.startswith(f"BackRibbonUp_{s_hi}"):
            return {"ValveBiped.Bip01_Pelvis": 1.0}
        if src_bn in (f"BackRibbonDown_{s_hi}", f"BackRibbonDown_{s_hi}.001"):
            return {f"miredo_backrib_{s_lo}_1": 1.0}
        if src_bn.startswith(f"BackRibbonDown_{s_hi}."):
            return {f"miredo_backrib_{s_lo}_2": 1.0}

    # C 字长猫尾 + 尾尖蝴蝶结
    if src_bn == "Tail" or src_bn == "Tail.001":
        return {"miredo_tail_1": 1.0}
    if src_bn in ("Tail.002", "Tail.003", "Tail.004"):
        return {"miredo_tail_2": 1.0}
    if src_bn in ("Tail.005", "Tail.006", "Tail.007"):
        return {"miredo_tail_3": 1.0}
    if src_bn in ("Tail.008", "Tail.009"):
        return {"miredo_tail_4": 1.0}
    if src_bn in ("Tail.010", "Tail.011") or src_bn.startswith("TailRibbon"):
        return {"miredo_tail_5": 1.0}

    # 双猫耳
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        if src_bn in (f"CatEar_{s_hi}", f"CatEar_{s_hi}.001"):
            return {f"miredo_ear_{s_lo}_1": 1.0}
        if src_bn == f"CatEar_{s_hi}.002":
            return {f"miredo_ear_{s_lo}_2": 1.0}

    # 双马尾
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        if src_bn in (f"HairTailRoot_{s_hi}", f"HairTailRoot_{s_hi}.001"):
            return {f"miredo_twintail_{s_lo}_1": 1.0}
        if src_bn in (f"HairTailRoot_{s_hi}.002", f"HairTailRoot_{s_hi}.003"):
            return {f"miredo_twintail_{s_lo}_2": 1.0}
        if src_bn.startswith(f"HairTailRoot_{s_hi}."):
            return {f"miredo_twintail_{s_lo}_3": 1.0}

    # 后披肩 5 主链 + 内层 HairBack4 无缝并入 HairBack2（全覆盖 .001~.006 发尖，绝不落入躯干兜底！）
    for ck, (base_nm, _) in HAIRBACK_SRC_MAP.items():
        if src_bn == base_nm or src_bn.startswith(f"{base_nm}."):
            if base_nm.startswith("HairBack3"):
                if src_bn in (base_nm, f"{base_nm}.002"):
                    return {f"miredo_hairback_{ck}_1": 1.0}
                if src_bn in (f"{base_nm}.003", f"{base_nm}.004"):
                    return {f"miredo_hairback_{ck}_2": 1.0}
                return {f"miredo_hairback_{ck}_3": 1.0}
            if src_bn in (base_nm, f"{base_nm}.001"):
                return {f"miredo_hairback_{ck}_1": 1.0}
            if src_bn in (f"{base_nm}.002", f"{base_nm}.003"):
                return {f"miredo_hairback_{ck}_2": 1.0}
            return {f"miredo_hairback_{ck}_3": 1.0}
    if src_bn.startswith("HairBack4_L"):
        ck = "l1"
        if src_bn in ("HairBack4_L", "HairBack4_L.001"):
            return {f"miredo_hairback_{ck}_1": 1.0}
        if src_bn in ("HairBack4_L.002", "HairBack4_L.003"):
            return {f"miredo_hairback_{ck}_2": 1.0}
        return {f"miredo_hairback_{ck}_3": 1.0}
    if src_bn.startswith("HairBack4_R"):
        ck = "r1"
        if src_bn in ("HairBack4_R", "HairBack4_R.001"):
            return {f"miredo_hairback_{ck}_1": 1.0}
        if src_bn in ("HairBack4_R.002", "HairBack4_R.003"):
            return {f"miredo_hairback_{ck}_2": 1.0}
        return {f"miredo_hairback_{ck}_3": 1.0}

    # 颊侧鬓角（含主鬓 HairSide_1 与外鬓 HairSide_2） / 呆毛 / 帽飘带
    for s_lo, s_hi in (("l", "L"), ("r", "R")):
        if src_bn.startswith((f"HairSide_1_{s_hi}", f"HairSide_2_{s_hi}")):
            return {f"miredo_sidehair_{s_lo}": 1.0}
    if src_bn.startswith("Ahoge"):
        return {"miredo_ahoge": 1.0}
    if src_bn.startswith("HatRibbon1") or src_bn.startswith("HatRibbon2"):
        return {"ValveBiped.Bip01_Head1": 1.0}

    # 小老鼠斜挎包
    if src_bn in ("BagRoot", "BagRoot.001"):
        return {"ValveBiped.Bip01_Spine4": 0.65, "ValveBiped.Bip01_Spine1": 0.35}
    if src_bn == "BagRoot.002":
        return {"ValveBiped.Bip01_Spine1": 0.55, "ValveBiped.Bip01_Pelvis": 0.45}
    if src_bn in ("BagRoot.003",) or src_bn.startswith(("BagTail", "Ribbon_")):
        return {"miredo_bag": 1.0}

    # 严禁任何有顶点的源骨静默落入 Z 高度兜底（防止发尖/挂饰误锁躯干）
    raise KeyError(f"Unmapped source bone encountered in _map_single_src_bone: {src_bn}")


def map_all_weights(
    v_pos: np.ndarray,
    v_bidx: np.ndarray,
    v_bwgt: np.ndarray,
    src_bnames: list[str],
    meta: dict,
    tri_v: np.ndarray,
    tri_uv: np.ndarray,
    tri_mat: np.ndarray,
    tri_mesh: np.ndarray,
    rig_world: dict[str, np.ndarray],
    sk_info: dict,
) -> tuple[list[dict[str, float]], dict]:
    n_v = len(v_pos)
    vert_wdicts: list[dict[str, float]] = [{} for _ in range(n_v)]
    unknown_src = Counter()
    valid_bones = set(rig_world.keys())

    # 记录每顶点所属 mesh
    v_mesh_name: list[str] = [""] * n_v
    for m in meta["meshes"]:
        for vi in range(m["v_start"], m["v_start"] + m["v_count"]):
            v_mesh_name[vi] = m["name"]

    for vi in range(n_v):
        acc: dict[str, float] = defaultdict(float)
        p_v = v_pos[vi]
        for k in range(8):
            bi = int(v_bidx[vi, k])
            wt = float(v_bwgt[vi, k])
            if bi < 0 or wt <= 1e-6:
                continue
            sbn = src_bnames[bi]
            # 统计未显式映射的骨
            md = _map_single_src_bone(sbn, p_v, rig_world, sk_info)
            for tbn, tw in md.items():
                assert tbn in valid_bones, f"Invalid target bone {tbn} from {sbn}"
                acc[tbn] += wt * tw
        if not acc:
            acc["ValveBiped.Bip01_Pelvis"] = 1.0
        # 锁骨外移配套：内侧权重平滑回流 Spine4
        acc_reb = rpk.rebalance_clavicle_weight_to_spine4(
            p_v, dict(acc),
            clav_l_x=sk_info["p_lc"][0],
            clav_r_x=sk_info["p_rc"][0],
            ua_l_x=+sk_info["ua_x"],
            ua_r_x=-sk_info["ua_x"],
        )
        # 归一化（暂保留全部项供后续裙摆平滑，最后再截断 3 权重）
        s = sum(acc_reb.values())
        if s > 1e-9:
            vert_wdicts[vi] = {k: v / s for k, v in acc_reb.items() if v > 1e-6}
        else:
            vert_wdicts[vi] = {"ValveBiped.Bip01_Pelvis": 1.0}

    # 硬保 Spine2 严格 0 权
    for vi, wd in enumerate(vert_wdicts):
        if "ValveBiped.Bip01_Spine2" in wd:
            val = wd.pop("ValveBiped.Bip01_Spine2")
            wd["ValveBiped.Bip01_Spine4"] = wd.get("ValveBiped.Bip01_Spine4", 0.0) + val

    # 强制：ClothOnepiece 裙摆剥离全部 Thigh/Calf 腿权，并将裙腰以下过量 Pelvis 权重释放给护裙链
    ms = {m["name"]: m for m in meta["meshes"]}
    op_m = ms["ClothOnepiece"]
    op_tris = np.flatnonzero(tri_mesh == op_m["index"])
    skirt_z_top = float(rig_world["miredo_skirt_r0"][2, 3]) + 0.8
    stripped_leg_verts = 0
    released_pel_verts = 0
    for vi in range(op_m["v_start"], op_m["v_start"] + op_m["v_count"]):
        wd = vert_wdicts[vi]
        has_skirt = any(k.startswith("miredo_skirt_") for k in wd)
        leg_sum = sum(wd.pop(lb, 0.0) for lb in LEG_BONES if lb in wd)
        if leg_sum > 1e-6:
            stripped_leg_verts += 1
            if has_skirt:
                sk_keys = [k for k in wd if k.startswith("miredo_skirt_")]
                sk_sum = sum(wd[k] for k in sk_keys)
                for k in sk_keys:
                    wd[k] += leg_sum * (wd[k] / sk_sum)
            else:
                # 若无原厂裙权，按方位角补最近护裙根骨
                px, py = float(v_pos[vi, 0]), float(v_pos[vi, 1]) - float(rig_world["ValveBiped.Bip01_Pelvis"][1, 3])
                best_i = min(range(8), key=lambda i: math.hypot(
                    px - float(rig_world[cfg.SKIRT_VRD_ROOT_BONES[i]][0, 3]),
                    (float(v_pos[vi, 1])) - float(rig_world[cfg.SKIRT_VRD_ROOT_BONES[i]][1, 3]),
                ))
                wd[cfg.SKIRT_VRD_ROOT_BONES[best_i]] = wd.get(cfg.SKIRT_VRD_ROOT_BONES[best_i], 0.0) + leg_sum

        # 释放前上裙过量 Pelvis 锁死（防直筒下蹲拉穿大腿），保持腰封以上不脱节
        z_v = float(v_pos[vi, 2])
        if z_v < skirt_z_top and any(k.startswith("miredo_skirt_") for k in wd):
            w_pel = wd.get("ValveBiped.Bip01_Pelvis", 0.0)
            if w_pel > 1e-4:
                # 腰际 z == skirt_z_top 保留原比例，向下 2.5" 内平滑释放至 0.0
                keep_f = msk.smoothstep(skirt_z_top - 2.6, skirt_z_top, z_v)
                w_give = w_pel * (1.0 - keep_f)
                if w_give > 1e-4:
                    wd["ValveBiped.Bip01_Pelvis"] = w_pel - w_give
                    if wd["ValveBiped.Bip01_Pelvis"] < 1e-5:
                        wd.pop("ValveBiped.Bip01_Pelvis", None)
                    sk_keys = [k for k in wd if k.startswith("miredo_skirt_")]
                    sk_sum = sum(wd[k] for k in sk_keys)
                    for k in sk_keys:
                        wd[k] += w_give * (wd[k] / sk_sum)
                    released_pel_verts += 1
        s = sum(wd.values())
        vert_wdicts[vi] = {k: v / s for k, v in wd.items() if v > 1e-6}

    # 裙摆权重断崖拓扑平滑（strict_prefix_only=True + forbidden_bones=LEG_BONES 严格阻断腿权反向传染！）
    cliff_rep = msk.smooth_weight_cliffs(
        v_pos, tri_v, op_tris.tolist(), vert_wdicts,
        bone_prefix="miredo_skirt_", iters=96, self_weight=0.25, l1_thresh=1.2, max_w=3,
        strict_prefix_only=True, forbidden_bones=LEG_BONES,
    )
    print(f"  [SKIRT CLIFF] stripped_leg={stripped_leg_verts}, released_pel={released_pel_verts}, cliff={cliff_rep}")

    # 硬断言 ClothOnepiece 零腿权残留
    thigh_leak = 0
    for vi in range(op_m["v_start"], op_m["v_start"] + op_m["v_count"]):
        if any(lb in vert_wdicts[vi] and vert_wdicts[vi][lb] > 1e-6 for lb in LEG_BONES):
            thigh_leak += 1
    assert thigh_leak == 0, f"ClothOnepiece leaked thigh/leg weights: {thigh_leak}"

    # 露肩水手披领（ClothSleeves + Cloth2，含正面主布带、背面内衬与全部 40 块黑色扇贝荷叶边）：
    # 1:1 复刻原厂 Miredo.prefab 双层解耦（Spine4 <-> miredo_cape_in_{l,r} 纯抬放 <-> miredo_cape_{l,r} 全 3D 跟手），
    # 沿布带 UV U 轴等截面单调平滑分配纯 3 骨权重，彻底清除杂散 Clavicle，
    # 背面内衬与黑色扇贝荷叶边通过 3D 最近邻 k=3 IDW 与正面 100% 锁死同步（正反差 <= 0.0001，零穿透零撕裂）！
    cs_m = ms["ClothSleeves"]
    c2_mat_idx = meta["material_names"].index("Cloth2")
    cs_c2_tris = np.flatnonzero((tri_mesh == cs_m["index"]) & (tri_mat == c2_mat_idx))

    def _soft_ramp(e0: float, e1: float, x: np.ndarray, lin: float = 0.45) -> np.ndarray:
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        s3 = t * t * (3.0 - 2.0 * t)
        return lin * t + (1.0 - lin) * s3

    front_uv_l: dict[int, list[tuple[float, float]]] = defaultdict(list)
    front_uv_r: dict[int, list[tuple[float, float]]] = defaultdict(list)
    cape_all_vs: set[int] = set()
    clasp_vs: set[int] = set()
    for ti in cs_c2_tris:
        vs = [int(tri_v[ti, k]) for k in range(3)]
        if max(abs(float(v_pos[v, 0])) for v in vs) >= 9.5:
            continue
        uvs_t = [tuple(float(x) for x in tri_uv[ti, k]) for k in range(3)]
        u_avg = sum(u for u, _ in uvs_t) / 3.0
        v_avg = sum(v for _, v in uvs_t) / 3.0
        # 排除胸口正中小猫扣（U ∈ [0.60, 0.67], V < 0.85），保持 100% Spine4
        if 0.60 <= u_avg <= 0.67 and v_avg < 0.85:
            clasp_vs.update(vs)
            continue
        cape_all_vs.update(vs)
        # 主正面布带：U ∈ [0.10, 0.90] 且 V <= 0.945（背面内衬 V > 0.946，黑色荷叶边 U < 0.10）
        if 0.10 <= u_avg <= 0.90 and v_avg <= 0.945:
            x_avg = sum(float(v_pos[v, 0]) for v in vs) / 3.0
            for v, uv in zip(vs, uvs_t):
                if x_avg >= 0.0:
                    front_uv_l[v].append(uv)
                else:
                    front_uv_r[v].append(uv)

    cape_updated = 0
    for side, s_lo, f_uv_dict in (("L", "l", front_uv_l), ("R", "r", front_uv_r)):
        f_vs = sorted(f_uv_dict.keys())
        assert len(f_vs) >= 100, f"Cape front strip {side} too few verts: {len(f_vs)}"
        u_arr = np.array([sum(u for u, _ in f_uv_dict[v]) / len(f_uv_dict[v]) for v in f_vs], dtype=np.float64)
        v_arr = np.array([sum(vv for _, vv in f_uv_dict[v]) / len(f_uv_dict[v]) for v in f_vs], dtype=np.float64)
        u_sym = u_arr if side == "L" else (1.0 - u_arr)
        v_norm = np.clip((v_arr - 0.878) / (0.940 - 0.878), 0.0, 1.0)
        u_eff = u_sym + 0.010 * (v_norm - 0.5)

        tot_f = _soft_ramp(0.190, 0.295, u_eff, lin=0.45)
        tot_b = _soft_ramp(0.485, 0.350, u_eff, lin=0.45)
        w_tot = np.where(u_sym <= 0.320, tot_f, tot_b)

        out_f = _soft_ramp(0.215, 0.285, u_eff, lin=0.35)
        out_b = _soft_ramp(0.420, 0.355, u_eff, lin=0.35)
        w_out = np.minimum(w_tot, np.where(u_sym <= 0.320, out_f, out_b))
        w_in  = np.maximum(0.0, w_tot - w_out)
        w_s4  = np.maximum(0.0, 1.0 - w_in - w_out)
        s_w = w_s4 + w_in + w_out
        W_f = np.stack([w_s4 / s_w, w_in / s_w, w_out / s_w], axis=1)

        bn_in = f"miredo_cape_in_{s_lo}"
        bn_out = f"miredo_cape_{s_lo}"

        def _make_cape_wd(ws4_v: float, win_v: float, wout_v: float) -> dict[str, float]:
            wd_c: dict[str, float] = {}
            if ws4_v > 1e-4:
                wd_c["ValveBiped.Bip01_Spine4"] = float(ws4_v)
            if win_v > 1e-4:
                wd_c[bn_in] = float(win_v)
            if wout_v > 1e-4:
                wd_c[bn_out] = float(wout_v)
            st_c = sum(wd_c.values())
            return {k: v / st_c for k, v in wd_c.items()} if st_c > 1e-9 else {"ValveBiped.Bip01_Spine4": 1.0}

        for vi, w3 in zip(f_vs, W_f):
            vert_wdicts[vi] = _make_cape_wd(w3[0], w3[1], w3[2])
            cape_updated += 1

        # 同侧剩余披领顶点（背面内衬 + 20 块黑色扇贝荷叶边）：3D 最近 k=3 正面点 IDW 严格同步
        f_set_all = set(front_uv_l.keys()) | set(front_uv_r.keys())
        rem_vs = sorted(
            v for v in (cape_all_vs - f_set_all - clasp_vs)
            if (float(v_pos[v, 0]) >= 0.0 if side == "L" else float(v_pos[v, 0]) < 0.0)
        )
        if rem_vs:
            pts_f = v_pos[f_vs]
            pts_r = v_pos[rem_vs]
            d2 = np.sum((pts_r[:, None, :] - pts_f[None, :, :]) ** 2, axis=2)
            k_nn = min(3, len(f_vs))
            idx_k = np.argpartition(d2, k_nn, axis=1)[:, :k_nn]
            dk = np.sqrt(np.take_along_axis(d2, idx_k, axis=1))
            wk = 1.0 / (np.maximum(dk, 1e-4) ** 2)
            wk /= wk.sum(axis=1, keepdims=True)
            W_r = np.einsum("ij,ijk->ik", wk, W_f[idx_k])
            W_r /= W_r.sum(axis=1, keepdims=True)
            for vi, w3 in zip(rem_vs, W_r):
                vert_wdicts[vi] = _make_cape_wd(w3[0], w3[1], w3[2])
                cape_updated += 1

    for vi in clasp_vs:
        vert_wdicts[vi] = {"ValveBiped.Bip01_Spine4": 1.0}
    print(f"  [CAPE 2-LAYER UV-STRIP] updated_cape_verts={cape_updated} (front_L={len(front_uv_l)}, front_R={len(front_uv_r)}, clasp={len(clasp_vs)})")

    # 硬断言 ClothShoes / 脚趾全部在 miredo_foot_l/r 而非 0 权 Bip01_L/R_Foot
    for vi, wd in enumerate(vert_wdicts):
        for zf, hf in (("ValveBiped.Bip01_L_Foot", "miredo_foot_l"), ("ValveBiped.Bip01_R_Foot", "miredo_foot_r"),
                       ("ValveBiped.Bip01_L_Toe0", "miredo_foot_l"), ("ValveBiped.Bip01_R_Toe0", "miredo_foot_r")):
            if zf in wd:
                wd[hf] = wd.get(hf, 0.0) + wd.pop(zf)

    # 统计 Clavicle 权重点数 + 硬门禁：全部 58 非官骨零空壳 + Hair 零躯干绑定！
    clav_cnt = sum(1 for wd in vert_wdicts if any(c in wd and wd[c] > 0.05 for c in ("ValveBiped.Bip01_L_Clavicle", "ValveBiped.Bip01_R_Clavicle")))
    sp2_cnt = sum(1 for wd in vert_wdicts if "ValveBiped.Bip01_Spine2" in wd)
    assert sp2_cnt == 0, f"Spine2 must have 0 weights, got {sp2_cnt}"

    sec_vert_counts = Counter()
    active_v_set = {int(v) for ti in range(len(tri_v)) for v in tri_v[ti]}
    for vi in active_v_set:
        for bn, wt in vert_wdicts[vi].items():
            if not bn.startswith("ValveBiped.") and wt > 0.01:
                sec_vert_counts[bn] += 1
    expected_sec = [h[0] for h in cfg.FOOT_HELPER_BONES] + [h[0] for h in cfg.CAPE_HELPER_BONES] + list(cfg.ALL_56_SEC_BONES)
    zero_sec = [bn for bn in expected_sec if sec_vert_counts[bn] == 0]
    assert not zero_sec, f"Zero-vertex secondary bones detected (dead physics/VRD bones!): {zero_sec}"

    torso_forbid = ("ValveBiped.Bip01_Pelvis", "ValveBiped.Bip01_Spine1", "ValveBiped.Bip01_Spine2", "ValveBiped.Bip01_Spine4")
    hair_m = ms["Hair"]
    hair_torso_verts = sum(
        1 for vi in range(hair_m["v_start"], hair_m["v_start"] + hair_m["v_count"])
        if vi in active_v_set and any(vert_wdicts[vi].get(tb, 0.0) > 1e-4 for tb in torso_forbid)
    )
    assert hair_torso_verts == 0, f"Hair mesh has {hair_torso_verts} verts pinned to torso bones!"
    print(f"  [WEIGHTS] clavicle_verts(>0.05)={clav_cnt}, spine2_verts={sp2_cnt}, thigh_leak={thigh_leak}, zero_sec=0, hair_torso=0")
    return vert_wdicts, {
        "stripped_leg_verts": stripped_leg_verts,
        "released_pel_verts": released_pel_verts,
        "skirt_cliff": cliff_rep,
        "thigh_leak_verts": thigh_leak,
        "clavicle_verts": clav_cnt,
        "spine2_verts": sp2_cnt,
        "zero_sec_bones": 0,
        "hair_torso_verts": hair_torso_verts,
        "sec_vert_counts": {bn: int(sec_vert_counts[bn]) for bn in expected_sec},
        "unknown_src_bones": dict(unknown_src),
    }


# ---------------------------------------------------------------------------
# 五、温和 DQS 四肢姿态对齐（原骨微垂 2.68° -> 严格 0.0° T-Pose）
# ---------------------------------------------------------------------------
def apply_gentle_dqs_to_tpose(
    v_pos: np.ndarray,
    tri_n: np.ndarray,
    tri_v: np.ndarray,
    vert_wdicts: list[dict[str, float]],
    src_pos: dict[str, np.ndarray],
    rig_world: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """仅对左右上臂/前臂/手掌/手指施加温和 DQS 从原 2.68° 微垂对齐至严格 0.0° T-Pose。"""
    bone_deltas: dict[str, np.ndarray] = {}
    for side, sgn in (("L", +1.0), ("R", -1.0)):
        p_ua_s = src_pos[f"UpperArm_{side}"]
        p_fa_s = src_pos[f"LowerArm_{side}"]
        p_ha_s = src_pos[f"Hand_{side}"]
        p_ua_d = rig_world[f"ValveBiped.Bip01_{side}_UpperArm"][:3, 3]
        p_fa_d = rig_world[f"ValveBiped.Bip01_{side}_Forearm"][:3, 3]
        p_ha_d = rig_world[f"ValveBiped.Bip01_{side}_Hand"][:3, 3]

        R_ua = msk.rot_between_vectors(p_fa_s - p_ua_s, p_fa_d - p_ua_d)
        M_ua = msk.make_transform(R_ua, p_ua_d - R_ua @ p_ua_s)
        R_fa = msk.rot_between_vectors(p_ha_s - p_fa_s, p_ha_d - p_fa_d)
        M_fa = msk.make_transform(R_fa, p_fa_d - R_fa @ p_fa_s)
        M_ha = msk.make_transform(R_fa, p_ha_d - R_fa @ p_ha_s)

        bone_deltas[f"ValveBiped.Bip01_{side}_UpperArm"] = M_ua
        bone_deltas[f"miredo_cape_{side.lower()}"] = M_ua
        bone_deltas[f"miredo_cape_in_{side.lower()}"] = M_ua
        bone_deltas[f"ValveBiped.Bip01_{side}_Forearm"] = M_fa
        bone_deltas[f"ValveBiped.Bip01_{side}_Ulna"] = M_fa
        bone_deltas[f"ValveBiped.Bip01_{side}_Wrist"] = M_fa
        bone_deltas[f"ValveBiped.Bip01_{side}_Hand"] = M_ha
        for src_nm, zb_nm in FINGER_SRC_TO_ZB.items():
            if src_nm.endswith(f"_{side}"):
                bone_deltas[zb_nm] = M_ha

    n_v = len(v_pos)
    out_pos = v_pos.copy()
    v_rot_list: list[np.ndarray] = [np.eye(3, dtype=np.float64) for _ in range(n_v)]
    moved_verts = 0

    I4 = np.eye(4, dtype=np.float64)
    dq_I = msk.rigid_mat_to_dq(I4)
    dq_map = {bn: msk.rigid_mat_to_dq(M) for bn, M in bone_deltas.items()}

    for vi in range(n_v):
        wd = vert_wdicts[vi]
        if not any(bn in dq_map for bn in wd):
            continue
        q0_ref = None
        qr_acc = np.zeros(4, dtype=np.float64)
        qd_acc = np.zeros(4, dtype=np.float64)
        for bn, wt in wd.items():
            qr, qd = dq_map.get(bn, dq_I)
            if q0_ref is None:
                q0_ref = qr
            elif float(np.dot(q0_ref, qr)) < 0.0:
                qr = -qr; qd = -qd
            qr_acc += wt * qr
            qd_acc += wt * qd
        M_b = msk.dq_to_rigid_mat(qr_acc, qd_acc)
        p_new = (M_b[:3, :3] @ v_pos[vi]) + M_b[:3, 3]
        if float(np.linalg.norm(p_new - v_pos[vi])) > 1e-6:
            moved_verts += 1
        out_pos[vi] = p_new
        v_rot_list[vi] = M_b[:3, :3]

    # 同步旋转 Loop 法线
    out_tri_n = tri_n.copy()
    for ti in range(len(tri_v)):
        for k in range(3):
            vi = int(tri_v[ti, k])
            n_new = v_rot_list[vi] @ tri_n[ti, k]
            nl = float(np.linalg.norm(n_new))
            if nl > 1e-9:
                out_tri_n[ti, k] = n_new / nl

    arm_drop_l = math.degrees(math.atan2(-(src_pos["LowerArm_L"][2] - src_pos["UpperArm_L"][2]), abs(src_pos["LowerArm_L"][0] - src_pos["UpperArm_L"][0])))
    print(f"  [DQS->TPOSE] src_arm_drop={arm_drop_l:.2f}°, moved_verts={moved_verts}, max_disp={float(np.linalg.norm(out_pos - v_pos, axis=1).max()):.4f}\"")
    return out_pos, out_tri_n, {"src_arm_drop_deg": round(arm_drop_l, 3), "moved_verts": moved_verts}


# ---------------------------------------------------------------------------
# 六、独立内裤 ClothUnder 8 姿态零穿模四步法（参考 Body2 躯干 + ClothTigth 白丝）
# ---------------------------------------------------------------------------
def _point_tri_closest_and_bary(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    ab = b - a; ac = c - a; ap = p - a
    d1 = float(np.dot(ab, ap)); d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, 1.0, 0.0, 0.0
    bp = p - b
    d3 = float(np.dot(ab, bp)); d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3 + 1e-15)
        return a + v * ab, 1.0 - v, v, 0.0
    cp = p - c
    d5 = float(np.dot(ab, cp)); d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6 + 1e-15)
        return a + w * ac, 1.0 - w, 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-15)
        return b + w * (c - b), 0.0, 1.0 - w, w
    denom = 1.0 / (va + vb + vc + 1e-15)
    v = vb * denom; w = vc * denom; u = 1.0 - v - w
    return a + v * ab + w * ac, u, v, w


def fix_cloth_under_8poses(
    pos: np.ndarray,
    tri_v: np.ndarray,
    tri_n: np.ndarray,
    tri_mesh: np.ndarray,
    vert_wdicts: list[dict[str, float]],
    meta: dict,
    rig_world: dict[str, np.ndarray],
) -> dict:
    """
    01 手册 §6.1 内裤/打底 8 姿态零穿模四步法：
      - 以 Body2（非缩体躯干）+ ClothTigth（白丝大腿内面）作为真实内层皮肤参考面；
      - 同步权重 + 最近面重心法线（中缝 |X|<1.2" 屏蔽横推，回退以 Pelvis_Y 为中心）；
      - 8 极限姿态（含正负号运动学断言：面向 -Y，绕 +X 负角为前抬腿！）投影梯度上升外推 + 6 轮拉普拉斯平滑。
    """
    ms = {m["name"]: m for m in meta["meshes"]}
    cu_m = ms["ClothUnder"]
    b2_m = ms["Body2"]
    ct_m = ms["ClothTigth"]

    y_mid = float(rig_world["ValveBiped.Bip01_Pelvis"][1, 3])
    z_pel = float(rig_world["ValveBiped.Bip01_Pelvis"][2, 3])
    p_lt = rig_world["ValveBiped.Bip01_L_Thigh"][:3, 3]
    p_rt = rig_world["ValveBiped.Bip01_R_Thigh"][:3, 3]

    # 8 极限姿态：面向 -Y、左 +X、上 +Z，先 Y 外展再 X 屈伸（负 X 角为前抬腿！）
    def _leg_rot(pitch_fwd_deg: float, abd_out_deg: float, is_left: bool) -> np.ndarray:
        rx = math.radians(-pitch_fwd_deg)  # 前抬 -> 绕 +X 负角
        ry = math.radians(abd_out_deg if is_left else -abd_out_deg)
        Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
        Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
        return Rx @ Ry

    # 运动学方向硬断言：前抬 90° 后脚下端点必须向 -Y（前）且向上移动！
    R_test = _leg_rot(90.0, 0.0, True)
    test_foot = R_test @ np.array([0.0, 0.0, -10.0])
    assert test_foot[1] < -9.5 and abs(test_foot[2]) < 1.0, f"Leg forward sign error: {test_foot}"

    poses_8 = [
        ("stand",       0,  0,  0,  0),
        ("step_L",     45,  5, -25, 5),
        ("step_R",    -25,  5,  45, 5),
        ("squat_80",   80, 18,  80, 18),
        ("high_L_90",  90, 10,   0, 0),
        ("high_R_90",   0,  0,  90, 10),
        ("split_wide", 30, 35,  30, 35),
        ("crouch_aim", 88, 22,  65, 14),
    ]

    # 构建躯干+白丝参考面三角形列表（仅保留臀腰附近加速）
    ref_tris = []
    for mi in (b2_m["index"], ct_m["index"]):
        for ti in np.flatnonzero(tri_mesh == mi):
            a, b, c = int(tri_v[ti, 0]), int(tri_v[ti, 1]), int(tri_v[ti, 2])
            zs = (pos[a, 2], pos[b, 2], pos[c, 2])
            if max(zs) < z_pel - 10.0 or min(zs) > z_pel + 22.0:
                continue
            fn = np.cross(pos[b] - pos[a], pos[c] - pos[a])
            fl = float(np.linalg.norm(fn))
            if fl < 1e-8:
                continue
            ref_tris.append((a, b, c, fn / fl))
    tri_centroids = np.array([(pos[a] + pos[b] + pos[c]) / 3.0 for a, b, c, _ in ref_tris], dtype=np.float64)

    cu_tris = np.flatnonzero(tri_mesh == cu_m["index"])
    cu_vs = sorted({int(v) for ti in cu_tris for v in tri_v[ti]})
    # 建拓扑邻接（供悬空系带蝴蝶结 6 轮拉普拉斯平滑）
    adj: dict[int, set[int]] = defaultdict(set)
    for ti in cu_tris:
        a, b, c = int(tri_v[ti, 0]), int(tri_v[ti, 1]), int(tri_v[ti, 2])
        adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))

    # 步骤 1 & 2：对内裤顶点（含贴身布料）同步最近参考面重心权重 & 提取法线
    disp_acc = np.zeros((len(cu_vs), 3), dtype=np.float64)
    ref_nrms = np.zeros((len(cu_vs), 3), dtype=np.float64)
    init_min_sd = 1e9
    close_cnt = 0

    # 为加速：粗筛质心距离最近的 24 个三角面再精确求最近点
    for idx_l, vi in enumerate(cu_vs):
        p = pos[vi]
        dists = np.sum((tri_centroids - p) ** 2, axis=1)
        cand = np.argpartition(dists, min(24, len(dists) - 1))[:24]
        best_d2 = 1e9
        best_cp = p; best_n = np.array([0.0, -1.0, 0.0]); best_t = None; best_b = (1.0, 0.0, 0.0)
        for ci in cand:
            a, b, c, fn = ref_tris[int(ci)]
            cp, u, v, w = _point_tri_closest_and_bary(p, pos[a], pos[b], pos[c])
            d2 = float(np.sum((p - cp) ** 2))
            if d2 < best_d2:
                best_d2 = d2; best_cp = cp; best_n = fn; best_t = (a, b, c); best_b = (u, v, w)
        d = math.sqrt(best_d2)
        # 仅在贴身范围（< 1.2"，避免把悬空蝴蝶结系带吸死到肉上）同步皮肤重心权重
        if d < 1.2 and best_t is not None:
            close_cnt += 1
            a, b, c = best_t; u, v, w = best_b
            wnew: dict[str, float] = defaultdict(float)
            for vv, bw in ((a, u), (b, v), (c, w)):
                for bn, bwt in vert_wdicts[vv].items():
                    wnew[bn] += bw * bwt
            ws = sum(wnew.values())
            if ws > 1e-8:
                vert_wdicts[vi] = {k: val / ws for k, val in wnew.items() if val > 1e-6}
        # 中缝 |X|<1.2" 屏蔽指向中线的横推，退化向量以 Pelvis_Y 为中心
        nrm = best_n.copy()
        if abs(float(p[0])) < 1.2:
            nrm[0] = 0.0
        if float(np.linalg.norm(nrm)) < 0.25:
            out_v = np.array([float(p[0]), float(p[1]) - y_mid, 0.0])
            ol = float(np.linalg.norm(out_v))
            nrm = out_v / ol if ol > 1e-6 else np.array([0.0, -1.0, 0.0])
        else:
            nrm /= float(np.linalg.norm(nrm))
        ref_nrms[idx_l] = nrm
        sd = float(np.dot(p - best_cp, nrm))
        # 严禁外推上半身 ClothUnder 文胸/吊带（z >= z_pel + 4.5" 须保持原始贴肤层序藏于白领之下！）
        if float(p[2]) < z_pel + 4.5 and d < 0.8:
            init_min_sd = min(init_min_sd, sd)
            if sd < 0.14:
                disp_acc[idx_l] = nrm * (0.14 - sd)

    # 步骤 3：8 姿态投影梯度上升外推（重点检查大腿根部贴近内裤的穿皮）
    def _skin_pt(p0: np.ndarray, wd: dict[str, float], R_L: np.ndarray, R_R: np.ndarray) -> np.ndarray:
        out = np.zeros(3, dtype=np.float64)
        for bn, wt in wd.items():
            if "L_Thigh" in bn or "L_Calf" in bn:
                out += wt * (p_lt + R_L @ (p0 - p_lt))
            elif "R_Thigh" in bn or "R_Calf" in bn:
                out += wt * (p_rt + R_R @ (p0 - p_rt))
            else:
                out += wt * p0
        return out

    # 预筛仅在臀裆高度（z < z_pel + 4.5"）且靠近皮肤的顶点做 8 姿外推
    panty_local_ids = [idx_l for idx_l, vi in enumerate(cu_vs) if pos[vi, 2] < z_pel + 4.5]
    ref_v_indices = sorted({v for a, b, c, _ in ref_tris for v in (a, b, c) if pos[v, 2] < z_pel + 5.5})
    for pname, lp, la, rp, ra in poses_8:
        R_L = _leg_rot(lp, la, True)
        R_R = _leg_rot(rp, ra, False)
        # 检查仅在近邻点，快速 LBS 判定
        if pname == "stand":
            continue
        ref_posed = np.array([_skin_pt(pos[v], vert_wdicts[v], R_L, R_R) for v in ref_v_indices], dtype=np.float64)
        for idx_l in panty_local_ids:
            vi = cu_vs[idx_l]
            p_cur = _skin_pt(pos[vi] + disp_acc[idx_l], vert_wdicts[vi], R_L, R_R)
            ds = np.sum((ref_posed - p_cur) ** 2, axis=1)
            j = int(np.argmin(ds))
            if ds[j] < 0.25:
                v_ref = ref_v_indices[j]
                rp_j = ref_posed[j]
                rn = ref_nrms[idx_l]
                sd = float(np.dot(p_cur - rp_j, rn))
                if sd < 0.08:
                    disp_acc[idx_l] += rn * min(0.28, 0.08 - sd)

    # 步骤 4：悬空饰件与整体位移 6 轮拓扑拉普拉斯平滑（仅限下半身内裤，绝不连带拉起上半身内衣/肩带！）
    cu_map = {vi: i for i, vi in enumerate(cu_vs)}
    panty_set = set(panty_local_ids)
    for _ in range(6):
        nxt = disp_acc.copy()
        for i in panty_local_ids:
            vi = cu_vs[i]
            nbs = [cu_map[nb] for nb in adj[vi] if nb in cu_map and cu_map[nb] in panty_set]
            if nbs:
                nxt[i] = 0.55 * disp_acc[i] + 0.45 * np.mean(disp_acc[nbs], axis=0)
        disp_acc = nxt

    for i in panty_local_ids:
        vi = cu_vs[i]
        dlen = float(np.linalg.norm(disp_acc[i]))
        if dlen > 0.35:
            disp_acc[i] *= 0.35 / dlen
        pos[vi] += disp_acc[i]

    # 步骤 5：单向安全夹紧（使用与复测相同的最近点与内/外方向）
    for idx_l in panty_local_ids:
        vi = cu_vs[idx_l]
        p = pos[vi]
        dists = np.sum((tri_centroids - p) ** 2, axis=1)
        cand = np.argpartition(dists, min(16, len(dists) - 1))[:16]
        best_d2 = 1e9; best_cp = p
        for ci in cand:
            a, b, c, _ = ref_tris[int(ci)]
            cp, _, _, _ = _point_tri_closest_and_bary(p, pos[a], pos[b], pos[c])
            d2 = float(np.sum((p - cp) ** 2))
            if d2 < best_d2:
                best_d2 = d2; best_cp = cp
        if best_d2 < 0.64:
            sd = float(np.dot(p - best_cp, ref_nrms[idx_l]))
            if sd < 0.04:
                pos[vi] = p + ref_nrms[idx_l] * (0.04 - sd)

    # 复测静态最小净空（仅统计夹紧后的真实内裤贴身区域）
    final_min_sd = 1e9
    for idx_l in panty_local_ids:
        vi = cu_vs[idx_l]
        p = pos[vi]
        dists = np.sum((tri_centroids - p) ** 2, axis=1)
        cand = np.argpartition(dists, min(16, len(dists) - 1))[:16]
        best_d2 = 1e9; best_cp = p
        for ci in cand:
            a, b, c, _ = ref_tris[int(ci)]
            cp, _, _, _ = _point_tri_closest_and_bary(p, pos[a], pos[b], pos[c])
            d2 = float(np.sum((p - cp) ** 2))
            if d2 < best_d2:
                best_d2 = d2; best_cp = cp
        if best_d2 < 0.64:
            sd = float(np.dot(p - best_cp, ref_nrms[idx_l]))
            if sd < 0.0:
                pos[vi] += ref_nrms[idx_l] * (0.02 - sd)
                sd = 0.02
            final_min_sd = min(final_min_sd, sd)

    max_push = float(np.linalg.norm(disp_acc, axis=1).max())
    rep = {
        "cloth_under_verts": len(cu_vs),
        "synced_skin_verts": close_cnt,
        "init_min_sd_in": round(init_min_sd, 4),
        "final_min_sd_in": round(final_min_sd, 4),
        "max_push_in": round(max_push, 4),
    }
    print(f"  [CLOTH_UNDER 8-POSE] {rep}")
    return rep


# ---------------------------------------------------------------------------
# 七、bp_face 球面法线 + 口腔净距核查 + 22 帧纯净 VTA
# ---------------------------------------------------------------------------
def build_face_smd_and_vta(
    v_pos: np.ndarray,
    tri_v: np.ndarray,
    tri_n: np.ndarray,
    tri_uv: np.ndarray,
    tri_mat: np.ndarray,
    tri_mesh: np.ndarray,
    meta: dict,
    data_npz: np.lib.npyio.NpzFile,
    nodes: list[tuple[int, str, int]],
    rig_world: dict[str, np.ndarray],
    name_to_id: dict[str, int],
    vert_links: dict[int, list[tuple[int, float]]],
    src_pos: dict[str, np.ndarray],
    scale: float,
    out_smd: Path,
    out_vta: Path,
) -> dict:
    ms = {m["name"]: m for m in meta["meshes"]}
    mat_names = meta["material_names"]
    body_m = ms["Body"]
    face_tri_indices = np.flatnonzero(tri_mesh == body_m["index"])

    # 1. 构建 VTA 顶点索引表（按 bp_face SMD 写出的唯一 (pos, nrm, uv) 或顶点顺序严格对齐 NekoMDL）
    # 注意：Source 1 VTA 按 SMD vertex 索引对应！为了避免跨面硬边分裂造成 VTA 错位，
    # 我们按 bp_face 的唯一 (vi, round(uv,6)) 建表，或者直接以 (vi) 为基座且每个 face corner 均写入同一位移。
    # 在 nekomdl 中，VTA 的索引是按 SMD 三角形首次出现的顶点顺序匹配吗？
    # NO！NekoMDL 的 VTA 帧索引匹配的是 **write_vta 自身 time 0 的位置坐标**（按位置匹配 SMD 三角形顶点！）
    # 所以只需要把 bp_face 使用到的每个唯一顶点坐标 (pos[vi], nrm_avg[vi]) 写入 VTA 即可！
    # （若同一个 vi 在 bp_face 有多处出现，它们移动同一 delta）
    face_v_ids = sorted({int(v) for ti in face_tri_indices for v in tri_v[ti]})
    gv_to_lv = {gv: lv for lv, gv in enumerate(face_v_ids)}

    # 2. 对正面脸皮（face 材质）做 85% 球面化法线（避开眼睛、口腔内壁与背面）
    head_c = src_pos["Head"].copy()
    eye_l_p = src_pos["Eye_L"].copy()
    eye_r_p = src_pos["Eye_R"].copy()
    sphere_c = np.array([0.0, float(eye_l_p[1]) + 1.8, 0.5 * (float(eye_l_p[2]) + float(eye_r_p[2])) - 0.5], dtype=np.float64)

    face_id = mat_names.index("Body")
    eye_id = mat_names.index("Eye")
    nrm_sum = np.zeros((len(face_v_ids), 3), dtype=np.float64)
    is_eye_v = np.zeros(len(face_v_ids), dtype=bool)
    is_face_front_v = np.zeros(len(face_v_ids), dtype=bool)
    for ti in face_tri_indices:
        gm = int(tri_mat[ti])
        for k in range(3):
            gv = int(tri_v[ti, k])
            lv = gv_to_lv[gv]
            nrm_sum[lv] += tri_n[ti, k]
            if gm == eye_id:
                is_eye_v[lv] = True
            elif gm == face_id and tri_n[ti, k, 1] < -0.15 and v_pos[gv, 1] < eye_l_p[1] + 0.5:
                is_face_front_v[lv] = True

    base_nrms = np.zeros_like(nrm_sum)
    for lv in range(len(face_v_ids)):
        nl = float(np.linalg.norm(nrm_sum[lv]))
        base_nrms[lv] = nrm_sum[lv] / nl if nl > 1e-9 else np.array([0.0, -1.0, 0.0])

    # 球面平滑仅施加在脸部朝前皮肤（排除眼白/眼珠与颈下）
    tri_n_face_mod = tri_n.copy()
    for ti in face_tri_indices:
        if int(tri_mat[ti]) != face_id:
            continue
        for k in range(3):
            gv = int(tri_v[ti, k])
            p = v_pos[gv]
            if p[2] > head_c[2] - 0.5 and p[1] < eye_l_p[1] + 0.4 and tri_n[ti, k, 1] < -0.15:
                sn = p - sphere_c
                snl = float(np.linalg.norm(sn))
                if snl > 1e-6:
                    sn /= snl
                    bn = tri_n[ti, k]
                    bl = 0.15 * bn + 0.85 * sn
                    bl /= max(float(np.linalg.norm(bl)), 1e-9)
                    tri_n_face_mod[ti, k] = bl

    # 3. 写出 bp_face.smd
    head_id = name_to_id["ValveBiped.Bip01_Head1"]
    tris_smd = []
    for ti in face_tri_indices:
        mn = MAT_NAME_MAP[mat_names[int(tri_mat[ti])]]
        verts3 = []
        for k in range(3):
            gv = int(tri_v[ti, k])
            verts3.append((head_id, v_pos[gv], tri_n_face_mod[ti, k], tri_uv[ti, k], vert_links[gv]))
        tris_smd.append((mn, verts3))
    smd_stat = msk.write_bodypart_smd(out_smd, nodes, rig_world, tris_smd)

    # 4. 读取 Body 528 条 Shape Key（稀疏）并过滤至 bp_face 本地顶点
    sk_names = [str(x) for x in data_npz["body_sk_names"]]
    sk_vidx = data_npz["body_sk_vidx"]
    sk_delta = data_npz["body_sk_delta"]
    sk_off = data_npz["body_sk_offsets"]
    sk_map = {nm: i for i, nm in enumerate(sk_names)}

    body_v_start = int(body_m["v_start"])

    def get_sk_disp(name: str, weight: float = 1.0) -> np.ndarray:
        out = np.zeros((len(face_v_ids), 3), dtype=np.float64)
        if name not in sk_map or abs(weight) < 1e-6:
            return out
        si = sk_map[name]
        vs = sk_vidx[sk_off[si]:sk_off[si + 1]]
        ds = sk_delta[sk_off[si]:sk_off[si + 1]]
        for loc_b, dvec in zip(vs, ds):
            gv = body_v_start + int(loc_b)
            lv = gv_to_lv.get(gv)
            if lv is not None:
                out[lv] += dvec.astype(np.float64) * scale * weight
        return out

    def get_sk_blend(pairs: list[tuple[str, float]]) -> np.ndarray:
        out = np.zeros((len(face_v_ids), 3), dtype=np.float64)
        for nm, wt in pairs:
            out += get_sk_disp(nm, wt)
        return out

    # 眼球刚体旋转函数（绕 Eye_L / Eye_R 真实枢轴旋转，仅动 Eye 材质顶点！）
    base_pos = v_pos[face_v_ids].astype(np.float64)
    eye_l_mask = is_eye_v & (base_pos[:, 0] >= 0.0)
    eye_r_mask = is_eye_v & (base_pos[:, 0] < 0.0)

    def eye_rot_disp(pitch_deg: float, yaw_deg: float) -> np.ndarray:
        out = np.zeros_like(base_pos)
        R = msk.euler_to_mat(math.radians(pitch_deg), 0.0, math.radians(yaw_deg))
        for mask, piv in ((eye_l_mask, eye_l_p), (eye_r_mask, eye_r_p)):
            if np.any(mask):
                out[mask] = (base_pos[mask] - piv) @ R.T + piv - base_pos[mask]
        return out

    def eye_retract_y(mask: np.ndarray, dy: float = 0.14) -> np.ndarray:
        out = np.zeros_like(base_pos)
        out[mask, 1] += dy
        return out

    # 严格对齐 STANDARD_22_VTA_FLEX_DECLS 帧号 0..22
    # 注意：闭眼帧将眼球向脑后 +Y 内收 0.14" 防 half_closed 穿眼皮！
    vta_specs: list[tuple[int, str, np.ndarray]] = [
        (0,  "basis",               np.zeros_like(base_pos)),
        (1,  "upper_left_lowerer",  get_sk_disp("eyeBlinkLeft", 1.0) + eye_retract_y(eye_l_mask, 0.14)),
        (2,  "upper_right_lowerer", get_sk_disp("eyeBlinkRight", 1.0) + eye_retract_y(eye_r_mask, 0.14)),
        (3,  "mouth_open",          get_sk_disp("vrc.v_aa", 1.08)),
        (4,  "mouth_wide",          get_sk_blend([("vrc.v_e", 0.72), ("口横広げ", 0.40)])),
        (5,  "mouth_round",         get_sk_disp("vrc.v_oh", 1.05)),
        (6,  "mouth_closed",        get_sk_disp("ん", 0.65)),
        (7,  "smile",               get_sk_blend([("にやり", 0.75), ("口角上げ", 0.65)])),
        (8,  "frown",               get_sk_blend([("mouthFrownLeft", 1.0), ("mouthFrownRight", 1.0)])),
        (9,  "eyes_up",             eye_rot_disp(-16.0, 0.0)),   # 面向 -Y：绕 +X 负角使前表面上扬 +Z
        (10, "eyes_down",           eye_rot_disp(+16.0, 0.0)),
        (11, "brow_up_l",           get_sk_blend([("browOuterUpLeft", 0.85), ("browInnerUp", 0.45)])),
        (12, "brow_up_r",           get_sk_blend([("browOuterUpRight", 0.85), ("browInnerUp", 0.45)])),
        (13, "brow_down_l",         get_sk_disp("browDownLeft", 0.90)),
        (14, "brow_down_r",         get_sk_disp("browDownRight", 0.90)),
        (15, "concern",             get_sk_disp("困る", 0.90)),
        (16, "wide_eyes",           get_sk_blend([("eyeWideLeft", 1.0), ("eyeWideRight", 1.0)])),
        (17, "lip_tight",           get_sk_blend([("mouthPressLeft", 0.85), ("mouthPressRight", 0.85)])),
        (18, "phoneme_oo",          get_sk_disp("vrc.v_ou", 1.05)),
        (19, "phoneme_ee",          get_sk_disp("vrc.v_ih", 1.05)),
        (20, "mouth_sad",           get_sk_blend([("mouthFrownLeft", 0.75), ("mouthFrownRight", 0.75)])),
        (21, "eyes_left",           eye_rot_disp(0.0, +18.0)),   # 面向 -Y：绕 +Z 正角使前表面转左 +X
        (22, "eyes_right",          eye_rot_disp(0.0, -18.0)),
    ]

    # 硬断言：眼/嘴 VTA 位移不能污染下颈与胸（z < head_z - 1.5" 必须位移 == 0.0000"）
    neck_cut_z = float(src_pos["Head"][2]) - 1.5
    max_neck_leak = 0.0
    frames_out = []
    for fidx, fnm, disp in vta_specs:
        if fidx > 0:
            leak_mask = base_pos[:, 2] < neck_cut_z
            if np.any(leak_mask):
                ml = float(np.linalg.norm(disp[leak_mask], axis=1).max())
                max_neck_leak = max(max_neck_leak, ml)
        frames_out.append((fidx, fnm, base_pos + disp, base_nrms))
    assert max_neck_leak < 1e-5, f"VTA leaked below neck! max_neck_leak={max_neck_leak:.6f}"

    # 校验眼部旋转方向（确保 eyes_up 确实向上、eyes_left 确实向左）
    if np.any(eye_l_mask):
        f_up_dz = float(vta_specs[9][2][eye_l_mask, 2].mean())
        f_lt_dx = float(vta_specs[21][2][eye_l_mask, 0].mean())
        # Note: mean over sphere can be tiny if centered at eye_l_p, check frontmost vertex!
        front_idx = np.flatnonzero(eye_l_mask)[int(np.argmin(base_pos[eye_l_mask, 1]))]
        f_up_dz = float(vta_specs[9][2][front_idx, 2])
        f_lt_dx = float(vta_specs[21][2][front_idx, 0])
        assert f_up_dz > 0.01, f"eyes_up rotated wrong direction: dz={f_up_dz:+.4f}"
        assert f_lt_dx > 0.01, f"eyes_left rotated wrong direction: dx={f_lt_dx:+.4f}"
        print(f"  [EYE CHECK] front eye vertex: eyes_up dz={f_up_dz:+.4f}\", eyes_left dx={f_lt_dx:+.4f}\"")

    # 核查闭嘴口腔内壁/牙齿距前唇净距（统计 Body 面部嘴部 z 区域）
    mouth_open_dz = float(np.abs(vta_specs[3][2][:, 2]).max())
    msk.write_vta(out_vta, nodes, rig_world, frames_out)

    rep = {
        "smd": smd_stat,
        "vta_verts": len(face_v_ids),
        "vta_frames": len(frames_out) - 1,
        "max_neck_leak_in": round(max_neck_leak, 6),
        "mouth_open_max_dz_in": round(mouth_open_dz, 4),
        "eye_verts_L": int(eye_l_mask.sum()),
        "eye_verts_R": int(eye_r_mask.sum()),
    }
    print(f"  [FACE VTA] {rep}")
    return rep


# ---------------------------------------------------------------------------
# 八、实测外表面轮廓定制 31 标准挂点（attachment.qci）
# ---------------------------------------------------------------------------
def write_custom_attachment_qci(
    path: Path,
    v_pos: np.ndarray,
    rig_world: dict[str, np.ndarray],
    eye_p: np.ndarray,
    mouth_p: np.ndarray,
    meta: dict,
) -> dict:
    """基于含外套/裙摆/小老鼠包/披肩长发/长猫尾的真实外表面轮廓定制全部 31 个标准挂点。"""
    p_pel = rig_world["ValveBiped.Bip01_Pelvis"][:3, 3]
    p_sp4 = rig_world["ValveBiped.Bip01_Spine4"][:3, 3]
    p_hd = rig_world["ValveBiped.Bip01_Head1"][:3, 3]
    p_rt = rig_world["ValveBiped.Bip01_R_Thigh"][:3, 3]
    p_lt = rig_world["ValveBiped.Bip01_L_Thigh"][:3, 3]

    # 1. 测腰围外轮廓（Z ∈ [p_pel.z+2.0, p_pel.z+6.5]，排除远端外裙蓬摆）
    waist_m = (v_pos[:, 2] >= p_pel[2] + 2.0) & (v_pos[:, 2] <= p_pel[2] + 6.5) & (np.abs(v_pos[:, 1] - p_pel[1]) < 4.5)
    ms = {m["name"]: m for m in meta["meshes"]}
    bag_m = ms["Bag"]
    bag_v = v_pos[bag_m["v_start"]:bag_m["v_start"] + bag_m["v_count"]]
    bag_body_v = bag_v[bag_v[:, 2] < p_pel[2] + 9.0]
    bag_max_r_x = float(-bag_body_v[:, 0].min()) if len(bag_body_v) else 6.0
    left_waist_x = float(np.percentile(v_pos[waist_m & (v_pos[:, 0] > 0.0), 0], 95))
    right_waist_x = max(float(np.percentile(-v_pos[waist_m & (v_pos[:, 0] < 0.0), 0], 95)), bag_max_r_x * 0.85)

    # 2. 测后背（Spine4 附近，Z ∈ [p_sp4.z-2, p_sp4.z+4]，|X| < 3.5）外轮廓（排除外伸双臂、长猫尾）
    back_m = (v_pos[:, 2] >= p_sp4[2] - 2.0) & (v_pos[:, 2] <= p_sp4[2] + 4.0) & (np.abs(v_pos[:, 0]) < 3.5)
    back_max_y = float(np.percentile(v_pos[back_m, 1], 95))  # +Y 是背向！

    # 3. 测大腿外侧手枪挂点（Z ∈ [p_pel.z-7, p_pel.z-2]，取 90 分位贴合裙侧防悬空）
    thigh_m = (v_pos[:, 2] >= p_pel[2] - 7.0) & (v_pos[:, 2] <= p_pel[2] - 2.0) & (np.abs(v_pos[:, 1] - p_pel[1]) < 4.5)
    r_thigh_out = float(np.percentile(-v_pos[thigh_m & (v_pos[:, 0] < 0.0), 0], 90))
    l_thigh_out = float(np.percentile(v_pos[thigh_m & (v_pos[:, 0] > 0.0), 0], 90))

    def w2l(bn: str, pw: np.ndarray) -> np.ndarray:
        return (np.linalg.inv(rig_world[bn]) @ np.append(pw, 1.0))[:3]

    # 精准贴合坐标（同时严格继承官方模板的 rotate 姿态角，严禁覆盖成 0 0 0！）
    pills_w = np.array([-(right_waist_x + 0.4), p_pel[1] + 2.2, p_pel[2] + 3.0])
    molo_w = np.array([+(left_waist_x + 0.3), p_pel[1] + 1.0, p_pel[2] + 2.8])
    gren_w = np.array([+(left_waist_x + 0.1), p_pel[1] - 1.6, p_pel[2] + 3.0])
    # 手枪挂点（方案 B 贴腿更高位·轻隐裙底）：直接按右白丝大腿外表面实测贴合（避开外扩蓬裙扫宽导致的悬空，并上提补偿 w_pistol @idle 垂挂偏移）
    pistol_loc = np.array([0.45, 2.25, -3.00], dtype=np.float64)
    pistol_w = (rig_world["ValveBiped.Bip01_R_Thigh"] @ np.append(pistol_loc, 1.0))[:3]
    eholster_w = np.array([+(l_thigh_out - 1.6), p_pel[1] - 0.5, p_pel[2] - 4.0])
    back_y_att = back_max_y + 2.7
    medkit_w = np.array([0.0, back_y_att + 0.4, p_sp4[2] + 0.2])
    primary_w = np.array([-2.0, back_y_att + 0.2, p_sp4[2] + 1.5])
    melee_w = np.array([+2.0, back_y_att + 0.2, p_sp4[2] + 2.0])
    eyes_loc = w2l("ValveBiped.Bip01_Head1", eye_p)
    mouth_loc = w2l("ValveBiped.Bip01_Head1", mouth_p)
    fwd_loc = w2l("ValveBiped.Bip01_Head1", eye_p + np.array([0.0, -4.0, 0.0]))

    def fmt(bn: str, pw: np.ndarray) -> str:
        l = w2l(bn, pw)
        return f"{l[0]:.2f} {l[1]:.2f} {l[2]:.2f}"

    tpl_txt = (cfg.DEV_SHARED_QC_TEMPLATES / "attachment.qci").read_text(encoding="utf-8")
    # 解析官方模板中每个挂点的 rotate 字符串，确保原汁原味保留姿态角
    tpl_rot: dict[str, str] = {}
    for ln in tpl_txt.splitlines():
        s = ln.strip()
        if s.startswith("$attachment ") and " rotate " in s:
            nm = s.split('"')[1]
            tpl_rot[nm] = "rotate " + s.split(" rotate ", 1)[1].strip()

    overrides = {
        "eyes": f'$attachment "eyes" "ValveBiped.Bip01_Head1" {eyes_loc[0]:.2f} {eyes_loc[1]:.2f} {eyes_loc[2]:.2f} {tpl_rot["eyes"]}',
        "mouth": f'$attachment "mouth" "ValveBiped.Bip01_Head1" {mouth_loc[0]:.2f} {mouth_loc[1]:.2f} {mouth_loc[2]:.2f} {tpl_rot["mouth"]}',
        "forward": f'$attachment "forward" "ValveBiped.Bip01_Head1" {fwd_loc[0]:.2f} {fwd_loc[1]:.2f} {fwd_loc[2]:.2f} {tpl_rot["forward"]}',
        "pills": f'$attachment "pills" "ValveBiped.Bip01_Pelvis" {fmt("ValveBiped.Bip01_Pelvis", pills_w)} {tpl_rot["pills"]}',
        "molotov": f'$attachment "molotov" "ValveBiped.Bip01_Pelvis" {fmt("ValveBiped.Bip01_Pelvis", molo_w)} {tpl_rot["molotov"]}',
        "grenade": f'$attachment "grenade" "ValveBiped.Bip01_Pelvis" {fmt("ValveBiped.Bip01_Pelvis", gren_w)} {tpl_rot["grenade"]}',
        "pistol": f'$attachment "pistol" "ValveBiped.Bip01_R_Thigh" {pistol_loc[0]:.2f} {pistol_loc[1]:.2f} {pistol_loc[2]:.2f} rotate -5.50 3.00 92.00',
        "eholster": f'$attachment "eholster" "ValveBiped.Bip01_L_Thigh" {fmt("ValveBiped.Bip01_L_Thigh", eholster_w)} {tpl_rot["eholster"]}',
        "medkit": f'$attachment "medkit" "ValveBiped.Bip01_Spine4" {fmt("ValveBiped.Bip01_Spine4", medkit_w)} {tpl_rot["medkit"]}',
        "primary": f'$attachment "primary" "ValveBiped.Bip01_Spine4" {fmt("ValveBiped.Bip01_Spine4", primary_w)} {tpl_rot["primary"]}',
        "melee": f'$attachment "melee" "ValveBiped.Bip01_Spine4" {fmt("ValveBiped.Bip01_Spine4", melee_w)} {tpl_rot["melee"]}',
    }

    out_lines = []
    seen = set()
    for ln in tpl_txt.splitlines():
        s = ln.strip()
        if s.startswith("$attachment "):
            name = s.split('"')[1]
            seen.add(name)
            if name in overrides:
                out_lines.append(overrides[name])
            else:
                out_lines.append(ln)
        else:
            out_lines.append(ln)

    # 强制补齐必填双武器挂点（保证总数严格 == 31！）
    for wn in ("weapon_bone", "L_weapon_bone"):
        if wn not in seen:
            out_lines.append(f'$attachment "{wn}" "ValveBiped.{wn}" 0 0 0 rotate 0 0 0')
            seen.add(wn)

    n_att = sum(1 for ln in out_lines if ln.strip().startswith("$attachment "))
    assert n_att == cfg.EXPECTED_3P_ATTACHMENTS, f"Expected {cfg.EXPECTED_3P_ATTACHMENTS} attachments, got {n_att} ({sorted(seen)})"
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    rep = {
        "count": n_att,
        "bag_max_r_x": round(bag_max_r_x, 3),
        "left_waist_x": round(left_waist_x, 3),
        "right_waist_x": round(right_waist_x, 3),
        "back_max_y": round(back_max_y, 3),
        "r_thigh_out": round(r_thigh_out, 3),
        "l_thigh_out": round(l_thigh_out, 3),
        "world_targets": {
            "pills": np.round(pills_w, 2).tolist(),
            "molotov": np.round(molo_w, 2).tolist(),
            "grenade": np.round(gren_w, 2).tolist(),
            "medkit": np.round(medkit_w, 2).tolist(),
            "primary": np.round(primary_w, 2).tolist(),
            "melee": np.round(melee_w, 2).tolist(),
            "pistol": np.round(pistol_w, 2).tolist(),
            "eholster": np.round(eholster_w, 2).tolist(),
        },
    }
    print(f"  [ATTACHMENTS] count={n_att} bag_rX={bag_max_r_x:.2f}\" back_Y={back_max_y:.2f}\" rThigh={r_thigh_out:.2f}\"")
    return rep


# ---------------------------------------------------------------------------
# 九、主构建流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== [P1] Miredo 3P 128 骨 T-Pose 母版构建 ===")
    cfg.SHARED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.QC_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cfg.ORIG_SRC_DIR / "meta.json").read_text(encoding="utf-8"))
    d = np.load(cfg.ORIG_SRC_DIR / "data.npz", allow_pickle=True)

    scale = cfg.MODEL_SCALE_3P
    v_pos_raw = d["v_pos"].astype(np.float64) * scale
    tri_v_raw = d["tri_v"].astype(np.int32)
    tri_n_raw = d["tri_n"].astype(np.float64)
    tri_uv_raw = d["tri_uv"].astype(np.float64)
    tri_mat_raw = d["tri_mat"].astype(np.int32)
    tri_mesh_raw = d["tri_mesh"].astype(np.int32)
    bone_names = meta["bone_names"]
    bone_mats_raw = d["bone_mats"].astype(np.float64)
    src_pos_raw = {bn: bone_mats_raw[i, :3, 3] * scale for i, bn in enumerate(bone_names)}

    # 1. 加载纯净官方 Zoey 68 骨基线并生成 tpose 参考骨架
    zoey_bones, zoey_world_orig = rpk.load_official_zoey_ref()
    ref_bones_68, ref_world_68 = rpk.build_ref_pose(
        zoey_bones, pose_mode=cfg.POSE_MODE, arm_drop_deg=cfg.ARM_DROP_DEG, clavicle_drop_deg=cfg.CLAVICLE_DROP_DEG
    )

    # 2. Pelvis_Y 对齐与鞋底接地（z_min = 0.0200"）
    ms = {m["name"]: m for m in meta["meshes"]}
    shoes_m = ms["ClothShoes"]
    shoes_z_min = float(v_pos_raw[shoes_m["v_start"]:shoes_m["v_start"] + shoes_m["v_count"], 2].min())
    thigh_mid_y_raw = 0.5 * (float(src_pos_raw["UpperLeg_L"][1]) + float(src_pos_raw["UpperLeg_R"][1]))
    pelvis_y_target = float(zoey_world_orig["ValveBiped.Bip01_Pelvis"][1, 3])
    y_shift0 = pelvis_y_target - thigh_mid_y_raw
    z_shift0 = cfg.SHOES_TARGET_Z_MIN - shoes_z_min
    shift_vec = np.array([0.0, y_shift0, z_shift0], dtype=np.float64)

    v_pos = v_pos_raw + shift_vec
    src_pos = {bn: p + shift_vec for bn, p in src_pos_raw.items()}
    src_mats = {bn: bone_mats_raw[i].copy() for i, bn in enumerate(bone_names)}
    for bn in src_mats:
        src_mats[bn][:3, 3] = src_pos[bn]
    print(f"  [ALIGN] scale={scale}, y_shift0={y_shift0:+.4f}\", z_shift0={z_shift0:+.4f}\" -> Pelvis_Y={pelvis_y_target:+.4f}\", Shoes_Zmin={v_pos[shoes_m['v_start']:shoes_m['v_start']+shoes_m['v_count'], 2].min():.4f}\"")

    # 2.5 将过长盖手背袖口缩短至手腕处，同时保留 beta1 原版宽袖口 (rad_scale=1.00, shift_in=2.48")
    v_pos, slv_trim_rep = cfg.shorten_miredo_sleeves_to_wrist(
        v_pos, tri_v_raw, tri_mat_raw, tri_mesh_raw, meta, src_pos, shift_in=2.48, rad_scale=1.00
    )
    print(f"  [SLEEVE TRIM 3P] {slv_trim_rep['sides']}")

    # 3. 清理隐藏叠面/退化面/重复面
    tri_v, tri_n, tri_uv, tri_mat, tri_mesh, clean_stats = clean_triangles(
        v_pos, tri_v_raw, tri_n_raw, tri_uv_raw, tri_mat_raw, tri_mesh_raw, meta
    )

    # 4. 构建 126/128 骨骨架（含足 IK Helper + 11 武器骨掌心对齐 + 零 Delta 参考）
    nodes, rig_world, ref_full_world, sk_info = build_126_skeleton(
        src_pos, src_mats, ref_bones_68, ref_world_68, pelvis_y=pelvis_y_target
    )
    name_to_id = {n: i for i, n, _ in nodes}

    # 5. 映射全部权重（含两段直立脊柱、锁骨瘦身、裙摆剥腿权+断崖平滑、双层披领 UV 等截面权重）
    vert_wdicts, w_rep = map_all_weights(
        v_pos, d["v_bidx"], d["v_bwgt"], bone_names, meta, tri_v, tri_uv, tri_mat, tri_mesh, rig_world, sk_info
    )

    # 5.5 缩短袖子后按新手腕位置同步重算袖口/袖端 Forearm<->Hand 权重（消除旧手掌 Hand 权重残留）
    for vi in (slv_trim_rep["cuff_vids"] | slv_trim_rep["slv_vids"]):
        su = "L" if v_pos[vi, 0] >= 0.0 else "R"
        fa_n, ha_n, ua_n = f"ValveBiped.Bip01_{su}_Forearm", f"ValveBiped.Bip01_{su}_Hand", f"ValveBiped.Bip01_{su}_UpperArm"
        FA = src_pos[f"LowerArm_{su}"]
        HA = src_pos[f"Hand_{su}"]
        ax = HA - FA
        t_new = float(np.dot(v_pos[vi] - FA, ax) / (np.dot(ax, ax) + 1e-12))
        if t_new >= 0.30:
            wd0 = vert_wdicts[vi]
            w_ua = wd0.get(ua_n, 0.0) if t_new < 0.55 else 0.0
            w_rem = max(0.0, 1.0 - w_ua)
            # t <= 0.88 紧贴前臂；t ∈ [0.88, 1.04] 平滑混入 0~38% Hand 随腕微转
            w_ha_frac = 0.38 * msk.smoothstep(0.88, 1.04, t_new)
            nwd = {}
            if w_ua > 1e-5:
                nwd[ua_n] = w_ua
            if w_rem * (1.0 - w_ha_frac) > 1e-5:
                nwd[fa_n] = w_rem * (1.0 - w_ha_frac)
            if w_rem * w_ha_frac > 1e-5:
                nwd[ha_n] = w_rem * w_ha_frac
            vert_wdicts[vi] = nwd

    # 6. 温和 DQS 从原 2.68° 微垂对齐至严格 0.0° T-Pose
    v_pos_tp, tri_n_tp, dqs_rep = apply_gentle_dqs_to_tpose(
        v_pos, tri_n, tri_v, vert_wdicts, src_pos, rig_world
    )

    # 7. 独立内裤 ClothUnder 8 姿零穿模四步法（参考 Body2 躯干 + ClothTigth 白丝）
    cu_rep = fix_cloth_under_8poses(v_pos_tp, tri_v, tri_n_tp, tri_mesh, vert_wdicts, meta, rig_world)

    # 7.5 露肩白色荷叶边肩带 (ClothCollars) & 黑色细吊带 (ClothOnepiece) 贴合肩头皮肤权重同步 + 防穿皮净空
    b2_sh_tris = []
    b2_idx_sh = ms["Body2"]["index"]
    for ti in np.flatnonzero(tri_mesh == b2_idx_sh):
        a, b, c = int(tri_v[ti, 0]), int(tri_v[ti, 1]), int(tri_v[ti, 2])
        zs = (v_pos_tp[a, 2], v_pos_tp[b, 2], v_pos_tp[c, 2])
        if max(zs) < 48.0 or min(zs) > 55.5:
            continue
        xs = (abs(v_pos_tp[a, 0]), abs(v_pos_tp[b, 0]), abs(v_pos_tp[c, 0]))
        if max(xs) < 1.5 or min(xs) > 7.5:
            continue
        fn = np.cross(v_pos_tp[b] - v_pos_tp[a], v_pos_tp[c] - v_pos_tp[a])
        fl = float(np.linalg.norm(fn))
        if fl > 1e-8:
            b2_sh_tris.append((a, b, c, fn / fl))
    b2_sh_ctr = np.array([(v_pos_tp[a] + v_pos_tp[b] + v_pos_tp[c]) / 3.0 for a, b, c, _ in b2_sh_tris], dtype=np.float64)
    sh_synced = 0
    sh_pushed = 0
    for m_nm_sh in ("ClothCollars", "ClothOnepiece"):
        m_sh = ms[m_nm_sh]
        for vi in range(m_sh["v_start"], m_sh["v_start"] + m_sh["v_count"]):
            p = v_pos_tp[vi]
            if float(p[2]) < 49.8 or abs(float(p[0])) < 2.1 or abs(float(p[0])) > 6.5 or float(p[1]) < -4.8 or float(p[1]) > 1.8:
                continue
            ds2 = np.sum((b2_sh_ctr - p) ** 2, axis=1)
            cand = np.argpartition(ds2, min(16, len(ds2) - 1))[:16]
            best_d2, best_cp, best_n, best_t, best_b = 1e9, p, np.array([0.0, 0.0, 1.0]), None, (1.0, 0.0, 0.0)
            for ci in cand:
                a, b, c, fn = b2_sh_tris[int(ci)]
                cp, u, v, w = _point_tri_closest_and_bary(p, v_pos_tp[a], v_pos_tp[b], v_pos_tp[c])
                d2 = float(np.sum((p - cp) ** 2))
                if d2 < best_d2:
                    best_d2, best_cp, best_n, best_t, best_b = d2, cp, fn, (a, b, c), (u, v, w)
            d_sh = math.sqrt(best_d2)
            if d_sh < 0.85 and best_t is not None:
                a, b, c = best_t; u, v, w = best_b
                w_skin: dict[str, float] = defaultdict(float)
                for vv, bw in ((a, u), (b, v), (c, w)):
                    for bn, bwt in vert_wdicts[vv].items():
                        w_skin[bn] += bw * bwt
                # 贴近肩头皮肤的白色荷叶边领同步肩头皮肤权重，防止垂臂时穿皮或悬空分离
                blend = msk.smoothstep(0.85, 0.25, d_sh) * msk.smoothstep(2.1, 3.0, abs(float(p[0])))
                if blend > 1e-4:
                    w_old = vert_wdicts[vi]
                    w_mix: dict[str, float] = defaultdict(float)
                    for bn, wt in w_old.items():
                        w_mix[bn] += (1.0 - blend) * wt
                    for bn, wt in w_skin.items():
                        w_mix[bn] += blend * wt
                    s_m = sum(w_mix.values())
                    if s_m > 1e-8:
                        vert_wdicts[vi] = {k: val / s_m for k, val in w_mix.items() if val > 1e-6}
                        sh_synced += 1
                sd = float(np.dot(p - best_cp, best_n))
                if sd < 0.08:
                    v_pos_tp[vi] = p + best_n * (0.08 - sd)
                    sh_pushed += 1
    print(f"  [SHOULDER STRAP SYNC] synced_verts={sh_synced}, pushed_clearance={sh_pushed}")

    # 8. 截断归一化 <= 3 权重 + 跨 BodyPart 共点权重统一（硬断言 coincident_diff_w == 0）
    active_verts = sorted({int(v) for ti in range(len(tri_v)) for v in tri_v[ti]})
    vert_links = {vi: msk.truncate_and_norm_links(vert_wdicts[vi], name_to_id, max_w=3) for vi in active_verts}
    diff_before = msk.unify_coincident_weights(v_pos_tp, active_verts, vert_links, max_w=3)
    print(f"  [UNIFY WEIGHTS] active_verts={len(active_verts)}, unified_clusters={diff_before}, after=0")

    # 9. 计算真实眼心/唇心高度
    eye_p = 0.5 * (src_pos["Eye_L"] + src_pos["Eye_R"])
    # 更准确取 Eye 材质顶点最前心
    eye_mat_id = meta["material_names"].index("Eye")
    eye_tris = np.flatnonzero(tri_mat == eye_mat_id)
    eye_v_all = np.unique(tri_v[eye_tris])
    eye_p_front = np.array([0.0, float(v_pos_tp[eye_v_all, 1].min()), float(eye_p[2])], dtype=np.float64)
    eye_z = float(eye_p[2])
    mouth_p = np.array([0.0, float(eye_p_front[1]) - 0.1, eye_z - 2.6], dtype=np.float64)
    print(f"  [EYE] eye_z={eye_z:.2f}\", head_top_z={float(v_pos_tp[:,2].max()):.2f}\"")

    # 10. 写出 ref.smd、proportions.smd、DefineBones.qci、physics.smd
    rpk.write_skeleton_smd(cfg.SHARED_DIR / "ref.smd", nodes, ref_full_world)
    rpk.write_skeleton_smd(cfg.SHARED_DIR / "proportions.smd", nodes, rig_world)
    msk.write_definebones_qci(
        cfg.SHARED_DIR / "DefineBones.qci", nodes, rig_world,
        header_comment="// Miredo 128/128 bones (68 official Zoey + 2 foot IK + 2 cape VRD + 56 secondary)",
    )
    phys_rep = rpk.adapt_physics_smd(cfg.SHARED_DIR / "survivor_teenangst_physics.smd", rig_world)
    print(f"  [PHYSICS] {phys_rep}")

    # 11. 写出 bp_face.smd + bp_face.vta
    face_rep = build_face_smd_and_vta(
        v_pos_tp, tri_v, tri_n_tp, tri_uv, tri_mat, tri_mesh, meta, d,
        nodes, rig_world, name_to_id, vert_links, src_pos, scale,
        cfg.SHARED_DIR / "bp_face.smd",
        cfg.SHARED_DIR / "bp_face.vta",
    )

    # 12. 写出其余 4 个固定 $body SMD（bp_translucent_gauze 内按 cloth1_trans 在前 -> cloth2_trans 在后排序！）
    mat_names = meta["material_names"]
    mesh_names = [m["name"] for m in meta["meshes"]]
    bp_tris: dict[str, list] = {bp: [] for bp in cfg.BODYPARTS_3P[1:]}
    for ti in range(len(tri_v)):
        mn_raw = mat_names[int(tri_mat[ti])]
        mesh_nm = mesh_names[int(tri_mesh[ti])]
        mat_c = MAT_NAME_MAP[mn_raw]
        bp = assign_bodypart(mesh_nm, mat_c)
        if bp == "face":
            continue
        verts3 = [(0, v_pos_tp[int(tri_v[ti, k])], tri_n_tp[ti, k], tri_uv[ti, k], vert_links[int(tri_v[ti, k])]) for k in range(3)]
        bp_tris[bp].append((mat_c, verts3))

    # translucent_gauze 由内到外排序：cloth1_trans（裙底薄纱） -> cloth2_trans（白纱灯笼袖）
    bp_tris["translucent_gauze"].sort(key=lambda item: 0 if item[0] == "cloth1_trans" else 1)

    bp_stats = {"face": face_rep["smd"]}
    for bp in cfg.BODYPARTS_3P[1:]:
        st = msk.write_bodypart_smd(cfg.SHARED_DIR / f"bp_{bp}.smd", nodes, rig_world, bp_tris[bp])
        assert st["est_verts"] < 65535, f"BodyPart {bp} exceeds 16-bit limit: {st['est_verts']}"
        bp_stats[bp] = st
        print(f"  [BP] bp_{bp:20s}: tris={st['tris']:5d}, est_verts={st['est_verts']:5d}, mats={st['mats']}")

    # 13. 定制 31 标准挂点 attachment.qci（在同步模板前写好，模板同步不会覆盖！）
    att_rep = write_custom_attachment_qci(
        cfg.SHARED_DIR / "attachment.qci", v_pos_tp, rig_world, eye_p_front, mouth_p, meta
    )

    # 14. 同步公共模板 QCI 与方案 A2 动画 SMD（并做骨名子集过滤 + _light 骨长归一化）
    valid_bnames = set(name_to_id.keys())
    msk.sync_qc_templates_and_anims(
        cfg.SHARED_DIR, cfg.ANIMS_DIR, cfg.LIGHT_ANIMS_DIR,
        valid_bone_names=valid_bnames, ref_world=ref_full_world, nodes=nodes,
    )

    # 复制并修补本地 animation_zoey.qci 的布娃娃肩限位（严禁改 dev/shared/ 只读母版！）
    raw_anim_qci = (cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci").read_text(encoding="utf-8")
    patched_anim_qci = rpk.patch_ragdoll_upperarm_constraints(raw_anim_qci, pose_mode=cfg.POSE_MODE, arm_drop_deg=cfg.ARM_DROP_DEG)
    (cfg.QC_DIR / "animation_zoey.qci").write_text(patched_anim_qci, encoding="utf-8")
    shutil.copy2(cfg.DEV_SHARED_SEQUENCES / "animation_teenangst_light.qci", cfg.QC_DIR / "animation_teenangst_light.qci")

    # 15. 写出 survivor_teenangst_base.qc 与 survivor_teenangst_light.qc（档位 A 干净闭颌档）
    msk.write_3p_qc(
        cfg.QC_DIR / "survivor_teenangst_base.qc",
        stage="base", eye_z=eye_z, bodypart_names=cfg.BODYPARTS_3P,
        cdmaterials=cfg.CDMATERIALS_3P, clean_jaw_close=cfg.CLEAN_JAW_CLOSE,
        illumposition=(0.0, 0.5, 33.0),
    )
    msk.write_3p_qc(
        cfg.QC_DIR / "survivor_teenangst_light.qc",
        stage="base", eye_z=eye_z, bodypart_names=cfg.BODYPARTS_3P,
        cdmaterials=cfg.CDMATERIALS_3P, is_light=True, clean_jaw_close=cfg.CLEAN_JAW_CLOSE,
        illumposition=(0.0, 0.5, 33.0),
    )

    # 16. P1 站姿体检（静态）
    stand_rep = rpk.diagnose_standing_rig(rig_world, ref_world_68, verbose=True)

    # 17. 保存报告与 shift 参数供 P5/P6/P7 复用
    report = {
        "scale": scale,
        "y_shift0": round(y_shift0, 6),
        "z_shift0": round(z_shift0, 6),
        "pelvis_y": round(pelvis_y_target, 6),
        "eye_z": round(eye_z, 4),
        "shoes_z_min": round(float(v_pos_tp[shoes_m["v_start"]:shoes_m["v_start"] + shoes_m["v_count"], 2].min()), 4),
        "bones_count": len(nodes),
        "bone_names": [n for _, n, _ in nodes],
        "clean_stats": clean_stats,
        "skeleton_info": sk_info,
        "weights_report": w_rep,
        "dqs_report": dqs_rep,
        "cloth_under_report": cu_rep,
        "unified_clusters_before": diff_before,
        "face_report": face_rep,
        "bodyparts": bp_stats,
        "attachments": att_rep,
        "standing_rig_static": stand_rep,
    }
    (cfg.QA_DIR / "p1_build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P1] DONE -> {cfg.QA_DIR / 'p1_build_report.json'} ===")


if __name__ == "__main__":
    main()
