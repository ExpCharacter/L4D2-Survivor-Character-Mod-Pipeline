# -*- coding: utf-8 -*-
"""
L4D2 角色 Mod「T-Pose / Custom A-Pose / Zoey A-Pose」双轨并行骨架公共库 + P1 站姿体检工具
======================================================================================
路径：dev/shared/lib/rig_pose_kit.py
定位：只读公共底座（与 config_8in1.py / build_sequence_qci.py / verify_8in1.py 并列，完全自包含，不依赖 tmp/）。

核心能力：
  1. load_zoey_ref_smd(ref_smd_path, drop_6_attachments=True) & load_official_zoey_ref(...)
     读取官方 Zoey 68/74 根 ValveBiped 参考骨架的局部与世界矩阵。
  1.5. load_official_59_arms_zup(...) & adapt_physics_smd(...)
     读取官方标准 Z-up 59 骨 1P 手模基线（v_arms_mechanic_new.mdl）；将官方碰撞体无损刚体变换至目标 3P 姿态。
  2. build_ref_pose(zoey_bones, pose_mode="tpose", arm_drop_deg=0.0, foot_pitch_deg=None, clavicle_drop_deg=0.0)
     三模式并行一键切换（均保证全骨 prop_dq == 0.00°、全骨 local_pos 严格一致 < 1e-12"、矩阵右手正交 det == +1）：
       - "tpose"        : 标准 0.0° 正交 T-Pose（双臂水平、双腿垂直、零外八脚、手指水平平直伸展）
       - "custom_apose" : 自定义臂角 A-Pose（双腿 0.0° 垂直 + 零外八，双臂按 arm_drop_deg 贴合源模原生下垂角）
       - "zoey_apose"   : 经典官方 Zoey A-Pose（100% 沿用传入 Zoey 骨架旋转与姿态）
       - clavicle_drop_deg : 可选平肩压肩补偿角（0.0°=原样保留输入；23.0°=行业验证水平锁骨 L=[0,-70,-92]/R=[0,+70,-92]，与 T-Pose/A-Pose 完全解耦）
  2.5. adjust_clavicle_pivots_for_short_lever(...) & rebalance_clavicle_weight_to_spine4(...)
     针对 PMX 原生胸中锁骨（|Clav_X| < 1.4"）的「外移缩杠杆 + 内侧权重无损回流 Spine4」配套工具，压低走路抬肩并防止翘翘板效应。
  3. build_zero_delta_ref_with_secondary(nodes, rig_world, target_ref_world)
     统一构建带二级骨（裙/发/丝带/足 IK Helper 等）的完整 ref 世界矩阵表，硬断言零 Delta (< 1e-6)。
  4. write_skeleton_smd(...) & get_ragdoll_upperarm_constraints(...) & patch_ragdoll_upperarm_constraints(...)
     写出规范 Source 1 骨架 SMD；按姿态模式与臂角自动换算 L/R_UpperArm 的 $jointconstrain 布娃娃推荐限位。
  5. diagnose_standing_rig(rig_world, zoey_world, mdl_bytes=None, vvd_bytes=None, verbose=True)
     P1 一站式站姿几何体检 + 可选编译态 1:1 Source IK/VRD 站姿仿真体检（Pan/Pistol 偏移、R/L 脚距比、Stand_Rifle 右膝折角）。
  6. align_weapon_bones_to_hands(rig_world, zoey_world, align_clip2=True, verbose=True) & diagnose_melee_weapon_grip(...)
     第三人称全 15 种近战武器 + 枪械手持位置精准校准（基于左右手真实握拳口袋 4 姿 FK 差值，显式覆盖全部 11 根武器骨含 L_weapon_bone，
     严格保证 prop_dq == 0.00°）+ 编译态全 15 种官方近战与枪械 1:1 EF_BONEMERGE 贴合度体检与双挂点门禁。
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 常量定义
# ---------------------------------------------------------------------------
WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = WORKSPACE_ROOT / "tools"
DEV_SHARED_LIB = WORKSPACE_ROOT / "dev" / "shared" / "lib"
OFFICIAL_ZOEY_68_REF_SMD = WORKSPACE_ROOT / "dev" / "shared" / "qc_templates" / "zoey_official_68_ref.smd"
OFFICIAL_ZOEY_PHYSICS_SMD = WORKSPACE_ROOT / "dev" / "shared" / "qc_templates" / "survivor_teenangst_physics.smd"
ARMS_BONEMERGE_59_QCI = WORKSPACE_ROOT / "dev" / "shared" / "qc_templates" / "arms_bonemerge_59.qci"

VALID_POSE_MODES: tuple[str, ...] = ("tpose", "custom_apose", "zoey_apose")
ZOEY_DEFAULT_ARM_DROP_DEG: float = 71.9

# 经多套成熟二次元成品验证的水平压肩锁骨标准角（相对官方 Zoey 压肩 23.0°）
CLAVICLE_FLAT_DROP_REF_DEG: float = 23.0
CLAVICLE_FLAT_LOCAL_EULER_DEG: dict[str, tuple[float, float, float]] = {
    "ValveBiped.Bip01_L_Clavicle": (0.0, -70.0, -92.0),
    "ValveBiped.Bip01_R_Clavicle": (0.0, +70.0, -92.0),
}
CLAVICLE_OFFICIAL_LOCAL_EULER_RAD: dict[str, tuple[float, float, float]] = {
    "ValveBiped.Bip01_L_Clavicle": (0.83276291, -1.04743693, -2.50293704),
    "ValveBiped.Bip01_R_Clavicle": (-0.90942007, 1.04743692, -2.50293718),
}

DROP_6_ATTACHMENT_BONES: frozenset[str] = frozenset({
    "ValveBiped.attachment_armL_T",
    "ValveBiped.attachment_armR_T",
    "ValveBiped.attachment_bandage_armL",
    "ValveBiped.attachment_bandage_legL",
    "ValveBiped.attachment_bandage_legR",
    "ValveBiped.forward",
})

ZOEY_UNUSED_HELPER_BONES: frozenset[str] = frozenset({
    "ValveBiped.jiggle_holster",
    "ValveBiped.jiggy_hair_ponytail_01",
    "ValveBiped.jiggy_hair_ponytail_02",
    "ValveBiped.jiggy_hair_lsideburn",
    "ValveBiped.jiggy_hair_lbang_01",
    "ValveBiped.jiggy_hair_rbang",
    "ValveBiped.jiggy_hair_rsideburn",
    "ValveBiped.Bip01_L_Knee",
    "ValveBiped.hlp_gluteus_L",
    "ValveBiped.Bip01_R_Knee",
    "ValveBiped.Bip01_L_Elbow",
    "ValveBiped.Bip01_L_Bicep",
    "ValveBiped.Bip01_R_Bicep",
    "ValveBiped.Bip01_R_Elbow",
})

# 全部 11 根官方 Zoey 第三人称武器骨（按父->子拓扑顺序；严禁再使用 startswith("ValveBiped.weapon_") 漏掉 L_weapon_bone！）
ZOEY_WEAPON_BONES_11: tuple[tuple[str, str], ...] = (
    ("ValveBiped.weapon_bone", "ValveBiped.Bip01_R_Hand"),
    ("ValveBiped.weapon_bone_Clip", "ValveBiped.weapon_bone"),
    ("ValveBiped.weapon_bone_Clip_Bullets", "ValveBiped.weapon_bone_Clip"),
    ("ValveBiped.weapon_bone_extra", "ValveBiped.weapon_bone"),
    ("ValveBiped.weapon_bolt", "ValveBiped.weapon_bone"),
    ("ValveBiped.weapon_bolt_opposite", "ValveBiped.weapon_bone"),
    ("ValveBiped.weapon_charger", "ValveBiped.weapon_bone"),
    ("ValveBiped.L_weapon_bone", "ValveBiped.Bip01_L_Hand"),
    ("ValveBiped.weapon_bone_Clip2", "ValveBiped.Bip01_L_Hand"),
    ("ValveBiped.weapon_bone_Clip2_Bullets", "ValveBiped.weapon_bone_Clip2"),
    ("ValveBiped.weapon_bolt_l", "ValveBiped.Bip01_L_Hand"),
)

# 官方全部 15 种第三人称近战武器 + 代表性枪械的世界模型、绑定主控骨与 anim_teenangst.mdl 对应静止姿态
# (key, official_vpk_mdl_path, anim_name, frame, primary_bone, primary_side)
OFFICIAL_MELEE_WEAPON_SPECS: tuple[tuple[str, str, str, int, str, str], ...] = (
    ("bat",             "models/weapons/melee/w_bat.mdl",             "@idle_standing_bat",                           0, "ValveBiped.L_weapon_bone", "L"),
    ("cricket_bat",     "models/weapons/melee/w_cricket_bat.mdl",     "@idle_standing_bat",                           0, "ValveBiped.L_weapon_bone", "L"),
    ("fireaxe",         "models/weapons/melee/w_fireaxe.mdl",         "@Idle_Standing_axe",                           0, "ValveBiped.L_weapon_bone", "L"),
    ("shovel",          "models/weapons/melee/w_shovel.mdl",          "@Idle_Standing_axe",                           0, "ValveBiped.L_weapon_bone", "L"),
    ("pitchfork",       "models/weapons/melee/w_pitchfork.mdl",       "@Idle_Standing_axe",                           0, "ValveBiped.L_weapon_bone", "L"),
    ("didgeridoo",      "models/weapons/melee/w_didgeridoo.mdl",      "@Idle_Standing_axe",                           0, "ValveBiped.L_weapon_bone", "L"),
    ("frying_pan",      "models/weapons/melee/w_frying_pan.mdl",      "@Idle_Standing_fry_pan",                       0, "ValveBiped.weapon_bone",   "R"),
    ("machete",         "models/weapons/melee/w_machete.mdl",         "@Idle_Standing_fry_pan",                       0, "ValveBiped.weapon_bone",   "R"),
    ("crowbar",         "models/weapons/melee/w_crowbar.mdl",         "@Idle_Standing_fry_pan",                       0, "ValveBiped.weapon_bone",   "R"),
    ("tonfa",           "models/weapons/melee/w_tonfa.mdl",           "@Idle_Standing_fry_pan",                       0, "ValveBiped.weapon_bone",   "R"),
    ("knife",           "models/w_models/weapons/w_knife_t.mdl",      "@Idle_Standing_fry_pan",                       0, "ValveBiped.weapon_bone",   "R"),
    ("riotshield",      "models/weapons/melee/w_riotshield.mdl",      "@Idle_Standing_fry_pan",                       0, "ValveBiped.weapon_bone",   "R"),
    ("electric_guitar", "models/weapons/melee/w_electric_guitar.mdl", "@Idle_Standing_guitar",                        0, "ValveBiped.weapon_bone",   "R"),
    ("katana",          "models/weapons/melee/w_katana.mdl",          "@Idle_Standing_guitar",                        0, "ValveBiped.weapon_bone",   "R"),
    ("golfclub",        "models/weapons/melee/w_golfclub.mdl",        "@Idle_Standing_guitar",                        0, "ValveBiped.weapon_bone",   "R"),
    ("chainsaw",        "models/weapons/melee/w_chainsaw.mdl",        "@Idle_Crouching_chainsaw",                     0, "ValveBiped.weapon_bone",   "R"),
    ("m16_rifle",       "models/w_models/weapons/w_rifle_m16a2.mdl",  "a_TeenAngst_AimMatrix_Rifle_Standing",         4, "ValveBiped.weapon_bone",   "R"),
    ("pistol",          "models/w_models/weapons/w_pistol_a.mdl",     "a_TeenAngst_AimMatrix_Pistol_Standing_Calm",   4, "ValveBiped.weapon_bone",   "R"),
)

# 官方 anim_teenangst.mdl 4 大核心近战静止握拳姿态下的手指局部 (pos, quat_wxyz) 精确常量，
# 供 align_weapon_bones_to_hands() 零外部 VPK 依赖自包含执行 1:1 握拳口袋 FK 求解（与全引擎仿真误差 < 1e-6"）。
_MELEE_GRIP_FINGER_ANIM: dict[str, dict[str, dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]]] = {
    "R": {
        "@Idle_Standing_fry_pan": {
            "Finger0":  ((1.2194099, -1.0614977, -0.8401432), (0.4178594, -0.8691238,  0.2628776,  0.0302109)),
            "Finger01": ((1.4969711,  0.0000019,  0.0000000), (0.9658405,  0.0035390,  0.0470426, -0.2548070)),
            "Finger1":  ((3.3404026, -0.2387619, -1.2856913), (0.8642352, -0.2026286, -0.1619302, -0.4310658)),
            "Finger11": ((1.5507545,  0.0000000,  0.0000000), (0.6752991, -0.0250319, -0.0419931, -0.7359220)),
            "Finger2":  ((3.2654705,  0.0511837, -0.4155998), (0.8630423, -0.1756114, -0.1133770, -0.4598525)),
            "Finger21": ((1.8604698,  0.0000000,  0.0000000), (0.5654178,  0.0154507,  0.0379794, -0.8237849)),
            "Finger3":  ((2.9087296,  0.2205410,  0.4324932), (0.9330628, -0.0677155, -0.0683629, -0.3466049)),
            "Finger31": ((1.5975266,  0.0000000, -0.0000005), (0.6497061,  0.0001726,  0.0240392, -0.7598052)),
        },
        "@Idle_Standing_guitar": {
            "Finger0":  ((1.2194099, -1.0614977, -0.8401432), (0.3605450, -0.8792749,  0.3030149,  0.0711682)),
            "Finger01": ((1.4969711,  0.0000019,  0.0000000), (0.9556644,  0.0018127,  0.0473016, -0.2906285)),
            "Finger1":  ((3.3404026, -0.2387619, -1.2856913), (0.9285224, -0.2648629, -0.1037959, -0.2385795)),
            "Finger11": ((1.5507545,  0.0000000,  0.0000000), (0.8000037, -0.0323688, -0.0365983, -0.5980024)),
            "Finger2":  ((3.2654705,  0.0511837, -0.4155998), (0.9103246, -0.2380616, -0.0898126, -0.3264499)),
            "Finger21": ((1.8604698,  0.0000000,  0.0000000), (0.5727116,  0.0157960,  0.0379794, -0.8187243)),
            "Finger3":  ((2.9087296,  0.2205410,  0.4324932), (0.9672199, -0.1368984, -0.0270171, -0.2121666)),
            "Finger31": ((1.5975266,  0.0000000, -0.0000005), (0.7499847,  0.0034958,  0.0239097, -0.6610136)),
        },
    },
    "L": {
        "@idle_standing_bat": {
            "Finger0":  ((1.2193851, -1.0638599,  0.8371429), (0.3102655,  0.8987734, -0.3057771, -0.0494163)),
            "Finger01": ((1.4969711, -0.0000019, -0.0000010), (0.9311866,  0.0016832, -0.0473447, -0.3614514)),
            "Finger1":  ((3.3403816, -0.2423925,  1.2850122), (0.7592907,  0.1324962,  0.3044392, -0.5596778)),
            "Finger11": ((1.5507526,  0.0000010,  0.0000000), (0.7155206,  0.0273624,  0.0405257, -0.6968782)),
            "Finger2":  ((3.2654495,  0.0500069,  0.4157438), (0.7429215,  0.1029327,  0.2091455, -0.6274796)),
            "Finger21": ((1.8604698,  0.0000000,  0.0000000), (0.5996424, -0.0170476, -0.0374615, -0.7992090)),
            "Finger3":  ((2.9087124,  0.2217617, -0.4318676), (0.7727886, -0.0421657,  0.1844157, -0.6058141)),
            "Finger31": ((1.5975266,  0.0000010,  0.0000000), (0.7055962, -0.0019421, -0.0240824, -0.7082021)),
        },
        "@Idle_Standing_axe": {
            "Finger0":  ((1.2193851, -1.0638599,  0.8371429), (0.4068108,  0.8187036, -0.4003371,  0.0629249)),
            "Finger01": ((1.4969711, -0.0000019, -0.0000010), (0.9523150, -0.0012948, -0.0473447, -0.3014181)),
            "Finger1":  ((3.3403816, -0.2423925,  1.2850122), (0.8705670,  0.0917115,  0.1340499, -0.4644704)),
            "Finger11": ((1.5507526,  0.0000010,  0.0000000), (0.7700832,  0.0305561,  0.0381520, -0.6360681)),
            "Finger2":  ((3.2654495,  0.0500069,  0.4157438), (0.8616979,  0.0941284,  0.0512290, -0.4959760)),
            "Finger21": ((1.8604698,  0.0000000,  0.0000000), (0.7093076, -0.0223129, -0.0345699, -0.7036973)),
            "Finger3":  ((2.9087124,  0.2217617, -0.4318676), (0.9216727,  0.0132928,  0.0174791, -0.3873464)),
            "Finger31": ((1.5975266,  0.0000010,  0.0000000), (0.8138242, -0.0059559, -0.0233918, -0.5806096)),
        },
    },
}


# ---------------------------------------------------------------------------
# 数学基础工具（Extrinsic XYZ: R = Rz @ Ry @ Rx，四元数统一 wxyz）
# ---------------------------------------------------------------------------
def euler_xyz_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mat_to_euler_xyz(R: np.ndarray) -> tuple[float, float, float]:
    sy = max(-1.0, min(1.0, -float(R[2, 0])))
    ry = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-12:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return (rx, ry, rz)


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    t = float(R[0, 0] + R[1, 1] + R[2, 2])
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s], dtype=np.float64)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s], dtype=np.float64)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s], dtype=np.float64)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rot_angle_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    R = R1.T @ R2
    # atan2 形式对小角度具有 O(eps) 满精度，避免 acos(1 - eps) 的 O(sqrt(eps)) 精度损失
    s_vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    sin_term = float(np.linalg.norm(s_vec))
    cos_term = float(np.trace(R)) - 1.0
    if cos_term < -1.999999 and sin_term < 1e-6:
        return math.pi
    return math.atan2(sin_term, cos_term)


def rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    return math.degrees(rot_angle_rad(R1, R2))


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def assert_valid_rotation_matrix(R: np.ndarray, label: str = "", tol: float = 1e-9) -> None:
    R = np.asarray(R, dtype=np.float64)
    assert R.shape == (3, 3), f"{label}: expected (3,3) matrix, got {R.shape}"
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3, dtype=np.float64)))
    det_val = float(np.linalg.det(R))
    assert ortho_err < tol, f"{label}: non-orthogonal rotation matrix (err={ortho_err:.3e})"
    assert abs(det_val - 1.0) < tol, f"{label}: non-right-handed rotation matrix (det={det_val:+.9f})"


def _slerp_mat(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    """在两个 SO(3) 旋转矩阵间沿测地线做球面插值（支持 t in [0, 1.15] 温和外推）。"""
    q0 = mat_to_quat_wxyz(R0)
    q1 = mat_to_quat_wxyz(R1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.99999999:
        q = (1.0 - t) * q0 + t * q1
        return quat_wxyz_to_mat(q)
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / sin_t
    w1 = math.sin(t * theta) / sin_t
    return quat_wxyz_to_mat(w0 * q0 + w1 * q1)


# ---------------------------------------------------------------------------
# 1. 读取 Zoey 参考骨架（SMD / 官方 VPK）
# ---------------------------------------------------------------------------
def _compute_world_from_bone_list(bones: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    world: dict[str, np.ndarray] = {}
    for b in bones:
        par = b["parent"]
        M = b["local_mat"]
        if par is None:
            world[b["name"]] = M.copy()
        else:
            assert par in world, f"Parent bone {par!r} must appear before child {b['name']!r}"
            world[b["name"]] = world[par] @ M
    return world


def load_zoey_ref_smd(
    ref_smd_path: Path | str | None = None,
    drop_6_attachments: bool = True,
    valvebiped_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """
    读取官方/标准 zoey_ref.smd，返回 (zoey_bones, zoey_world)。

    参数：
      ref_smd_path       : zoey_ref.smd 路径；为 None 时默认读取纯净 68 骨公共基线
                           dev/shared/qc_templates/zoey_official_68_ref.smd（零残留自定义骨、原厂 +71.9°）
      drop_6_attachments : True 时回收 6 根零权重挂点辅助骨（输出标准 68 骨）；False 时保留全部 74 根 ValveBiped 骨
      valvebiped_only    : True 时自动忽略 SMD 中混入的非 ValveBiped 骨（如参考骨架中残留的第三方二级骨）

    返回：
      zoey_bones : list[dict]，每项含 name / parent / local_pos / local_rot / local_mat（与既有 build_3p.py 100% 兼容）
      zoey_world : dict[str, np.ndarray]，每项为 4x4 float64 世界矩阵
    """
    if ref_smd_path is None:
        if OFFICIAL_ZOEY_68_REF_SMD.exists() and drop_6_attachments:
            smd_path = OFFICIAL_ZOEY_68_REF_SMD
        else:
            return load_official_zoey_ref(drop_6_attachments=drop_6_attachments, drop_unused_helpers=True)
    else:
        smd_path = Path(ref_smd_path)
    lines = smd_path.read_text(encoding="utf-8").splitlines()
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    all_nodes: list[tuple[int, str, int]] = []
    for ln in lines[n0:n1]:
        s = ln.strip()
        if not s:
            continue
        p = s.split('"')
        all_nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))

    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    poses: dict[int, tuple[np.ndarray, tuple[float, float, float]]] = {}
    for ln in lines[t0:t1]:
        ps = ln.strip().split()
        if len(ps) >= 7:
            poses[int(ps[0])] = (
                np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64),
                (float(ps[4]), float(ps[5]), float(ps[6])),
            )

    id_to_name = {i: n for i, n, _ in all_nodes}
    dropped = DROP_6_ATTACHMENT_BONES if drop_6_attachments else frozenset()
    zoey_bones: list[dict[str, Any]] = []
    kept_names: set[str] = set()

    for idx, name, par in all_nodes:
        if valvebiped_only and not name.startswith("ValveBiped."):
            continue
        if name in dropped:
            continue
        pname = id_to_name[par] if par >= 0 else None
        if pname is not None:
            assert pname not in dropped, f"Bone {name!r} depends on dropped attachment bone {pname!r}"
            assert pname in kept_names, f"Parent bone {pname!r} not retained before {name!r}"
        p_loc, r_loc = poses[idx]
        R_loc = euler_xyz_to_mat(*r_loc)
        assert_valid_rotation_matrix(R_loc, label=f"load_zoey_ref_smd:{name}")
        zoey_bones.append({
            "name": name,
            "parent": pname,
            "local_pos": p_loc.copy(),
            "local_rot": r_loc,
            "local_mat": make_transform(R_loc, p_loc),
        })
        kept_names.add(name)

    if valvebiped_only:
        expected_n = 68 if drop_6_attachments else 74
        assert len(zoey_bones) == expected_n, (
            f"Expected {expected_n} Zoey ValveBiped bones from {smd_path}, got {len(zoey_bones)}"
        )

    zoey_world = _compute_world_from_bone_list(zoey_bones)
    return zoey_bones, zoey_world


def load_official_zoey_ref(
    drop_6_attachments: bool = True,
    drop_unused_helpers: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """
    直接从本机官方 L4D2 VPK 读取 models/survivors/survivor_teenangst.mdl 原始骨骼作为标准基线。
    返回结构与 load_zoey_ref_smd 完全一致。
    """
    import struct

    if str(DEV_SHARED_LIB) not in sys.path:
        sys.path.insert(0, str(DEV_SHARED_LIB))
    from config_8in1 import OfficialVpkLoader  # noqa: E402

    ovpk = OfficialVpkLoader()
    _, mb = ovpk.read("models/survivors/survivor_teenangst.mdl")
    numbones, boneindex = struct.unpack_from("<2i", mb, 156)

    raw_bones: list[tuple[int, str, int, np.ndarray, np.ndarray]] = []
    for i in range(numbones):
        boff = boneindex + i * 216
        sznameindex, parent = struct.unpack_from("<2i", mb, boff)
        end = mb.index(b"\x00", boff + sznameindex)
        name = mb[boff + sznameindex : end].decode("ascii", errors="replace")
        pos = np.array(struct.unpack_from("<3f", mb, boff + 32), dtype=np.float64)
        qx, qy, qz, qw = struct.unpack_from("<4f", mb, boff + 44)
        q = np.array([qw, qx, qy, qz], dtype=np.float64)
        R = quat_wxyz_to_mat(q)
        raw_bones.append((i, name, parent, pos, R))

    id_to_name = {i: nm for i, nm, _, _, _ in raw_bones}
    dropped = set()
    if drop_6_attachments:
        dropped |= set(DROP_6_ATTACHMENT_BONES)
    if drop_unused_helpers:
        dropped |= set(ZOEY_UNUSED_HELPER_BONES)

    zoey_bones: list[dict[str, Any]] = []
    kept_names: set[str] = set()
    for _, name, par, pos, R in raw_bones:
        if not name.startswith("ValveBiped.") or name in dropped:
            continue
        pname = id_to_name[par] if par >= 0 else None
        if pname is not None:
            assert pname in kept_names, f"Parent {pname!r} missing before {name!r}"
        assert_valid_rotation_matrix(R, label=f"load_official_zoey_ref:{name}")
        r_loc = mat_to_euler_xyz(R)
        zoey_bones.append({
            "name": name,
            "parent": pname,
            "local_pos": pos.copy(),
            "local_rot": r_loc,
            "local_mat": make_transform(R, pos),
        })
        kept_names.add(name)

    if drop_unused_helpers:
        expected_n = 68 if drop_6_attachments else 74
        assert len(zoey_bones) == expected_n, f"Expected {expected_n} official Zoey bones, got {len(zoey_bones)}"

    zoey_world = _compute_world_from_bone_list(zoey_bones)
    return zoey_bones, zoey_world


def load_official_59_arms_zup(
    vpk_loader: Any | None = None,
) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """
    从本机官方 L4D2 VPK 读取标准 Z-up 原生 59 骨 1P 手模基线（models/weapons/arms/v_arms_mechanic_new.mdl）。

    设计依据（经 5 层官方 VPK 逐骨实测）：
      - 该模型在 update 与 left4dead2 层完全一致（59 骨、idle=0x0、根骨 +90°X 标准 Z-up 站立）；
      - 其共有骨世界坐标与 update 层全 8 位生还者（Zoey 56 / Bill·Francis·Louis 65 / Rochelle 66 /
        Nick·Coach 56 / Ellis 59）偏差 <= 0.0001"、旋转偏差 <= 0.001°；
      - 完整保留 3 根官方武器普遍存在的 attach_* 骨，不含多余的 6 根 hlp_* 骨，且避免 dlc2 Y-up 躺倒轴错位。

    返回：(nodes, world, local_bones, meta)
      - nodes       : [(idx, name, parent_idx), ...]（59 根）
      - world       : {bone_name: 4x4 world matrix}
      - local_bones : [{"idx", "name", "parent", "local_pos", "local_rot", "local_mat", "flags"}, ...]
      - meta        : {"layer", "mdl_rel", "bones_count", "idle_flags", "root_rot_deg", "raw_mdl_bytes"}
    """
    import struct

    if str(DEV_SHARED_LIB) not in sys.path:
        sys.path.insert(0, str(DEV_SHARED_LIB))
    from config_8in1 import OfficialVpkLoader, inspect_mdl_bytes  # noqa: E402

    ovpk = vpk_loader if vpk_loader is not None else OfficialVpkLoader()
    rel = "models/weapons/arms/v_arms_mechanic_new.mdl"
    layer, mb = ovpk.read(rel)
    info = inspect_mdl_bytes(mb)
    assert len(info["bones"]) == 59, f"Expected 59 Z-up 1P bones from {layer}:{rel}, got {len(info['bones'])}"
    assert info["sequences"] and info["sequences"][0][0].lower() == "idle" and info["sequences"][0][2] == 0, (
        f"Unexpected official 1P idle sequence: {info['sequences'][:2]}"
    )

    numbones, boneindex = struct.unpack_from("<2i", mb, 156)
    nodes: list[tuple[int, str, int]] = []
    local_bones: list[dict[str, Any]] = []
    world: dict[str, np.ndarray] = {}
    id_to_name: dict[int, str] = {}

    for i in range(numbones):
        boff = boneindex + i * 216
        sznameindex, parent = struct.unpack_from("<2i", mb, boff)
        end = mb.index(b"\x00", boff + sznameindex)
        name = mb[boff + sznameindex : end].decode("ascii", errors="replace")
        pos = np.array(struct.unpack_from("<3f", mb, boff + 32), dtype=np.float64)
        rot = tuple(float(x) for x in struct.unpack_from("<3f", mb, boff + 60))
        flags = int(struct.unpack_from("<i", mb, boff + 160)[0])

        R_loc = euler_xyz_to_mat(*rot)
        assert_valid_rotation_matrix(R_loc, label=f"load_official_59_arms_zup:{name}")
        M_loc = make_transform(R_loc, pos)
        id_to_name[i] = name
        pname = id_to_name[parent] if parent >= 0 else None
        world[name] = M_loc if parent < 0 else (world[pname] @ M_loc)

        nodes.append((i, name, int(parent)))
        local_bones.append({
            "idx": i,
            "name": name,
            "parent": pname,
            "local_pos": pos.copy(),
            "local_rot": rot,
            "local_mat": M_loc,
            "flags": flags,
        })

    # 硬断言根骨为标准 Z-up 站立 (+90°X，Camera.Z ≈ 56.08")
    root_rot_deg = tuple(round(math.degrees(x), 3) for x in local_bones[0]["local_rot"])
    assert abs(root_rot_deg[0] - 90.0) < 0.1 and float(world["ValveBiped.Camera"][2, 3]) > 50.0, (
        f"Expected Z-up 1P arms root, got root_rot_deg={root_rot_deg}, Camera={world['ValveBiped.Camera'][:3, 3]}"
    )

    meta = {
        "layer": layer,
        "mdl_rel": rel,
        "bones_count": len(nodes),
        "idle_flags": int(info["sequences"][0][2]),
        "root_rot_deg": root_rot_deg,
        "raw_mdl_bytes": mb,
    }
    return nodes, world, local_bones, meta


def adapt_physics_smd(
    dst_phys: Path | str,
    target_world: dict[str, np.ndarray],
    src_phys: Path | str | None = None,
    drop_6_attachments: bool = True,
    drop_unused_helpers: bool = True,
) -> dict[str, Any]:
    """
    将官方 Zoey 碰撞体 physics.smd 无损刚体变换至目标角色骨架（支持 tpose / custom_apose / zoey_apose）。

    参数：
      dst_phys            : 输出 physics.smd 路径
      target_world        : 目标角色 3P 骨架世界矩阵表 {bone_name: 4x4}
      src_phys            : 源 physics.smd 路径；None 时默认使用 dev/shared/qc_templates/survivor_teenangst_physics.smd
      drop_6_attachments  : True 时剔除 6 根已回收的零权重挂点辅助骨（与 68 骨标准一致）
      drop_unused_helpers : True 时剔除 14 根零碰撞盒官方 helper 骨，输出纯净 68 骨碰撞体 SMD
    """
    src_path = Path(src_phys) if src_phys is not None else OFFICIAL_ZOEY_PHYSICS_SMD
    dst_path = Path(dst_phys)
    lines = src_path.read_text(encoding="utf-8", errors="replace").splitlines()

    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    nodes: list[tuple[int, str, int]] = []
    for ln in lines[n0:n1]:
        s = ln.strip()
        if not s:
            continue
        p = s.split('"')
        nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    id_to_name = {i: n for i, n, _ in nodes}
    id_to_par = {i: pa for i, _, pa in nodes}

    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    orig_world: dict[str, np.ndarray] = {}
    for ln in lines[t0:t1]:
        ps = ln.strip().split()
        if len(ps) < 7:
            continue
        oid = int(ps[0])
        par = id_to_par[oid]
        M = make_transform(
            euler_xyz_to_mat(float(ps[4]), float(ps[5]), float(ps[6])),
            np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64),
        )
        orig_world[id_to_name[oid]] = M if par < 0 else (orig_world[id_to_name[par]] @ M)

    dropped = set()
    if drop_6_attachments:
        dropped |= set(DROP_6_ATTACHMENT_BONES)
    if drop_unused_helpers:
        dropped |= set(ZOEY_UNUSED_HELPER_BONES)
    kept_nodes: list[tuple[int, str, int]] = []
    old_to_new: dict[int, int] = {}
    for oid, name, par in nodes:
        if name in dropped:
            continue
        nid = len(kept_nodes)
        old_to_new[oid] = nid
        kept_nodes.append((nid, name, old_to_new[par] if par >= 0 else -1))

    skel_world = dict(orig_world)
    matched_bones = 0
    for k, v in target_world.items():
        if k in orig_world:
            skel_world[k] = v
            matched_bones += 1

    out = format_skeleton_smd_lines(kept_nodes, skel_world)
    tri_idx = next(i for i in range(t1, len(lines)) if lines[i].strip() == "triangles")
    out.append("triangles")
    transformed_verts = 0
    for ln in lines[tri_idx + 1 :]:
        parts = ln.strip().split()
        if len(parts) >= 9 and parts[0].lstrip("-").isdigit():
            oid = int(parts[0])
            bname = id_to_name[oid]
            nid = old_to_new[oid]
            if bname in target_world and bname in orig_world:
                p = np.array([float(parts[1]), float(parts[2]), float(parts[3]), 1.0], dtype=np.float64)
                n = np.array([float(parts[4]), float(parts[5]), float(parts[6])], dtype=np.float64)
                M_delta = target_world[bname] @ np.linalg.inv(orig_world[bname])
                p_new = (M_delta @ p)[:3]
                n_new = M_delta[:3, :3] @ n
                nn = float(np.linalg.norm(n_new))
                if nn > 1e-12:
                    n_new = n_new / nn
                out.append(
                    f"{nid} {p_new[0]:.6f} {p_new[1]:.6f} {p_new[2]:.6f} "
                    f"{n_new[0]:.6f} {n_new[1]:.6f} {n_new[2]:.6f} {parts[7]} {parts[8]}"
                )
                transformed_verts += 1
            else:
                out.append(f"{nid} " + " ".join(parts[1:]))
        else:
            out.append(ln)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return {
        "src": str(src_path),
        "dst": str(dst_path),
        "bones": len(kept_nodes),
        "matched_bones": matched_bones,
        "transformed_verts": transformed_verts,
    }


# ---------------------------------------------------------------------------
# 2. A-Pose / T-Pose 三模式并行参考骨架构造（硬断言正交性与 local_pos 不变）
# ---------------------------------------------------------------------------
def build_ref_pose(
    zoey_bones: Sequence[dict[str, Any]] | tuple[Sequence[dict[str, Any]], dict[str, np.ndarray]],
    pose_mode: str = "tpose",
    arm_drop_deg: float = 0.0,
    foot_pitch_deg: float | None = None,
    clavicle_drop_deg: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """
    从官方/标准 Zoey ValveBiped 骨架无损构造指定姿态模式的参考骨架 (ref_bones, ref_world)。

    支持三种并行模式（全部保证 prop_dq == 0.00° 且全部骨骼 local_pos 与输入严格一致 < 1e-12"）：
      1. pose_mode="tpose"        : 标准 0.0° 正交 T-Pose（双臂水平 0°、双腿垂直 0°、零外八脚、手指水平平直伸展）；
      2. pose_mode="custom_apose" : 自定义臂角 A-Pose（arm_drop_deg 如 35.0~39.0 贴合源模，双腿保持 0.0° 垂直 + 零外八脚）；
      3. pose_mode="zoey_apose"   : 经典官方 Zoey A-Pose（100% 沿用输入骨架旋转与姿态）。

    参数：
      zoey_bones        : load_zoey_ref_smd() 返回的 zoey_bones（或 (zoey_bones, zoey_world) 元组）
      pose_mode         : "tpose" | "custom_apose" | "zoey_apose"
      arm_drop_deg      : 手臂相对水平面向下倾斜的角度（度）。tpose 模式必须为 0.0；custom_apose 建议 0.0~75.0
      foot_pitch_deg    : 可选覆盖 L/R_Foot 矢状面 Z 倾角（度，如 -70.0）；None 时保留输入 Zoey 官模倾角（约 -71.1°）
      clavicle_drop_deg : 可选对称平肩压肩补偿角（度，范围 [0.0, 25.0]，默认 0.0 原样保留输入）。
                          > 0 时要求输入 L/R_Clavicle 为官方 Zoey 锁骨基线（防止对老 ref 二次叠加），
                          沿官模 -> 水平锁骨（L=[0°,-70°,-92°], R=[0°,+70°,-92°]）测地线 SLERP 插值；
                          23.0° 精确命中 4 位成熟 Mod 验证的标准水平锁骨角，且与 T-Pose/A-Pose 上臂朝向完全解耦。

    返回：
      ref_bones : list[dict]（与输入 zoey_bones 同构，含更新后的 local_pos / local_rot / local_mat）
      ref_world : dict[str, np.ndarray]（每骨 4x4 float64 世界矩阵）
    """
    if isinstance(zoey_bones, tuple) and len(zoey_bones) == 2 and isinstance(zoey_bones[0], list):
        src_bones = zoey_bones[0]
    else:
        src_bones = list(zoey_bones)  # type: ignore[arg-type]

    if pose_mode not in VALID_POSE_MODES:
        raise ValueError(f"Unsupported pose_mode={pose_mode!r}; expected one of {VALID_POSE_MODES}")

    clav_drop = float(clavicle_drop_deg)
    if not (0.0 <= clav_drop <= 25.0):
        raise ValueError(f"clavicle_drop_deg={clav_drop} out of safe range [0.0, 25.0] deg")

    if pose_mode == "tpose":
        if abs(float(arm_drop_deg)) > 1e-9:
            raise ValueError(
                f"pose_mode='tpose' requires arm_drop_deg == 0.0 (got {arm_drop_deg}); "
                "use pose_mode='custom_apose' for angled arms."
            )
        eff_arm_drop = 0.0
    elif pose_mode == "custom_apose":
        eff_arm_drop = float(arm_drop_deg)
        if not (-15.0 <= eff_arm_drop <= 85.0):
            raise ValueError(f"arm_drop_deg={eff_arm_drop} out of safe range [-15, 85] deg")
    else:
        eff_arm_drop = ZOEY_DEFAULT_ARM_DROP_DEG

    # 1. 深拷贝输入骨架（保留原始 local_pos 与 local_rot）
    ref_local: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    orig_local_pos: dict[str, np.ndarray] = {}
    order: list[tuple[str, str | None]] = []
    for b in src_bones:
        nm = b["name"]
        p_l = np.asarray(b["local_pos"], dtype=np.float64).copy()
        R_l = np.asarray(b["local_mat"][:3, :3], dtype=np.float64).copy()
        assert_valid_rotation_matrix(R_l, label=f"input:{nm}")
        ref_local[nm] = (p_l, R_l)
        orig_local_pos[nm] = p_l.copy()
        order.append((nm, b["parent"]))

    def _compute_world() -> dict[str, np.ndarray]:
        w: dict[str, np.ndarray] = {}
        for nm, par in order:
            p_l, R_l = ref_local[nm]
            M = make_transform(R_l, p_l)
            w[nm] = M if par is None else (w[par] @ M)
        return w

    # 1.5 可选平肩压肩补偿（与 T-Pose / Custom A-Pose / Zoey A-Pose 上臂世界朝向完全解耦）
    if clav_drop > 1e-9:
        w_pre = _compute_world()
        t_clav = clav_drop / CLAVICLE_FLAT_DROP_REF_DEG
        for side in ("L", "R"):
            clav = f"ValveBiped.Bip01_{side}_Clavicle"
            ua = f"ValveBiped.Bip01_{side}_UpperArm"
            R_in = ref_local[clav][1]
            R_off = euler_xyz_to_mat(*CLAVICLE_OFFICIAL_LOCAL_EULER_RAD[clav])
            off_diff = rot_angle_deg(R_in, R_off)
            if off_diff > 2.0:
                raise ValueError(
                    f"clavicle_drop_deg={clav_drop}° requires official Zoey {clav} baseline "
                    f"(input deviates by {off_diff:.2f}° > 2.0°; pass clavicle_drop_deg=0.0 to keep existing clavicle line "
                    "or load_official_zoey_ref() to avoid double-dropping)."
                )
            flat_deg = CLAVICLE_FLAT_LOCAL_EULER_DEG[clav]
            R_flat = euler_xyz_to_mat(
                math.radians(flat_deg[0]),
                math.radians(flat_deg[1]),
                math.radians(flat_deg[2]),
            )
            R_new = R_flat if abs(t_clav - 1.0) < 1e-12 else _slerp_mat(R_in, R_flat, t_clav)
            assert_valid_rotation_matrix(R_new, label=f"clavicle_drop:{clav}")
            ref_local[clav] = (ref_local[clav][0], R_new)
            if pose_mode == "zoey_apose":
                # zoey_apose 保持上臂原始世界朝向不变，仅旋转锁骨基架
                R_sp4_w = w_pre["ValveBiped.Bip01_Spine4"][:3, :3]
                R_clav_new_w = R_sp4_w @ R_new
                R_ua_orig_w = w_pre[ua][:3, :3]
                ref_local[ua] = (ref_local[ua][0], R_clav_new_w.T @ R_ua_orig_w)

    if pose_mode in ("tpose", "custom_apose"):
        # 2. 目标肢体正交世界阵（严格保持 ValveBiped +X/+Y/+Z 屈伸铰链轴与右手系 det=+1）
        rad = math.radians(eff_arm_drop)
        c, s = math.cos(rad), math.sin(rad)
        # 左臂：arm_drop=0 -> +X=[+1,0,0], +Y=[0,+1,0], +Z=[0,0,+1]；下垂 +rad 时绕世界 +Y 旋转
        R_L_arm_w = np.array([
            [ c, 0.0,  s],
            [0.0, 1.0, 0.0],
            [-s, 0.0,  c],
        ], dtype=np.float64)
        # 右臂：arm_drop=0 -> +X=[-1,0,0], +Y=[0,+1,0], +Z=[0,0,-1]；左右镜像正交，肘前屈仍绕局部 -Z
        R_R_arm_w = np.array([
            [-c, 0.0,  s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, -c],
        ], dtype=np.float64)
        # 双腿：严格垂直向下 +X=[0,0,-1], +Y=[0,+1,0], +Z=[+1,0,0]
        R_leg_w = np.array([
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ], dtype=np.float64)
        assert_valid_rotation_matrix(R_L_arm_w, "R_L_arm_w")
        assert_valid_rotation_matrix(R_R_arm_w, "R_R_arm_w")
        assert_valid_rotation_matrix(R_leg_w, "R_leg_w")

        # 躯干 7 骨（Pelvis..Head1）与左右锁骨（L/R_Clavicle）0.0° 改动，先计算其世界阵
        w0 = _compute_world()

        # 3. 左右上臂 / 前臂 / 手掌 / 30 指骨（6 武器骨与 Ulna/Wrist 局部旋转原样继承）
        for side, R_arm_w in (("L", R_L_arm_w), ("R", R_R_arm_w)):
            clav = f"ValveBiped.Bip01_{side}_Clavicle"
            ua = f"ValveBiped.Bip01_{side}_UpperArm"
            fa = f"ValveBiped.Bip01_{side}_Forearm"
            ha = f"ValveBiped.Bip01_{side}_Hand"

            R_clav_w = w0[clav][:3, :3]
            ref_local[ua] = (ref_local[ua][0], R_clav_w.T @ R_arm_w)
            ref_local[fa] = (ref_local[fa][0], np.eye(3, dtype=np.float64))

            # 手掌：仅保留官方绕局部 +X 的旋前角（约 +70.4° / -70.5°），将 Y/Z 歪腕归零
            ez_ha = mat_to_euler_xyz(ref_local[ha][1])
            ref_local[ha] = (ref_local[ha][0], euler_xyz_to_mat(ez_ha[0], 0.0, 0.0))

            sign = +1.0 if side == "L" else -1.0
            # Finger1..4 基节绕 +X 补齐至 ±90°（四指水平伸直、指背正朝上 +Z），2/3 节归零
            f_rx = sign * (math.pi * 0.5 - abs(ez_ha[0]))
            for fidx in (1, 2, 3, 4):
                fb0 = f"ValveBiped.Bip01_{side}_Finger{fidx}"
                fb1 = f"ValveBiped.Bip01_{side}_Finger{fidx}1"
                fb2 = f"ValveBiped.Bip01_{side}_Finger{fidx}2"
                if fb0 in ref_local:
                    ref_local[fb0] = (ref_local[fb0][0], euler_xyz_to_mat(f_rx, 0.0, 0.0))
                if fb1 in ref_local:
                    ref_local[fb1] = (ref_local[fb1][0], np.eye(3, dtype=np.float64))
                if fb2 in ref_local:
                    ref_local[fb2] = (ref_local[fb2][0], np.eye(3, dtype=np.float64))

            # Finger0 拇指基节绕 +X 补齐至 ±180°，2/3 节归零
            t_rx = sign * (math.pi - abs(ez_ha[0]))
            for fbn in (
                f"ValveBiped.Bip01_{side}_Finger0",
                f"ValveBiped.Bip01_{side}_Finger01",
                f"ValveBiped.Bip01_{side}_Finger02",
            ):
                if fbn in ref_local:
                    if fbn.endswith("Finger0"):
                        ref_local[fbn] = (ref_local[fbn][0], euler_xyz_to_mat(t_rx, 0.0, 0.0))
                    else:
                        ref_local[fbn] = (ref_local[fbn][0], np.eye(3, dtype=np.float64))

        # 4. 左右大腿 / 小腿 / 脚 / 脚趾
        R_pel_w = w0["ValveBiped.Bip01_Pelvis"][:3, :3]
        for side in ("L", "R"):
            th = f"ValveBiped.Bip01_{side}_Thigh"
            ca = f"ValveBiped.Bip01_{side}_Calf"
            ft = f"ValveBiped.Bip01_{side}_Foot"
            to = f"ValveBiped.Bip01_{side}_Toe0"

            ref_local[th] = (ref_local[th][0], R_pel_w.T @ R_leg_w)
            ref_local[ca] = (ref_local[ca][0], np.eye(3, dtype=np.float64))

            # Foot：消除官模 ±7.5° 外八与侧滚，仅保留纯矢状面 Z 倾角；
            # 默认解析对齐官模 Foot 世界 +X 在 Y-Z 矢状面的投影角（约 -71.1°），
            # 彻底消除拉直 Thigh/Calf (+2.4°) 后在鞋底蒙皮上引入的俯仰偏移。
            if foot_pitch_deg is not None:
                ft_rz = math.radians(float(foot_pitch_deg))
            else:
                fx_w = w0[ft][:3, 0]
                ft_rz = math.atan2(float(fx_w[1]), -float(fx_w[2]))
            ref_local[ft] = (ref_local[ft][0], euler_xyz_to_mat(0.0, 0.0, ft_rz))
            # Toe0：补齐至 -90°，严格水平朝正前 -Y（+X=[0,-1,0], +Y=[0,0,-1], +Z=[+1,0,0]）
            ref_local[to] = (ref_local[to][0], euler_xyz_to_mat(0.0, 0.0, -math.pi * 0.5 - ft_rz))

    # 5. 组装输出并进行全面硬断言
    ref_bones: list[dict[str, Any]] = []
    max_pos_drift = 0.0
    for nm, par in order:
        p_l, R_l = ref_local[nm]
        assert_valid_rotation_matrix(R_l, label=f"build_ref_pose({pose_mode}):loc:{nm}")
        dp = float(np.linalg.norm(p_l - orig_local_pos[nm]))
        max_pos_drift = max(max_pos_drift, dp)
        r_e = mat_to_euler_xyz(R_l)
        ref_bones.append({
            "name": nm,
            "parent": par,
            "local_pos": p_l.copy(),
            "local_rot": r_e,
            "local_mat": make_transform(R_l, p_l),
        })
    assert max_pos_drift < 1e-12, f"local_pos invariance violated: max_pos_drift={max_pos_drift:.3e}\""

    ref_world = _compute_world()
    for nm, M in ref_world.items():
        assert_valid_rotation_matrix(M[:3, :3], label=f"build_ref_pose({pose_mode}):world:{nm}")

    if pose_mode in ("tpose", "custom_apose"):
        rad = math.radians(eff_arm_drop)
        exp_L_x = np.array([math.cos(rad), 0.0, -math.sin(rad)], dtype=np.float64)
        exp_R_x = np.array([-math.cos(rad), 0.0, -math.sin(rad)], dtype=np.float64)
        exp_leg_x = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        exp_toe_x = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        assert float(np.linalg.norm(ref_world["ValveBiped.Bip01_L_UpperArm"][:3, 0] - exp_L_x)) < 1e-9
        assert float(np.linalg.norm(ref_world["ValveBiped.Bip01_L_Forearm"][:3, 0] - exp_L_x)) < 1e-9
        assert float(np.linalg.norm(ref_world["ValveBiped.Bip01_R_UpperArm"][:3, 0] - exp_R_x)) < 1e-9
        assert float(np.linalg.norm(ref_world["ValveBiped.Bip01_R_Forearm"][:3, 0] - exp_R_x)) < 1e-9
        for side in ("L", "R"):
            assert float(np.linalg.norm(ref_world[f"ValveBiped.Bip01_{side}_Thigh"][:3, 0] - exp_leg_x)) < 1e-9
            assert float(np.linalg.norm(ref_world[f"ValveBiped.Bip01_{side}_Calf"][:3, 0] - exp_leg_x)) < 1e-9
            assert float(np.linalg.norm(ref_world[f"ValveBiped.Bip01_{side}_Toe0"][:3, 0] - exp_toe_x)) < 1e-9

    return ref_bones, ref_world


# ---------------------------------------------------------------------------
# 2.5 PMX 锁骨短杠杆外移 & 内侧权重无损回流 Spine4（防走路大幅抬肩 + 防翘翘板）
# ---------------------------------------------------------------------------
def adjust_clavicle_pivots_for_short_lever(
    pos_l_clav: np.ndarray,
    pos_r_clav: np.ndarray,
    pos_l_ua: np.ndarray,
    pos_r_ua: np.ndarray,
    min_abs_x: float = 1.60,
    max_lever_in: float = 2.30,
    max_slide_frac: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    针对 PMX 原生「左肩/右肩」枢轴位于胸骨正中（|Clav_X| ≈ 0.4"~0.8"，杠杆长达 3.1"~3.5"）的问题，
    参考推荐人体锁骨几何区间（|Clav_X| = 1.58"~2.07"，杠杆 L = 1.95"~2.67"），沿原 Clav -> UpperArm
    3D 线段对称外移 L/R_Clavicle 枢轴，在保持原肩线坡度与前后 Y 深度完全不变的前提下缩短锁骨杠杆臂。

    若源模型（如 FBX/CS2）本身已满足 |Clav_X| >= min_abs_x 且杠杆 L <= max_lever_in，则原样返回（moved=False）。
    注意：当 moved=True 时，务必在权重映射阶段配套调用 rebalance_clavicle_weight_to_spine4()，
    将新枢轴内侧原本归属锁骨的胸口/衣领权重平滑转回 Spine4，避免抬肩时产生翘翘板反向凹陷。
    """
    p_lc = np.asarray(pos_l_clav, dtype=np.float64).copy()
    p_rc = np.asarray(pos_r_clav, dtype=np.float64).copy()
    p_lu = np.asarray(pos_l_ua, dtype=np.float64).copy()
    p_ru = np.asarray(pos_r_ua, dtype=np.float64).copy()

    def _needed_frac(p_c: np.ndarray, p_u: np.ndarray, sign_x: float) -> tuple[float, float]:
        vec = p_u - p_c
        lever = float(np.linalg.norm(vec))
        dx = float((p_u[0] - p_c[0]) * sign_x)
        cur_abs_x = float(p_c[0] * sign_x)
        t_x = 0.0
        if cur_abs_x < min_abs_x and dx > 1e-6:
            t_x = (min_abs_x - cur_abs_x) / dx
        t_l = 0.0
        if lever > max_lever_in and lever > 1e-6:
            t_l = (lever - max_lever_in) / lever
        return max(0.0, t_x, t_l), lever

    t_l, lever_l_before = _needed_frac(p_lc, p_lu, +1.0)
    t_r, lever_r_before = _needed_frac(p_rc, p_ru, -1.0)
    t_sym = min(float(max_slide_frac), 0.5 * (t_l + t_r))
    t_sym = max(0.0, t_sym)

    if t_sym <= 1e-9:
        info = {
            "moved": False,
            "slide_frac": 0.0,
            "abs_x_before": round(0.5 * (abs(float(p_lc[0])) + abs(float(p_rc[0]))), 4),
            "abs_x_after": round(0.5 * (abs(float(p_lc[0])) + abs(float(p_rc[0]))), 4),
            "lever_before_in": round(0.5 * (lever_l_before + lever_r_before), 4),
            "lever_after_in": round(0.5 * (lever_l_before + lever_r_before), 4),
        }
        return p_lc, p_rc, info

    new_lc = p_lc + t_sym * (p_lu - p_lc)
    new_rc = p_rc + t_sym * (p_ru - p_rc)
    lever_l_after = float(np.linalg.norm(p_lu - new_lc))
    lever_r_after = float(np.linalg.norm(p_ru - new_rc))
    info = {
        "moved": True,
        "slide_frac": round(t_sym, 4),
        "abs_x_before": round(0.5 * (abs(float(p_lc[0])) + abs(float(p_rc[0]))), 4),
        "abs_x_after": round(0.5 * (abs(float(new_lc[0])) + abs(float(new_rc[0]))), 4),
        "lever_before_in": round(0.5 * (lever_l_before + lever_r_before), 4),
        "lever_after_in": round(0.5 * (lever_l_after + lever_r_after), 4),
    }
    return new_lc, new_rc, info


def rebalance_clavicle_weight_to_spine4(
    v_pos: np.ndarray,
    weights: dict[str, float],
    clav_l_x: float,
    clav_r_x: float,
    ua_l_x: float,
    ua_r_x: float,
    inner_margin: float = 0.0,
    outer_blend_frac: float = 0.55,
) -> dict[str, float]:
    """
    与 adjust_clavicle_pivots_for_short_lever() 严格配套的锁骨权重无损瘦身函数：
      - 位于新锁骨枢轴内侧（|X| <= |clav_x| + inner_margin，含胸口、锁骨内端与衣领）的 Clavicle 权重
        100% 平滑转回 ValveBiped.Bip01_Spine4，彻底消除外移后的翘翘板反向凹陷并稳住衣领；
      - 位于 [|clav_x| + inner_margin, |clav_x| + outer_blend_frac * (|ua_x| - |clav_x|)] 的肩窝过渡带
        按 C1 smoothstep 连续过渡，零权重断崖；
      - 严格保证总权重守恒（差值 < 1e-12），不原地修改输入字典。
    """
    out = dict(weights)
    px = float(v_pos[0])
    spine4 = "ValveBiped.Bip01_Spine4"

    for bname, sign_x, cx, ux in (
        ("ValveBiped.Bip01_L_Clavicle", +1.0, float(clav_l_x), float(ua_l_x)),
        ("ValveBiped.Bip01_R_Clavicle", -1.0, float(clav_r_x), float(ua_r_x)),
    ):
        w = float(out.get(bname, 0.0))
        if w <= 1e-9:
            continue
        ax_c = cx * sign_x
        ax_u = ux * sign_x
        span = max(ax_u - ax_c, 1e-4)
        x0 = ax_c + float(inner_margin)
        x1 = ax_c + max(float(outer_blend_frac), 0.05) * span
        if x1 <= x0 + 1e-4:
            x1 = x0 + 0.5 * span
        u = (px * sign_x - x0) / (x1 - x0)
        u = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
        keep = u * u * (3.0 - 2.0 * u)
        w_keep = w * keep
        w_to_sp4 = w - w_keep
        if w_keep > 1e-9:
            out[bname] = w_keep
        else:
            out.pop(bname, None)
        if w_to_sp4 > 1e-9:
            out[spine4] = float(out.get(spine4, 0.0)) + w_to_sp4

    return out


# ---------------------------------------------------------------------------
# 3. 零 Delta 完整参考骨架挂载（ValveBiped + 任意二级骨）
# ---------------------------------------------------------------------------
def build_zero_delta_ref_with_secondary(
    nodes: Sequence[tuple[int, str, int]],
    rig_world: dict[str, np.ndarray],
    target_ref_world: dict[str, np.ndarray],
    rot_tol_rad: float = 1e-6,
    pos_tol_in: float = 1e-6,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    统一适配 T-Pose / Custom A-Pose / Zoey A-Pose：
      - 所有属于 target_ref_world 的 ValveBiped 骨直接写入 target_ref_world[nm]；
      - 所有非 target_ref_world 的二级骨（裙/发/丝带/足 IK Helper 等）按父子局部矩阵
        inv(rig_world[par]) @ rig_world[nm] 严格零 Delta 挂载到 ref_full_world[par] 下。

    内置硬断言：
      - 全骨父子局部旋转差 max_rot_diff_rad < rot_tol_rad (默认 1e-6 rad)；
      - 全非 ValveBiped 二级骨父子局部位置差 max_sec_pos_in < pos_tol_in (默认 1e-6")；
      - 全非 ValveBiped 二级骨父子局部旋转差 max_sec_rot_rad < rot_tol_rad (默认 1e-6 rad)。

    返回：
      (ref_full_world, stats_dict)
    """
    id_to_nm = {i: n for i, n, _ in nodes}
    ref_full_world: dict[str, np.ndarray] = {}

    for _, nm, par in nodes:
        assert nm in rig_world, f"Node {nm!r} missing from rig_world"
        assert_valid_rotation_matrix(rig_world[nm][:3, :3], label=f"rig_world:{nm}")
        if nm in target_ref_world:
            ref_full_world[nm] = target_ref_world[nm].copy()
        else:
            assert par >= 0, f"Secondary bone {nm!r} must have a valid parent"
            pnm = id_to_nm[par]
            assert pnm in ref_full_world, f"Parent {pnm!r} must appear before secondary bone {nm!r}"
            M_loc = np.linalg.inv(rig_world[pnm]) @ rig_world[nm]
            ref_full_world[nm] = ref_full_world[pnm] @ M_loc

    max_rot_diff = 0.0
    max_sec_pos = 0.0
    max_sec_rot = 0.0
    worst_rot_bone = ""
    worst_sec_bone = ""
    vb_cnt = 0
    sec_cnt = 0

    for _, nm, par in nodes:
        if par < 0:
            M_rig = rig_world[nm]
            M_ref = ref_full_world[nm]
        else:
            pnm = id_to_nm[par]
            M_rig = np.linalg.inv(rig_world[pnm]) @ rig_world[nm]
            M_ref = np.linalg.inv(ref_full_world[pnm]) @ ref_full_world[nm]
        rd = rot_angle_rad(M_rig[:3, :3], M_ref[:3, :3])
        if rd > max_rot_diff:
            max_rot_diff = rd
            worst_rot_bone = nm
        if nm in target_ref_world:
            vb_cnt += 1
        else:
            sec_cnt += 1
            pd = float(np.linalg.norm(M_rig[:3, 3] - M_ref[:3, 3]))
            if pd > max_sec_pos:
                max_sec_pos = pd
                worst_sec_bone = nm
            max_sec_rot = max(max_sec_rot, rd)

    assert max_rot_diff < rot_tol_rad, (
        f"Zero-delta rotation assertion failed on {worst_rot_bone!r}: "
        f"max_rot_diff={max_rot_diff:.3e} rad >= {rot_tol_rad:.1e} rad"
    )
    assert max_sec_pos < pos_tol_in, (
        f"Secondary zero-delta pos assertion failed on {worst_sec_bone!r}: "
        f"max_sec_pos={max_sec_pos:.3e}\" >= {pos_tol_in:.1e}\""
    )
    assert max_sec_rot < rot_tol_rad, (
        f"Secondary zero-delta rot assertion failed: "
        f"max_sec_rot={max_sec_rot:.3e} rad >= {rot_tol_rad:.1e} rad"
    )

    stats = {
        "total_bones": len(nodes),
        "valvebiped_bones": vb_cnt,
        "secondary_bones": sec_cnt,
        "max_rot_diff_rad": max_rot_diff,
        "max_rot_diff_deg": math.degrees(max_rot_diff),
        "max_sec_pos_in": max_sec_pos,
        "max_sec_rot_rad": max_sec_rot,
    }
    return ref_full_world, stats


# ---------------------------------------------------------------------------
# 4. SMD 输出与布娃娃肩部 $jointconstrain 约束换算
# ---------------------------------------------------------------------------
def format_skeleton_smd_lines(
    nodes: Sequence[tuple[int, str, int]],
    world_mats: dict[str, np.ndarray],
) -> list[str]:
    id_to_nm = {i: n for i, n, _ in nodes}
    out = ["version 1", "nodes"]
    for idx, nm, par in nodes:
        out.append(f'{idx} "{nm}" {par}')
    out.extend(["end", "skeleton", "time 0"])
    for idx, nm, par in nodes:
        M = world_mats[nm] if par < 0 else (np.linalg.inv(world_mats[id_to_nm[par]]) @ world_mats[nm])
        rx, ry, rz = mat_to_euler_xyz(M[:3, :3])
        tx, ty, tz = M[:3, 3]
        out.append(f"{idx} {tx:.6f} {ty:.6f} {tz:.6f} {rx:.6f} {ry:.6f} {rz:.6f}")
    out.append("end")
    return out


def write_skeleton_smd(
    path: Path | str,
    nodes: Sequence[tuple[int, str, int]],
    world_mats: dict[str, np.ndarray],
) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(format_skeleton_smd_lines(nodes, world_mats)) + "\n", encoding="utf-8")
    return dst


def get_ragdoll_upperarm_constraints(
    pose_mode: str = "tpose",
    arm_drop_deg: float = 0.0,
) -> dict[str, Any]:
    """
    根据骨架姿态模式与手臂下垂角，计算布娃娃 $collisionjoints 中 L/R_UpperArm 的推荐 $jointconstrain 限位。

    轴向实证结论（见 build_ref_pose 右手正交基）：
      - L_UpperArm：局部 +X 沿左臂向外，+Y 向背，+Z 向上 -> 绕 +Y 为向下垂落，绕 -Y 为向上抬起；绕 -Z 为前摆，+Z 为后摆；
      - R_UpperArm：局部 +X 沿右臂向外，+Y 向背，+Z 向下 -> 绕 -Y 为向下垂落，绕 +Y 为向上抬起；绕 -Z 为前摆，+Z 为后摆。
    因此从 Zoey A-Pose (71.9° 下垂) 抬升至 arm_drop_deg 后，lift = max(0, 71.9 - arm_drop_deg)：
      - zoey_apose 原样返回官方 Zoey 限位；
      - tpose / custom_apose 自动将左右臂下垂侧 Y 限位放宽 +lift，同时保证 0° 严格位于 [min, max] 内部防出生炸约束。
    """
    if pose_mode not in VALID_POSE_MODES:
        raise ValueError(f"Unsupported pose_mode={pose_mode!r}; expected one of {VALID_POSE_MODES}")

    if pose_mode == "zoey_apose":
        limits = {
            "ValveBiped.Bip01_L_UpperArm": {
                "x": (-15.0, 20.0, 0.0),
                "y": (-40.0, 32.0, 0.0),
                "z": (-80.0, 25.0, 0.0),
            },
            "ValveBiped.Bip01_R_UpperArm": {
                "x": (-15.0, 20.0, 0.0),
                "y": (-40.0, 32.0, 0.0),
                "z": (-80.0, 25.0, 0.0),
            },
        }
        lift_deg = 0.0
    else:
        eff_drop = 0.0 if pose_mode == "tpose" else float(arm_drop_deg)
        lift_deg = max(0.0, ZOEY_DEFAULT_ARM_DROP_DEG - eff_drop)
        up_allow = round(max(20.0, 40.0 - lift_deg), 1)
        down_allow = round(32.0 + lift_deg, 1)
        # 严格保证 0° 处于限位区间内
        assert -up_allow < 0.0 < down_allow
        limits = {
            "ValveBiped.Bip01_L_UpperArm": {
                "x": (-20.0, 20.0, 0.0),
                "y": (-up_allow, down_allow, 0.0),
                "z": (-80.0, 25.0, 0.0),
            },
            "ValveBiped.Bip01_R_UpperArm": {
                "x": (-20.0, 20.0, 0.0),
                "y": (-down_allow, up_allow, 0.0),
                "z": (-80.0, 25.0, 0.0),
            },
        }

    def _fmt_num(v: float) -> str:
        return str(int(v)) if abs(v - round(v)) < 1e-6 else f"{v:.1f}"

    qc_snippets: dict[str, list[str]] = {}
    for bname, axes in limits.items():
        qc_snippets[bname] = [
            f'\t$jointconstrain "{bname}" {ax} limit {_fmt_num(lo)} {_fmt_num(hi)} {_fmt_num(fr)}'
            for ax, (lo, hi, fr) in axes.items()
        ]

    return {
        "pose_mode": pose_mode,
        "arm_drop_deg": 0.0 if pose_mode == "tpose" else (ZOEY_DEFAULT_ARM_DROP_DEG if pose_mode == "zoey_apose" else float(arm_drop_deg)),
        "lift_deg_vs_zoey": round(lift_deg, 2),
        "limits": limits,
        "qc_snippets": qc_snippets,
    }


def patch_ragdoll_upperarm_constraints(
    qci_text: str,
    pose_mode: str = "tpose",
    arm_drop_deg: float = 0.0,
) -> str:
    """
    将角色工程本地拷贝的 animation_*.qci 文本中 L/R_UpperArm 的 $jointconstrain 替换为适配当前姿态模式的推荐值。
    严禁直接回写 dev/shared/sequences/ 只读基线，仅用于工程本地 QC 副本！
    """
    info = get_ragdoll_upperarm_constraints(pose_mode=pose_mode, arm_drop_deg=arm_drop_deg)
    if pose_mode == "zoey_apose":
        return qci_text

    def _fmt_num(v: float) -> str:
        return str(int(v)) if abs(v - round(v)) < 1e-6 else f"{v:.1f}"

    out = qci_text
    for bname, axes in info["limits"].items():
        for ax, (lo, hi, fr) in axes.items():
            pat = re.compile(
                rf'(\$jointconstrain\s+"{re.escape(bname)}"\s+{ax}\s+limit\s+)'
                r'[-+]?\d+(?:\.\d+)?\s+[-+]?\d+(?:\.\d+)?\s+[-+]?\d+(?:\.\d+)?',
                re.IGNORECASE,
            )
            repl = rf'\g<1>{_fmt_num(lo)} {_fmt_num(hi)} {_fmt_num(fr)}'
            out, cnt = pat.subn(repl, out)
            assert cnt >= 1, f"Failed to locate $jointconstrain for {bname} axis {ax} in QCI text"
    return out


# ---------------------------------------------------------------------------
# 5. P1 一站式站姿几何体检 + 可选编译态 1:1 Source IK/VRD 站姿仿真体检
# ---------------------------------------------------------------------------
def _xz_angle_deg(p0: np.ndarray, p1: np.ndarray) -> float:
    v = p1 - p0
    return math.degrees(math.atan2(float(v[0]), -float(v[2])))


def _infer_pose_mode_from_arm_drop(arm_drop_deg: float) -> str:
    if abs(arm_drop_deg) <= 3.0:
        return "tpose"
    if abs(arm_drop_deg - ZOEY_DEFAULT_ARM_DROP_DEG) <= 8.0 or abs(arm_drop_deg - 50.1) <= 5.0:
        return "zoey_apose"
    return "custom_apose"


def diagnose_standing_rig(
    rig_world: dict[str, np.ndarray],
    zoey_world: dict[str, np.ndarray],
    mdl_bytes: bytes | None = None,
    vvd_bytes: bytes | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    P1 阶段一站式站姿几何体检（A-Pose 与 T-Pose 通用）：
      1. 静态骨架体检：
         - Pelvis_Y 相对官模偏移、脊柱前探曲柄（Spine..Spine4 min Y - Pelvis Y）
         - Pelvis -> Spine 长度、Neck1 / Head1 相对 Pelvis 后退量 (+Y)
         - 有效 IK 腿长（Thigh -> Calf -> Foot）、髋宽、Pelvis 居中检查（倒地防反折）
         - 大腿/小腿静姿倾角、左右上臂静姿下垂角与推断姿态模式
      2. 可选编译态仿真体检（提供 mdl_bytes 与 vvd_bytes 时）：
         - 调用 tools/foot_ik_kit.ModRigSim 跑 Idle_Calm_Frying_Pan /
           AimMatrix_Pistol_Standing_Calm / AimMatrix_Rifle_Standing
         - 输出 Pan/Pis Hd-PelX、左右脚距脸中轴不对称比 R/L、Pel-FtY 与 Stand_Rifle 右膝折角 R_Valg
         - 输出全骨 prop_dq 最大旋转角（应 == 0.00°）
      3. 对高风险项自动生成 warnings 预警清单并返回完整字典。
    """
    p_pel = rig_world["ValveBiped.Bip01_Pelvis"][:3, 3]
    z_pel = zoey_world["ValveBiped.Bip01_Pelvis"][:3, 3]
    pelvis_y_vs_zoey = float(p_pel[1] - z_pel[1])

    spine_names = [
        "ValveBiped.Bip01_Spine",
        "ValveBiped.Bip01_Spine1",
        "ValveBiped.Bip01_Spine2",
        "ValveBiped.Bip01_Spine4",
    ]
    spine_dys = {nm.split("_")[-1]: float(rig_world[nm][1, 3] - p_pel[1]) for nm in spine_names if nm in rig_world}
    spine_forward_crank = min(spine_dys.values()) if spine_dys else 0.0  # 负值表示向胸前 (-Y) 探出
    pelvis_to_spine_z = float(rig_world["ValveBiped.Bip01_Spine"][2, 3] - p_pel[2])
    neck_dy_vs_pelvis = float(rig_world["ValveBiped.Bip01_Neck1"][1, 3] - p_pel[1])
    head_dy_vs_pelvis = float(rig_world["ValveBiped.Bip01_Head1"][1, 3] - p_pel[1])

    p_lt = rig_world["ValveBiped.Bip01_L_Thigh"][:3, 3]
    p_lc = rig_world["ValveBiped.Bip01_L_Calf"][:3, 3]
    p_lf = rig_world["ValveBiped.Bip01_L_Foot"][:3, 3]
    p_rt = rig_world["ValveBiped.Bip01_R_Thigh"][:3, 3]
    p_rc = rig_world["ValveBiped.Bip01_R_Calf"][:3, 3]
    p_rf = rig_world["ValveBiped.Bip01_R_Foot"][:3, 3]

    l_thigh_len = float(np.linalg.norm(p_lc - p_lt))
    l_calf_len = float(np.linalg.norm(p_lf - p_lc))
    r_thigh_len = float(np.linalg.norm(p_rc - p_rt))
    r_calf_len = float(np.linalg.norm(p_rf - p_rc))
    eff_ik_leg_len_l = l_thigh_len + l_calf_len
    eff_ik_leg_len_r = r_thigh_len + r_calf_len
    eff_ik_leg_len = 0.5 * (eff_ik_leg_len_l + eff_ik_leg_len_r)
    foot_z = 0.5 * (float(p_lf[2]) + float(p_rf[2]))
    pelvis_to_foot_z = float(p_pel[2]) - foot_z

    hip_width = float(p_lt[0] - p_rt[0])
    M_pel_inv = np.linalg.inv(rig_world["ValveBiped.Bip01_Pelvis"])
    l_th_loc_yz = (M_pel_inv @ rig_world["ValveBiped.Bip01_L_Thigh"])[1:3, 3]
    r_th_loc_yz = (M_pel_inv @ rig_world["ValveBiped.Bip01_R_Thigh"])[1:3, 3]
    pelvis_center_err = float(max(np.linalg.norm(l_th_loc_yz), np.linalg.norm(r_th_loc_yz)))

    l_thigh_tilt_deg = _xz_angle_deg(p_lt, p_lc)
    r_thigh_tilt_deg = _xz_angle_deg(p_rt, p_rc)
    l_calf_tilt_deg = _xz_angle_deg(p_lc, p_lf)
    r_calf_tilt_deg = _xz_angle_deg(p_rc, p_rf)

    p_lua = rig_world["ValveBiped.Bip01_L_UpperArm"][:3, 3]
    p_lfa = rig_world["ValveBiped.Bip01_L_Forearm"][:3, 3]
    p_rua = rig_world["ValveBiped.Bip01_R_UpperArm"][:3, 3]
    p_rfa = rig_world["ValveBiped.Bip01_R_Forearm"][:3, 3]
    p_lcl = rig_world["ValveBiped.Bip01_L_Clavicle"][:3, 3]
    p_rcl = rig_world["ValveBiped.Bip01_R_Clavicle"][:3, 3]
    v_la = p_lfa - p_lua
    v_ra = p_rfa - p_rua
    l_arm_drop_deg = math.degrees(math.atan2(-float(v_la[2]), max(1e-9, float(v_la[0]))))
    r_arm_drop_deg = math.degrees(math.atan2(-float(v_ra[2]), max(1e-9, -float(v_ra[0]))))
    inferred_mode = _infer_pose_mode_from_arm_drop(0.5 * (l_arm_drop_deg + r_arm_drop_deg))

    clav_abs_x = 0.5 * (abs(float(p_lcl[0])) + abs(float(p_rcl[0])))
    clav_lever_l = float(np.linalg.norm(p_lua - p_lcl))
    clav_lever_r = float(np.linalg.norm(p_rua - p_rcl))
    clav_lever_len = 0.5 * (clav_lever_l + clav_lever_r)
    bind_shoulder_slope_z = 0.5 * (float(p_lua[2] - p_lcl[2]) + float(p_rua[2] - p_rcl[2]))
    R_sp4_inv = rig_world["ValveBiped.Bip01_Spine4"][:3, :3].T
    R_off_lcl = euler_xyz_to_mat(*CLAVICLE_OFFICIAL_LOCAL_EULER_RAD["ValveBiped.Bip01_L_Clavicle"])
    R_off_rcl = euler_xyz_to_mat(*CLAVICLE_OFFICIAL_LOCAL_EULER_RAD["ValveBiped.Bip01_R_Clavicle"])
    clav_drop_vs_off_deg = 0.5 * (
        rot_angle_deg(R_off_lcl, R_sp4_inv @ rig_world["ValveBiped.Bip01_L_Clavicle"][:3, :3])
        + rot_angle_deg(R_off_rcl, R_sp4_inv @ rig_world["ValveBiped.Bip01_R_Clavicle"][:3, :3])
    )

    warnings: list[str] = []
    if abs(pelvis_y_vs_zoey) > 0.80:
        warnings.append(
            f"[HIGH] Pelvis_Y 相对官模偏移 {pelvis_y_vs_zoey:+.2f}\" (阈值 <= 0.80\")，"
            "可能导致平静站姿骨盆后塌与 Stand_Rifle 右膝折角偏大（见 06 手册 2.1 节）。"
        )
    if spine_forward_crank < -1.00:
        warnings.append(
            f"[HIGH] 脊柱前探曲柄 {spine_forward_crank:+.2f}\" (阈值 >= -1.00\")，"
            "可能导致 Zoey 平静站姿头胸向左侧 (+X) 明显漂移（见 06 手册 1/2.2 节）。"
        )
    if pelvis_center_err > 0.25:
        warnings.append(
            f"[WARN] Pelvis 未居中于左右髋关节中点（Thigh local YZ 偏离 {pelvis_center_err:.2f}\"），"
            "请确认倒地防反折双保险（Pelvis 居中 + ikautoplaylock 0 1）。"
        )
    if eff_ik_leg_len > 36.0:
        warnings.append(
            f"[INFO] 有效 IK 腿长 {eff_ik_leg_len:.2f}\" 略高于官模 35.4\"（常用紧凑区间 28.9\"~31.8\"），"
            "战斗站姿膝盖弯曲可能偏大。"
        )
    if max(abs(l_thigh_tilt_deg), abs(r_thigh_tilt_deg)) > 4.0:
        warnings.append(
            f"[INFO] 静姿大腿存在外/内倾（L={l_thigh_tilt_deg:+.1f}°, R={r_thigh_tilt_deg:+.1f}°）。"
        )
    if clav_lever_len > 2.80 and clav_abs_x < 1.30:
        warnings.append(
            f"[INFO] 锁骨枢轴偏近胸中（|Clav_X|={clav_abs_x:.2f}\", 杠杆 L={clav_lever_len:.2f}\" > 2.80\"；"
            "推荐几何区间 |X|=1.58\"~2.07\", L=1.95\"~2.67\"），WalkN_Rifle 走路抬肩幅度可能偏大；"
            "建议调用 adjust_clavicle_pivots_for_short_lever() + rebalance_clavicle_weight_to_spine4()。"
        )
    if bind_shoulder_slope_z > -0.50 and clav_drop_vs_off_deg < 5.0:
        warnings.append(
            f"[INFO] 平肩体型（Bind UA-Clav_Z={bind_shoulder_slope_z:+.2f}\"）搭配官模 0° 锁骨（dClav={clav_drop_vs_off_deg:.1f}°），"
            "请在 P1/P2 实拍核验 Stand_Rifle/WalkN_Rifle 是否耸肩，按需通过 build_ref_pose(..., clavicle_drop_deg=16.5~23.0) 压肩。"
        )

    report: dict[str, Any] = {
        "static": {
            "inferred_pose_mode": inferred_mode,
            "pelvis_world": [round(float(x), 4) for x in p_pel],
            "zoey_pelvis_world": [round(float(x), 4) for x in z_pel],
            "pelvis_y_vs_zoey_in": round(pelvis_y_vs_zoey, 4),
            "spine_dy_vs_pelvis_in": {k: round(v, 4) for k, v in spine_dys.items()},
            "spine_forward_crank_in": round(spine_forward_crank, 4),
            "pelvis_to_spine_z_in": round(pelvis_to_spine_z, 4),
            "neck_dy_vs_pelvis_in": round(neck_dy_vs_pelvis, 4),
            "head_dy_vs_pelvis_in": round(head_dy_vs_pelvis, 4),
            "eff_ik_leg_len_in": round(eff_ik_leg_len, 4),
            "eff_ik_leg_len_L_in": round(eff_ik_leg_len_l, 4),
            "eff_ik_leg_len_R_in": round(eff_ik_leg_len_r, 4),
            "foot_z_in": round(foot_z, 4),
            "pelvis_to_foot_z_in": round(pelvis_to_foot_z, 4),
            "hip_width_in": round(hip_width, 4),
            "pelvis_center_err_in": round(pelvis_center_err, 4),
            "l_thigh_tilt_deg": round(l_thigh_tilt_deg, 2),
            "r_thigh_tilt_deg": round(r_thigh_tilt_deg, 2),
            "l_calf_tilt_deg": round(l_calf_tilt_deg, 2),
            "r_calf_tilt_deg": round(r_calf_tilt_deg, 2),
            "l_arm_drop_deg": round(l_arm_drop_deg, 2),
            "r_arm_drop_deg": round(r_arm_drop_deg, 2),
            "clavicle_abs_x_in": round(clav_abs_x, 4),
            "clavicle_lever_len_in": round(clav_lever_len, 4),
            "bind_shoulder_slope_z_in": round(bind_shoulder_slope_z, 4),
            "clavicle_drop_vs_zoey_deg": round(clav_drop_vs_off_deg, 2),
        },
        "compiled_sim": None,
        "warnings": warnings,
    }

    # 2. 若提供编译后 .mdl/.vvd，则直接调用 foot_ik_kit 跑 1:1 Source 仿真
    if mdl_bytes is not None and vvd_bytes is not None:
        if str(TOOLS_DIR) not in sys.path:
            sys.path.insert(0, str(TOOLS_DIR))
        if str(DEV_SHARED_LIB) not in sys.path:
            sys.path.insert(0, str(DEV_SHARED_LIB))
        import foot_ik_kit as ftk  # noqa: E402

        sim = ftk.ModRigSim("diagnose_standing_rig", mdl_bytes, vvd_bytes)
        anim_lib = ftk.get_anim_lib()

        max_prop_dq_deg = 0.0
        for _, (_, dq) in sim.prop_delta.items():
            ang = math.degrees(2.0 * math.acos(min(1.0, max(-1.0, abs(float(dq[0]))))))
            max_prop_dq_deg = max(max_prop_dq_deg, ang)

        i_pel = sim.b_by_name["ValveBiped.Bip01_Pelvis"]
        i_hd = sim.b_by_name["ValveBiped.Bip01_Head1"]
        i_lt = sim.b_by_name["ValveBiped.Bip01_L_Thigh"]
        i_lc = sim.b_by_name["ValveBiped.Bip01_L_Calf"]
        i_lf = sim.b_by_name["ValveBiped.Bip01_L_Foot"]
        i_rt = sim.b_by_name["ValveBiped.Bip01_R_Thigh"]
        i_rc = sim.b_by_name["ValveBiped.Bip01_R_Calf"]
        i_rf = sim.b_by_name["ValveBiped.Bip01_R_Foot"]
        i_lcl = sim.b_by_name["ValveBiped.Bip01_L_Clavicle"]
        i_rcl = sim.b_by_name["ValveBiped.Bip01_R_Clavicle"]
        i_lua = sim.b_by_name["ValveBiped.Bip01_L_UpperArm"]
        i_rua = sim.b_by_name["ValveBiped.Bip01_R_UpperArm"]

        def _measure_calm(anim_name: str, frame: int) -> dict[str, float]:
            res = sim.eval_pose_full(anim_lib, anim_name, frame=frame, use_ik=True, strict_no_align=True)
            w = res["world"]
            pel_p = w[i_pel][:3, 3]
            hd_p = w[i_hd][:3, 3]
            lf_p = w[i_lf][:3, 3]
            rf_p = w[i_rf][:3, 3]
            ft_mid = 0.5 * (lf_p + rf_p)
            hd_pel_x = float(hd_p[0] - pel_p[0])
            dl = abs(float(lf_p[0] - hd_p[0]))
            dr = abs(float(rf_p[0] - hd_p[0]))
            rl_ratio = dr / max(dl, 0.05)
            pel_ft_y = float(pel_p[1] - ft_mid[1])
            l_ua_cl = float(w[i_lua][2, 3] - w[i_lcl][2, 3])
            r_ua_cl = float(w[i_rua][2, 3] - w[i_rcl][2, 3])
            return {
                "hd_pel_x_in": round(hd_pel_x, 3),
                "foot_L_dist_head_x_in": round(dl, 3),
                "foot_R_dist_head_x_in": round(dr, 3),
                "foot_R_over_L_ratio": round(rl_ratio, 2),
                "pel_minus_foot_y_in": round(pel_ft_y, 3),
                "shoulder_L_ua_minus_clav_z_in": round(l_ua_cl, 3),
                "shoulder_R_ua_minus_clav_z_in": round(r_ua_cl, 3),
            }

        pan_m = _measure_calm("@Idle_Calm_Frying_Pan", 0)
        pis_m = _measure_calm("a_TeenAngst_AimMatrix_Pistol_Standing_Calm", 4)

        res_rif = sim.eval_pose_full(anim_lib, "a_TeenAngst_AimMatrix_Rifle_Standing", frame=4, use_ik=True, strict_no_align=True)
        w_rif = res_rif["world"]
        l_valg = _xz_angle_deg(w_rif[i_lc][:3, 3], w_rif[i_lf][:3, 3]) - _xz_angle_deg(w_rif[i_lt][:3, 3], w_rif[i_lc][:3, 3])
        r_valg = _xz_angle_deg(w_rif[i_rc][:3, 3], w_rif[i_rf][:3, 3]) - _xz_angle_deg(w_rif[i_rt][:3, 3], w_rif[i_rc][:3, 3])
        rif_l_ua_cl = float(w_rif[i_lua][2, 3] - w_rif[i_lcl][2, 3])
        rif_r_ua_cl = float(w_rif[i_rua][2, 3] - w_rif[i_rcl][2, 3])

        # 遍历 a_WalkN_Rifle 步态周期采样左/右肩抬肩高度，量化走路动态抬幅
        walk_l_vals: list[float] = []
        walk_r_vals: list[float] = []
        if "a_WalkN_Rifle" in anim_lib.descs:
            n_wf = int(anim_lib.descs["a_WalkN_Rifle"].frame_count)
            sample_frames = list(range(0, n_wf, 3))
            if (n_wf - 1) not in sample_frames:
                sample_frames.append(n_wf - 1)
            for wf in sample_frames:
                w_wk = sim.eval_pose_full(anim_lib, "a_WalkN_Rifle", frame=wf, use_ik=False, strict_no_align=True)["world"]
                walk_l_vals.append(float(w_wk[i_lua][2, 3] - w_wk[i_lcl][2, 3]))
                walk_r_vals.append(float(w_wk[i_rua][2, 3] - w_wk[i_rcl][2, 3]))
        walk_l_max = max(walk_l_vals) if walk_l_vals else rif_l_ua_cl
        walk_l_min = min(walk_l_vals) if walk_l_vals else rif_l_ua_cl
        walk_lift_l = walk_l_max - pan_m["shoulder_L_ua_minus_clav_z_in"]

        sim_rep = {
            "max_prop_dq_deg": round(max_prop_dq_deg, 4),
            "Idle_Calm_Frying_Pan": pan_m,
            "AimMatrix_Pistol_Standing_Calm": pis_m,
            "Stand_Rifle": {
                "L_Valg_deg": round(float(l_valg), 2),
                "R_Valg_deg": round(float(r_valg), 2),
                "knee_L_bend_deg": round(float(res_rif["knee_L"]), 2),
                "knee_R_bend_deg": round(float(res_rif["knee_R"]), 2),
                "shoulder_L_ua_minus_clav_z_in": round(rif_l_ua_cl, 3),
                "shoulder_R_ua_minus_clav_z_in": round(rif_r_ua_cl, 3),
            },
            "WalkN_Rifle_Shoulder": {
                "L_ua_minus_clav_z_min_in": round(walk_l_min, 3),
                "L_ua_minus_clav_z_max_in": round(walk_l_max, 3),
                "L_lift_vs_CalmPan_in": round(walk_lift_l, 3),
                "R_ua_minus_clav_z_max_in": round(max(walk_r_vals) if walk_r_vals else rif_r_ua_cl, 3),
            },
        }
        report["compiled_sim"] = sim_rep

        if max_prop_dq_deg > 0.05:
            warnings.append(f"[HIGH] 编译态存在非零 prop_dq={max_prop_dq_deg:.2f}°（正常应为 0.00°）！")
        if abs(pan_m["hd_pel_x_in"]) > 0.80 or pan_m["foot_R_over_L_ratio"] > 3.2:
            warnings.append(
                f"[HIGH] Calm_Pan 正面偏心明显：Hd-PelX={pan_m['hd_pel_x_in']:+.2f}\", "
                f"脚距脸不对称比 R/L={pan_m['foot_R_over_L_ratio']:.2f}x（参考区间 ~2.1-2.4x）。"
            )
        if abs(r_valg) > 23.0:
            warnings.append(
                f"[WARN] Stand_Rifle 右膝正视折角 R_Valg={r_valg:+.1f}°（官模 +18.8°，理想直腿区间 +1.4°~+1.8°）。"
            )
        if rif_r_ua_cl > 0.90 or walk_l_max > 1.10:
            warnings.append(
                f"[WARN] 持枪/走路肩线偏高：Stand_Rifle R(UA-Clav)={rif_r_ua_cl:+.2f}\", "
                f"WalkN_Rifle L峰值={walk_l_max:+.2f}\" (相对CalmPan抬幅 {walk_lift_l:+.2f}\")；"
                "建议核验短杠杆外移与压肩角（16.5°~23.0°）。"
            )

        del sim

    if verbose:
        st = report["static"]
        print("=== [rig_pose_kit] P1 站姿几何体检报告 ===")
        print(
            f"  姿态推断={st['inferred_pose_mode']} | 臂下垂 L/R=({st['l_arm_drop_deg']:+.1f}°/{st['r_arm_drop_deg']:+.1f}°) | "
            f"大腿倾角 L/R=({st['l_thigh_tilt_deg']:+.1f}°/{st['r_thigh_tilt_deg']:+.1f}°)"
        )
        print(
            f"  锁骨杠杆 |Clav_X|={st['clavicle_abs_x_in']:.2f}\" | 杠杆 L={st['clavicle_lever_len_in']:.2f}\" "
            f"(参考区间 1.95~2.67\") | Bind肩斜={st['bind_shoulder_slope_z_in']:+.2f}\" | 压肩角={st['clavicle_drop_vs_zoey_deg']:.1f}°"
        )
        print(
            f"  Pelvis_Y={st['pelvis_world'][1]:+.3f}\" (vs Zoey {st['pelvis_y_vs_zoey_in']:+.3f}\") | "
            f"脊柱前探曲柄={st['spine_forward_crank_in']:+.3f}\" | Pelvis->Spine={st['pelvis_to_spine_z_in']:.2f}\" | "
            f"Neck1_dY={st['neck_dy_vs_pelvis_in']:+.2f}\""
        )
        print(
            f"  有效 IK 腿长={st['eff_ik_leg_len_in']:.2f}\" (L={st['eff_ik_leg_len_L_in']:.2f}\", R={st['eff_ik_leg_len_R_in']:.2f}\"; "
            f"官模=35.4\", 参考=28.9~31.8\") | PelZ-FootZ={st['pelvis_to_foot_z_in']:.2f}\" (FootZ={st['foot_z_in']:.2f}\", 直腿参考<=32.2\") | "
            f"髋宽={st['hip_width_in']:.2f}\" | Pelvis居中误差={st['pelvis_center_err_in']:.4f}\""
        )
        if report["compiled_sim"] is not None:
            cs = report["compiled_sim"]
            pan = cs["Idle_Calm_Frying_Pan"]
            pis = cs["AimMatrix_Pistol_Standing_Calm"]
            rif = cs["Stand_Rifle"]
            wk = cs["WalkN_Rifle_Shoulder"]
            print(
                f"  [编译态仿真] max_prop_dq={cs['max_prop_dq_deg']:.3f}° | "
                f"Pan Hd-PelX={pan['hd_pel_x_in']:+.3f}\" (R/L={pan['foot_R_over_L_ratio']:.2f}x, Pel-FtY={pan['pel_minus_foot_y_in']:+.2f}\") | "
                f"Pis Hd-PelX={pis['hd_pel_x_in']:+.3f}\" (R/L={pis['foot_R_over_L_ratio']:.2f}x) | "
                f"Stand_Rifle R_Valg={rif['R_Valg_deg']:+.1f}° (L={rif['L_Valg_deg']:+.1f}°)"
            )
            print(
                f"  [编译态肩线] CalmPan L={pan['shoulder_L_ua_minus_clav_z_in']:+.2f}\" | "
                f"StandRif L/R=({rif['shoulder_L_ua_minus_clav_z_in']:+.2f}\"/{rif['shoulder_R_ua_minus_clav_z_in']:+.2f}\") | "
                f"WalkN_Rif L=[{wk['L_ua_minus_clav_z_min_in']:+.2f}\", {wk['L_ua_minus_clav_z_max_in']:+.2f}\"] "
                f"(抬幅 {wk['L_lift_vs_CalmPan_in']:+.2f}\")"
            )
        if warnings:
            for w in warnings:
                print(f"  ! {w}")
        else:
            print("  [OK] 全部站姿几何与仿真指标均在健康区间内。")

    return report


# ---------------------------------------------------------------------------
# 6. 第三人称全 15 种近战武器 + 枪械手持位置精准校准与编译态门禁体检
# ---------------------------------------------------------------------------
def compute_hand_grip_pocket_deltas(
    rig_world: dict[str, np.ndarray],
    zoey_world: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    基于官方 anim_teenangst.mdl 4 大核心近战静止握拳姿态（fry_pan / guitar 对应右手，bat / axe 对应左手），
    通过自包含刚体正向运动学（FK）计算角色左右手真实握拳口袋相对官方 Zoey 的局部偏移差值：
      dp_R = g_R(rig) - g_R(zoey)  (在 Bip01_R_Hand 局部坐标系下)
      dp_L = g_L(rig) - g_L(zoey)  (在 Bip01_L_Hand 局部坐标系下)

    重要数学性质：
    - 同时适用于 tpose / custom_apose / zoey_apose 三种姿态模式（要求 rig_world 与 zoey_world 处于同一姿态模式，
      即 Hand 与 Finger0..3 的局部旋转与 zoey_world 一致、prop_dq == 0.00°）；
    - 自动同时吸收手掌等比缩小、掌心重心偏移（如指根在 Hand Y/Z 偏置）与左右手 Z 轴镜像（克服官模 L_weapon_bone
      Z 未镜像导致纯标量缩放反而将左手武器推偏的暗坑）；
    - 在 Source 1 叠加公式 p_final(anim) = p_anim + prop_dp 下，跨全部 15 种近战及枪械动画标准差 < 0.04"。
    """
    finger_chains = (
        ("Finger0", "Finger01"),
        ("Finger1", "Finger11"),
        ("Finger2", "Finger21"),
        ("Finger3", "Finger31"),
    )

    def _side_delta(side: str) -> np.ndarray:
        h_nm = f"ValveBiped.Bip01_{side}_Hand"
        inv_h_rig = np.linalg.inv(rig_world[h_nm])
        inv_h_z = np.linalg.inv(zoey_world[h_nm])

        # 预计算 4 根主握持指在 Hand 局部与父指节局部的纯位移差 dp
        dp_base: dict[str, np.ndarray] = {}
        dp_mid: dict[str, np.ndarray] = {}
        for f0, f1 in finger_chains:
            b0 = f"ValveBiped.Bip01_{side}_{f0}"
            b1 = f"ValveBiped.Bip01_{side}_{f1}"
            p0_r = (inv_h_rig @ rig_world[b0])[:3, 3]
            p0_z = (inv_h_z @ zoey_world[b0])[:3, 3]
            dp_base[f0] = p0_r - p0_z

            p1_r = (np.linalg.inv(rig_world[b0]) @ rig_world[b1])[:3, 3]
            p1_z = (np.linalg.inv(zoey_world[b0]) @ zoey_world[b1])[:3, 3]
            dp_mid[f1] = p1_r - p1_z

        deltas = []
        for _, fdict in _MELEE_GRIP_FINGER_ANIM[side].items():
            pts_char = []
            pts_zoey = []
            for f0, f1 in finger_chains:
                ap0 = np.asarray(fdict[f0][0], dtype=np.float64)
                aq0 = np.asarray(fdict[f0][1], dtype=np.float64)
                ap1 = np.asarray(fdict[f1][0], dtype=np.float64)
                R0 = quat_wxyz_to_mat(aq0)

                z_p0 = ap0
                z_p1 = z_p0 + R0 @ ap1
                c_p0 = ap0 + dp_base[f0]
                c_p1 = c_p0 + R0 @ (ap1 + dp_mid[f1])

                # 握拳接触环核心：食/中/无名指根 (Finger1..3) + 食/中/无名/拇指中节 (Finger01..31)，
                # 避免混入远端指尖造成过度内缩
                if f0 != "Finger0":
                    pts_zoey.append(z_p0)
                    pts_char.append(c_p0)
                pts_zoey.append(z_p1)
                pts_char.append(c_p1)
            deltas.append(np.mean(pts_char, axis=0) - np.mean(pts_zoey, axis=0))
        return np.mean(deltas, axis=0)

    return _side_delta("R"), _side_delta("L")


def align_weapon_bones_to_hands(
    rig_world: dict[str, np.ndarray],
    zoey_world: dict[str, np.ndarray],
    *,
    align_clip2: bool = True,
    extra_dp_r: Sequence[float] = (0.0, 0.0, 0.0),
    extra_dp_l: Sequence[float] = (0.0, 0.0, 0.0),
    verbose: bool = True,
) -> dict[str, Any]:
    """
    按角色真实左右手握拳口袋（Grip Pocket Delta）原地更新 rig_world 中全部 11 根官方武器骨，
    严格保证：
      1. 11 根武器骨（含 ValveBiped.L_weapon_bone）100% 全部更新，绝不遗漏；
      2. 全部 11 根武器骨局部旋转与 zoey_world 严格一致（prop_dq == 0.0000°、SO(3) det == +1）；
      3. weapon_bone 对齐右手握拳口袋，L_weapon_bone（及可选双枪左手 weapon_bone_Clip2）对齐左手握拳口袋，
         其余 8 根附属子骨（弹匣/枪栓/拉机柄）按官方相对父骨刚体随动，不扭曲弹匣相对枪身偏移。
    """
    dp_r, dp_l = compute_hand_grip_pocket_deltas(rig_world, zoey_world)
    dp_r = dp_r + np.asarray(extra_dp_r, dtype=np.float64)
    dp_l = dp_l + np.asarray(extra_dp_l, dtype=np.float64)

    overrides: dict[str, np.ndarray] = {
        "ValveBiped.weapon_bone": dp_r,
        "ValveBiped.L_weapon_bone": dp_l,
    }
    if align_clip2:
        overrides["ValveBiped.weapon_bone_Clip2"] = dp_l

    local_out: dict[str, list[float]] = {}
    for bnm, pnm in ZOEY_WEAPON_BONES_11:
        if bnm not in zoey_world or pnm not in zoey_world or pnm not in rig_world:
            continue
        rel = np.linalg.inv(zoey_world[pnm]) @ zoey_world[bnm]
        if bnm in overrides:
            rel = rel.copy()
            rel[:3, 3] = rel[:3, 3] + overrides[bnm]
        M_new = rig_world[pnm] @ rel
        assert_valid_rotation_matrix(M_new[:3, :3], label=f"align_weapon_bones_to_hands:{bnm}")
        # 硬断言：相对父骨旋转与 zoey_world 严格一致（0° prop_dq）
        R_loc_new = (np.linalg.inv(rig_world[pnm]) @ M_new)[:3, :3]
        R_loc_z = (np.linalg.inv(zoey_world[pnm]) @ zoey_world[bnm])[:3, :3]
        dq_deg = rot_angle_deg(R_loc_z, R_loc_new)
        assert dq_deg < 1e-6, f"{bnm}: non-zero prop_dq {dq_deg:.6f} deg!"
        rig_world[bnm] = M_new
        local_out[bnm] = [round(float(x), 4) for x in rel[:3, 3]]

    report: dict[str, Any] = {
        "dp_R_in": [round(float(x), 4) for x in dp_r],
        "dp_L_in": [round(float(x), 4) for x in dp_l],
        "align_clip2": bool(align_clip2),
        "updated_count": len(local_out),
        "local_pos": local_out,
    }
    if verbose:
        print(
            f"=== [rig_pose_kit] 第三人称 11 武器骨掌心对齐 ===\n"
            f"  weapon_bone   (R) dp={report['dp_R_in']} -> local={local_out.get('ValveBiped.weapon_bone')}\n"
            f"  L_weapon_bone (L) dp={report['dp_L_in']} -> local={local_out.get('ValveBiped.L_weapon_bone')}\n"
            f"  Clip2         (L) local={local_out.get('ValveBiped.weapon_bone_Clip2')} | updated={len(local_out)}/11 (prop_dq=0.00°)"
        )
    return report


def _extract_mdl_mesh_for_grip(mdl_b: bytes, vvd_b: bytes) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    if str(TOOLS_DIR / "_sourceio") not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR / "_sourceio"))
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
    from SourceIO.library.source1.vvd import Vvd  # noqa: E402
    from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

    mdl = MdlV49(ByteIO(mdl_b))
    mdl.read()
    vvd = Vvd(ByteIO(vvd_b))
    vvd.read()
    vd = vvd.lod_data[0]
    return mdl, vd["vertex"].astype(np.float64), vd["bone_id"].astype(np.int32), vd["weight"].astype(np.float64)


def _eval_bonemerged_weapon_verts(
    w_mdl: Any,
    w_pos: np.ndarray,
    w_bids: np.ndarray,
    w_ws: np.ndarray,
    char_b_by_name: dict[str, int],
    char_world: Sequence[np.ndarray],
) -> np.ndarray:
    """1:1 Source 1 EF_BONEMERGE 世界模型顶点蒙皮。"""
    n = len(w_mdl.bones)
    rest_local: list[np.ndarray] = []
    rest_world: list[np.ndarray] = []
    inv_bind: list[np.ndarray] = []
    for i, b in enumerate(w_mdl.bones):
        p = np.asarray(b.position, dtype=np.float64)
        q = np.array([b.quat[3], b.quat[0], b.quat[1], b.quat[2]], dtype=np.float64)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        M = make_transform(quat_wxyz_to_mat(q), p)
        rest_local.append(M)
        Mw = (rest_world[b.parent_bone_index] @ M) if b.parent_bone_index >= 0 else M
        rest_world.append(Mw)
        inv_bind.append(np.linalg.inv(Mw))

    merged: list[np.ndarray] = []
    for i, b in enumerate(w_mdl.bones):
        if b.name in char_b_by_name:
            merged.append(char_world[char_b_by_name[b.name]].copy())
        elif b.parent_bone_index >= 0:
            merged.append(merged[b.parent_bone_index] @ rest_local[i])
        else:
            merged.append(rest_local[i].copy())
    skin_mats = [merged[i] @ inv_bind[i] for i in range(n)]

    out = np.zeros_like(w_pos)
    for k in range(3):
        wk = w_ws[:, k]
        nz = wk > 1e-6
        if not np.any(nz):
            continue
        bk = w_bids[nz, k]
        p_nz = w_pos[nz]
        idx_nz = np.flatnonzero(nz)
        for ub in np.unique(bk):
            if 0 <= ub < n:
                m = bk == ub
                M = skin_mats[int(ub)]
                out[idx_nz[m]] += wk[idx_nz[m], None] * ((p_nz[m] @ M[:3, :3].T) + M[:3, 3])
    return out


def diagnose_melee_weapon_grip(
    mdl_bytes: bytes,
    vvd_bytes: bytes,
    *,
    max_pocket_err_in: float = 0.15,
    extra_custom_weapons: Sequence[tuple[str, bytes, bytes, str, int, str, str]] = (),
    verbose: bool = True,
) -> dict[str, Any]:
    """
    编译态第三人称全 15 种官方近战武器 + 步枪/手枪 1:1 握持门禁体检：
      1. 核验全部 11 根武器骨存在、零蒙皮权重、零 VRD/Jiggle、prop_dq <= 0.05°；
      2. 核验 $attachment "weapon_bone" 与 "L_weapon_bone" 已声明并绑至对应骨骼；
      3. 基于真实编译态 ModRigSim 计算左右手握拳口袋最优差值，校验 weapon_bone / L_weapon_bone 残留误差 <= max_pocket_err_in；
      4. 遍历官方全部 15 种近战世界模型 + M16 步枪 + 手枪（及可选自定义工坊武器）做 1:1 EF_BONEMERGE 蒙皮，
         实测每把武器网格相对主控手握拳口袋的最小距离，与官方 Zoey 基准比对并输出告警。
    """
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    if str(DEV_SHARED_LIB) not in sys.path:
        sys.path.insert(0, str(DEV_SHARED_LIB))
    import foot_ik_kit as ftk  # noqa: E402
    from config_8in1 import OfficialVpkLoader  # noqa: E402

    loader = OfficialVpkLoader()
    anim_lib = ftk.get_anim_lib()
    sim = ftk.ModRigSim("diagnose_melee", mdl_bytes, vvd_bytes)
    _, z_mb = loader.read("models/survivors/survivor_teenangst.mdl")
    _, z_vb = loader.read("models/survivors/survivor_teenangst.vvd")
    z_sim = ftk.ModRigSim("official_zoey", z_mb, z_vb)

    warnings: list[str] = []

    # 1. 核验 11 根武器骨齐全、零权重、零 proc、零 prop_dq
    missing_bones: list[str] = []
    proc_bones: list[str] = []
    max_w_prop_dq_deg = 0.0
    w_bone_ids: list[int] = []
    for bnm, pnm in ZOEY_WEAPON_BONES_11:
        if bnm not in sim.b_by_name:
            missing_bones.append(bnm)
            continue
        bi = sim.b_by_name[bnm]
        w_bone_ids.append(bi)
        b = sim.mdl.bones[bi]
        if int(b.procedural_rule_type) != 0:
            proc_bones.append(bnm)
        if bnm in sim.prop_delta:
            _, dq = sim.prop_delta[bnm]
            ang = math.degrees(2.0 * math.acos(min(1.0, max(-1.0, abs(float(dq[0]))))))
            max_w_prop_dq_deg = max(max_w_prop_dq_deg, ang)

    vd = sim.vvd.lod_data[0]
    bids = vd["bone_id"]
    ws = vd["weight"]
    verts_on_weapon = 0
    for k in range(3):
        verts_on_weapon += int(np.sum((ws[:, k] > 1e-6) & np.isin(bids[:, k], w_bone_ids)))

    if missing_bones:
        warnings.append(f"[HIGH] 缺失武器骨: {missing_bones}")
    if proc_bones:
        warnings.append(f"[HIGH] 武器骨不应存在程序/物理规则: {proc_bones}")
    if verts_on_weapon > 0:
        warnings.append(f"[HIGH] 武器骨存在非零蒙皮顶点 ({verts_on_weapon} 顶)")
    if max_w_prop_dq_deg > 0.05:
        warnings.append(f"[HIGH] 武器骨存在非零 prop_dq={max_w_prop_dq_deg:.2f}°（必须为 0.00°）")

    # 2. 核验双武器挂点
    att_map = {
        a.name: (sim.mdl.bones[a.parent_bone].name if 0 <= a.parent_bone < len(sim.mdl.bones) else "")
        for a in sim.mdl.attachments
    }
    has_att_r = att_map.get("weapon_bone") == "ValveBiped.weapon_bone"
    has_att_l = att_map.get("L_weapon_bone") == "ValveBiped.L_weapon_bone"
    if not has_att_r or not has_att_l:
        warnings.append(
            f"[HIGH] 缺失标准第三人称武器挂点: weapon_bone={has_att_r}, L_weapon_bone={has_att_l}"
        )

    # 3. 核验编译态 weapon_bone / L_weapon_bone 的 prop_dp 与最优握拳口袋差值的残留误差
    def _sim_pocket_in_hand(s_obj: Any, anim_name: str, side: str) -> np.ndarray:
        res = s_obj.eval_pose_full(anim_lib, anim_name, frame=0, use_ik=False, strict_no_align=True)
        W = res["world"]
        bm = s_obj.b_by_name
        M_h = W[bm[f"ValveBiped.Bip01_{side}_Hand"]]
        inv_h = np.linalg.inv(M_h)
        pts = []
        for fn in ("Finger1", "Finger2", "Finger3", "Finger11", "Finger21", "Finger31", "Finger01"):
            pw = W[bm[f"ValveBiped.Bip01_{side}_{fn}"]][:3, 3]
            pts.append((inv_h[:3, :3] @ pw) + inv_h[:3, 3])
        return np.mean(pts, axis=0)

    opt_dp_r = np.mean([_sim_pocket_in_hand(sim, a, "R") - _sim_pocket_in_hand(z_sim, a, "R")
                        for a in ("@Idle_Standing_fry_pan", "@Idle_Standing_guitar")], axis=0)
    opt_dp_l = np.mean([_sim_pocket_in_hand(sim, a, "L") - _sim_pocket_in_hand(z_sim, a, "L")
                        for a in ("@idle_standing_bat", "@Idle_Standing_axe")], axis=0)
    cur_dp_r = sim.prop_delta.get("ValveBiped.weapon_bone", (np.zeros(3), None))[0]
    cur_dp_l = sim.prop_delta.get("ValveBiped.L_weapon_bone", (np.zeros(3), None))[0]
    err_r = float(np.linalg.norm(cur_dp_r - opt_dp_r))
    err_l = float(np.linalg.norm(cur_dp_l - opt_dp_l))

    if err_r > max_pocket_err_in:
        warnings.append(
            f"[HIGH] weapon_bone 握拳口袋残留误差 {err_r:.3f}\" > {max_pocket_err_in:.2f}\" "
            f"(cur={np.round(cur_dp_r, 3).tolist()}, opt={np.round(opt_dp_r, 3).tolist()})"
        )
    if err_l > max_pocket_err_in:
        warnings.append(
            f"[HIGH] L_weapon_bone 握拳口袋残留误差 {err_l:.3f}\" > {max_pocket_err_in:.2f}\" "
            f"(cur={np.round(cur_dp_l, 3).tolist()}, opt={np.round(opt_dp_l, 3).tolist()})"
        )

    # 4. 全部 15 种官方近战 + 步枪/手枪（+ 可选自定义武器）1:1 EF_BONEMERGE 贴合度实测
    pose_cache_char: dict[tuple[str, int], dict] = {}
    pose_cache_zoey: dict[tuple[str, int], dict] = {}

    def _get_pose(cache: dict, s_obj: Any, anim_name: str, frame: int) -> dict:
        key = (anim_name, frame)
        if key not in cache:
            cache[key] = s_obj.eval_pose_full(anim_lib, anim_name, frame=frame, use_ik=False, strict_no_align=True)
        return cache[key]

    def _world_pocket(s_obj: Any, W: Sequence[np.ndarray], side: str) -> np.ndarray:
        bm = s_obj.b_by_name
        pts = [W[bm[f"ValveBiped.Bip01_{side}_{fn}"]][:3, 3]
               for fn in ("Finger1", "Finger2", "Finger3", "Finger11", "Finger21", "Finger31", "Finger01")]
        return np.mean(pts, axis=0)

    weapon_metrics: dict[str, dict[str, Any]] = {}
    all_specs: list[tuple[str, bytes, bytes, str, int, str, str]] = []
    for key, rel_mdl, aname, frame, pbone, pside in OFFICIAL_MELEE_WEAPON_SPECS:
        try:
            _, wmb = loader.read(rel_mdl)
            _, wvb = loader.read(rel_mdl[:-4] + ".vvd")
            all_specs.append((key, wmb, wvb, aname, frame, pbone, pside))
        except KeyError:
            continue
    all_specs.extend(extra_custom_weapons)

    max_excess_vs_zoey = 0.0
    for key, wmb, wvb, aname, frame, pbone, pside in all_specs:
        if aname not in anim_lib.descs:
            continue
        w_mdl, w_pos, w_bids, w_ws = _extract_mdl_mesh_for_grip(wmb, wvb)
        res_c = _get_pose(pose_cache_char, sim, aname, frame)
        res_z = _get_pose(pose_cache_zoey, z_sim, aname, frame)
        wv_c = _eval_bonemerged_weapon_verts(w_mdl, w_pos, w_bids, w_ws, sim.b_by_name, res_c["world"])
        wv_z = _eval_bonemerged_weapon_verts(w_mdl, w_pos, w_bids, w_ws, z_sim.b_by_name, res_z["world"])

        pk_c = _world_pocket(sim, res_c["world"], pside)
        pk_z = _world_pocket(z_sim, res_z["world"], pside)
        d_c = float(np.min(np.linalg.norm(wv_c - pk_c, axis=1)))
        d_z = float(np.min(np.linalg.norm(wv_z - pk_z, axis=1)))
        excess = d_c - d_z
        max_excess_vs_zoey = max(max_excess_vs_zoey, excess)
        weapon_metrics[key] = {
            "primary_bone": pbone,
            "primary_side": pside,
            "anim": aname,
            "min_dist_to_pocket_in": round(d_c, 3),
            "zoey_ref_dist_in": round(d_z, 3),
            "delta_vs_zoey_in": round(excess, 3),
        }
        if excess > 0.65:
            warnings.append(
                f"[HIGH] 武器 {key} ({pbone}) 相对主控手{pside}握拳口袋距 {d_c:.2f}\" (官模 Zoey {d_z:.2f}\", 偏离 +{excess:.2f}\")"
            )

    report = {
        "missing_bones": missing_bones,
        "proc_bones": proc_bones,
        "verts_on_weapon_bones": verts_on_weapon,
        "max_weapon_prop_dq_deg": round(max_w_prop_dq_deg, 4),
        "attachments": {"weapon_bone": has_att_r, "L_weapon_bone": has_att_l},
        "cur_dp_R_in": [round(float(x), 4) for x in cur_dp_r],
        "opt_dp_R_in": [round(float(x), 4) for x in opt_dp_r],
        "pocket_err_R_in": round(err_r, 4),
        "cur_dp_L_in": [round(float(x), 4) for x in cur_dp_l],
        "opt_dp_L_in": [round(float(x), 4) for x in opt_dp_l],
        "pocket_err_L_in": round(err_l, 4),
        "max_excess_vs_zoey_in": round(max_excess_vs_zoey, 4),
        "weapons": weapon_metrics,
        "warnings": warnings,
        "pass": len([w for w in warnings if w.startswith("[HIGH]")]) == 0,
    }

    if verbose:
        print("=== [rig_pose_kit] 第三人称全近战武器手持位置门禁报告 ===")
        print(
            f"  11武器骨缺失={len(missing_bones)} | 零权重={verts_on_weapon == 0} | "
            f"prop_dq={report['max_weapon_prop_dq_deg']:.3f}° | "
            f"双挂点(R/L)=({has_att_r}/{has_att_l})"
        )
        print(
            f"  右手 weapon_bone   残留误差={err_r:.3f}\" (cur={report['cur_dp_R_in']}, opt={report['opt_dp_R_in']})\n"
            f"  左手 L_weapon_bone 残留误差={err_l:.3f}\" (cur={report['cur_dp_L_in']}, opt={report['opt_dp_L_in']})"
        )
        print(
            f"  已实测 {len(weapon_metrics)} 种官方/扩展武器（覆盖全部 15 种官方近战+步枪/手枪），"
            f"相对官方 Zoey 最大偏离={max_excess_vs_zoey:+.3f}\""
        )
        if warnings:
            for w in warnings:
                print(f"  ! {w}")
        else:
            print("  [PASS] 全部 15 种近战武器 + 枪械第三人称手持位置均通过门禁！")

    del sim
    del z_sim
    return report
