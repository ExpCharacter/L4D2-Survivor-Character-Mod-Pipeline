# -*- coding: utf-8 -*-
"""
P1 3P 零减面建模与骨架管线：《蓝色星原：旅谣》原皮·涂山小玉 -> L4D2 Zoey（survivor_teenangst.mdl + _light）

严格遵循 PLAN_HANDOFF.md 全部锁定规格：
1. MODEL_SCALE_3P = 1.00，Pelvis_Y 严格对齐官模 Zoey (-1.4421")，接地 z_min = 0.0200"；
2. 直立两段式脊柱（Spine==Spine1 @ 腰，Spine2==Spine4 @ 胸，Spine2 严格 0 权）+ 宽幅 Pelvis->Spine4 躯干权重；
3. tpose (0.0°, clavicle_drop_deg=23.0) 纯净 64 骨核心官骨（从 68 骨基线删 4 根前臂 VRD: L/R_Ulna, L/R_Wrist）
   + 2 Remilia 足 IK Helper (xy0_foot_l/r) + 62 二级骨 = 128 / 128 骨：
   - 12 短蓬裙 (8 归零根骨 xy0_skirt_0..7 + 4 前/侧下摆 xy0_skirt_hem_{0,1,2,7})
   - 5 大狐尾 (xy0_foxtail_0..4) + 4 狐耳 (xy0_ear_{l,r}_{0,1}) + 10 长双马尾 (xy0_hairtail_{l,r}_{0..4})
   - 4 耳侧红绳铃铛 (xy0_sidebell_{l,r}_{0,1}) + 5 刘海鬓角 (xy0_bang_m, bang_f_{l,r}, bang_s_{l,r})
   - 6 广袖垂摆 (xy0_sleeve_{l,r}_{0..2}) + 8 后腰超长双飘带 (xy0_waistrib_{l,r}_{0..3})
   - 4 胸前蝴蝶结双飘带 (xy0_chestrib_{l,r}_{0,1}) + 4 R3 双层乳摇 (xy0_breast_{l,r}_{base,tip})
4. 删 4 前臂 VRD 三项必配本地防呆清理（bonemerge.qci / physics.smd / anims & _light anims）；
5. DQS 四肢抬臂 35.45° -> 0.0° 全覆盖臂捩/臂饰/广袖，裙身去断崖 (cliffs >= 1.2 == 0)，
   口腔 +Y 退让 +0.38"，22 帧纯净 VTA + 59 官控 + 饱满口型 (lip dz >= 0.50")，
   5-BodyPart 零减面分块 (73,349 tris) + Mat[30] 连通块级透明拆分 + 跨块共点权重统一。
"""
from __future__ import annotations

import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import rig_pose_kit as rpk  # noqa: E402


# ---------------------------------------------------------------------------
# 基础刚体与双四元数 (DQS) 数学原语
# ---------------------------------------------------------------------------
def axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / n
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def rot_between_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ortho)
        return axis_angle_mat(axis, math.pi)
    axis = np.cross(u, v)
    ang = math.acos(dot)
    return axis_angle_mat(axis, ang)


def slerp_rot(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    q0 = rpk.mat_to_quat_wxyz(R0)
    q1 = rpk.mat_to_quat_wxyz(R1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9999999:
        return rpk.quat_wxyz_to_mat((1.0 - t) * q0 + t * q1)
    th = math.acos(dot)
    st = math.sin(th)
    return rpk.quat_wxyz_to_mat((math.sin((1.0 - t) * th) * q0 + math.sin(t * th) * q1) / st)


def q_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def rigid_mat_to_dq(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qr = rpk.mat_to_quat_wxyz(M[:3, :3])
    t = M[:3, 3]
    qd = 0.5 * q_mul_wxyz(np.array([0.0, float(t[0]), float(t[1]), float(t[2])], dtype=np.float64), qr)
    return qr, qd


def dq_to_rigid_mat(qr: np.ndarray, qd: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(qr))
    if n < 1e-12:
        return np.eye(4, dtype=np.float64)
    qr = qr / n
    qd = qd / n
    qd = qd - float(np.dot(qr, qd)) * qr
    qr_conj = np.array([qr[0], -qr[1], -qr[2], -qr[3]], dtype=np.float64)
    t_q = 2.0 * q_mul_wxyz(qd, qr_conj)
    return rpk.make_transform(rpk.quat_wxyz_to_mat(qr), t_q[1:4])


def xform_pt(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (M @ np.array([float(p[0]), float(p[1]), float(p[2]), 1.0], dtype=np.float64))[:3]


# ---------------------------------------------------------------------------
# 1. 构建纯净 64 官骨 + 62 二级骨（不含 2 足 IK Helper，DQS 接地后挂入）
# ---------------------------------------------------------------------------
def build_orig_xiaoyu_rig(
    pmx_bones: list[dict],
    vb64: list[dict],
    zoey_world_64: dict[str, np.ndarray],
    z_shift0: float,
    breast_peak_l_raw: np.ndarray,
):
    b_by_name = {b["name_jp"]: b for b in pmx_bones}

    def p_s1(nm: str) -> np.ndarray:
        p = np.array(b_by_name[nm]["pos_s1"], dtype=np.float64)
        p[2] += z_shift0
        return p

    def zoey_dir(p_vb: str, c_vb: str) -> np.ndarray:
        v = zoey_world_64[c_vb][:3, 3] - zoey_world_64[p_vb][:3, 3]
        return v / max(float(np.linalg.norm(v)), 1e-12)

    pos_new: dict[str, np.ndarray] = {}

    # 1.1 骨盆严格居中于左右大腿根中点 (Pelvis_Y 已经由外部统一对齐至 Zoey -1.4421")
    p_lthigh = p_s1("左足")
    p_rthigh = p_s1("右足")
    hip_x = 0.5 * (abs(float(p_lthigh[0])) + abs(float(p_rthigh[0])))
    hip_y = 0.5 * (float(p_lthigh[1]) + float(p_rthigh[1]))
    hip_z = 0.5 * (float(p_lthigh[2]) + float(p_rthigh[2]))
    p_lthigh = np.array([+hip_x, hip_y, hip_z], dtype=np.float64)
    p_rthigh = np.array([-hip_x, hip_y, hip_z], dtype=np.float64)
    p_pelvis = np.array([0.0, hip_y, hip_z], dtype=np.float64)

    # 1.2 直立两段式脊柱：Spine==Spine1 @ 腰，Spine2==Spine4 @ 高胸（随 MODEL_SCALE_3P 等比缩放）
    z_waist = hip_z + 5.00 * cfg.MODEL_SCALE_3P
    z_chest = hip_z + 10.66 * cfg.MODEL_SCALE_3P
    p_sp0 = np.array([0.0, hip_y, z_waist], dtype=np.float64)
    p_sp1 = p_sp0.copy()
    p_sp2 = np.array([0.0, hip_y, z_chest], dtype=np.float64)
    p_sp4 = p_sp2.copy()

    pos_new["ValveBiped.Bip01_Pelvis"] = p_pelvis
    pos_new["ValveBiped.Bip01_Spine"] = p_sp0
    pos_new["ValveBiped.Bip01_Spine1"] = p_sp1
    pos_new["ValveBiped.Bip01_Spine2"] = p_sp2
    pos_new["ValveBiped.Bip01_Spine4"] = p_sp4
    pos_new["ValveBiped.Bip01_Neck1"] = p_s1("首")
    pos_new["ValveBiped.Bip01_Head1"] = p_s1("頭")
    pos_new["ValveBiped.Bip01_L_Clavicle"] = p_s1("左肩")
    pos_new["ValveBiped.Bip01_R_Clavicle"] = p_s1("右肩")
    pos_new["ValveBiped.Bip01_L_UpperArm"] = p_s1("左腕")
    pos_new["ValveBiped.Bip01_R_UpperArm"] = p_s1("右腕")
    pos_new["ValveBiped.Bip01_L_Thigh"] = p_lthigh.copy()
    pos_new["ValveBiped.Bip01_R_Thigh"] = p_rthigh.copy()

    rig_world: dict[str, np.ndarray] = {}
    skin_delta_by_pmx: dict[str, np.ndarray] = {}
    for nm, p in pos_new.items():
        rig_world[nm] = rpk.make_transform(zoey_world_64[nm][:3, :3], p)

    # 1.3 四肢 DQS 温和对齐至标准 T-Pose (0.0° 水平双臂 + 0.0° 垂直双腿 + 水平鞋底)
    limb_specs = [
        ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_L_Forearm", "ValveBiped.Bip01_L_Hand", "左腕", "左ひじ", "左手首", "L"),
        ("ValveBiped.Bip01_R_UpperArm", "ValveBiped.Bip01_R_Forearm", "ValveBiped.Bip01_R_Hand", "右腕", "右ひじ", "右手首", "R"),
        ("ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot", "左足", "左ひざ", "左足首", "L"),
        ("ValveBiped.Bip01_R_Thigh", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot", "右足", "右ひざ", "右足首", "R"),
    ]
    arm_M_mid: dict[str, np.ndarray] = {}
    for upper, mid, end, m_up, m_mid, m_end, side in limb_specs:
        p_up_o, p_mid_o, p_end_o = p_s1(m_up), p_s1(m_mid), p_s1(m_end)
        len_up = float(np.linalg.norm(p_mid_o - p_up_o))
        len_mid = float(np.linalg.norm(p_end_o - p_mid_o))

        u_old_up = (p_mid_o - p_up_o) / max(len_up, 1e-12)
        u_new_up = zoey_dir(upper, mid)
        R_up = rot_between_vectors(u_old_up, u_new_up)
        p_up_n = pos_new[upper]
        p_mid_n = p_up_n + len_up * u_new_up
        pos_new[mid] = p_mid_n
        M_up = rpk.make_transform(R_up, p_up_n - R_up @ p_up_o)
        rig_world[upper] = rpk.make_transform(zoey_world_64[upper][:3, :3], p_up_n)
        skin_delta_by_pmx[m_up] = M_up

        u_mid_after = R_up @ ((p_end_o - p_mid_o) / max(len_mid, 1e-12))
        u_new_mid = zoey_dir(mid, end)
        R_mid = rot_between_vectors(u_mid_after, u_new_mid) @ R_up
        p_end_n = p_mid_n + len_mid * u_new_mid
        pos_new[end] = p_end_n
        M_mid = rpk.make_transform(R_mid, p_mid_n - R_mid @ p_mid_o)
        rig_world[mid] = rpk.make_transform(zoey_world_64[mid][:3, :3], p_mid_n)
        skin_delta_by_pmx[m_mid] = M_mid

        jp_s = "左" if side == "L" else "右"
        if end.endswith("_Hand"):
            arm_M_mid[side] = M_mid
            # 上臂全部捩骨随 M_up
            for k in (f"{jp_s}腕捩", f"{jp_s}腕捩1", f"{jp_s}腕捩2", f"{jp_s}腕捩3"):
                skin_delta_by_pmx[k] = M_up
            # 肩头辅助骨（Front/Back/SideArm，父骨为肩）采用 50% 过渡旋转绕肩关节平滑跟随，杜绝腋下拉扯
            R_half_up = slerp_rot(np.eye(3, dtype=np.float64), R_up, 0.50)
            M_half_up = rpk.make_transform(R_half_up, p_up_n - R_half_up @ p_up_o)
            for k in (f"{jp_s}FrontArm", f"{jp_s}BackArm", f"{jp_s}SideArm"):
                skin_delta_by_pmx[k] = M_half_up
            # 肘辅助骨 & 前臂捩骨 & 全量广袖骨全部随 M_mid 刚性平滑抬至水平 0.0°
            for k in (
                f"{jp_s}BackForeArm", f"{jp_s}FrontForeArm",
                f"{jp_s}手捩", f"{jp_s}手捩1", f"{jp_s}手捩2", f"{jp_s}手捩3",
                f"{jp_s}Sleeve_00",
            ):
                skin_delta_by_pmx[k] = M_mid
            for b in pmx_bones:
                if b["name_jp"].startswith(f"{jp_s}Sleeve_"):
                    skin_delta_by_pmx[b["name_jp"]] = M_mid

            # 手掌对齐 T-Pose 水平朝向（指背朝 +Z、拇指朝 -Y 前方）
            p_midf_o = p_s1(f"{jp_s}中指１")
            p_th0_o = p_s1(f"{jp_s}親指０")
            palm_after = R_mid @ ((p_midf_o - p_end_o) / max(float(np.linalg.norm(p_midf_o - p_end_o)), 1e-12))
            u_hand_z = zoey_dir(end, f"ValveBiped.Bip01_{side}_Finger2")
            R_h1 = rot_between_vectors(palm_after, u_hand_z) @ R_mid
            th_after = R_h1 @ (p_th0_o - p_end_o)
            th_perp = th_after - np.dot(th_after, u_hand_z) * u_hand_z
            th_z = zoey_world_64[f"ValveBiped.Bip01_{side}_Finger0"][:3, 3] - zoey_world_64[end][:3, 3]
            th_z_perp = th_z - np.dot(th_z, u_hand_z) * u_hand_z
            if float(np.linalg.norm(th_perp)) > 1e-4 and float(np.linalg.norm(th_z_perp)) > 1e-4:
                R_hand = rot_between_vectors(th_perp, th_z_perp) @ R_h1
            else:
                R_hand = R_h1
            M_hand = rpk.make_transform(R_hand, p_end_n - R_hand @ p_end_o)
            rig_world[end] = rpk.make_transform(zoey_world_64[end][:3, :3], p_end_n)
            skin_delta_by_pmx[m_end] = M_hand
        else:
            skin_delta_by_pmx[f"{jp_s}足D"] = M_up
            R_half_leg = slerp_rot(np.eye(3, dtype=np.float64), R_up, 0.50)
            M_half_leg = rpk.make_transform(R_half_leg, p_up_n - R_half_leg @ p_up_o)
            for k in (f"{jp_s}FrontUpLeg", f"{jp_s}BackUpLeg", f"{jp_s}SideUpLeg"):
                skin_delta_by_pmx[k] = M_half_leg
            skin_delta_by_pmx[f"{jp_s}ひざD"] = M_mid
            for k in (f"{jp_s}FrontLeg", f"{jp_s}BackLeg"):
                skin_delta_by_pmx[k] = M_mid

            # 保持高跟鞋底绝对水平（纯平移至垂直对齐后的脚踝位置）
            R_foot = np.eye(3, dtype=np.float64)
            M_foot = rpk.make_transform(R_foot, p_end_n - R_foot @ p_end_o)
            rig_world[end] = rpk.make_transform(zoey_world_64[end][:3, :3], p_end_n)
            for k in (m_end, f"{jp_s}足首D", f"{jp_s}つま先", f"{jp_s}足先EX"):
                skin_delta_by_pmx[k] = M_foot

            toe_vb = f"ValveBiped.Bip01_{side}_Toe0"
            p_toe_o = p_s1(f"{jp_s}つま先")
            p_toe_n = xform_pt(M_foot, p_toe_o)
            pos_new[toe_vb] = p_toe_n
            rig_world[toe_vb] = rpk.make_transform(zoey_world_64[toe_vb][:3, :3], p_toe_n)

    # 1.4 五指 30 节逐节对齐 T-Pose 水平指骨
    finger_jp = [
        ("親指０", "親指１", "親指２"),
        ("人指１", "人指２", "人指３"),
        ("中指１", "中指２", "中指３"),
        ("薬指１", "薬指２", "薬指３"),
        ("小指１", "小指２", "小指３"),
    ]
    for side, jp_s in (("L", "左"), ("R", "右")):
        hand_vb = f"ValveBiped.Bip01_{side}_Hand"
        m_hand = f"{jp_s}手首"
        R_par = skin_delta_by_pmx[m_hand][:3, :3]
        p_h_o = p_s1(m_hand)
        p_h_n = pos_new[hand_vb]
        for f_idx, (j0, j1, j2) in enumerate(finger_jp):
            f0 = f"ValveBiped.Bip01_{side}_Finger{f_idx}"
            f1 = f"ValveBiped.Bip01_{side}_Finger{f_idx}1"
            f2 = f"ValveBiped.Bip01_{side}_Finger{f_idx}2"
            c0, c1, c2 = f"{jp_s}{j0}", f"{jp_s}{j1}", f"{jp_s}{j2}"
            p0_o, p1_o, p2_o = p_s1(c0), p_s1(c1), p_s1(c2)
            p0_n = p_h_n + R_par @ (p0_o - p_h_o)
            len01 = float(np.linalg.norm(p1_o - p0_o))
            len12 = float(np.linalg.norm(p2_o - p1_o))

            u0_after = R_par @ ((p1_o - p0_o) / max(len01, 1e-12))
            u0_z = zoey_dir(f0, f1)
            R_f0 = rot_between_vectors(u0_after, u0_z) @ R_par
            p1_n = p0_n + len01 * u0_z
            pos_new[f0] = p0_n
            rig_world[f0] = rpk.make_transform(zoey_world_64[f0][:3, :3], p0_n)
            skin_delta_by_pmx[c0] = rpk.make_transform(R_f0, p0_n - R_f0 @ p0_o)

            u1_after = R_f0 @ ((p2_o - p1_o) / max(len12, 1e-12))
            u1_z = zoey_dir(f1, f2)
            R_f1 = rot_between_vectors(u1_after, u1_z) @ R_f0
            p2_n = p1_n + len12 * u1_z
            pos_new[f1] = p1_n
            rig_world[f1] = rpk.make_transform(zoey_world_64[f1][:3, :3], p1_n)
            skin_delta_by_pmx[c1] = rpk.make_transform(R_f1, p1_n - R_f1 @ p1_o)

            pos_new[f2] = p2_n
            rig_world[f2] = rpk.make_transform(zoey_world_64[f2][:3, :3], p2_n)
            skin_delta_by_pmx[c2] = rpk.make_transform(R_f1, p2_n - R_f1 @ p2_o)

    # 1.5 其余 11 根武器辅助骨按 Zoey 局部关系填充
    for b in vb64:
        nm = b["name"]
        if nm in rig_world:
            continue
        par = b["parent"]
        rig_world[nm] = rig_world[par] @ b["local_mat"]
        pos_new[nm] = rig_world[nm][:3, 3].copy()

    # -----------------------------------------------------------------------
    # 1.6 构建 62 根二级骨精确世界坐标（全部 8 根裙根骨设 R'_B = R_pelvis 即局部归零 I！）
    # -----------------------------------------------------------------------
    eye3 = np.eye(3, dtype=np.float64)
    R_pelvis = rig_world["ValveBiped.Bip01_Pelvis"][:3, :3]
    sec_world: dict[str, np.ndarray] = {}

    # 1) 8 环短蓬裙 (12 骨: 8 根骨 + 4 前/侧下摆骨)
    # 原 Dress_0_0..19 共 20 列，对称采样 8 环 (0=正前, 1=左前, 2=左侧, 3=左后, 4=正后, 5=右后, 6=右侧, 7=右前)
    skirt_src_cols = [0, 2, 6, 8, 10, 12, 14, 18]
    for ci, src_c in enumerate(skirt_src_cols):
        p_r = p_s1(f"Dress_0_{src_c}")
        sec_world[f"xy0_skirt_{ci}"] = rpk.make_transform(R_pelvis.copy(), p_r)
        if ci in (0, 1, 2, 7):
            p_h = p_s1(f"Dress_4_{src_c}")
            sec_world[f"xy0_skirt_hem_{ci}"] = rpk.make_transform(eye3, p_h)

    # 2) 28.5" 标志性大狐尾 (5 骨: Tail_01, 03, 05, 08, 10)
    for idx, r in enumerate((1, 3, 5, 8, 10)):
        sec_world[f"xy0_foxtail_{idx}"] = rpk.make_transform(eye3, p_s1(f"Tail_{r:02d}"))

    # 3) 头顶狐耳 (4 骨)
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        sec_world[f"xy0_ear_{s_en}_0"] = rpk.make_transform(eye3, p_s1(f"{s_jp}Ear_01"))
        sec_world[f"xy0_ear_{s_en}_1"] = rpk.make_transform(eye3, p_s1(f"{s_jp}Ear_03"))

    # 4) 长双马尾披发 (10 骨: 5x2)
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        for idx, r in enumerate((1, 3, 5, 7, 9)):
            sec_world[f"xy0_hairtail_{s_en}_{idx}"] = rpk.make_transform(eye3, p_s1(f"{s_jp}Tail_{r:02d}"))

    # 5) 耳侧垂发 & 红绳铃铛 (4 骨: 2x2)
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        sec_world[f"xy0_sidebell_{s_en}_0"] = rpk.make_transform(eye3, p_s1(f"{s_jp}Tail_12"))
        sec_world[f"xy0_sidebell_{s_en}_1"] = rpk.make_transform(eye3, p_s1(f"{s_jp}Tail_15"))

    # 6) 前刘海 & 左右鬓角 (5 骨)
    sec_world["xy0_bang_m"] = rpk.make_transform(eye3, p_s1("M_FHairA_01"))
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        sec_world[f"xy0_bang_f_{s_en}"] = rpk.make_transform(eye3, p_s1(f"{s_jp}FHairB_01"))
        sec_world[f"xy0_bang_s_{s_en}"] = rpk.make_transform(eye3, p_s1(f"{s_jp}SHairC_01"))

    # 7) 超宽大振袖/广袖 (6 骨: 3x2, 枢轴经手臂 DQS M_mid 变换至 T-Pose 水平位!)
    for s_en, s_u, s_jp in (("l", "L", "左"), ("r", "R", "右")):
        M_slv = arm_M_mid[s_u]
        for idx, row in enumerate((1, 5, 8)):
            p_avg = np.mean([p_s1(f"{s_jp}Sleeve_{row}_{c}") for c in (3, 4, 5)], axis=0)
            sec_world[f"xy0_sleeve_{s_en}_{idx}"] = rpk.make_transform(eye3, xform_pt(M_slv, p_avg))

    # 8) 后腰 40" 超长双飘带 (8 骨: 4x2, 均匀采样 B_01, B_06, B_11, B_15)
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        for idx, r in enumerate((1, 6, 11, 15)):
            sec_world[f"xy0_waistrib_{s_en}_{idx}"] = rpk.make_transform(eye3, p_s1(f"{s_jp}WaistBow_B_{r:02d}"))

    # 9) 胸前 12" 蝴蝶结双飘带 (4 骨: 2x2, 源自 BreastBow_C_01 & C_05)
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        sec_world[f"xy0_chestrib_{s_en}_0"] = rpk.make_transform(eye3, p_s1(f"{s_jp}BreastBow_C_01"))
        sec_world[f"xy0_chestrib_{s_en}_1"] = rpk.make_transform(eye3, p_s1(f"{s_jp}BreastBow_C_05"))

    # 10) R3 双层串联 Q 弹乳摇 (4 骨: base 在左右 InnerBreast 根心，tip 在胸峰)
    p_ibl = p_s1("左InnerBreast")
    p_ibr = p_s1("右InnerBreast")
    bx0 = 0.5 * (abs(float(p_ibl[0])) + abs(float(p_ibr[0])))
    by0 = 0.5 * (float(p_ibl[1]) + float(p_ibr[1]))
    bz0 = 0.5 * (float(p_ibl[2]) + float(p_ibr[2]))
    bx1 = abs(float(breast_peak_l_raw[0]))
    by1 = float(breast_peak_l_raw[1])
    bz1 = float(breast_peak_l_raw[2]) + z_shift0
    sec_world["xy0_breast_l_base"] = rpk.make_transform(eye3, np.array([+bx0, by0, bz0], dtype=np.float64))
    sec_world["xy0_breast_l_tip"] = rpk.make_transform(eye3, np.array([+bx1, by1, bz1], dtype=np.float64))
    sec_world["xy0_breast_r_base"] = rpk.make_transform(eye3, np.array([-bx0, by0, bz0], dtype=np.float64))
    sec_world["xy0_breast_r_tip"] = rpk.make_transform(eye3, np.array([-bx1, by1, bz1], dtype=np.float64))

    assert len(sec_world) == 62, f"Expected 62 secondary bones, got {len(sec_world)}"
    rig_world.update(sec_world)
    return rig_world, skin_delta_by_pmx


# ---------------------------------------------------------------------------
# 2. 全量 906 PMX 骨 -> 128 目标骨精确权重映射器（0 遗漏硬断言）
# ---------------------------------------------------------------------------
def build_bone_weight_mapper(
    pmx_bones: list[dict],
    rig_world: dict[str, np.ndarray],
    bi_raw: np.ndarray,
    bw_raw: np.ndarray,
    kept_vis: np.ndarray,
):
    pel_xy = rig_world["ValveBiped.Bip01_Pelvis"][:2, 3]
    z_pel = float(rig_world["ValveBiped.Bip01_Pelvis"][2, 3])
    z_sp4 = float(rig_world["ValveBiped.Bip01_Spine4"][2, 3])
    # 02 标配宽幅均摊 Pelvis -> Spine4（跳过最歪骨 Spine2；腰线以下裙身锁 Pelvis）
    z_skirt_pel_lock = z_pel + 3.20  # ≈ 41.54"
    z_w_lo = z_pel + 2.20            # ≈ 40.54"
    z_w_hi = z_sp4 - 0.40            # ≈ 48.60"

    forearm_axes = {
        "L": (rig_world["ValveBiped.Bip01_L_Forearm"][:3, 3], rig_world["ValveBiped.Bip01_L_Hand"][:3, 3]),
        "R": (rig_world["ValveBiped.Bip01_R_Forearm"][:3, 3], rig_world["ValveBiped.Bip01_R_Hand"][:3, 3]),
    }
    forearm_l_set = {"左ひじ", "左手捩", "左手捩1", "左手捩2", "左手捩3", "左BackForeArm", "左FrontForeArm"}
    forearm_r_set = {"右ひじ", "右手捩", "右手捩1", "右手捩2", "右手捩3", "右BackForeArm", "右FrontForeArm"}
    torso_set = {"下半身", "上半身", "上半身1", "上半身2"}
    breast_l_set = {"左InnerBreast", "左胸", "左胸変形"}
    breast_r_set = {"右InnerBreast", "右胸", "右胸変形"}

    # 8 环短蓬裙目标方位角（0=正前 -Y，+90=左 +X）
    target_skirt_az = []
    for ci in range(8):
        pr = rig_world[f"xy0_skirt_{ci}"][:3, 3]
        az = math.degrees(math.atan2(float(pr[0] - pel_xy[0]), -float(pr[1] - pel_xy[1])))
        target_skirt_az.append((ci, az))

    def skirt_chain_weights(pmx_b: dict) -> list[tuple[int, float]]:
        p = pmx_b["pos_s1"]
        az = math.degrees(math.atan2(float(p[0] - pel_xy[0]), -float(p[1] - pel_xy[1])))
        dists = sorted((abs(((az - t_az + 180.0) % 360.0) - 180.0), c_t) for c_t, t_az in target_skirt_az)
        d0, c0 = dists[0]
        d1, c1 = dists[1]
        if d0 < 1.5:
            return [(c0, 1.0)]
        w0 = 1.0 / (d0 + 1e-4)
        w1 = 1.0 / (d1 + 1e-4)
        s = w0 + w1
        return [(c0, w0 / s), (c1, w1 / s)]

    def skirt_row_blend(c_t: int, r: int) -> list[tuple[str, float]]:
        has_hem = c_t in (0, 1, 2, 7)
        if not has_hem:
            if r == 0:
                return [("PELVIS", 0.20), ("root", 0.80)]
            return [("root", 1.0)]
        table = {
            0: [("PELVIS", 0.20), ("root", 0.80)],
            1: [("root", 1.00)],
            2: [("root", 0.90), ("hem", 0.10)],
            3: [("root", 0.72), ("hem", 0.28)],
            4: [("root", 0.45), ("hem", 0.55)],
            5: [("root", 0.22), ("hem", 0.78)],
            6: [("root", 0.08), ("hem", 0.92)],
        }
        return table.get(r, [("hem", 1.00)])

    def chain_linear_blend(prefix: str, n_segs: int, r: int, r_min: int, r_max: int) -> list[tuple[str, float]]:
        t = (r - r_min) / max(float(r_max - r_min), 1e-6) * (n_segs - 1)
        t = max(0.0, min(float(n_segs - 1), t))
        i0 = int(math.floor(t))
        i1 = min(n_segs - 1, i0 + 1)
        frac = t - i0
        if i0 == i1 or frac < 1e-4:
            return [(f"{prefix}_{i0}", 1.0)]
        return [(f"{prefix}_{i0}", 1.0 - frac), (f"{prefix}_{i1}", frac)]

    def sleeve_weights(side: str, r: int, c: int) -> list[tuple[str, float]]:
        """
        绕袖圆周 c=0..15：c=4 为垂袋正下方 (perp_z 最深)，c=12 为贴臂正上方。
        上方贴臂段 (c=10..15) 平滑紧跟 Forearm，下方垂袋 (c=0..9) 平滑过渡至 sleeve_{0,1,2}。
        """
        side_u = "L" if side == "l" else "R"
        fa_bn = f"ValveBiped.Bip01_{side_u}_Forearm"
        # 角度距离正下垂 c=4
        ang_rad = 2.0 * math.pi * ((c - 4) / 16.0)
        # cos=1 at c=4 (正下), cos=0 at c=0,8 (侧沿), cos=-1 at c=12 (贴臂上沿)
        u_bag = float(np.clip((math.cos(ang_rad) + 0.35) / 1.35, 0.0, 1.0))
        # C1 smoothstep 增强垂袋核心，贴臂上沿严格 0
        w_bag_c = u_bag * u_bag * (3.0 - 2.0 * u_bag)
        # 沿袖根到袖口 r=0..9：r=0 靠近肘根，逐渐释放物理
        u_r = float(np.clip((r - 0.2) / 2.2, 0.0, 1.0))
        w_phys = w_bag_c * u_r
        w_fa = 1.0 - w_phys
        acc = defaultdict(float)
        if w_fa > 1e-5:
            acc[fa_bn] += w_fa
        if w_phys > 1e-5:
            for bn, frac in chain_linear_blend(f"xy0_sleeve_{side}", 3, r, 1, 8):
                acc[bn] += w_phys * frac
        return sorted(acc.items(), key=lambda x: -x[1])

    static_tbl: dict[str, list[tuple[str, float]]] = {
        "首": [("ValveBiped.Bip01_Neck1", 1.0)],
        "頭": [("ValveBiped.Bip01_Head1", 1.0)],
        "BHair_ROOT": [("ValveBiped.Bip01_Head1", 1.0)],
        "左目": [("ValveBiped.Bip01_Head1", 1.0)],
        "右目": [("ValveBiped.Bip01_Head1", 1.0)],
        "左肩": [("ValveBiped.Bip01_L_Clavicle", 1.0)],
        "右肩": [("ValveBiped.Bip01_R_Clavicle", 1.0)],
        "左腕": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩1": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩2": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩3": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左FrontArm": [("ValveBiped.Bip01_L_Clavicle", 0.35), ("ValveBiped.Bip01_L_UpperArm", 0.65)],
        "左BackArm": [("ValveBiped.Bip01_L_Clavicle", 0.35), ("ValveBiped.Bip01_L_UpperArm", 0.65)],
        "左SideArm": [("ValveBiped.Bip01_L_Clavicle", 0.35), ("ValveBiped.Bip01_L_UpperArm", 0.65)],
        "右腕": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩1": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩2": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩3": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右FrontArm": [("ValveBiped.Bip01_R_Clavicle", 0.35), ("ValveBiped.Bip01_R_UpperArm", 0.65)],
        "右BackArm": [("ValveBiped.Bip01_R_Clavicle", 0.35), ("ValveBiped.Bip01_R_UpperArm", 0.65)],
        "右SideArm": [("ValveBiped.Bip01_R_Clavicle", 0.35), ("ValveBiped.Bip01_R_UpperArm", 0.65)],
        "左手首": [("ValveBiped.Bip01_L_Hand", 1.0)],
        "右手首": [("ValveBiped.Bip01_R_Hand", 1.0)],
        "左Sleeve_00": [("ValveBiped.Bip01_L_Forearm", 1.0)],
        "右Sleeve_00": [("ValveBiped.Bip01_R_Forearm", 1.0)],
        # 下肢（Remilia 双骨足 IK：脚部全归 xy0_foot_l/r，官方 Foot/Toe0 0 权重）
        "左足": [("ValveBiped.Bip01_L_Thigh", 1.0)],
        "左足D": [("ValveBiped.Bip01_L_Thigh", 1.0)],
        "左FrontUpLeg": [("ValveBiped.Bip01_Pelvis", 0.40), ("ValveBiped.Bip01_L_Thigh", 0.60)],
        "左BackUpLeg": [("ValveBiped.Bip01_Pelvis", 0.40), ("ValveBiped.Bip01_L_Thigh", 0.60)],
        "左SideUpLeg": [("ValveBiped.Bip01_Pelvis", 0.40), ("ValveBiped.Bip01_L_Thigh", 0.60)],
        "左ひざ": [("ValveBiped.Bip01_L_Calf", 1.0)],
        "左ひざD": [("ValveBiped.Bip01_L_Calf", 1.0)],
        "左FrontLeg": [("ValveBiped.Bip01_L_Thigh", 0.45), ("ValveBiped.Bip01_L_Calf", 0.55)],
        "左BackLeg": [("ValveBiped.Bip01_L_Thigh", 0.45), ("ValveBiped.Bip01_L_Calf", 0.55)],
        "左足首": [("xy0_foot_l", 1.0)],
        "左足首D": [("xy0_foot_l", 1.0)],
        "左つま先": [("xy0_foot_l", 1.0)],
        "左足先EX": [("xy0_foot_l", 1.0)],
        "右足": [("ValveBiped.Bip01_R_Thigh", 1.0)],
        "右足D": [("ValveBiped.Bip01_R_Thigh", 1.0)],
        "右FrontUpLeg": [("ValveBiped.Bip01_Pelvis", 0.40), ("ValveBiped.Bip01_R_Thigh", 0.60)],
        "右BackUpLeg": [("ValveBiped.Bip01_Pelvis", 0.40), ("ValveBiped.Bip01_R_Thigh", 0.60)],
        "右SideUpLeg": [("ValveBiped.Bip01_Pelvis", 0.40), ("ValveBiped.Bip01_R_Thigh", 0.60)],
        "右ひざ": [("ValveBiped.Bip01_R_Calf", 1.0)],
        "右ひざD": [("ValveBiped.Bip01_R_Calf", 1.0)],
        "右FrontLeg": [("ValveBiped.Bip01_R_Thigh", 0.45), ("ValveBiped.Bip01_R_Calf", 0.55)],
        "右BackLeg": [("ValveBiped.Bip01_R_Thigh", 0.45), ("ValveBiped.Bip01_R_Calf", 0.55)],
        "右足首": [("xy0_foot_r", 1.0)],
        "右足首D": [("xy0_foot_r", 1.0)],
        "右つま先": [("xy0_foot_r", 1.0)],
        "右足先EX": [("xy0_foot_r", 1.0)],
        # 刘海与鬓角
        "M_FHairA_01": [("ValveBiped.Bip01_Head1", 0.25), ("xy0_bang_m", 0.75)],
        "M_FHairA_02": [("xy0_bang_m", 1.0)],
        "右FHairA_01": [("ValveBiped.Bip01_Head1", 0.25), ("xy0_bang_m", 0.75)],
        "右FHairA_02": [("xy0_bang_m", 1.0)],
        # 蝴蝶结本体（胸前归 Spine4，后腰归 Pelvis 与飘带同父骨）
        "BreastBow_01": [("ValveBiped.Bip01_Spine4", 1.0)],
        "WaistBow_ROOT": [("ValveBiped.Bip01_Pelvis", 1.0)],
    }

    for jp_s, side, s_lo in (("左", "L", "l"), ("右", "R", "r")):
        # 30 节指骨
        for f_idx, (j0, j1, j2) in enumerate([
            ("親指０", "親指１", "親指２"),
            ("人指１", "人指２", "人指３"),
            ("中指１", "中指２", "中指３"),
            ("薬指１", "薬指２", "薬指３"),
            ("小指１", "小指２", "小指３"),
        ]):
            static_tbl[f"{jp_s}{j0}"] = [(f"ValveBiped.Bip01_{side}_Finger{f_idx}", 1.0)]
            static_tbl[f"{jp_s}{j1}"] = [(f"ValveBiped.Bip01_{side}_Finger{f_idx}1", 1.0)]
            static_tbl[f"{jp_s}{j2}"] = [(f"ValveBiped.Bip01_{side}_Finger{f_idx}2", 1.0)]
        # 刘海/鬓角
        static_tbl[f"{jp_s}FHairB_01"] = [("ValveBiped.Bip01_Head1", 0.20), (f"xy0_bang_f_{s_lo}", 0.80)]
        static_tbl[f"{jp_s}FHairB_02"] = [(f"xy0_bang_f_{s_lo}", 1.0)]
        static_tbl[f"{jp_s}FHairB_03"] = [(f"xy0_bang_f_{s_lo}", 1.0)]
        static_tbl[f"{jp_s}SHairC_01"] = [("ValveBiped.Bip01_Head1", 0.20), (f"xy0_bang_s_{s_lo}", 0.80)]
        static_tbl[f"{jp_s}SHairC_02"] = [(f"xy0_bang_s_{s_lo}", 1.0)]
        static_tbl[f"{jp_s}SHairC_03"] = [(f"xy0_bang_s_{s_lo}", 1.0)]
        # 狐耳 (01-02 -> 0, 03-04 -> 1)
        static_tbl[f"{jp_s}Ear_01"] = [("ValveBiped.Bip01_Head1", 0.25), (f"xy0_ear_{s_lo}_0", 0.75)]
        static_tbl[f"{jp_s}Ear_02"] = [(f"xy0_ear_{s_lo}_0", 0.75), (f"xy0_ear_{s_lo}_1", 0.25)]
        static_tbl[f"{jp_s}Ear_03"] = [(f"xy0_ear_{s_lo}_0", 0.25), (f"xy0_ear_{s_lo}_1", 0.75)]
        static_tbl[f"{jp_s}Ear_04"] = [(f"xy0_ear_{s_lo}_1", 1.0)]
        # 胸前蝴蝶结翼归 Spine4，后腰蝴蝶结翼归 Pelvis
        for i in (1, 2, 3):
            static_tbl[f"{jp_s}BreastBow_A_{i:02d}"] = [("ValveBiped.Bip01_Spine4", 1.0)]
        for i in (1, 2):
            static_tbl[f"{jp_s}WaistBow_A_{i:02d}"] = [("ValveBiped.Bip01_Pelvis", 1.0)]

    re_dress = re.compile(r"^Dress_(\d+)_(\d+)$")
    re_sleeve = re.compile(r"^(左|右)Sleeve_(\d+)_(\d+)$")
    re_foxtail = re.compile(r"^Tail_(\d+)$")
    re_hairtail = re.compile(r"^(左|右)Tail_(\d+)$")
    re_waistrib = re.compile(r"^(左|右)WaistBow_B_(\d+)$")
    re_chestrib_b = re.compile(r"^(左|右)BreastBow_B_(\d+)$")
    re_chestrib_c = re.compile(r"^(左|右)BreastBow_C_(\d+)$")
    re_face_bone = re.compile(r"^(?:左|右|Mid)Head")

    direct_map: dict[int, list[tuple[str, float]]] = {}
    for b in pmx_bones:
        bid = b["index"]
        bn = b["name_jp"]
        if bn in static_tbl:
            direct_map[bid] = static_tbl[bn]
            continue
        if re_face_bone.match(bn):
            direct_map[bid] = [("ValveBiped.Bip01_Head1", 1.0)]
            continue
        m = re_dress.match(bn)
        if m:
            r = int(m.group(1))
            c_ws = skirt_chain_weights(b)
            acc = defaultdict(float)
            for c_t, wc in c_ws:
                for seg, wr in skirt_row_blend(c_t, r):
                    if seg == "PELVIS":
                        acc["ValveBiped.Bip01_Pelvis"] += wc * wr
                    elif seg == "root":
                        acc[f"xy0_skirt_{c_t}"] += wc * wr
                    else:
                        acc[f"xy0_skirt_hem_{c_t}"] += wc * wr
            direct_map[bid] = sorted(acc.items(), key=lambda x: -x[1])
            continue
        m = re_sleeve.match(bn)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            direct_map[bid] = sleeve_weights(side, int(m.group(2)), int(m.group(3)))
            continue
        m = re_foxtail.match(bn)
        if m:
            r = int(m.group(1))
            # Tail_01..12 -> 5 节平滑过渡
            if r == 1:
                direct_map[bid] = [("ValveBiped.Bip01_Pelvis", 0.20), ("xy0_foxtail_0", 0.80)]
            else:
                direct_map[bid] = chain_linear_blend("xy0_foxtail", 5, r, 1, 11)
            continue
        m = re_hairtail.match(bn)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            r = int(m.group(2))
            if 1 <= r <= 10:
                if r == 1:
                    direct_map[bid] = [("ValveBiped.Bip01_Head1", 0.25), (f"xy0_hairtail_{side}_0", 0.75)]
                else:
                    direct_map[bid] = chain_linear_blend(f"xy0_hairtail_{side}", 5, r, 1, 9)
            elif 12 <= r <= 17:
                if r == 12:
                    direct_map[bid] = [("ValveBiped.Bip01_Head1", 0.25), (f"xy0_sidebell_{side}_0", 0.75)]
                else:
                    direct_map[bid] = chain_linear_blend(f"xy0_sidebell_{side}", 2, r, 12, 16)
            continue
        m = re_waistrib.match(bn)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            r = int(m.group(2))
            if r == 1:
                direct_map[bid] = [("ValveBiped.Bip01_Pelvis", 0.20), (f"xy0_waistrib_{side}_0", 0.80)]
            else:
                direct_map[bid] = chain_linear_blend(f"xy0_waistrib_{side}", 4, r, 1, 16)
            continue
        m = re_chestrib_b.match(bn)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            r = int(m.group(2))
            # B_01..04 短流苏丝带：B_01/02 -> 0, B_03/04 -> 0/1 柔混
            direct_map[bid] = chain_linear_blend(f"xy0_chestrib_{side}", 2, r, 1, 5)
            continue
        m = re_chestrib_c.match(bn)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            r = int(m.group(2))
            if r == 1:
                direct_map[bid] = [("ValveBiped.Bip01_Spine4", 0.25), (f"xy0_chestrib_{side}_0", 0.75)]
            else:
                direct_map[bid] = chain_linear_blend(f"xy0_chestrib_{side}", 2, r, 1, 6)
            continue

    # 校验全部可见非零权重 PMX 骨 100% 映射（0 遗漏硬断言）
    special_sets = torso_set | forearm_l_set | forearm_r_set | breast_l_set | breast_r_set
    unmapped = set()
    for vi in kept_vis:
        for k in range(4):
            b_id = int(bi_raw[vi, k])
            w = float(bw_raw[vi, k])
            if b_id >= 0 and w > 1e-6:
                bn = pmx_bones[b_id]["name_jp"]
                if b_id not in direct_map and bn not in special_sets:
                    unmapped.add((b_id, bn))
    assert not unmapped, f"Unmapped weighted PMX bones found: {sorted(unmapped)}"
    print(f"  [Bone Coverage] 100% explicit mapping verified for all visible weighted PMX bones (0 fallbacks)!")

    # R3 乳摇左右轴（base -> tip）
    breast_axes = {
        "l": (rig_world["xy0_breast_l_base"][:3, 3], rig_world["xy0_breast_l_tip"][:3, 3]),
        "r": (rig_world["xy0_breast_r_base"][:3, 3], rig_world["xy0_breast_r_tip"][:3, 3]),
    }

    def map_vertex_weights(
        v_pos: np.ndarray,
        b_arr: np.ndarray,
        w_arr: np.ndarray,
        is_skirt_mat: bool = False,
        is_waist_or_dress: bool = False,
    ) -> list[tuple[str, float]]:
        agg = defaultdict(float)
        torso_tot = 0.0
        fa_l_tot = 0.0
        fa_r_tot = 0.0
        br_l_tot = 0.0
        br_r_tot = 0.0

        for k in range(4):
            b_id = int(b_arr[k])
            w = float(w_arr[k])
            if b_id < 0 or w <= 1e-6:
                continue
            bn = pmx_bones[b_id]["name_jp"]
            if bn in torso_set:
                torso_tot += w
            elif bn in forearm_l_set:
                fa_l_tot += w
            elif bn in forearm_r_set:
                fa_r_tot += w
            elif bn in breast_l_set:
                br_l_tot += w
            elif bn in breast_r_set:
                br_r_tot += w
            else:
                for tgt, tw in direct_map.get(b_id, ()):
                    agg[tgt] += w * tw

        # 纯净 64 骨（0 前臂 VRD）：前臂扭转骨按沿 Forearm -> Hand 比例平滑归并至 Forearm / Hand
        for side, ftot in (("L", fa_l_tot), ("R", fa_r_tot)):
            if ftot > 1e-6:
                p0, p1 = forearm_axes[side]
                dv = p1 - p0
                t = float(np.clip(np.dot(v_pos - p0, dv) / max(float(np.dot(dv, dv)), 1e-6), 0.0, 1.0))
                # 肘到 82% 归 Forearm，82%..100% 平滑过渡进 Hand
                if t <= 0.82:
                    agg[f"ValveBiped.Bip01_{side}_Forearm"] += ftot
                else:
                    a = (t - 0.82) / 0.18 * 0.35
                    agg[f"ValveBiped.Bip01_{side}_Forearm"] += ftot * (1.0 - a)
                    agg[f"ValveBiped.Bip01_{side}_Hand"] += ftot * a

        # R3 双层串联乳摇 3D 连续权重场（平滑避开下方红腰封与裙顶）
        for s_lo, btot in (("l", br_l_tot), ("r", br_r_tot)):
            if btot > 1e-6:
                # 保护下方红腰封/裙顶不被胸物理拉扯
                if is_waist_or_dress or float(v_pos[2]) < 46.20:
                    torso_tot += btot
                else:
                    p_base, p_tip = breast_axes[s_lo]
                    dv = p_tip - p_base
                    u = float(np.clip(np.dot(v_pos - p_base, dv) / max(float(np.dot(dv, dv)), 1e-6), 0.0, 1.0))
                    # u <= 0.32 -> 100% base; 0.32..0.82 -> smoothstep to tip; >= 0.82 -> 15% base + 85% tip
                    t_b = float(np.clip((u - 0.32) / 0.50, 0.0, 1.0))
                    w_tip_frac = 0.85 * (t_b * t_b * (3.0 - 2.0 * t_b))
                    agg[f"xy0_breast_{s_lo}_base"] += btot * (1.0 - w_tip_frac)
                    if w_tip_frac > 1e-5:
                        agg[f"xy0_breast_{s_lo}_tip"] += btot * w_tip_frac

        # 02 标配：跳过 Spine/Spine1/Spine2，采用宽幅 C1 smoothstep Pelvis -> Spine4 均摊
        if torso_tot > 1e-6:
            z = float(v_pos[2])
            if is_skirt_mat and z < z_skirt_pel_lock:
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot
            elif z <= z_w_lo:
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot
            elif z >= z_w_hi:
                agg["ValveBiped.Bip01_Spine4"] += torso_tot
            else:
                t = (z - z_w_lo) / max(z_w_hi - z_w_lo, 1e-4)
                a = t * t * (3.0 - 2.0 * t)
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot * (1.0 - a)
                agg["ValveBiped.Bip01_Spine4"] += torso_tot * a

        items = sorted(((b, w) for b, w in agg.items() if w > 1e-6), key=lambda x: (-x[1], x[0]))[:3]
        tot = sum(w for _, w in items)
        if tot <= 1e-6:
            return [("ValveBiped.Bip01_Pelvis", 1.0)]
        return [(b, w / tot) for b, w in items]

    return map_vertex_weights


# ---------------------------------------------------------------------------
# 3. SMD / VTA / DefineBones / 本地防呆清理 / QC 写出工具
# ---------------------------------------------------------------------------
def write_mesh_smd(
    path: Path,
    nodes: list[tuple[int, str, int]],
    world: dict[str, np.ndarray],
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    links: list[list[tuple[str, float]]],
    tris: list[tuple[str, tuple[int, int, int]]],
) -> None:
    nm2id = {n: i for i, n, _ in nodes}
    out = rpk.format_skeleton_smd_lines(nodes, world)
    out.append("triangles")
    for mat_name, (a, b, c) in tris:
        out.append(mat_name)
        for vi in (a, b, c):
            p, n, u, lks = pos[vi], nrm[vi], uv[vi], links[vi]
            p_bid = nm2id[lks[0][0]]
            lk_s = " ".join(f"{nm2id[bn]} {w:.6f}" for bn, w in lks)
            out.append(
                f"  {p_bid} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{n[0]:.6f} {n[1]:.6f} {n[2]:.6f} {u[0]:.6f} {u[1]:.6f} {len(lks)} {lk_s}"
            )
    out.append("end")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_vta(
    path: Path,
    nodes: list[tuple[int, str, int]],
    world: dict[str, np.ndarray],
    frames: list[tuple[int, str, np.ndarray, np.ndarray]],
) -> None:
    out = rpk.format_skeleton_smd_lines(nodes, world)
    assert out[-1] == "end"
    out.pop()
    for fidx, _, _, _ in frames:
        if fidx > 0:
            out.append(f"time {fidx}")
    out.append("end")
    out.append("vertexanimation")
    f0_pos, f0_nrm = frames[0][2], frames[0][3]
    out.append("time 0")
    for i in range(len(f0_pos)):
        p, n = f0_pos[i], f0_nrm[i]
        out.append(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    for fidx, _, fpos, fnrm in frames[1:]:
        out.append(f"time {fidx}")
        disp = np.linalg.norm(fpos - f0_pos, axis=1)
        for i in np.flatnonzero(disp > 1e-6):
            p, n = fpos[i], fnrm[i]
            out.append(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    out.append("end")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_definebones_qci(path: Path, nodes: list[tuple[int, str, int]], world: dict[str, np.ndarray]) -> None:
    id2nm = {i: n for i, n, _ in nodes}
    lines = ["// Tushan Xiaoyu (Orig) Zoey 128-bone hierarchy (64 Core VB + 2 Foot IK + 62 Secondary)"]
    for _, nm, par in nodes:
        pnm = id2nm[par] if par >= 0 else ""
        M = world[nm] if par < 0 else (np.linalg.inv(world[pnm]) @ world[nm])
        rx, ry, rz = rpk.mat_to_euler_xyz(M[:3, :3])
        tx, ty, tz = M[:3, 3]
        lines.append(
            f'$definebone "{nm}" "{pnm}" {tx:.6f} {ty:.6f} {tz:.6f} '
            f'{math.degrees(ry):.6f} {math.degrees(rz):.6f} {math.degrees(rx):.6f} '
            f'0 0 0 0 0 0'
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def clean_local_bonemerge_64(dst_path: Path) -> None:
    """从 dev/shared/qc_templates/bonemerge.qci 拷贝到本地并删除 4 条前臂 VRD 骨。"""
    raw_lines = (cfg.DEV_SHARED_QC_TEMPLATES / "bonemerge.qci").read_text(encoding="utf-8").splitlines()
    kept = []
    removed = 0
    for ln in raw_lines:
        if any(f'"{bn}"' in ln for bn in cfg.DROP_4_FOREARM_VRD_BONES):
            removed += 1
            continue
        kept.append(ln)
    assert removed == 4, f"Expected to remove 4 Ulna/Wrist lines from bonemerge.qci, removed {removed}"
    dst_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print(f"  [64-Bone Guard 1] Cleaned local {dst_path.name}: removed {removed} Ulna/Wrist lines ({len(kept)} kept).")


def adapt_physics_64(dst_phys: Path, rig_world: dict[str, np.ndarray]) -> None:
    """先调用公共库 rig_pose_kit.adapt_physics_smd() 刚体变换碰撞体，再剔除 4 根零碰撞 Ulna/Wrist 骨节点。"""
    info = rpk.adapt_physics_smd(dst_phys, rig_world, drop_6_attachments=True, drop_unused_helpers=True)
    lines = dst_phys.read_text(encoding="utf-8").splitlines()
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    old_nodes = []
    for ln in lines[n0:n1]:
        s = ln.strip()
        if not s:
            continue
        p = s.split('"')
        old_nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    old_to_new: dict[int, int] = {}
    kept_nodes = []
    for oid, nm, par in old_nodes:
        if nm in cfg.DROP_4_FOREARM_VRD_BONES:
            continue
        nid = len(kept_nodes)
        old_to_new[oid] = nid
        kept_nodes.append((nid, nm, old_to_new[par] if par >= 0 else -1))
    assert len(kept_nodes) == 64, f"Expected 64 bones in physics.smd, got {len(kept_nodes)}"

    out = ["version 1", "nodes"]
    for nid, nm, npar in kept_nodes:
        out.append(f'{nid} "{nm}" {npar}')
    out.append("end")
    sk0 = lines.index("skeleton", n1)
    t1 = lines.index("end", sk0)
    out.append("skeleton")
    for ln in lines[sk0 + 1 : t1]:
        s = ln.strip()
        if s.startswith("time "):
            out.append(s)
            continue
        ps = s.split()
        if len(ps) >= 7:
            oid = int(ps[0])
            if oid in old_to_new:
                out.append(f"{old_to_new[oid]} " + " ".join(ps[1:]))
    out.append("end")
    tri0 = lines.index("triangles", t1)
    out.append("triangles")
    for ln in lines[tri0 + 1 :]:
        ps = ln.strip().split()
        if len(ps) >= 9 and ps[0].lstrip("-").isdigit():
            oid = int(ps[0])
            assert oid in old_to_new, f"Physics triangle unexpectedly bound to dropped bone id={oid}!"
            out.append(f"{old_to_new[oid]} " + " ".join(ps[1:]))
        else:
            out.append(ln)
    dst_phys.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"  [64-Bone Guard 2] Adapted {dst_phys.name}: 64 bones, {info['transformed_verts']} transformed phys verts.")


def filter_and_normalize_anim_smds(
    valid_bone_names: set[str],
    ref_world: dict[str, np.ndarray],
    nodes_128: list[tuple[int, str, int]],
) -> None:
    """重新从只读 dev/shared/sequences/ 同步并清洗本地 anims/ 与 teenangst_light_anims/（保证幂等），归一化 _light idle。"""
    for dirname in ("anims", "teenangst_light_anims"):
        src_d = cfg.DEV_SHARED_SEQUENCES / dirname
        dst_d = cfg.SHARED_DIR / dirname
        if dst_d.exists():
            shutil.rmtree(dst_d)
        shutil.copytree(src_d, dst_d)

    id2nm = {i: n for i, n, _ in nodes_128}
    ref_local_pos: dict[str, np.ndarray] = {}
    for _, nm, par in nodes_128:
        if par >= 0:
            M = np.linalg.inv(ref_world[id2nm[par]]) @ ref_world[nm]
            ref_local_pos[nm] = M[:3, 3]

    def process_smd(smd_p: Path, normalize_lengths: bool = False) -> None:
        lines = smd_p.read_text(encoding="utf-8").splitlines()
        n0 = lines.index("nodes") + 1
        n1 = lines.index("end", n0)
        old_nodes = []
        for ln in lines[n0:n1]:
            s = ln.strip()
            if not s:
                continue
            p = s.split('"')
            old_nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
        kept = []
        old_to_new: dict[int, int] = {}
        new_id_to_name: dict[int, str] = {}
        new_id_to_par: dict[int, int] = {}
        for oid, nm, par in old_nodes:
            if nm in valid_bone_names and (par < 0 or par in old_to_new):
                nid = len(kept)
                old_to_new[oid] = nid
                npar = old_to_new[par] if par >= 0 else -1
                kept.append((nid, nm, npar))
                new_id_to_name[nid] = nm
                new_id_to_par[nid] = npar

        out = ["version 1", "nodes"]
        for nid, nm, npar in kept:
            out.append(f'  {nid} "{nm}" {npar}')
        out.append("end")
        sk0 = lines.index("skeleton", n1)
        out.append("skeleton")
        for ln in lines[sk0 + 1 :]:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("time ") or s == "end":
                out.append(f"  {s}" if s.startswith("time ") else "end")
                if s == "end":
                    break
                continue
            ps = s.split()
            if len(ps) >= 7:
                oid = int(ps[0])
                if oid not in old_to_new:
                    continue
                nid = old_to_new[oid]
                tx, ty, tz = float(ps[1]), float(ps[2]), float(ps[3])
                if normalize_lengths and new_id_to_par[nid] >= 0:
                    nm = new_id_to_name[nid]
                    if nm in ref_local_pos:
                        rp = ref_local_pos[nm]
                        tx, ty, tz = float(rp[0]), float(rp[1]), float(rp[2])
                out.append(f"    {nid} {tx:.6f} {ty:.6f} {tz:.6f} {ps[4]} {ps[5]} {ps[6]}")
        smd_p.write_text("\n".join(out) + "\n", encoding="utf-8")

    n_a = 0
    for smd_p in sorted(cfg.ANIMS_DIR.glob("*.smd")):
        process_smd(smd_p, normalize_lengths=False)
        n_a += 1
    n_l = 0
    for smd_p in sorted(cfg.LIGHT_ANIMS_DIR.glob("*.smd")):
        process_smd(smd_p, normalize_lengths=(smd_p.name == "dlc1_intro_zoey_idle.smd"))
        n_l += 1
    print(f"  [64-Bone Guard 3] Filtered {n_a} anims + {n_l} _light anims to strict 128-bone subset (normalized _light idle).")


def write_3p_qc(path: Path, stage: str, eye_z: float, is_light: bool = False) -> None:
    assert stage in ("base", "vrd", "remake")
    mdl_name = "survivors/survivor_teenangst_light.mdl" if is_light else "survivors/survivor_teenangst.mdl"
    lines = [
        f'$modelname "{mdl_name}"',
        "",
        "$DiscardVertexAnimationNormals",
        "",
        '$model "face" "../shared/bp_face.smd" {',
        '    mouth 0 "mouth" "ValveBiped.Bip01_Head1" 0 1 0',
        '    flexfile "../shared/bp_face.vta"',
        "    {",
        "        defaultflex frame 0",
        '        flex "upper_left_lowerer" frame 1',
        '        flex "upper_right_lowerer" frame 2',
        '        flex "mouth_open" frame 3',
        '        flex "mouth_wide" frame 4',
        '        flex "mouth_round" frame 5',
        '        flex "mouth_closed" frame 6',
        '        flex "smile" frame 7',
        '        flex "frown" frame 8',
        '        flex "eyes_up" frame 9',
        '        flex "eyes_down" frame 10',
        '        flex "brow_up_l" frame 11',
        '        flex "brow_up_r" frame 12',
        '        flex "brow_down_l" frame 13',
        '        flex "brow_down_r" frame 14',
        '        flex "concern" frame 15',
        '        flex "wide_eyes" frame 16',
        '        flex "lip_tight" frame 17',
        '        flex "phoneme_oo" frame 18',
        '        flex "phoneme_ee" frame 19',
        '        flex "mouth_sad" frame 20',
        '        flex "eyes_left" frame 21',
        '        flex "eyes_right" frame 22',
        "    }",
        "",
        '    flexcontroller eyelid range 0 1 "right_lid_raiser"',
        '    flexcontroller eyelid range 0 1 "left_lid_raiser"',
        '    flexcontroller eyelid range 0 1 "right_lid_tightener"',
        '    flexcontroller eyelid range 0 1 "left_lid_tightener"',
        '    flexcontroller eyelid range 0 1 "right_lid_droop"',
        '    flexcontroller eyelid range 0 1 "left_lid_droop"',
        '    flexcontroller eyelid range 0 1 "right_lid_closer"',
        '    flexcontroller eyelid range 0 1 "left_lid_closer"',
        '    flexcontroller eyelid range 0 1 "half_closed"',
        '    flexcontroller eyelid range 0 1 "blink"',
        '    flexcontroller eyelid range 0 1 "right_lid_squinter"',
        '    flexcontroller eyelid range 0 1 "left_lid_squinter"',
        '    flexcontroller brow range 0 1 "right_inner_raiser"',
        '    flexcontroller brow range 0 1 "left_inner_raiser"',
        '    flexcontroller brow range 0 1 "right_outer_raiser"',
        '    flexcontroller brow range 0 1 "left_outer_raiser"',
        '    flexcontroller brow range 0 1 "right_lowerer"',
        '    flexcontroller brow range 0 1 "left_lowerer"',
        '    flexcontroller nose range 0 1 "right_cheek_raiser"',
        '    flexcontroller nose range 0 1 "left_cheek_raiser"',
        '    flexcontroller nose range 0 1 "right_wrinkler"',
        '    flexcontroller nose range 0 1 "left_wrinkler"',
        '    flexcontroller nose range 0 1 "dilator"',
        '    flexcontroller mouth range 0 1 "right_upper_raiser"',
        '    flexcontroller mouth range 0 1 "left_upper_raiser"',
        '    flexcontroller mouth range 0 1 "right_corner_puller"',
        '    flexcontroller mouth range 0 1 "left_corner_puller"',
        '    flexcontroller mouth range 0 1 "right_corner_depressor"',
        '    flexcontroller mouth range 0 1 "left_corner_depressor"',
        '    flexcontroller mouth range 0 1 "chin_raiser"',
        '    flexcontroller phoneme range 0 1 "right_part"',
        '    flexcontroller phoneme range 0 1 "left_part"',
        '    flexcontroller phoneme range 0 1 "right_puckerer"',
        '    flexcontroller phoneme range 0 1 "left_puckerer"',
        '    flexcontroller phoneme range 0 2 "right_funneler"',
        '    flexcontroller phoneme range 0 2 "left_funneler"',
        '    flexcontroller phoneme range 0 1 "right_stretcher"',
        '    flexcontroller phoneme range 0 1 "left_stretcher"',
        '    flexcontroller phoneme range 0 1 "bite"',
        '    flexcontroller phoneme range 0 1 "presser"',
        '    flexcontroller phoneme range 0 1 "tightener"',
        '    flexcontroller phoneme range 0 1 "jaw_clencher"',
        '    flexcontroller phoneme range 0 2 "jaw_drop"',
        '    flexcontroller phoneme range 0 1 "right_mouth_drop"',
        '    flexcontroller phoneme range 0 1 "left_mouth_drop"',
        '    flexcontroller mouth range 0 1 "right_cheek_puffer"',
        '    flexcontroller mouth range 0 1 "left_cheek_puffer"',
        '    flexcontroller mouth range -1 1 "mouth_sideways"',
        '    flexcontroller mouth range -1 1 "jaw_sideways"',
        '    flexcontroller mouth range 0 1 "lower_lip"',
        '    flexcontroller eyes range -30 30 "eyes_updown"',
        '    flexcontroller eyes range -30 30 "eyes_rightleft"',
        '    flexcontroller manual range 0 1 "wink_left"',
        '    flexcontroller manual range 0 1 "wink_right"',
        '    flexcontroller manual range 0 1 "mouth_widen"',
        '    flexcontroller manual range 0 1 "lip_pucker"',
        '    flexcontroller manual range 0 1 "mouth_closed"',
        '    flexcontroller manual range 0 1 "smile"',
        '    flexcontroller manual range 0 1 "frown"',
        "",
        "    localvar lip_suppress",
        "    localvar raw_open",
        "    localvar raw_round",
        "    localvar raw_oo",
        "    localvar raw_ee",
        "    localvar raw_wide",
        "    localvar mouth_sum",
        "    localvar mouth_scale",
        "    %lip_suppress = max(0,1-min(1,presser*0.90+bite*0.65))",
        "    %raw_open = min(1,max(jaw_drop*1.05,(left_mouth_drop+right_mouth_drop)*0.22+lower_lip*0.20))*%lip_suppress",
        "    %raw_round = min(1,max(lip_pucker,(left_funneler+right_funneler)*0.34))*%lip_suppress",
        "    %raw_oo = min(1,(left_puckerer+right_puckerer)*0.48)*%lip_suppress",
        "    %raw_ee = min(1,(left_part+right_part)*0.32+(left_upper_raiser+right_upper_raiser)*0.15)*max(0,1-min(1,jaw_drop*0.65))*%lip_suppress",
        "    %raw_wide = min(1,max(mouth_widen,(left_stretcher+right_stretcher)*0.45))*max(0,1-min(1,jaw_drop*0.40))*%lip_suppress",
        "    %mouth_sum = max(0.001,%raw_open+%raw_round*0.85+%raw_oo*0.45+%raw_ee*0.60+%raw_wide*0.35)",
        "    %mouth_scale = min(1,1.05/%mouth_sum)",
        "    %upper_left_lowerer = min(1,max(wink_left,left_lid_closer+blink*(1-left_lid_closer))+0.30*half_closed)",
        "    %upper_right_lowerer = min(1,max(wink_right,right_lid_closer+blink*(1-right_lid_closer))+0.30*half_closed)",
        "    %mouth_open = %raw_open*%mouth_scale",
        "    %mouth_wide = %raw_wide*%mouth_scale",
        "    %mouth_round = %raw_round*%mouth_scale",
        "    %mouth_closed = min(1,max(mouth_closed,max(min(1,presser)*0.85,jaw_clencher*0.65)))",
        "    %smile = min(1,max(smile,(left_corner_puller+right_corner_puller)*0.42))",
        "    %frown = frown",
        "    %eyes_up = max(0,-eyes_updown/30)",
        "    %eyes_down = max(0,eyes_updown/30)",
        "    %brow_up_l = max(left_inner_raiser,left_outer_raiser*0.75)",
        "    %brow_up_r = max(right_inner_raiser,right_outer_raiser*0.75)",
        "    %brow_down_l = left_lowerer*0.78",
        "    %brow_down_r = right_lowerer*0.78",
        "    %concern = min(left_inner_raiser,right_inner_raiser)*min(left_lowerer,right_lowerer)*0.8",
        "    %wide_eyes = (left_lid_raiser+right_lid_raiser)*0.26*(1-blink)",
        "    %lip_tight = min(1,max(tightener,bite*0.6)*0.55)",
        "    %phoneme_oo = %raw_oo*%mouth_scale",
        "    %phoneme_ee = %raw_ee*%mouth_scale",
        "    %mouth_sad = min(1,(left_corner_depressor+right_corner_depressor)*0.48)",
        "    %eyes_left = max(0,eyes_rightleft/30)",
        "    %eyes_right = max(0,-eyes_rightleft/30)",
        "    %mouth = min(1,%mouth_open+%mouth_round*0.75+%phoneme_ee*0.55+%phoneme_oo*0.45+%mouth_wide*0.30)",
        "}",
        "",
    ]
    for bp_name, bp_file in cfg.BODYPART_FILES[1:]:
        lines.append(f'$body "{bp_name}" "../shared/{bp_file}"')
    lines.extend([
        "",
        '$surfaceprop "flesh"',
        '$contents "solid"',
        "$illumposition 0 -0.861 32.0",
        f"$eyeposition 0 0 {eye_z:.2f}",
        "$maxeyedeflection 30",
        "$forcephonemecrossfade",
        "$ambientboost",
        "$mostlyopaque",
        "",
        f'$cdmaterials "{cfg.CDMATERIALS_3P[0]}"',
        "",
        '$include "../shared/attachment.qci"',
        '$include "../shared/hbox.qci"',
        '$include "../shared/bonemerge.qci"',
        '$include "../shared/DefineBones.qci"',
    ])
    if stage in ("vrd", "remake"):
        lines.extend(["", '$proceduralbones "../shared/xy0_correctives.vrd"'])
    if stage == "remake":
        lines.extend(["", '$include "../shared/jigglebone.qci"'])
    lines.extend([
        "",
        '$include "../shared/poseparameter.qci"',
        '$include "../shared/ikchain.qci"',
        '$include "../shared/ikautoplaylock.qci"',
        "",
        '$include "animation_teenangst_light.qci"' if is_light else '$include "animation_zoey.qci"',
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. 精确检测 Mat[30] 连通块级透明拆分（纯不透明 536 vs 真半透明 912）
# ---------------------------------------------------------------------------
def classify_mat30_translucent_tris(pos_raw: np.ndarray, tris_raw: np.ndarray, tmi_raw: np.ndarray, uv_gl: np.ndarray) -> np.ndarray:
    """按 3D 焊接连通块判断 Mat[30] (Prop_Belt) 哪些块含真半透明，返回全网格长度布尔掩码。"""
    is_m30_trans = np.zeros(len(tris_raw), dtype=bool)
    f30 = np.flatnonzero(tmi_raw == cfg.MAT30_INDEX)
    t30 = tris_raw[f30]
    im30 = np.array(Image.open(cfg.ORIG_TEX_DIR / "textures" / "clothtrans_006_d.png").convert("RGBA"))
    H, W = im30.shape[:2]

    key_map: dict[tuple[float, float, float], int] = {}
    v_weld: dict[int, int] = {}
    for vi in np.unique(t30):
        k = (round(float(pos_raw[vi, 0]), 4), round(float(pos_raw[vi, 1]), 4), round(float(pos_raw[vi, 2]), 4))
        if k not in key_map:
            key_map[k] = len(key_map)
        v_weld[int(vi)] = key_map[k]

    adj: dict[int, list[int]] = defaultdict(list)
    for li, (a, b, c) in enumerate(t30):
        adj[v_weld[int(a)]].append(li)
        adj[v_weld[int(b)]].append(li)
        adj[v_weld[int(c)]].append(li)

    vis = np.zeros(len(f30), dtype=bool)
    n_op, n_tr = 0, 0
    for i in range(len(f30)):
        if vis[i]:
            continue
        q = [i]
        vis[i] = True
        comp = []
        while q:
            cur = q.pop()
            comp.append(cur)
            for v in t30[cur]:
                for nb in adj[v_weld[int(v)]]:
                    if not vis[nb]:
                        vis[nb] = True
                        q.append(nb)
        comp_arr = np.array(comp, dtype=np.int32)
        uv_t = uv_gl[t30[comp_arr]]
        pts = np.concatenate([uv_t, uv_t.mean(axis=1, keepdims=True)], axis=1)
        ix = np.clip((np.mod(pts[..., 0], 1.0) * (W - 1) + 0.5).astype(int), 0, W - 1)
        iy = np.clip((np.mod(1.0 - pts[..., 1], 1.0) * (H - 1) + 0.5).astype(int), 0, H - 1)
        aa = im30[iy, ix, 3]
        if int(aa.min()) < 250:
            is_m30_trans[f30[comp_arr]] = True
            n_tr += len(comp_arr)
        else:
            n_op += len(comp_arr)
    print(f"  [Mat[30] Connected-Component Split] opaque={n_op} tris (BP3), translucent={n_tr} tris (BP4)")
    assert n_op + n_tr == len(f30) and n_op > 0 and n_tr > 0
    return is_m30_trans


# ---------------------------------------------------------------------------
# 5. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== [P1 Build 3P] Loading P0 PMX Cache & Pure 64-Bone Zoey T-Pose Base ===")
    meta = json.loads((cfg.ORIG_SRC_DIR / "orig_xiaoyu_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "orig_xiaoyu_data.npz")

    pos_raw = npz["pos_s1"].astype(np.float64)
    nrm_raw = npz["nrm_s1"].astype(np.float64)
    uv_raw = npz["uv_gl"].astype(np.float64)
    bi_raw = npz["bi"].astype(np.int32)
    bw_raw = npz["bw"].astype(np.float64)
    tris_raw = npz["tris"].astype(np.int32)
    tmi_raw = npz["tri_mat_idx"].astype(np.int32)
    morph_offsets = npz["morph_offsets"].astype(np.int32)
    morph_vids = npz["morph_vids"].astype(np.int32)
    morph_deltas_s1 = npz["morph_deltas_s1"].astype(np.float64)

    pmx_bones = meta["bones"]
    pmx_morphs = meta["morphs"]
    n_v = len(pos_raw)

    # 加载纯净 68 骨官模基线 -> 构建 T-Pose (clavicle_drop_deg=23.0) -> 剔除 4 根前臂 VRD 得纯净 64 骨
    zoey_bones_off68, zoey_world_off68 = rpk.load_zoey_ref_smd(
        cfg.ZOEY_OFFICIAL_68_REF_SMD, drop_6_attachments=True, valvebiped_only=True
    )
    ref_bones_68, ref_world_68 = rpk.build_ref_pose(
        zoey_bones_off68,
        pose_mode=cfg.POSE_MODE,
        arm_drop_deg=cfg.ARM_DROP_DEG,
        clavicle_drop_deg=cfg.CLAVICLE_DROP_DEG,
    )
    vb64 = [b for b in ref_bones_68 if b["name"] not in cfg.DROP_4_FOREARM_VRD_BONES]
    zoey_world_64 = {k: v for k, v in ref_world_68.items() if k not in cfg.DROP_4_FOREARM_VRD_BONES}
    assert len(vb64) == cfg.EXPECTED_CORE_VALVEBIPED_BONES
    print(
        f"  [Pose Mode] pose_mode={cfg.POSE_MODE}, arm_drop_deg={cfg.ARM_DROP_DEG:.1f}°, "
        f"clavicle_drop_deg={cfg.CLAVICLE_DROP_DEG:.1f}°, core_bones={len(vb64)} (dropped 4 forearm VRD)"
    )

    # 02 标配：整模 Pelvis_Y 严格对齐 Zoey 官模 (-1.4421")
    b_init = {b["name_jp"]: b for b in pmx_bones}
    raw_pelvis_y = 0.5 * (float(b_init["左足"]["pos_s1"][1]) + float(b_init["右足"]["pos_s1"][1]))
    y_shift0 = float(zoey_world_64["ValveBiped.Bip01_Pelvis"][1, 3]) - raw_pelvis_y
    for b in pmx_bones:
        b["pos_s1"] = [float(b["pos_s1"][0]), float(b["pos_s1"][1]) + y_shift0, float(b["pos_s1"][2])]

    kept_tri_mask = ~np.isin(tmi_raw, sorted(cfg.DROP_PMX_MATS))
    kept_vis = np.unique(tris_raw[kept_tri_mask])
    shoe_vis = np.unique(tris_raw[tmi_raw == 29])  # Prop_Shoe
    z_shift0 = cfg.SHOES_TARGET_Z_MIN - float(pos_raw[shoe_vis, 2].min())

    pos_g = pos_raw.copy()
    pos_g[:, 1] += y_shift0
    pos_g[:, 2] += z_shift0
    print(
        f"  [02 Global Align] y_shift0={y_shift0:+.4f}\" (Pelvis_Y -> {zoey_world_64['ValveBiped.Bip01_Pelvis'][1,3]:+.4f}\"), "
        f"z_shift0={z_shift0:+.4f}\""
    )

    # 实测胸峰坐标（按 MODEL_SCALE_3P 等比缩放并含 y_shift0）
    breast_peak_l_raw = np.array(
        [2.0700 * cfg.MODEL_SCALE_3P, -6.0000 * cfg.MODEL_SCALE_3P + y_shift0, 48.8700 * cfg.MODEL_SCALE_3P],
        dtype=np.float64,
    )
    rig_world, skin_delta_by_pmx = build_orig_xiaoyu_rig(
        pmx_bones, vb64, zoey_world_64, z_shift0, breast_peak_l_raw
    )

    # DQS 四肢温和抬臂 35.45° -> 0.0° + 双腿垂直对齐（全覆盖臂辅助骨/广袖/臂饰）
    print(f"=== [P1 Build 3P] Applying Dual-Quaternion Skinning (DQS) {cfg.POSE_MODE} Alignment ===")
    pmx_dq: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    eye_qr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eye_qd = np.zeros(4, dtype=np.float64)
    for b in pmx_bones:
        bn = b["name_jp"]
        if bn in skin_delta_by_pmx:
            pmx_dq[b["index"]] = rigid_mat_to_dq(skin_delta_by_pmx[bn])

    pos_dqs = pos_g.copy()
    nrm_dqs = nrm_raw.copy()
    dqs_moved = 0
    for vi in kept_vis:
        vi = int(vi)
        has_dq = False
        for k in range(4):
            b_id = int(bi_raw[vi, k])
            if b_id in pmx_dq and bw_raw[vi, k] > 1e-6:
                has_dq = True
                break
        if not has_dq:
            continue
        qr_acc = np.zeros(4, dtype=np.float64)
        qd_acc = np.zeros(4, dtype=np.float64)
        q_ref = None
        for k in range(4):
            b_id = int(bi_raw[vi, k])
            w = float(bw_raw[vi, k])
            if b_id < 0 or w <= 1e-6:
                continue
            qr, qd = pmx_dq.get(b_id, (eye_qr, eye_qd))
            if q_ref is None:
                q_ref = qr
            elif float(np.dot(qr, q_ref)) < 0.0:
                qr = -qr
                qd = -qd
            qr_acc += w * qr
            qd_acc += w * qd
        M = dq_to_rigid_mat(qr_acc, qd_acc)
        pos_dqs[vi] = xform_pt(M, pos_g[vi])
        nn = M[:3, :3] @ nrm_raw[vi]
        nrm_dqs[vi] = nn / max(float(np.linalg.norm(nn)), 1e-10)
        dqs_moved += 1

    # 二次接地精修（确保 shoes z_min == 0.0200"）
    z_corr = cfg.SHOES_TARGET_Z_MIN - float(pos_dqs[shoe_vis, 2].min())
    if abs(z_corr) > 1e-6:
        pos_dqs[:, 2] += z_corr
        for k in rig_world:
            rig_world[k][2, 3] += z_corr
    print(f"  DQS aligned {dqs_moved:,} vertices; shoes z_min={float(pos_dqs[shoe_vis, 2].min()):.4f}\" (z_corr={z_corr:+.4f}\")")

    # Remilia 双骨足部 IK：xy0_foot_l/r 驻守真实脚踝，0 权重 Bip01_L/R_Foot 下移至 FOOT_IK_TARGET_Z = 2.55"
    orig_ankle_world = {}
    for hname, _, foot_nm in cfg.FOOT_HELPER_BONES:
        M_true_ankle = rig_world[foot_nm].copy()
        orig_ankle_world[foot_nm] = M_true_ankle
        rig_world[hname] = M_true_ankle.copy()

        M_foot_low = M_true_ankle.copy()
        dz_foot = cfg.FOOT_IK_TARGET_Z - float(M_foot_low[2, 3])
        M_foot_low[2, 3] = cfg.FOOT_IK_TARGET_Z
        rig_world[foot_nm] = M_foot_low

        toe_nm = foot_nm.replace("_Foot", "_Toe0")
        M_toe = rig_world[toe_nm].copy()
        M_toe[2, 3] += dz_foot
        rig_world[toe_nm] = M_toe
        print(
            f"  [Remilia Foot IK] {hname} at true ankle Z={M_true_ankle[2,3]:.3f}\" | "
            f"{foot_nm} (0-weight IK) lowered to Z={M_foot_low[2,3]:.3f}\""
        )

    # 组装 128 骨节点表（父骨严格排在子骨前）
    nodes_128: list[tuple[int, str, int]] = []
    name_to_id: dict[str, int] = {}
    for idx, b in enumerate(vb64):
        par = name_to_id[b["parent"]] if b["parent"] else -1
        nodes_128.append((idx, b["name"], par))
        name_to_id[b["name"]] = idx
    for hname, par_nm, _ in cfg.FOOT_HELPER_BONES:
        idx = len(nodes_128)
        nodes_128.append((idx, hname, name_to_id[par_nm]))
        name_to_id[hname] = idx
    for pname in cfg.ALL_62_SEC_BONES:
        idx = len(nodes_128)
        par_nm = cfg.SEC_PARENT_MAP[pname]
        assert par_nm in name_to_id, f"Parent {par_nm} must precede {pname}"
        nodes_128.append((idx, pname, name_to_id[par_nm]))
        name_to_id[pname] = idx
    assert len(nodes_128) == cfg.EXPECTED_3P_BONES

    # 映射全部 PMX 骨 -> 128 目标骨
    print("=== [P1 Build 3P] Mapping Weighted PMX Bones -> 128 Target Bones ===")
    skirt_mat_ids = {23, 24, 25, 40}
    skirt_v_set = set(int(v) for v in np.unique(tris_raw[np.isin(tmi_raw, sorted(skirt_mat_ids))]))
    waist_or_dress_v_set = set(int(v) for v in np.unique(tris_raw[np.isin(tmi_raw, [23, 24, 25, 30, 40])]))
    map_w = build_bone_weight_mapper(pmx_bones, rig_world, bi_raw, bw_raw, kept_vis)
    links_all = [
        map_w(
            pos_dqs[vi],
            bi_raw[vi],
            bw_raw[vi],
            is_skirt_mat=(vi in skirt_v_set),
            is_waist_or_dress=(vi in waist_or_dress_v_set),
        )
        for vi in range(n_v)
    ]

    # 释放裙腰线以下前向扇区过量 Pelvis 死锁权重（防深蹲大腿根穿裙）
    cx_sk = float(rig_world["ValveBiped.Bip01_Pelvis"][0, 3])
    cy_sk = float(rig_world["ValveBiped.Bip01_Pelvis"][1, 3])
    z_waist_skirt = float(np.mean([rig_world[f"xy0_skirt_{c}"][2, 3] for c in range(8)]))
    root_az_deg = [
        (c, math.degrees(math.atan2(float(rig_world[f"xy0_skirt_{c}"][0, 3] - cx_sk),
                                    -float(rig_world[f"xy0_skirt_{c}"][1, 3] - cy_sk))))
        for c in range(8)
    ]
    pel_released_cnt = 0
    for vi in skirt_v_set:
        p = pos_dqs[vi]
        if p[2] >= z_waist_skirt:
            continue
        du = dict(links_all[vi])
        wp = du.get("ValveBiped.Bip01_Pelvis", 0.0)
        if wp <= 1e-5:
            continue
        az_v = math.degrees(math.atan2(float(p[0] - cx_sk), -float(p[1] - cy_sk)))
        if abs(az_v) > 105.0:
            continue
        t_z = float(np.clip((p[2] - (z_waist_skirt - 1.60)) / 1.60, 0.0, 1.0))
        w_cap = 0.80 * (t_z ** 1.35)
        if wp <= w_cap + 1e-5:
            continue
        excess = wp - w_cap
        du["ValveBiped.Bip01_Pelvis"] = w_cap
        exist_roots = [(bn, w) for bn, w in du.items() if bn.startswith("xy0_skirt_") and not bn.startswith("xy0_skirt_hem_")]
        if exist_roots:
            rt_sum = sum(w for _, w in exist_roots)
            for bn, w in exist_roots:
                du[bn] = du.get(bn, 0.0) + excess * (w / max(rt_sum, 1e-8))
        else:
            dists = sorted((abs(((az_v - az_c + 180.0) % 360.0) - 180.0), c_i) for c_i, az_c in root_az_deg)
            d0, c0 = dists[0]
            d1, c1 = dists[1]
            inv0, inv1 = 1.0 / max(d0, 1.0), 1.0 / max(d1, 1.0)
            du[f"xy0_skirt_{c0}"] = du.get(f"xy0_skirt_{c0}", 0.0) + excess * (inv0 / (inv0 + inv1))
            du[f"xy0_skirt_{c1}"] = du.get(f"xy0_skirt_{c1}", 0.0) + excess * (inv1 / (inv0 + inv1))
        top3 = sorted(((b, w) for b, w in du.items() if w > 1e-6), key=lambda x: (-x[1], x[0]))[:3]
        tot = sum(w for _, w in top3)
        links_all[vi] = [(b, w / tot) for b, w in top3]
        pel_released_cnt += 1
    print(f"  [Thigh-Root Pelvis Release] Released excess Pelvis lock on {pel_released_cnt} upper-skirt verts (z<{z_waist_skirt:.2f}\")")

    # 广袖 (Cloth_Sleeve / Cloth_Sleevein / Prop_Sleevein) 8 轮拓扑 Laplacian 权重平滑，防袖面撕裂
    slv_tri_ids = np.flatnonzero(np.isin(tmi_raw, [21, 22, 39]))
    slv_adj: dict[int, set[int]] = defaultdict(set)
    for ti in slv_tri_ids:
        a, b, c = int(tris_raw[ti, 0]), int(tris_raw[ti, 1]), int(tris_raw[ti, 2])
        slv_adj[a].update((b, c)); slv_adj[b].update((a, c)); slv_adj[c].update((a, b))
    for _ in range(8):
        upd = {}
        for u, nbs in slv_adj.items():
            # 只平滑参与了广袖物理或前臂的顶点，不动锁死在肩/上臂根的顶点
            du = dict(links_all[u])
            if any(k.startswith("xy0_sleeve_") or k.endswith("_Forearm") for k in du):
                acc = defaultdict(float)
                for bn, w in links_all[u]:
                    acc[bn] += 0.60 * w
                inv_n = 0.40 / max(1, len(nbs))
                for nb in nbs:
                    for bn, w in links_all[nb]:
                        acc[bn] += inv_n * w
                top3 = sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:3]
                tot = sum(w for _, w in top3)
                if tot > 1e-8:
                    upd[u] = [(b, w / tot) for b, w in top3]
        for u, lks in upd.items():
            links_all[u] = lks
    print(f"  [Sleeve Smooth] Applied 8-pass topological Laplacian weight smoothing on {len(slv_adj):,} sleeve verts.")

    # 裙身 4 轮羽化 + 断崖清零 (cliffs L1 >= 1.20 == 0) + 断言零大腿/小腿权重
    skirt_tri_ids = np.flatnonzero(np.isin(tmi_raw, sorted(skirt_mat_ids)))
    skirt_adj: dict[int, set[int]] = defaultdict(set)
    for ti in skirt_tri_ids:
        a, b, c = int(tris_raw[ti, 0]), int(tris_raw[ti, 1]), int(tris_raw[ti, 2])
        skirt_adj[a].update((b, c)); skirt_adj[b].update((a, c)); skirt_adj[c].update((a, b))

    for _ in range(4):
        upd_f = {}
        for u, nbs in skirt_adj.items():
            du = dict(links_all[u])
            if du.get("ValveBiped.Bip01_Pelvis", 0.0) >= 0.25 or any(k.startswith("ValveBiped.Bip01_Spine") for k in du):
                continue
            acc = defaultdict(float)
            for bn, w in links_all[u]:
                acc[bn] += 0.65 * w
            inv_n = 0.35 / max(1, len(nbs))
            for nb in nbs:
                for bn, w in links_all[nb]:
                    if bn == "ValveBiped.Bip01_Pelvis" or bn.startswith("ValveBiped.Bip01_Spine"):
                        continue
                    acc[bn] += inv_n * w
            top3 = sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:3]
            tot = sum(w for _, w in top3)
            if tot > 1e-8:
                upd_f[u] = [(b, w / tot) for b, w in top3]
        for u, lks in upd_f.items():
            links_all[u] = lks

    def link_l1(l1: list[tuple[str, float]], l2: list[tuple[str, float]]) -> float:
        d1, d2 = dict(l1), dict(l2)
        return sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2))

    for _pass in range(24):
        cliff_edges = []
        cliff_vs = set()
        for u, nbs in skirt_adj.items():
            for v in nbs:
                if u < v and link_l1(links_all[u], links_all[v]) >= 1.10:
                    cliff_edges.append((u, v))
                    cliff_vs.add(u); cliff_vs.add(v)
        if not cliff_edges:
            break
        if _pass < 12:
            upd = {}
            for u in cliff_vs:
                acc = defaultdict(float)
                for bn, w in links_all[u]:
                    acc[bn] += 0.50 * w
                nbs = skirt_adj[u]
                inv_n = 0.50 / max(1, len(nbs))
                for nb in nbs:
                    for bn, w in links_all[nb]:
                        acc[bn] += inv_n * w
                top3 = sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:3]
                tot = sum(w for _, w in top3)
                upd[u] = [(b, w / tot) for b, w in top3]
            for u, lks in upd.items():
                links_all[u] = lks
        else:
            for u, v in cliff_edges:
                if link_l1(links_all[u], links_all[v]) < 1.10:
                    continue
                du, dv = dict(links_all[u]), dict(links_all[v])
                keys = set(du) | set(dv)
                nu = sorted(((k, 0.70 * du.get(k, 0.0) + 0.30 * dv.get(k, 0.0)) for k in keys), key=lambda x: (-x[1], x[0]))[:3]
                nv = sorted(((k, 0.70 * dv.get(k, 0.0) + 0.30 * du.get(k, 0.0)) for k in keys), key=lambda x: (-x[1], x[0]))[:3]
                tu = sum(w for _, w in nu); tv = sum(w for _, w in nv)
                links_all[u] = [(b, w / tu) for b, w in nu]
                links_all[v] = [(b, w / tv) for b, w in nv]

    max_skirt_l1 = 0.0
    cliff_cnt = 0
    for u, nbs in skirt_adj.items():
        for v in nbs:
            if u < v:
                d = link_l1(links_all[u], links_all[v])
                max_skirt_l1 = max(max_skirt_l1, d)
                if d >= 1.20:
                    cliff_cnt += 1
    leg_on_skirt = sum(
        1 for vi in skirt_v_set
        if any(bn.endswith(("_Thigh", "_Calf")) for bn, _ in links_all[vi])
    )
    print(f"  [Skirt Smooth] max edge L1={max_skirt_l1:.4f}, cliffs(>=1.2)={cliff_cnt}, leg_weights_on_skirt={leg_on_skirt}")
    assert cliff_cnt == 0, f"Skirt still has {cliff_cnt} weight cliffs >= 1.2!"
    assert leg_on_skirt == 0, f"Skirt has {leg_on_skirt} Thigh/Calf weighted verts!"

    # 硬断言 Spine2 严格 0 权重 + Remilia IK 4 骨严格 0 权重
    for zbone in (
        "ValveBiped.Bip01_Spine2",
        "ValveBiped.Bip01_L_Foot", "ValveBiped.Bip01_R_Foot",
        "ValveBiped.Bip01_L_Toe0", "ValveBiped.Bip01_R_Toe0",
    ):
        cnt_zb = sum(1 for vi in kept_vis if any(bn == zbone for bn, _ in links_all[int(vi)]))
        assert cnt_zb == 0, f"Bone {zbone} must have 0 skin weights, got {cnt_zb}!"

    # -----------------------------------------------------------------------
    # 6. 正面脸皮球面法线 + 口腔 +Y 退让 (+0.38") + 22 帧纯净 VTA
    # -----------------------------------------------------------------------
    print("=== [P1 Build 3P] Processing BP0_face: Sphere Normals, Oral Retreat & 22-Frame VTA ===")
    b_by_name = {b["name_jp"]: b for b in pmx_bones}
    eye_l_piv = np.array(b_by_name["左目"]["pos_s1"], dtype=np.float64)
    eye_r_piv = np.array(b_by_name["右目"]["pos_s1"], dtype=np.float64)
    eye_l_piv[2] += z_shift0 + z_corr
    eye_r_piv[2] += z_shift0 + z_corr
    head_p = rig_world["ValveBiped.Bip01_Head1"][:3, 3]
    sphere_center = np.array([0.0, float(head_p[1]) + 0.35, float(eye_l_piv[2]) - 0.50], dtype=np.float64)

    face_skin_vis = np.unique(tris_raw[tmi_raw == 0])
    for vi in face_skin_vis:
        p = pos_dqs[vi]
        if p[1] < head_p[1] + 0.55:
            sv = p - sphere_center
            sv /= max(float(np.linalg.norm(sv)), 1e-8)
            bl = 0.20 * nrm_dqs[vi] + 0.80 * sv
            nrm_dqs[vi] = bl / max(float(np.linalg.norm(bl)), 1e-8)

    # 口腔/舌/牙 [2, 3, 4] 基态向脑后 (+Y) 退让 +0.38"（硬断言闭嘴净距 >= +0.38"）
    lip_mask = (
        (np.abs(pos_dqs[face_skin_vis, 0]) < 1.2)
        & (pos_dqs[face_skin_vis, 2] > head_p[2] - 0.8)
        & (pos_dqs[face_skin_vis, 2] < head_p[2] + 1.0)
        & (pos_dqs[face_skin_vis, 1] < head_p[1] - 1.5)
    )
    lip_front_y = float(pos_dqs[face_skin_vis[lip_mask], 1].min())
    mouthline_y_min = float(pos_dqs[np.unique(tris_raw[tmi_raw == 1]), 1].min())
    ref_lip_y = max(lip_front_y, mouthline_y_min)  # 取更靠后的嘴缝参考面，从严核算净距

    oral_vis = np.unique(tris_raw[np.isin(tmi_raw, [2, 3, 4])])
    gap_before = float(pos_dqs[oral_vis, 1].min()) - ref_lip_y
    retreat_dy = max(0.38, 0.42 - gap_before)
    oral_retreat_vec = np.zeros_like(pos_dqs)
    oral_retreat_vec[oral_vis, 1] = retreat_dy
    pos_basis = pos_dqs + oral_retreat_vec
    gap_after = float(pos_basis[oral_vis, 1].min()) - ref_lip_y
    print(
        f"  [Oral Retreat] mats [2,3,4] verts={len(oral_vis)}, dy=+{retreat_dy:.4f}\", "
        f"gap_vs_mouthline: {gap_before:+.4f}\" -> {gap_after:+.4f}\""
    )
    assert gap_after >= 0.38, f"Oral gap below 0.38\" gate: {gap_after}"

    # -----------------------------------------------------------------------
    # 7. 全局跨 5-BodyPart 共点权重统一 (严保 VVD coincident_diff_w == 0)
    # -----------------------------------------------------------------------
    pos_smd_f32 = np.round(pos_basis, 6).astype(np.float32)
    uf_parent = list(range(n_v))

    def _uf_find(a: int) -> int:
        while uf_parent[a] != a:
            uf_parent[a] = uf_parent[uf_parent[a]]
            a = uf_parent[a]
        return a

    def _uf_union(a: int, b: int) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            uf_parent[rb] = ra

    for arr_ref in (pos_smd_f32, pos_basis):
        buckets: dict[tuple[float, float, float], list[int]] = defaultdict(list)
        for vi in kept_vis:
            vi = int(vi)
            p = arr_ref[vi]
            buckets[(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))].append(vi)
        for grp in buckets.values():
            if len(grp) > 1:
                g0 = grp[0]
                for v in grp[1:]:
                    _uf_union(g0, v)

    for ox in (0.0, 5e-5):
        for oy in (0.0, 5e-5):
            for oz in (0.0, 5e-5):
                if ox == 0.0 and oy == 0.0 and oz == 0.0:
                    continue
                buckets = defaultdict(list)
                for vi in kept_vis:
                    vi = int(vi)
                    p = pos_smd_f32[vi]
                    buckets[(round(float(p[0]) + ox, 4), round(float(p[1]) + oy, 4), round(float(p[2]) + oz, 4))].append(vi)
                for grp in buckets.values():
                    if len(grp) <= 1:
                        continue
                    g0 = grp[0]
                    p0 = pos_basis[g0]
                    for v in grp[1:]:
                        if float(np.linalg.norm(pos_basis[v] - p0)) <= 2.5e-4:
                            _uf_union(g0, v)

    r4_groups: dict[int, list[int]] = defaultdict(list)
    for vi in kept_vis:
        vi = int(vi)
        r4_groups[_uf_find(vi)].append(vi)

    unified_cnt = 0
    for grp in r4_groups.values():
        if len(grp) <= 1:
            continue
        w0 = links_all[grp[0]]
        if any(links_all[v] != w0 for v in grp[1:]):
            merged = defaultdict(float)
            for v in grp:
                for bn, w in links_all[v]:
                    merged[bn] += w
            top3 = sorted(merged.items(), key=lambda x: (-x[1], x[0]))[:3]
            tot = sum(w for _, w in top3)
            uni = [(b, w / tot) for b, w in top3]
            for v in grp:
                links_all[v] = uni
            unified_cnt += 1
    print(f"  [Coincident Unify] Unified {unified_cnt} coincident clusters across all 5 BodyParts.")

    # -----------------------------------------------------------------------
    # 8. 5-BodyPart 零减面分块 & Mat[30] 连通块拆分
    # -----------------------------------------------------------------------
    is_m30_trans = classify_mat30_translucent_tris(pos_raw, tris_raw, tmi_raw, uv_raw)

    def extract_bodypart_by_tri_ids(bp_tri_ids: list[int]):
        local_pos, local_nrm, local_uv, local_links = [], [], [], []
        local_ovi, local_omi = [], []
        key_to_lvi: dict[tuple[int, int], int] = {}
        out_tris = []
        for ti in bp_tri_ids:
            mi = int(tmi_raw[ti])
            smat = "xy0_translucent" if (mi == cfg.MAT30_INDEX and is_m30_trans[ti]) else cfg.PMX_MAT_TO_SOURCE[mi]
            vs = tris_raw[ti]
            l_tri = []
            for ovi in vs:
                ovi = int(ovi)
                wk = (mi, ovi)
                if wk not in key_to_lvi:
                    lvi = len(local_pos)
                    key_to_lvi[wk] = lvi
                    local_pos.append(pos_basis[ovi])
                    local_nrm.append(nrm_dqs[ovi])
                    local_uv.append(uv_raw[ovi])
                    local_links.append(links_all[ovi])
                    local_ovi.append(ovi)
                    local_omi.append(mi)
                l_tri.append(key_to_lvi[wk])
            out_tris.append((smat, (l_tri[0], l_tri[1], l_tri[2])))
        return (
            np.array(local_pos, dtype=np.float64),
            np.array(local_nrm, dtype=np.float64),
            np.array(local_uv, dtype=np.float64),
            local_links,
            out_tris,
            np.array(local_ovi, dtype=np.int32),
            np.array(local_omi, dtype=np.int32),
        )

    bp_tri_lists: dict[str, list[int]] = {
        "face": [ti for ti in range(len(tris_raw)) if int(tmi_raw[ti]) in set(cfg.BP_FACE_MATS)],
        "hair_ear_tail": [ti for ti in range(len(tris_raw)) if int(tmi_raw[ti]) in set(cfg.BP_HAIR_EAR_TAIL_MATS)],
        "cloth_dress": [ti for ti in range(len(tris_raw)) if int(tmi_raw[ti]) in set(cfg.BP_CLOTH_DRESS_MATS)],
        "body_props": [
            ti for ti in range(len(tris_raw))
            if int(tmi_raw[ti]) in set(cfg.BP_BODY_PROPS_MATS)
            and not (int(tmi_raw[ti]) == cfg.MAT30_INDEX and is_m30_trans[ti])
        ],
        "translucent": [],
    }
    # BP4 半透明严格按由内到外顺序: 37 -> 40 -> 30半透 -> 38 -> 39
    for mi_ord in cfg.BP_TRANSLUCENT_ORDER:
        if mi_ord == cfg.MAT30_INDEX:
            bp_tri_lists["translucent"].extend(
                ti for ti in range(len(tris_raw)) if int(tmi_raw[ti]) == cfg.MAT30_INDEX and is_m30_trans[ti]
            )
        else:
            bp_tri_lists["translucent"].extend(
                ti for ti in range(len(tris_raw)) if int(tmi_raw[ti]) == mi_ord
            )

    f_pos, f_nrm, f_uv, f_links, f_tris, f_ovi, f_omi = extract_bodypart_by_tri_ids(bp_tri_lists["face"])
    ovi_to_fvis: dict[int, list[int]] = defaultdict(list)
    for lvi, ovi in enumerate(f_ovi):
        ovi_to_fvis[int(ovi)].append(lvi)

    # 识别脸-颈共点接缝顶点 (对比 Cloth_Skin[27] 与 Prop_Skin[35])，强制断言 VTA 零位移
    neck_body_keys = {
        (round(float(pos_basis[v, 0]), 3), round(float(pos_basis[v, 1]), 3), round(float(pos_basis[v, 2]), 3))
        for v in np.unique(tris_raw[np.isin(tmi_raw, [27, 35])])
    }
    neck_seam_fvis = [
        lvi for lvi in range(len(f_pos))
        if (round(float(f_pos[lvi, 0]), 3), round(float(f_pos[lvi, 1]), 3), round(float(f_pos[lvi, 2]), 3)) in neck_body_keys
    ]
    print(f"  [Neck Seam Guard] Detected {len(neck_seam_fvis)} face-neck coincident vertices in BP0_face.")

    # VTA 22 帧构建（严格隔离在 BP0_face 顶点集，屏蔽 [70..83] 身体/袖/膝 Morph）
    morph_idx_by_jp = {m["name_jp"]: m["index"] for m in pmx_morphs}

    def get_morph_delta_face(mname: str, side_filter: str | None = None) -> np.ndarray:
        assert mname in morph_idx_by_jp, f"Missing PMX morph {mname!r}"
        mi = morph_idx_by_jp[mname]
        assert pmx_morphs[mi]["type"] == 1, f"Expected vertex morph for {mname!r}"
        d = np.zeros_like(f_pos)
        s0, s1 = int(morph_offsets[mi]), int(morph_offsets[mi + 1])
        for vi_o, dp in zip(morph_vids[s0:s1], morph_deltas_s1[s0:s1]):
            for lvi in ovi_to_fvis.get(int(vi_o), ()):
                if side_filter == "L" and f_pos[lvi, 0] < -0.05:
                    continue
                if side_filter == "R" and f_pos[lvi, 0] > +0.05:
                    continue
                d[lvi] += dp
        return d

    f_oral_retreat = oral_retreat_vec[f_ovi]
    f_is_eye = (f_omi == 9)  # Eye_

    # 自动校验左右独立眨眼与左右眉毛的真实 X 侧 (+X=Left, -X=Right)
    def resolve_lr(name_a: str, name_b: str) -> tuple[str, str]:
        da = get_morph_delta_face(name_a)
        db = get_morph_delta_face(name_b)
        xa = float(f_pos[np.linalg.norm(da, axis=1) > 1e-3, 0].mean())
        xb = float(f_pos[np.linalg.norm(db, axis=1) > 1e-3, 0].mean())
        return (name_a, name_b) if xa > xb else (name_b, name_a)

    left_blink_m, right_blink_m = resolve_lr("ウィンク２", "ｳｨﾝｸ２右")
    brow_up_l_m, brow_up_r_m = resolve_lr("上左", "上右")
    brow_dn_l_m, brow_dn_r_m = resolve_lr("下左", "下右")
    print(f"  [Side Resolved] blink=({left_blink_m}, {right_blink_m}), brow_up=({brow_up_l_m}, {brow_up_r_m}), brow_dn=({brow_dn_l_m}, {brow_dn_r_m})")

    def make_vta_frame(
        morphs: list[tuple[str, float, str | None]] | None = None,
        restore_oral: float = 0.0,
        eye_recess_side: str | None = None,
        eye_recess_dy: float = 0.14,
        eye_pitch_deg: float = 0.0,
        eye_yaw_deg: float = 0.0,
    ) -> np.ndarray:
        fp = f_pos.copy()
        if morphs:
            for mn, w, sf in morphs:
                fp += w * get_morph_delta_face(mn, side_filter=sf)
        if restore_oral > 0.0:
            fp -= restore_oral * f_oral_retreat
        if eye_recess_side:
            for lvi in np.flatnonzero(f_is_eye):
                if (
                    eye_recess_side == "both"
                    or (eye_recess_side == "L" and fp[lvi, 0] >= 0.0)
                    or (eye_recess_side == "R" and fp[lvi, 0] <= 0.0)
                ):
                    fp[lvi, 1] += eye_recess_dy
        if abs(eye_pitch_deg) > 1e-4 or abs(eye_yaw_deg) > 1e-4:
            R_eye = (
                axis_angle_mat(np.array([0.0, 0.0, 1.0]), math.radians(eye_yaw_deg))
                @ axis_angle_mat(np.array([1.0, 0.0, 0.0]), math.radians(-eye_pitch_deg))
            )
            for lvi in np.flatnonzero(f_is_eye):
                piv = eye_l_piv if fp[lvi, 0] >= 0.0 else eye_r_piv
                fp[lvi] = piv + R_eye @ (fp[lvi] - piv)
        if neck_seam_fvis:
            fp[neck_seam_fvis] = f_pos[neck_seam_fvis]
        return fp

    # 选用饱满自然口型：mouth_open = 0.65 * あ2 + 0.35 * ワ (实测唇 dz >= 0.55"，开口自然清晰)
    vta_frames = [
        (0,  "basis",               f_pos, f_nrm),
        (1,  "upper_left_lowerer",  make_vta_frame([(left_blink_m, 1.0, None)], eye_recess_side="L", eye_recess_dy=0.14), f_nrm),
        (2,  "upper_right_lowerer", make_vta_frame([(right_blink_m, 1.0, None)], eye_recess_side="R", eye_recess_dy=0.14), f_nrm),
        (3,  "mouth_open",          make_vta_frame([("あ2", 0.65, None), ("ワ", 0.35, None)], restore_oral=0.95), f_nrm),
        (4,  "mouth_wide",          make_vta_frame([("え", 0.70, None), ("えー", 0.35, None)], restore_oral=0.85), f_nrm),
        (5,  "mouth_round",         make_vta_frame([("お", 0.90, None)], restore_oral=0.90), f_nrm),
        (6,  "mouth_closed",        make_vta_frame([("ω", 0.55, None)], restore_oral=0.0), f_nrm),
        (7,  "smile",               make_vta_frame([("口角上げ", 0.85, None), ("笑い目", 0.35, None)], restore_oral=0.25), f_nrm),
        (8,  "frown",               make_vta_frame([("口角下げ", 1.00, None)], restore_oral=0.0), f_nrm),
        (9,  "eyes_up",             make_vta_frame(eye_pitch_deg=+12.0), f_nrm),
        (10, "eyes_down",           make_vta_frame(eye_pitch_deg=-12.0), f_nrm),
        (11, "brow_up_l",           make_vta_frame([(brow_up_l_m, 1.0, None)]), f_nrm),
        (12, "brow_up_r",           make_vta_frame([(brow_up_r_m, 1.0, None)]), f_nrm),
        (13, "brow_down_l",         make_vta_frame([(brow_dn_l_m, 1.0, None)]), f_nrm),
        (14, "brow_down_r",         make_vta_frame([(brow_dn_r_m, 1.0, None)]), f_nrm),
        (15, "concern",             make_vta_frame([("困る", 1.0, None)]), f_nrm),
        (16, "wide_eyes",           make_vta_frame([("びっくり", 1.0, None)]), f_nrm),
        (17, "lip_tight",           make_vta_frame([("い2", 0.65, None), ("口角下げ2", 0.50, None)], restore_oral=0.0), f_nrm),
        (18, "phoneme_oo",          make_vta_frame([("う", 0.85, None), ("お2", 0.45, None)], restore_oral=0.80), f_nrm),
        (19, "phoneme_ee",          make_vta_frame([("い", 0.90, None), ("あ", 0.30, None)], restore_oral=0.80), f_nrm),
        (20, "mouth_sad",           make_vta_frame([("口角下げ", 1.00, None), ("困る", 0.45, None)], restore_oral=0.0), f_nrm),
        (21, "eyes_left",           make_vta_frame(eye_yaw_deg=+13.0), f_nrm),
        (22, "eyes_right",          make_vta_frame(eye_yaw_deg=-13.0), f_nrm),
    ]

    # 校验 mouth_open 唇部真实 dz >= 0.50" 与全部 22 帧非空零颈缝污染
    f_lip_sel = (
        np.isin(f_omi, [0, 1])
        & (np.abs(f_pos[:, 0]) < 1.2)
        & (f_pos[:, 2] > head_p[2] - 0.8)
        & (f_pos[:, 2] < head_p[2] + 1.0)
        & (f_pos[:, 1] < head_p[1] - 1.5)
    )
    mo_dz = vta_frames[3][2][f_lip_sel, 2] - f_pos[f_lip_sel, 2]
    mouth_open_lip_dz = float(mo_dz.max() - mo_dz.min())
    print(f"  [VTA Mouth Gate] mouth_open lip dz_span = {mouth_open_lip_dz:.4f}\" (gate >= 0.50\")")
    assert mouth_open_lip_dz >= 0.50, f"mouth_open lip dz too small: {mouth_open_lip_dz:.4f}\""

    flex_stats = {}
    for fidx, fnm, fpos, _ in vta_frames[1:]:
        disp = np.linalg.norm(fpos - f_pos, axis=1)
        moved = int((disp > 1e-5).sum())
        assert moved > 0, f"VTA frame {fidx} ({fnm}) has 0 moved verts!"
        if neck_seam_fvis:
            assert float(disp[neck_seam_fvis].max()) == 0.0, f"Neck seam polluted in {fnm}!"
        flex_stats[fnm] = {"frame": fidx, "moved_verts": moved, "max_disp_in": round(float(disp.max()), 4)}
    print("  [VTA Check] All 22 flex frames non-empty, 0 neck-seam pollution.")

    # -----------------------------------------------------------------------
    # 9. 零 Delta 完整参考骨架 ref.smd & proportions.smd + P1 静态站姿体检
    # -----------------------------------------------------------------------
    zoey_plus_sec_world, zd_stats = rpk.build_zero_delta_ref_with_secondary(nodes_128, rig_world, zoey_world_64)
    print(
        f"  [Zero-Delta Iron Rule] 128 bones: max_rot_diff={zd_stats['max_rot_diff_rad']:.2e} rad, "
        f"64_non_zoey max_pos={zd_stats['max_sec_pos_in']:.2e}\", max_rot={zd_stats['max_sec_rot_rad']:.2e} rad"
    )

    p1_standing_diag = rpk.diagnose_standing_rig(rig_world, zoey_world_off68, verbose=True)

    # 清除旧 pre_p4_jiggle 快照（防重跑 P1 后 P4 误还原旧骨架）
    pre_p4_old = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4_old.exists():
        shutil.rmtree(pre_p4_old)

    # 写出全部 SMD / VTA / DefineBones / 64-bone 防呆清理 / 本地补丁 animation_zoey.qci / Base QC
    cfg.SHARED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.QC_DIR.mkdir(parents=True, exist_ok=True)
    rpk.write_skeleton_smd(cfg.SHARED_DIR / "ref.smd", nodes_128, zoey_plus_sec_world)
    rpk.write_skeleton_smd(cfg.SHARED_DIR / "proportions.smd", nodes_128, rig_world)
    write_definebones_qci(cfg.SHARED_DIR / "DefineBones.qci", nodes_128, rig_world)

    clean_local_bonemerge_64(cfg.SHARED_DIR / "bonemerge.qci")
    adapt_physics_64(cfg.SHARED_DIR / "survivor_teenangst_physics.smd", rig_world)

    anim_qci_raw = (cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci").read_text(encoding="utf-8")
    anim_qci_patched = rpk.patch_ragdoll_upperarm_constraints(
        anim_qci_raw, pose_mode=cfg.POSE_MODE, arm_drop_deg=cfg.ARM_DROP_DEG
    )
    (cfg.QC_DIR / "animation_zoey.qci").write_text(anim_qci_patched, encoding="utf-8")
    shutil.copy2(cfg.DEV_SHARED_SEQUENCES / "animation_teenangst_light.qci", cfg.QC_DIR / "animation_teenangst_light.qci")
    print(f"  [Ragdoll Constraints] Patched local animation_zoey.qci for {cfg.POSE_MODE} ({cfg.ARM_DROP_DEG:.1f}°)")

    filter_and_normalize_anim_smds(set(name_to_id.keys()), zoey_plus_sec_world, nodes_128)

    eye_z_real = float(0.5 * (eye_l_piv[2] + eye_r_piv[2]))
    write_3p_qc(cfg.QC_DIR / "survivor_teenangst_base.qc", stage="base", eye_z=eye_z_real, is_light=False)

    # 写出 5-BodyPart SMD & BP0 VTA
    bp_summary = {}
    all_used_mats = Counter()

    write_mesh_smd(cfg.SHARED_DIR / "bp_face.smd", nodes_128, rig_world, f_pos, f_nrm, f_uv, f_links, f_tris)
    write_vta(cfg.SHARED_DIR / "bp_face.vta", nodes_128, rig_world, vta_frames)
    for mn, _ in f_tris:
        all_used_mats[mn] += 1
    bp_summary["face"] = {"verts": len(f_pos), "tris": len(f_tris), "flex_frames": 22}
    print(f"  BP[face         ]: verts={len(f_pos):5d}, tris={len(f_tris):5d}")

    for bp_name, bp_file in cfg.BODYPART_FILES[1:]:
        p, n, u, lks, ts, _, _ = extract_bodypart_by_tri_ids(bp_tri_lists[bp_name])
        write_mesh_smd(cfg.SHARED_DIR / bp_file, nodes_128, rig_world, p, n, u, lks, ts)
        for mn, _ in ts:
            all_used_mats[mn] += 1
        assert len(ts) < 43333 and len(p) < 65535, f"BP {bp_name} exceeds Source 1 limit: verts={len(p)}, tris={len(ts)}"
        bp_summary[bp_name] = {"verts": len(p), "tris": len(ts)}
        print(f"  BP[{bp_name:13s}]: verts={len(p):5d}, tris={len(ts):5d}")

    tot_tris = sum(v["tris"] for v in bp_summary.values())
    tot_verts = sum(v["verts"] for v in bp_summary.values())
    assert tot_tris == cfg.EXPECTED_3P_TRIS, f"Triangle mismatch: {tot_tris} != {cfg.EXPECTED_3P_TRIS}"
    assert set(all_used_mats.keys()) == set(cfg.ALL_16_3P_MATS), (
        f"Material set mismatch: got {sorted(all_used_mats.keys())}"
    )
    print(f"\n  TOTAL 3P: verts={tot_verts:,}, tris={tot_tris:,} (100% lossless), material_slots={len(all_used_mats)}/16")

    # 保存骨架与网格缓存供 P3 / P4 / P5 使用
    np.savez(
        cfg.SHARED_DIR / "xy0_rig_world.npz",
        **{f"bone__{k}": v for k, v in rig_world.items()},
        **{f"zoey__{k}": v for k, v in zoey_world_64.items()},
        **{f"orig_ankle__{k}": v for k, v in orig_ankle_world.items()},
        y_shift0=np.array([y_shift0], dtype=np.float64),
        z_shift_total=np.array([z_shift0 + z_corr], dtype=np.float64),
        eye_z=np.array([eye_z_real], dtype=np.float64),
    )

    p1_report = {
        "scale_3p": cfg.MODEL_SCALE_3P,
        "pose_mode": cfg.POSE_MODE,
        "arm_drop_deg": cfg.ARM_DROP_DEG,
        "clavicle_drop_deg": cfg.CLAVICLE_DROP_DEG,
        "bones_total": len(nodes_128),
        "core_valvebiped_bones": len(vb64),
        "y_shift0": round(y_shift0, 4),
        "z_shift_total": round(z_shift0 + z_corr, 4),
        "shoes_z_min": round(float(pos_dqs[shoe_vis, 2].min()), 4),
        "eye_z": round(eye_z_real, 4),
        "overall_z_max": round(float(pos_basis[kept_vis, 2].max()), 4),
        "foot_ik_target_z": cfg.FOOT_IK_TARGET_Z,
        "pelvis_world": [round(float(x), 4) for x in rig_world["ValveBiped.Bip01_Pelvis"][:3, 3]],
        "l_thigh_local_yz": [
            round(float(x), 4)
            for x in (np.linalg.inv(rig_world["ValveBiped.Bip01_Pelvis"]) @ rig_world["ValveBiped.Bip01_L_Thigh"])[1:3, 3]
        ],
        "zero_delta_stats": zd_stats,
        "standing_diag_static": p1_standing_diag,
        "skirt_max_edge_l1": round(max_skirt_l1, 4),
        "skirt_weight_cliffs_ge_1_2": cliff_cnt,
        "oral_retreat": {"gap_before": round(gap_before, 4), "gap_after": round(gap_after, 4), "dy": round(retreat_dy, 4)},
        "mouth_open_lip_dz": round(mouth_open_lip_dz, 4),
        "unified_coincident_clusters": unified_cnt,
        "bodyparts": bp_summary,
        "total_verts": tot_verts,
        "total_tris": tot_tris,
        "material_slots_count": len(all_used_mats),
        "material_slots": dict(sorted(all_used_mats.items())),
        "flex_frames": flex_stats,
    }
    (cfg.QA_SINGLE_DIR / "p1_build_3p_report.json").write_text(
        json.dumps(p1_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"=== [P1 Build 3P] ALL PASS -> {cfg.QA_SINGLE_DIR / 'p1_build_3p_report.json'} ===")


if __name__ == "__main__":
    main()
