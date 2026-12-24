# -*- coding: utf-8 -*-
"""
P1 3P 零减面建模与骨架管线：《极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依》-> L4D2 路易斯（Louis / survivor_manager.mdl）
锁定规格：
- MODEL_SCALE_3P = 1.00x 原比例 (1 MMD = 3.1496063"，鞋底精准接地 z_min = 0.0200")
- 128 / 128 骨满编体系（内置 2026-12-06 倒地修复 Pelvis 对齐髋中点 + ikautoplaylock.qci）：
  * 68 精简 Zoey ValveBiped（6 身体挂点骨无损矩阵转挂，保留 29 官方挂点）+ 2 Remilia 双骨足部 IK Helper (lty_foot_l/r)
  * 58 根二级骨 = 30 共享 10 链三层大蓬裙 (10 归零 VRD 根 + 10 mid + 10 hem) + 8 双马尾 (4x2) + 6 长鬓发 (3x2)
                 + 3 前刘海/侧鬓 + 4 后背/脖颈对称丝带 + 2 精灵大翅膀 (原比例) + 3 空中浮蝶 + 2 左右手腕垂丝带
- 排清全部 7 大原厂暗雷：
  1) Morph [18] お 下身 10,070 顶点污染 -> VTA 严格隔离至 bp_face (材质 0..8)
  2) 5 组 100% 共面 AL 叠壳 + 2 头内隐藏面 -> 彻底剔除 (129,759 -> 120,335 有效面零减面) 并无损烘焙至材质层
  3) 左马尾丝带错挂右马尾 & 脖颈丝带 c/d 父骨不对称 -> 显式纠偏归属左马尾 / 统一挂 Spine4
  4) 双眼高光错绑右眼骨 -> 全部归 Head1 并在 VTA 中按 X>0/X<0 对称绕左/右目凝视与闭眼内收
  5) 蝴蝶 88.4% 共面反向面 -> 置入 bp_skirt_inner 走 opaque + $nocull 0，0 闪烁 0 排序冲突
  6) 内裤 [13] 静姿穿皮 -> 100% 皮肤重心权重同步 + 8 极限姿态投影梯度上升外推 (0 穿模断言)；口腔退让 >= +0.50"
  7) 单顶 <= 3 权重归一化 + 跨 6-BodyPart 共点权重统一 (coincident_diff_w == 0) + 60 根非 Zoey 骨严格零 delta (< 1e-6)
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg
import build_materials as bmat


# ---------------------------------------------------------------------------
# 数学基础工具（Extrinsic XYZ = Rz @ Ry @ Rx）
# ---------------------------------------------------------------------------
def euler_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mat_to_euler(R: np.ndarray) -> tuple[float, float, float]:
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
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / max(float(np.linalg.norm(q)), 1e-12)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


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
    qr = mat_to_quat_wxyz(M[:3, :3])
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
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = quat_wxyz_to_mat(qr)
    M[:3, 3] = t_q[1:4]
    return M


def axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def rot_between_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = u / (np.linalg.norm(u) + 1e-12)
    v = v / (np.linalg.norm(v) + 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ortho)
        return axis_angle_mat(axis / np.linalg.norm(axis), math.pi)
    axis = np.cross(u, v)
    s = np.linalg.norm(axis)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - dot) / (s * s + 1e-15))


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (1.0, 0.0, 0.0), float(np.sum((p - a) ** 2))
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, (0.0, 1.0, 0.0), float(np.sum((p - b) ** 2))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        q = a + v * ab
        return q, (1.0 - v, v, 0.0), float(np.sum((p - q) ** 2))
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, (0.0, 0.0, 1.0), float(np.sum((p - c) ** 2))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = a + w * ac
        return q, (1.0 - w, 0.0, w), float(np.sum((p - q) ** 2))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = b + w * (c - b)
        return q, (0.0, 1.0 - w, w), float(np.sum((p - q) ** 2))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    q = a + ab * v + ac * w
    return q, (u, v, w), float(np.sum((p - q) ** 2))


# ---------------------------------------------------------------------------
# 1. 读取 Zoey 68 根精简 ValveBiped 参考骨架
# ---------------------------------------------------------------------------
def load_zoey_68_ref(ref_smd_path: Path):
    lines = ref_smd_path.read_text(encoding="utf-8").splitlines()
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    all_nodes = []
    for ln in lines[n0:n1]:
        p = ln.strip().split('"')
        all_nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))

    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    poses = {}
    for ln in lines[t0:t1]:
        ps = ln.strip().split()
        poses[int(ps[0])] = (
            np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64),
            (float(ps[4]), float(ps[5]), float(ps[6])),
        )

    id_to_name = {i: n for i, n, _ in all_nodes}
    vb68 = []
    for idx, name, par in all_nodes:
        if not name.startswith("ValveBiped.") or name in cfg.DROP_6_ATTACHMENT_BONES:
            continue
        pname = id_to_name[par] if par >= 0 else None
        assert pname not in cfg.DROP_6_ATTACHMENT_BONES
        p_loc, r_loc = poses[idx]
        vb68.append({
            "name": name,
            "parent": pname,
            "local_pos": p_loc,
            "local_rot": r_loc,
            "local_mat": make_transform(euler_to_mat(*r_loc), p_loc),
        })
    assert len(vb68) == 68, f"Expected 68 ValveBiped bones, got {len(vb68)}"

    zoey_world = {}
    for b in vb68:
        pm = zoey_world[b["parent"]] if b["parent"] else np.eye(4, dtype=np.float64)
        zoey_world[b["name"]] = pm @ b["local_mat"]
    return vb68, zoey_world


# ---------------------------------------------------------------------------
# 2. 构建 128 骨骨架（68 ValveBiped + 2 Remilia Foot Helper + 58 二级骨）与 DQS 旋降矩阵表
# ---------------------------------------------------------------------------
def build_luotianyi_rig(pmx_bones: list[dict], vb68: list[dict], zoey_world: dict, z_shift0: float):
    b_by_name = {b["name_jp"]: b for b in pmx_bones}

    def p_s1(nm: str) -> np.ndarray:
        p = np.array(b_by_name[nm]["pos_s1"], dtype=np.float64)
        p[2] += z_shift0
        return p

    def zoey_dir(p_vb: str, c_vb: str) -> np.ndarray:
        v = zoey_world[c_vb][:3, 3] - zoey_world[p_vb][:3, 3]
        return v / (np.linalg.norm(v) + 1e-12)

    pos_new: dict[str, np.ndarray] = {}
    p_lthigh = p_s1("左足")
    p_rthigh = p_s1("右足")
    # 2026-12-06 倒地修复铁律：Pelvis 严格置于左右大腿根髋关节中点（L/R_Thigh local YZ == 0.00"）
    p_pelvis = 0.5 * (p_lthigh + p_rthigh)
    p_pelvis[0] = 0.0

    p_upper0 = p_s1("上半身")
    p_upper2 = p_s1("上半身2")
    p_neck = p_s1("首")
    p_head = p_s1("頭")

    # 展开四节严格递增 Z 的脊柱
    p_sp0 = p_pelvis + 0.35 * (p_upper0 - p_pelvis)
    p_sp1 = p_upper0.copy()
    p_sp2 = p_upper2.copy()
    p_sp4 = p_upper2 + 0.50 * (p_neck - p_upper2)

    pos_new["ValveBiped.Bip01_Pelvis"] = p_pelvis
    pos_new["ValveBiped.Bip01_Spine"] = p_sp0
    pos_new["ValveBiped.Bip01_Spine1"] = p_sp1
    pos_new["ValveBiped.Bip01_Spine2"] = p_sp2
    pos_new["ValveBiped.Bip01_Spine4"] = p_sp4
    pos_new["ValveBiped.Bip01_Neck1"] = p_neck
    pos_new["ValveBiped.Bip01_Head1"] = p_head
    pos_new["ValveBiped.Bip01_L_Clavicle"] = p_s1("左肩")
    pos_new["ValveBiped.Bip01_R_Clavicle"] = p_s1("右肩")
    pos_new["ValveBiped.Bip01_L_UpperArm"] = p_s1("左腕")
    pos_new["ValveBiped.Bip01_R_UpperArm"] = p_s1("右腕")
    pos_new["ValveBiped.Bip01_L_Thigh"] = p_lthigh.copy()
    pos_new["ValveBiped.Bip01_R_Thigh"] = p_rthigh.copy()

    rig_world: dict[str, np.ndarray] = {}
    skin_delta_by_pmx: dict[str, np.ndarray] = {}

    for nm, p in pos_new.items():
        rig_world[nm] = make_transform(zoey_world[nm][:3, :3], p)

    # 四肢温和对齐 Zoey A-Pose（手臂下垂 37.4° -> Zoey A-Pose；腿部完整覆盖 *D / *補，保持水晶鞋底严格水平）
    limb_specs = [
        ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_L_Forearm", "ValveBiped.Bip01_L_Hand", "左腕", "左ひじ", "左手首", "L"),
        ("ValveBiped.Bip01_R_UpperArm", "ValveBiped.Bip01_R_Forearm", "ValveBiped.Bip01_R_Hand", "右腕", "右ひじ", "右手首", "R"),
        ("ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot", "左足", "左ひざ", "左足首", "L"),
        ("ValveBiped.Bip01_R_Thigh", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot", "右足", "右ひざ", "右足首", "R"),
    ]
    for upper, mid, end, m_up, m_mid, m_end, side in limb_specs:
        p_up_o, p_mid_o, p_end_o = p_s1(m_up), p_s1(m_mid), p_s1(m_end)
        len_up = float(np.linalg.norm(p_mid_o - p_up_o))
        len_mid = float(np.linalg.norm(p_end_o - p_mid_o))

        u_old_up = (p_mid_o - p_up_o) / (len_up + 1e-12)
        u_new_up = zoey_dir(upper, mid)
        R_up = rot_between_vectors(u_old_up, u_new_up)
        p_up_n = pos_new[upper]
        p_mid_n = p_up_n + len_up * u_new_up
        pos_new[mid] = p_mid_n
        M_up = make_transform(R_up, p_up_n - R_up @ p_up_o)
        rig_world[upper] = make_transform(zoey_world[upper][:3, :3], p_up_n)
        skin_delta_by_pmx[m_up] = M_up

        u_mid_after = R_up @ ((p_end_o - p_mid_o) / (len_mid + 1e-12))
        u_new_mid = zoey_dir(mid, end)
        R_mid = rot_between_vectors(u_mid_after, u_new_mid) @ R_up
        p_end_n = p_mid_n + len_mid * u_new_mid
        pos_new[end] = p_end_n
        M_mid = make_transform(R_mid, p_mid_n - R_mid @ p_mid_o)
        rig_world[mid] = make_transform(zoey_world[mid][:3, :3], p_mid_n)
        skin_delta_by_pmx[m_mid] = M_mid

        jp_s = "左" if side == "L" else "右"
        if end.endswith("_Hand"):
            for k in (f"{jp_s}腕捩", f"{jp_s}腕捩1", f"{jp_s}腕捩2", f"{jp_s}腕捩3"):
                skin_delta_by_pmx[k] = M_up
            for k in (f"{jp_s}手捩", f"{jp_s}手捩1", f"{jp_s}手捩2", f"{jp_s}手捩3"):
                skin_delta_by_pmx[k] = M_mid
            # 左右手腕垂丝带 (8 节) 随前臂 M_mid 刚性旋降
            for r in range(8):
                skin_delta_by_pmx[f"{jp_s}手丝带_{r}_1"] = M_mid

            # 手掌对齐 Zoey 手掌朝向与拇指平面
            p_midf_o = p_s1(f"{jp_s}中指１")
            p_th0_o = p_s1(f"{jp_s}親指０")
            palm_after = R_mid @ ((p_midf_o - p_end_o) / (float(np.linalg.norm(p_midf_o - p_end_o)) + 1e-12))
            u_hand_z = zoey_dir(end, f"ValveBiped.Bip01_{side}_Finger2")
            R_h1 = rot_between_vectors(palm_after, u_hand_z) @ R_mid
            th_after = R_h1 @ (p_th0_o - p_end_o)
            th_perp = th_after - np.dot(th_after, u_hand_z) * u_hand_z
            th_z = zoey_world[f"ValveBiped.Bip01_{side}_Finger0"][:3, 3] - zoey_world[end][:3, 3]
            th_z_perp = th_z - np.dot(th_z, u_hand_z) * u_hand_z
            if np.linalg.norm(th_perp) > 1e-4 and np.linalg.norm(th_z_perp) > 1e-4:
                R_hand = rot_between_vectors(th_perp, th_z_perp) @ R_h1
            else:
                R_hand = R_h1
            M_hand = make_transform(R_hand, p_end_n - R_hand @ p_end_o)
            rig_world[end] = make_transform(zoey_world[end][:3, :3], p_end_n)
            skin_delta_by_pmx[m_end] = M_hand
        else:
            # 洛天依腿部皮肤/水晶鞋全部绑在 *D 和 *補 上，必须全量填入 DQS 旋降表！
            skin_delta_by_pmx[f"{jp_s}足D"] = M_up
            skin_delta_by_pmx[f"{jp_s}足補"] = M_up
            skin_delta_by_pmx[f"{jp_s}ひざD"] = M_mid

            toe_vb = f"ValveBiped.Bip01_{side}_Toe0"
            m_toe = f"{jp_s}つま先"
            u_z_toe = zoey_dir(end, toe_vb)
            u_z_xy = np.array([u_z_toe[0], u_z_toe[1], 0.0], dtype=np.float64)
            if np.linalg.norm(u_z_xy) > 1e-4:
                u_z_xy /= np.linalg.norm(u_z_xy)
                R_foot = rot_between_vectors(np.array([0.0, -1.0, 0.0]), u_z_xy)
            else:
                R_foot = np.eye(3, dtype=np.float64)
            M_foot = make_transform(R_foot, p_end_n - R_foot @ p_end_o)
            rig_world[end] = make_transform(zoey_world[end][:3, :3], p_end_n)
            skin_delta_by_pmx[m_end] = M_foot
            skin_delta_by_pmx[f"{jp_s}足首D"] = M_foot
            skin_delta_by_pmx[m_toe] = M_foot

            p_toe_o = p_s1(m_toe)
            p_toe_n = (M_foot @ np.append(p_toe_o, 1.0))[:3]
            pos_new[toe_vb] = p_toe_n
            rig_world[toe_vb] = make_transform(zoey_world[toe_vb][:3, :3], p_toe_n)

    # 五指逐节传递对齐 Zoey 手指朝向（保留 PMX 指骨长）
    finger_jp = [
        ("親指０", "親指１", "親指２", "親指先"),
        ("人指１", "人指２", "人指３", "人指先"),
        ("中指１", "中指２", "中指３", "中指先"),
        ("薬指１", "薬指２", "薬指３", "薬指先"),
        ("小指１", "小指２", "小指３", "小指先"),
    ]
    for side, jp_s in (("L", "左"), ("R", "右")):
        hand_vb = f"ValveBiped.Bip01_{side}_Hand"
        m_hand = f"{jp_s}手首"
        R_par = skin_delta_by_pmx[m_hand][:3, :3]
        p_h_o = p_s1(m_hand)
        p_h_n = pos_new[hand_vb]
        for f_idx, (j0, j1, j2, j_tip) in enumerate(finger_jp):
            f0 = f"ValveBiped.Bip01_{side}_Finger{f_idx}"
            f1 = f"ValveBiped.Bip01_{side}_Finger{f_idx}1"
            f2 = f"ValveBiped.Bip01_{side}_Finger{f_idx}2"
            c0, c1, c2 = f"{jp_s}{j0}", f"{jp_s}{j1}", f"{jp_s}{j2}"
            p0_o, p1_o, p2_o = p_s1(c0), p_s1(c1), p_s1(c2)

            p0_n = p_h_n + R_par @ (p0_o - p_h_o)
            pos_new[f0] = p0_n
            rig_world[f0] = make_transform(zoey_world[f0][:3, :3], p0_n)

            l01 = float(np.linalg.norm(p1_o - p0_o))
            l12 = float(np.linalg.norm(p2_o - p1_o))

            R_f0 = rot_between_vectors(R_par @ ((p1_o - p0_o) / (l01 + 1e-12)), zoey_dir(f0, f1)) @ R_par
            skin_delta_by_pmx[c0] = make_transform(R_f0, p0_n - R_f0 @ p0_o)
            p1_n = p0_n + l01 * zoey_dir(f0, f1)
            pos_new[f1] = p1_n
            rig_world[f1] = make_transform(zoey_world[f1][:3, :3], p1_n)

            R_f1 = rot_between_vectors(R_f0 @ ((p2_o - p1_o) / (l12 + 1e-12)), zoey_dir(f1, f2)) @ R_f0
            skin_delta_by_pmx[c1] = make_transform(R_f1, p1_n - R_f1 @ p1_o)
            p2_n = p1_n + l12 * zoey_dir(f1, f2)
            pos_new[f2] = p2_n
            rig_world[f2] = make_transform(zoey_world[f2][:3, :3], p2_n)
            skin_delta_by_pmx[c2] = make_transform(R_f1, p2_n - R_f1 @ p2_o)
            if f"{jp_s}{j_tip}" in b_by_name:
                skin_delta_by_pmx[f"{jp_s}{j_tip}"] = skin_delta_by_pmx[c2]

    # 前臂旋前辅助骨 Ulna / Wrist
    for side in ("L", "R"):
        fv = f"ValveBiped.Bip01_{side}_Forearm"
        hv = f"ValveBiped.Bip01_{side}_Hand"
        pos_new[f"ValveBiped.Bip01_{side}_Ulna"] = 0.5 * (pos_new[fv] + pos_new[hv])
        pos_new[f"ValveBiped.Bip01_{side}_Wrist"] = pos_new[hv].copy()
        for suf in ("Ulna", "Wrist"):
            nm = f"ValveBiped.Bip01_{side}_{suf}"
            rig_world[nm] = make_transform(zoey_world[nm][:3, :3], pos_new[nm])

    # 其余 Zoey 武器辅助骨按 Zoey 局部关系填充
    for b in vb68:
        nm = b["name"]
        if nm in rig_world:
            continue
        par = b["parent"]
        rig_world[nm] = rig_world[par] @ b["local_mat"]
        pos_new[nm] = rig_world[nm][:3, 3].copy()

    # -----------------------------------------------------------------------
    # 2.2 构建 58 根二级骨精确世界坐标（全部裙根骨设与 Pelvis 相同旋转即局部归零 R'_B = I！）
    # -----------------------------------------------------------------------
    eye3 = np.eye(3, dtype=np.float64)
    R_pelvis = rig_world["ValveBiped.Bip01_Pelvis"][:3, :3]
    sec_world: dict[str, np.ndarray] = {}

    def xform(M: np.ndarray, pt: np.ndarray) -> np.ndarray:
        return (M @ np.append(pt, 1.0))[:3]

    # 1) 共享 10 链三层大蓬裙 30 骨 (root 局部旋转直接归零 = R_pelvis，天然 tr0=+3.00 免疫反半球翻号！)
    for c in range(10):
        p_r = 0.5 * (p_s1(f"内裙_0_{c}") + p_s1(f"外裙_0_{c}"))
        p_m = 0.5 * (p_s1(f"内裙_4_{c}") + p_s1(f"外裙_4_{c}"))
        p_h = 0.5 * (p_s1(f"内裙_8_{c}") + p_s1(f"外裙_8_{c}"))
        sec_world[f"lty_skirt_{c:02d}_root"] = make_transform(R_pelvis.copy(), p_r)
        sec_world[f"lty_skirt_{c:02d}_mid"] = make_transform(eye3, p_m)
        sec_world[f"lty_skirt_{c:02d}_hem"] = make_transform(eye3, p_h)

    # 2) 双马尾长发 8 骨 (4x2)
    tw_rows = (0, 4, 8, 11)
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        for idx, r in enumerate(tw_rows):
            sec_world[f"lty_twintail_{s_en}_{idx}"] = make_transform(eye3, p_s1(f"{s_jp}髪_{r}_1"))

    # 3) 左右前侧长鬓发 6 骨 (3x2)
    sh_rows = (0, 5, 10)
    for s_en, s_jp in (("l", "左"), ("r", "右")):
        for idx, r in enumerate(sh_rows):
            sec_world[f"lty_sidehair_{s_en}_{idx}"] = make_transform(eye3, p_s1(f"{s_jp}鬓髪_{r}_1"))

    # 4) 前刘海 & 侧鬓 3 骨
    sec_world["lty_bang_m"] = make_transform(eye3, p_s1("前髪２"))
    sec_world["lty_bang_l"] = make_transform(eye3, p_s1("前髪３"))
    sec_world["lty_bang_r"] = make_transform(eye3, p_s1("前髪１"))

    # 5) 后背 & 脖颈对称主丝带 4 骨 (左=+X: d, 右=-X: c)
    sec_world["lty_backrib_l"] = make_transform(eye3, p_s1("后背丝带d_0_1"))
    sec_world["lty_backrib_r"] = make_transform(eye3, p_s1("后背丝带c_0_1"))
    sec_world["lty_neckrib_l"] = make_transform(eye3, p_s1("脖颈丝带d_0_1"))
    sec_world["lty_neckrib_r"] = make_transform(eye3, p_s1("脖颈丝带c_0_1"))

    # 6) 精灵大翅膀 2 骨 (左=+X: M-新規ボーン1, 右=-X: 新規ボーン1)
    sec_world["lty_wing_l"] = make_transform(eye3, p_s1("M-新規ボーン1"))
    sec_world["lty_wing_r"] = make_transform(eye3, p_s1("新規ボーン1"))

    # 7) 3 只空中漂浮蝴蝶 3 骨
    sec_world["lty_bfly_a"] = make_transform(eye3, p_s1("蝴蝶a"))
    sec_world["lty_bfly_b"] = make_transform(eye3, p_s1("蝴蝶b"))
    sec_world["lty_bfly_c"] = make_transform(eye3, p_s1("蝴蝶c"))

    # 8) 左右手腕垂丝带 2 骨 (枢轴随前臂 M_mid 刚性变换至 A-Pose 手腕处！)
    sec_world["lty_wrib_l"] = make_transform(eye3, xform(skin_delta_by_pmx["左ひじ"], p_s1("左手丝带_0_1")))
    sec_world["lty_wrib_r"] = make_transform(eye3, xform(skin_delta_by_pmx["右ひじ"], p_s1("右手丝带_0_1")))

    assert len(sec_world) == 58, f"Expected 58 sec_world bones, got {len(sec_world)}"
    rig_world.update(sec_world)
    return rig_world, skin_delta_by_pmx


# ---------------------------------------------------------------------------
# 3. 725 原始 PMX 骨 (607 有权重骨) -> 128 目标骨全覆盖精确权重映射器（0 遗漏断言！）
# ---------------------------------------------------------------------------
def build_bone_weight_mapper(pmx_bones: list[dict], rig_world: dict, bi_raw: np.ndarray, bw_raw: np.ndarray, kept_vis: np.ndarray):
    z_pel = rig_world["ValveBiped.Bip01_Pelvis"][2, 3]
    z_sp = rig_world["ValveBiped.Bip01_Spine"][2, 3]
    z_sp1 = rig_world["ValveBiped.Bip01_Spine1"][2, 3]
    z_sp2 = rig_world["ValveBiped.Bip01_Spine2"][2, 3]
    z_sp4 = rig_world["ValveBiped.Bip01_Spine4"][2, 3]

    forearm_axes = {
        "L": (rig_world["ValveBiped.Bip01_L_Forearm"][:3, 3], rig_world["ValveBiped.Bip01_L_Hand"][:3, 3]),
        "R": (rig_world["ValveBiped.Bip01_R_Forearm"][:3, 3], rig_world["ValveBiped.Bip01_R_Hand"][:3, 3]),
    }

    forearm_l_set = {"左ひじ", "左手捩", "左手捩1", "左手捩2", "左手捩3"}
    forearm_r_set = {"右ひじ", "右手捩", "右手捩1", "右手捩2", "右手捩3"}
    torso_set = {"下半身", "上半身", "上半身2"}

    # 共享 10 链裙摆弧长平滑分配表 (r=0..11) — 针对洛天依三层大蓬裙几何与 1D 光滑 VRD 专属适配：
    # 减小腰口 r=0 Pelvis 死锁占比至 0.20，r=1..2 由丝滑 1D VRD 与轻盈 mid 协同护膝不塌陷，
    # r=3..11 平滑展开至 mid/hem 呈现薄纱柔顺飘动！
    def skirt_blend(c: int, r: int) -> list[tuple[str, float]]:
        rt = f"lty_skirt_{c:02d}_root"
        md = f"lty_skirt_{c:02d}_mid"
        hm = f"lty_skirt_{c:02d}_hem"
        table = {
            0: [("ValveBiped.Bip01_Pelvis", 0.20), (rt, 0.80)],
            1: [(rt, 0.65), (md, 0.35)],
            2: [(rt, 0.35), (md, 0.65)],
            3: [(rt, 0.10), (md, 0.90)],
            4: [(md, 0.90), (hm, 0.10)],
            5: [(md, 0.65), (hm, 0.35)],
            6: [(md, 0.35), (hm, 0.65)],
            7: [(md, 0.12), (hm, 0.88)],
        }
        return table.get(r, [(hm, 1.00)])

    # 双马尾 15 节 (r=0..14) -> 4 节锁长飘骨平滑分配
    def twintail_blend(side: str, r: int) -> list[tuple[str, float]]:
        b0, b1, b2, b3 = (f"lty_twintail_{side}_{i}" for i in range(4))
        table = {
            0: [("ValveBiped.Bip01_Head1", 0.20), (b0, 0.80)],
            1: [(b0, 1.00)],
            2: [(b0, 0.80), (b1, 0.20)],
            3: [(b0, 0.40), (b1, 0.60)],
            4: [(b1, 1.00)],
            5: [(b1, 0.80), (b2, 0.20)],
            6: [(b1, 0.50), (b2, 0.50)],
            7: [(b1, 0.20), (b2, 0.80)],
            8: [(b2, 1.00)],
            9: [(b2, 0.70), (b3, 0.30)],
            10: [(b2, 0.35), (b3, 0.65)],
        }
        return table.get(r, [(b3, 1.00)])

    # 前侧长鬓发 15 节 (r=0..14) -> 3 节锁长飘骨平滑分配
    def sidehair_blend(side: str, r: int) -> list[tuple[str, float]]:
        b0, b1, b2 = (f"lty_sidehair_{side}_{i}" for i in range(3))
        table = {
            0: [("ValveBiped.Bip01_Head1", 0.25), (b0, 0.75)],
            1: [(b0, 1.00)],
            2: [(b0, 0.85), (b1, 0.15)],
            3: [(b0, 0.55), (b1, 0.45)],
            4: [(b0, 0.25), (b1, 0.75)],
            5: [(b1, 1.00)],
            6: [(b1, 0.85), (b2, 0.15)],
            7: [(b1, 0.60), (b2, 0.40)],
            8: [(b1, 0.35), (b2, 0.65)],
            9: [(b1, 0.15), (b2, 0.85)],
        }
        return table.get(r, [(b2, 1.00)])

    direct_map: dict[str, list[tuple[str, float]]] = {}

    # 静态精确表
    static_tbl = {
        "首": [("ValveBiped.Bip01_Neck1", 1.0)],
        "頭": [("ValveBiped.Bip01_Head1", 1.0)],
        "左目": [("ValveBiped.Bip01_Head1", 1.0)],
        "右目": [("ValveBiped.Bip01_Head1", 1.0)],
        "左目戻": [("ValveBiped.Bip01_Head1", 1.0)],
        "右目戻": [("ValveBiped.Bip01_Head1", 1.0)],
        "舌１": [("ValveBiped.Bip01_Head1", 1.0)],
        "舌２": [("ValveBiped.Bip01_Head1", 1.0)],
        "舌３": [("ValveBiped.Bip01_Head1", 1.0)],
        "左肩": [("ValveBiped.Bip01_L_Clavicle", 1.0)],
        "右肩": [("ValveBiped.Bip01_R_Clavicle", 1.0)],
        "左腕": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩1": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩2": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "左腕捩3": [("ValveBiped.Bip01_L_UpperArm", 1.0)],
        "右腕": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩1": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩2": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "右腕捩3": [("ValveBiped.Bip01_R_UpperArm", 1.0)],
        "左手首": [("ValveBiped.Bip01_L_Hand", 1.0)],
        "右手首": [("ValveBiped.Bip01_R_Hand", 1.0)],
        "左足": [("ValveBiped.Bip01_L_Thigh", 1.0)],
        "左足D": [("ValveBiped.Bip01_L_Thigh", 1.0)],
        "左足補": [("ValveBiped.Bip01_Pelvis", 0.50), ("ValveBiped.Bip01_L_Thigh", 0.50)],
        "左ひざ": [("ValveBiped.Bip01_L_Calf", 1.0)],
        "左ひざD": [("ValveBiped.Bip01_L_Calf", 1.0)],
        "左足首": [("lty_foot_l", 1.0)],
        "左足首D": [("lty_foot_l", 1.0)],
        "左つま先": [("lty_foot_l", 1.0)],
        "右足": [("ValveBiped.Bip01_R_Thigh", 1.0)],
        "右足D": [("ValveBiped.Bip01_R_Thigh", 1.0)],
        "右足補": [("ValveBiped.Bip01_Pelvis", 0.50), ("ValveBiped.Bip01_R_Thigh", 0.50)],
        "右ひざ": [("ValveBiped.Bip01_R_Calf", 1.0)],
        "右ひざD": [("ValveBiped.Bip01_R_Calf", 1.0)],
        "右足首": [("lty_foot_r", 1.0)],
        "右足首D": [("lty_foot_r", 1.0)],
        "右つま先": [("lty_foot_r", 1.0)],
        # 翅膀 & 3 空中浮蝶
        "M-新規ボーン1": [("lty_wing_l", 1.0)],
        "M-新規ボーン2": [("lty_wing_l", 1.0)],
        "新規ボーン1": [("lty_wing_r", 1.0)],
        "新規ボーン2": [("lty_wing_r", 1.0)],
        "蝴蝶a": [("lty_bfly_a", 1.0)],
        "蝴蝶b": [("lty_bfly_b", 1.0)],
        "蝴蝶c": [("lty_bfly_c", 1.0)],
        # 前刘海 & 侧鬓
        "前髪２": [("ValveBiped.Bip01_Head1", 0.25), ("lty_bang_m", 0.75)],
        "前髪２_２": [("lty_bang_m", 1.0)],
        "前髪３": [("ValveBiped.Bip01_Head1", 0.25), ("lty_bang_l", 0.75)],
        "前髪３_２": [("lty_bang_l", 1.0)],
        "左もみあげ１": [("ValveBiped.Bip01_Head1", 0.30), ("lty_bang_l", 0.70)],
        "左もみあげ２": [("lty_bang_l", 1.0)],
        "前髪１": [("ValveBiped.Bip01_Head1", 0.25), ("lty_bang_r", 0.75)],
        "前髪１_２": [("lty_bang_r", 1.0)],
        "右もみあげ１": [("ValveBiped.Bip01_Head1", 0.30), ("lty_bang_r", 0.70)],
        "右もみあげ２": [("lty_bang_r", 1.0)],
        "髪饰0w0_00": [("lty_bang_r", 1.0)],
        "髪饰0w0_01": [("lty_bang_r", 1.0)],
        # 后脑呆毛/碎发归头骨防穿背
        "左前アホ毛": [("ValveBiped.Bip01_Head1", 1.0)],
        "左前アホ毛_２": [("ValveBiped.Bip01_Head1", 1.0)],
        "左中アホ毛": [("ValveBiped.Bip01_Head1", 1.0)],
        "右中アホ毛": [("ValveBiped.Bip01_Head1", 1.0)],
    }
    direct_map.update(static_tbl)

    # 五指 30 骨
    fmap = [
        ("親指０", "親指１", "親指２"),
        ("人指１", "人指２", "人指３"),
        ("中指１", "中指２", "中指３"),
        ("薬指１", "薬指２", "薬指３"),
        ("小指１", "小指２", "小指３"),
    ]
    for side, jp in (("L", "左"), ("R", "右")):
        for d, (s0, s1, s2) in enumerate(fmap):
            direct_map[f"{jp}{s0}"] = [(f"ValveBiped.Bip01_{side}_Finger{d}", 1.0)]
            direct_map[f"{jp}{s1}"] = [(f"ValveBiped.Bip01_{side}_Finger{d}1", 1.0)]
            direct_map[f"{jp}{s2}"] = [(f"ValveBiped.Bip01_{side}_Finger{d}2", 1.0)]

    # 规则匹配全部其余有权重骨（严查 0 遗漏！）
    re_skirt = re.compile(r"^(?:内裙|外裙)_(\d+)_(\d+)$")
    re_hair = re.compile(r"^(左|右)髪_(\d+)_1$")
    re_shair = re.compile(r"^(左|右)鬓髪_(\d+)_1$")
    re_tw_rib = re.compile(r"^(左|右)马尾丝带([abcd])_(\d+)(?:_1)?$")
    re_wrib = re.compile(r"^(左|右)手丝带_(\d+)_1$")
    re_backrib = re.compile(r"^后背丝带([cd])_(\d+)_1$")
    re_neckrib = re.compile(r"^脖颈丝带([cd])_(\d+)_1$")

    for b in pmx_bones:
        nm = b["name_jp"]
        if nm in direct_map or nm in forearm_l_set or nm in forearm_r_set or nm in torso_set:
            continue
        m = re_skirt.match(nm)
        if m:
            r, c = int(m.group(1)), int(m.group(2))
            direct_map[nm] = skirt_blend(c, r)
            continue
        m = re_hair.match(nm)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            direct_map[nm] = twintail_blend(side, int(m.group(2)))
            continue
        m = re_shair.match(nm)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            direct_map[nm] = sidehair_blend(side, int(m.group(2)))
            continue
        m = re_tw_rib.match(nm)
        if m:
            # 纠偏暗雷 #3：左马尾丝带强制归左马尾链，不再错挂右马尾！
            side = "l" if m.group(1) == "左" else "r"
            tag = m.group(2)
            seg = int(m.group(3))
            if tag in ("a", "b") or seg <= 2:
                direct_map[nm] = [(f"lty_twintail_{side}_0", 1.0)]
            elif seg <= 5:
                direct_map[nm] = [(f"lty_twintail_{side}_0", 0.50), (f"lty_twintail_{side}_1", 0.50)]
            else:
                direct_map[nm] = [(f"lty_twintail_{side}_1", 1.0)]
            continue
        m = re_wrib.match(nm)
        if m:
            side = "l" if m.group(1) == "左" else "r"
            wb = f"ValveBiped.Bip01_{side.upper()}_Wrist"
            rb = f"lty_wrib_{side}"
            seg = int(m.group(2))
            direct_map[nm] = [(wb, 0.35), (rb, 0.65)] if seg == 0 else [(rb, 1.0)]
            continue
        m = re_backrib.match(nm)
        if m:
            side = "l" if m.group(1) == "d" else "r"
            seg = int(m.group(2))
            rb = f"lty_backrib_{side}"
            direct_map[nm] = [("ValveBiped.Bip01_Spine4", 0.35), (rb, 0.65)] if seg == 0 else [(rb, 1.0)]
            continue
        m = re_neckrib.match(nm)
        if m:
            # 纠偏暗雷 #3：脖颈丝带 c/d 统一挂于 Spine4 下对称飘动！
            side = "l" if m.group(1) == "d" else "r"
            seg = int(m.group(2))
            rb = f"lty_neckrib_{side}"
            direct_map[nm] = [("ValveBiped.Bip01_Spine4", 0.35), (rb, 0.65)] if seg == 0 else [(rb, 1.0)]
            continue
        # 其余头部/颈胸装饰静态贴合主骨
        if nm.startswith(("八字鬓", "左鬓_", "右鬓_", "中髪", "Bow", "M-Bow", "頭丝带", "左耳坠", "右耳坠", "後ろ髪")):
            direct_map[nm] = [("ValveBiped.Bip01_Head1", 1.0)]
            continue
        if nm.startswith(("项链", "脖颈丝带a", "脖颈丝带b", "后背丝带a", "后背丝带b")):
            direct_map[nm] = [("ValveBiped.Bip01_Spine4", 1.0)]
            continue

    # 严格断言：全部在保留材质中有权重的 PMX 骨 100% 命中映射！
    used_bids = set()
    for k in range(4):
        bs = bi_raw[kept_vis, k]
        ws = bw_raw[kept_vis, k]
        for bid in bs[(bs >= 0) & (ws > 1e-5)]:
            used_bids.add(int(bid))
    unmapped = []
    for bid in sorted(used_bids):
        nm = pmx_bones[bid]["name_jp"]
        if nm not in direct_map and nm not in forearm_l_set and nm not in forearm_r_set and nm not in torso_set:
            unmapped.append((bid, nm))
    assert not unmapped, f"Unmapped weighted PMX bones ({len(unmapped)}): {unmapped[:20]}"
    print(f"  [Bone Map] 100% of {len(used_bids)} weighted PMX bones explicitly mapped to 128 target bones!")

    pmx_names = [b["name_jp"] for b in pmx_bones]

    def map_vertex_weights(v_pos: np.ndarray, bis: np.ndarray, bws: np.ndarray, is_skirt_mat: bool = False) -> list[tuple[str, float]]:
        agg = defaultdict(float)
        fa_tot_l = 0.0
        fa_tot_r = 0.0
        torso_tot = 0.0
        for k in range(4):
            w = float(bws[k])
            bid = int(bis[k])
            if w <= 1e-6 or bid < 0:
                continue
            bn = pmx_names[bid]
            if bn in torso_set:
                if is_skirt_mat:
                    # 消除腰际裙口 Spine1 vs Pelvis/skirt_root 断崖：裙口顶点统一锚定至 Pelvis
                    agg["ValveBiped.Bip01_Pelvis"] += w
                else:
                    torso_tot += w
                continue
            if bn in forearm_l_set:
                fa_tot_l += w
                continue
            if bn in forearm_r_set:
                fa_tot_r += w
                continue
            for dst_b, frac in direct_map[bn]:
                agg[dst_b] += w * frac

        # 前臂旋前平滑分流（最多相邻 2 骨）
        for side, f_tot in (("L", fa_tot_l), ("R", fa_tot_r)):
            if f_tot <= 1e-6:
                continue
            p_s, p_e = forearm_axes[side]
            ax = p_e - p_s
            t = float(np.clip(np.dot(v_pos - p_s, ax) / (float(np.dot(ax, ax)) + 1e-12), 0.0, 1.0))
            fb = f"ValveBiped.Bip01_{side}_Forearm"
            ub = f"ValveBiped.Bip01_{side}_Ulna"
            wb = f"ValveBiped.Bip01_{side}_Wrist"
            if t <= 0.25:
                agg[fb] += f_tot
            elif t < 0.62:
                a = (t - 0.25) / 0.37
                agg[fb] += f_tot * (1.0 - a)
                agg[ub] += f_tot * a
            elif t < 0.92:
                a = (t - 0.62) / 0.30
                agg[ub] += f_tot * (1.0 - a)
                agg[wb] += f_tot * a
            else:
                agg[wb] += f_tot

        # 躯干按空间 Z 连续平滑展开到 Pelvis / Spine / Spine1 / Spine2 / Spine4
        if torso_tot > 1e-6:
            z = float(v_pos[2])
            if z <= z_pel + 0.3:
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot
            elif z <= z_sp:
                a = (z - (z_pel + 0.3)) / max(z_sp - (z_pel + 0.3), 1e-4)
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot * (1.0 - a)
                agg["ValveBiped.Bip01_Spine"] += torso_tot * a
            elif z <= z_sp1:
                a = (z - z_sp) / max(z_sp1 - z_sp, 1e-4)
                agg["ValveBiped.Bip01_Spine"] += torso_tot * (1.0 - a)
                agg["ValveBiped.Bip01_Spine1"] += torso_tot * a
            elif z <= z_sp2:
                a = (z - z_sp1) / max(z_sp2 - z_sp1, 1e-4)
                agg["ValveBiped.Bip01_Spine1"] += torso_tot * (1.0 - a)
                agg["ValveBiped.Bip01_Spine2"] += torso_tot * a
            elif z <= z_sp4:
                a = (z - z_sp2) / max(z_sp4 - z_sp2, 1e-4)
                agg["ValveBiped.Bip01_Spine2"] += torso_tot * (1.0 - a)
                agg["ValveBiped.Bip01_Spine4"] += torso_tot * a
            else:
                agg["ValveBiped.Bip01_Spine4"] += torso_tot

        items = sorted(((b, w) for b, w in agg.items() if w > 1e-6), key=lambda x: (-x[1], x[0]))[:3]
        tot = sum(w for _, w in items)
        if tot <= 1e-6:
            return [("ValveBiped.Bip01_Pelvis", 1.0)]
        return [(b, w / tot) for b, w in items]

    return map_vertex_weights


# ---------------------------------------------------------------------------
# 4. 内裤 [13] パンツ 100% 皮肤重心权重同步 + 8 极限姿态防穿模
# ---------------------------------------------------------------------------
def build_pose_deltas(world_bind: dict[str, np.ndarray], rot_l: list, rot_r: list) -> dict[str, np.ndarray]:
    deltas = {bn: np.eye(4, dtype=np.float64) for bn in world_bind}
    for side, rots in (("L", rot_l), ("R", rot_r)):
        th = f"ValveBiped.Bip01_{side}_Thigh"
        piv = world_bind[th][:3, 3]
        R = np.eye(3, dtype=np.float64)
        for ax, deg in rots:
            R = axis_angle_mat(np.array(ax, dtype=np.float64), math.radians(deg)) @ R
        M = make_transform(R, piv - R @ piv)
        for bn in (
            f"ValveBiped.Bip01_{side}_Thigh",
            f"ValveBiped.Bip01_{side}_Calf",
            f"ValveBiped.Bip01_{side}_Foot",
            f"ValveBiped.Bip01_{side}_Toe0",
            f"lty_foot_{side.lower()}",
        ):
            if bn in deltas:
                deltas[bn] = M
    return deltas


def fix_pantsu_fit_and_audit(
    pos_all: np.ndarray,
    nrm_all: np.ndarray,
    links_all: list[list[tuple[str, float]]],
    tris_raw: np.ndarray,
    tmi_raw: np.ndarray,
    world_bind: dict[str, np.ndarray],
    min_clearance: float = 0.095,
) -> dict:
    """对 [13] パンツ 执行 100% 皮肤重心权重同步 + 8 极限姿态投影梯度上升外推，强制 0 穿模断言。"""
    p_lf = world_bind["lty_foot_l"][:3, 3]
    p_rf = world_bind["lty_foot_r"][:3, 3]
    D_chk = build_pose_deltas(
        world_bind,
        [((0, 1, 0), -20), ((1, 0, 0), -80)],
        [((0, 1, 0), +20), ((1, 0, 0), -80)],
    )
    lf2 = (D_chk["ValveBiped.Bip01_L_Thigh"] @ np.append(p_lf, 1.0))[:3]
    rf2 = (D_chk["ValveBiped.Bip01_R_Thigh"] @ np.append(p_rf, 1.0))[:3]
    assert lf2[1] < p_lf[1] - 15.0 and lf2[0] > p_lf[0] + 3.0 and lf2[2] > p_lf[2] + 12.0
    assert rf2[1] < p_rf[1] - 15.0 and rf2[0] < p_rf[0] - 3.0 and rf2[2] > p_rf[2] + 12.0

    p_tris = tris_raw[tmi_raw == 13]
    b_tris = tris_raw[tmi_raw == 10]
    p_vis = np.unique(p_tris)
    pz_min, pz_max = float(pos_all[p_vis, 2].min()), float(pos_all[p_vis, 2].max())
    z_lo, z_hi = pz_min - 4.0, pz_max + 4.0
    z_mid = 0.5 * (pz_min + pz_max)

    body_tris_data = []
    body_tri_centers = []
    body_tri_fn = []
    for a_i, b_i, c_i in b_tris:
        vp = [pos_all[int(v)] for v in (a_i, b_i, c_i)]
        vn = [nrm_all[int(v)] for v in (a_i, b_i, c_i)]
        vl = [links_all[int(v)] for v in (a_i, b_i, c_i)]
        cent = (vp[0] + vp[1] + vp[2]) / 3.0
        if z_lo <= cent[2] <= z_hi and abs(cent[0]) < 9.0:
            fn = np.cross(vp[1] - vp[0], vp[2] - vp[0])
            vn_avg = vn[0] + vn[1] + vn[2]
            if float(np.dot(fn, vn_avg)) < 0:
                body_tris_data.append((vp[0], vp[2], vp[1], vn[0], vn[2], vn[1], vl[0], vl[2], vl[1]))
                fn = -fn
            else:
                body_tris_data.append((vp[0], vp[1], vp[2], vn[0], vn[1], vn[2], vl[0], vl[1], vl[2]))
            body_tri_fn.append(fn / max(float(np.linalg.norm(fn)), 1e-10))
            body_tri_centers.append(cent)
    body_tri_centers = np.array(body_tri_centers, dtype=np.float64)

    key_to_vis = defaultdict(list)
    key_to_pos = {}
    key_to_old_lks = {}
    for vi in p_vis:
        vi = int(vi)
        key = (round(float(pos_all[vi, 0]), 4), round(float(pos_all[vi, 1]), 4), round(float(pos_all[vi, 2]), 4))
        key_to_vis[key].append(vi)
        if key not in key_to_pos:
            key_to_pos[key] = pos_all[vi].copy()
            key_to_old_lks[key] = links_all[vi]
    keys_list = sorted(key_to_pos.keys())

    def bind_closest(pt: np.ndarray):
        d2c = np.sum((body_tri_centers - pt) ** 2, axis=1)
        cand = np.argpartition(d2c, min(28, len(d2c) - 1))[:28]
        bd2, bq, bb, bci = 1e18, None, None, -1
        for ci in cand:
            a, b, c = body_tris_data[ci][:3]
            q, bary, d2 = closest_point_on_triangle(pt, a, b, c)
            if d2 < bd2:
                bd2, bq, bb, bci = d2, q, bary, ci
        return bq, bb, bci, float(np.dot(pt - bq, body_tri_fn[bci]))

    def sanitize_outward(pt: np.ndarray, n: np.ndarray) -> np.ndarray:
        v = n.copy()
        if abs(pt[0]) < 1.2 and (abs(pt[0]) < 0.25 or pt[0] * v[0] < 0.0):
            v[0] = 0.0
        vn = float(np.linalg.norm(v))
        if vn < 1e-8:
            v = np.array([0.0, pt[1], pt[2] - z_mid], dtype=np.float64)
            vn = float(np.linalg.norm(v))
        return v / max(vn, 1e-8)

    new_pos_by_key = {}
    new_lks_by_key = {}
    before_pen_bind = 0
    for key in keys_list:
        pt = key_to_pos[key]
        bq, bb, bci, sd0 = bind_closest(pt)
        if sd0 < 0.0:
            before_pen_bind += 1
        a, b, c, vna, vnb, vnc, la, lb, lc = body_tris_data[bci]
        ns = bb[0] * vna + bb[1] * vnb + bb[2] * vnc
        fnu = body_tri_fn[bci]
        raw_n = fnu if float(np.linalg.norm(ns)) < 1e-9 or float(np.dot(ns, fnu)) < 0.2 else ns / float(np.linalg.norm(ns))
        n_out = sanitize_outward(pt, raw_n)

        w_acc = defaultdict(float)
        for bw_i, lks in zip(bb, (la, lb, lc)):
            for bn, w in lks:
                w_acc[bn] += bw_i * w
        top3 = sorted(w_acc.items(), key=lambda x: (-x[1], x[0]))[:3]
        tot = sum(w for _, w in top3)
        sync_lks = [(bn, w / tot) for bn, w in top3 if w / tot > 1e-6]
        tot2 = sum(w for _, w in sync_lks)
        sync_lks = [(bn, w / tot2) for bn, w in sync_lks]

        p_cur = pt.copy()
        for _ in range(8):
            _, _, ci2, sd_f = bind_closest(p_cur)
            if sd_f >= min_clearance:
                break
            d_push = sanitize_outward(p_cur, 0.5 * n_out + 0.5 * body_tri_fn[ci2])
            denom = max(0.35, float(np.dot(d_push, body_tri_fn[ci2])))
            step = min(0.06, (min_clearance - sd_f) / denom)
            p_cur = p_cur + step * d_push

        new_pos_by_key[key] = p_cur
        new_lks_by_key[key] = sync_lks

    test_poses = [
        ("BindPose", [], []),
        ("IdleStepL", [((0, 1, 0), -10), ((1, 0, 0), -20)], [((0, 1, 0), +5), ((1, 0, 0), +10)]),
        ("IdleStepR", [((0, 1, 0), -5), ((1, 0, 0), +10)], [((0, 1, 0), +10), ((1, 0, 0), -20)]),
        ("RunStrideL", [((0, 1, 0), -8), ((1, 0, 0), -50)], [((1, 0, 0), +30)]),
        ("RunStrideR", [((1, 0, 0), +30)], [((0, 1, 0), +8), ((1, 0, 0), -50)]),
        ("DeepCrouch", [((0, 1, 0), -20), ((1, 0, 0), -80)], [((0, 1, 0), +20), ((1, 0, 0), -80)]),
        ("NarrowStand", [((0, 1, 0), +4), ((1, 0, 0), -15)], [((0, 1, 0), -3), ((1, 0, 0), +5)]),
        ("HighLiftL", [((0, 1, 0), -12), ((1, 0, 0), -90)], []),
    ]

    pose_cache = []
    for pname, rl, rr in test_poses:
        D = build_pose_deltas(world_bind, rl, rr)

        def skp(pt, lks, _D=D):
            M = np.zeros((4, 4), dtype=np.float64)
            for bn, w in lks:
                M += w * _D[bn]
            return (M @ np.append(pt, 1.0))[:3]

        ba, bb_l, bc, bn_l, bcen = [], [], [], [], []
        for a0, b0, c0, _, _, _, la, lb, lc in body_tris_data:
            a, b, c = skp(a0, la), skp(b0, lb), skp(c0, lc)
            fn = np.cross(b - a, c - a)
            n = float(np.linalg.norm(fn))
            if n < 1e-10:
                continue
            ba.append(a); bb_l.append(b); bc.append(c); bn_l.append(fn / n); bcen.append((a + b + c) / 3.0)
        pose_cache.append((pname, D, ba, bb_l, bc, bn_l, np.array(bcen, dtype=np.float64)))

    # 8 姿态投影梯度上升外推
    target_dyn_clr = 0.055
    for _it in range(28):
        moved = 0
        for key in keys_list:
            p0 = new_pos_by_key[key]
            lks = new_lks_by_key[key]
            worst_sd = 999.0
            worst_dir_bind = None
            for _, D, ba, bb_l, bc, bn_l, bcen in pose_cache:
                M = np.zeros((4, 4), dtype=np.float64)
                for bn, w in lks:
                    M += w * D[bn]
                p = (M @ np.append(p0, 1.0))[:3]
                d2c = np.sum((bcen - p) ** 2, axis=1)
                cand = np.argpartition(d2c, min(28, len(d2c) - 1))[:28]
                bd2, bq, bci = 1e18, None, -1
                for ci in cand:
                    q, _, d2 = closest_point_on_triangle(p, ba[ci], bb_l[ci], bc[ci])
                    if d2 < bd2:
                        bd2, bq, bci = d2, q, ci
                sd = float(np.dot(p - bq, bn_l[bci]))
                if sd < worst_sd:
                    worst_sd = sd
                    n_bind = np.linalg.inv(M[:3, :3]) @ bn_l[bci]
                    worst_dir_bind = sanitize_outward(p0, n_bind)
            if worst_sd < target_dyn_clr and worst_dir_bind is not None:
                step = min(0.06, max(0.008, (target_dyn_clr - worst_sd) * 1.25))
                new_pos_by_key[key] = p0 + step * worst_dir_bind
                moved += 1
        if moved == 0:
            break

    # 终审 8 姿态零穿模
    pose_report = {}
    for pname, D, ba, bb_l, bc, bn_l, bcen in pose_cache:
        pen = 0
        min_sd = 999.0
        for key in keys_list:
            p0 = new_pos_by_key[key]
            lks = new_lks_by_key[key]
            M = np.zeros((4, 4), dtype=np.float64)
            for bn, w in lks:
                M += w * D[bn]
            p = (M @ np.append(p0, 1.0))[:3]
            d2c = np.sum((bcen - p) ** 2, axis=1)
            cand = np.argpartition(d2c, min(24, len(d2c) - 1))[:24]
            bd2, bq, bci = 1e18, None, -1
            for ci in cand:
                q, _, d2 = closest_point_on_triangle(p, ba[ci], bb_l[ci], bc[ci])
                if d2 < bd2:
                    bd2, bq, bci = d2, q, ci
            sd = float(np.dot(p - bq, bn_l[bci]))
            min_sd = min(min_sd, sd)
            if sd < 0.0:
                pen += 1
        pose_report[pname] = {"after_pen": pen, "min_sd": round(min_sd, 4)}
        assert pen == 0, f"Pantsu residual penetration in {pname}: pen={pen}, min_sd={min_sd:.4f}"

    # 写回
    for key, vis in key_to_vis.items():
        for vi in vis:
            pos_all[vi] = new_pos_by_key[key]
            links_all[vi] = list(new_lks_by_key[key])

    print(f"  [Pantsu 8-Pose Anti-Clipping] bind_pen {before_pen_bind} -> 0 across all 8 poses! min_sd={min(v['min_sd'] for v in pose_report.values()):+.4f}\"")
    return {"before_bind_pen": before_pen_bind, "unique_verts": len(keys_list), "poses": pose_report}


# ---------------------------------------------------------------------------
# 5. 写出 SMD / VTA / DefineBones / Physics / QC 工具
# ---------------------------------------------------------------------------
def write_skeleton_smd_lines(nodes_list: list[tuple[int, str, int]], world_mats: dict[str, np.ndarray]) -> list[str]:
    id_to_name = {i: n for i, n, _ in nodes_list}
    lines = ["version 1", "nodes"]
    for idx, name, par in nodes_list:
        lines.append(f'{idx} "{name}" {par}')
    lines.extend(["end", "skeleton", "time 0"])
    for idx, name, par in nodes_list:
        M_cur = world_mats[name]
        M_loc = (np.linalg.inv(world_mats[id_to_name[par]]) @ M_cur) if par >= 0 else M_cur
        p = M_loc[:3, 3]
        r = mat_to_euler(M_loc[:3, :3])
        lines.append(f"{idx} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}")
    lines.append("end")
    return lines


def write_mesh_smd(
    path: Path,
    nodes_list: list[tuple[int, str, int]],
    world_mats: dict[str, np.ndarray],
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    links: list[list[tuple[str, float]]],
    tris: list[tuple[str, tuple[int, int, int]]],
) -> None:
    name_to_id = {n: i for i, n, _ in nodes_list}
    lines = write_skeleton_smd_lines(nodes_list, world_mats)
    lines.append("triangles")
    for mname, (v0, v1, v2) in tris:
        lines.append(mname)
        for vi in (v0, v1, v2):
            p = pos[vi]
            n = nrm[vi]
            u = uv[vi]
            lks = links[vi]
            b0 = name_to_id[lks[0][0]]
            link_str = f"{len(lks)} " + " ".join(f"{name_to_id[bn]} {w:.6f}" for bn, w in lks)
            lines.append(
                f"{b0} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{n[0]:.6f} {n[1]:.6f} {n[2]:.6f} "
                f"{float(u[0]):.6f} {float(u[1]):.6f} {link_str}"
            )
    lines.append("end")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_vta(path: Path, nodes_list: list[tuple[int, str, int]], world_mats: dict[str, np.ndarray], vta_frames: list) -> None:
    lines = write_skeleton_smd_lines(nodes_list, world_mats)
    assert lines[-1] == "end"
    lines.pop()
    for fidx, _, _, _ in vta_frames:
        if fidx > 0:
            lines.append(f"time {fidx}")
    lines.append("end")
    lines.append("vertexanimation")
    base_pos = vta_frames[0][2]
    for fidx, _, fpos, fnorm in vta_frames:
        lines.append(f"time {fidx}")
        for vi in range(len(fpos)):
            if fidx == 0 or float(np.sum((fpos[vi] - base_pos[vi]) ** 2)) > 1e-10:
                p = fpos[vi]
                n = fnorm[vi]
                lines.append(f"{vi} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    lines.append("end")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_definebones_qci(path: Path, nodes_list: list[tuple[int, str, int]], world_mats: dict[str, np.ndarray]) -> None:
    id_to_name = {i: n for i, n, _ in nodes_list}
    lines = ["// Luotianyi Starry Butterfly Louis 128-bone hierarchy (68 ValveBiped + 2 Remilia Foot IK + 58 Secondary)"]
    for _, name, par in nodes_list:
        M_cur = world_mats[name]
        if par >= 0:
            pname = id_to_name[par]
            M_loc = np.linalg.inv(world_mats[pname]) @ M_cur
        else:
            pname = ""
            M_loc = M_cur
        p = M_loc[:3, 3]
        rx_deg, ry_deg, rz_deg = (math.degrees(x) for x in mat_to_euler(M_loc[:3, :3]))
        lines.append(
            f'$definebone "{name}" "{pname}" '
            f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
            f"{ry_deg:.6f} {rz_deg:.6f} {rx_deg:.6f} 0 0 0 0 0 0"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def adapt_physics_smd(src_phys: Path, dst_phys: Path, target_world: dict[str, np.ndarray]) -> None:
    lines = src_phys.read_text(encoding="utf-8").splitlines()
    n0 = next(i for i, l in enumerate(lines) if l.strip() == "nodes") + 1
    n1 = next(i for i in range(n0, len(lines)) if lines[i].strip() == "end")
    nodes = []
    for ln in lines[n0:n1]:
        if not ln.strip():
            continue
        p = ln.strip().split('"')
        nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    id_to_name = {i: n for i, n, _ in nodes}

    t0 = next(i for i in range(n1, len(lines)) if lines[i].strip() == "time 0") + 1
    t1 = next(i for i in range(t0, len(lines)) if lines[i].strip() == "end")
    orig_loc = {}
    for ln in lines[t0:t1]:
        ps = ln.strip().split()
        if len(ps) < 7:
            continue
        orig_loc[int(ps[0])] = make_transform(
            euler_to_mat(float(ps[4]), float(ps[5]), float(ps[6])),
            np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64),
        )
    orig_world = {}
    for idx, name, par in nodes:
        M_p = orig_world[id_to_name[par]] if par >= 0 else np.eye(4, dtype=np.float64)
        orig_world[name] = M_p @ orig_loc[idx]

    kept_nodes = []
    old_to_new = {}
    for oid, name, par in nodes:
        if name in cfg.DROP_6_ATTACHMENT_BONES:
            continue
        nid = len(kept_nodes)
        old_to_new[oid] = nid
        kept_nodes.append((nid, name, old_to_new[par] if par >= 0 else -1))

    skel_world = dict(orig_world)
    skel_world.update({k: v for k, v in target_world.items() if k in orig_world})
    out = write_skeleton_smd_lines(kept_nodes, skel_world)
    tri_idx = next(i for i in range(t1, len(lines)) if lines[i].strip() == "triangles")
    out.append("triangles")
    for ln in lines[tri_idx + 1 :]:
        parts = ln.strip().split()
        if len(parts) >= 9:
            oid = int(parts[0])
            bname = id_to_name[oid]
            nid = old_to_new[oid]
            if bname in target_world and bname in orig_world:
                p = np.array([float(parts[1]), float(parts[2]), float(parts[3]), 1.0], dtype=np.float64)
                n = np.array([float(parts[4]), float(parts[5]), float(parts[6])], dtype=np.float64)
                p_new = (target_world[bname] @ (np.linalg.inv(orig_world[bname]) @ p))[:3]
                n_new = target_world[bname][:3, :3] @ (np.linalg.inv(orig_world[bname][:3, :3]) @ n)
                out.append(
                    f"{nid} {p_new[0]:.6f} {p_new[1]:.6f} {p_new[2]:.6f} "
                    f"{n_new[0]:.6f} {n_new[1]:.6f} {n_new[2]:.6f} {parts[7]} {parts[8]}"
                )
            else:
                out.append(f"{nid} " + " ".join(parts[1:]))
        else:
            out.append(ln)
    dst_phys.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_3p_qc(path: Path, stage: str, eye_z: float) -> None:
    assert stage in ("base", "vrd", "remake")
    lines = [
        '$modelname "survivors/survivor_manager.mdl"',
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
    for bp_name, _ in cfg.BODYPARTS_3P[1:]:
        lines.append(f'$body "{bp_name}" "../shared/bp_{bp_name}.smd"')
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
        lines.extend(["", '$proceduralbones "../shared/luotianyi_correctives.vrd"'])
    lines.extend([
        "",
        '$include "../shared/poseparameter.qci"',
        '$include "../shared/ikchain.qci"',
        '$include "../shared/ikautoplaylock.qci"',
    ])
    if stage == "remake":
        lines.append('$include "../shared/jigglebone.qci"')
    lines.append('$include "../qc/animation_louis.qci"')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== [P1 Build 3P] Loading Zoey 68-Bone Ref & Luotianyi PMX Data ===")
    vb68, zoey_world = load_zoey_68_ref(cfg.REFERENCES_DIR / "zoey_ref.smd")
    meta = json.loads((cfg.ORIG_SRC_DIR / "luotianyi_pmx_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "luotianyi_pmx_data.npz")

    pmx_bones = meta["bones"]
    pmx_mats = meta["materials"]
    pmx_morphs = meta["morphs"]
    pos_raw = npz["pos_s1"].copy()
    nrm_raw = npz["nrm_s1"].copy()
    uv_raw = npz["uv_gl"].copy()
    bi_raw = npz["bi"]
    bw_raw = npz["bw"]
    tris_raw = npz["tris"]
    tmi_raw = npz["tri_mat_idx"]
    morph_offsets = npz["morph_offsets"]
    morph_vids = npz["morph_vids"]
    morph_deltas_s1 = npz["morph_deltas_s1"]

    kept_tri_mask = ~np.isin(tmi_raw, sorted(cfg.DROP_PMX_MATS))
    kept_vis = np.unique(tris_raw[kept_tri_mask])
    shoe_vis = np.unique(tris_raw[np.isin(tmi_raw, [10, 57])])

    # 1. 初接地与构建 128 骨骨架
    z_shift0 = cfg.SHOES_TARGET_Z_MIN - float(pos_raw[shoe_vis, 2].min())
    rig_world, skin_delta_by_pmx = build_luotianyi_rig(pmx_bones, vb68, zoey_world, z_shift0)

    # 2. 全网格 DQS 双四元数温和对齐 Zoey A-Pose
    print("=== [P1 Build 3P] Applying DQS A-Pose Alignment to Full Mesh ===")
    pos_shifted = pos_raw.copy()
    pos_shifted[:, 2] += z_shift0

    dq_id = (np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), np.zeros(4, dtype=np.float64))
    dq_by_bidx = [
        dq_id if (b["name_jp"] not in skin_delta_by_pmx) else rigid_mat_to_dq(skin_delta_by_pmx[b["name_jp"]])
        for b in pmx_bones
    ]
    has_delta = np.array([b["name_jp"] in skin_delta_by_pmx for b in pmx_bones], dtype=bool)

    n_v = len(pos_shifted)
    pos_dqs = pos_shifted.copy()
    nrm_dqs = nrm_raw.copy()
    need_dqs = np.any((bi_raw >= 0) & (bw_raw > 1e-6) & has_delta[np.maximum(bi_raw, 0)], axis=1)
    dqs_indices = np.flatnonzero(need_dqs)
    print(f"  DQS active vertices: {len(dqs_indices):,} / {n_v:,}")
    for vi in dqs_indices:
        qr_acc = np.zeros(4, dtype=np.float64)
        qd_acc = np.zeros(4, dtype=np.float64)
        q_ref = None
        w_sum = 0.0
        for k in range(4):
            w = float(bw_raw[vi, k])
            bidx = int(bi_raw[vi, k])
            if w <= 1e-6 or bidx < 0:
                continue
            qr, qd = dq_by_bidx[bidx]
            if q_ref is None:
                q_ref = qr
                s = 1.0
            else:
                s = 1.0 if float(np.dot(q_ref, qr)) >= 0.0 else -1.0
            qr_acc += (w * s) * qr
            qd_acc += (w * s) * qd
            w_sum += w
        if w_sum > 1e-6:
            M_v = dq_to_rigid_mat(qr_acc, qd_acc)
            pos_dqs[vi] = (M_v[:3, :3] @ pos_shifted[vi]) + M_v[:3, 3]
            nv = M_v[:3, :3] @ nrm_raw[vi]
            nl = float(np.linalg.norm(nv))
            nrm_dqs[vi] = (nv / nl) if nl > 1e-8 else nrm_raw[vi]

    # 二次精确接地微调，确保鞋底严格 == 0.0200"
    z_corr = cfg.SHOES_TARGET_Z_MIN - float(pos_dqs[shoe_vis, 2].min())
    pos_dqs[:, 2] += z_corr
    for k in list(rig_world.keys()):
        rig_world[k] = rig_world[k].copy()
        rig_world[k][2, 3] += z_corr
    print(f"  [Ground] z_shift0={z_shift0:+.4f}\", post_dqs z_corr={z_corr:+.4f}\", final z_min={float(pos_dqs[shoe_vis, 2].min()):.4f}\"")

    # 2.4 针对洛天依三层裙几何（内裙 [19] 原生较外裙 [49] 缩进 1.5"~5.4" 紧贴大腿根与大腿）的无损贴合舒展：
    # 严格仅作用于独立内裙 [19] 顶点（绝不触碰束腰底缘 43.95" 以上顶缘及任何与非 [19] 材质共享的接缝/金边/宝石），
    # 从束腰下方 (in19_z_top - 0.55") 起经 2.10" 平滑渐满，沿径向顺应外裙 [49] 内壁舒展 94% 且硬保外裙内缩安全间隙 >= 0.22"，
    # 彻底消除贴近俯视时大腿根顶穿内裙透出半透明薄纱，同时严保内裙绝不穿出外裙！
    inner19_vis = set(int(v) for v in np.unique(tris_raw[tmi_raw == 19]))
    other_mat_vis = set(int(v) for v in np.unique(tris_raw[(tmi_raw != 19) & kept_tri_mask]))
    pure_inner19_vis = sorted(inner19_vis - other_mat_vis)
    outer49_vis = np.unique(tris_raw[tmi_raw == 49])
    pel_xy = rig_world["ValveBiped.Bip01_Pelvis"][:2, 3]
    cx_sk, cy_sk = float(pel_xy[0]), float(pel_xy[1])
    out49_pts = pos_dqs[outer49_vis]
    out49_r = np.hypot(out49_pts[:, 0] - cx_sk, out49_pts[:, 1] - cy_sk)
    out49_az = np.arctan2(out49_pts[:, 0] - cx_sk, -(out49_pts[:, 1] - cy_sk))
    out49_z = out49_pts[:, 2]
    in19_z_top = float(pos_dqs[pure_inner19_vis, 2].max())
    z_fade_start = in19_z_top - 0.55
    inner_exp_moved = 0
    inner_exp_max_dr = 0.0
    for vi in pure_inner19_vis:
        p = pos_dqs[vi]
        fade_z = float(np.clip((z_fade_start - p[2]) / 2.10, 0.0, 1.0))
        if fade_z <= 0.0:
            continue
        dx, dy = float(p[0] - cx_sk), float(p[1] - cy_sk)
        r0 = math.hypot(dx, dy)
        if r0 < 1.0:
            continue
        az0 = math.atan2(dx, -dy)
        fade_az = float(np.clip((math.radians(165.0) - abs(az0)) / math.radians(35.0), 0.0, 1.0))
        if fade_az <= 0.0:
            continue
        daz = np.abs((out49_az - az0 + math.pi) % (2.0 * math.pi) - math.pi)
        near = (np.abs(out49_z - p[2]) < 1.35) & (daz < math.radians(14.0))
        if not near.any():
            near = (np.abs(out49_z - p[2]) < 2.20) & (daz < math.radians(18.0))
        if near.any():
            # 分段贴合：大腿根上段 (z >= 30") 满载贴合外裙内壁 (0.94 / -0.22") 彻底消除大腿根穿内裙；
            # 裙摆下段 (z <= 22") 平滑回落至原优雅内收 (0.68 / -0.78") 保留金边薄纱通透层次、绝不露笨重深蓝底边！
            t_upper = float(np.clip((p[2] - 22.0) / (30.0 - 22.0), 0.0, 1.0))
            inset_cur = 0.78 - (0.78 - 0.22) * t_upper
            ratio_cur = 0.68 + (0.94 - 0.68) * t_upper
            r_safe = float(np.percentile(out49_r[near], 15)) - inset_cur
            if r_safe > r0:
                dr = (r_safe - r0) * ratio_cur * fade_z * fade_az
                pos_dqs[vi, 0] = cx_sk + (dx / r0) * (r0 + dr)
                pos_dqs[vi, 1] = cy_sk + (dy / r0) * (r0 + dr)
                inner_exp_moved += 1
                if dr > inner_exp_max_dr:
                    inner_exp_max_dr = dr
    print(
        f"  [Inner Skirt [19] Fit] moved={inner_exp_moved}/{len(pure_inner19_vis)} pure verts "
        f"(z<{z_fade_start:.2f}\", max_dr=+{inner_exp_max_dr:.2f}\", upper<=outer-0.22\" / hem<=outer-0.78\")"
    )

    # 2.5 原生内置 Remilia 双骨足部 IK
    orig_ankle_world = {}
    for hname, calf_nm, foot_nm in cfg.FOOT_HELPER_BONES:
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

    # 3. 组装 128 骨节点表
    nodes_128: list[tuple[int, str, int]] = []
    name_to_id: dict[str, int] = {}
    for idx, b in enumerate(vb68):
        par = name_to_id[b["parent"]] if b["parent"] else -1
        nodes_128.append((idx, b["name"], par))
        name_to_id[b["name"]] = idx
    for hname, par_nm, _ in cfg.FOOT_HELPER_BONES:
        idx = len(nodes_128)
        nodes_128.append((idx, hname, name_to_id[par_nm]))
        name_to_id[hname] = idx
    for pname in cfg.ALL_58_SEC_BONES:
        idx = len(nodes_128)
        par_nm = cfg.SEC_PARENT_MAP[pname]
        assert par_nm in name_to_id, f"Parent {par_nm} not defined before {pname}"
        nodes_128.append((idx, pname, name_to_id[par_nm]))
        name_to_id[pname] = idx
    assert len(nodes_128) == cfg.EXPECTED_3P_BONES

    # 4. 映射 607 有权重 PMX 骨 -> 128 目标骨
    print("=== [P1 Build 3P] Mapping 607 Weighted PMX Bones -> 128 Target Bones ===")
    skirt_mat_ids = {19, 28, 49, 51}
    skirt_v_set = set(int(v) for v in np.unique(tris_raw[np.isin(tmi_raw, sorted(skirt_mat_ids))]))
    map_w = build_bone_weight_mapper(pmx_bones, rig_world, bi_raw, bw_raw, kept_vis)
    links_all = [
        map_w(pos_dqs[vi], bi_raw[vi], bw_raw[vi], is_skirt_mat=(vi in skirt_v_set))
        for vi in range(n_v)
    ]

    # 4.4 精准解放束腰底缘 (z=43.95") 以下前/前侧裙根过高的 Pelvis 死锁权重（彻底根治深蹲大腿根顶穿腰下裙根！）：
    # 仅保留束腰底缘最上环 (z >= 43.90") 完整贴合 Pelvis 防腰口脱节；42.20" <= z < 43.90" 线性平滑递减至 0，
    # 释放权重按方位角平滑移交给最近两条前/侧 skirt_XX_root 骨，使大腿根正上方的内外裙随 VRD 顺滑前拱微膨！
    root_az_deg = []
    for _c in range(10):
        _pr = rig_world[f"lty_skirt_{_c:02d}_root"][:3, 3]
        root_az_deg.append((_c, math.degrees(math.atan2(float(_pr[0] - cx_sk), -float(_pr[1] - cy_sk)))))
    pel_released_cnt = 0
    for vi in skirt_v_set:
        p = pos_dqs[vi]
        if p[2] >= 43.90:
            continue
        du = dict(links_all[vi])
        wp = du.get("ValveBiped.Bip01_Pelvis", 0.0)
        if wp <= 1e-5:
            continue
        az_v = math.degrees(math.atan2(float(p[0] - cx_sk), -float(p[1] - cy_sk)))
        if abs(az_v) > 105.0:
            continue
        # 43.90" -> cap 0.85, 42.30" -> cap 0.00 (平滑过渡，零断崖)
        t_z = float(np.clip((p[2] - 42.30) / (43.90 - 42.30), 0.0, 1.0))
        w_cap = 0.85 * (t_z ** 1.35)
        if wp <= w_cap + 1e-5:
            continue
        excess = wp - w_cap
        du["ValveBiped.Bip01_Pelvis"] = w_cap
        # 将释放出的 Pelvis 权重分配给方位角最近的两条 skirt_root 链（优先复用顶点已有裙链，否则按角度双线性插入）
        exist_roots = [(bn, w) for bn, w in du.items() if bn.startswith("lty_skirt_") and bn.endswith("_root")]
        if exist_roots:
            rt_sum = sum(w for _, w in exist_roots)
            for bn, w in exist_roots:
                du[bn] = du.get(bn, 0.0) + excess * (w / max(rt_sum, 1e-8))
        else:
            dists = sorted(((abs(((az_v - az_c + 180.0) % 360.0) - 180.0), c_i) for c_i, az_c in root_az_deg))
            d0, c0 = dists[0]
            d1, c1 = dists[1]
            inv0 = 1.0 / max(d0, 1.0)
            inv1 = 1.0 / max(d1, 1.0)
            du[f"lty_skirt_{c0:02d}_root"] = du.get(f"lty_skirt_{c0:02d}_root", 0.0) + excess * (inv0 / (inv0 + inv1))
            du[f"lty_skirt_{c1:02d}_root"] = du.get(f"lty_skirt_{c1:02d}_root", 0.0) + excess * (inv1 / (inv0 + inv1))
        top3 = sorted(((b, w) for b, w in du.items() if w > 1e-6), key=lambda x: (-x[1], x[0]))[:3]
        tot = sum(w for _, w in top3)
        links_all[vi] = [(b, w / tot) for b, w in top3]
        pel_released_cnt += 1
    print(f"  [Thigh-Root Pelvis Release] Released excess Pelvis lock on {pel_released_cnt} upper-skirt verts (z<43.90\", |az|<=105°)")

    # 4.5 参考 manuka 大裙子：先对非腰口裙身执行 4 轮温和 1-ring 羽化平滑（使相邻裙链柔滑共权，消除裂瓣与生硬折痕），
    # 再执行迭代断崖消除彻底消灭所有 L1 >= 1.20 权重断崖
    skirt_tri_ids = np.flatnonzero(np.isin(tmi_raw, sorted(skirt_mat_ids)))
    skirt_adj = defaultdict(set)
    for ti in skirt_tri_ids:
        a, b, c = int(tris_raw[ti, 0]), int(tris_raw[ti, 1]), int(tris_raw[ti, 2])
        skirt_adj[a].update((b, c)); skirt_adj[b].update((a, c)); skirt_adj[c].update((a, b))

    for _feather in range(4):
        upd_f = {}
        for u, nbs in skirt_adj.items():
            du = dict(links_all[u])
            if du.get("ValveBiped.Bip01_Pelvis", 0.0) >= 0.12:
                continue
            acc = defaultdict(float)
            for bn, w in links_all[u]:
                acc[bn] += 0.65 * w
            inv_n = 0.35 / max(1, len(nbs))
            for nb in nbs:
                for bn, w in links_all[nb]:
                    if bn == "ValveBiped.Bip01_Pelvis":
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

    # 迭代拉普拉斯 + 残余断崖成对阻尼融合，彻底消灭所有 L1 >= 1.20 权重断崖
    for _pass in range(20):
        cliff_edges = []
        cliff_vs = set()
        for u, nbs in skirt_adj.items():
            for v in nbs:
                if u < v and link_l1(links_all[u], links_all[v]) >= 1.10:
                    cliff_edges.append((u, v))
                    cliff_vs.add(u); cliff_vs.add(v)
        if not cliff_edges:
            break
        if _pass < 10:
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
                if d > max_skirt_l1:
                    max_skirt_l1 = d
                if d >= 1.20:
                    cliff_cnt += 1
    print(f"  [Skirt Smooth] max edge L1={max_skirt_l1:.4f}, cliffs(>=1.2)={cliff_cnt}")
    assert cliff_cnt == 0, f"Skirt still has {cliff_cnt} weight cliffs >= 1.2!"

    # 5. 修复内裤 [13] パンツ 静姿穿皮 + 8 极限姿态防穿模
    print("=== [P1 Build 3P] Fixing Pantsu [13] Skin Weight Sync & 8-Pose Anti-Clipping ===")
    pantsu_report = fix_pantsu_fit_and_audit(pos_dqs, nrm_dqs, links_all, tris_raw, tmi_raw, rig_world)

    # 6. 正面脸皮球面平滑法线 + 闭嘴口腔安全退让 (>= 0.50") + 22 帧纯净隔离 VTA
    print("=== [P1 Build 3P] Processing BP0_face: Sphere Normals, Oral Retreat, Eye Protection & 22-Frame VTA ===")
    b_by_name = {b["name_jp"]: b for b in pmx_bones}
    eye_l_piv = np.array(b_by_name["左目"]["pos_s1"], dtype=np.float64)
    eye_r_piv = np.array(b_by_name["右目"]["pos_s1"], dtype=np.float64)
    eye_l_piv[2] += z_shift0 + z_corr
    eye_r_piv[2] += z_shift0 + z_corr
    head_p = rig_world["ValveBiped.Bip01_Head1"][:3, 3]
    sphere_center = np.array([0.0, float(head_p[1]) + 0.35, float(eye_l_piv[2]) - 0.50], dtype=np.float64)

    face_skin_vis = np.unique(tris_raw[np.isin(tmi_raw, [0, 1])])
    for vi in face_skin_vis:
        p = pos_dqs[vi]
        if p[1] < head_p[1] + 0.45:
            sv = p - sphere_center
            sv /= max(float(np.linalg.norm(sv)), 1e-8)
            bl = 0.25 * nrm_dqs[vi] + 0.75 * sv
            nrm_dqs[vi] = bl / max(float(np.linalg.norm(bl)), 1e-8)

    # 口腔 [02] 与牙齿 [03] 退让至距嘴唇 >= +0.52" (排雷 #6)
    lip_vis = np.unique(tris_raw[tmi_raw == 1])
    lip_front_y = float(pos_dqs[lip_vis, 1].min())
    face_skin_keys = {
        (round(float(pos_dqs[v, 0]), 3), round(float(pos_dqs[v, 1]), 3), round(float(pos_dqs[v, 2]), 3))
        for v in face_skin_vis
    }
    oral_all_vis = np.unique(tris_raw[np.isin(tmi_raw, [2, 3])])
    oral_retreat_list = [
        int(v) for v in oral_all_vis
        if (round(float(pos_dqs[v, 0]), 3), round(float(pos_dqs[v, 1]), 3), round(float(pos_dqs[v, 2]), 3)) not in face_skin_keys
    ]
    gap_before = float(pos_dqs[oral_retreat_list, 1].min()) - lip_front_y
    retreat_dy = max(0.28, 0.54 - gap_before)
    oral_retreat_vec = np.zeros_like(pos_dqs)
    for v in oral_retreat_list:
        oral_retreat_vec[v, 1] = retreat_dy
    pos_basis = pos_dqs + oral_retreat_vec
    gap_after = float(pos_basis[oral_retreat_list, 1].min()) - lip_front_y
    print(f"  [Oral Retreat] verts={len(oral_retreat_list)}, dy=+{retreat_dy:.4f}\", oral_gap: {gap_before:+.4f}\" -> {gap_after:+.4f}\"")
    assert gap_after >= 0.50, f"Oral gap below 0.50\" gate: {gap_after}"

    # 7. 全局跨 6-BodyPart 共点权重统一 (严保 VVD round(4) coincident_diff_w == 0！)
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

    kept_set = set(int(v) for v in kept_vis)
    for arr_ref in (pos_smd_f32, pos_basis):
        buckets = defaultdict(list)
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

    r4_groups = defaultdict(list)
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
    print(f"  [Coincident Unify] Unified {unified_cnt} coincident clusters across all 6 BodyParts.")

    # 校验 Remilia 零权重骨 Bip01_L/R_Foot & Toe0 确实 0 蒙皮权重
    for zbone in ("ValveBiped.Bip01_L_Foot", "ValveBiped.Bip01_R_Foot", "ValveBiped.Bip01_L_Toe0", "ValveBiped.Bip01_R_Toe0"):
        cnt_zb = sum(1 for vi in kept_vis if any(bn == zbone for bn, _ in links_all[int(vi)]))
        assert cnt_zb == 0, f"Remilia IK bone {zbone} must have 0 skin weights, got {cnt_zb}!"

    # 8. 分配 25 个材质槽（含 4 个 *_sided 薄壁单面槽）与无损 UV 重映射
    def get_source_mat_name(pmx_mi: int) -> str:
        if pmx_mi in cfg.SIDED_PMX_MAT_OVERRIDES:
            return cfg.SIDED_PMX_MAT_OVERRIDES[pmx_mi]
        return cfg.PMX_MAT_TO_SOURCE[pmx_mi]

    def extract_bodypart(bp_name: str, pmx_mat_list: list[int], sort_mats: list[str] | None = None):
        pmx_set = set(pmx_mat_list)
        bp_tri_ids = [ti for ti in range(len(tris_raw)) if int(tmi_raw[ti]) in pmx_set]
        if sort_mats:
            order_map = {m: i for i, m in enumerate(sort_mats)}
            bp_tri_ids.sort(key=lambda ti: order_map.get(get_source_mat_name(int(tmi_raw[ti])), 99))

        local_pos, local_nrm, local_uv, local_links = [], [], [], []
        local_ovi, local_omi = [], []
        key_to_lvi = {}
        out_tris = []
        for ti in bp_tri_ids:
            mi = int(tmi_raw[ti])
            smat = get_source_mat_name(mi)
            tp = pmx_mats[mi]["tex_path"]
            vs = tris_raw[ti]
            uv_tri = bmat.transform_uv_gl(mi, tp, uv_raw[vs])
            l_tri = []
            for k_c, ovi in enumerate(vs):
                ovi = int(ovi)
                wk = (mi, ovi)
                if wk not in key_to_lvi:
                    lvi = len(local_pos)
                    key_to_lvi[wk] = lvi
                    local_pos.append(pos_basis[ovi])
                    local_nrm.append(nrm_dqs[ovi])
                    local_uv.append(uv_tri[k_c])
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

    f_pos, f_nrm, f_uv, f_links, f_tris, f_ovi, f_omi = extract_bodypart("face", cfg.BODYPARTS_3P[0][1])

    ovi_to_fvis = defaultdict(list)
    for lvi, ovi in enumerate(f_ovi):
        ovi_to_fvis[int(ovi)].append(lvi)

    # 识别脸-颈共点接缝顶点，强制断言 VTA 零位移污染
    body_keys = {
        (round(float(pos_basis[v, 0]), 3), round(float(pos_basis[v, 1]), 3), round(float(pos_basis[v, 2]), 3))
        for v in np.unique(tris_raw[tmi_raw == 10])
    }
    neck_seam_fvis = [
        lvi for lvi in range(len(f_pos))
        if (round(float(f_pos[lvi, 0]), 3), round(float(f_pos[lvi, 1]), 3), round(float(f_pos[lvi, 2]), 3)) in body_keys
    ]
    print(f"  [Neck Seam Guard] Detected {len(neck_seam_fvis)} face-neck coincident vertices in BP0_face.")

    morph_idx_by_jp = {m["name_jp"]: m["index"] for m in pmx_morphs}

    def get_morph_delta_face(mname: str, side_filter: str | None = None) -> np.ndarray:
        """仅提取落入 BP0_face 顶点集合的位移，100% 根治原厂暗雷 #1 ([18] お 下身 10,070 顶污染)！"""
        assert mname in morph_idx_by_jp, f"Missing PMX morph {mname!r}"
        mi = morph_idx_by_jp[mname]
        s0, s1 = int(morph_offsets[mi]), int(morph_offsets[mi + 1])
        vids = morph_vids[s0:s1]
        dps = morph_deltas_s1[s0:s1]
        d = np.zeros_like(f_pos)
        for vi_o, dp in zip(vids, dps):
            for lvi in ovi_to_fvis.get(int(vi_o), ()):
                if side_filter == "L" and f_pos[lvi, 0] < -0.05:
                    continue
                if side_filter == "R" and f_pos[lvi, 0] > +0.05:
                    continue
                d[lvi] += dp
        return d

    # 显式验证暗雷 #1 修复：统计 [18] お 原污染点数 vs 裁剪后仅保留头部点数
    o_mi = morph_idx_by_jp["お"]
    o_raw_cnt = int(morph_offsets[o_mi + 1] - morph_offsets[o_mi])
    o_face_d = get_morph_delta_face("お")
    o_kept_cnt = int((np.linalg.norm(o_face_d, axis=1) > 1e-5).sum())
    print(f"  [BugFix #1: Morph お] raw={o_raw_cnt:,} -> strictly isolated to BP0_face={o_kept_cnt:,} verts (0 lower-body leak!)")
    assert o_kept_cnt > 100 and o_kept_cnt < 2000

    f_oral_retreat = oral_retreat_vec[f_ovi]
    # 眼睛虹膜 [07] + 双眼高光 [08] 一并参与凝视旋转与闭眼内收（排雷 #4！）
    f_is_eye_or_hl = np.isin(f_omi, [7, 8])

    # 自动核实左右独立闭眼 Morph 的真实 X 侧 (+X=Left, -X=Right)
    d_w1 = get_morph_delta_face("ウィンク")
    d_w2 = get_morph_delta_face("ウィンク右")
    w1_mx = float(f_pos[np.linalg.norm(d_w1, axis=1) > 1e-3, 0].mean())
    w2_mx = float(f_pos[np.linalg.norm(d_w2, axis=1) > 1e-3, 0].mean())
    left_blink_m = "ウィンク" if w1_mx > 0.0 else "ウィンク右"
    right_blink_m = "ウィンク右" if w1_mx > 0.0 else "ウィンク"
    print(f"  [Side Resolved] blink L={left_blink_m}(x={w1_mx:+.2f}), R={right_blink_m}(x={w2_mx:+.2f})")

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
        # 闭眼时对应侧虹膜+高光柔和向脑后 (+Y) 内收，根治半闭/全闭穿眼皮
        if eye_recess_side:
            for lvi in np.flatnonzero(f_is_eye_or_hl):
                if (
                    eye_recess_side == "both"
                    or (eye_recess_side == "L" and fp[lvi, 0] >= 0.0)
                    or (eye_recess_side == "R" and fp[lvi, 0] <= 0.0)
                ):
                    fp[lvi, 1] += eye_recess_dy
        # 眼球+高光对称凝视旋转
        if abs(eye_pitch_deg) > 1e-4 or abs(eye_yaw_deg) > 1e-4:
            R_eye = axis_angle_mat(np.array([0.0, 0.0, 1.0]), math.radians(eye_yaw_deg)) @ \
                    axis_angle_mat(np.array([1.0, 0.0, 0.0]), math.radians(-eye_pitch_deg))
            for lvi in np.flatnonzero(f_is_eye_or_hl):
                piv = eye_l_piv if fp[lvi, 0] >= 0.0 else eye_r_piv
                fp[lvi] = piv + R_eye @ (fp[lvi] - piv)
        if neck_seam_fvis:
            fp[neck_seam_fvis] = f_pos[neck_seam_fvis]
        return fp

    vta_frames = [
        (0,  "basis",               f_pos, f_nrm),
        (1,  "upper_left_lowerer",  make_vta_frame([(left_blink_m, 1.0, None)], eye_recess_side="L", eye_recess_dy=0.14), f_nrm),
        (2,  "upper_right_lowerer", make_vta_frame([(right_blink_m, 1.0, None)], eye_recess_side="R", eye_recess_dy=0.14), f_nrm),
        (3,  "mouth_open",          make_vta_frame([("あ", 1.00, None)], restore_oral=0.95), f_nrm),
        (4,  "mouth_wide",          make_vta_frame([("え", 1.00, None)], restore_oral=0.85), f_nrm),
        (5,  "mouth_round",         make_vta_frame([("お", 0.95, None)], restore_oral=0.90), f_nrm),
        (6,  "mouth_closed",        make_vta_frame([("ん", 0.90, None)], restore_oral=0.0), f_nrm),
        (7,  "smile",               make_vta_frame([("にやり", 0.70, None), ("口角上げ", 0.55, None)], restore_oral=0.35), f_nrm),
        (8,  "frown",               make_vta_frame([("口角下げ", 0.95, None)], restore_oral=0.0), f_nrm),
        (9,  "eyes_up",             make_vta_frame(eye_pitch_deg=+12.0), f_nrm),
        (10, "eyes_down",           make_vta_frame(eye_pitch_deg=-12.0), f_nrm),
        (11, "brow_up_l",           make_vta_frame([("上", 1.0, "L")]), f_nrm),
        (12, "brow_up_r",           make_vta_frame([("上", 1.0, "R")]), f_nrm),
        (13, "brow_down_l",         make_vta_frame([("下", 1.0, "L")]), f_nrm),
        (14, "brow_down_r",         make_vta_frame([("下", 1.0, "R")]), f_nrm),
        (15, "concern",             make_vta_frame([("困る", 1.0, None)]), f_nrm),
        (16, "wide_eyes",           make_vta_frame([("びっくり", 1.0, None)]), f_nrm),
        (17, "lip_tight",           make_vta_frame([("ん", 0.65, None), ("口横広げ", 0.30, None)], restore_oral=0.0), f_nrm),
        (18, "phoneme_oo",          make_vta_frame([("う", 1.00, None), ("お", 0.25, None)], restore_oral=0.80), f_nrm),
        (19, "phoneme_ee",          make_vta_frame([("い", 0.95, None)], restore_oral=0.80), f_nrm),
        (20, "mouth_sad",           make_vta_frame([("口角下げ", 1.0, None), ("困る", 0.45, None)], restore_oral=0.0), f_nrm),
        (21, "eyes_left",           make_vta_frame(eye_yaw_deg=+13.0), f_nrm),
        (22, "eyes_right",          make_vta_frame(eye_yaw_deg=-13.0), f_nrm),
    ]

    flex_stats = {}
    for fidx, fnm, fpos, _ in vta_frames[1:]:
        disp = np.linalg.norm(fpos - f_pos, axis=1)
        moved = int((disp > 1e-5).sum())
        assert moved > 0, f"VTA frame {fidx} ({fnm}) has 0 moved vertices!"
        if neck_seam_fvis:
            assert float(disp[neck_seam_fvis].max()) == 0.0, f"Neck seam polluted in {fnm}!"
        flex_stats[fnm] = {"frame": fidx, "moved_verts": moved, "max_disp_in": round(float(disp.max()), 4)}
    print("  [VTA Check] All 22 flex frames non-empty, 0 neck-seam pollution, isolated strictly in BP0_face.")

    # 9. 构造 ref.smd (68 Zoey + 60 非 Zoey 骨严格零 delta 铁律！) 与 proportions.smd
    id_to_nm = {i: n for i, n, _ in nodes_128}
    zoey_plus_sec_world = {}
    for _, nm, par in nodes_128:
        if nm in zoey_world:
            zoey_plus_sec_world[nm] = zoey_world[nm].copy()
        else:
            pnm = id_to_nm[par]
            M_loc = np.linalg.inv(rig_world[pnm]) @ rig_world[nm]
            zoey_plus_sec_world[nm] = zoey_plus_sec_world[pnm] @ M_loc

    max_rot_diff = 0.0
    max_sec_pos = 0.0
    max_sec_rot = 0.0
    for _, nm, par in nodes_128:
        M1 = rig_world[nm] if par < 0 else (np.linalg.inv(rig_world[id_to_nm[par]]) @ rig_world[nm])
        M2 = zoey_plus_sec_world[nm] if par < 0 else (np.linalg.inv(zoey_plus_sec_world[id_to_nm[par]]) @ zoey_plus_sec_world[nm])
        rd = max(abs(a - b) for a, b in zip(mat_to_euler(M1[:3, :3]), mat_to_euler(M2[:3, :3])))
        max_rot_diff = max(max_rot_diff, rd)
        if nm not in zoey_world:
            max_sec_pos = max(max_sec_pos, float(np.linalg.norm(M1[:3, 3] - M2[:3, 3])))
            max_sec_rot = max(max_sec_rot, rd)
    print(f"  [Zero-Delta Iron Rule] all_128 max_rot_diff={max_rot_diff:.2e} rad, 60_non_zoey max_pos={max_sec_pos:.2e}\", max_rot={max_sec_rot:.2e} rad")
    assert max_rot_diff < 1e-6 and max_sec_pos < 1e-6 and max_sec_rot < 1e-6

    # 10. 写出全部 SMD / VTA / DefineBones / Physics / Base QC（并清理陈旧 pre_p4_jiggle 保证 P3/P4 严格同步新比例与新骨架！）
    import shutil as _sh
    pre_p4_old = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4_old.exists():
        _sh.rmtree(pre_p4_old)
    cfg.SHARED_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.SHARED_DIR / "ref.smd").write_text("\n".join(write_skeleton_smd_lines(nodes_128, zoey_plus_sec_world)) + "\n", encoding="utf-8")
    (cfg.SHARED_DIR / "proportions.smd").write_text("\n".join(write_skeleton_smd_lines(nodes_128, rig_world)) + "\n", encoding="utf-8")
    write_definebones_qci(cfg.SHARED_DIR / "DefineBones.qci", nodes_128, rig_world)
    adapt_physics_smd(cfg.REFERENCES_DIR / "zoey_physics.smd", cfg.SHARED_DIR / "survivor_teenangst_physics.smd", rig_world)

    eye_z_real = float(0.5 * (eye_l_piv[2] + eye_r_piv[2]))
    write_3p_qc(cfg.QC_DIR / "survivor_manager_base.qc", stage="base", eye_z=eye_z_real)

    bp_summary = {}
    all_used_mats = Counter()

    write_mesh_smd(cfg.SHARED_DIR / "bp_face.smd", nodes_128, rig_world, f_pos, f_nrm, f_uv, f_links, f_tris)
    write_vta(cfg.SHARED_DIR / "bp_face.vta", nodes_128, rig_world, vta_frames)
    for mn, _ in f_tris:
        all_used_mats[mn] += 1
    bp_summary["face"] = {"verts": len(f_pos), "tris": len(f_tris), "flex_frames": 22}
    print(f"  BP[face       ]: verts={len(f_pos):5d}, tris={len(f_tris):5d}")

    for bp_name, pmx_mat_list in cfg.BODYPARTS_3P[1:]:
        sort_m = cfg.SHEER_MAT_ORDER if bp_name == "sheer_wings" else None
        p, n, u, lks, ts, _, _ = extract_bodypart(bp_name, pmx_mat_list, sort_mats=sort_m)
        write_mesh_smd(cfg.SHARED_DIR / f"bp_{bp_name}.smd", nodes_128, rig_world, p, n, u, lks, ts)
        for mn, _ in ts:
            all_used_mats[mn] += 1
        assert len(ts) < 43333 and len(p) < 65535, f"BP {bp_name} exceeds Source 1 limit: verts={len(p)}, tris={len(ts)}"
        bp_summary[bp_name] = {"verts": len(p), "tris": len(ts)}
        print(f"  BP[{bp_name:11s}]: verts={len(p):5d}, tris={len(ts):5d}")

    tot_tris = sum(v["tris"] for v in bp_summary.values())
    tot_verts = sum(v["verts"] for v in bp_summary.values())
    assert tot_tris == cfg.EXPECTED_3P_TRIS, f"Triangle mismatch: {tot_tris} != {cfg.EXPECTED_3P_TRIS}"
    assert len(all_used_mats) <= 32, f"Material count exceeds 32: {len(all_used_mats)}"
    print(f"\n  TOTAL 3P: verts={tot_verts:,}, tris={tot_tris:,} (100% lossless), material_slots={len(all_used_mats)}/32")

    np.savez(
        cfg.SHARED_DIR / "luotianyi_rig_world.npz",
        **{f"bone__{k}": v for k, v in rig_world.items()},
        **{f"zoey__{k}": v for k, v in zoey_world.items()},
        **{f"orig_ankle__{k}": v for k, v in orig_ankle_world.items()},
    )

    p1_report = {
        "scale_3p": cfg.MODEL_SCALE_3P,
        "bones_total": len(nodes_128),
        "shoes_z_min": round(float(pos_dqs[shoe_vis, 2].min()), 4),
        "eye_z": round(eye_z_real, 4),
        "overall_z_max": round(float(pos_basis[kept_vis, 2].max()), 4),
        "foot_ik_target_z": cfg.FOOT_IK_TARGET_Z,
        "pelvis_world": [round(float(x), 4) for x in rig_world["ValveBiped.Bip01_Pelvis"][:3, 3]],
        "l_thigh_local_yz": [
            round(float(x), 4)
            for x in (np.linalg.inv(rig_world["ValveBiped.Bip01_Pelvis"]) @ rig_world["ValveBiped.Bip01_L_Thigh"])[1:3, 3]
        ],
        "ref_vs_proportions_max_rot_diff": max_rot_diff,
        "non_zoey_zero_delta_pos": max_sec_pos,
        "non_zoey_zero_delta_rot": max_sec_rot,
        "skirt_max_edge_l1": round(max_skirt_l1, 4),
        "skirt_weight_cliffs_ge_1_2": cliff_cnt,
        "pantsu_8pose": pantsu_report,
        "oral_retreat": {"gap_before": round(gap_before, 4), "gap_after": round(gap_after, 4), "dy": round(retreat_dy, 4)},
        "morph_o_leak_fix": {"raw_verts": o_raw_cnt, "isolated_face_verts": o_kept_cnt},
        "unified_coincident_clusters": unified_cnt,
        "bodyparts": bp_summary,
        "total_verts": tot_verts,
        "total_tris": tot_tris,
        "material_slots_count": len(all_used_mats),
        "material_slots": dict(sorted(all_used_mats.items())),
        "flex_frames": flex_stats,
    }
    (cfg.QA_DIR / "p1_build_report.json").write_text(json.dumps(p1_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P1 Build 3P] ALL PASS -> {cfg.QA_DIR / 'p1_build_report.json'} ===")


if __name__ == "__main__":
    main()
