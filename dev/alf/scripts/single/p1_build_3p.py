# -*- coding: utf-8 -*-
"""
P1 3P 零减面建模与骨架管线：《白银之城》阿芙（Alf）-> L4D2 Zoey（survivor_teenangst.mdl + _light）

核心特性与硬门禁：
1. 剔除脑内隐藏表情叠面 MI_AlfDefault_C_Special01_A (2,049 tris)，零减面保留全部 92,730 有效三角面，分为 7 个 BodyPart；
2. 后腰 15 节水平直管 (dyn_pipeback_01..015_m) 按 references/game_ref_tail.jpg 精确保长弯曲为优雅 S 型猫尾弧线，
   外掠后裙零穿模、末端微扬，并重采样为 4 节锁长物理骨 (alf_tail_01..04)；
3. 02 站姿扶正标配：整模 Pelvis_Y 严格对齐 Zoey 官模 (-1.4421")、接地 z_min = 0.0200"、高胸直立两段式脊柱
   (Spine==Spine1, Spine2==Spine4, Spine2 严格 0 权)、正面竖缝围裙 Pelvis->Spine4 宽均摊权重、露背细绑带 100% 皮肤同频权重；
4. 标准 0.0° 正交 T-Pose（复用 rig_pose_kit.build_ref_pose），双臂/五指/双腿经 DQS 温和对齐（完整覆盖全部 twist/ft/corrective/cuff 骨）；
5. 严格 128 / 128 骨满编（68 精简 Zoey + 2 Remilia 足 IK + 24 护裙10链&猫爪垂带 + 26 头发&头饰 + 4 猫尾 + 4 领结&腰饰，0 胸骨），
   全部 10 根护裙根骨局部归零 (R'_B = I) + 护裙腰下 Pelvis 释放 + 断崖清零 (cliffs L1>=1.2 == 0)；
6. 正面脸皮 75% 球面法线 + 口腔安全退让 (闭嘴净距 >= 0.50") + 59 官控 22 帧纯净 VTA（0 脸颈接缝污染，4 层眼片严格由内到外排序）；
7. 跨 7-BodyPart 共点权重统一 (coincident_diff_w == 0) + 极薄双面壁 ($nocull 0) 与单层薄片 (*_sided, $nocull 1) 精准拆槽；
8. 非 Zoey 60 骨零 Delta 铁律 (< 1e-6") + adapt_physics_smd + 本地 animation_zoey.qci 布娃娃限位补丁 + anims/_light 骨名过滤与归一化。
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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import rig_pose_kit as rpk  # noqa: E402


# ---------------------------------------------------------------------------
# 数学基础工具（Extrinsic XYZ = Rz @ Ry @ Rx）
# ---------------------------------------------------------------------------
def euler_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    return rpk.euler_xyz_to_mat(rx, ry, rz)


def mat_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    return rpk.mat_to_euler_xyz(R)


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    return rpk.mat_to_quat_wxyz(R)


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
    q = a + ab * v + ac * w
    return q, (1.0 - v - w, v, w), float(np.sum((p - q) ** 2))


# ---------------------------------------------------------------------------
# 1. 后腰 S 型猫尾精确保长样条曲线与几何弯曲
# ---------------------------------------------------------------------------
class ArcLengthSplineYZ:
    """基于 Catmull-Rom 样条的 YZ 平面精确保长曲线（起点强制水平 +Y 切向以无缝衔接接口）。"""

    def __init__(self, ctrl_yz: list[tuple[float, float]], samples_per_seg: int = 250):
        pts = [np.array(p, dtype=np.float64) for p in ctrl_yz]
        # 幻影首尾控制点：令起点切向接近水平 (+Y) 贴合后腰金色接口
        p_pre = pts[0] - np.array([pts[1][0] - pts[0][0], 0.0], dtype=np.float64)
        p_post = pts[-1] + (pts[-1] - pts[-2])
        ext = [p_pre] + pts + [p_post]

        curve = []
        for i in range(1, len(ext) - 2):
            p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
            ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == len(ext) - 3))
            for t in ts:
                t2, t3 = t * t, t * t * t
                q = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                curve.append(q)
        self.pts = np.array(curve, dtype=np.float64)
        diffs = np.diff(self.pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self.total_len = float(self.s[-1])

        # 单位切向 (ty, tz)
        tang = np.zeros_like(self.pts)
        tang[1:-1] = self.pts[2:] - self.pts[:-2]
        tang[0] = self.pts[1] - self.pts[0]
        tang[-1] = self.pts[-1] - self.pts[-2]
        tn = np.linalg.norm(tang, axis=1, keepdims=True)
        self.tang = tang / np.maximum(tn, 1e-12)

    def eval(self, s_val: float) -> tuple[float, float, float, float]:
        if s_val <= 0.0:
            # 接口根部以线性延展保持稳定
            p0 = self.pts[0] + self.tang[0] * s_val
            return float(p0[0]), float(p0[1]), float(self.tang[0, 0]), float(self.tang[0, 1])
        if s_val >= self.total_len:
            p1 = self.pts[-1] + self.tang[-1] * (s_val - self.total_len)
            return float(p1[0]), float(p1[1]), float(self.tang[-1, 0]), float(self.tang[-1, 1])
        idx = int(np.searchsorted(self.s, s_val, side="right")) - 1
        idx = max(0, min(idx, len(self.s) - 2))
        ds = self.s[idx + 1] - self.s[idx]
        alpha = (s_val - self.s[idx]) / max(ds, 1e-12)
        p = (1.0 - alpha) * self.pts[idx] + alpha * self.pts[idx + 1]
        t = (1.0 - alpha) * self.tang[idx] + alpha * self.tang[idx + 1]
        t /= max(float(np.linalg.norm(t)), 1e-12)
        return float(p[0]), float(p[1]), float(t[0]), float(t[1])


def bend_tail_mesh_and_bones(
    body_pos_m: np.ndarray,
    body_pi: np.ndarray,
    body_norm: np.ndarray,
    body_bi: np.ndarray,
    body_bw: np.ndarray,
    body_jlist: list[str],
    bone_heads_m: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict]:
    """对受 dyn_pipeback_* 影响的管顶与法线施加精确保长 S 型猫尾弯曲，并输出 4 节物理骨世界位置 (m)。"""
    spline = ArcLengthSplineYZ(cfg.TAIL_CTRL_YZ_M)
    p0_m = bone_heads_m["dyn_pipeback_01_m"].copy()
    p_end_m = bone_heads_m["dyn_pipeback_016_m_end"].copy()
    y0, z0 = float(p0_m[1]), float(p0_m[2])
    raw_len = float(p_end_m[1] - y0)
    assert spline.total_len >= raw_len * 0.98, f"Spline len {spline.total_len:.4f} < raw {raw_len:.4f}"

    pipe_jids = {i for i, n in enumerate(body_jlist) if n.startswith(cfg.TAIL_BONE_PREFIX)}
    w_pipe = np.sum(np.where(np.isin(body_bi, list(pipe_jids)), body_bw, 0.0), axis=1)

    # 弯曲顶点坐标（原地修改 body_pos_m）并记录每个顶点的局部绕 +X 旋转角以同步旋转 Loop 法线
    vert_rot_x = np.zeros(len(body_pos_m), dtype=np.float64)
    bent_vis = np.flatnonzero(w_pipe > 1e-4)
    for vi in bent_vis:
        wt = float(np.clip(w_pipe[vi], 0.0, 1.0))
        x, y, z = float(body_pos_m[vi, 0]), float(body_pos_m[vi, 1]), float(body_pos_m[vi, 2])
        s = max(0.0, y - y0)
        dz = z - z0
        yc, zc, ty, tz = spline.eval(s)
        # 局部 Frenet 映射：(0,1,0)->(0,ty,tz), (0,0,1)->(0,-tz,ty)
        yb = yc - dz * tz
        zb = zc + dz * ty
        body_pos_m[vi, 1] = (1.0 - wt) * y + wt * yb
        body_pos_m[vi, 2] = (1.0 - wt) * z + wt * zb
        theta = math.atan2(tz, ty) * wt
        vert_rot_x[vi] = theta

    # 同步旋转受影响的 Loop 法线（绕 +X 轴旋转 theta）
    for li in range(len(body_pi)):
        vi = int(body_pi[li])
        ang = vert_rot_x[vi]
        if abs(ang) > 1e-6:
            c, s_a = math.cos(ang), math.sin(ang)
            nx, ny, nz = float(body_norm[li, 0]), float(body_norm[li, 1]), float(body_norm[li, 2])
            body_norm[li, 0] = nx
            body_norm[li, 1] = c * ny - s_a * nz
            body_norm[li, 2] = s_a * ny + c * nz

    # 检查弯曲后猫尾与后裙的最小空间净空
    non_pipe_p = body_pos_m[w_pipe <= 1e-4]
    back_skirt = non_pipe_p[(np.abs(non_pipe_p[:, 0]) < 0.08) & (non_pipe_p[:, 1] > 0.12) & (non_pipe_p[:, 2] < 0.91)]
    tail_mid_p = body_pos_m[(w_pipe > 0.5) & (body_pos_m[:, 1] > 0.14)]
    min_skirt_clear_m = 999.0
    if len(back_skirt) > 0 and len(tail_mid_p) > 0:
        dmat = np.sqrt(((tail_mid_p[:, None, :] - back_skirt[None, :, :]) ** 2).sum(axis=2))
        min_skirt_clear_m = float(dmat.min())

    # 输出 4 节猫尾物理骨世界坐标 (米)，按弧长 s 均匀布置
    tail_s_fracs = [0.06, 0.28, 0.54, 0.78]
    tail_bone_pos_m: dict[str, np.ndarray] = {}
    tail_bone_s_m: list[float] = []
    for bname, frac in zip(cfg.PHYS_TAIL_BONES, tail_s_fracs):
        sv = frac * raw_len
        yc, zc, _, _ = spline.eval(sv)
        tail_bone_pos_m[bname] = np.array([0.0, yc, zc], dtype=np.float64)
        tail_bone_s_m.append(sv)

    tip_y, tip_z, tip_ty, tip_tz = spline.eval(raw_len)
    tip_deg = math.degrees(math.atan2(tip_tz, tip_ty))
    report = {
        "raw_len_m": round(raw_len, 4),
        "bent_verts": int(len(bent_vis)),
        "tip_yz_m": [round(tip_y, 4), round(tip_z, 4)],
        "tip_angle_deg": round(tip_deg, 2),
        "min_back_skirt_clearance_mm": round(min_skirt_clear_m * 1000.0, 2),
        "tail_bones_s_m": [round(x, 4) for x in tail_bone_s_m],
        "tail_bones_yz_m": {k: [round(float(v[1]), 4), round(float(v[2]), 4)] for k, v in tail_bone_pos_m.items()},
    }
    print(
        f"  [Tail S-Curve] bent {len(bent_vis)} verts, L={raw_len:.3f}m, tip_yz=({tip_y:.3f}, {tip_z:.3f})m "
        f"({tip_deg:+.1f}°), back_skirt_min_clear={min_skirt_clear_m*1000:.1f}mm"
    )
    assert min_skirt_clear_m > 0.008, f"Tail too close to / clipping back skirt: {min_skirt_clear_m*1000:.1f}mm"
    return tail_bone_pos_m, report


# ---------------------------------------------------------------------------
# 2. 构建 128 骨骨架（68 ValveBiped + 2 足 IK + 58 二级骨）与 DQS 变换表
# ---------------------------------------------------------------------------
def build_alf_rig(
    src_bone_pos_in: dict[str, np.ndarray],
    tail_bone_pos_in: dict[str, np.ndarray],
    vb68: list[dict],
    zoey_world: dict[str, np.ndarray],
):
    def p_s1(nm: str) -> np.ndarray:
        return src_bone_pos_in[nm].copy()

    def zoey_dir(p_vb: str, c_vb: str) -> np.ndarray:
        v = zoey_world[c_vb][:3, 3] - zoey_world[p_vb][:3, 3]
        return v / (np.linalg.norm(v) + 1e-12)

    pos_new: dict[str, np.ndarray] = {}
    p_lthigh = p_s1("thigh_l")
    p_rthigh = p_s1("thigh_r")
    # 严守左右完全对称 + Pelvis 居中于左右大腿根中点（L/R_Thigh local YZ == [0.0, 0.0]）
    th_x = 0.5 * (abs(float(p_lthigh[0])) + abs(float(p_rthigh[0])))
    th_y = 0.5 * (float(p_lthigh[1]) + float(p_rthigh[1]))
    th_z = 0.5 * (float(p_lthigh[2]) + float(p_rthigh[2]))
    p_lthigh = np.array([+th_x, th_y, th_z], dtype=np.float64)
    p_rthigh = np.array([-th_x, th_y, th_z], dtype=np.float64)
    p_pelvis = np.array([0.0, th_y, th_z], dtype=np.float64)

    # 02 手册高胸直立两段式脊柱：Spine == Spine1 @ 腰, Spine2 == Spine4 @ 胸, Y == Pelvis_Y, X == 0
    # 阿芙 @ 1.00x: pelvis_z≈32.56", spine_01≈36.72", spine_03≈41.44", neck_01≈47.54"
    # 设定腰骨 @ pelvis_z + 5.20" (37.76")、高胸骨 @ pelvis_z + 11.00" (43.56")，距离 neck_01 ~4.0"
    p_neck = p_s1("neck_01")
    p_head = p_s1("head")
    p_sp0 = np.array([0.0, th_y, th_z + 5.20 * cfg.MODEL_SCALE_3P], dtype=np.float64)
    p_sp1 = p_sp0.copy()
    p_sp2 = np.array([0.0, th_y, th_z + 11.00 * cfg.MODEL_SCALE_3P], dtype=np.float64)
    p_sp4 = p_sp2.copy()

    pos_new["ValveBiped.Bip01_Pelvis"] = p_pelvis
    pos_new["ValveBiped.Bip01_Spine"] = p_sp0
    pos_new["ValveBiped.Bip01_Spine1"] = p_sp1
    pos_new["ValveBiped.Bip01_Spine2"] = p_sp2
    pos_new["ValveBiped.Bip01_Spine4"] = p_sp4
    pos_new["ValveBiped.Bip01_Neck1"] = p_neck
    pos_new["ValveBiped.Bip01_Head1"] = p_head
    pos_new["ValveBiped.Bip01_L_Clavicle"] = p_s1("clavicle_l")
    pos_new["ValveBiped.Bip01_R_Clavicle"] = p_s1("clavicle_r")
    pos_new["ValveBiped.Bip01_L_UpperArm"] = p_s1("upperarm_l")
    pos_new["ValveBiped.Bip01_R_UpperArm"] = p_s1("upperarm_r")
    pos_new["ValveBiped.Bip01_L_Thigh"] = p_lthigh.copy()
    pos_new["ValveBiped.Bip01_R_Thigh"] = p_rthigh.copy()

    rig_world: dict[str, np.ndarray] = {}
    skin_delta_by_src: dict[str, np.ndarray] = {}
    for nm, p in pos_new.items():
        rig_world[nm] = make_transform(zoey_world[nm][:3, :3], p)

    # 四肢经 DQS 温和对齐目标姿态（tpose: 0.0° 水平双臂 + 0.0° 垂直双腿）
    limb_specs = [
        ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_L_Forearm", "ValveBiped.Bip01_L_Hand", "upperarm_l", "lowerarm_l", "hand_l", "L", "l"),
        ("ValveBiped.Bip01_R_UpperArm", "ValveBiped.Bip01_R_Forearm", "ValveBiped.Bip01_R_Hand", "upperarm_r", "lowerarm_r", "hand_r", "R", "r"),
        ("ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot", "thigh_l", "calf_l", "foot_l", "L", "l"),
        ("ValveBiped.Bip01_R_Thigh", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot", "thigh_r", "calf_r", "foot_r", "R", "r"),
    ]
    for upper, mid, end, s_up, s_mid, s_end, side, sl in limb_specs:
        p_up_o, p_mid_o, p_end_o = p_s1(s_up), p_s1(s_mid), p_s1(s_end)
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
        skin_delta_by_src[s_up] = M_up

        u_mid_after = R_up @ ((p_end_o - p_mid_o) / (len_mid + 1e-12))
        u_new_mid = zoey_dir(mid, end)
        R_mid = rot_between_vectors(u_mid_after, u_new_mid) @ R_up
        p_end_n = p_mid_n + len_mid * u_new_mid
        pos_new[end] = p_end_n
        M_mid = make_transform(R_mid, p_mid_n - R_mid @ p_mid_o)
        rig_world[mid] = make_transform(zoey_world[mid][:3, :3], p_mid_n)
        skin_delta_by_src[s_mid] = M_mid

        if end.endswith("_Hand"):
            for k in (
                f"upperarm_ft_01_{sl}", f"upperarm_twist_01_{sl}",
                f"upperarm_in_{sl}", f"upperarm_out_{sl}",
                f"upperarm_bicep_{sl}", f"upperarm_tricep_{sl}",
            ):
                skin_delta_by_src[k] = M_up
            for k in (
                f"lowerarm_twist_01_{sl}", f"lowerarm_fwd_{sl}", f"lowerarm_bck_{sl}",
                f"wrist_correctiveRoot_{sl}",
                f"cuff_01_f_{sl}", f"cuff_01_b_{sl}", f"cuff_01_up_{sl}", f"cuff_01_dn_{sl}",
            ):
                skin_delta_by_src[k] = M_mid

            # 手掌对齐 Zoey 手掌朝向与拇指平面
            p_midf_o = p_s1(f"middle_01_{sl}")
            p_th0_o = p_s1(f"thumb_01_{sl}")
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
            skin_delta_by_src[s_end] = M_hand
        else:
            for k in (f"thigh_twist_01_{sl}", f"dyn_body_thigh01_{sl}"):
                skin_delta_by_src[k] = M_up
            for k in (f"calf_twist_01_{sl}", f"calf_fix_{sl}", f"calf_knee_{sl}", f"calf_kneeBack_{sl}"):
                skin_delta_by_src[k] = M_mid

            # 高跟鞋保持严格水平（纯平移不旋转鞋底）
            toe_vb = f"ValveBiped.Bip01_{side}_Toe0"
            s_toe = f"ball_{sl}"
            R_foot = np.eye(3, dtype=np.float64)
            M_foot = make_transform(R_foot, p_end_n - R_foot @ p_end_o)
            rig_world[end] = make_transform(zoey_world[end][:3, :3], p_end_n)
            skin_delta_by_src[s_end] = M_foot
            skin_delta_by_src[s_toe] = M_foot
            p_toe_n = (M_foot @ np.append(p_s1(s_toe), 1.0))[:3]
            pos_new[toe_vb] = p_toe_n
            rig_world[toe_vb] = make_transform(zoey_world[toe_vb][:3, :3], p_toe_n)

    # 五指逐节对齐 Zoey T-Pose 水平平直手指方向（保留源模指骨长度）
    finger_names = ["thumb", "index", "middle", "ring", "pinky"]
    for side, sl in (("L", "l"), ("R", "r")):
        hand_vb = f"ValveBiped.Bip01_{side}_Hand"
        s_hand = f"hand_{sl}"
        R_par = skin_delta_by_src[s_hand][:3, :3]
        p_h_o = p_s1(s_hand)
        p_h_n = pos_new[hand_vb]
        for f_idx, fn in enumerate(finger_names):
            f0 = f"ValveBiped.Bip01_{side}_Finger{f_idx}"
            f1 = f"ValveBiped.Bip01_{side}_Finger{f_idx}1"
            f2 = f"ValveBiped.Bip01_{side}_Finger{f_idx}2"
            c0, c1, c2 = f"{fn}_01_{sl}", f"{fn}_02_{sl}", f"{fn}_03_{sl}"
            p0_o, p1_o, p2_o = p_s1(c0), p_s1(c1), p_s1(c2)
            p0_n = p_h_n + R_par @ (p0_o - p_h_o)
            len01 = float(np.linalg.norm(p1_o - p0_o))
            len12 = float(np.linalg.norm(p2_o - p1_o))

            u0_after = R_par @ ((p1_o - p0_o) / (len01 + 1e-12))
            u0_z = zoey_dir(f0, f1)
            R_f0 = rot_between_vectors(u0_after, u0_z) @ R_par
            p1_n = p0_n + len01 * u0_z
            pos_new[f0] = p0_n
            rig_world[f0] = make_transform(zoey_world[f0][:3, :3], p0_n)
            skin_delta_by_src[c0] = make_transform(R_f0, p0_n - R_f0 @ p0_o)

            u1_after = R_f0 @ ((p2_o - p1_o) / (len12 + 1e-12))
            u1_z = zoey_dir(f1, f2)
            R_f1 = rot_between_vectors(u1_after, u1_z) @ R_f0
            p2_n = p1_n + len12 * u1_z
            pos_new[f1] = p1_n
            rig_world[f1] = make_transform(zoey_world[f1][:3, :3], p1_n)
            skin_delta_by_src[c1] = make_transform(R_f1, p1_n - R_f1 @ p1_o)

            pos_new[f2] = p2_n
            rig_world[f2] = make_transform(zoey_world[f2][:3, :3], p2_n)
            skin_delta_by_src[c2] = make_transform(R_f1, p2_n - R_f1 @ p2_o)

    # 前臂旋前辅助骨 Ulna / Wrist
    for side in ("L", "R"):
        fv = f"ValveBiped.Bip01_{side}_Forearm"
        hv = f"ValveBiped.Bip01_{side}_Hand"
        pos_new[f"ValveBiped.Bip01_{side}_Ulna"] = 0.5 * (pos_new[fv] + pos_new[hv])
        pos_new[f"ValveBiped.Bip01_{side}_Wrist"] = pos_new[hv].copy()
        for suf in ("Ulna", "Wrist"):
            nm = f"ValveBiped.Bip01_{side}_{suf}"
            rig_world[nm] = make_transform(zoey_world[nm][:3, :3], pos_new[nm])

    # 其余 11 根官方武器辅助骨：先按 Zoey 局部关系填充，再按角色真实握拳口袋对齐（全 15 种近战/枪械/3~5 槽零脱手）
    for b in vb68:
        nm = b["name"]
        if nm in rig_world:
            continue
        par = b["parent"]
        rig_world[nm] = rig_world[par] @ b["local_mat"]
        pos_new[nm] = rig_world[nm][:3, 3].copy()
    rpk.align_weapon_bones_to_hands(rig_world, zoey_world, align_clip2=True, verbose=True)
    for nm, _ in rpk.ZOEY_WEAPON_BONES_11:
        pos_new[nm] = rig_world[nm][:3, 3].copy()

    # -----------------------------------------------------------------------
    # 58 根二级骨精确世界坐标（全部 10 根护裙根骨设 R'_B = R_pelvis 即局部旋转归零 I！）
    # -----------------------------------------------------------------------
    eye3 = np.eye(3, dtype=np.float64)
    R_pelvis = rig_world["ValveBiped.Bip01_Pelvis"][:3, :3]
    sec_world: dict[str, np.ndarray] = {}

    # 1) 护裙 10 链 × 2 节 = 20 骨（保留左右不对称真实枢轴）
    for c_idx, src_root, src_hem in cfg.SKIRT_CHAIN_SPECS:
        sec_world[f"alf_skirt_{c_idx:02d}_root"] = make_transform(R_pelvis.copy(), p_s1(src_root))
        sec_world[f"alf_skirt_{c_idx:02d}_hem"] = make_transform(eye3, p_s1(src_hem))

    # 2) 猫爪金属环垂带 4 骨
    sec_world["alf_ribbon_l_0"] = make_transform(eye3, p_s1("dyn_ribbon_01_l"))
    sec_world["alf_ribbon_l_1"] = make_transform(eye3, p_s1("dyn_ribbon_03_l"))
    sec_world["alf_ribbon_r_0"] = make_transform(eye3, p_s1("dyn_ribbon_01_r"))
    sec_world["alf_ribbon_r_1"] = make_transform(eye3, p_s1("dyn_ribbon_03_r"))

    # 3) 头发 & 头饰 26 骨
    hair_pos_map = {
        "alf_hback_m_0": "dyn_hairback_01_m",
        "alf_hback_m_1": "dyn_hairback_02_m",
        "alf_hback_l_0": "dyn_hairback_01_l",
        "alf_hback_l_1": "dyn_hairback_02_l",
        "alf_hback_r_0": "dyn_hairback_01_r",
        "alf_hback_r_1": "dyn_hairback_02_r",
        "alf_hbside_l_0": "dyn_hairbackside_01_l",
        "alf_hbside_l_1": "dyn_hairbackside_02_l",
        "alf_hbside_r_0": "dyn_hairbackside_01_r",
        "alf_hbside_r_1": "dyn_hairbackside_02_r",
        "alf_hside_l_0": "dyn_hairside_01_l",
        "alf_hside_l_1": "dyn_hairside_02_l",
        "alf_hside_r_0": "dyn_hairside_01_r",
        "alf_hside_r_1": "dyn_hairside_02_r",
        "alf_hsidedn_l_0": "dyn_hairside_01_dn_l",
        "alf_hsidedn_l_1": "dyn_hairside_02_dn_l",
        "alf_hsidedn_r_0": "dyn_hairside_01_dn_r",
        "alf_hsidedn_r_1": "dyn_hairside_02_dn_r",
        "alf_pigtail_l_0": "dyn_pigtail_01_l",
        "alf_pigtail_l_1": "dyn_pigtail_02_l",
        "alf_pigtail_r_0": "dyn_pigtail_01_r",
        "alf_pigtail_r_1": "dyn_pigtail_02_r",
        "alf_hfront_l": "dyn_hairfrontside_01_l",
        "alf_hfront_r": "dyn_hairfrontside_01_r",
        "alf_ahoge_0": "dyn_hairtop_01_m",
        "alf_ahoge_1": "dyn_hairtop_03_m",
    }
    for tgt, src in hair_pos_map.items():
        sec_world[tgt] = make_transform(eye3, p_s1(src))

    # 4) 后腰 S 型猫尾 4 骨
    for tb in cfg.PHYS_TAIL_BONES:
        sec_world[tb] = make_transform(eye3, tail_bone_pos_in[tb].copy())

    # 5) 胸前红领结 & 右腰怀表/链条 4 骨
    sec_world["alf_bow_l"] = make_transform(eye3, p_s1("dyn_bow_01_dn_l"))
    sec_world["alf_bow_r"] = make_transform(eye3, p_s1("dyn_bow_01_dn_r"))
    sec_world["alf_pendant_r"] = make_transform(eye3, p_s1("dyn_pendant_01_r"))
    sec_world["alf_chain_r"] = make_transform(eye3, p_s1("dyn_chain_01_r"))

    assert set(sec_world.keys()) == set(cfg.ALL_58_SEC_BONES), "sec_world mismatch!"
    rig_world.update(sec_world)
    return rig_world, skin_delta_by_src


# ---------------------------------------------------------------------------
# 3. 全量 266 带权重源骨 -> 128 目标骨精确权重映射器（0 遗漏硬断言！）
# ---------------------------------------------------------------------------
def build_bone_weight_mapper(
    rig_world: dict[str, np.ndarray],
    all_used_src_bones: set[str],
):
    z_pel = float(rig_world["ValveBiped.Bip01_Pelvis"][2, 3])
    z_sp4 = float(rig_world["ValveBiped.Bip01_Spine4"][2, 3])
    # 02 手册高胸两段直立帕累托宽均摊：跳过 Spine/Spine1/Spine2（Spine2 严格 0 权），
    # 在 [z_pel + 1.2", z_sp4 + 2.8"]（约 33.8" ~ 46.4"）平滑线性均摊 Pelvis -> Spine4
    z_skirt_pel_lock = z_pel + 1.80 * cfg.MODEL_SCALE_3P
    z_w_lo = z_pel + 1.20 * cfg.MODEL_SCALE_3P
    z_w_hi = z_sp4 + 2.80 * cfg.MODEL_SCALE_3P

    forearm_axes = {
        "L": (rig_world["ValveBiped.Bip01_L_Forearm"][:3, 3], rig_world["ValveBiped.Bip01_L_Hand"][:3, 3]),
        "R": (rig_world["ValveBiped.Bip01_R_Forearm"][:3, 3], rig_world["ValveBiped.Bip01_R_Hand"][:3, 3]),
    }

    torso_set = {
        "spine_01", "spine_02", "spine_03", "dyn_body_spine_01",
        "chest_1_l", "chest_2_l", "chest_1_r", "chest_2_r",
    }
    forearm_l_set = {
        "lowerarm_l", "lowerarm_twist_01_l", "lowerarm_fwd_l", "lowerarm_bck_l",
        "wrist_correctiveRoot_l", "cuff_01_f_l", "cuff_01_b_l", "cuff_01_up_l", "cuff_01_dn_l",
    }
    forearm_r_set = {
        "lowerarm_r", "lowerarm_twist_01_r", "lowerarm_fwd_r", "lowerarm_bck_r",
        "wrist_correctiveRoot_r", "cuff_01_f_r", "cuff_01_b_r", "cuff_01_up_r", "cuff_01_dn_r",
    }

    static_tbl: dict[str, list[tuple[str, float]]] = {
        # Pelvis & 固定腰饰/腰前软管
        "root": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "pelvis": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "backacc": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "Tube_l": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_pipeside_01_r": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_pipeside_02_r": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_pipeside_03_r": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_pipeside_04_r": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_body_thigh01_bck_l": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_body_thigh02_bck_l": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_body_thigh01_bck_r": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_body_thigh02_bck_r": [("ValveBiped.Bip01_Pelvis", 1.0)],
        "dyn_stick_01_r": [("ValveBiped.Bip01_Pelvis", 1.0)],
        # 颈、头与全部面部/牙/舌/眼/眉/高光骨 -> Head1
        "neck_01": [("ValveBiped.Bip01_Neck1", 1.0)],
        "head": [("ValveBiped.Bip01_Head1", 1.0)],
        "face_main": [("ValveBiped.Bip01_Head1", 1.0)],
        "jaw_01": [("ValveBiped.Bip01_Head1", 1.0)],
        "lipup_m": [("ValveBiped.Bip01_Head1", 1.0)],
        "lipdown_m": [("ValveBiped.Bip01_Head1", 1.0)],
        "angulusoris_l": [("ValveBiped.Bip01_Head1", 1.0)],
        "angulusoris_r": [("ValveBiped.Bip01_Head1", 1.0)],
        "upperteeth": [("ValveBiped.Bip01_Head1", 1.0)],
        "lowerteeth": [("ValveBiped.Bip01_Head1", 1.0)],
        "tongue_01": [("ValveBiped.Bip01_Head1", 1.0)],
        "tongue_02": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hair_main": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hairfront_01_m": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hairfront_02_m": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hairfront2_01_m": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hairfront2_02_m": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hairtop_01_r": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hairtop_02_r": [("ValveBiped.Bip01_Head1", 1.0)],
        "dyn_hairtop_03_r": [("ValveBiped.Bip01_Head1", 1.0)],
        # 领结固定部 & 胸章 -> Spine4；领结下摆 -> alf_bow_l/r
        "dyn_sign_01_l": [("ValveBiped.Bip01_Spine4", 1.0)],
        "dyn_bow_01_up_l": [("ValveBiped.Bip01_Spine4", 1.0)],
        "dyn_bow_01_up_r": [("ValveBiped.Bip01_Spine4", 1.0)],
        "dyn_bow_01_dn_l": [("ValveBiped.Bip01_Spine4", 0.25), ("alf_bow_l", 0.75)],
        "dyn_bow_02_dn_l": [("alf_bow_l", 1.0)],
        "dyn_bow_01_dn_r": [("ValveBiped.Bip01_Spine4", 0.25), ("alf_bow_r", 0.75)],
        "dyn_bow_02_dn_r": [("alf_bow_r", 1.0)],
        # 右腰怀表与链条
        "dyn_pendant_01_r": [("ValveBiped.Bip01_Pelvis", 0.25), ("alf_pendant_r", 0.75)],
        "dyn_chain_01_r": [("ValveBiped.Bip01_Pelvis", 0.30), ("alf_chain_r", 0.70)],
        "dyn_chain_02_r": [("alf_chain_r", 1.0)],
        # 左腰挎包 dyn_acc_01_l 随动左前侧裙摆
        "dyn_acc_01_l": [("alf_skirt_02_root", 0.85), ("alf_skirt_02_hem", 0.15)],
        # 呆毛 2 节
        "dyn_hairtop_01_m": [("ValveBiped.Bip01_Head1", 0.20), ("alf_ahoge_0", 0.80)],
        "dyn_hairtop_02_m": [("alf_ahoge_0", 0.50), ("alf_ahoge_1", 0.50)],
        "dyn_hairtop_03_m": [("alf_ahoge_1", 1.0)],
    }

    # 左右对称面部/眼/眉/高光骨 -> Head1
    for sl in ("l", "r"):
        for fb in (
            f"upeyelid_{sl}", f"loweyelid_{sl}", f"insideeye_{sl}", f"outsideeye_{sl}",
            f"eyebrow01_{sl}", f"eyebrow02_{sl}", f"eyebrow03_{sl}",
            f"eyeBall_{sl}", f"iris_{sl}", f"pupil_{sl}",
            f"highlight_01_{sl}", f"highlight_02_{sl}", f"highlight_03_{sl}", f"highlight_04_{sl}",
        ):
            static_tbl[fb] = [("ValveBiped.Bip01_Head1", 1.0)]

    # 四肢、锁骨、肩托、手与 30 指骨
    for side, sl in (("L", "l"), ("R", "r")):
        static_tbl[f"clavicle_{sl}"] = [(f"ValveBiped.Bip01_{side}_Clavicle", 1.0)]
        # 露肩花边肩托原挂 clavicle，混合 55% Spine4 + 45% Clavicle 防止走路过度耸起
        for sv in (
            f"dyn_sleeve_01_{sl}", f"dyn_sleeve_02_{sl}",
            f"dyn_sleeve_01_f_{sl}", f"dyn_sleeve_02_f_{sl}",
            f"dyn_sleeve_01_b_{sl}", f"dyn_sleeve_02_b_{sl}",
        ):
            static_tbl[sv] = [("ValveBiped.Bip01_Spine4", 0.55), (f"ValveBiped.Bip01_{side}_Clavicle", 0.45)]
        for ua in (
            f"upperarm_{sl}", f"upperarm_ft_01_{sl}", f"upperarm_twist_01_{sl}",
            f"upperarm_in_{sl}", f"upperarm_out_{sl}", f"upperarm_bicep_{sl}", f"upperarm_tricep_{sl}",
        ):
            static_tbl[ua] = [(f"ValveBiped.Bip01_{side}_UpperArm", 1.0)]
        static_tbl[f"hand_{sl}"] = [(f"ValveBiped.Bip01_{side}_Hand", 1.0)]
        for f_idx, fn in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            static_tbl[f"{fn}_01_{sl}"] = [(f"ValveBiped.Bip01_{side}_Finger{f_idx}", 1.0)]
            static_tbl[f"{fn}_02_{sl}"] = [(f"ValveBiped.Bip01_{side}_Finger{f_idx}1", 1.0)]
            static_tbl[f"{fn}_03_{sl}"] = [(f"ValveBiped.Bip01_{side}_Finger{f_idx}2", 1.0)]

        # 下肢（Remilia 双骨足 IK：foot/ball 全入 alf_foot_l/r，Bip01_Foot/Toe0 严格 0 权）
        for th in (f"thigh_{sl}", f"thigh_twist_01_{sl}", f"dyn_body_thigh01_{sl}"):
            static_tbl[th] = [(f"ValveBiped.Bip01_{side}_Thigh", 1.0)]
        for ca in (f"calf_{sl}", f"calf_twist_01_{sl}", f"calf_fix_{sl}", f"calf_knee_{sl}", f"calf_kneeBack_{sl}"):
            static_tbl[ca] = [(f"ValveBiped.Bip01_{side}_Calf", 1.0)]
        static_tbl[f"foot_{sl}"] = [(f"alf_foot_{sl}", 1.0)]
        static_tbl[f"ball_{sl}"] = [(f"alf_foot_{sl}", 1.0)]

    # 护裙 10 链平滑分段映射（root -> hem）
    skirt_prefix_to_chain = [
        ("dyn_skirtfront_", "_m", 0, 3),
        ("dyn_skirtfront_", "_l", 1, 3),
        ("dyn_skirtfrontside_", "_l", 2, 4),
        ("dyn_skirtside_", "_l", 3, 4),
        ("dyn_skirtbackside_", "_l", 4, 6),
        ("dyn_skirtback_", "_m", 5, 4),
        ("dyn_skirtbackside_", "_r", 6, 6),
        ("dyn_skirtside_", "_r", 7, 4),
        ("dyn_skirtfrontside_", "_r", 8, 4),
        ("dyn_skirtfront_", "_r", 9, 3),
    ]
    for pref, suf, cid, n_seg in skirt_prefix_to_chain:
        rt = f"alf_skirt_{cid:02d}_root"
        hm = f"alf_skirt_{cid:02d}_hem"
        for seg in range(1, n_seg + 1):
            bn = f"{pref}{seg:02d}{suf}"
            if seg == 1:
                static_tbl[bn] = [("ValveBiped.Bip01_Pelvis", 0.20), (rt, 0.80)]
            elif seg == 2:
                if n_seg <= 3:
                    static_tbl[bn] = [(rt, 0.55), (hm, 0.45)]
                else:
                    static_tbl[bn] = [(rt, 0.72), (hm, 0.28)]
            elif seg == 3:
                if n_seg == 3:
                    static_tbl[bn] = [(rt, 0.15), (hm, 0.85)]
                elif n_seg == 4:
                    static_tbl[bn] = [(rt, 0.35), (hm, 0.65)]
                else:
                    static_tbl[bn] = [(rt, 0.50), (hm, 0.50)]
            elif seg == 4:
                if n_seg == 4:
                    static_tbl[bn] = [(hm, 1.0)]
                else:
                    static_tbl[bn] = [(rt, 0.20), (hm, 0.80)]
            else:
                static_tbl[bn] = [(hm, 1.0)]

    # 猫爪垂带 2×2
    for sl in ("l", "r"):
        r0, r1 = f"alf_ribbon_{sl}_0", f"alf_ribbon_{sl}_1"
        static_tbl[f"dyn_ribbon_01_{sl}"] = [(r0, 1.0)]
        static_tbl[f"dyn_ribbon_02_{sl}"] = [(r0, 0.65), (r1, 0.35)]
        static_tbl[f"dyn_ribbon_03_{sl}"] = [(r0, 0.20), (r1, 0.80)]
        static_tbl[f"dyn_ribbon_04_{sl}"] = [(r1, 1.0)]

    # 头发 & Hat01 耳饰 26 骨映射
    static_tbl["dyn_hairback_01_m"] = [("alf_hback_m_0", 1.0)]
    static_tbl["dyn_hairback_02_m"] = [("alf_hback_m_1", 1.0)]
    for sl in ("l", "r"):
        static_tbl[f"dyn_hairback_01_{sl}"] = [(f"alf_hback_{sl}_0", 1.0)]
        static_tbl[f"dyn_hairback_02_{sl}"] = [(f"alf_hback_{sl}_1", 1.0)]
        static_tbl[f"dyn_hairbackside_01_{sl}"] = [(f"alf_hbside_{sl}_0", 1.0)]
        static_tbl[f"dyn_hairbackside_02_{sl}"] = [(f"alf_hbside_{sl}_1", 1.0)]

        static_tbl[f"dyn_hairside_01_{sl}"] = [(f"alf_hside_{sl}_0", 1.0)]
        static_tbl[f"dyn_hairside_02_{sl}"] = [(f"alf_hside_{sl}_0", 0.35), (f"alf_hside_{sl}_1", 0.65)]
        static_tbl[f"dyn_hairside_03_{sl}"] = [(f"alf_hside_{sl}_1", 1.0)]

        static_tbl[f"dyn_hairside_01_dn_{sl}"] = [(f"alf_hsidedn_{sl}_0", 1.0)]
        static_tbl[f"dyn_hairside_02_dn_{sl}"] = [(f"alf_hsidedn_{sl}_0", 0.35), (f"alf_hsidedn_{sl}_1", 0.65)]
        static_tbl[f"dyn_hairside_03_dn_{sl}"] = [(f"alf_hsidedn_{sl}_1", 1.0)]

        static_tbl[f"dyn_pigtail_01_{sl}"] = [(f"alf_pigtail_{sl}_0", 1.0)]
        static_tbl[f"dyn_pigtail_02_{sl}"] = [(f"alf_pigtail_{sl}_0", 0.30), (f"alf_pigtail_{sl}_1", 0.70)]
        static_tbl[f"dyn_pigtail_03_{sl}"] = [(f"alf_pigtail_{sl}_1", 1.0)]

        static_tbl[f"dyn_hairfrontside_01_{sl}"] = [("ValveBiped.Bip01_Head1", 0.35), (f"alf_hfront_{sl}", 0.65)]
        static_tbl[f"dyn_hairfrontside_02_{sl}"] = [(f"alf_hfront_{sl}", 1.0)]
        static_tbl[f"dyn_hairfrontside_03_{sl}"] = [(f"alf_hfront_{sl}", 1.0)]
        static_tbl[f"dyn_hair_01_{sl}"] = [("ValveBiped.Bip01_Head1", 0.40), (f"alf_hfront_{sl}", 0.60)]
        static_tbl[f"dyn_hair_02_{sl}"] = [(f"alf_hfront_{sl}", 1.0)]

    # 后腰猫尾 15 节管骨 -> 4 节物理骨 alf_tail_01..04（平滑线性插值，第 1 节带 25% Pelvis 咬合后腰圆口）
    # 原名：dyn_pipeback_01_m .. dyn_pipeback_09_m, dyn_pipeback_010_m .. dyn_pipeback_015_m
    for idx in range(1, 16):
        bn = f"dyn_pipeback_0{idx}_m"
        t = (idx - 1) / 14.0 * 3.0  # 0.0 -> 3.0
        i0 = int(math.floor(t))
        i1 = min(3, i0 + 1)
        frac = t - i0
        if idx == 1:
            static_tbl[bn] = [("ValveBiped.Bip01_Pelvis", 0.25), ("alf_tail_01", 0.75)]
        elif i0 == i1 or frac < 1e-4:
            static_tbl[bn] = [(cfg.PHYS_TAIL_BONES[i0], 1.0)]
        else:
            static_tbl[bn] = [(cfg.PHYS_TAIL_BONES[i0], 1.0 - frac), (cfg.PHYS_TAIL_BONES[i1], frac)]

    # 断言 100% 覆盖所有非零权重源骨（0 遗漏铁律！）
    unmapped = sorted(
        b for b in all_used_src_bones
        if b not in static_tbl and b not in torso_set and b not in forearm_l_set and b not in forearm_r_set
    )
    assert not unmapped, f"Unmapped weighted source bones found ({len(unmapped)}): {unmapped}"

    def map_vertex_weights(
        pos: np.ndarray,
        jlist: list[str],
        b_arr: np.ndarray,
        w_arr: np.ndarray,
        is_skirt_region: bool = False,
    ) -> list[tuple[str, float]]:
        agg: dict[str, float] = defaultdict(float)
        torso_tot = 0.0
        fa_l_tot = 0.0
        fa_r_tot = 0.0
        for k in range(len(w_arr)):
            w = float(w_arr[k])
            if w <= 1e-6:
                continue
            bn = jlist[int(b_arr[k])]
            if bn in torso_set:
                torso_tot += w
            elif bn in forearm_l_set:
                fa_l_tot += w
            elif bn in forearm_r_set:
                fa_r_tot += w
            else:
                for tgt, tw in static_tbl[bn]:
                    agg[tgt] += w * tw

        # 前臂旋前 VRD 分摊（每顶最多相邻 2 骨防破 3 权重上限）
        for side, ftot in (("L", fa_l_tot), ("R", fa_r_tot)):
            if ftot > 1e-6:
                p0, p1 = forearm_axes[side]
                dv = p1 - p0
                t = float(np.clip(np.dot(pos - p0, dv) / max(float(np.dot(dv, dv)), 1e-6), 0.0, 1.0))
                if t <= 0.5:
                    a = t * 2.0
                    agg[f"ValveBiped.Bip01_{side}_Forearm"] += ftot * (1.0 - a)
                    agg[f"ValveBiped.Bip01_{side}_Ulna"] += ftot * a
                else:
                    a = (t - 0.5) * 2.0
                    agg[f"ValveBiped.Bip01_{side}_Ulna"] += ftot * (1.0 - a)
                    agg[f"ValveBiped.Bip01_{side}_Wrist"] += ftot * a

        # 02 帕累托宽均摊：跳过 Spine/Spine1/Spine2，线性宽均摊 Pelvis -> Spine4
        if torso_tot > 1e-6:
            z = float(pos[2])
            if is_skirt_region and z < z_skirt_pel_lock:
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot
            elif z <= z_w_lo:
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot
            elif z <= z_w_hi:
                a = (z - z_w_lo) / max(z_w_hi - z_w_lo, 1e-4)
                agg["ValveBiped.Bip01_Pelvis"] += torso_tot * (1.0 - a)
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
# 4. 背面大露背细绑带 100% 皮肤同频权重同步
# ---------------------------------------------------------------------------
def sync_back_strap_weights(
    body_pos: np.ndarray,
    body_pi: np.ndarray,
    body_tmi: np.ndarray,
    body_mats: list[str],
    body_links: list[list[tuple[str, float]]],
    pel_y: float,
    pel_z: float,
) -> int:
    """对大露背区域紧贴背部皮肤的细绑带与衣缘顶点，100% 从最近背部皮肤三角面重心同步骨骼权重。"""
    skin_mi = body_mats.index("MI_AlfDefault_C_Skin01_A")
    tris = body_pi.reshape(-1, 3)
    skin_tris = tris[body_tmi == skin_mi]

    z_lo = pel_z + 4.5 * cfg.MODEL_SCALE_3P
    z_hi = pel_z + 16.0 * cfg.MODEL_SCALE_3P
    y_back_cut = pel_y + 0.70 * cfg.MODEL_SCALE_3P

    back_skin_data = []
    back_skin_centers = []
    for a, b, c in skin_tris:
        pa, pb, pc = body_pos[int(a)], body_pos[int(b)], body_pos[int(c)]
        cen = (pa + pb + pc) / 3.0
        if cen[1] > y_back_cut and z_lo <= cen[2] <= z_hi and abs(cen[0]) < 4.5 * cfg.MODEL_SCALE_3P:
            back_skin_data.append((pa, pb, pc, body_links[int(a)], body_links[int(b)], body_links[int(c)]))
            back_skin_centers.append(cen)
    assert len(back_skin_data) > 50, f"Unexpectedly few back skin triangles: {len(back_skin_data)}"
    back_skin_centers = np.array(back_skin_centers, dtype=np.float64)

    cloth_mis = {body_mats.index("MI_AlfDefault_C_Body01_A"), body_mats.index("MI_AlfDefault_C_Body01_B01")}
    cloth_vis = np.unique(tris[np.isin(body_tmi, list(cloth_mis))].ravel())

    synced = 0
    max_dist = 0.60 * cfg.MODEL_SCALE_3P  # ~1.5 cm
    for vi in cloth_vis:
        vi = int(vi)
        pt = body_pos[vi]
        if pt[1] <= y_back_cut + 0.15 or not (z_lo <= pt[2] <= z_hi) or abs(pt[0]) >= 4.2 * cfg.MODEL_SCALE_3P:
            continue
        # 排除后腰猫尾与护裙骨主导的顶点
        cur_bones = {bn for bn, _ in body_links[vi]}
        if any(bn.startswith("alf_tail_") or bn.startswith("alf_skirt_") for bn in cur_bones):
            continue
        d2c = np.sum((back_skin_centers - pt) ** 2, axis=1)
        cand = np.argpartition(d2c, min(16, len(d2c) - 1))[:16]
        bd2, b_bary, b_ci = 1e18, None, -1
        for ci in cand:
            pa, pb, pc = back_skin_data[ci][:3]
            _, bary, d2 = closest_point_on_triangle(pt, pa, pb, pc)
            if d2 < bd2:
                bd2, b_bary, b_ci = d2, bary, ci
        if math.sqrt(bd2) <= max_dist:
            _, _, _, la, lb, lc = back_skin_data[b_ci]
            w_acc: dict[str, float] = defaultdict(float)
            for bw_i, lks in zip(b_bary, (la, lb, lc)):
                for bn, w in lks:
                    w_acc[bn] += bw_i * w
            top3 = sorted(((bn, w) for bn, w in w_acc.items() if w > 1e-6), key=lambda x: (-x[1], x[0]))[:3]
            tot = sum(w for _, w in top3)
            if tot > 1e-6:
                body_links[vi] = [(bn, w / tot) for bn, w in top3]
                synced += 1
    print(f"  [Back Strap Sync] 100% synced {synced} back-strap / open-back trim vertices to back skin triangles.")
    return synced


# ---------------------------------------------------------------------------
# 5. SMD / VTA / DefineBones / QC / Anim 清洗工具
# ---------------------------------------------------------------------------
def write_skeleton_smd_lines(nodes: list[tuple[int, str, int]], world: dict[str, np.ndarray]) -> list[str]:
    id2nm = {i: n for i, n, _ in nodes}
    out = ["version 1", "nodes"]
    for i, nm, par in nodes:
        out.append(f'  {i} "{nm}" {par}')
    out.extend(["end", "skeleton", "  time 0"])
    for i, nm, par in nodes:
        M = world[nm] if par < 0 else (np.linalg.inv(world[id2nm[par]]) @ world[nm])
        rx, ry, rz = mat_to_euler(M[:3, :3])
        tx, ty, tz = M[:3, 3]
        out.append(f"    {i} {tx:.6f} {ty:.6f} {tz:.6f} {rx:.6f} {ry:.6f} {rz:.6f}")
    out.append("end")
    return out


def write_mesh_smd(
    path: Path,
    nodes: list[tuple[int, str, int]],
    world: dict[str, np.ndarray],
    tris_records: list[tuple[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, float]]]]]],
) -> None:
    nm2id = {n: i for i, n, _ in nodes}
    out = write_skeleton_smd_lines(nodes, world)
    out.append("triangles")
    for mat_name, corners in tris_records:
        out.append(mat_name)
        for p, n, u, lks in corners:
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
    out = write_skeleton_smd_lines(nodes, world)
    assert out[-1] == "end"
    out.pop()
    for fidx, _, _, _ in frames:
        if fidx > 0:
            out.append(f"time {fidx}")
    out.append("end")
    out.append("vertexanimation")
    f0_pos = frames[0][2]
    f0_nrm = frames[0][3]
    out.append("time 0")
    for i in range(len(f0_pos)):
        p, n = f0_pos[i], f0_nrm[i]
        out.append(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    for fidx, fnm, fpos, fnrm in frames[1:]:
        out.append(f"time {fidx}")
        disp = np.linalg.norm(fpos - f0_pos, axis=1)
        for i in np.flatnonzero(disp > 1e-6):
            p, n = fpos[i], fnrm[i]
            out.append(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    out.append("end")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_definebones_qci(path: Path, nodes: list[tuple[int, str, int]], world: dict[str, np.ndarray]) -> None:
    id2nm = {i: n for i, n, _ in nodes}
    lines = ["// Silver Palace Alf (Zoey) 128-bone hierarchy"]
    for _, nm, par in nodes:
        pnm = id2nm[par] if par >= 0 else ""
        M = world[nm] if par < 0 else (np.linalg.inv(world[pnm]) @ world[nm])
        rx, ry, rz = mat_to_euler(M[:3, :3])
        tx, ty, tz = M[:3, 3]
        lines.append(
            f'$definebone "{nm}" "{pnm}" {tx:.6f} {ty:.6f} {tz:.6f} '
            f'{math.degrees(ry):.6f} {math.degrees(rz):.6f} {math.degrees(rx):.6f} '
            f'0 0 0 0 0 0'
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sync_qc_templates_and_anims(
    valid_bone_names: set[str],
    ref_world: dict[str, np.ndarray],
    nodes_128: list[tuple[int, str, int]],
) -> None:
    """同步公共 QCI 模板与动画 SMD 至本工程 source/shared/，执行严格骨名子集过滤与 _light 骨长归一化。"""
    for qci_nm in ("attachment.qci", "hbox.qci", "bonemerge.qci", "poseparameter.qci", "ikchain.qci", "ikautoplaylock.qci"):
        dst_qci = cfg.SHARED_DIR / qci_nm
        if qci_nm == "attachment.qci" and dst_qci.is_file():
            # 保护本工程已按 1.1.0 实测精校的挂点文件，避免重跑 p1 时被公共模板静默覆写
            print(f"  [Skip] Preserving custom {dst_qci.name} (not overwriting from dev/shared/qc_templates)")
            continue
        shutil.copy2(cfg.DEV_SHARED_QC_TEMPLATES / qci_nm, dst_qci)

    # 拷贝 anims 与 teenangst_light_anims 本地副本后再清洗（严禁修改 dev/shared/sequences！）
    if cfg.ANIMS_DIR.exists():
        shutil.rmtree(cfg.ANIMS_DIR)
    shutil.copytree(cfg.DEV_SHARED_SEQUENCES / "anims", cfg.ANIMS_DIR)

    if cfg.LIGHT_ANIMS_DIR.exists():
        shutil.rmtree(cfg.LIGHT_ANIMS_DIR)
    shutil.copytree(cfg.DEV_SHARED_SEQUENCES / "teenangst_light_anims", cfg.LIGHT_ANIMS_DIR)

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
            p = ln.strip().split('"')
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

    for smd_p in sorted(cfg.ANIMS_DIR.glob("*.smd")):
        process_smd(smd_p, normalize_lengths=False)
    for smd_p in sorted(cfg.LIGHT_ANIMS_DIR.glob("*.smd")):
        process_smd(smd_p, normalize_lengths=(smd_p.name == "dlc1_intro_zoey_idle.smd"))
    print("  [Anim Subset Gate] Synced QC templates & filtered anims/ + _light anims to strict 128-bone subset.")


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
        "    localvar jaw_blend",
        "    localvar jaw_eff",
        "    localvar jaw_gate",
        "    localvar fn_sum",
        "    localvar fn_gate",
        "    localvar pk_sum",
        "    localvar pk_gate",
        "    localvar raw_open",
        "    localvar raw_round",
        "    localvar raw_oo",
        "    localvar raw_ee",
        "    localvar raw_wide",
        "    localvar mouth_sum",
        "    localvar mouth_scale",
        "    %lip_suppress = max(0,1-min(1,presser*0.90+bite*0.65))",
        "    %jaw_blend = jaw_drop/(jaw_drop+jaw_clencher+0.0001)",
        "    %jaw_eff = min(1.15,jaw_drop*%jaw_blend)",
        "    %jaw_gate = min(1,%jaw_eff*2.50)",
        "    %fn_sum = left_funneler+right_funneler",
        "    %fn_gate = max(%jaw_gate,min(1,max(0,%fn_sum-0.90)*1.10))",
        "    %pk_sum = left_puckerer+right_puckerer",
        "    %pk_gate = max(%jaw_gate,min(1,max(0,%pk_sum-0.60)*1.25))",
        "    %raw_open = min(1,%jaw_eff*(0.75+min(0.35,(left_mouth_drop+right_mouth_drop)*0.175)))*%lip_suppress",
        "    %raw_round = min(1,max(lip_pucker,%fn_sum*0.28*%fn_gate))*%lip_suppress",
        "    %raw_oo = min(1,%pk_sum*0.45*%pk_gate)*%lip_suppress",
        "    %raw_ee = min(1,(left_part+right_part)*0.42*%jaw_gate)*max(0,1-min(1,%jaw_eff*0.70))*%lip_suppress",
        "    %raw_wide = min(1,max(mouth_widen,(left_stretcher+right_stretcher)*0.42*%jaw_gate))*max(0,1-min(1,%jaw_eff*0.55))*%lip_suppress",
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
        lines.extend(["", '$proceduralbones "../shared/alf_correctives.vrd"'])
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
# 6. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("=== [P1 Build 3P] Loading P0 Alf Extracted Assets & Zoey 68-Bone Reference ===")
    meta = json.loads((cfg.ORIG_SRC_DIR / "alf_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "alf_data.npz")
    m2in = cfg.METERS_TO_INCHES * cfg.MODEL_SCALE_3P

    # 1. 加载全部 4 个网格到可修改的字典
    meshes: dict[str, dict] = {}
    for mname in cfg.ROLE_MESH_NAMES:
        minfo = meta["meshes"][mname]
        meshes[mname] = {
            "pos_m": npz[f"mesh__{mname}__pos"].astype(np.float64).copy(),
            "pi": npz[f"mesh__{mname}__pi"].astype(np.int32).copy(),
            "norm": npz[f"mesh__{mname}__norm"].astype(np.float64).copy(),
            "uv0": npz[f"mesh__{mname}__uv0"].astype(np.float64).copy(),
            "bw": npz[f"mesh__{mname}__bw"].astype(np.float64).copy(),
            "bi": npz[f"mesh__{mname}__bi"].astype(np.int32).copy(),
            "tmi": npz[f"mesh__{mname}__tri_mat_idx"].astype(np.int32).copy(),
            "mats": list(minfo["materials"]),
            "jlist": list(minfo["jlist"]),
            "shape_keys": list(minfo["shape_keys"]),
        }

    bone_heads_m = {
        b["name"]: np.array(b["head_w"], dtype=np.float64)
        for b in meta["armature"]["bones"]
    }

    # 2. 后腰猫尾 S 型保长弯曲（在米制坐标系先做，保持 100% 原始尺寸比例）
    tail_report = {}
    if cfg.TAIL_S_CURVE_ENABLED:
        bm = meshes["SK_AlfDefault_C_Body01"]
        tail_bone_pos_m, tail_report = bend_tail_mesh_and_bones(
            bm["pos_m"], bm["pi"], bm["norm"], bm["bi"], bm["bw"], bm["jlist"], bone_heads_m
        )
    else:
        tail_bone_pos_m = {
            "alf_tail_01": bone_heads_m["dyn_pipeback_02_m"],
            "alf_tail_02": bone_heads_m["dyn_pipeback_06_m"],
            "alf_tail_03": bone_heads_m["dyn_pipeback_010_m"],
            "alf_tail_04": bone_heads_m["dyn_pipeback_014_m"],
        }

    # 3. 加载官方 Zoey 68 骨并按 POSE_MODE="tpose" (0.0°) 构造目标参考骨架
    zoey_bones_off, zoey_world_off = rpk.load_official_zoey_ref(drop_6_attachments=True)
    vb68, zoey_world = rpk.build_ref_pose(
        zoey_bones_off,
        pose_mode=cfg.POSE_MODE,
        arm_drop_deg=cfg.ARM_DROP_DEG,
        clavicle_drop_deg=cfg.CLAVICLE_DROP_DEG,
    )
    print(
        f"  [Pose Mode] pose_mode={cfg.POSE_MODE}, arm_drop_deg={cfg.ARM_DROP_DEG:.1f}°, "
        f"clavicle_drop_deg={cfg.CLAVICLE_DROP_DEG:.1f}° (68-bone official Zoey ref)"
    )

    # 4. 转换至 Source 1 英寸坐标系 + 02 标配 Pelvis_Y 对齐 + 鞋底接地 z_min = 0.0200"
    raw_pelvis_y_in = 0.5 * (float(bone_heads_m["thigh_l"][1]) + float(bone_heads_m["thigh_r"][1])) * m2in
    y_shift0 = float(zoey_world["ValveBiped.Bip01_Pelvis"][1, 3]) - raw_pelvis_y_in

    # 找最低点（排除 Special01_A）
    all_z_min_in = min(
        float(meshes[m]["pos_m"][:, 2].min()) * m2in
        for m in cfg.ROLE_MESH_NAMES
    )
    z_shift0 = cfg.SHOES_TARGET_Z_MIN - all_z_min_in

    src_bone_pos_in: dict[str, np.ndarray] = {}
    for bn, pm in bone_heads_m.items():
        p = pm * m2in
        p[1] += y_shift0
        p[2] += z_shift0
        src_bone_pos_in[bn] = p

    tail_bone_pos_in: dict[str, np.ndarray] = {}
    for bn, pm in tail_bone_pos_m.items():
        p = pm * m2in
        p[1] += y_shift0
        p[2] += z_shift0
        tail_bone_pos_in[bn] = p

    for mname, md in meshes.items():
        p_in = md["pos_m"] * m2in
        p_in[:, 1] += y_shift0
        p_in[:, 2] += z_shift0
        md["pos"] = p_in

    print(
        f"  [02 Global Align] scale={cfg.MODEL_SCALE_3P:.2f}x, y_shift0={y_shift0:+.4f}\" "
        f"(Pelvis_Y -> {zoey_world['ValveBiped.Bip01_Pelvis'][1,3]:+.4f}\"), z_shift0={z_shift0:+.4f}\""
    )

    # 5. 构建 128 骨骨架与 DQS 四肢/五指变换矩阵表
    rig_world, skin_delta_by_src = build_alf_rig(src_bone_pos_in, tail_bone_pos_in, vb68, zoey_world)

    # 6. 应用 DQS 对齐至标准 0.0° T-Pose（完整更新顶点坐标与 Loop 法线）
    print(f"=== [P1 Build 3P] Applying Dual-Quaternion Skinning (DQS) {cfg.POSE_MODE} Alignment ===")
    eye_qr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eye_qd = np.zeros(4, dtype=np.float64)
    src_dq_by_name = {bn: rigid_mat_to_dq(M) for bn, M in skin_delta_by_src.items()}

    dqs_moved_total = 0
    for mname, md in meshes.items():
        jlist = md["jlist"]
        bw, bi = md["bw"], md["bi"]
        pos = md["pos"]
        pi = md["pi"]
        norm = md["norm"]
        jid_to_dq = {i: src_dq_by_name[bn] for i, bn in enumerate(jlist) if bn in src_dq_by_name}
        if not jid_to_dq:
            continue
        vert_R: dict[int, np.ndarray] = {}
        for vi in range(len(pos)):
            has_dq = False
            for k in range(bw.shape[1]):
                if bw[vi, k] > 1e-6 and int(bi[vi, k]) in jid_to_dq:
                    has_dq = True
                    break
            if not has_dq:
                continue
            qr_acc = np.zeros(4, dtype=np.float64)
            qd_acc = np.zeros(4, dtype=np.float64)
            q_ref = None
            w_sum = 0.0
            for k in range(bw.shape[1]):
                w = float(bw[vi, k])
                if w <= 1e-6:
                    continue
                w_sum += w
                qr, qd = jid_to_dq.get(int(bi[vi, k]), (eye_qr, eye_qd))
                if q_ref is None:
                    q_ref = qr
                elif float(np.dot(qr, q_ref)) < 0.0:
                    qr = -qr
                    qd = -qd
                qr_acc += w * qr
                qd_acc += w * qd
            if w_sum > 1e-6:
                qr_acc /= w_sum
                qd_acc /= w_sum
            M = dq_to_rigid_mat(qr_acc, qd_acc)
            pos[vi] = (M @ np.append(pos[vi], 1.0))[:3]
            vert_R[vi] = M[:3, :3]
            dqs_moved_total += 1
        # 同步旋转 Loop 法线
        if vert_R:
            for li in range(len(pi)):
                R_v = vert_R.get(int(pi[li]))
                if R_v is not None:
                    nn = R_v @ norm[li]
                    norm[li] = nn / max(float(np.linalg.norm(nn)), 1e-10)

    # 二次接地精修（确保 DQS 后鞋底精准落在 z_min = 0.0200"）
    shoe_z_min = float(meshes["SK_AlfDefault_C_Body01"]["pos"][:, 2].min())
    z_corr = cfg.SHOES_TARGET_Z_MIN - shoe_z_min
    if abs(z_corr) > 1e-6:
        for md in meshes.values():
            md["pos"][:, 2] += z_corr
        for k in rig_world:
            rig_world[k][2, 3] += z_corr
    print(f"  DQS aligned {dqs_moved_total:,} vertices; shoes z_min={float(meshes['SK_AlfDefault_C_Body01']['pos'][:,2].min()):.4f}\" (z_corr={z_corr:+.4f}\")")

    # 7. Remilia 双骨足部 IK：alf_foot_l/r 驻守真实脚踝 (~2.99")，0 权 Bip01_L/R_Foot 下移至 FOOT_IK_TARGET_Z
    orig_ankle_world = {}
    for hname, par_nm, foot_nm in cfg.FOOT_HELPER_BONES:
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

    # 8. 组装 128 骨节点表（父骨严格先于子骨）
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

    # 9. 统计所有保留可见顶点实际使用的源骨，执行 100% 全覆盖权重映射
    print("=== [P1 Build 3P] Mapping Weighted Source Bones -> 128 Target Bones ===")
    all_used_src_bones: set[str] = set()
    kept_vis_by_mesh: dict[str, np.ndarray] = {}
    for mname, md in meshes.items():
        tris = md["pi"].reshape(-1, 3)
        tmi = md["tmi"]
        mats = md["mats"]
        keep_mask = np.ones(len(tmi), dtype=bool)
        for mi, mn in enumerate(mats):
            if mn in cfg.DROP_SRC_MATERIALS:
                keep_mask &= (tmi != mi)
        md["keep_tri_mask"] = keep_mask
        kvis = np.unique(tris[keep_mask].ravel())
        kept_vis_by_mesh[mname] = kvis
        bw, bi, jlist = md["bw"], md["bi"], md["jlist"]
        for vi in kvis:
            for k in range(bw.shape[1]):
                if bw[vi, k] > 1e-6:
                    all_used_src_bones.add(jlist[int(bi[vi, k])])

    map_w = build_bone_weight_mapper(rig_world, all_used_src_bones)

    # 识别裙摆区域顶点（Body01_A / Body01_B01 中 z < 腰线的部分）
    z_waist_skirt = float(np.mean([rig_world[f"alf_skirt_{c:02d}_root"][2, 3] for c in range(10)]))
    for mname, md in meshes.items():
        pos = md["pos"]
        jlist = md["jlist"]
        bi, bw = md["bi"], md["bw"]
        is_body = (mname == "SK_AlfDefault_C_Body01")
        # 标记属于 Body01_A / Body01_B01 的顶点（不含 Skin01_A 与 Body01_B02 白丝腿！）
        skirt_cand_set = set()
        if is_body:
            tris = md["pi"].reshape(-1, 3)
            sk_mis = {md["mats"].index("MI_AlfDefault_C_Body01_A"), md["mats"].index("MI_AlfDefault_C_Body01_B01")}
            skirt_cand_set = set(int(v) for v in np.unique(tris[np.isin(md["tmi"], list(sk_mis))].ravel()))
        md["links"] = [
            map_w(pos[vi], jlist, bi[vi], bw[vi], is_skirt_region=(vi in skirt_cand_set))
            for vi in range(len(pos))
        ]

    # 10. 背面大露背细绑带 100% 皮肤同频权重同步
    bm = meshes["SK_AlfDefault_C_Body01"]
    pel_p = rig_world["ValveBiped.Bip01_Pelvis"][:3, 3]
    back_strap_synced = sync_back_strap_weights(
        bm["pos"], bm["pi"], bm["tmi"], bm["mats"], bm["links"], float(pel_p[1]), float(pel_p[2])
    )

    # 11. 护裙腰下过量 Pelvis 释放 + 4 轮羽化 + 断崖消除（L1 >= 1.2 清零）
    cx_sk, cy_sk = float(pel_p[0]), float(pel_p[1])
    root_az_deg = []
    for _c in range(10):
        _pr = rig_world[f"alf_skirt_{_c:02d}_root"][:3, 3]
        root_az_deg.append((_c, math.degrees(math.atan2(float(_pr[0] - cx_sk), -float(_pr[1] - cy_sk)))))

    b_tris = bm["pi"].reshape(-1, 3)
    sk_mis = [bm["mats"].index("MI_AlfDefault_C_Body01_A"), bm["mats"].index("MI_AlfDefault_C_Body01_B01")]
    skirt_tri_ids = np.flatnonzero(np.isin(bm["tmi"], sk_mis))
    # 仅包含带护裙骨权重或处于裙摆区 (z < z_waist_skirt + 0.6", 且非鞋子 z > 18") 的顶点
    skirt_v_set = set()
    for vi in np.unique(b_tris[skirt_tri_ids].ravel()):
        vi = int(vi)
        if 18.0 * cfg.MODEL_SCALE_3P < bm["pos"][vi, 2] <= z_waist_skirt + 0.8 * cfg.MODEL_SCALE_3P:
            if not any(bn.startswith("alf_tail_") or bn.startswith("alf_ribbon_") or bn in ("alf_pendant_r", "alf_chain_r") for bn, _ in bm["links"][vi]):
                skirt_v_set.add(vi)

    pel_released_cnt = 0
    for vi in skirt_v_set:
        p = bm["pos"][vi]
        if p[2] >= z_waist_skirt:
            continue
        du = dict(bm["links"][vi])
        wp = du.get("ValveBiped.Bip01_Pelvis", 0.0)
        if wp <= 1e-5:
            continue
        # 跳过纯 Pelvis 绑定的腰带/包（须已有护裙骨或处于前向裙摆区）
        has_skirt_b = any(bn.startswith("alf_skirt_") for bn in du)
        az_v = math.degrees(math.atan2(float(p[0] - cx_sk), -float(p[1] - cy_sk)))
        if not has_skirt_b and abs(az_v) > 105.0:
            continue
        if p[2] > z_waist_skirt - 0.35 * cfg.MODEL_SCALE_3P:
            continue
        t_z = float(np.clip((p[2] - (z_waist_skirt - 1.80 * cfg.MODEL_SCALE_3P)) / (1.80 * cfg.MODEL_SCALE_3P), 0.0, 1.0))
        w_cap = 0.80 * (t_z ** 1.35)
        if wp <= w_cap + 1e-5:
            continue
        excess = wp - w_cap
        du["ValveBiped.Bip01_Pelvis"] = w_cap
        exist_roots = [(bn, w) for bn, w in du.items() if bn.startswith("alf_skirt_") and bn.endswith("_root")]
        if exist_roots:
            rt_sum = sum(w for _, w in exist_roots)
            for bn, w in exist_roots:
                du[bn] = du.get(bn, 0.0) + excess * (w / max(rt_sum, 1e-8))
        else:
            dists = sorted((abs(((az_v - az_c + 180.0) % 360.0) - 180.0), c_i) for c_i, az_c in root_az_deg)
            d0, c0 = dists[0]
            d1, c1 = dists[1]
            inv0, inv1 = 1.0 / max(d0, 1.0), 1.0 / max(d1, 1.0)
            du[f"alf_skirt_{c0:02d}_root"] = du.get(f"alf_skirt_{c0:02d}_root", 0.0) + excess * (inv0 / (inv0 + inv1))
            du[f"alf_skirt_{c1:02d}_root"] = du.get(f"alf_skirt_{c1:02d}_root", 0.0) + excess * (inv1 / (inv0 + inv1))
        top3 = sorted(((b, w) for b, w in du.items() if w > 1e-6), key=lambda x: (-x[1], x[0]))[:3]
        tot = sum(w for _, w in top3)
        bm["links"][vi] = [(b, w / tot) for b, w in top3]
        pel_released_cnt += 1
    print(f"  [Thigh-Root Pelvis Release] Released excess Pelvis lock on {pel_released_cnt} upper-skirt verts (z<{z_waist_skirt:.2f}\")")

    # 洛天依式“局部只拉伸接触大腿那一小片”权重分界精调：
    # 仅将正对左右大腿前外上沿 (±24° ~ ±46°) 的柔软裙面平滑过渡给前腿柔拱链 01/09，
    # 保持外侧宽大黑花裙、左腰挎包 (dyn_acc_01_l) 与猫爪垂带稳守在低角垂落的 02/08 上，彻底避免整圈飞碟翻盖！
    local_arch_shifted = 0
    acc_jid = bm["jlist"].index("dyn_acc_01_l") if "dyn_acc_01_l" in bm["jlist"] else -1
    for vi in skirt_v_set:
        if acc_jid >= 0 and any(int(bm["bi"][vi, k]) == acc_jid and bm["bw"][vi, k] > 0.10 for k in range(bm["bw"].shape[1])):
            continue
        p = bm["pos"][vi]
        az_v = math.degrees(math.atan2(float(p[0] - cx_sk), -float(p[1] - cy_sk)))
        abs_az = abs(az_v)
        if not (24.0 <= abs_az <= 56.0):
            continue
        src_c, dst_c = (2, 1) if az_v > 0.0 else (8, 9)
        src_r, src_h = f"alf_skirt_{src_c:02d}_root", f"alf_skirt_{src_c:02d}_hem"
        dst_r, dst_h = f"alf_skirt_{dst_c:02d}_root", f"alf_skirt_{dst_c:02d}_hem"
        du = dict(bm["links"][vi])
        w_sr, w_sh = du.get(src_r, 0.0), du.get(src_h, 0.0)
        if (w_sr + w_sh) <= 1e-4:
            continue
        # 宽幅柔和渐变融合 (24°..56°，最大转入 0.65)，避免 01/02 交界处黑花边撕裂断层
        t_b = (abs_az - 24.0) / 32.0
        ratio = 0.65 * (1.0 - t_b * t_b * (3.0 - 2.0 * t_b))
        if w_sr > 1e-5:
            mv = w_sr * ratio
            du[src_r] = w_sr - mv
            du[dst_r] = du.get(dst_r, 0.0) + mv
        if w_sh > 1e-5:
            mv = w_sh * ratio
            du[src_h] = w_sh - mv
            du[dst_h] = du.get(dst_h, 0.0) + mv
        top3 = sorted(((b, w) for b, w in du.items() if w > 1e-6), key=lambda x: (-x[1], x[0]))[:3]
        tot = sum(w for _, w in top3)
        bm["links"][vi] = [(b, w / tot) for b, w in top3]
        local_arch_shifted += 1
    print(f"  [Local Thigh-Arch Split] Smoothly localized {local_arch_shifted} front-thigh skirt verts (±22°~48°) onto 01/09 (outer 02/08 stays draped).")

    # 护裙邻接平滑与断崖消除（只针对含护裙骨顶点的边，避免波及硬质挂环或怀表）
    skirt_adj: dict[int, set[int]] = defaultdict(set)
    for ti in skirt_tri_ids:
        a, b, c = int(b_tris[ti, 0]), int(b_tris[ti, 1]), int(b_tris[ti, 2])
        if a in skirt_v_set and b in skirt_v_set and c in skirt_v_set:
            if any(
                bn.startswith("alf_skirt_")
                for v in (a, b, c)
                for bn, _ in bm["links"][v]
            ):
                skirt_adj[a].update((b, c))
                skirt_adj[b].update((a, c))
                skirt_adj[c].update((a, b))

    for _feather in range(4):
        upd_f = {}
        for u, nbs in skirt_adj.items():
            du = dict(bm["links"][u])
            if du.get("ValveBiped.Bip01_Pelvis", 0.0) >= 0.20 or any(k.startswith("ValveBiped.Bip01_Spine") for k in du):
                continue
            acc: dict[str, float] = defaultdict(float)
            for bn, w in bm["links"][u]:
                acc[bn] += 0.65 * w
            inv_n = 0.35 / max(1, len(nbs))
            for nb in nbs:
                for bn, w in bm["links"][nb]:
                    if bn == "ValveBiped.Bip01_Pelvis" or bn.startswith("ValveBiped.Bip01_Spine"):
                        continue
                    acc[bn] += inv_n * w
            top3 = sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:3]
            tot = sum(w for _, w in top3)
            if tot > 1e-8:
                upd_f[u] = [(b, w / tot) for b, w in top3]
        for u, lks in upd_f.items():
            bm["links"][u] = lks

    def link_l1(l1: list[tuple[str, float]], l2: list[tuple[str, float]]) -> float:
        d1, d2 = dict(l1), dict(l2)
        return sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2))

    for _pass in range(28):
        cliff_edges = []
        cliff_vs = set()
        for u, nbs in skirt_adj.items():
            for v in nbs:
                if u < v and link_l1(bm["links"][u], bm["links"][v]) >= 1.10:
                    cliff_edges.append((u, v))
                    cliff_vs.add(u)
                    cliff_vs.add(v)
        if not cliff_edges:
            break
        if _pass < 12:
            upd = {}
            for u in cliff_vs:
                acc = defaultdict(float)
                for bn, w in bm["links"][u]:
                    acc[bn] += 0.50 * w
                nbs = skirt_adj[u]
                inv_n = 0.50 / max(1, len(nbs))
                for nb in nbs:
                    for bn, w in bm["links"][nb]:
                        acc[bn] += inv_n * w
                top3 = sorted(acc.items(), key=lambda x: (-x[1], x[0]))[:3]
                tot = sum(w for _, w in top3)
                upd[u] = [(b, w / tot) for b, w in top3]
            for u, lks in upd.items():
                bm["links"][u] = lks
        else:
            for u, v in cliff_edges:
                if link_l1(bm["links"][u], bm["links"][v]) < 1.10:
                    continue
                du, dv = dict(bm["links"][u]), dict(bm["links"][v])
                keys = set(du) | set(dv)
                nu = sorted(((k, 0.70 * du.get(k, 0.0) + 0.30 * dv.get(k, 0.0)) for k in keys), key=lambda x: (-x[1], x[0]))[:3]
                nv = sorted(((k, 0.70 * dv.get(k, 0.0) + 0.30 * du.get(k, 0.0)) for k in keys), key=lambda x: (-x[1], x[0]))[:3]
                tu = sum(w for _, w in nu)
                tv = sum(w for _, w in nv)
                bm["links"][u] = [(b, w / tu) for b, w in nu]
                bm["links"][v] = [(b, w / tv) for b, w in nv]

    max_skirt_l1 = 0.0
    cliff_cnt = 0
    for u, nbs in skirt_adj.items():
        for v in nbs:
            if u < v:
                d = link_l1(bm["links"][u], bm["links"][v])
                max_skirt_l1 = max(max_skirt_l1, d)
                if d >= 1.20:
                    cliff_cnt += 1
    print(f"  [Skirt Smooth] max edge L1={max_skirt_l1:.4f}, cliffs(>=1.2)={cliff_cnt}")
    assert cliff_cnt == 0, f"Skirt still has {cliff_cnt} weight cliffs >= 1.2!"

    # 硬断言 Spine2 严格 0 权、Remilia 0 权足骨严格 0 权
    for mname, md in meshes.items():
        for vi in kept_vis_by_mesh[mname]:
            for bn, w in md["links"][int(vi)]:
                assert bn != "ValveBiped.Bip01_Spine2", f"Spine2 must have 0 weight! found in {mname}"
                assert bn not in (
                    "ValveBiped.Bip01_L_Foot", "ValveBiped.Bip01_R_Foot",
                    "ValveBiped.Bip01_L_Toe0", "ValveBiped.Bip01_R_Toe0",
                ), f"Remilia zero-weight bone {bn} has weight in {mname}"

    # 12. 面部处理：正面脸皮 75% 球面法线 + 口腔安全退让 + 22 帧纯净 VTA
    print("=== [P1 Build 3P] Processing BP0_face: Sphere Normals, Oral Retreat & 22-Frame VTA ===")
    fm = meshes["SK_AlfDefault_C_Face01"]
    f_pos = fm["pos"]
    f_pi = fm["pi"]
    f_tris_arr = f_pi.reshape(-1, 3)
    f_norm = fm["norm"]
    f_tmi = fm["tmi"]
    f_mats = fm["mats"]
    f_bw, f_bi, f_jlist = fm["bw"], fm["bi"], fm["jlist"]

    # 计算眼表精确中心与贴合眼窝的旋转枢轴（位于虹膜后方 0.85"，转 ±9° 位移 ~0.13" 零穿皮）
    pupil_mi = f_mats.index("MI_AlfDefault_C_Pupil01_A")
    iris_mi = f_mats.index("MI_AlfDefault_C_IrisRing01_A")
    cornea_mi = f_mats.index("MI_AlfDefault_C_Cornea01_A")
    face_skin_mi = f_mats.index("MI_AlfDefault_C_Face01_A")

    pupil_vis = np.unique(f_tris_arr[f_tmi == pupil_mi].ravel())
    pl_pts = f_pos[pupil_vis][f_pos[pupil_vis, 0] > 0.0]
    pr_pts = f_pos[pupil_vis][f_pos[pupil_vis, 0] < 0.0]
    eye_l_surf = pl_pts.mean(axis=0)
    eye_r_surf = pr_pts.mean(axis=0)
    eye_l_piv = eye_l_surf + np.array([0.0, +0.85 * cfg.MODEL_SCALE_3P, 0.0], dtype=np.float64)
    eye_r_piv = eye_r_surf + np.array([0.0, +0.85 * cfg.MODEL_SCALE_3P, 0.0], dtype=np.float64)
    eye_z_real = float(0.5 * (eye_l_surf[2] + eye_r_surf[2]))
    head_p = rig_world["ValveBiped.Bip01_Head1"][:3, 3]
    sphere_center = np.array([0.0, float(head_p[1]) + 0.35 * cfg.MODEL_SCALE_3P, eye_z_real - 0.50 * cfg.MODEL_SCALE_3P], dtype=np.float64)

    # 识别口腔牙齿/舌头顶点（绑定在 upperteeth / lowerteeth / tongue_01 / tongue_02）
    oral_jids = [f_jlist.index(b) for b in ("upperteeth", "lowerteeth", "tongue_01", "tongue_02") if b in f_jlist]
    oral_w = np.sum(np.where(np.isin(f_bi, oral_jids), f_bw, 0.0), axis=1)
    oral_vis = np.flatnonzero(oral_w > 0.1)
    oral_v_set = set(int(v) for v in oral_vis)

    # 正面脸皮（MI_AlfDefault_C_Face01_A 且非口腔内壁）执行 75% 球面法线平滑
    for ti in np.flatnonzero(f_tmi == face_skin_mi):
        for c in range(3):
            li = ti * 3 + c
            vi = int(f_pi[li])
            if vi in oral_v_set:
                continue
            p = f_pos[vi]
            if p[1] < head_p[1] + 0.40 * cfg.MODEL_SCALE_3P:
                sv = p - sphere_center
                sv /= max(float(np.linalg.norm(sv)), 1e-8)
                bl = 0.25 * f_norm[li] + 0.75 * sv
                f_norm[li] = bl / max(float(np.linalg.norm(bl)), 1e-8)

    # 口腔基态安全退让（确保闭嘴净距 >= 0.50"）
    face_skin_vis = np.unique(f_tris_arr[f_tmi == face_skin_mi].ravel())
    face_outer_vis = np.array([v for v in face_skin_vis if int(v) not in oral_v_set], dtype=np.int32)
    lip_mask = (
        (np.abs(f_pos[face_outer_vis, 0]) < 1.0 * cfg.MODEL_SCALE_3P)
        & (f_pos[face_outer_vis, 2] > head_p[2] - 0.7 * cfg.MODEL_SCALE_3P)
        & (f_pos[face_outer_vis, 2] < head_p[2] + 0.6 * cfg.MODEL_SCALE_3P)
    )
    lip_front_y = float(f_pos[face_outer_vis[lip_mask], 1].min())
    gap_before = float(f_pos[oral_vis, 1].min()) - lip_front_y
    retreat_dy = max(0.14 * cfg.MODEL_SCALE_3P, 0.56 * cfg.MODEL_SCALE_3P - gap_before)
    oral_retreat_vec = np.zeros_like(f_pos)
    oral_retreat_vec[oral_vis, 1] = retreat_dy
    f_pos += oral_retreat_vec
    gap_after = float(f_pos[oral_vis, 1].min()) - lip_front_y
    print(f"  [Oral Retreat] verts={len(oral_vis)}, dy=+{retreat_dy:.4f}\", oral_gap: {gap_before:+.4f}\" -> {gap_after:+.4f}\"")
    assert gap_after >= 0.50, f"Oral gap below 0.50\" gate: {gap_after}"

    # 13. 全局跨全部 4 网格（7 BodyParts）共点权重统一（硬门禁 coincident_diff_w == 0！）
    # 建立全局扁平列表 (mname, vi)
    flat_items: list[tuple[str, int]] = []
    flat_pos_list = []
    for mname in cfg.ROLE_MESH_NAMES:
        md = meshes[mname]
        for vi in kept_vis_by_mesh[mname]:
            flat_items.append((mname, int(vi)))
            flat_pos_list.append(md["pos"][int(vi)])
    flat_pos = np.array(flat_pos_list, dtype=np.float64)
    flat_pos_f32 = np.round(flat_pos, 6).astype(np.float32)

    n_flat = len(flat_items)
    uf_parent = list(range(n_flat))

    def _uf_find(a: int) -> int:
        while uf_parent[a] != a:
            uf_parent[a] = uf_parent[uf_parent[a]]
            a = uf_parent[a]
        return a

    def _uf_union(a: int, b: int) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            uf_parent[rb] = ra

    for arr_ref in (flat_pos_f32, flat_pos):
        buckets: dict[tuple[float, float, float], list[int]] = defaultdict(list)
        for fi in range(n_flat):
            p = arr_ref[fi]
            buckets[(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))].append(fi)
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
                for fi in range(n_flat):
                    p = flat_pos_f32[fi]
                    buckets[(round(float(p[0]) + ox, 4), round(float(p[1]) + oy, 4), round(float(p[2]) + oz, 4))].append(fi)
                for grp in buckets.values():
                    if len(grp) <= 1:
                        continue
                    g0 = grp[0]
                    p0 = flat_pos[g0]
                    for v in grp[1:]:
                        if float(np.linalg.norm(flat_pos[v] - p0)) <= 2.5e-4:
                            _uf_union(g0, v)

    r4_groups: dict[int, list[int]] = defaultdict(list)
    for fi in range(n_flat):
        r4_groups[_uf_find(fi)].append(fi)

    unified_cnt = 0
    for grp in r4_groups.values():
        if len(grp) <= 1:
            continue
        m0, v0 = flat_items[grp[0]]
        w0 = meshes[m0]["links"][v0]
        if any(meshes[flat_items[x][0]]["links"][flat_items[x][1]] != w0 for x in grp[1:]):
            merged: dict[str, float] = defaultdict(float)
            for x in grp:
                mx, vx = flat_items[x]
                for bn, w in meshes[mx]["links"][vx]:
                    merged[bn] += w
            top3 = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            tot = sum(w for _, w in top3)
            uni = [(b, w / tot) for b, w in top3]
            for x in grp:
                mx, vx = flat_items[x]
                meshes[mx]["links"][vx] = uni
            unified_cnt += 1
    print(f"  [Coincident Unify] Unified {unified_cnt} coincident vertex clusters across all 4 meshes / 7 BodyParts.")

    # 14. 极薄双面壁 ($nocull 0) vs 单层薄片 (*_sided, $nocull 1) 精准拆槽
    # 规则：对 Body01_A 与 Body01_B01：
    #   - 闭合水密壳 或 存在反向近共面配对 (dist <= 0.045" 约 1.15mm, dot(n1, n2) < -0.65) -> 主槽 body_a / body_b01 ($nocull 0, 零闪面！)
    #   - 无近距反向配对背面的开放单层薄片（裙底荷叶边、蕾丝单层片、袖口单层内缘等） -> *_sided ($nocull 1, 零漏背！)
    body_sided_flags = np.zeros(len(bm["tmi"]), dtype=bool)
    for src_mn, tgt_mn in (("MI_AlfDefault_C_Body01_A", "body_a"), ("MI_AlfDefault_C_Body01_B01", "body_b01")):
        mi = bm["mats"].index(src_mn)
        fi = np.flatnonzero(bm["tmi"] == mi)
        tris_m = b_tris[fi]
        p0, p1, p2 = bm["pos"][tris_m[:, 0]], bm["pos"][tris_m[:, 1]], bm["pos"][tris_m[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        fl = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(fl > 1e-10, fn / np.maximum(fl, 1e-10), 0.0)
        cen = (p0 + p1 + p2) / 3.0

        # A) 检测水密闭合连通块
        v2k = {}
        for vi in np.unique(tris_m.ravel()):
            p = bm["pos"][int(vi)]
            v2k[int(vi)] = (round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3))
        edge_tris: dict[tuple, list[int]] = defaultdict(list)
        for k, (a, b, c) in enumerate(tris_m):
            ka, kb, kc = v2k[int(a)], v2k[int(b)], v2k[int(c)]
            for u, v in ((ka, kb), (kb, kc), (kc, ka)):
                ek = (u, v) if u < v else (v, u)
                edge_tris[ek].append(k)
        vis_c = np.zeros(len(fi), dtype=bool)
        is_closed_tri = np.zeros(len(fi), dtype=bool)
        for t0 in range(len(fi)):
            if vis_c[t0]:
                continue
            q = [t0]
            vis_c[t0] = True
            comp = []
            while q:
                cur = q.pop()
                comp.append(cur)
                a, b, c = tris_m[cur]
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
                    (v2k[int(tris_m[k, 0])], v2k[int(tris_m[k, 1])]),
                    (v2k[int(tris_m[k, 1])], v2k[int(tris_m[k, 2])]),
                    (v2k[int(tris_m[k, 2])], v2k[int(tris_m[k, 0])]),
                )
                if len(edge_tris[(u, v) if u < v else (v, u)]) == 1
            )
            if b_edges == 0:
                is_closed_tri[comp] = True

        # B) 检测反向近共面薄壁对 (<= 0.055" 约 1.4mm, dot < -0.65)
        cell_size = 0.06
        bk: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for k in range(len(fi)):
            key = (
                int(math.floor(cen[k, 0] / cell_size)),
                int(math.floor(cen[k, 1] / cell_size)),
                int(math.floor(cen[k, 2] / cell_size)),
            )
            bk[key].append(k)
        is_opp_wall = np.zeros(len(fi), dtype=bool)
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

        # 开放且非反向双面壁 -> 归入 *_sided ($nocull 1)
        single_layer_mask = (~is_closed_tri) & (~is_opp_wall)
        body_sided_flags[fi[single_layer_mask]] = True
        print(
            f"  [Split Sided] {tgt_mn:8s}: total={len(fi):5d} -> main($nocull 0)={int((~single_layer_mask).sum()):5d} "
            f"(closed={int(is_closed_tri.sum())}, thin_wall={int(is_opp_wall.sum())}), "
            f"{tgt_mn}_sided($nocull 1)={int(single_layer_mask.sum()):5d}"
        )

    # 15. 构建 22 帧纯净 VTA（严格隔离于 bp_face，0 脸颈接缝污染）
    # 收集 bp_face 保留顶点（排除 MI_AlfDefault_C_Special01_A）
    f_keep_mask = fm["keep_tri_mask"]
    f_kept_vis = np.unique(f_tris_arr[f_keep_mask].ravel())
    # 局部 VTA 顶点索引映射：orig_vi -> local_vta_idx
    f_ovi = f_kept_vis.astype(np.int32)
    ovi_to_fvi = {int(v): i for i, v in enumerate(f_ovi)}
    f_vta_pos0 = f_pos[f_ovi].copy()
    # 估算每个 f_ovi 的平均法线（仅供 VTA 占位，QC 已启用 $DiscardVertexAnimationNormals）
    f_vta_nrm0 = np.zeros_like(f_vta_pos0)
    for ti in np.flatnonzero(f_keep_mask):
        for c in range(3):
            li = ti * 3 + c
            f_vta_nrm0[ovi_to_fvi[int(f_pi[li])]] += f_norm[li]
    nrm_lens = np.linalg.norm(f_vta_nrm0, axis=1, keepdims=True)
    f_vta_nrm0 = np.where(nrm_lens > 1e-8, f_vta_nrm0 / np.maximum(nrm_lens, 1e-8), np.array([0.0, -1.0, 0.0]))

    # 脸-颈接缝守护（与 Body01 Skin01_A 共点的顶点严格 0 VTA 位移）
    skin_mi = bm["mats"].index("MI_AlfDefault_C_Skin01_A")
    body_skin_keys = {
        (round(float(bm["pos"][int(v), 0]), 3), round(float(bm["pos"][int(v), 1]), 3), round(float(bm["pos"][int(v), 2]), 3))
        for v in np.unique(b_tris[bm["tmi"] == skin_mi].ravel())
    }
    neck_seam_fvis = [
        i for i in range(len(f_vta_pos0))
        if (round(float(f_vta_pos0[i, 0]), 3), round(float(f_vta_pos0[i, 1]), 3), round(float(f_vta_pos0[i, 2]), 3)) in body_skin_keys
    ]
    print(f"  [Neck Seam Guard] Detected {len(neck_seam_fvis)} face-neck coincident vertices in BP0_face.")

    # 眼部叠片顶点（Pupil + IrisRing + Cornea 参与视线旋转与闭眼内收）
    eye_overlay_ovis = set(
        int(v)
        for v in np.unique(f_tris_arr[np.isin(f_tmi, [pupil_mi, iris_mi, cornea_mi])].ravel())
    )
    f_is_eye_overlay = np.array([int(v) in eye_overlay_ovis for v in f_ovi], dtype=bool)
    f_oral_retreat = oral_retreat_vec[f_ovi]

    def get_sk_delta(sk_name: str) -> np.ndarray:
        key = f"mesh__SK_AlfDefault_C_Face01__sk__{sk_name}"
        assert key in npz, f"Missing Shape Key {sk_name!r} in alf_data.npz"
        return npz[key][f_ovi].astype(np.float64) * m2in

    # 校验左右眨眼 Shape Key 真实 X 侧
    d_bl = get_sk_delta("Eye_Close01_L")
    d_br = get_sk_delta("Eye_Close01_R")
    bl_mx = float(f_vta_pos0[np.linalg.norm(d_bl, axis=1) > 1e-3, 0].mean())
    br_mx = float(f_vta_pos0[np.linalg.norm(d_br, axis=1) > 1e-3, 0].mean())
    assert bl_mx > 0.0 and br_mx < 0.0, f"Unexpected Eye_Close01 X side: L={bl_mx}, R={br_mx}"
    print(f"  [Side Resolved] Eye_Close01 L_x={bl_mx:+.2f}\", R_x={br_mx:+.2f}\"")

    def make_vta_frame(
        sks: list[tuple[str, float]] | None = None,
        restore_oral: float = 0.0,
        eye_recess_side: str | None = None,
        eye_recess_dy: float = 0.14,
        eye_pitch_deg: float = 0.0,
        eye_yaw_deg: float = 0.0,
    ) -> np.ndarray:
        fp = f_vta_pos0.copy()
        if sks:
            for skn, w in sks:
                fp += w * get_sk_delta(skn)
        if restore_oral > 0.0:
            fp -= restore_oral * f_oral_retreat
        if eye_recess_side:
            for i in np.flatnonzero(f_is_eye_overlay):
                if (
                    eye_recess_side == "both"
                    or (eye_recess_side == "L" and fp[i, 0] >= 0.0)
                    or (eye_recess_side == "R" and fp[i, 0] <= 0.0)
                ):
                    fp[i, 1] += eye_recess_dy * cfg.MODEL_SCALE_3P
        if abs(eye_pitch_deg) > 1e-4 or abs(eye_yaw_deg) > 1e-4:
            R_eye = (
                axis_angle_mat(np.array([0.0, 0.0, 1.0]), math.radians(eye_yaw_deg))
                @ axis_angle_mat(np.array([1.0, 0.0, 0.0]), math.radians(-eye_pitch_deg))
            )
            for i in np.flatnonzero(f_is_eye_overlay):
                piv = eye_l_piv if fp[i, 0] >= 0.0 else eye_r_piv
                fp[i] = piv + R_eye @ (fp[i] - piv)
        if neck_seam_fvis:
            fp[neck_seam_fvis] = f_vta_pos0[neck_seam_fvis]
        return fp

    vta_frames = [
        (0,  "basis",               f_vta_pos0, f_vta_nrm0),
        (1,  "upper_left_lowerer",  make_vta_frame([("Eye_Close01_L", 1.0)], eye_recess_side="L", eye_recess_dy=0.14), f_vta_nrm0),
        (2,  "upper_right_lowerer", make_vta_frame([("Eye_Close01_R", 1.0)], eye_recess_side="R", eye_recess_dy=0.14), f_vta_nrm0),
        (3,  "mouth_open",          make_vta_frame([("output_mouth_A", 1.15)], restore_oral=0.90), f_vta_nrm0),
        (4,  "mouth_wide",          make_vta_frame([("output_mouth_E", 1.05)], restore_oral=0.80), f_vta_nrm0),
        (5,  "mouth_round",         make_vta_frame([("output_mouth_O", 1.05)], restore_oral=0.85), f_vta_nrm0),
        (6,  "mouth_closed",        make_vta_frame([("Mouth_Short", 0.70), ("output_mouth_BMP", 0.80)], restore_oral=0.0), f_vta_nrm0),
        (7,  "smile",               make_vta_frame([("Mouth_Smily02", 1.00)], restore_oral=0.35), f_vta_nrm0),
        (8,  "frown",               make_vta_frame([("Mouth_Angry01", 0.95)], restore_oral=0.0), f_vta_nrm0),
        (9,  "eyes_up",             make_vta_frame(eye_pitch_deg=+8.5), f_vta_nrm0),
        (10, "eyes_down",           make_vta_frame(eye_pitch_deg=-8.5), f_vta_nrm0),
        (11, "brow_up_l",           make_vta_frame([("Brow_Up_L", 1.0)]), f_vta_nrm0),
        (12, "brow_up_r",           make_vta_frame([("Brow_Up_R", 1.0)]), f_vta_nrm0),
        (13, "brow_down_l",         make_vta_frame([("Brow_Down_L", 1.0)]), f_vta_nrm0),
        (14, "brow_down_r",         make_vta_frame([("Brow_Down_R", 1.0)]), f_vta_nrm0),
        (15, "concern",             make_vta_frame([("Brow_Trouble_L", 0.85), ("Brow_Trouble_R", 0.85)]), f_vta_nrm0),
        (16, "wide_eyes",           make_vta_frame([("Eye_Surprise_L", 0.90), ("Eye_Surprise_R", 0.90)]), f_vta_nrm0),
        (17, "lip_tight",           make_vta_frame([("output_mouth_FV", 0.85), ("Mouth_Short", 0.40)], restore_oral=0.0), f_vta_nrm0),
        (18, "phoneme_oo",          make_vta_frame([("output_mouth_U", 1.05)], restore_oral=0.75), f_vta_nrm0),
        (19, "phoneme_ee",          make_vta_frame([("output_mouth_I", 1.05)], restore_oral=0.75), f_vta_nrm0),
        (20, "mouth_sad",           make_vta_frame([("Mouth_Sad01", 1.00)], restore_oral=0.0), f_vta_nrm0),
        (21, "eyes_left",           make_vta_frame(eye_yaw_deg=+9.0), f_vta_nrm0),
        (22, "eyes_right",          make_vta_frame(eye_yaw_deg=-9.0), f_vta_nrm0),
    ]

    flex_stats = {}
    for fidx, fnm, fpos, _ in vta_frames[1:]:
        disp = np.linalg.norm(fpos - f_vta_pos0, axis=1)
        moved = int((disp > 1e-5).sum())
        assert moved > 0, f"VTA frame {fidx} ({fnm}) has 0 moved vertices!"
        if neck_seam_fvis:
            assert float(disp[neck_seam_fvis].max()) == 0.0, f"Neck seam polluted in {fnm}!"
        flex_stats[fnm] = {"frame": fidx, "moved_verts": moved, "max_disp_in": round(float(disp.max()), 4)}
    print("  [VTA Check] All 22 flex frames non-empty, 0 neck-seam pollution.")

    # 16. 构建 ref.smd (60 非 Zoey 骨严格零 Delta 铁律！) + P1 站姿静态几何体检
    zoey_plus_sec_world, zd_stats = rpk.build_zero_delta_ref_with_secondary(nodes_128, rig_world, zoey_world)
    print(
        f"  [Zero-Delta Iron Rule] all_128 max_rot_diff={zd_stats['max_rot_diff_rad']:.2e} rad, "
        f"60_non_zoey max_pos={zd_stats['max_sec_pos_in']:.2e}\", max_rot={zd_stats['max_sec_rot_rad']:.2e} rad"
    )
    p1_standing_diag = rpk.diagnose_standing_rig(rig_world, zoey_world_off, verbose=True)

    # 17. 写出全部 SMD / VTA / DefineBones / Physics / 本地 QCI / 清洗 anims / Base QC
    pre_p4_old = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4_old.exists():
        shutil.rmtree(pre_p4_old)

    cfg.SHARED_DIR.mkdir(parents=True, exist_ok=True)
    cfg.QC_DIR.mkdir(parents=True, exist_ok=True)
    cfg.QA_DIR.mkdir(parents=True, exist_ok=True)

    rpk.write_skeleton_smd(cfg.SHARED_DIR / "ref.smd", nodes_128, zoey_plus_sec_world)
    rpk.write_skeleton_smd(cfg.SHARED_DIR / "proportions.smd", nodes_128, rig_world)
    write_definebones_qci(cfg.SHARED_DIR / "DefineBones.qci", nodes_128, rig_world)
    rpk.adapt_physics_smd(cfg.SHARED_DIR / "survivor_teenangst_physics.smd", rig_world)

    # 本地拷贝并修补布娃娃上臂限位（严禁修改 dev/shared/sequences/！）
    anim_qci_raw = (cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci").read_text(encoding="utf-8")
    anim_qci_patched = rpk.patch_ragdoll_upperarm_constraints(
        anim_qci_raw, pose_mode=cfg.POSE_MODE, arm_drop_deg=cfg.ARM_DROP_DEG
    )
    (cfg.QC_DIR / "animation_zoey.qci").write_text(anim_qci_patched, encoding="utf-8")
    shutil.copy2(cfg.DEV_SHARED_SEQUENCES / "animation_teenangst_light.qci", cfg.QC_DIR / "animation_teenangst_light.qci")
    print(f"  [Ragdoll Constraints] Patched local {cfg.QC_DIR / 'animation_zoey.qci'} for {cfg.POSE_MODE} ({cfg.ARM_DROP_DEG:.1f}°)")

    sync_qc_templates_and_anims(set(name_to_id.keys()), zoey_plus_sec_world, nodes_128)

    write_3p_qc(cfg.QC_DIR / "survivor_teenangst_base.qc", stage="base", eye_z=eye_z_real, is_light=False)

    # 18. 收集 7 个 BodyPart 三角形并写出 SMD + bp_face.vta
    bp_tris_map: dict[str, list] = {bp_name: [] for bp_name, _ in cfg.BODYPARTS_3P}
    mat_to_bp: dict[str, str] = {}
    for bp_name, mlist in cfg.BODYPARTS_3P:
        for m in mlist:
            mat_to_bp[m] = bp_name

    all_used_mats = Counter()
    for mname in cfg.ROLE_MESH_NAMES:
        md = meshes[mname]
        pos, norm, uv0, pi, tmi, mats, links = (
            md["pos"], md["norm"], md["uv0"], md["pi"], md["tmi"], md["mats"], md["links"]
        )
        is_body = (mname == "SK_AlfDefault_C_Body01")
        for ti in np.flatnonzero(md["keep_tri_mask"]):
            src_mat = mats[int(tmi[ti])]
            smat = cfg.SRC_MAT_TO_SOURCE[src_mat]
            if is_body and body_sided_flags[ti] and smat in ("body_a", "body_b01"):
                smat = f"{smat}_sided"
            bp_nm = mat_to_bp[smat]
            corners = []
            for c in range(3):
                li = ti * 3 + c
                vi = int(pi[li])
                corners.append((pos[vi], norm[li], uv0[li], links[vi]))
            bp_tris_map[bp_nm].append((smat, corners))
            all_used_mats[smat] += 1

    # BP[0] face 严格按由内到外顺序排列（face -> eye -> eye_iris_ring -> eye_cornea -> eye_lash_shadow）
    face_order = {m: i for i, m in enumerate(cfg.FACE_MAT_ORDER)}
    bp_tris_map["face"].sort(key=lambda item: face_order[item[0]])

    bp_summary = {}
    tot_tris = 0
    tot_unique_verts = 0
    for bp_name, _ in cfg.BODYPARTS_3P:
        tlist = bp_tris_map[bp_name]
        smd_p = cfg.SHARED_DIR / f"bp_{bp_name}.smd"
        write_mesh_smd(smd_p, nodes_128, rig_world, tlist)
        # 估算该 BodyPart 唯一顶点数（按坐标+UV+法线）
        n_tris_bp = len(tlist)
        # 粗估唯一顶点：按 (round pos, round uv) 去重检查 16-bit 65535 安全裕度
        uniq_v = len({
            (round(float(p[0]), 5), round(float(p[1]), 5), round(float(p[2]), 5), round(float(u[0]), 5), round(float(u[1]), 5))
            for _, corners in tlist
            for p, _, u, _ in corners
        })
        assert n_tris_bp < 43333 and uniq_v < 65535, f"BP {bp_name} exceeds Source 1 limit: verts={uniq_v}, tris={n_tris_bp}"
        tot_tris += n_tris_bp
        tot_unique_verts += uniq_v
        bp_summary[bp_name] = {"est_unique_verts": uniq_v, "tris": n_tris_bp}
        print(f"  BP[{bp_name:11s}]: est_verts={uniq_v:5d}, tris={n_tris_bp:5d}")

    write_vta(cfg.SHARED_DIR / "bp_face.vta", nodes_128, rig_world, vta_frames)
    assert tot_tris == cfg.EXPECTED_3P_TRIS, f"Triangle mismatch: {tot_tris} != {cfg.EXPECTED_3P_TRIS}"
    assert len(all_used_mats) <= 32, f"Material slots exceed 32: {len(all_used_mats)}"
    print(f"\n  TOTAL 3P: est_verts={tot_unique_verts:,}, tris={tot_tris:,} (100% lossless), material_slots={len(all_used_mats)}/32")

    np.savez(
        cfg.SHARED_DIR / "alf_rig_world.npz",
        **{f"bone__{k}": v for k, v in rig_world.items()},
        **{f"zoey__{k}": v for k, v in zoey_world.items()},
        **{f"orig_ankle__{k}": v for k, v in orig_ankle_world.items()},
    )

    p1_report = {
        "scale_3p": cfg.MODEL_SCALE_3P,
        "pose_mode": cfg.POSE_MODE,
        "arm_drop_deg": cfg.ARM_DROP_DEG,
        "clavicle_drop_deg": cfg.CLAVICLE_DROP_DEG,
        "bones_total": len(nodes_128),
        "tail_s_curve": tail_report,
        "standing_diag_static": p1_standing_diag,
        "shoes_z_min": round(float(bm["pos"][:, 2].min()), 4),
        "eye_z": round(eye_z_real, 4),
        "eye_l_surf": [round(float(x), 4) for x in eye_l_surf],
        "eye_l_piv": [round(float(x), 4) for x in eye_l_piv],
        "foot_ik_target_z": cfg.FOOT_IK_TARGET_Z,
        "pelvis_world": [round(float(x), 4) for x in rig_world["ValveBiped.Bip01_Pelvis"][:3, 3]],
        "l_thigh_local_yz": [
            round(float(x), 4)
            for x in (np.linalg.inv(rig_world["ValveBiped.Bip01_Pelvis"]) @ rig_world["ValveBiped.Bip01_L_Thigh"])[1:3, 3]
        ],
        "ref_vs_proportions_max_rot_diff": float(zd_stats["max_rot_diff_rad"]),
        "non_zoey_zero_delta_pos": float(zd_stats["max_sec_pos_in"]),
        "non_zoey_zero_delta_rot": float(zd_stats["max_sec_rot_rad"]),
        "back_strap_synced_verts": back_strap_synced,
        "skirt_pel_released_verts": pel_released_cnt,
        "skirt_max_edge_l1": round(max_skirt_l1, 4),
        "skirt_weight_cliffs_ge_1_2": cliff_cnt,
        "oral_retreat": {"verts": int(len(oral_vis)), "gap_before": round(gap_before, 4), "gap_after": round(gap_after, 4), "dy": round(retreat_dy, 4)},
        "unified_coincident_clusters": unified_cnt,
        "bodyparts": bp_summary,
        "total_tris": tot_tris,
        "material_slots_count": len(all_used_mats),
        "material_slots": dict(sorted(all_used_mats.items())),
        "flex_frames": flex_stats,
    }
    (cfg.QA_DIR / "p1_build_report.json").write_text(json.dumps(p1_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P1 Build 3P] ALL PASS -> {cfg.QA_DIR / 'p1_build_report.json'} ===")


if __name__ == "__main__":
    main()
