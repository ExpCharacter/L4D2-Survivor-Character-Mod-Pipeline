# -*- coding: utf-8 -*-
"""
物理骨 Source 1 +Z 轴对齐底层数学/SMD/仿真向后兼容模块。

新工程请直接导入纯净公共库 `dev/shared/lib/jiggle_z_align_kit.py`（零 legacy 残留）。
本模块保留完整符号导出以兼容历史工程脚本。
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

_LIB_DIR = str(Path(__file__).resolve().parent)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

from jiggle_z_align_kit import (  # noqa: E402, F401
    compute_jiggle_z_aligned_rot,
    euler_to_mat,
    mat_to_euler,
    min_rot_between,
    parse_smd_skeleton,
    rewrite_smd_skeleton,
    rot_deg,
    sim_chain_verify,
    step_jiggle_source1,
    write_definebones_qci,
)


# ---------------------------------------------------------------------------
# 数学基础：严格与 build_3p.py 一致的 ZYX 欧拉角与正交基工具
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


# 右手正交循环轮换矩阵：新 +X = 原 +Y，新 +Y = 原 +Z，新 +Z = 原 +X，det = +1
Q_CYC = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def min_rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """返回将单位向量 u 最小角旋转到单位向量 v 的 3x3 正交矩阵。"""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-12:
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ref)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
        return np.eye(3) + 2.0 * (K @ K)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    axis /= s
    ang = math.atan2(s, c)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def compute_jiggle_z_aligned_rot(
    R_old: np.ndarray,
    bone_origin: np.ndarray,
    child_origin: np.ndarray | None = None,
    weighted_vert_positions: np.ndarray | None = None,
    vert_weights: np.ndarray | None = None,
    fallback_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    通用物理骨局部 +Z 轴无损对齐原语（符合 Source 1 CJiggleBones + 03 手册铁律）：
      1. 有子骨时：将局部 +Z 最小角旋转至指向子骨的单位向量；
      2. 无子骨（叶骨）时：严禁盲目套用 Q_CYC，必须按该骨加权控制顶点的真实几何质心方向对齐 +Z；
      3. 硬断言输出矩阵满足正交性 (< 1e-12)、右手系 det == +1 且 Z·dir > 0.999999。

    返回：(R_new, seg_length_in)
    """
    bone_origin = np.asarray(bone_origin, dtype=np.float64)
    target_vec: np.ndarray | None = None
    seg_len = 0.0

    if child_origin is not None:
        dv = np.asarray(child_origin, dtype=np.float64) - bone_origin
        n = float(np.linalg.norm(dv))
        if n > 1e-6:
            target_vec = dv / n
            seg_len = n

    if target_vec is None and weighted_vert_positions is not None and len(weighted_vert_positions) > 0:
        pts = np.asarray(weighted_vert_positions, dtype=np.float64)
        w = (
            np.ones(len(pts), dtype=np.float64)
            if vert_weights is None
            else np.asarray(vert_weights, dtype=np.float64)
        )
        w_sum = float(w.sum())
        if w_sum > 1e-9:
            centroid = (pts * w[:, None]).sum(axis=0) / w_sum
            dv = centroid - bone_origin
            n = float(np.linalg.norm(dv))
            if n > 1e-6:
                target_vec = dv / n
                # 估算叶骨等效段长（最远 90 分位投影或 2 倍质心距）
                proj = (pts - bone_origin) @ target_vec
                seg_len = max(n, float(np.percentile(proj[proj > 0], 90)) if np.any(proj > 0) else n)

    if target_vec is None:
        assert fallback_dir is not None, (
            "Leaf jigglebone has neither child_origin nor valid weighted_vert_positions; supply fallback_dir explicitly."
        )
        fb = np.asarray(fallback_dir, dtype=np.float64)
        target_vec = fb / float(np.linalg.norm(fb))

    R_align = min_rot_between(R_old[:, 2], target_vec)
    R_new = R_align @ R_old
    assert float(np.dot(R_new[:, 2], target_vec)) > 0.999999, "Jigglebone +Z alignment dot check failed"
    assert float(np.linalg.norm(R_new.T @ R_new - np.eye(3))) < 1e-12, "Non-orthogonal R_new"
    assert abs(float(np.linalg.det(R_new)) - 1.0) < 1e-12, "Non-right-handed R_new"
    return R_new, seg_len


# ---------------------------------------------------------------------------
# SMD 读写（保留 nodes 与 triangles 逐字节不动，仅精准重写 skeleton 帧 0 行）
# ---------------------------------------------------------------------------
def parse_smd_skeleton(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    mode = None
    nodes: dict[int, tuple[str, int]] = {}
    locals_tf: dict[int, tuple[np.ndarray, tuple[float, float, float]]] = {}
    skel_line_idx: dict[int, int] = {}
    for li, ln in enumerate(lines):
        s = ln.strip()
        if s in ("nodes", "skeleton", "triangles", "end"):
            mode = None if s == "end" else s
            continue
        if mode == "nodes":
            m = re.match(r'^(\d+)\s+"([^"]+)"\s+(-?\d+)', s)
            if m:
                nodes[int(m.group(1))] = (m.group(2), int(m.group(3)))
        elif mode == "skeleton":
            parts = s.split()
            if len(parts) >= 7 and parts[0].lstrip("-").isdigit():
                bid = int(parts[0])
                p = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                r = (float(parts[4]), float(parts[5]), float(parts[6]))
                locals_tf[bid] = (p, r)
                skel_line_idx[bid] = li
    world: dict[str, np.ndarray] = {}
    name_to_id: dict[str, int] = {}
    for bid in sorted(nodes.keys()):
        nm, par = nodes[bid]
        name_to_id[nm] = bid
        p, r = locals_tf[bid]
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = euler_to_mat(*r)
        M[:3, 3] = p
        world[nm] = M if par < 0 else world[nodes[par][0]] @ M
    return lines, nodes, locals_tf, skel_line_idx, world, name_to_id


def rewrite_smd_skeleton(path: Path, new_locals: dict[int, tuple[np.ndarray, tuple[float, float, float]]]) -> None:
    lines, nodes, _, skel_line_idx, _, _ = parse_smd_skeleton(path)
    out = list(lines)
    for bid, (p, r) in new_locals.items():
        li = skel_line_idx[bid]
        # 保持原行首缩进风格（空格或无缩进）
        m_ind = re.match(r"^(\s*)", out[li])
        ind = m_ind.group(1) if m_ind else ""
        out[li] = f"{ind}{bid} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_definebones_qci(
    path: Path,
    nodes: dict[int, tuple[str, int]],
    new_locals: dict[int, tuple[np.ndarray, tuple[float, float, float]]],
    header_comment: str,
) -> None:
    lines = [header_comment]
    for bid in sorted(nodes.keys()):
        nm, par = nodes[bid]
        pnm = nodes[par][0] if par >= 0 else ""
        p, (rx, ry, rz) = new_locals[bid]
        # Source $definebone QAngle 顺序 (Pitch=Y, Yaw=Z, Roll=X)
        lines.append(
            f'$definebone "{nm}" "{pnm}" '
            f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
            f"{math.degrees(ry):.6f} {math.degrees(rz):.6f} {math.degrees(rx):.6f} 0 0 0 0 0 0"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 分组参数规格表（全部锁长、正 tip_mass=1.0、贴合原版 CS2 / Mod 工具柔顺手感 + 防穿模）
# 返回 (length, tip_mass, stiffness, damping, angle_constraint_deg)
# ---------------------------------------------------------------------------
def get_outfit2_jiggle_spec(bname: str, d_child: float) -> tuple[float, float, float, float, float]:
    # 1) hat2 头后大蝴蝶结（8 根：左上环 h11->h12、右上环 h13->h14、左下带 h15->h16、右下带 h17->h18）
    if bname in {"h11", "h13", "h15", "h17"}:
        return (d_child, 1.0, 45.0, 5.0, 36.0)
    if bname in {"h12", "h14", "h16", "h18"}:
        return (0.90, 1.0, 45.0, 5.0, 36.0)
    # 2) 呆毛 aho（2 根：h -> h1）
    if bname == "h":
        return (d_child, 1.0, 55.0, 5.5, 28.0)
    if bname == "h1":
        return (0.90, 1.0, 55.0, 5.5, 28.0)
    # 3) 后脑长发（11 根：h2->h3->h4, h5->h6->h7, h8->h9->h10, h19->h20）
    if bname in {"h2", "h3", "h5", "h6", "h8", "h9", "h19"}:
        return (d_child, 1.0, 50.0, 5.5, 34.0)
    if bname in {"h4", "h7", "h10", "h20"}:
        return (1.25, 1.0, 50.0, 5.5, 34.0)
    # 4) 裙摆中尾（16 根，8 根裙根保持 VRD 不动）
    if bname in {"sk5", "sk8", "sk11", "sk14", "sk17", "sk20", "sk23", "sk26"}:
        return (d_child, 1.0, 65.0, 7.0, 26.0)
    if bname in {"sk6", "sk9", "sk12", "sk15", "sk18", "sk21", "sk24", "sk27"}:
        return (2.40, 1.0, 65.0, 7.0, 26.0)
    # 5) 右胯挂饰（单骨，限制 16° 防穿胯，恢复真实弹性）
    if bname == "sk28":
        return (4.20, 1.0, 75.0, 7.5, 16.0)
    # 6) 背部天使翅膀 + 立体云朵小熊（6 根，分层递增角限防 3 节串联过度甩动穿背/穿肩）
    if bname in {"w1", "w4"}:
        return (d_child, 1.0, 85.0, 8.5, 16.0)
    if bname in {"w2", "w5"}:
        return (d_child, 1.0, 80.0, 8.0, 18.0)
    if bname in {"w3", "w6"}:
        return (2.60, 1.0, 75.0, 7.5, 20.0)
    raise ValueError(f"Unknown Outfit 2 jigglebone: {bname}")


def get_outfit1_jiggle_spec(bname: str, d_child: float) -> tuple[float, float, float, float, float]:
    # 1) 呆毛 aho（h -> h1）
    if bname == "h":
        return (d_child, 1.0, 55.0, 5.5, 28.0)
    if bname == "h1":
        return (0.90, 1.0, 55.0, 5.5, 28.0)
    # 2) 后脑长发（12 根原发 + 第 3 节补强 h21）
    if bname in {"h2", "h3", "h5", "h6", "h8", "h9", "h19", "h20"}:
        return (d_child, 1.0, 50.0, 5.5, 34.0)
    if bname in {"h4", "h7", "h10"}:
        return (1.25, 1.0, 50.0, 5.5, 34.0)
    if bname == "h21":
        return (0.90, 1.0, 50.0, 5.5, 30.0)
    # 3) 新增脸颊内/外垂发与额前刘海（保留保守防穿脸/穿眼角限，轻走线性呼吸不撞墙）
    if bname in {"hf_l_in_0", "hf_r_in_0"}:
        return (d_child, 1.0, 105.0, 9.5, 11.0)
    if bname in {"hf_l_in_1", "hf_r_in_1"}:
        return (1.30, 1.0, 90.0, 8.5, 14.0)
    if bname in {"hf_l_out_0", "hf_r_out_0"}:
        return (d_child, 1.0, 80.0, 8.0, 14.0)
    if bname in {"hf_l_out_1", "hf_r_out_1"}:
        return (1.80, 1.0, 65.0, 6.5, 17.0)
    if bname == "hf_bang_c":
        return (1.20, 1.0, 140.0, 12.0, 6.0)
    if bname in {"hf_bang_l", "hf_bang_r"}:
        return (0.90, 1.0, 140.0, 12.0, 6.5)
    # 4) 服饰 1 专属装饰/飘带/宽袖（23 根，原版 CS2 均为 k=35, c=5, ang=15°）
    if bname == "sk32":
        return (2.42, 1.0, 75.0, 7.5, 18.0)
    if bname == "sk33":
        return (2.82, 1.0, 75.0, 7.5, 18.0)
    if bname in {"sk44", "sk45"}:
        return (3.15, 1.0, 70.0, 7.0, 18.0)
    if bname in {"sk29", "sk30", "sk46", "sk47"}:
        return (d_child, 1.0, 60.0, 6.5, 18.0)
    if bname in {"sk31", "sk48"}:
        return (1.85, 1.0, 60.0, 6.5, 18.0)
    if bname in {"sk35", "sk36", "sk37", "sk40", "sk41", "sk42"}:
        return (d_child, 1.0, 65.0, 7.0, 18.0)
    if bname in {"sk38", "sk43"}:
        return (1.95, 1.0, 65.0, 7.0, 18.0)
    if bname in {"sk34", "sk39"}:
        return (5.50, 1.0, 65.0, 7.0, 16.0)
    if bname in {"sk", "sk2"}:
        return (4.20, 1.0, 70.0, 7.5, 16.0)
    if bname == "sk1":
        return (1.50, 1.0, 70.0, 7.5, 16.0)
    # 5) 背部天使翅膀 + 立体云朵小熊（6 根，同服饰 2 分层扇动防穿背）
    if bname in {"w1", "w4"}:
        return (d_child, 1.0, 85.0, 8.5, 16.0)
    if bname in {"w2", "w5"}:
        return (d_child, 1.0, 80.0, 8.0, 18.0)
    if bname in {"w3", "w6"}:
        return (2.60, 1.0, 75.0, 7.5, 20.0)
    raise ValueError(f"Unknown Outfit 1 jigglebone: {bname}")


def build_jigglebone_qci_text(jnames: list[str], specs: dict[str, tuple[float, float, float, float, float]], header: list[str]) -> str:
    lines = list(header)
    for b in jnames:
        length, tip_mass, stiff, damp, ang = specs[b]
        lines.extend(
            [
                f'$jigglebone "{b}"',
                "{",
                "\tis_flexible",
                "\t{",
                f"\t\tlength {length:.2f}",
                f"\t\ttip_mass {tip_mass:.1f}",
                f"\t\tpitch_stiffness {stiff:.1f}",
                f"\t\tpitch_damping {damp:.1f}",
                f"\t\tyaw_stiffness {stiff:.1f}",
                f"\t\tyaw_damping {damp:.1f}",
                "\t\talong_stiffness 100",
                "\t\talong_damping 0",
                f"\t\tangle_constraint {ang:.1f}",
                "\t}",
                "}",
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1:1 Source 1 CJiggleBones 源码级动力学仿真验证（60 FPS + 20 FPS 防炸骨测试）
# ---------------------------------------------------------------------------
def step_jiggle_source1(state, length, tip_mass, stiff, damp, ang_rad, goalMX, dt, length_locked=True):
    goalBase = goalMX[:3, 3].copy()
    goalLeft = goalMX[:3, 0].copy()
    goalUp = goalMX[:3, 1].copy()
    goalForward = goalMX[:3, 2].copy()
    goalTip = goalBase + length * goalForward
    if state["tipPos"] is None:
        state["tipPos"] = goalTip.copy()
        state["tipVel"] = np.zeros(3)
        state["tipAccel"] = np.zeros(3)

    state["tipAccel"][2] -= tip_mass
    error = goalTip - state["tipPos"]
    lx = float(np.dot(goalLeft, error))
    ly = float(np.dot(goalUp, error))
    vx = float(np.dot(goalLeft, state["tipVel"]))
    vy = float(np.dot(goalUp, state["tipVel"]))
    yawA = stiff * lx - damp * vx
    pitchA = stiff * ly - damp * vy
    if length_locked:
        state["tipAccel"] += yawA * goalLeft + pitchA * goalUp
    else:
        lz = float(np.dot(goalForward, error))
        vz = float(np.dot(goalForward, state["tipVel"]))
        alongA = 100.0 * lz
        state["tipAccel"] += yawA * goalLeft + pitchA * goalUp + alongA * goalForward

    state["tipVel"] += state["tipAccel"] * dt
    state["tipPos"] += state["tipVel"] * dt
    state["tipAccel"][:] = 0.0

    forward = state["tipPos"] - goalBase
    fn = float(np.linalg.norm(forward))
    forward = forward / fn if fn > 1e-9 else goalForward.copy()

    dot = float(np.clip(np.dot(forward, goalForward), -1.0, 1.0))
    ang = math.acos(dot)
    if dot < 0.0:
        ang = 2.0 * math.pi - ang
    if ang > ang_rad:
        maxBetween = length * math.sin(ang_rad)
        delta = goalTip - state["tipPos"]
        dn = float(np.linalg.norm(delta))
        if dn > 1e-9:
            delta /= dn
        state["tipPos"] = goalTip - maxBetween * delta
        forward = state["tipPos"] - goalBase
        fn = float(np.linalg.norm(forward))
        forward = forward / fn if fn > 1e-9 else goalForward.copy()

    if length_locked:
        state["tipPos"] = goalBase + length * forward
        state["tipVel"] -= float(np.dot(state["tipVel"], forward)) * forward

    left = np.cross(goalUp, forward)
    ln = float(np.linalg.norm(left))
    left = left / ln if ln > 1e-9 else goalLeft.copy()
    up = np.cross(forward, left)
    boneMX = np.eye(4)
    boneMX[:3, 0] = left
    boneMX[:3, 1] = up
    boneMX[:3, 2] = forward
    boneMX[:3, 3] = goalBase
    return boneMX


def rot_deg(R1, R2):
    tr = float(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def sim_chain_verify(world_new: dict[str, np.ndarray], nodes: dict, n2i: dict, specs: dict, chain: list[str], label: str):
    root = chain[0]
    par_nm = nodes[nodes[n2i[root]][1]][0]
    P0 = world_new[par_nm]
    M_locs = []
    prev_M = P0
    for bn in chain:
        M_locs.append(np.linalg.inv(prev_M) @ world_new[bn])
        prev_M = world_new[bn]
    last_M = world_new[chain[-1]]
    tip_w0 = last_M[:3, 3] + specs[chain[-1]][0] * last_M[:3, 2]
    tip_loc = (np.linalg.inv(last_M) @ np.append(tip_w0, 1.0))[:3]

    def run(mode, fps=60.0):
        dt = 1.0 / fps
        states = [{"tipPos": None} for _ in chain]
        # settle at rest (2s)
        for _ in range(int(2 * fps)):
            curP = P0
            for i, bn in enumerate(chain):
                L, m, k, c, ang = specs[bn]
                curP = step_jiggle_source1(states[i], L, m, k, c, math.radians(ang), curP @ M_locs[i], dt, True)
        sag_a = rot_deg((P0 @ M_locs[0])[:3, :3], step_jiggle_source1({"tipPos": states[0]["tipPos"].copy(), "tipVel": states[0]["tipVel"].copy(), "tipAccel": np.zeros(3)}, *specs[chain[0]][:4], math.radians(specs[chain[0]][4]), P0 @ M_locs[0], dt, True)[:3, :3])
        rest_rel = (np.linalg.inv(P0) @ (curP @ np.append(tip_loc, 1.0)))[:3]
        if mode == "sag":
            return sag_a, 0.0, float(np.linalg.norm((curP @ np.append(tip_loc, 1.0))[:3] - tip_w0))
        max_a0, max_al, max_sway = 0.0, 0.0, 0.0
        for step in range(int(3 * fps)):
            t = step * dt
            P = P0.copy()
            if mode == "walk":
                P[0, 3] += 0.5 * math.sin(2 * math.pi * 1.0 * t)
                P[1, 3] += 0.4 * math.sin(2 * math.pi * 2.0 * t)
                P[2, 3] += 0.6 * math.sin(2 * math.pi * 2.0 * t)
            elif mode == "run":
                if t < 0.5:
                    fwd = 220.0 * t
                elif t < 0.65:
                    u = (t - 0.5) / 0.15
                    fwd = 110.0 + 33.0 * (u - 0.5 * u * u)
                else:
                    fwd = 126.5
                P[1, 3] -= fwd
                P[2, 3] += 1.5 * math.sin(2 * math.pi * 2.8 * t) if t < 0.65 else 0.0
            else:  # violent 20fps stability test
                P[0, 3] += 18.0 * math.sin(2 * math.pi * 2.5 * t)
                P[1, 3] += 18.0 * math.cos(2 * math.pi * 2.0 * t)
                P[2, 3] += 6.0 * math.sin(2 * math.pi * 3.0 * t)
            curP = P
            for i, bn in enumerate(chain):
                gM = curP @ M_locs[i]
                L, m, k, c, ang = specs[bn]
                bM = step_jiggle_source1(states[i], L, m, k, c, math.radians(ang), gM, dt, True)
                assert np.all(np.isfinite(bM)), f"NaN/Inf blowup in {label} ({mode}@{fps}fps)!"
                a = rot_deg(gM[:3, :3], bM[:3, :3])
                if i == 0:
                    max_a0 = max(max_a0, a)
                if i == len(chain) - 1:
                    max_al = max(max_al, a)
                curP = bM
            cur_rel = (np.linalg.inv(P) @ (curP @ np.append(tip_loc, 1.0)))[:3]
            max_sway = max(max_sway, float(np.linalg.norm(cur_rel - rest_rel)))
        return max_a0, max_al, max_sway

    sag = run("sag", 60.0)
    wk = run("walk", 60.0)
    rn = run("run", 60.0)
    st20 = run("violent20", 20.0)
    assert sag[0] < 2.0, f"Excessive static sag on {label}: {sag[0]:.2f} deg"
    print(
        f"  {label:28s} | sag={sag[0]:4.2f}° | "
        f"Walk(r={wk[0]:4.1f}°,end={wk[1]:4.1f}°,tip={wk[2]:4.2f}\") | "
        f"Run(r={rn[0]:4.1f}°,end={rn[1]:4.1f}°,tip={rn[2]:4.2f}\") | "
        f"20fps_ok(max={st20[0]:4.1f}°)"
    )


# ---------------------------------------------------------------------------
# 主处理流程
# ---------------------------------------------------------------------------
def process_project(
    label: str,
    shared_dir: Path,
    bp_files: list[str],
    spec_fn,
    def_header: str,
    jig_header: list[str],
    sim_chains: list[tuple[str, list[str]]],
    apply: bool,
) -> None:
    print(f"\n==================== {label} ({'APPLY' if apply else 'DRY-RUN'}) ====================")
    _, nodes_p, loc_p, _, world_p, n2i_p = parse_smd_skeleton(shared_dir / "proportions.smd")
    _, nodes_r, loc_r, _, world_r, n2i_r = parse_smd_skeleton(shared_dir / "ref.smd")
    jnames = re.findall(r'\$jigglebone\s+"([^"]+)"', (shared_dir / "jigglebone.qci").read_text(encoding="utf-8"))
    jset = set(jnames)
    print(f"Total bones={len(nodes_p)}, Jigglebones to align & retune={len(jnames)}")

    # 构建子骨映射（仅统计同为 Jiggle 链的子骨，或任意子骨）
    kids = defaultdict(list)
    for bid, (nm, par) in nodes_p.items():
        if par >= 0:
            kids[nodes_p[par][0]].append(nm)

    # 1) 计算每根骨的新世界矩阵 world_p_new 和局部旋转变换 Q_by_name = R_old^T @ R_new
    world_p_new: dict[str, np.ndarray] = {}
    Q_by_name: dict[str, np.ndarray] = {}
    d_child_map: dict[str, float] = {}
    specs: dict[str, tuple[float, float, float, float, float]] = {}

    for bid in sorted(nodes_p.keys()):
        nm, _ = nodes_p[bid]
        M_old = world_p[nm]
        if nm not in jset:
            world_p_new[nm] = M_old.copy()
            Q_by_name[nm] = np.eye(3, dtype=np.float64)
            continue

        R_old = M_old[:3, :3]
        R_cyc = R_old @ Q_CYC  # 新 +Z = 原 +X
        if kids[nm]:
            c_nm = kids[nm][0]
            dv = world_p[c_nm][:3, 3] - M_old[:3, 3]
            d_ch = float(np.linalg.norm(dv))
            du = dv / d_ch
            d_child_map[nm] = d_ch
            R_align = min_rot_between(R_cyc[:, 2], du)
            R_new = R_align @ R_cyc
            assert float(np.dot(R_new[:, 2], du)) > 0.999999, f"Z align failed on {nm}"
        else:
            d_child_map[nm] = 0.0
            R_new = R_cyc
            assert float(np.dot(R_new[:, 2], R_old[:, 0])) > 0.999999, f"Leaf Z align failed on {nm}"

        # 正交与右手系断言
        assert float(np.linalg.norm(R_new.T @ R_new - np.eye(3))) < 1e-12, f"Non-orthogonal R_new on {nm}"
        assert abs(float(np.linalg.det(R_new)) - 1.0) < 1e-12, f"Non-RH det on {nm}"

        M_new = np.eye(4, dtype=np.float64)
        M_new[:3, :3] = R_new
        M_new[:3, 3] = M_old[:3, 3]
        world_p_new[nm] = M_new
        Q_by_name[nm] = R_old.T @ R_new
        specs[nm] = spec_fn(nm, d_child_map[nm])

    # 2) 重算 proportions.smd 与 ref.smd 的局部 (pos, euler)
    new_loc_p: dict[int, tuple[np.ndarray, tuple[float, float, float]]] = {}
    new_loc_r: dict[int, tuple[np.ndarray, tuple[float, float, float]]] = {}
    for bid in sorted(nodes_p.keys()):
        nm, par = nodes_p[bid]
        Q_self = Q_by_name[nm]
        Q_par = Q_by_name[nodes_p[par][0]] if par >= 0 else np.eye(3, dtype=np.float64)

        # proportions.smd
        p_old_p, r_old_p = loc_p[bid]
        R_loc_p_new = Q_par.T @ euler_to_mat(*r_old_p) @ Q_self
        p_loc_p_new = Q_par.T @ p_old_p
        new_loc_p[bid] = (p_loc_p_new, mat_to_euler(R_loc_p_new))

        # ref.smd
        p_old_r, r_old_r = loc_r[bid]
        R_loc_r_new = Q_par.T @ euler_to_mat(*r_old_r) @ Q_self
        p_loc_r_new = Q_par.T @ p_old_r
        new_loc_r[bid] = (p_loc_r_new, mat_to_euler(R_loc_r_new))

    # 3) 前向重建验证：世界原点 0 漂移、ref vs proportions 局部旋转差 = 0、欧拉回环误差 < 1e-10
    rec_world_p: dict[str, np.ndarray] = {}
    rec_world_r: dict[str, np.ndarray] = {}
    max_pos_err_p = 0.0
    max_pos_err_r = 0.0
    max_rot_diff_rp = 0.0
    max_mat_err_p = 0.0
    for bid in sorted(nodes_p.keys()):
        nm, par = nodes_p[bid]
        pp, rp = new_loc_p[bid]
        pr, rr = new_loc_r[bid]
        max_rot_diff_rp = max(max_rot_diff_rp, max(abs(a - b) for a, b in zip(rp, rr)))

        Mp = np.eye(4); Mp[:3, :3] = euler_to_mat(*rp); Mp[:3, 3] = pp
        Mr = np.eye(4); Mr[:3, :3] = euler_to_mat(*rr); Mr[:3, 3] = pr
        rec_world_p[nm] = Mp if par < 0 else rec_world_p[nodes_p[par][0]] @ Mp
        rec_world_r[nm] = Mr if par < 0 else rec_world_r[nodes_r[par][0]] @ Mr

        max_pos_err_p = max(max_pos_err_p, float(np.linalg.norm(rec_world_p[nm][:3, 3] - world_p[nm][:3, 3])))
        max_pos_err_r = max(max_pos_err_r, float(np.linalg.norm(rec_world_r[nm][:3, 3] - world_r[nm][:3, 3])))
        max_mat_err_p = max(max_mat_err_p, float(np.linalg.norm(rec_world_p[nm][:3, :3] - world_p_new[nm][:3, :3])))

    print(
        f"Math Invariants: world_pos_err(prop)={max_pos_err_p:.2e}\", world_pos_err(ref)={max_pos_err_r:.2e}\", "
        f"rot_roundtrip_err={max_mat_err_p:.2e}, ref_vs_prop_rot_diff={max_rot_diff_rp:.2e} rad"
    )
    assert max_pos_err_p < 1e-6 and max_pos_err_r < 1e-6
    assert max_mat_err_p < 1e-6
    assert max_rot_diff_rp < 1e-6

    # 4) 1:1 Source 1 动力学仿真验证
    print("Source 1 Dynamics Simulation (after fix):")
    for slabel, chain in sim_chains:
        sim_chain_verify(rec_world_p, nodes_p, n2i_p, specs, chain, slabel)

    # 5) 写入文件（仅当 --apply）
    if apply:
        rewrite_smd_skeleton(shared_dir / "proportions.smd", new_loc_p)
        rewrite_smd_skeleton(shared_dir / "ref.smd", new_loc_r)
        for fn in bp_files:
            rewrite_smd_skeleton(shared_dir / fn, new_loc_p)
        write_definebones_qci(shared_dir / "DefineBones.qci", nodes_p, new_loc_p, def_header)
        qci_txt = build_jigglebone_qci_text(jnames, specs, jig_header)
        (shared_dir / "jigglebone.qci").write_text(qci_txt, encoding="utf-8")
        print(f"  [APPLIED] Updated proportions.smd, ref.smd, {len(bp_files)} bp_*.smd, DefineBones.qci, jigglebone.qci in {shared_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Validate & simulate without modifying files")
    ap.add_argument("--apply", action="store_true", help="Write changes to both Outfit 2 and Outfit 1 projects")
    args = ap.parse_args()
    if not args.dry_run and not args.apply:
        ap.error("Specify --dry-run or --apply")

    ws_root = Path(__file__).resolve().parents[3]

    # Outfit 2
    process_project(
        label="OUTFIT 2 (shinano_8in1_remake, 44 Jigglebones)",
        shared_dir=ws_root / "dev" / "shinano_8in1_remake" / "source" / "shared",
        bp_files=[
            "bp_face.smd", "bp_body.smd", "bp_hair_head.smd",
            "bp_cloth_shoes.smd", "bp_hat2_acc.smd", "bp_wings_acc.smd", "bp_kuma_acc.smd",
        ],
        spec_fn=get_outfit2_jiggle_spec,
        def_header="// Shinano Kotori 126-bone hierarchy (74 ValveBiped + 52 Physics Bones, +Z jiggle-aligned)",
        jig_header=[
            "// Shinano Kotori Outfit 2 Jigglebones (Source 1 +Z aligned, length-locked, true segment lengths)",
            "// 8 skirt roots (sk4,7,10,13,16,19,22,25) remain VRD-driven for thigh clearance.",
            "",
        ],
        sim_chains=[
            ("O2 hat2上环 h11->h12", ["h11", "h12"]),
            ("O2 hat2下带 h15->h16", ["h15", "h16"]),
            ("O2 呆毛 h->h1", ["h", "h1"]),
            ("O2 正后发 h2->h3->h4", ["h2", "h3", "h4"]),
            ("O2 侧后发 h5->h6->h7", ["h5", "h6", "h7"]),
            ("O2 外层发 h19->h20", ["h19", "h20"]),
            ("O2 裙中尾 sk5->sk6", ["sk5", "sk6"]),
            ("O2 右胯饰 sk28", ["sk28"]),
            ("O2 翅膀 w1->w2->w3", ["w1", "w2", "w3"]),
        ],
        apply=args.apply,
    )

    # Outfit 1
    process_project(
        label="OUTFIT 1 (shinano_outfit1_8in1_remake, 52 Jigglebones)",
        shared_dir=ws_root / "dev" / "shinano_outfit1_8in1_remake" / "source" / "shared",
        bp_files=[
            "bp_face.smd", "bp_body.smd", "bp_hair_head.smd",
            "bp_cloth_shoes.smd", "bp_hat1_acc.smd", "bp_wings_acc.smd", "bp_kuma_acc.smd",
        ],
        spec_fn=get_outfit1_jiggle_spec,
        def_header="// Shinano Kotori Outfit 1 126-bone hierarchy (74 ValveBiped + 52 Physics Bones, +Z jiggle-aligned, no aho)",
        jig_header=[
            "// Shinano Kotori Outfit 1 Jigglebones (52 physics bones, Source 1 +Z aligned, length-locked, no aho)",
            "",
        ],
        sim_chains=[
            ("O1 正后发 h2->h3->h4", ["h2", "h3", "h4"]),
            ("O1 外层3节 h19->h20->h21", ["h19", "h20", "h21"]),
            ("O1 脸颊内发 hf_l_in_0->1", ["hf_l_in_0", "hf_l_in_1"]),
            ("O1 脸颊外发 hf_l_out_0->1", ["hf_l_out_0", "hf_l_out_1"]),
            ("O1 额前刘海 hf_bang_c", ["hf_bang_c"]),
            ("O1 猫耳帽饰 sk32", ["sk32"]),
            ("O1 领口挂饰 sk44", ["sk44"]),
            ("O1 胸前飘带 sk46->47->48", ["sk46", "sk47", "sk48"]),
            ("O1 袖带链 sk35->36->37->38", ["sk35", "sk36", "sk37", "sk38"]),
            ("O1 宽垂袖 sk34", ["sk34"]),
            ("O1 下摆挂饰 sk", ["sk"]),
            ("O1 翅膀 w1->w2->w3", ["w1", "w2", "w3"]),
        ],
        apply=args.apply,
    )


if __name__ == "__main__":
    main()
