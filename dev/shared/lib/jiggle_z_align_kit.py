# -*- coding: utf-8 -*-
"""
Source 1 物理骨（CJiggleBones）局部 +Z 轴无损对齐、SMD/QCI 读写与 1:1 动力学仿真公共库
====================================================================================
通用可复用原语（具体角色的物理骨分组、段长、刚度、阻尼与限角须结合源模结构实测定制并传参）：
  - 数学/正交工具：`euler_to_mat`、`mat_to_euler`、`min_rot_between`、`compute_jiggle_z_aligned_rot`
  - SMD/QCI 读写：`parse_smd_skeleton`、`rewrite_smd_skeleton`、`write_definebones_qci`、`build_jigglebone_qci_text`
  - 1:1 Source 1 动力学仿真：`step_jiggle_source1`、`rot_deg`、`sim_chain_verify`
"""
from __future__ import annotations

import math
import re
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

_LIB_DIR = Path(__file__).resolve().parent
_SOURCEIO_PARENT = _LIB_DIR.parents[2] / "tools" / "_sourceio"
if str(_SOURCEIO_PARENT) not in sys.path:
    sys.path.insert(0, str(_SOURCEIO_PARENT))


# ---------------------------------------------------------------------------
# 数学基础：ZYX 欧拉角与正交基工具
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
    通用物理骨局部 +Z 轴无损对齐原语（符合 Source 1 CJiggleBones 物理模型）：
      1. 有子骨时：将局部 +Z 最小角旋转至指向子骨的单位向量；
      2. 无子骨（叶骨）时：严禁盲目套用固定轴轮换，必须按该骨加权控制顶点的真实几何质心方向对齐 +Z；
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


def build_jigglebone_qci_text(
    jnames: list[str],
    specs: dict[str, tuple[float, float, float, float, float]],
    header: list[str],
    along_stiffness: float = 0.0,
) -> str:
    """按给定规格字典生成规范 $jigglebone QCI 文本（默认 along_stiffness=0 锁长 flags == 0x0031）。"""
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
                f"\t\talong_stiffness {along_stiffness:.0f}",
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
        for _ in range(int(2 * fps)):
            curP = P0
            for i, bn in enumerate(chain):
                L, m, k, c, ang = specs[bn]
                curP = step_jiggle_source1(states[i], L, m, k, c, math.radians(ang), curP @ M_locs[i], dt, True)
        sag_a = rot_deg(
            (P0 @ M_locs[0])[:3, :3],
            step_jiggle_source1(
                {"tipPos": states[0]["tipPos"].copy(), "tipVel": states[0]["tipVel"].copy(), "tipAccel": np.zeros(3)},
                *specs[chain[0]][:4],
                math.radians(specs[chain[0]][4]),
                P0 @ M_locs[0],
                dt,
                True,
            )[:3, :3],
        )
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
# P4 通用原语：叶骨顶点质心收集、幂等备份、二进制 flags 审计与 VVD 静态漂移校验
# ---------------------------------------------------------------------------
def sync_pre_p4_backup(shared_dir: Path, bak_dir: Path, sync_files: Sequence[str]) -> str:
    """首次运行备份纯净 P3 骨架与网格至 bak_dir，重跑时从备份还原以保证幂等。"""
    if not bak_dir.exists():
        bak_dir.mkdir(parents=True, exist_ok=True)
        for fn in sync_files:
            shutil.copy2(shared_dir / fn, bak_dir / fn)
        return "backup"
    for fn in sync_files:
        shutil.copy2(bak_dir / fn, shared_dir / fn)
    return "restore"


def collect_bone_vertex_centroids(
    shared_dir: Path,
    bp_files: Sequence[str],
    id2nm: Mapping[int, str],
    world: Mapping[str, np.ndarray],
    min_weight: float = 0.05,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, list[np.ndarray]], dict[str, list[float]]]:
    """扫描所有 bp_*.smd 三角面，收集每根骨骼加权控制顶点的质心方向与距离（供叶骨 +Z 对齐）。"""
    v_sum = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    v_wsum = defaultdict(float)
    v_pts: dict[str, list[np.ndarray]] = defaultdict(list)
    v_wts: dict[str, list[float]] = defaultdict(list)
    for fn in bp_files:
        lines = (shared_dir / fn).read_text(encoding="utf-8").splitlines()
        ti = next(i for i, ln in enumerate(lines) if ln.strip() == "triangles") + 1
        for ln in lines[ti:]:
            s = ln.strip()
            if s == "end":
                break
            ps = s.split()
            if len(ps) < 10:
                continue
            pos = np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64)
            nl = int(ps[9])
            for k in range(nl):
                bid = int(ps[10 + 2 * k])
                w = float(ps[11 + 2 * k])
                if w > min_weight:
                    bn = id2nm[bid]
                    v_sum[bn] += w * pos
                    v_wsum[bn] += w
                    v_pts[bn].append(pos)
                    v_wts[bn].append(w)

    dir_map: dict[str, np.ndarray] = {}
    dist_map: dict[str, float] = {}
    for bn, M in world.items():
        if v_wsum[bn] > 1e-6:
            c = v_sum[bn] / v_wsum[bn]
            dv = c - M[:3, 3]
            d = float(np.linalg.norm(dv))
            if d > 1e-4:
                dir_map[bn] = dv / d
                dist_map[bn] = d
    return dir_map, dist_map, v_pts, v_wts


def rewrite_smd_skeleton_hp(
    smd_path: Path,
    new_loc: Mapping[int, tuple[np.ndarray, tuple[float, float, float]]],
) -> None:
    """仅重写 SMD 的 time 0 骨骼变换行，保留 nodes 与 triangles 逐字节不动。"""
    lines = smd_path.read_text(encoding="utf-8").splitlines()
    t0 = next(i for i, ln in enumerate(lines) if ln.strip() == "time 0") + 1
    t1 = next(i for i in range(t0, len(lines)) if lines[i].strip() == "end")
    out = list(lines[:t0])
    for ln in lines[t0:t1]:
        ps = ln.strip().split()
        bid = int(ps[0])
        if bid in new_loc:
            p, (rx, ry, rz) = new_loc[bid]
            out.append(f"    {bid} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {rx:.6f} {ry:.6f} {rz:.6f}")
        else:
            out.append(ln)
    out.extend(lines[t1:])
    smd_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def inspect_compiled_jiggle_flags(mdl_b: bytes) -> dict[str, int]:
    """逐骨解析编译态 MDL 的 proctype == 5 物理骨二进制 flags（锁长标准为 0x0031，双层胸 base 为 0x0071）。"""
    numbones, boneindex = struct.unpack_from("<ii", mdl_b, 156)
    res: dict[str, int] = {}
    for i in range(numbones):
        boff = boneindex + i * 216
        sznameindex = struct.unpack_from("<i", mdl_b, boff)[0]
        bn = mdl_b[boff + sznameindex : mdl_b.index(b"\x00", boff + sznameindex)].decode("ascii", errors="replace")
        proctype, procindex = struct.unpack_from("<ii", mdl_b, boff + 164)
        if proctype == 5:
            flags = struct.unpack_from("<I", mdl_b, boff + procindex)[0]
            res[bn] = int(flags)
    return res


def verify_jiggle_single_bone_stability(
    specs: Mapping[str, Mapping[str, float]],
    fps_list: Sequence[float] = (60.0, 20.0),
) -> dict[str, float]:
    """对全部物理骨规格执行 60/20 FPS 弹簧阻尼稳定性硬断言（零 NaN / 零炸骨）。"""
    exploded = []
    sim_rep: dict[str, float] = {}
    for bn, sp in specs.items():
        L = float(sp["length"])
        tm = float(sp["tip_mass"])
        k = float(sp["stiffness"])
        c = float(sp["damping"])
        ang = float(sp["angle_deg"])
        for fps in fps_list:
            dt = 1.0 / fps
            pos = np.array([0.0, 0.0, L], dtype=np.float64)
            vel = np.zeros(3, dtype=np.float64)
            max_ang = 0.0
            for step in range(int(fps * 1.5)):
                goal = np.array([0.0, 0.0, L], dtype=np.float64)
                if step < int(fps * 0.4):
                    goal = np.array([L * 0.25 * math.sin(step * dt * 12.0), 0.0, L], dtype=np.float64)
                accel = -k * (pos - goal) - c * vel
                accel[2] -= tm * 0.2
                vel = vel + accel * dt
                pos = pos + vel * dt
                nrm = float(np.linalg.norm(pos))
                if not math.isfinite(nrm) or nrm < 1e-6:
                    exploded.append((bn, fps))
                    break
                pos = pos / nrm * L
                a_deg = math.degrees(math.acos(max(-1.0, min(1.0, pos[2] / L))))
                if a_deg > ang:
                    pos[2] = math.cos(math.radians(ang)) * L
                    xy = pos[:2]
                    xy_n = float(np.linalg.norm(xy))
                    if xy_n > 1e-6:
                        pos[:2] = xy / xy_n * (math.sin(math.radians(ang)) * L)
                    vel *= 0.2
                max_ang = max(max_ang, min(a_deg, ang))
            sim_rep[f"{bn}@{int(fps)}"] = round(max_ang, 1)
    assert not exploded, f"Jiggle exploded: {exploded}"
    return sim_rep


def measure_static_vvd_drift(vvd_before_bytes: bytes, vvd_after_bytes: bytes, max_tol_in: float = 5e-4) -> float:
    """比较编译前后 VVD LOD0 静态顶点最大漂移（硬门禁 < 5e-4\"）。"""
    from SourceIO.library.source1.vvd import Vvd
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    va = Vvd(ByteIO(vvd_before_bytes)); va.read()
    vb = Vvd(ByteIO(vvd_after_bytes)); vb.read()
    pa = np.asarray(va.lod_data[0]["vertex"], dtype=np.float64)
    pb = np.asarray(vb.lod_data[0]["vertex"], dtype=np.float64)
    assert pa.shape == pb.shape, f"VVD shape drift: {pa.shape} != {pb.shape}"
    max_drift = float(np.linalg.norm(pb - pa, axis=1).max())
    del va, vb
    assert max_drift < max_tol_in, f'Static VVD drift >= {max_tol_in}": {max_drift:.6e}'
    return max_drift
