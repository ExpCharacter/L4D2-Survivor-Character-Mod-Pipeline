# -*- coding: utf-8 -*-
"""
L4D2 3P 网格、DQS 数学、权重修复与 SMD/VTA/QC 写出公共库
====================================================================================
路径：dev/shared/lib/mesh_smd_kit.py
定位：只读通用公共底座（零单角色硬编码；所有角色专属骨骼映射、BodyPart 分块、挂点坐标与
      嘴部档位均由单角色脚本实测分析后显式传参）。
"""
from __future__ import annotations

import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = LIB_DIR.parents[2]
DEV_SHARED_DIR = WORKSPACE_ROOT / "dev" / "shared"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import rig_pose_kit as rpk  # noqa: E402


# ---------------------------------------------------------------------------
# 一、刚体变换、四元数与双四元数（DQS）数学原语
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
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def rot_between_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ortho)
        return axis_angle_mat(axis, math.pi)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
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


def rot_about_pivot(pivot: np.ndarray, R: np.ndarray) -> np.ndarray:
    return make_transform(R, pivot - R @ pivot)


def scale_rot_angle(R: np.ndarray, factor: float) -> np.ndarray:
    q = mat_to_quat_wxyz(R)
    if q[0] < 0.0:
        q = -q
    theta = 2.0 * math.acos(float(np.clip(q[0], -1.0, 1.0)))
    if theta < 1e-9:
        return np.eye(3, dtype=np.float64)
    axis = q[1:4] / max(float(np.linalg.norm(q[1:4])), 1e-12)
    return axis_angle_mat(axis, theta * float(factor))


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0 + 1e-12)))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# 二、权重截断、裙摆权重断崖平滑与跨 BodyPart 共点权重统一
# ---------------------------------------------------------------------------
def truncate_and_norm_links(
    wdict: dict[str, float],
    name_to_id: dict[str, int],
    max_w: int = 3,
    fallback_bone: str = "ValveBiped.Bip01_Pelvis",
) -> list[tuple[int, float]]:
    items = [(name_to_id[k], float(v)) for k, v in wdict.items() if v > 1e-6 and k in name_to_id]
    if not items:
        return [(name_to_id[fallback_bone], 1.0)]
    items.sort(key=lambda x: -x[1])
    items = items[:max_w]
    s = sum(v for _, v in items)
    return [(bid, v / s) for bid, v in items] if s > 1e-9 else [(name_to_id[fallback_bone], 1.0)]


def smooth_weight_cliffs(
    pos_in: np.ndarray,
    tris: np.ndarray,
    target_tri_indices: Iterable[int],
    vert_wdicts: list[dict[str, float]],
    bone_prefix: str | tuple[str, ...],
    iters: int = 16,
    self_weight: float = 0.45,
    l1_thresh: float = 1.2,
    max_w: int = 3,
    strict_prefix_only: bool = False,
    forbidden_bones: Iterable[str] = (),
) -> dict:
    """对含指定前缀骨骼权重的布料/裙摆网格做拓扑逆距离 Laplacian 平滑，清零 L1 >= l1_thresh 权重断崖。

    可选防护参数（向后兼容）：
    - strict_prefix_only=True：仅将本身含 bone_prefix 权重的顶点纳入平滑集合，阻断与安全裤/腰带共用边界的反向权重传染；
    - forbidden_bones：屏蔽并清零指定禁用骨骼（如大腿/小腿骨），防止平滑回灌腿部权重到裙面。
    """
    prefixes = (bone_prefix,) if isinstance(bone_prefix, str) else tuple(bone_prefix)
    forbid_set = set(forbidden_bones)

    def _has_pref(v: int) -> bool:
        return any(k.startswith(prefixes) for k in vert_wdicts[v])

    adj: dict[int, set[int]] = defaultdict(set)
    sverts: set[int] = set()
    for ti in target_tri_indices:
        a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
        if strict_prefix_only:
            valid = [v for v in (a, b, c) if _has_pref(v)]
            if len(valid) >= 2:
                sverts.update(valid)
                for i_u, u in enumerate(valid):
                    for j_v, v in enumerate(valid):
                        if i_u != j_v:
                            adj[u].add(v)
            elif len(valid) == 1:
                sverts.add(valid[0])
        else:
            if any(_has_pref(v) for v in (a, b, c)):
                sverts.update((a, b, c))
                adj[a].update((b, c))
                adj[b].update((a, c))
                adj[c].update((a, b))

    def l1_dist(d1: dict[str, float], d2: dict[str, float]) -> float:
        keys = set(d1) | set(d2)
        return sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in keys)

    def count_cliffs():
        c = 0
        mx = 0.0
        for u in sverts:
            for v in adj[u]:
                if v <= u:
                    continue
                d = l1_dist(vert_wdicts[u], vert_wdicts[v])
                if d > mx:
                    mx = d
                if d >= l1_thresh:
                    c += 1
        return c, mx

    before_c, before_mx = count_cliffs()
    nbr_weight = 1.0 - self_weight
    for _ in range(iters):
        new_d: dict[int, dict[str, float]] = {}
        for u in sverts:
            nbrs = adj[u]
            if not nbrs:
                continue
            acc = defaultdict(float)
            for k, w in vert_wdicts[u].items():
                if forbid_set and k in forbid_set:
                    continue
                acc[k] += self_weight * w
            dsum = 0.0
            ns = []
            for v in nbrs:
                inv_d = 1.0 / max(float(np.linalg.norm(pos_in[v] - pos_in[u])), 0.05)
                ns.append((v, inv_d))
                dsum += inv_d
            for v, inv_d in ns:
                coeff = nbr_weight * (inv_d / max(dsum, 1e-8))
                for k, w in vert_wdicts[v].items():
                    if forbid_set and k in forbid_set:
                        continue
                    acc[k] += coeff * w
            items = sorted(acc.items(), key=lambda x: -x[1])[:max_w]
            s = sum(v for _, v in items)
            if s > 1e-9:
                new_d[u] = {k: v / s for k, v in items}
        for u, d in new_d.items():
            vert_wdicts[u] = d
    after_c, after_mx = count_cliffs()
    forbid_leak = 0
    if forbid_set:
        for u in sverts:
            if any(k in forbid_set and w > 1e-6 for k, w in vert_wdicts[u].items()):
                forbid_leak += 1
    return {
        "verts": len(sverts),
        "cliffs_before": before_c,
        "max_l1_before": round(before_mx, 3),
        "cliffs_after": after_c,
        "max_l1_after": round(after_mx, 3),
        "forbidden_leak_verts": forbid_leak,
    }


def unify_coincident_weights(
    pos_in: np.ndarray,
    active_verts: Iterable[int],
    vert_links: dict[int, list[tuple[int, float]]],
    max_w: int = 3,
) -> int:
    """按 SMD %.6f -> float32 + round(v, 4) 错格并查集统一全部跨 BodyPart 共坐标顶点簇权重，硬断言 0 残留。"""
    active_list = list(active_verts)

    def qkeys(p: np.ndarray):
        k6 = ("6", float(np.float32(f"{p[0]:.6f}")), float(np.float32(f"{p[1]:.6f}")), float(np.float32(f"{p[2]:.6f}")))
        k4 = ("4", round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))
        k4s = ("4s", round(float(p[0]) + 5e-5, 4), round(float(p[1]) + 5e-5, 4), round(float(p[2]) + 5e-5, 4))
        return k6, k4, k4s

    parent: dict[int, int] = {v: v for v in active_list}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    seen_key: dict[tuple, int] = {}
    for vi in active_list:
        for k in qkeys(pos_in[vi]):
            if k in seen_key:
                union(vi, seen_key[k])
            else:
                seen_key[k] = vi

    clusters: dict[int, list[int]] = defaultdict(list)
    for vi in active_list:
        clusters[find(vi)].append(vi)

    diff_before = 0
    for grp in clusters.values():
        if len(grp) <= 1:
            continue
        sigs = {tuple((b, round(w, 6)) for b, w in vert_links[v]) for v in grp}
        if len(sigs) > 1:
            diff_before += 1
            acc = defaultdict(float)
            for v in grp:
                for b, w in vert_links[v]:
                    acc[b] += w
            items = sorted(acc.items(), key=lambda x: -x[1])[:max_w]
            s = sum(w for _, w in items)
            unified = [(b, w / s) for b, w in items]
            for v in grp:
                vert_links[v] = unified

    diff_after = 0
    for grp in clusters.values():
        if len(grp) <= 1:
            continue
        sigs = {tuple((b, round(w, 6)) for b, w in vert_links[v]) for v in grp}
        if len(sigs) > 1:
            diff_after += 1
    assert diff_after == 0, f"Coincident diff weights remain: {diff_after}"
    return diff_before


# ---------------------------------------------------------------------------
# 三、SMD / VTA / DefineBones / 动画子集过滤 / 3P QC 标准写出器
# ---------------------------------------------------------------------------
def write_skeleton_smd_lines(nodes: Sequence[tuple[int, str, int]], world: dict[str, np.ndarray]) -> list[str]:
    id2nm = {i: n for i, n, _ in nodes}
    out = ["version 1", "nodes"]
    for nid, nm, par in nodes:
        out.append(f'  {nid} "{nm}" {par}')
    out.append("end")
    out.append("skeleton")
    out.append("  time 0")
    for nid, nm, par in nodes:
        M = world[nm] if par < 0 else (np.linalg.inv(world[id2nm[par]]) @ world[nm])
        rx, ry, rz = mat_to_euler(M[:3, :3])
        tx, ty, tz = M[:3, 3]
        out.append(f"    {nid} {tx:.6f} {ty:.6f} {tz:.6f} {rx:.6f} {ry:.6f} {rz:.6f}")
    out.append("end")
    return out


def write_bodypart_smd(
    path: Path,
    nodes: Sequence[tuple[int, str, int]],
    world: dict[str, np.ndarray],
    tris_data: Sequence[tuple[str, Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray, Sequence[tuple[int, float]]]]]],
) -> dict:
    out = write_skeleton_smd_lines(nodes, world)
    out.append("triangles")
    mat_counts = Counter()
    uniq_v = set()
    for mat_name, verts3 in tris_data:
        out.append(mat_name)
        mat_counts[mat_name] += 1
        for parent_id, p, n, uv, links in verts3:
            uniq_v.add((
                round(float(p[0]), 6),
                round(float(p[1]), 6),
                round(float(p[2]), 6),
                round(float(uv[0]), 6),
                round(float(uv[1]), 6),
            ))
            lstr = f"{len(links)} " + " ".join(f"{bid} {w:.6f}" for bid, w in links)
            out.append(
                f"{parent_id} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{n[0]:.6f} {n[1]:.6f} {n[2]:.6f} "
                f"{uv[0]:.6f} {uv[1]:.6f} {lstr}"
            )
    out.append("end")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return {"tris": len(tris_data), "est_verts": len(uniq_v), "mats": dict(mat_counts)}


def write_vta(
    path: Path,
    nodes: Sequence[tuple[int, str, int]],
    world: dict[str, np.ndarray],
    frames: Sequence[tuple[int, str, np.ndarray, np.ndarray]],
) -> None:
    out = write_skeleton_smd_lines(nodes, world)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_definebones_qci(
    path: Path,
    nodes: Sequence[tuple[int, str, int]],
    world: dict[str, np.ndarray],
    header_comment: str = "// Character bone hierarchy",
) -> None:
    id2nm = {i: n for i, n, _ in nodes}
    lines = [header_comment]
    for _, nm, par in nodes:
        pnm = id2nm[par] if par >= 0 else ""
        M = world[nm] if par < 0 else (np.linalg.inv(world[pnm]) @ world[nm])
        rx, ry, rz = mat_to_euler(M[:3, :3])
        tx, ty, tz = M[:3, 3]
        lines.append(
            f'$definebone "{nm}" "{pnm}" {tx:.6f} {ty:.6f} {tz:.6f} '
            f"{math.degrees(ry):.6f} {math.degrees(rz):.6f} {math.degrees(rx):.6f} "
            "0 0 0 0 0 0"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def filter_and_normalize_anim_smd(
    smd_p: Path,
    valid_bone_names: set[str],
    ref_local_pos: dict[str, np.ndarray] | None = None,
    normalize_lengths: bool = False,
) -> None:
    """将动画 SMD 过滤为本模型 DefineBones 的严格子集，并可选按 ref.smd 归一化骨长（用于过场 _light）。"""
    lines = smd_p.read_text(encoding="utf-8", errors="ignore").splitlines()
    n0 = next(i for i, l in enumerate(lines) if l.strip() == "nodes") + 1
    n1 = next(i for i in range(n0, len(lines)) if lines[i].strip() == "end")
    kept = []
    old_to_new: dict[int, int] = {}
    new_id_to_name: dict[int, str] = {}
    new_id_to_par: dict[int, int] = {}
    for ln in lines[n0:n1]:
        p = ln.strip().split('"')
        if len(p) < 3:
            continue
        oid, nm, par = int(p[0].strip()), p[1], int(p[2].strip())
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
    sk0 = next(i for i in range(n1 + 1, len(lines)) if lines[i].strip() == "skeleton")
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
            if normalize_lengths and ref_local_pos is not None and new_id_to_par[nid] >= 0:
                rp = ref_local_pos.get(new_id_to_name[nid])
                if rp is not None:
                    tx, ty, tz = float(rp[0]), float(rp[1]), float(rp[2])
            out.append(f"    {nid} {tx:.6f} {ty:.6f} {tz:.6f} {ps[4]} {ps[5]} {ps[6]}")
    smd_p.write_text("\n".join(out) + "\n", encoding="utf-8")


def sync_qc_templates_and_anims(
    shared_dir: Path,
    anims_dir: Path,
    light_anims_dir: Path,
    valid_bone_names: set[str],
    ref_world: dict[str, np.ndarray],
    nodes: Sequence[tuple[int, str, int]],
    qc_templates_dir: Path | None = None,
    sequences_dir: Path | None = None,
    light_anim_folder: str = "teenangst_light_anims",
    normalize_light_smd: str = "dlc1_intro_zoey_idle.smd",
) -> None:
    """同步 dev/shared 只读 QCI 模板与动画目录，并执行严格骨名子集过滤与 _light 骨长归一化。"""
    qc_templates_dir = qc_templates_dir or (DEV_SHARED_DIR / "qc_templates")
    sequences_dir = sequences_dir or (DEV_SHARED_DIR / "sequences")

    for qci_nm in ("hbox.qci", "bonemerge.qci", "poseparameter.qci", "ikchain.qci", "ikautoplaylock.qci"):
        shutil.copy2(qc_templates_dir / qci_nm, shared_dir / qci_nm)

    if anims_dir.exists():
        shutil.rmtree(anims_dir)
    shutil.copytree(sequences_dir / "anims", anims_dir)

    if light_anims_dir.exists():
        shutil.rmtree(light_anims_dir)
    shutil.copytree(sequences_dir / light_anim_folder, light_anims_dir)

    id2nm = {i: n for i, n, _ in nodes}
    ref_local_pos = {
        nm: (np.linalg.inv(ref_world[id2nm[par]]) @ ref_world[nm])[:3, 3]
        for _, nm, par in nodes
        if par >= 0
    }

    for smd_p in sorted(anims_dir.glob("*.smd")):
        filter_and_normalize_anim_smd(smd_p, valid_bone_names, ref_local_pos=ref_local_pos, normalize_lengths=False)
    for smd_p in sorted(light_anims_dir.glob("*.smd")):
        filter_and_normalize_anim_smd(
            smd_p,
            valid_bone_names,
            ref_local_pos=ref_local_pos,
            normalize_lengths=(smd_p.name == normalize_light_smd),
        )


OFFICIAL_59_FLEX_CONTROLLERS: tuple[str, ...] = (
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
)

STANDARD_22_VTA_FLEX_DECLS: tuple[str, ...] = (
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
)

FLEX_RULES_TIER_A_CLEAN_JAW: tuple[str, ...] = (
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
)

FLEX_RULES_TIER_B_LIVELY: tuple[str, ...] = (
    "    localvar lip_suppress",
    "    localvar raw_open",
    "    localvar raw_round",
    "    localvar raw_oo",
    "    localvar raw_ee",
    "    localvar raw_wide",
    "    localvar mouth_sum",
    "    localvar mouth_scale",
    "    %lip_suppress = max(0,1-min(1,presser*0.85+bite*0.60))",
    "    %raw_open = min(1,jaw_drop*0.95+(left_mouth_drop+right_mouth_drop)*0.25+lower_lip*0.18)*%lip_suppress",
    "    %raw_round = min(1,max(lip_pucker,(left_funneler+right_funneler)*0.30))*%lip_suppress",
    "    %raw_oo = min(1,(left_puckerer+right_puckerer)*0.45)*%lip_suppress",
    "    %raw_ee = min(1,(left_part+right_part)*0.42)*max(0,1-min(1,jaw_drop*0.65))*%lip_suppress",
    "    %raw_wide = min(1,max(mouth_widen,(left_stretcher+right_stretcher)*0.42))*max(0,1-min(1,jaw_drop*0.55))*%lip_suppress",
    "    %mouth_sum = max(0.001,%raw_open+%raw_round*0.85+%raw_oo*0.45+%raw_ee*0.60+%raw_wide*0.35)",
    "    %mouth_scale = min(1,1.05/%mouth_sum)",
    "    %upper_left_lowerer = min(1,max(wink_left,left_lid_closer+blink*(1-left_lid_closer))+0.30*half_closed)",
    "    %upper_right_lowerer = min(1,max(wink_right,right_lid_closer+blink*(1-right_lid_closer))+0.30*half_closed)",
    "    %mouth_open = %raw_open*%mouth_scale",
    "    %mouth_wide = %raw_wide*%mouth_scale",
    "    %mouth_round = %raw_round*%mouth_scale",
    "    %mouth_closed = min(1,max(mouth_closed,presser*0.85))",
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
)


def write_3p_qc(
    path: Path,
    stage: str,
    eye_z: float,
    bodypart_names: Sequence[str],
    cdmaterials: Sequence[str],
    vrd_rel: str | None = None,
    jiggle_rel: str = "../shared/jigglebone.qci",
    is_light: bool = False,
    mdl_name: str | None = None,
    clean_jaw_close: bool = True,
    illumposition: tuple[float, float, float] = (0.0, 0.5, 34.0),
    anim_qci: str | None = None,
    face_smd_rel: str = "../shared/bp_face.smd",
    face_vta_rel: str = "../shared/bp_face.vta",
    extra_body_lines: Sequence[str] | None = None,
) -> None:
    """
    通用 3P / _light QC 标准写出器（含 $DiscardVertexAnimationNormals、59 官方控制器、
    22 帧 VTA 与双档嘴部闭颌规则；所有角色相关参数均由调用方显式传入）。
    """
    assert stage in ("base", "vrd", "remake")
    assert bodypart_names, "bodypart_names must not be empty"
    if mdl_name is None:
        mdl_name = "survivors/survivor_teenangst_light.mdl" if is_light else "survivors/survivor_teenangst.mdl"
    if anim_qci is None:
        anim_qci = "animation_teenangst_light.qci" if is_light else "animation_zoey.qci"

    flex_rules = FLEX_RULES_TIER_A_CLEAN_JAW if clean_jaw_close else FLEX_RULES_TIER_B_LIVELY

    lines = [
        f'$modelname "{mdl_name}"',
        "",
        "$DiscardVertexAnimationNormals",
        "",
        f'$model "{bodypart_names[0]}" "{face_smd_rel}" {{',
        '    mouth 0 "mouth" "ValveBiped.Bip01_Head1" 0 1 0',
        f'    flexfile "{face_vta_rel}"',
        "    {",
        *STANDARD_22_VTA_FLEX_DECLS,
        "    }",
        "",
        *OFFICIAL_59_FLEX_CONTROLLERS,
        "",
        *flex_rules,
        "}",
        "",
    ]
    for bp_name in bodypart_names[1:]:
        lines.append(f'$body "{bp_name}" "../shared/bp_{bp_name}.smd"')
    if extra_body_lines:
        lines.extend(extra_body_lines)

    ix, iy, iz = illumposition
    lines.extend([
        "",
        '$surfaceprop "flesh"',
        '$contents "solid"',
        f"$illumposition {ix:g} {iy:g} {iz:g}",
        f"$eyeposition 0 0 {eye_z:.2f}",
        "$maxeyedeflection 30",
        "$forcephonemecrossfade",
        "$ambientboost",
        "$mostlyopaque",
        "",
    ])
    for cd in cdmaterials:
        lines.append(f'$cdmaterials "{cd}"')
    lines.extend([
        "",
        '$include "../shared/attachment.qci"',
        '$include "../shared/hbox.qci"',
        '$include "../shared/bonemerge.qci"',
        '$include "../shared/DefineBones.qci"',
    ])
    if stage in ("vrd", "remake") and vrd_rel:
        lines.extend(["", f'$proceduralbones "{vrd_rel}"'])
    if stage == "remake" and jiggle_rel:
        lines.extend(["", f'$include "{jiggle_rel}"'])
    lines.extend([
        "",
        '$include "../shared/poseparameter.qci"',
        '$include "../shared/ikchain.qci"',
        '$include "../shared/ikautoplaylock.qci"',
        "",
        f'$include "{anim_qci}"',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
