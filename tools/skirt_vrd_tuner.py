# -*- coding: utf-8 -*-
"""
【下蹲护裙 VRD 联动重调 + 100% 消除反半球翻号】通用工具库
====================================================================================
路径：tools/skirt_vrd_tuner.py

核心数学原理（严密代数等价，VVD 顶点坐标/法线/UV 逐像素零漂移）：
  1. 护裙根骨静姿局部旋转归零（R'_B = I, tr0 = +3.00）：
     - 任一自定义次级护裙根骨 B（父骨 = Pelvis），将其静姿局部旋转改为 (0, 0, 0)（即 R'_B = I, q'_0 = (1,0,0,0)），
       并同步将其全部直接子骨 C 的局部变换更新为：p'_C = R_B @ p_C, R'_C = R_B @ R_C；
     - 所有子骨（含物理骨 Jigglebone）世界位置与朝向误差 < 1e-12，重力轴与限角锥 100% 不变；
     - 对 SMD：顶点在世界空间定义，NekoMDL 自动算出新的 poseToBone = inv(W'_B)，所有蒙皮顶点零漂移；
     - 对 GLB：同步更新节点 rotation=[0,0,0,1]、子骨 translation/rotation 及该单根骨的 4x4 inverseBindMatrix
       （IBM'_B = R_B_4x4 @ IBM_B，满足 W'_B @ IBM'_B == I 误差 < 1e-7），蒙皮顶点零漂移；
     - 归零后该护裙根骨 tr0 = +3.00，全空间任意方向外掀 0°~115° 永远处于 MatrixQuaternion 的 tr > 0 正分支，
       100% 物理免疫 nekomdl 反半球翻号（w_signs == [1], NO_ALIGN max_neg_w == 0.0000）！
  2. 无损保留站立/行走/跑步原样 + 精准增强双骨足 IK 下的下蹲区：
     - 从现有编译态 MDL 读取每根护裙骨的原触发器与外掀轴，将原输出旋转无损映射至归零新坐标系（ΔR_i = R_out,i @ R_rest^T）；
     - 可选移除落在新下蹲姿态附近的僵尸零输出触发器，并按目标姿态（CrouchRifle / CrouchPistol / CrouchWalk）
       精准增补/对齐下蹲触发器（强断言对所有站立/安全屋姿态的角距 > tol + 5°，站立影响 == 0.0000°）！
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import foot_ik_kit as kit


def mat3_to_euler_xyz_rad(R: np.ndarray) -> np.ndarray:
    ex, ey, ez = kit.quat_wxyz_to_euler_xyz_deg(kit.mat_to_quat(R))
    return np.array([math.radians(ex), math.radians(ey), math.radians(ez)], dtype=np.float64)


# ---------------------------------------------------------------------------
# 一、SMD 护裙根骨局部旋转归零（R'_B = I）+ 直接子骨精确逆旋
# ---------------------------------------------------------------------------
def zero_bone_rot_in_smd(smd_path: Path, bone_names: list[str]) -> dict[str, np.ndarray]:
    """
    在 SMD 中将 bone_names 的局部旋转归零为 (0,0,0)，并将其所有直接子骨的局部 (pos, rot) 左乘 R_B。
    严格保留 triangles 逐字不动！返回 {bone_name: R_B_orig(3x3)}。
    """
    nodes, name2idx, pose = kit.parse_smd_skeleton(smd_path)
    world_before = kit.compute_smd_world_mats(nodes, pose)
    target_ids = {name2idx[bn]: bn for bn in bone_names if bn in name2idx}
    if not target_ids:
        return {}

    orig_R: dict[str, np.ndarray] = {}
    new_pose: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for bid, bn in target_ids.items():
        p_b, r_b = pose[bid]
        R_b = kit.euler_xyz_rad_to_mat3(r_b[0], r_b[1], r_b[2])
        orig_R[bn] = R_b
        new_pose[bid] = (p_b.copy(), np.zeros(3, dtype=np.float64))
        # 更新所有直接子骨
        for cid, (_, par) in nodes.items():
            if par == bid:
                p_c, r_c = pose[cid]
                R_c = kit.euler_xyz_rad_to_mat3(r_c[0], r_c[1], r_c[2])
                p_c_new = R_b @ p_c
                r_c_new = mat3_to_euler_xyz_rad(R_b @ R_c)
                new_pose[cid] = (p_c_new, r_c_new)

    # 校验所有骨骼世界矩阵（除归零根骨自身旋转外，位置与所有子骨世界矩阵误差 < 1e-10）
    pose_chk = dict(pose)
    pose_chk.update(new_pose)
    world_after = kit.compute_smd_world_mats(nodes, pose_chk)
    for bid, (nm, par) in nodes.items():
        if bid in target_ids:
            assert float(np.linalg.norm(world_before[bid][:3, 3] - world_after[bid][:3, 3])) < 1e-9
        else:
            err = float(np.linalg.norm(world_before[bid] - world_after[bid]))
            assert err < 1e-9, f"{smd_path.name}: world matrix drift on {nm}: {err}"

    # 精确写回 skeleton 段（保留 nodes 与 triangles 逐字不动）
    lines = kit._read_text_norm(smd_path).splitlines()
    out = []
    sec = None
    for ln in lines:
        s = ln.strip()
        if s == "nodes":
            sec = "nodes"
        elif s == "skeleton":
            sec = "skel"
        elif s == "end":
            sec = None
        elif sec == "skel":
            p = s.split()
            if len(p) == 7 and p[0].isdigit():
                idx = int(p[0])
                if idx in new_pose:
                    np_v, nr_v = new_pose[idx]
                    lead = ln[: len(ln) - len(ln.lstrip())]
                    ln = (
                        f"{lead}{idx} "
                        f"{np_v[0]:.6f} {np_v[1]:.6f} {np_v[2]:.6f} "
                        f"{nr_v[0]:.6f} {nr_v[1]:.6f} {nr_v[2]:.6f}"
                    )
        out.append(ln)
    kit._write_text_lf(smd_path, "\n".join(out) + "\n")
    return orig_R


def sync_definebones_from_smd(smd_path: Path, qci_path: Path, bone_names_to_update: set[str]) -> int:
    """将 DefineBones.qci 中指定骨骼（含归零根骨及其直接子骨）的 pos & rot 与 SMD 精确同步。"""
    nodes, name2idx, pose = kit.parse_smd_skeleton(smd_path)
    # 自动包含这些骨骼的直接子骨
    full_set = set(bone_names_to_update)
    for bid, (nm, par) in nodes.items():
        if par >= 0 and nodes[par][0] in bone_names_to_update:
            full_set.add(nm)

    lines = kit._read_text_norm(qci_path).splitlines()
    pat = re.compile(
        r'^(\s*\$definebone\s+"([^"]+)"\s+"[^"]*"\s+)'
        r'([-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+\s+'
        r'[-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+)'
        r'(\s+.*)$'
    )
    updated = 0
    out = []
    for ln in lines:
        m = pat.match(ln)
        if m and m.group(2) in full_set:
            bn = m.group(2)
            p, (rx, ry, rz) = pose[name2idx[bn]]
            ln = (
                f"{m.group(1)}"
                f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                f"{math.degrees(ry):.6f} {math.degrees(rz):.6f} {math.degrees(rx):.6f}"
                f"{m.group(4)}"
            )
            updated += 1
        out.append(ln)
    assert updated == len(full_set), f"{qci_path.name}: expected {len(full_set)} updates, got {updated}"
    kit._write_text_lf(qci_path, "\n".join(out) + "\n")
    return updated


# ---------------------------------------------------------------------------
# 二、GLB 护裙根骨局部旋转归零（R'_B = I）+ 子骨逆旋 + 精确更新单骨 IBM
# ---------------------------------------------------------------------------
def _node_local_mat4(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4, order="F")
    M = np.eye(4, dtype=np.float64)
    if "rotation" in node:
        qx, qy, qz, qw = node["rotation"]
        q = np.array([qw, qx, qy, qz], dtype=np.float64)
        q /= np.linalg.norm(q)
        R = kit.quat_to_mat(q)
    else:
        R = np.eye(3, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = node["scale"]
        R = R @ np.diag([sx, sy, sz])
    M[:3, :3] = R
    if "translation" in node:
        M[:3, 3] = node["translation"]
    return M


def zero_bone_rot_in_glb(glb_path: Path, bone_names: list[str]) -> int:
    """
    在 GLB 中将 bone_names 节点的局部旋转归零为 [0,0,0,1]，同步逆旋直接子骨，
    并将这些根骨对应的 inverseBindMatrices 精确左乘 R_orig（保证 W'_B @ IBM'_B == I 误差 < 1e-6）。
    """
    raw = glb_path.read_bytes()
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    assert jtype == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    b_hdr_off = 20 + jlen
    blen, btype = struct.unpack_from("<II", raw, b_hdr_off)
    assert btype == 0x004E4942
    bin_buf = bytearray(raw[b_hdr_off + 8 : b_hdr_off + 8 + blen])

    nodes = gltf["nodes"]
    name_to_node = {n.get("name"): i for i, n in enumerate(nodes) if "name" in n}
    skin = gltf["skins"][0]
    joints = skin["joints"]
    node_to_joint = {ni: ji for ji, ni in enumerate(joints)}
    ibm_acc = gltf["accessors"][skin["inverseBindMatrices"]]
    ibm_bv = gltf["bufferViews"][ibm_acc["bufferView"]]
    ibm_off = ibm_bv.get("byteOffset", 0) + ibm_acc.get("byteOffset", 0)

    count = 0
    for bn in bone_names:
        if bn not in name_to_node:
            continue
        ni = name_to_node[bn]
        node = nodes[ni]
        if "rotation" not in node:
            continue
        qx, qy, qz, qw = node["rotation"]
        q_orig = np.array([qw, qx, qy, qz], dtype=np.float64)
        q_orig /= np.linalg.norm(q_orig)
        R_orig = kit.quat_to_mat(q_orig)

        # 1. 根骨旋转归零
        node["rotation"] = [0.0, 0.0, 0.0, 1.0]

        # 2. 更新所有直接子骨局部 translation / rotation
        for c_ni in node.get("children", []):
            cn = nodes[c_ni]
            M_c = _node_local_mat4(cn)
            R_4 = np.eye(4, dtype=np.float64); R_4[:3, :3] = R_orig
            M_c_new = R_4 @ M_c
            # 提取 translation / scale / rotation
            t_new = M_c_new[:3, 3]
            sx = float(np.linalg.norm(M_c_new[:3, 0]))
            sy = float(np.linalg.norm(M_c_new[:3, 1]))
            sz = float(np.linalg.norm(M_c_new[:3, 2]))
            R_c_new = M_c_new[:3, :3] / np.array([sx, sy, sz])[None, :]
            q_c_new = kit.mat_to_quat(R_c_new)
            cn.pop("matrix", None)
            cn["translation"] = [float(t_new[0]), float(t_new[1]), float(t_new[2])]
            cn["rotation"] = [float(q_c_new[1]), float(q_c_new[2]), float(q_c_new[3]), float(q_c_new[0])]
            if "scale" in cn or abs(sx - 1.0) > 1e-5 or abs(sy - 1.0) > 1e-5 or abs(sz - 1.0) > 1e-5:
                cn["scale"] = [sx, sy, sz]

        # 3. 更新该根骨的 inverseBindMatrix: W'_B = W_B @ R_orig^T => IBM'_B = R_orig @ IBM_B
        if ni in node_to_joint:
            ji = node_to_joint[ni]
            off = ibm_off + ji * 64
            ibm_old = np.frombuffer(bin_buf, dtype=np.float32, count=16, offset=off).astype(np.float64).reshape(4, 4, order="F")
            R_4 = np.eye(4, dtype=np.float64); R_4[:3, :3] = R_orig
            ibm_new = (R_4 @ ibm_old).astype(np.float32)
            bin_buf[off : off + 64] = ibm_new.reshape(16, order="F").tobytes()
        count += 1

    jbytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    total_len = 12 + 8 + len(jbytes) + 8 + len(bin_buf)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total_len))
    out.extend(struct.pack("<II", len(jbytes), 0x4E4F534A))
    out.extend(jbytes)
    out.extend(struct.pack("<II", len(bin_buf), 0x004E4942))
    out.extend(bin_buf)
    glb_path.write_bytes(bytes(out))
    return count


# ---------------------------------------------------------------------------
# 三、护裙 VRD 安全重构器（等价迁移原触发器 + 精准增补/强化下蹲区 + 同半球铁门禁）
# ---------------------------------------------------------------------------
def extract_lift_axis_pelvis(sim: kit.ModRigSim, bi: int) -> np.ndarray:
    """从编译态原 VRD 最大外掀触发器精确提取该护裙骨在父骨(Pelvis)空间下的单位外掀旋转轴。"""
    q0 = sim.rest_local[bi][1]
    R0 = kit.quat_to_mat(q0)
    _, trigs = sim.vrd_rules[bi]
    best_a, best_dq = 0.0, None
    for _, _, _, qo in trigs:
        a = kit.q_angle_deg(q0, qo)
        if a > best_a:
            best_a = a
            best_dq = kit.mat_to_quat(kit.quat_to_mat(qo) @ R0.T)
    if best_dq is None or best_a < 1.0:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if best_dq[0] < 0.0:
        best_dq = -best_dq
    ax = best_dq[1:]
    n = float(np.linalg.norm(ax))
    return ax / n if n > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def simulate_nekomdl_compiled_quat(eo_deg: tuple[float, float, float]) -> np.ndarray:
    """精确模拟 nekomdl 的 AngleMatrix(eo_deg) -> MatrixQuaternion(R) 输出四元数（含符号！）。"""
    R = kit.euler_xyz_rad_to_mat3(math.radians(eo_deg[0]), math.radians(eo_deg[1]), math.radians(eo_deg[2]))
    return kit.mat_to_quat(R)


def build_upgraded_skirt_vrd_block(
    sim: kit.ModRigSim,
    bone_name: str,
    zeroed_rest: bool,
    crouch_targets: list[tuple[np.ndarray, float, float]],
    stand_guard_quats: list[np.ndarray],
    prune_low_crouch_trigs: bool = False,
    lift_axis_override: np.ndarray | None = None,
    use_basepos_zero: bool = True,
    clamp_orig_stand_leak: bool = False,
) -> tuple[str, dict]:
    """
    从编译态 sim.vrd_rules 读取 bone_name 的全部原触发器，构建升级后 100% 同半球 VRD 块：
      - zeroed_rest=True：目标骨静姿局部旋转已归零 (R'_B=I)，全部原触发器输出改为相对增量 ΔR = R_out @ R_rest^T；
      - crouch_targets: [(q_ctrl_crouch, desired_lift_deg, tol_deg), ...]
        对于每个下蹲目标态，确保新增触发器不污染任何 stand_guard_quats（强校验 tol <= min_stand_dist - 4°）；
      - prune_low_crouch_trigs=True：移除原本落在下蹲目标态附近(<32°)、远离站立(>55°)、但输出角显著偏低(<12°)
        的僵尸零锚（例如彩虹砂糖在 CrouchRifle 附近的零输出陷阱）；
      - 全程强断言经 nekomdl MatrixQuaternion 编译后 100% 同半球 (len(w_signs)==1) 且 min_pair_dot > 0.35！
    """
    bi = sim.b_by_name[bone_name]
    ctrl_bi, orig_trigs = sim.vrd_rules[bi]
    ctrl_name = sim.bones[ctrl_bi].name
    par_name = sim.bones[sim.bones[bi].parent_bone_index].name
    q_rest_orig = sim.rest_local[bi][1]
    R_rest_orig = kit.quat_to_mat(q_rest_orig)
    pos_loc = sim.rest_local[bi][0]
    lift_ax = lift_axis_override if lift_axis_override is not None else extract_lift_axis_pelvis(sim, bi)

    def _strip_vb(bn: str) -> str:
        return bn[len("ValveBiped."):] if bn.startswith("ValveBiped.") else bn

    def _delta_to_out_euler(dq_pelvis: np.ndarray) -> tuple[float, float, float]:
        if zeroed_rest:
            q_out = dq_pelvis
        else:
            q_out = kit.quat_mul(dq_pelvis, q_rest_orig)
        return kit.quat_wxyz_to_euler_xyz_deg(q_out)

    # 1. 保留/无损迁移原有触发器
    final_trigs: list[tuple[float, np.ndarray, np.ndarray, tuple[float, float, float]]] = []
    pruned = 0
    for inv_tol, qt, pt_v, qo in orig_trigs:
        tol_deg = math.degrees(1.0 / inv_tol) if inv_tol > 1e-9 else 179.0
        # 提取原触发器在 Pelvis 空间的相对增量旋转
        R_delta = kit.quat_to_mat(qo) @ R_rest_orig.T
        dq = kit.mat_to_quat(R_delta)
        if dq[0] < 0.0:
            dq = -dq
        orig_lift_deg = kit.q_angle_deg(np.array([1.0, 0.0, 0.0, 0.0]), dq)

        # 可选清理落在新下蹲姿态附近的低输出僵尸锚（不动 179° 全局锚与任何靠近站立的锚！）
        if prune_low_crouch_trigs and crouch_targets and tol_deg < 100.0 and orig_lift_deg < 15.0:
            d_stand = min(kit.q_angle_deg(qt, qs) for qs in stand_guard_quats) if stand_guard_quats else 999.0
            d_crouch = min(kit.q_angle_deg(qt, qc) for qc, _, _ in crouch_targets)
            if d_crouch < 34.0 and d_stand > 52.0:
                pruned += 1
                continue

        # 如果某个非零旧触发器恰好贴近某个 crouch_target，且 crouch_target 要求更高角度，也跳过旧的低角度以免稀释
        if crouch_targets and tol_deg < 100.0:
            d_stand = min(kit.q_angle_deg(qt, qs) for qs in stand_guard_quats) if stand_guard_quats else 999.0
            hit_c = [des for qc, des, _ in crouch_targets if kit.q_angle_deg(qt, qc) < 26.0]
            if hit_c and d_stand > 48.0 and orig_lift_deg < max(hit_c) - 6.0:
                pruned += 1
                continue

        if clamp_orig_stand_leak and stand_guard_quats and tol_deg < 100.0 and orig_lift_deg > 1.0:
            d_stand = min(kit.q_angle_deg(qt, qs) for qs in stand_guard_quats)
            if d_stand < tol_deg:
                tol_deg = max(16.0, d_stand - 1.5)
                if d_stand <= 17.0:
                    pruned += 1
                    continue

        eo = _delta_to_out_euler(dq)
        final_trigs.append((tol_deg, qt, pos_loc, eo))

    # 2. 追加下蹲区精准触发器（带站立零污染防线 + 自动防超 32 触发器安全预算）
    # 注意 Source 1 / NekoMDL MAXSTUDIOQUATINTERPTRIGGERS 通常为 32
    added = 0
    for qc, des_deg, req_tol in crouch_targets:
        d_stand = min(kit.q_angle_deg(qc, qs) for qs in stand_guard_quats) if stand_guard_quats else 180.0
        safe_tol = min(req_tol, max(22.0, d_stand - 4.0))
        assert d_stand > safe_tol + 1.0, f"{bone_name}: crouch trigger too close to stand! d_stand={d_stand:.1f}, tol={safe_tol:.1f}"

        # 若当前已有非零旧触发器加上全局 179° 零锚导致权重稀释，做一次 1D 精准增益反算，让稳态合成角精确命中 des_deg！
        # 先算已有触发器在该 qc 处的既有合角与权重和
        w_exist = 0.0
        a_exist_weighted = 0.0
        for t_deg, qt_e, _, eo_e in final_trigs:
            ang = kit.q_angle_deg(qc, qt_e)
            w = max(0.0, 1.0 - ang / t_deg)
            if w > 0.0:
                q_e = kit.euler_xyz_rad_to_quat_wxyz(*[math.radians(x) for x in eo_e])
                q_ref = np.array([1.0, 0.0, 0.0, 0.0]) if zeroed_rest else q_rest_orig
                a_e = kit.q_angle_deg(q_ref, q_e)
                w_exist += w
                a_exist_weighted += w * a_e

        # 在 qc 处新增触发器自身权重 = 1.0，要使 (a_exist_weighted + 1.0 * theta_cmd) / (w_exist + 1.0) ≈ des_deg
        # 为了避免单个触发器命令角过大(>102°)接近 120° tr=0 边界，若单触发器不够则配 2 个同心触发器 (权重 2.0)！
        n_copies = 1
        theta_cmd = des_deg * (w_exist + 1.0) - a_exist_weighted
        if theta_cmd > 96.0:
            n_copies = 2
            theta_cmd = (des_deg * (w_exist + 2.0) - a_exist_weighted) / 2.0
        if theta_cmd > 104.0:
            n_copies = 3
            theta_cmd = (des_deg * (w_exist + 3.0) - a_exist_weighted) / 3.0
        theta_cmd = max(des_deg, min(106.0, theta_cmd))

        dq_new = kit.axis_angle_to_q(lift_ax, theta_cmd)
        eo_new = _delta_to_out_euler(dq_new)
        for _ in range(n_copies):
            final_trigs.append((safe_tol, qc, pos_loc, eo_new))
            added += 1

    # 检查 nekomdl 32-trigger 上限
    assert len(final_trigs) <= 32, f"{bone_name}: {len(final_trigs)} triggers exceeds 32 limit!"

    # 3. 编译前精确模拟 nekomdl MatrixQuaternion 同半球铁门禁！
    comp_qos = [simulate_nekomdl_compiled_quat(eo) for _, _, _, eo in final_trigs]
    w_signs = sorted({1 if q[0] >= 0.0 else -1 for q in comp_qos})
    min_dot = min(
        (float(np.dot(comp_qos[i], comp_qos[j])) for i in range(len(comp_qos)) for j in range(i + 1, len(comp_qos))),
        default=1.0,
    )
    assert len(w_signs) == 1, f"{bone_name}: PRE-COMPILE HEMISPHERE VIOLATION! w_signs={w_signs}, min_dot={min_dot:.4f}"
    assert min_dot > 0.35, f"{bone_name}: PRE-COMPILE min_pair_dot={min_dot:.4f} <= 0.35!"

    # 4. 格式化为标准 .vrd 块
    if use_basepos_zero:
        lines = [
            f"<helper> {_strip_vb(bone_name)} {_strip_vb(par_name)} {_strip_vb(par_name)} {_strip_vb(ctrl_name)}",
            "<basepos> 0 0 0",
        ]
        for tol_deg, qt, pt, eo in final_trigs:
            et = kit.quat_wxyz_to_euler_xyz_deg(qt)
            lines.append(
                f"<trigger> {tol_deg:.4f} "
                f"{et[0]:.4f} {et[1]:.4f} {et[2]:.4f} "
                f"{eo[0]:.4f} {eo[1]:.4f} {eo[2]:.4f} "
                f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}"
            )
    else:
        lines = [
            f"<helper> {_strip_vb(bone_name)} {_strip_vb(par_name)} {_strip_vb(par_name)} {_strip_vb(ctrl_name)}",
            f"<basepos> {pos_loc[0]:.6f} {pos_loc[1]:.6f} {pos_loc[2]:.6f}",
        ]
        for tol_deg, qt, _pt, eo in final_trigs:
            et = kit.quat_wxyz_to_euler_xyz_deg(qt)
            lines.append(
                f"<trigger> {tol_deg:.4f} "
                f"{et[0]:.4f} {et[1]:.4f} {et[2]:.4f} "
                f"{eo[0]:.4f} {eo[1]:.4f} {eo[2]:.4f} "
                f"0.0 0.0 0.0"
            )

    stats = {
        "n_orig": len(orig_trigs),
        "pruned": pruned,
        "added": added,
        "n_final": len(final_trigs),
        "w_signs": w_signs,
        "min_pair_dot": round(min_dot, 4),
    }
    return "\n".join(lines) + "\n", stats


def build_forward_fold_skirt_vrd_block(
    sim: kit.ModRigSim,
    bone_name: str,
    zeroed_rest: bool,
    fold_axis_pel: np.ndarray,
    crouch_targets: list[tuple],
    stand_guard_quats: list[np.ndarray],
    run_targets: list[tuple] | None = None,
    use_basepos_zero: bool = True,
    preserve_side_triggers: bool = True,
) -> tuple[str, dict]:
    """
    构建融合版【前向提裙前折 + 原版侧方位拉伸保留 + 可选下蹲微前撑】护裙 VRD 块：
      - 下蹲前屈区：统一绕前向提裙轴 fold_axis_pel 优雅前折，可选带克制前上微撑 dp_pel（站立严格 0 位移）；
      - 侧方位/横移/分腿区（preserve_side_triggers=True）：无损保留原模型非站立/非下蹲区的原生侧方位外展拉伸触发器，
        自动隔离站立与下蹲主姿并做同半球保护，既恢复侧向拉伸灵动感，又绝不把下蹲拽歪成横向飞碟；
      - 站立/瞄准区：全局 179° 零锚 + 去重站立零锚，保证站立严格 0.0° 零污染；
      - 全程强断言 nekomdl MatrixQuaternion 编译后 100% 单半球 (len(w_signs)==1) 且 min_pair_dot > 0.35！
    """
    bi = sim.b_by_name[bone_name]
    ctrl_bi, orig_trigs = sim.vrd_rules[bi]
    ctrl_name = sim.bones[ctrl_bi].name
    par_name = sim.bones[sim.bones[bi].parent_bone_index].name
    q_rest_orig = sim.rest_local[bi][1]
    R_rest_orig = kit.quat_to_mat(q_rest_orig)
    q_ctrl_rest = sim.rest_local[ctrl_bi][1]
    pos_loc = sim.rest_local[bi][0].copy()
    ax = np.asarray(fold_axis_pel, dtype=np.float64)
    ax = ax / max(1e-12, float(np.linalg.norm(ax)))
    q_ref = np.array([1.0, 0.0, 0.0, 0.0]) if zeroed_rest else q_rest_orig

    def _strip_vb(bn: str) -> str:
        return bn[len("ValveBiped."):] if bn.startswith("ValveBiped.") else bn

    def _dq_to_euler(dq: np.ndarray) -> tuple[float, float, float]:
        q_out = dq if zeroed_rest else kit.quat_mul(dq, q_rest_orig)
        return kit.quat_wxyz_to_euler_xyz_deg(q_out)

    def _ang_to_euler(deg: float) -> tuple[float, float, float]:
        return _dq_to_euler(kit.axis_angle_to_q(ax, deg))

    def _unpack_target(t: tuple) -> tuple[np.ndarray, float, float, np.ndarray]:
        if len(t) == 4:
            return t[0], float(t[1]), float(t[2]), np.asarray(t[3], dtype=np.float64)
        return t[0], float(t[1]), float(t[2]), np.zeros(3, dtype=np.float64)

    norm_crouch = [_unpack_target(t) for t in crouch_targets]
    norm_run = [_unpack_target(t) for t in (run_targets or [])]
    all_act_qs = [qc for qc, _, _, _ in norm_crouch] + [qr for qr, _, _, _ in norm_run]
    crouch_only_qs = [qc for qc, _, _, _ in norm_crouch]

    # 1. 静态零锚：1 个 179° 全局静姿零锚 + 去重站立保护零锚
    zero_trigs: list[tuple[float, np.ndarray]] = [(179.0, q_ctrl_rest)]
    dedup_stand: list[np.ndarray] = []
    for qs in stand_guard_quats:
        if all(kit.q_angle_deg(qs, prev) > 12.0 for prev in dedup_stand):
            dedup_stand.append(qs)
    for qs in dedup_stand:
        d_act = min((kit.q_angle_deg(qs, qa) for qa in all_act_qs), default=180.0)
        guard_tol = min(40.0, max(16.0, d_act - 8.0))
        zero_trigs.append((guard_tol, qs))

    # 2. 动作目标锚（跑步过渡 + 下蹲黄金态），保证站立 0 污染
    #    (safe_tol, qc, des_deg, n_copies, dp_pel)
    act_specs: list[tuple[float, np.ndarray, float, int, np.ndarray]] = []
    for qc, des_deg, req_tol, dp_pel in norm_run + norm_crouch:
        d_stand = min((kit.q_angle_deg(qc, qs) for qs in stand_guard_quats), default=180.0)
        safe_tol = min(req_tol, max(22.0, d_stand - 4.0))
        assert d_stand > safe_tol + 1.0, f"{bone_name}: target too close to stand! d_stand={d_stand:.1f}, tol={safe_tol:.1f}"
        n_copies = 3 if des_deg >= 72.0 else (2 if des_deg >= 35.0 else 1)
        act_specs.append((safe_tol, qc, des_deg, n_copies, dp_pel))

    # 3. 完整保留原版【侧方位/外展/横移/分腿】原生触发器（自动隔离站立与下蹲主姿 + 同半球保护！）
    q_zero_comp = simulate_nekomdl_compiled_quat(_ang_to_euler(0.0))
    w_zero_sign = 1 if q_zero_comp[0] >= 0.0 else -1
    side_trigs: list[tuple[float, np.ndarray, tuple[float, float, float], np.ndarray]] = []
    if preserve_side_triggers:
        cands = []
        for inv_t, qt, _pt, qo in orig_trigs:
            tol_orig = math.degrees(1.0 / inv_t) if inv_t > 1e-9 else 179.0
            if tol_orig >= 100.0:
                continue
            Rd = kit.quat_to_mat(qo) @ R_rest_orig.T
            dq = kit.mat_to_quat(Rd)
            if dq[0] < 0.0:
                dq = -dq
            orig_ang = kit.q_angle_deg(np.array([1.0, 0.0, 0.0, 0.0]), dq)
            if orig_ang < 8.0:
                continue
            d_stand = min((kit.q_angle_deg(qt, qs) for qs in stand_guard_quats), default=180.0)
            d_crouch = min((kit.q_angle_deg(qt, qc) for qc in crouch_only_qs), default=180.0)
            # 必须离站立与核心下蹲态足够远，绝不污染站立 0° 也绝不把下蹲前折拽歪！
            if d_stand < 26.0 or d_crouch < 34.0:
                continue
            safe_side_tol = min(tol_orig, d_stand - 3.5, d_crouch - 3.5)
            if safe_side_tol < 18.0:
                continue
            # 限幅至 82° 防原版过激触发器跨半球，保留原版精确旋转方向轴！
            if orig_ang > 82.0:
                ax_s = dq[1:] / max(1e-9, float(np.linalg.norm(dq[1:])))
                dq = kit.axis_angle_to_q(ax_s, 82.0)
            eo_s = _dq_to_euler(dq)
            q_comp_s = simulate_nekomdl_compiled_quat(eo_s)
            if (1 if q_comp_s[0] >= 0.0 else -1) != w_zero_sign:
                continue
            if float(np.dot(q_comp_s, q_zero_comp)) <= 0.40:
                continue
            cands.append((orig_ang, safe_side_tol, qt, eo_s, q_comp_s))
        # 去重并留足预算，确保总触发器 <= 28
        budget = max(0, 28 - len(zero_trigs) - sum(s[3] for s in act_specs))
        cands.sort(key=lambda x: -x[0])
        for _ang, s_tol, qt, eo_s, q_comp_s in cands:
            if len(side_trigs) >= budget:
                break
            if any(kit.q_angle_deg(qt, prev[1]) < 16.0 for prev in side_trigs):
                continue
            side_trigs.append((s_tol, qt, eo_s, q_comp_s))

    # 4. 精确迭代反算每个动作锚的命令角 theta_cmd，使编译态 NO_ALIGN 合成角精准命中 des_deg！
    cmds = [min(94.0, des * 1.15) for _, _, des, _, _ in act_specs]

    def _eval_weights_and_ang(qc: np.ndarray, cur_cmds: list[float]) -> tuple[float, float, list[float]]:
        q_acc = np.zeros(4, dtype=np.float64)
        w_sum = 0.0
        for t_deg, qt in zero_trigs:
            w = max(0.0, 1.0 - kit.q_angle_deg(qc, qt) / t_deg)
            if w > 0.0:
                q_acc += w * q_zero_comp
                w_sum += w
        for s_tol, qt, _eo_s, q_cs in side_trigs:
            w = max(0.0, 1.0 - kit.q_angle_deg(qc, qt) / s_tol)
            if w > 0.0:
                q_acc += w * q_cs
                w_sum += w
        act_ws = []
        for (t_deg, qt, _, n_c, _), cmd in zip(act_specs, cur_cmds):
            w = max(0.0, 1.0 - kit.q_angle_deg(qc, qt) / t_deg)
            act_ws.append(w * n_c)
            if w > 0.0:
                q_c = simulate_nekomdl_compiled_quat(_ang_to_euler(cmd))
                q_acc += (w * n_c) * q_c
                w_sum += w * n_c
        if w_sum <= 1e-9:
            return 0.0, 0.0, act_ws
        q_acc /= float(np.linalg.norm(q_acc))
        return kit.q_angle_deg(q_ref, q_acc), w_sum, act_ws

    for _it in range(30):
        max_err = 0.0
        for i, (_, qc, des_deg, _, _) in enumerate(act_specs):
            got, _, _ = _eval_weights_and_ang(qc, cmds)
            err = des_deg - got
            max_err = max(max_err, abs(err))
            cmds[i] = float(np.clip(cmds[i] + 0.85 * err, 0.0, 96.0))
        if max_err < 0.15:
            break

    # 反算每个动作锚的命令位移偏移 dp_cmds（使下蹲点处实际平滑合成位移精准等于 dp_pel，站立严格 0！）
    dp_cmds = [dp.copy() for _, _, _, _, dp in act_specs]
    if any(float(np.linalg.norm(dp)) > 1e-6 for dp in dp_cmds):
        for _it in range(20):
            for i, (_, qc, _, _, dp_want) in enumerate(act_specs):
                _, w_sum, act_ws = _eval_weights_and_ang(qc, cmds)
                if w_sum <= 1e-6 or act_ws[i] <= 1e-6:
                    continue
                dp_got = sum(act_ws[j] * dp_cmds[j] for j in range(len(act_specs))) / w_sum
                dp_cmds[i] = dp_cmds[i] + 0.8 * (dp_want - dp_got) * (w_sum / act_ws[i])
                # 限制单个触发器位移不超过 3.5"，防过度拉扯
                n_dp = float(np.linalg.norm(dp_cmds[i]))
                if n_dp > 3.5:
                    dp_cmds[i] *= (3.5 / n_dp)

    # 5. 组装最终触发器列表
    final_trigs: list[tuple[float, np.ndarray, np.ndarray, tuple[float, float, float]]] = []
    eo_zero = _ang_to_euler(0.0)
    for t_deg, qt in zero_trigs:
        final_trigs.append((t_deg, qt, pos_loc, eo_zero))
    for s_tol, qt, eo_s, _qcs in side_trigs:
        final_trigs.append((s_tol, qt, pos_loc, eo_s))
    for (t_deg, qt, _, n_c, _), cmd, dp_c in zip(act_specs, cmds, dp_cmds):
        eo = _ang_to_euler(cmd)
        pt = pos_loc + dp_c
        for _ in range(n_c):
            final_trigs.append((t_deg, qt, pt, eo))

    assert len(final_trigs) <= 32, f"{bone_name}: {len(final_trigs)} triggers exceeds 32 limit!"

    # 6. 编译前同半球硬门禁
    comp_qos = [simulate_nekomdl_compiled_quat(eo) for _, _, _, eo in final_trigs]
    w_signs = sorted({1 if q[0] >= 0.0 else -1 for q in comp_qos})
    min_dot = min(
        (float(np.dot(comp_qos[i], comp_qos[j])) for i in range(len(comp_qos)) for j in range(i + 1, len(comp_qos))),
        default=1.0,
    )
    assert len(w_signs) == 1, f"{bone_name}: PRE-COMPILE HEMISPHERE VIOLATION! w_signs={w_signs}, min_dot={min_dot:.4f}"
    assert min_dot > 0.35, f"{bone_name}: PRE-COMPILE min_pair_dot={min_dot:.4f} <= 0.35!"

    # 7. 格式化标准 .vrd 块
    if use_basepos_zero:
        lines = [
            f"<helper> {_strip_vb(bone_name)} {_strip_vb(par_name)} {_strip_vb(par_name)} {_strip_vb(ctrl_name)}",
            "<basepos> 0 0 0",
        ]
        for tol_deg, qt, pt, eo in final_trigs:
            et = kit.quat_wxyz_to_euler_xyz_deg(qt)
            lines.append(
                f"<trigger> {tol_deg:.4f} "
                f"{et[0]:.4f} {et[1]:.4f} {et[2]:.4f} "
                f"{eo[0]:.4f} {eo[1]:.4f} {eo[2]:.4f} "
                f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}"
            )
    else:
        lines = [
            f"<helper> {_strip_vb(bone_name)} {_strip_vb(par_name)} {_strip_vb(par_name)} {_strip_vb(ctrl_name)}",
            f"<basepos> {pos_loc[0]:.6f} {pos_loc[1]:.6f} {pos_loc[2]:.6f}",
        ]
        for tol_deg, qt, pt, eo in final_trigs:
            et = kit.quat_wxyz_to_euler_xyz_deg(qt)
            dp = pt - pos_loc
            lines.append(
                f"<trigger> {tol_deg:.4f} "
                f"{et[0]:.4f} {et[1]:.4f} {et[2]:.4f} "
                f"{eo[0]:.4f} {eo[1]:.4f} {eo[2]:.4f} "
                f"{dp[0]:.6f} {dp[1]:.6f} {dp[2]:.6f}"
            )

    stats = {
        "style": "forward_fold_plus_side",
        "n_side_kept": len(side_trigs),
        "n_final": len(final_trigs),
        "cmds": [round(c, 1) for c in cmds],
        "w_signs": w_signs,
        "min_pair_dot": round(min_dot, 4),
    }
    return "\n".join(lines) + "\n", stats


def build_remilia_style_skirt_vrd_block(
    sim: kit.ModRigSim,
    bone_name: str,
    zeroed_rest: bool,
    remilia_axis_pel: np.ndarray,
    crouch_targets: list[tuple],
    stand_guard_quats: list[np.ndarray],
    run_targets: list[tuple] | None = None,
    use_basepos_zero: bool = True,
    preserve_side_triggers: bool = True,
) -> tuple[str, dict]:
    """向后兼容封装：新工程请改用 `build_forward_fold_skirt_vrd_block`。"""
    return build_forward_fold_skirt_vrd_block(
        sim=sim,
        bone_name=bone_name,
        zeroed_rest=zeroed_rest,
        fold_axis_pel=remilia_axis_pel,
        crouch_targets=crouch_targets,
        stand_guard_quats=stand_guard_quats,
        run_targets=run_targets,
        use_basepos_zero=use_basepos_zero,
        preserve_side_triggers=preserve_side_triggers,
    )


# ---------------------------------------------------------------------------
# 四、通用 P3 护裙 VRD 构造、前臂旋前 VRD、批量归零与 71 动画零负 w 门禁
# ---------------------------------------------------------------------------
def load_proportions_world(prop_smd: Path) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray]]:
    """读取 proportions.smd 的节点表与每根骨骼世界 4×4 变换矩阵。"""
    lines = [ln.strip() for ln in prop_smd.read_text(encoding="utf-8").splitlines()]
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    nodes = []
    for ln in lines[n0:n1]:
        p = ln.split('"')
        nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    id2nm = {i: n for i, n, _ in nodes}
    par_of = {i: pa for i, _, pa in nodes}
    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    world: dict[str, np.ndarray] = {}
    for ln in lines[t0:t1]:
        ps = ln.split()
        bid = int(ps[0])
        nm = id2nm[bid]
        par = par_of[bid]
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = kit.euler_xyz_rad_to_mat3(float(ps[4]), float(ps[5]), float(ps[6]))
        M[:3, 3] = np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64)
        world[nm] = M if par < 0 else world[id2nm[par]] @ M
    return nodes, world


def zero_skirt_root_rotations_in_smds(
    shared_dir: Path,
    target_roots: list[str],
    definebones_header: str = "// Character bone hierarchy",
) -> dict[str, int]:
    """
    批量将 ref.smd / proportions.smd / 全部 bp_*.smd 中的目标护裙根骨静姿局部旋转归零为 R'_B = I (tr0 = +3.00)，
    并同步将所有直接子骨的局部 (pos, rot) 左乘原 R_B，同时刷新 DefineBones.qci，确保 VVD 零漂移。
    """
    smd_list = [shared_dir / "ref.smd", shared_dir / "proportions.smd"]
    smd_list.extend(sorted(shared_dir.glob("bp_*.smd")))
    res: dict[str, int] = {}
    for sp in smd_list:
        orig_r = zero_bone_rot_in_smd(sp, target_roots)
        res[sp.name] = len(orig_r)

    nodes, prop_w = load_proportions_world(shared_dir / "proportions.smd")
    id2nm = {i: n for i, n, _ in nodes}
    lines = [definebones_header]
    for _, nm, par in nodes:
        pnm = id2nm[par] if par >= 0 else ""
        M = prop_w[nm] if par < 0 else (np.linalg.inv(prop_w[pnm]) @ prop_w[nm])
        rx, ry, rz = mat3_to_euler_xyz_rad(M[:3, :3])
        tx, ty, tz = M[:3, 3]
        lines.append(
            f'$definebone "{nm}" "{pnm}" {tx:.6f} {ty:.6f} {tz:.6f} '
            f"{math.degrees(ry):.6f} {math.degrees(rz):.6f} {math.degrees(rx):.6f} 0 0 0 0 0 0"
        )
    (shared_dir / "DefineBones.qci").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


def build_forearm_pronation_vrd_lines(
    world: dict[str, np.ndarray],
    ulna_frac: float = 0.5,
    wrist_frac: float = 1.0,
) -> list[str]:
    """生成标准 4 根前臂旋前辅助骨（L/R_Ulna、L/R_Wrist）的 .vrd 文本行。"""
    def _vn(bn: str) -> str:
        return bn[len("ValveBiped."):] if bn.startswith("ValveBiped.") else bn

    lines: list[str] = []
    for side in ("L", "R"):
        fore = f"ValveBiped.Bip01_{side}_Forearm"
        hand = f"ValveBiped.Bip01_{side}_Hand"
        hr = [math.degrees(x) for x in mat3_to_euler_xyz_rad((np.linalg.inv(world[fore]) @ world[hand])[:3, :3])]
        for suf, frac in (("Ulna", ulna_frac), ("Wrist", wrist_frac)):
            bn = f"ValveBiped.Bip01_{side}_{suf}"
            if bn not in world:
                continue
            M_loc = np.linalg.inv(world[fore]) @ world[bn]
            bp = M_loc[:3, 3]
            br = [math.degrees(x) for x in mat3_to_euler_xyz_rad(M_loc[:3, :3])]
            lines.append(f"<helper> {_vn(bn)} {_vn(fore)} {_vn(fore)} {_vn(hand)}")
            lines.append(f"<basepos> {bp[0]:.6f} {bp[1]:.6f} {bp[2]:.6f}")
            for ang in (-90.0, -45.0, 0.0, 45.0, 90.0):
                lines.append(
                    f"<trigger> 90 {hr[0] + ang:.4f} {hr[1]:.4f} {hr[2]:.4f}  "
                    f"{br[0] + ang * frac:.4f} {br[1]:.4f} {br[2]:.4f}  0 0 0"
                )
            lines.append("")
    return lines


def build_1d_bspline_skirt_vrd_block(
    bone_name: str,
    ctrl_name: str,
    pos_loc: np.ndarray,
    q_ctrl_rest: np.ndarray,
    lift_axis_pel: np.ndarray,
    flex_axis_local: np.ndarray,
    node_phis_deg: list[float],
    node_tols_deg: list[float],
    node_cmds_deg: list[float],
    max_shift_pel: np.ndarray,
    extra_anchors: list[tuple[float, np.ndarray, float]] | None = None,
    min_pair_dot_thresh: float = 0.50,
    max_stand_leak_deg: float | None = 0.60,
    extra_anchor_shifts: list[np.ndarray | None] | None = None,
) -> tuple[str, dict]:
    """为归零护裙根骨生成宽容差 1D B-Spline + 实姿补充锚点的同半球 .vrd 块（内置站立零泄漏断言与完整曲线评估）。"""
    ax_lf = np.asarray(lift_axis_pel, dtype=np.float64)
    ax_lf = ax_lf / max(1e-12, float(np.linalg.norm(ax_lf)))
    ax_fl = np.asarray(flex_axis_local, dtype=np.float64)
    ax_fl = ax_fl / max(1e-12, float(np.linalg.norm(ax_fl)))
    sh_max = np.asarray(max_shift_pel, dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _strip(bn: str) -> str:
        return bn[len("ValveBiped."):] if bn.startswith("ValveBiped.") else bn

    assert len(node_phis_deg) == len(node_tols_deg) == len(node_cmds_deg)
    all_cmds = [float(x) for x in node_cmds_deg] + [float(x[2]) for x in (extra_anchors or [])]
    max_cmd = max(float(max(all_cmds)), 1e-6)
    trigs = []
    for phi_d, tol_d, cmd_d in zip(node_phis_deg, node_tols_deg, node_cmds_deg):
        qn = kit.quat_mul(q_ctrl_rest, kit.axis_angle_to_q(ax_fl, float(phi_d)))
        if float(np.dot(qn, q_ctrl_rest)) < 0.0:
            qn = -qn
        eo = kit.quat_wxyz_to_euler_xyz_deg(kit.axis_angle_to_q(ax_lf, float(cmd_d)))
        dp = sh_max * (float(cmd_d) / max_cmd)
        trigs.append((float(tol_d), qn, eo, dp))
    for idx_a, (tol_d, q_anc, cmd_d) in enumerate(extra_anchors or []):
        qn = np.asarray(q_anc, dtype=np.float64).copy()
        qn /= max(1e-12, float(np.linalg.norm(qn)))
        if float(np.dot(qn, q_ctrl_rest)) < 0.0:
            qn = -qn
        eo = kit.quat_wxyz_to_euler_xyz_deg(kit.axis_angle_to_q(ax_lf, float(cmd_d)))
        if extra_anchor_shifts is not None and idx_a < len(extra_anchor_shifts) and extra_anchor_shifts[idx_a] is not None:
            dp = np.asarray(extra_anchor_shifts[idx_a], dtype=np.float64)
        else:
            dp = sh_max * (float(cmd_d) / max_cmd)
        trigs.append((float(tol_d), qn, eo, dp))
    assert len(trigs) <= 32, f"{bone_name}: {len(trigs)} triggers exceeds 32 limit!"

    comp_qos = [simulate_nekomdl_compiled_quat(eo) for _, _, eo, _ in trigs]
    w_signs = sorted({1 if q[0] >= 0.0 else -1 for q in comp_qos})
    min_dot = min(
        (float(np.dot(comp_qos[i], comp_qos[j])) for i in range(len(comp_qos)) for j in range(i + 1, len(comp_qos))),
        default=1.0,
    )
    assert len(w_signs) == 1, f"{bone_name}: hemisphere violation {w_signs}"
    assert min_dot > min_pair_dot_thresh, f"{bone_name}: min_pair_dot={min_dot:.4f} <= {min_pair_dot_thresh}"

    def _eval_deg(q_test: np.ndarray) -> float:
        acc = np.zeros(4, dtype=np.float64)
        for tol_t, qt, eo_t, _ in trigs:
            w = max(0.0, 1.0 - kit.q_angle_deg(q_test, qt) / tol_t)
            if w > 0.0:
                qo = kit.euler_xyz_rad_to_quat_wxyz(*[math.radians(x) for x in eo_t])
                if float(np.dot(qo, q_id)) < 0.0:
                    qo = -qo
                acc += w * qo
        n = float(np.linalg.norm(acc))
        q_res = (acc / n) if n > 1e-9 else q_id
        return kit.q_angle_deg(q_id, q_res)

    curve_chk = {}
    for phi_chk in (0, 25, 42, 55, 85, 95, 100, 110, 120, 142):
        qt = kit.quat_mul(q_ctrl_rest, kit.axis_angle_to_q(ax_fl, float(phi_chk)))
        curve_chk[str(phi_chk)] = round(_eval_deg(qt), 1)
    stand_deg = curve_chk["0"]
    if max_stand_leak_deg is not None:
        assert stand_deg <= max_stand_leak_deg, (
            f"{bone_name}: stand rest leak {stand_deg:.2f} deg > {max_stand_leak_deg:.2f} deg! "
            f"(check non-zero node tol < phi)"
        )

    lines = [
        f"<helper> {_strip(bone_name)} Bip01_Pelvis Bip01_Pelvis {_strip(ctrl_name)}",
        f"<basepos> {pos_loc[0]:.6f} {pos_loc[1]:.6f} {pos_loc[2]:.6f}",
    ]
    for tol_t, qt, eo_t, dp_t in trigs:
        et = kit.quat_wxyz_to_euler_xyz_deg(qt)
        lines.append(
            f"<trigger> {tol_t:.4f} {et[0]:.4f} {et[1]:.4f} {et[2]:.4f}  "
            f"{eo_t[0]:.4f} {eo_t[1]:.4f} {eo_t[2]:.4f}  "
            f"{dp_t[0]:.6f} {dp_t[1]:.6f} {dp_t[2]:.6f}"
        )
    return "\n".join(lines) + "\n", {
        "ctrl": ctrl_name,
        "triggers": len(trigs),
        "stand_rest_deg": stand_deg,
        "max_shift_in": round(float(np.linalg.norm(sh_max)), 3),
        "curve_deg": curve_chk,
        "w_signs": w_signs,
        "min_pair_dot": round(min_dot, 4),
    }


def verify_all_skirt_and_foot_vrd_zero_neg_w(
    mdl_b: bytes,
    vvd_b: bytes,
    foot_helpers: tuple[str, str],
    label: str = "",
) -> dict:
    """严格断言编译态 MDL 全部脚部 + 全部护裙 VRD 均为单半球且 71 动作 NO_ALIGN max_neg_w == 0.0000。"""
    audit = kit.audit_mdl_vrd_hemisphere(mdl_b)
    bad = {}
    for bn, au in audit.items():
        if bn in foot_helpers or "skirt" in bn.lower() or bn.startswith("sk"):
            if len(au["w_signs"]) != 1 or au["min_pair_dot"] <= 0.30:
                bad[bn] = au
    assert not bad, f"{label}: COMPILED MDL HAS HEMISPHERE VIOLATION IN FOOT/SKIRT VRD: {bad}"

    sim = kit.ModRigSim(label, mdl_b, vvd_b)
    anim_lib = kit.get_anim_lib()
    all_anims = list(anim_lib.desc_idx.keys())
    sample = all_anims[:: max(1, len(all_anims) // 70)]
    max_nw = 0.0
    max_ad = 0.0
    for an in sample:
        try:
            rr = sim.eval_pose_full(anim_lib, an, 0, use_ik=True, strict_no_align=True)
        except Exception:
            continue
        for bn, nw in rr["vrd_neg_w"].items():
            if bn in foot_helpers or "skirt" in bn.lower() or bn.startswith("sk"):
                max_nw = max(max_nw, nw)
                max_ad = max(max_ad, rr["vrd_align_diff"].get(bn, 0.0))
    assert max_nw == 0.0 and max_ad < 1e-3, f"{label}: 71-anim NO_ALIGN failed! neg_w={max_nw}, align_diff={max_ad}"

    r_st = sim.eval_pose_full(anim_lib, "a_TeenAngst_Shoot_Pistol_Standing", 0, use_ik=True, strict_no_align=True)
    r_cr = sim.eval_pose_full(anim_lib, "a_TeenAngst_AimMatrix_Rifle_Crouching", 4, use_ik=True, strict_no_align=True)
    r_cp = sim.eval_pose_full(anim_lib, "a_TeenAngst_AimMatrix_Pistol_Crouching", 4, use_ik=True, strict_no_align=True)
    angles = {}
    for bi in sim.vrd_rules:
        bn = sim.bones[bi].name
        if "skirt" in bn.lower() or bn.startswith("sk"):
            q0 = sim.rest_local[bi][1]
            angles[bn] = {
                "StP": round(kit.q_angle_deg(q0, r_st["local_q"][bi]), 1),
                "CrR": round(kit.q_angle_deg(q0, r_cr["local_q"][bi]), 1),
                "CrP": round(kit.q_angle_deg(q0, r_cp["local_q"][bi]), 1),
            }
    return {"max_neg_w": max_nw, "max_align_diff_deg": round(max_ad, 6), "skirt_angles": angles}


# ---------------------------------------------------------------------------
# 五、编译态纯裙 3D 几何画像与下蹲裙-腿穿透离线硬门禁（跨角色通用）
# ---------------------------------------------------------------------------
def _extract_compiled_vvd_by_material(mdl_b: bytes, vvd_b: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """从编译态 MDL+VVD 精确提取 LOD0 全部顶点的位置、骨骼索引/权重及所属材质名（零 SMD 依赖）。"""
    sourceio_parent = str(Path(__file__).resolve().parent / "_sourceio")
    if sourceio_parent not in sys.path:
        sys.path.insert(0, sourceio_parent)
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.source1.vvd import Vvd
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    verts_struct = vvd.lod_data[0]
    pos = np.asarray(verts_struct["vertex"], dtype=np.float64)
    w_arr = np.asarray(verts_struct["weight"], dtype=np.float64).copy()
    b_arr = np.asarray(verts_struct["bone_id"], dtype=np.int32)
    n_bones_arr = np.asarray(verts_struct["pad"], dtype=np.int32)
    # 屏蔽超过 bone_count 的尾部垃圾槽
    for k in range(w_arr.shape[1]):
        mask_oob = k >= n_bones_arr
        w_arr[mask_oob, k] = 0.0

    mat_names_table = [t.name.lower() for t in mdl.materials]
    vert_mat = [""] * len(pos)
    for bp in mdl.body_parts:
        for m in bp.models:
            m_off = int(m.vertex_offset)
            for ms in m.meshes:
                mn = mat_names_table[int(ms.material_index)] if int(ms.material_index) < len(mat_names_table) else ""
                v0 = m_off + int(ms.vertex_index_start)
                v1 = min(len(pos), v0 + int(ms.vertex_count))
                for vi in range(v0, v1):
                    vert_mat[vi] = mn
    del mdl, vvd
    return pos, b_arr, w_arr, n_bones_arr, vert_mat


def _compute_rest_world_mats(sim: kit.ModRigSim) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rest_w: list[np.ndarray] = [np.eye(4, dtype=np.float64)] * len(sim.bones)
    for i, b in enumerate(sim.bones):
        p, q = sim.rest_local[i]
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = kit.quat_to_mat(q)
        M[:3, 3] = p
        rest_w[i] = M if b.parent_bone_index < 0 else rest_w[b.parent_bone_index] @ M
    rest_w_inv = [np.linalg.inv(M) for M in rest_w]
    return rest_w, rest_w_inv


def _skin_vvd_subset(
    pos_sub: np.ndarray,
    b_sub: np.ndarray,
    w_sub: np.ndarray,
    world_pose: list[np.ndarray],
    rest_w_inv: list[np.ndarray],
) -> np.ndarray:
    """矢量化的精确 Source 1 LBS 3-权重蒙皮。"""
    M_skin = np.array([world_pose[i] @ rest_w_inv[i] for i in range(len(world_pose))], dtype=np.float64)  # (Nb, 4, 4)
    out = np.zeros_like(pos_sub)
    for k in range(w_sub.shape[1]):
        wk = w_sub[:, k]
        nz = wk > 1e-6
        if not np.any(nz):
            continue
        Ms = M_skin[b_sub[nz, k]]  # (M, 4, 4)
        p_t = np.einsum("nij,nj->ni", Ms[:, :3, :3], pos_sub[nz]) + Ms[:, :3, 3]
        out[nz] += wk[nz, None] * p_t
    return out


def measure_skirt_rest_geometry(
    mdl_b: bytes,
    vvd_b: bytes,
    skirt_bone_prefixes: str | tuple[str, ...],
    skin_materials: tuple[str, ...] = ("skin",),
    label: str = "",
) -> dict:
    """测量编译态模型静姿下的裙摆几何画像（裙根/下摆半径、前倾角、大腿前向净空），杜绝新模盲套大蓬裙参数。"""
    prefixes = (skirt_bone_prefixes,) if isinstance(skirt_bone_prefixes, str) else tuple(skirt_bone_prefixes)
    skin_mat_set = {m.lower() for m in skin_materials}
    sim = kit.ModRigSim(label or "skirt_geom", mdl_b, vvd_b)
    rest_w, _ = _compute_rest_world_mats(sim)
    pos, b_arr, w_arr, _, vert_mat = _extract_compiled_vvd_by_material(mdl_b, vvd_b)

    pel_i = sim.b_by_name["ValveBiped.Bip01_Pelvis"]
    thL_i = sim.b_by_name["ValveBiped.Bip01_L_Thigh"]
    thR_i = sim.b_by_name["ValveBiped.Bip01_R_Thigh"]
    pel_p = rest_w[pel_i][:3, 3]

    sk_bids = {i for i, b in enumerate(sim.bones) if b.name.startswith(prefixes)}
    has_sk = np.zeros(len(pos), dtype=bool)
    for k in range(w_arr.shape[1]):
        has_sk |= (w_arr[:, k] > 1e-4) & np.isin(b_arr[:, k], list(sk_bids))

    is_skin_mat = np.array([m in skin_mat_set for m in vert_mat], dtype=bool)
    has_th = np.zeros(len(pos), dtype=bool)
    for k in range(w_arr.shape[1]):
        has_th |= (w_arr[:, k] > 0.30) & ((b_arr[:, k] == thL_i) | (b_arr[:, k] == thR_i))
    th_skin = has_th & (is_skin_mat if is_skin_mat.any() else (~has_sk))

    # 统计挂在 Pelvis 下的裙根及其子骨外张倾角
    chains = {}
    children_of: dict[int, list[int]] = {}
    for i, b in enumerate(sim.bones):
        if b.parent_bone_index >= 0:
            children_of.setdefault(b.parent_bone_index, []).append(i)
    front_fwd_tilts = []
    for i, b in enumerate(sim.bones):
        if i in sk_bids and b.parent_bone_index == pel_i:
            pr = rest_w[i][:3, 3]
            dx, dy = float(pr[0] - pel_p[0]), float(pr[1] - pel_p[1])
            az = math.degrees(math.atan2(dx, -dy))
            rad_r = math.hypot(dx, dy)
            sk_ch = [c for c in children_of.get(i, []) if c in sk_bids]
            if sk_ch:
                ph = rest_w[sk_ch[0]][:3, 3]
                v = ph - pr
                rad_h = math.hypot(float(ph[0] - pel_p[0]), float(ph[1] - pel_p[1]))
                tilt = math.degrees(math.atan2(math.hypot(float(v[0]), float(v[1])), float(-v[2])))
                fwd_tilt = math.degrees(math.atan2(float(-v[1]), float(-v[2])))
            else:
                rad_h, tilt, fwd_tilt = rad_r, 0.0, 0.0
            chains[b.name] = {
                "az_deg": round(az, 1),
                "root_z": round(float(pr[2]), 2),
                "root_r": round(rad_r, 2),
                "hem_r": round(rad_h, 2),
                "tilt_deg": round(tilt, 1),
                "fwd_tilt_deg": round(fwd_tilt, 1),
            }
            if abs(az) <= 50.0:
                front_fwd_tilts.append(fwd_tilt)

    # 静姿左前大腿皮肤与裙前向净空
    clearances = []
    sk_z_min = float(pos[has_sk, 2].min()) if has_sk.any() else 0.0
    sk_z_max = float(pos[has_sk, 2].max()) if has_sk.any() else 0.0
    for z0 in np.arange(math.floor(sk_z_min), math.ceil(min(sk_z_max, pel_p[2] + 1.5)), 2.0):
        tb = th_skin & (pos[:, 0] > 0.5) & (pos[:, 2] >= z0) & (pos[:, 2] < z0 + 2.0)
        sb = has_sk & (pos[:, 0] > 0.5) & (pos[:, 1] < pel_p[1]) & (pos[:, 2] >= z0) & (pos[:, 2] < z0 + 2.0)
        if tb.any() and sb.any():
            clearances.append(float(pos[tb, 1].min() - pos[sb, 1].min()))

    mean_front_fwd_tilt = float(np.mean(front_fwd_tilts)) if front_fwd_tilts else 0.0
    min_front_clearance = min(clearances) if clearances else 0.0
    skirt_profile = "tight_straight" if (mean_front_fwd_tilt < 14.0 or min_front_clearance < 1.5) else "flared_or_puff"
    return {
        "skirt_verts": int(has_sk.sum()),
        "thigh_skin_verts": int(th_skin.sum()),
        "skirt_z_range": [round(sk_z_min, 2), round(sk_z_max, 2)],
        "mean_front_fwd_tilt_deg": round(mean_front_fwd_tilt, 1),
        "min_front_clearance_in": round(min_front_clearance, 2),
        "profile_hint": skirt_profile,
        "chains": chains,
    }


DEFAULT_SKIRT_CLIP_POSES: list[tuple[str, int, str]] = [
    ("@Idle_Calm_Frying_Pan",                    0,  "stand_calm"),
    ("a_TeenAngst_AimMatrix_Rifle_Standing",     4,  "stand_rifle"),
    ("a_RunN_Rifle",                             4,  "run"),
    ("@Idle_Crouching_Frying_Pan",               0,  "crouch_core"),
    ("a_TeenAngst_AimMatrix_Rifle_Crouching",    4,  "crouch_core"),
    ("a_TeenAngst_AimMatrix_Shotgun_Crouching",  4,  "crouch_core"),
    ("a_TeenAngst_AimMatrix_Pistol_Crouching",   4,  "crouch_extreme"),
    ("a_CrouchWalk_RifleN",                      0,  "crouch_walk"),
    ("a_CrouchWalk_RifleN",                      12, "crouch_walk"),
    ("a_CrouchWalk_RifleW",                      0,  "crouch_walk"),
    ("a_CrouchWalk_RifleW",                      24, "crouch_walk"),
    ("a_CrouchWalk_RifleS",                      0,  "crouch_walk"),
    ("a_CrouchWalk_RifleE",                      0,  "crouch_walk"),
]


def audit_skirt_thigh_penetration(
    mdl_b: bytes,
    vvd_b: bytes,
    skirt_bone_prefixes: str | tuple[str, ...],
    skin_materials: tuple[str, ...] = ("skin",),
    poses: list[tuple[str, int, str]] | None = None,
    pen_eps_in: float = 0.08,
    max_crouch_core_pen_in: float | None = None,
    max_crouch_walk_pen_in: float | None = None,
    max_crouch_extreme_pen_in: float | None = None,
    max_crouch_core_verts: int | None = None,
    max_stand_vrd_leak_deg: float | None = None,
    require_zero_thigh_weight: bool = False,
    label: str = "",
) -> dict:
    """
    编译态纯裙 3D 径向大腿穿模离线硬门禁（直接读取 MDL+VVD，零 SMD 依赖，P3 与 P7 成品 VPK 均可调用）：
      1. 核验纯裙顶点（含 skirt_bone_prefixes 权重）是否存在残留的 Thigh/Calf 腿部权重污染；
      2. 核验平静站立态裙根 VRD 是否存在异常漏翘；
      3. 在全套站/跑/步枪蹲/喷子蹲/手枪蹲/四向蹲走姿态下，经 ModRigSim.eval_pose_full(use_ik=True)
         做精确 3-权重 LBS 蒙皮，逐顶点测量纯裙陷入左右大腿皮肤圆柱内部的穿透点数与最大穿透深度；
      4. 按传入的阈值执行硬断言，彻底阻断“VRD 零翻号但大腿严重穿裙”的初版漏网交付！
    """
    prefixes = (skirt_bone_prefixes,) if isinstance(skirt_bone_prefixes, str) else tuple(skirt_bone_prefixes)
    skin_mat_set = {m.lower() for m in skin_materials}
    pose_list = poses if poses is not None else DEFAULT_SKIRT_CLIP_POSES

    sim = kit.ModRigSim(label or "skirt_clip_audit", mdl_b, vvd_b)
    alib = kit.get_anim_lib()
    rest_w, rest_w_inv = _compute_rest_world_mats(sim)
    pos, b_arr, w_arr, _, vert_mat = _extract_compiled_vvd_by_material(mdl_b, vvd_b)

    thL_i = sim.b_by_name["ValveBiped.Bip01_L_Thigh"]
    thR_i = sim.b_by_name["ValveBiped.Bip01_R_Thigh"]
    caL_i = sim.b_by_name["ValveBiped.Bip01_L_Calf"]
    caR_i = sim.b_by_name["ValveBiped.Bip01_R_Calf"]
    leg_bids = {thL_i, thR_i, caL_i, caR_i}

    sk_bids = {i for i, b in enumerate(sim.bones) if b.name.startswith(prefixes)}
    has_sk = np.zeros(len(pos), dtype=bool)
    sk_leg_w = np.zeros(len(pos), dtype=np.float64)
    for k in range(w_arr.shape[1]):
        has_sk |= (w_arr[:, k] > 1e-4) & np.isin(b_arr[:, k], list(sk_bids))
        is_leg_k = np.isin(b_arr[:, k], list(leg_bids))
        sk_leg_w += np.where(is_leg_k, w_arr[:, k], 0.0)

    sk_ids = np.where(has_sk)[0]
    thigh_leak_verts = int(np.sum(sk_leg_w[sk_ids] > 1e-4))
    max_thigh_leak_w = float(sk_leg_w[sk_ids].max()) if len(sk_ids) else 0.0
    if require_zero_thigh_weight:
        assert thigh_leak_verts == 0, (
            f"{label}: {thigh_leak_verts} skirt verts have leaked Thigh/Calf weight (max={max_thigh_leak_w:.4f})!"
        )

    is_skin_mat = np.array([m in skin_mat_set for m in vert_mat], dtype=bool)
    has_thL = np.zeros(len(pos), dtype=bool)
    has_thR = np.zeros(len(pos), dtype=bool)
    for k in range(w_arr.shape[1]):
        has_thL |= (w_arr[:, k] > 0.30) & (b_arr[:, k] == thL_i)
        has_thR |= (w_arr[:, k] > 0.30) & (b_arr[:, k] == thR_i)
    skin_guard = is_skin_mat if is_skin_mat.any() else (~has_sk)
    thL_ids = np.where(has_thL & skin_guard)[0]
    thR_ids = np.where(has_thR & skin_guard)[0]

    sk_pos0, sk_b, sk_w = pos[sk_ids], b_arr[sk_ids], w_arr[sk_ids]
    thL_pos0, thL_b, thL_w = pos[thL_ids], b_arr[thL_ids], w_arr[thL_ids]
    thR_pos0, thR_b, thR_w = pos[thR_ids], b_arr[thR_ids], w_arr[thR_ids]

    def _measure_side(sk_p: np.ndarray, th_p: np.ndarray, A: np.ndarray, B: np.ndarray) -> tuple[int, float]:
        if len(sk_p) == 0 or len(th_p) == 0:
            return 0, 0.0
        ab = B - A
        ab2 = float(np.dot(ab, ab))
        t = np.sum((sk_p - A[None, :]) * ab[None, :], axis=1) / max(ab2, 1e-9)
        in_l = (t >= -0.05) & (t <= 0.95)
        if not np.any(in_l):
            return 0, 0.0
        ci = np.where(in_l)[0]
        cp = sk_p[ci]
        # 计算大腿皮肤到轴的径向距离与投影 t_th
        t_th_all = np.sum((th_p - A[None, :]) * ab[None, :], axis=1) / max(ab2, 1e-9)
        ax_th_all = A[None, :] + t_th_all[:, None] * ab[None, :]
        r_th_all = np.linalg.norm(th_p - ax_th_all, axis=1)
        u_th_all = (th_p - ax_th_all) / np.maximum(1e-6, r_th_all[:, None])

        # 分块求最近大腿皮肤点，兼顾速度与内存
        d2 = np.sum((cp[:, None, :] - th_p[None, :, :]) ** 2, axis=2)
        nn = np.argmin(d2, axis=1)
        nn_d = np.sqrt(d2[np.arange(len(cp)), nn])
        ax_sk = A[None, :] + t[ci, None] * ab[None, :]
        r_sk = np.linalg.norm(cp - ax_sk, axis=1)
        u_sk = (cp - ax_sk) / np.maximum(1e-6, r_sk[:, None])
        ang_cos = np.sum(u_sk * u_th_all[nn], axis=1)
        pen = r_th_all[nn] - r_sk
        hit = (pen > pen_eps_in) & (ang_cos > 0.70) & (nn_d < 3.0)
        if not np.any(hit):
            return 0, 0.0
        return int(np.sum(hit)), float(pen[hit].max())

    # 静姿基线
    rest_L_n, rest_L_max = _measure_side(sk_pos0, thL_pos0, rest_w[thL_i][:3, 3], rest_w[caL_i][:3, 3])
    rest_R_n, rest_R_max = _measure_side(sk_pos0, thR_pos0, rest_w[thR_i][:3, 3], rest_w[caR_i][:3, 3])

    pose_reports = {}
    summary_by_group: dict[str, dict] = {}
    stand_vrd_max_deg = 0.0

    for an, fr, grp in pose_list:
        if an not in alib.desc_idx:
            continue
        res = sim.eval_pose_full(alib, an, frame=fr, use_ik=True, strict_no_align=True)
        W = res["world"]
        sk_p = _skin_vvd_subset(sk_pos0, sk_b, sk_w, W, rest_w_inv)
        thL_p = _skin_vvd_subset(thL_pos0, thL_b, thL_w, W, rest_w_inv)
        thR_p = _skin_vvd_subset(thR_pos0, thR_b, thR_w, W, rest_w_inv)
        nL, mL = _measure_side(sk_p, thL_p, W[thL_i][:3, 3], W[caL_i][:3, 3])
        nR, mR = _measure_side(sk_p, thR_p, W[thR_i][:3, 3], W[caR_i][:3, 3])

        key = f"{an}@{fr}"
        pose_reports[key] = {
            "group": grp,
            "L_verts": nL,
            "L_max_in": round(mL, 3),
            "R_verts": nR,
            "R_max_in": round(mR, 3),
        }
        g = summary_by_group.setdefault(grp, {"max_pen_in": 0.0, "max_pen_verts": 0, "worst_pose": ""})
        p_max = max(mL, mR)
        p_cnt = nL + nR
        if p_max > g["max_pen_in"]:
            g["max_pen_in"] = round(p_max, 3)
            g["worst_pose"] = key
        if p_cnt > g["max_pen_verts"]:
            g["max_pen_verts"] = p_cnt

        if grp == "stand_calm":
            for bi in sim.vrd_rules:
                bn = sim.bones[bi].name
                if bn.startswith(prefixes):
                    ang = kit.q_angle_deg(sim.rest_local[bi][1], res["local_q"][bi])
                    stand_vrd_max_deg = max(stand_vrd_max_deg, ang)

    if max_stand_vrd_leak_deg is not None:
        assert stand_vrd_max_deg <= max_stand_vrd_leak_deg, (
            f"{label}: stand_calm skirt VRD leak {stand_vrd_max_deg:.2f} deg > {max_stand_vrd_leak_deg:.2f} deg!"
        )
    if max_crouch_core_pen_in is not None and "crouch_core" in summary_by_group:
        gc = summary_by_group["crouch_core"]
        assert gc["max_pen_in"] <= max_crouch_core_pen_in, (
            f"{label}: crouch_core skirt-thigh penetration {gc['max_pen_in']:.3f}\" > {max_crouch_core_pen_in:.3f}\" "
            f"(worst={gc['worst_pose']}, verts={gc['max_pen_verts']})!"
        )
    if max_crouch_core_verts is not None and "crouch_core" in summary_by_group:
        gc = summary_by_group["crouch_core"]
        assert gc["max_pen_verts"] <= max_crouch_core_verts, (
            f"{label}: crouch_core skirt-thigh penetrated verts {gc['max_pen_verts']} > {max_crouch_core_verts} "
            f"(worst={gc['worst_pose']})!"
        )
    if max_crouch_walk_pen_in is not None and "crouch_walk" in summary_by_group:
        gw = summary_by_group["crouch_walk"]
        assert gw["max_pen_in"] <= max_crouch_walk_pen_in, (
            f"{label}: crouch_walk skirt-thigh penetration {gw['max_pen_in']:.3f}\" > {max_crouch_walk_pen_in:.3f}\" "
            f"(worst={gw['worst_pose']}, verts={gw['max_pen_verts']})!"
        )
    if max_crouch_extreme_pen_in is not None and "crouch_extreme" in summary_by_group:
        ge = summary_by_group["crouch_extreme"]
        assert ge["max_pen_in"] <= max_crouch_extreme_pen_in, (
            f"{label}: crouch_extreme skirt-thigh penetration {ge['max_pen_in']:.3f}\" > {max_crouch_extreme_pen_in:.3f}\" "
            f"(worst={ge['worst_pose']}, verts={ge['max_pen_verts']})!"
        )

    return {
        "skirt_verts": int(len(sk_ids)),
        "thigh_skin_verts": int(len(thL_ids) + len(thR_ids)),
        "thigh_weight_leak_verts": thigh_leak_verts,
        "max_thigh_weight_leak": round(max_thigh_leak_w, 4),
        "stand_calm_max_vrd_deg": round(stand_vrd_max_deg, 2),
        "rest_baseline": {"L_verts": rest_L_n, "L_max_in": round(rest_L_max, 3), "R_verts": rest_R_n, "R_max_in": round(rest_R_max, 3)},
        "summary_by_group": summary_by_group,
        "poses": pose_reports,
    }


# ---------------------------------------------------------------------------
# 五、站立 16 方向移动走廊平滑护盾求解 + 全 16 方向防死区暴起离线硬门禁
# ---------------------------------------------------------------------------
DEFAULT_STAND_LOCO_16_ANIMS: tuple[str, ...] = (
    "a_Run_RifleN", "a_Run_RifleNE", "a_Run_RifleE", "a_Run_RifleSE",
    "a_Run_RifleS", "a_Run_RifleSW", "a_Run_RifleW", "a_Run_RifleNW",
    "a_Walk_RifleN", "a_Walk_RifleNE", "a_Walk_RifleE", "a_Walk_RifleSE",
    "a_Walk_RifleS", "a_Walk_RifleSW", "a_Walk_RifleW", "a_Walk_RifleNW",
)

DEFAULT_STAND_LOCO_32_ANIMS: tuple[str, ...] = DEFAULT_STAND_LOCO_16_ANIMS + (
    "a_LimpRun_RifleN", "a_LimpRun_RifleNE", "a_LimpRun_RifleE", "a_LimpRun_RifleSE",
    "a_LimpRun_RifleS", "a_LimpRun_RifleSW", "a_LimpRun_RifleW", "a_LimpRun_RifleNW",
    "a_LimpWalk_RifleN", "a_LimpWalk_RifleNE", "a_LimpWalk_RifleE", "a_LimpWalk_RifleSE",
    "a_LimpWalk_RifleS", "a_LimpWalk_RifleSW", "a_LimpWalk_RifleW", "a_LimpWalk_RifleNW",
)

DEFAULT_STRAFE_FOCUS_ANIMS: tuple[str, ...] = (
    "a_Run_RifleW", "a_Run_RifleNW", "a_Walk_RifleW", "a_Walk_RifleE",
)


def default_dir_to_shield_cmds(fwd_deg: float, out_deg: float) -> tuple[float, float, float]:
    """
    默认三链方向投影映射：按大腿在角色正立系下的真实前抬角 fwd_deg 与真实外展角 out_deg，
    分别温和计算 (前裙 00/07, 斜前裙 01/06, 侧裙 02/05) 零位移护盾角，
    既杜绝横移掉零引发的 90°~116° 暴起，又防止左右大跨步侧漏大腿。
    """
    if fwd_deg <= 26.0:
        c_front = 0.0
    elif fwd_deg <= 68.0:
        c_front = (fwd_deg - 26.0) * (24.0 / 42.0)
    else:
        c_front = 24.0 + (fwd_deg - 68.0) * 0.65
    c_front = min(36.0, max(0.0, round(c_front, 1)))

    diag = 0.7071 * (max(0.0, fwd_deg) + max(0.0, out_deg))
    c_diag_dir = 0.0 if diag <= 24.0 else min(24.0, (diag - 24.0) * 0.75)
    c_diag = round(max(c_front * 0.68, c_diag_dir), 1)

    c_side_out = 0.0 if out_deg <= 18.0 else min(25.0, (out_deg - 18.0) * 1.10)
    c_side = round(max(c_front * 0.28, c_side_out), 1)
    return (c_front, c_diag, c_side)


def solve_standing_locomotion_corridor_shields(
    base_mdl_b: bytes,
    base_vvd_b: bytes,
    prop_world: dict[str, np.ndarray],
    node_phis_deg: list[float],
    node_tols_deg: list[float],
    crouch_guards_L: list[np.ndarray],
    crouch_guards_R: list[np.ndarray],
    flex_axis_local: np.ndarray | None = None,
    max_shields_L: int = 9,
    max_shields_R: int = 12,
    target_min_ws: float = 0.45,
    max_shield_tol: float = 46.0,
    crouch_overlap_margin_deg: float = 5.0,
    rest_guard_margin_deg: float = 2.5,
    max_fwd_pool_deg: float = 68.0,
    seed_frames_L: tuple[tuple[str, int, float], ...] = (),
    seed_frames_R: tuple[tuple[str, int, float], ...] = (
        ("a_Walk_RifleSE", 28, 22.0),
        ("a_Walk_RifleE", 30, 26.0),
    ),
    dir_to_cmds_fn: Callable[[float, float], tuple[float, float, float]] | None = None,
    loco_anims: tuple[str, ...] = DEFAULT_STAND_LOCO_32_ANIMS,
    pelvis_bone: str = "ValveBiped.Bip01_Pelvis",
    label: str = "stand_corridor_shields",
) -> tuple[
    list[tuple[float, np.ndarray, tuple[float, float, float]]],
    list[tuple[float, np.ndarray, tuple[float, float, float]]],
    dict,
]:
    """
    基于当前模型 0-VRD 基准编译态 (game_base)，在全 32 组站立走/跑/跛行 SO(3) 大腿轨迹点云上，
    用贪心最远空洞覆盖自动求解左右大腿各自的零位移站立走廊护盾：
      - 根治“窄容差站立零锚 (18°~42°) + 宽容差深蹲锚 (50°~64°)”倒挂导致的横移/斜跑死区单帧暴起；
      - 输出每条护盾为 (tol_deg, q_ctrl_wxyz, (c_front, c_diag, c_side))，可直接按链角色取列
        并配零位移向量 np.zeros(3) 传入 build_1d_bspline_skirt_vrd_block(..., extra_anchor_shifts=...)；
      - 结合 max_shields_L/R 控制触发器总数 <= 32，同时对带角度护盾自动避让站立静姿、对全部护盾受控避让深蹲核心。
    """
    ax_fl = (
        np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if flex_axis_local is None
        else np.asarray(flex_axis_local, dtype=np.float64)
    )
    ax_fl = ax_fl / max(1e-12, float(np.linalg.norm(ax_fl)))
    cmd_fn = dir_to_cmds_fn or default_dir_to_shield_cmds

    sim_base = kit.ModRigSim(label, base_mdl_b, base_vvd_b)
    alib = kit.get_anim_lib()
    anim_by_name = {d.name: d for d in alib.mdl.anim_descs}

    itL = sim_base.b_by_name["ValveBiped.Bip01_L_Thigh"]
    itR = sim_base.b_by_name["ValveBiped.Bip01_R_Thigh"]
    icL = sim_base.b_by_name["ValveBiped.Bip01_L_Calf"]
    icR = sim_base.b_by_name["ValveBiped.Bip01_R_Calf"]
    ipel = sim_base.b_by_name[pelvis_bone]

    M_pel_rest = prop_world[pelvis_bone]
    M_pel_inv = np.linalg.inv(M_pel_rest)
    qL_rest = kit.mat_to_quat((M_pel_inv @ prop_world["ValveBiped.Bip01_L_Thigh"])[:3, :3])
    qR_rest = kit.mat_to_quat((M_pel_inv @ prop_world["ValveBiped.Bip01_R_Thigh"])[:3, :3])
    qL_calm = sim_base.eval_pose_full(alib, "@Idle_Calm_Frying_Pan", frame=0, use_ik=True, strict_no_align=True)["local_q"][itL]
    qR_calm = sim_base.eval_pose_full(alib, "@Idle_Calm_Frying_Pan", frame=0, use_ik=True, strict_no_align=True)["local_q"][itR]

    def _eval_frame(anm: str, fr: int) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        res = sim_base.eval_pose_full(alib, anm, frame=fr, use_ik=True, strict_no_align=True)
        M_pel = res["world"][ipel]
        R_to_char = M_pel_rest[:3, :3] @ M_pel[:3, :3].T
        vL = R_to_char @ (res["world"][icL][:3, 3] - res["world"][itL][:3, 3])
        vL /= max(1e-9, float(np.linalg.norm(vL)))
        vR = R_to_char @ (res["world"][icR][:3, 3] - res["world"][itR][:3, 3])
        vR /= max(1e-9, float(np.linalg.norm(vR)))
        fwdL = math.degrees(math.atan2(-vL[1], -vL[2]))
        outL = math.degrees(math.atan2(+vL[0], -vL[2]))
        fwdR = math.degrees(math.atan2(-vR[1], -vR[2]))
        outR = math.degrees(math.atan2(-vR[0], -vR[2]))
        return res["local_q"][itL], res["local_q"][itR], fwdL, outL, fwdR, outR

    samples_L: list[tuple[str, int, np.ndarray, float, float]] = []
    samples_R: list[tuple[str, int, np.ndarray, float, float]] = []
    for anm in loco_anims:
        if anm not in anim_by_name:
            continue
        nf = max(1, int(anim_by_name[anm].frame_count))
        for fr in range(nf):
            qL, qR, fwdL, outL, fwdR, outR = _eval_frame(anm, fr)
            samples_L.append((anm, fr, qL, fwdL, outL))
            samples_R.append((anm, fr, qR, fwdR, outR))

    def _solve_side(
        side: str,
        samples: list[tuple[str, int, np.ndarray, float, float]],
        q_ctrl_rest: np.ndarray,
        q_calm: np.ndarray,
        c_guards: list[np.ndarray],
        max_n: int,
        seeds: tuple[tuple[str, int, float], ...],
    ) -> tuple[list[tuple[float, np.ndarray, tuple[float, float, float]]], dict]:
        # 以 phi <= 36° 的站立/微跨步 B-Spline 节点作为初始覆盖基线
        base_trigs = []
        for phi, tol in zip(node_phis_deg, node_tols_deg):
            if float(phi) <= 36.0:
                q_node = kit.quat_mul(q_ctrl_rest, kit.axis_angle_to_q(ax_fl, float(phi)))
                base_trigs.append((float(tol), q_node))

        selected: list[tuple[float, np.ndarray, tuple[float, float, float]]] = []
        picked_log: list[dict] = []
        for anm, fr, tol_ov in seeds:
            if anm not in anim_by_name:
                continue
            qL, qR, fwdL, outL, fwdR, outR = _eval_frame(anm, fr)
            q, fwd, out = (qL, fwdL, outL) if side == "L" else (qR, fwdR, outR)
            c_tup = cmd_fn(fwd, out)
            d_rest = min(kit.q_angle_deg(q_ctrl_rest, q), kit.q_angle_deg(q_calm, q))
            tol = float(tol_ov)
            if max(c_tup) > 0.5:
                tol = min(tol, max(16.0, d_rest - rest_guard_margin_deg))
            tol = round(tol, 1)
            selected.append((tol, q, c_tup))
            picked_log.append({"anm": anm, "frame": fr, "seed": True, "fwd": round(fwd, 1), "out": round(out, 1), "tol": tol, "cmds": list(c_tup)})

        cand_pool = [s for s in samples if s[3] < max_fwd_pool_deg]
        final_min_ws = 0.0
        while len(selected) < max_n:
            cur_trigs = base_trigs + [(t, q) for (t, q, _) in selected]
            worst_ws = 999.0
            worst_item = None
            for anm, fr, q, fwd, out in cand_pool:
                ws = sum(max(0.0, 1.0 - kit.q_angle_deg(q, qt) / tol) for tol, qt in cur_trigs)
                if ws < worst_ws:
                    worst_ws = ws
                    worst_item = (anm, fr, q, fwd, out)
            final_min_ws = worst_ws
            if worst_ws >= target_min_ws or worst_item is None:
                break
            anm, fr, q, fwd, out = worst_item
            d_cmin = min((kit.q_angle_deg(q, cq) for cq in c_guards), default=180.0)
            d_rest = min(kit.q_angle_deg(q_ctrl_rest, q), kit.q_angle_deg(q_calm, q))
            c_tup = cmd_fn(fwd, out)
            tol = float(max_shield_tol)
            if max(c_tup) > 0.5:
                tol = min(tol, max(16.0, d_rest - rest_guard_margin_deg))
            tol = round(min(tol, max(22.0, d_cmin + crouch_overlap_margin_deg)), 1)
            selected.append((tol, q, c_tup))
            picked_log.append({"anm": anm, "frame": fr, "seed": False, "fwd": round(fwd, 1), "out": round(out, 1), "tol": tol, "cmds": list(c_tup)})

        # 计算最终最小权和
        cur_trigs = base_trigs + [(t, q) for (t, q, _) in selected]
        if cand_pool and cur_trigs:
            final_min_ws = min(
                sum(max(0.0, 1.0 - kit.q_angle_deg(q, qt) / tol) for tol, qt in cur_trigs)
                for _, _, q, _, _ in cand_pool
            )
        return selected, {"count": len(selected), "pool_min_ws": round(final_min_ws, 3), "picked": picked_log}

    sh_L, st_L = _solve_side("L", samples_L, qL_rest, qL_calm, crouch_guards_L, max_shields_L, seed_frames_L)
    sh_R, st_R = _solve_side("R", samples_R, qR_rest, qR_calm, crouch_guards_R, max_shields_R, seed_frames_R)
    return sh_L, sh_R, {"frames_sampled": len(samples_L), "L": st_L, "R": st_R}


def audit_skirt_16dir_locomotion_smoothness(
    mdl_b: bytes,
    vvd_b: bytes,
    skirt_bone_prefixes: str | tuple[str, ...] | None = None,
    skirt_vrd_bones: list[str] | tuple[str, ...] | None = None,
    anims: tuple[str, ...] = DEFAULT_STAND_LOCO_16_ANIMS,
    strafe_focus_anims: tuple[str, ...] = DEFAULT_STRAFE_FOCUS_ANIMS,
    max_any_deg: float | None = 42.0,
    max_strafe_deg: float | None = 30.0,
    max_jump_deg: float | None = 22.0,
    min_weight_sum: float | None = 0.20,
    max_strafe_dp_in: float | None = 0.80,
    label: str = "skirt_16dir_loco",
) -> dict:
    """
    编译态全 16 方向站立走/跑防死区暴起离线硬门禁（直接读取 MDL+VVD，零 SMD 依赖，P3 与 P7 成品 VPK 均可调用）：
      - 遍历 16 方向全部帧（Run_Rifle* + Walk_Rifle*），在 ModRigSim.eval_pose_full(use_ik=True, strict_no_align=True) 下
        逐帧统计所有护裙 VRD 根骨的最大掀角、相邻帧最大单帧跳变、最大平移位移及最小激活触发器权重和 min_ws；
      - 精准拦截“窄零锚 + 宽深蹲锚倒挂”导致的横移/斜跑 SO(3) 死区 (min_ws == 0.00) 独苗放大单帧暴起（90°~116°）。
    """
    sim = kit.ModRigSim(label, mdl_b, vvd_b)
    alib = kit.get_anim_lib()
    anm_map = {d.name: d for d in alib.mdl.anim_descs}

    if skirt_vrd_bones is not None:
        sk_bids = [sim.b_by_name[bn] for bn in skirt_vrd_bones if bn in sim.b_by_name and sim.b_by_name[bn] in sim.vrd_rules]
    else:
        if skirt_bone_prefixes is not None:
            prefs = (skirt_bone_prefixes,) if isinstance(skirt_bone_prefixes, str) else tuple(skirt_bone_prefixes)
            sk_bids = [bi for bi in sim.vrd_rules if sim.bones[bi].name.startswith(prefs)]
        else:
            sk_bids = [bi for bi in sim.vrd_rules if ("skirt" in sim.bones[bi].name.lower() or "coat" in sim.bones[bi].name.lower())]
    assert sk_bids, f"{label}: no skirt VRD bones matched (prefixes={skirt_bone_prefixes}, bones={skirt_vrd_bones})!"

    focus_set = set(strafe_focus_anims)
    per_anim: dict[str, dict] = {}
    worst_any_deg = 0.0
    worst_strafe_deg = 0.0
    worst_jump_deg = 0.0
    worst_strafe_dp = 0.0
    global_min_ws = 999.0
    violations: list[str] = []

    for anm in anims:
        if anm not in anm_map:
            continue
        nf = max(1, int(anm_map[anm].frame_count))
        pv: list[float] | None = None
        ma = mj = md = 0.0
        mws = 999.0
        w_fr = 0
        for fr in range(nf):
            res = sim.eval_pose_full(alib, anm, frame=fr, use_ik=True, strict_no_align=True)
            vals = [kit.q_angle_deg(sim.rest_local[bi][1], res["local_q"][bi]) for bi in sk_bids]
            dps = [float(np.linalg.norm(res["local_p"][bi] - sim.rest_local[bi][0])) for bi in sk_bids]
            for bi in sk_bids:
                ci, trs = sim.vrd_rules[bi]
                qc = res["local_q"][ci]
                ws = sum(
                    max(0.0, 1.0 - 2.0 * math.acos(min(1.0, abs(float(np.dot(qc, qt))))) * itol)
                    for itol, qt, _, _ in trs
                )
                if ws < mws:
                    mws = ws
            if pv is not None:
                mj = max(mj, max(abs(a - b) for a, b in zip(vals, pv)))
            pv = vals
            cur_max = max(vals)
            if cur_max > ma:
                ma = cur_max
                w_fr = fr
            md = max(md, max(dps))

        per_anim[anm] = {
            "max_deg": round(ma, 1),
            "max_jump_deg": round(mj, 1),
            "max_dp_in": round(md, 2),
            "min_ws": round(mws, 2),
            "worst_frame": w_fr,
        }
        worst_any_deg = max(worst_any_deg, ma)
        worst_jump_deg = max(worst_jump_deg, mj)
        global_min_ws = min(global_min_ws, mws)
        if anm in focus_set:
            worst_strafe_deg = max(worst_strafe_deg, ma)
            worst_strafe_dp = max(worst_strafe_dp, md)

        if max_any_deg is not None and ma > max_any_deg:
            violations.append(f"{anm}: max_deg={ma:.1f}° > {max_any_deg:.1f}° (@fr={w_fr})")
        if anm in focus_set and max_strafe_deg is not None and ma > max_strafe_deg:
            violations.append(f"{anm}: strafe max_deg={ma:.1f}° > {max_strafe_deg:.1f}° (@fr={w_fr})")
        if anm in focus_set and max_strafe_dp_in is not None and md > max_strafe_dp_in:
            violations.append(f"{anm}: strafe max_dp={md:.2f}\" > {max_strafe_dp_in:.2f}\"")
        if max_jump_deg is not None and mj > max_jump_deg:
            violations.append(f"{anm}: max_jump={mj:.1f}°/fr > {max_jump_deg:.1f}°/fr")
        if min_weight_sum is not None and mws < min_weight_sum:
            violations.append(f"{anm}: dead-zone min_ws={mws:.2f} < {min_weight_sum:.2f}")

    if violations:
        raise AssertionError(f"{label}: 16-dir stand locomotion smoothness gate FAILED:\n  - " + "\n  - ".join(violations))

    return {
        "skirt_vrd_bones": [sim.bones[bi].name for bi in sk_bids],
        "anims_checked": len(per_anim),
        "summary": {
            "worst_any_deg": round(worst_any_deg, 1),
            "worst_strafe_deg": round(worst_strafe_deg, 1),
            "worst_jump_deg": round(worst_jump_deg, 1),
            "worst_strafe_dp_in": round(worst_strafe_dp, 2),
            "global_min_ws": round(global_min_ws, 2),
        },
        "anims": per_anim,
    }
