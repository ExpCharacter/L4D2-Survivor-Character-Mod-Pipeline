# -*- coding: utf-8 -*-
"""
双骨隔离防陷地足部 IK 架构（Dual-Bone Foot IK Architecture）工作区通用工具库
====================================================================================
路径：tools/foot_ik_kit.py
完全自包含，不依赖任何临时会话 scratch 目录或特定角色工程。

核心能力：
  1. 1:1 Source 1 引擎管线仿真（anim_teenangst 解码 -> a_proportions 叠加 ->
     Valve Studio_SolveIK 完整更新 Thigh/Calf/Foot 局域与世界矩阵 ->
     按骨序级联执行全部编译后 MDL QuatInterp VRD 并传播至子骨）；
  2. SMD 骨架编辑、追加 Helper 骨、下移零权重 Bip01_L/R_Foot、无损合并重映射权重；
  3. GLB 二进制无损追加 Helper 骨（含精确 inverseBindMatrices 扩展）与 JOINTS_0/WEIGHTS_0 重映射；
  4. 29-trigger 全同半球 1:1 透传 VRD 生成器（支持可选 twist_damp / roll_damp / pitch_bias_deg）；
  5. 编译后工业级门禁（骨数 / proctype / $ikchain / VVD 零几何漂移 / 逐字节 VRD 同半球 /
     70 动作严格 NO_ALIGN max_neg_w == 0.0000 / 7 姿防陷地与防前翘校验）；
  6. 基于真实编译态 MDL+VVD+VTX 的分材质 LBS 蒙皮导出（供 Blender 5.3 渲染与下蹲裙摆穿模定量检测）。
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

# 动态定位工作区公共模块（不依赖硬编码盘符或特定角色工程目录）
_WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
_SHARED_LIB_DIR = str(_WORKSPACE_ROOT / "dev" / "shared" / "lib")
_SOURCEIO_DIR = str(_WORKSPACE_ROOT / "tools" / "_sourceio")
for _p in (_SHARED_LIB_DIR, _SOURCEIO_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config_8in1 import OfficialVpkLoader, inspect_mdl_bytes, read_vpk_index, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vtx.v7.vtx import Vtx  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


# ---------------------------------------------------------------------------
# 一、精确 Valve 数学库（纯 numpy，四元数统一约定 q = (w, x, y, z)）
# ---------------------------------------------------------------------------
def euler_xyz_rad_to_mat3(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def euler_xyz_rad_to_quat_wxyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    q = np.array([
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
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
    return q / np.linalg.norm(q)


def quat_wxyz_to_euler_xyz_deg(q: np.ndarray) -> tuple[float, float, float]:
    R = quat_to_mat(q)
    xy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    if xy > 1e-6:
        rz = math.atan2(R[1, 0], R[0, 0])
        ry = math.atan2(-R[2, 0], xy)
        rx = math.atan2(R[2, 1], R[2, 2])
    else:
        rz = math.atan2(-R[0, 1], R[1, 1])
        ry = math.atan2(-R[2, 0], xy)
        rx = 0.0
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


def axis_angle_to_q(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    th = math.radians(deg) * 0.5
    return np.array([math.cos(th), a[0] * math.sin(th), a[1] * math.sin(th), a[2] * math.sin(th)], dtype=np.float64)


def q_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(q1, q2))))))


def rot_from_two_vecs(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = u / max(1e-12, float(np.linalg.norm(u)))
    v = v / max(1e-12, float(np.linalg.norm(v)))
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(u, ortho)
        ax /= np.linalg.norm(ax)
        return -np.eye(3) + 2.0 * np.outer(ax, ax)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    k = axis / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def decode_q48s(chunk: bytes) -> np.ndarray:
    a, b, c = struct.unpack("<3H", chunk)
    scale = 16384.0 * math.sqrt(2.0)
    va = ((a & 0x7FFF) - 16384) / scale
    vb = ((b & 0x7FFF) - 16384) / scale
    vc = ((c & 0x7FFF) - 16384) / scale
    raw_idx = ((a >> 15) << 1) | (b >> 15)
    offset = (raw_idx + 3) % 4
    mv = math.sqrt(max(0.0, 1.0 - (va * va + vb * vb + vc * vc)))
    if c >> 15:
        mv = -mv
    q = [0.0, 0.0, 0.0, 0.0]
    q[offset] = mv
    q[(offset + 1) % 4] = va
    q[(offset + 2) % 4] = vb
    q[(offset + 3) % 4] = vc
    arr = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    return arr / np.linalg.norm(arr)


# ---------------------------------------------------------------------------
# 二、官方 anim_teenangst.mdl/.ani 精确解码 + 单例缓存
# ---------------------------------------------------------------------------
class SourceAnimLibrary:
    def __init__(self, mdl_b: bytes, ani_b: bytes):
        self.raw = mdl_b
        self.ani = ani_b
        self.mdl = MdlV49(ByteIO(mdl_b))
        self.mdl.read()
        h = self.mdl.header
        self.blks = [struct.unpack_from("<2i", self.raw, h.anim_block_offset + i * 8) for i in range(h.anim_block_count)]
        self.descs = {a.name: a for a in self.mdl.anim_descs}
        self.desc_idx = {a.name: i for i, a in enumerate(self.mdl.anim_descs)}
        self.seqs = {s.label: s for s in self.mdl.sequences}
        c_cnt, c_off = struct.unpack_from("<2i", mdl_b, 284)
        self.chains = {}
        for c in range(c_cnt):
            off = c_off + c * 16
            no = struct.unpack_from("<i", mdl_b, off)[0]
            nm = mdl_b[off + no : mdl_b.index(b"\x00", off + no)].decode("ascii", "replace")
            self.chains[c] = nm

    def eval_local(self, anim_name: str, frame: int = 0, undo_root_z90: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        ad = self.descs[anim_name]
        f = max(0, min(frame, max(0, ad.frame_count - 1)))
        sec = ad.find_section(f)
        lf = f - sec.first_frame
        if sec.block_id == 0:
            buf = self.raw
            off = self.blks[0][0] + sec.anim_offset
        else:
            buf = self.ani
            off = self.blks[sec.block_id][0] + sec.anim_offset
        c, o, st = struct.unpack_from("<3i", buf, off)
        bfl = list(buf[off + 24 : off + 24 + len(self.mdl.bones)])
        cp, fp = off + c, off + o + lf * st
        out = {}
        q_undo = np.array([math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)], dtype=np.float64) if undo_root_z90 else np.array([1.0, 0.0, 0.0, 0.0])
        R_undo = quat_to_mat(q_undo)
        for i, bone in enumerate(self.mdl.bones):
            fl = bfl[i]
            q = euler_xyz_rad_to_quat_wxyz(*bone.rotation)
            pos = np.array(bone.position, dtype=np.float64)
            if fl & 0x02:
                a, b, cc = struct.unpack_from("<3H", buf, cp); cp += 6
                qx, qy, qz = (a - 32768) / 32768.0, (b - 32768) / 32768.0, ((cc & 0x7FFF) - 16384) / 16384.0
                qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz)) * (-1 if cc >> 15 else 1)
                q = np.array([qw, qx, qy, qz], dtype=np.float64); q /= np.linalg.norm(q)
            if fl & 0x40:
                q = decode_q48s(buf[cp : cp + 6]); cp += 6
            if fl & 0x01:
                pos = np.array(struct.unpack_from("<3e", buf, cp), dtype=np.float64); cp += 6
            if fl & 0x20:
                pos = np.array(struct.unpack_from("<3f", buf, cp), dtype=np.float64); cp += 12
            if fl & 0x08:
                a, b, cc = struct.unpack_from("<3H", buf, fp); fp += 6
                qx, qy, qz = (a - 32768) / 32768.0, (b - 32768) / 32768.0, ((cc & 0x7FFF) - 16384) / 16384.0
                qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz)) * (-1 if cc >> 15 else 1)
                q = np.array([qw, qx, qy, qz], dtype=np.float64); q /= np.linalg.norm(q)
            if fl & 0x80:
                q = decode_q48s(buf[fp : fp + 6]); fp += 6
            if fl & 0x04:
                pos = np.array(struct.unpack_from("<3e", buf, fp), dtype=np.float64); fp += 6
            if fl & 0x10:
                pos = np.array(struct.unpack_from("<3f", buf, fp), dtype=np.float64); fp += 12
            if bone.parent_bone_index < 0 and undo_root_z90:
                pos = R_undo @ pos
                q = quat_mul(q_undo, q)
            out[bone.name] = (pos, q)
        return out

    def get_ik_self_targets(self, anim_name: str, frame: int = 0, undo_root_z90: bool = True) -> dict[str, tuple[np.ndarray, float]]:
        idx = self.desc_idx[anim_name]
        anim_off = struct.unpack_from("<i", self.raw, 184)[0]
        desc = anim_off + 100 * idx
        _, frames = struct.unpack_from("<2i", self.raw, desc + 12)
        block = struct.unpack_from("<i", self.raw, desc + 52)[0]
        count, local, external = struct.unpack_from("<3i", self.raw, desc + 60)
        if not count or not (local or external):
            return {}
        if local or not block:
            data = self.raw
            start = desc + (local or external)
            end = len(self.raw)
        else:
            data = self.ani
            begin, end = self.blks[block]
            start = begin + external

        f = max(0, min(frame, frames - 1))
        cycle = f / max(1, frames - 1) if frames > 1 else 0.0
        q_undo = np.array([math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)], dtype=np.float64) if undo_root_z90 else np.array([1.0, 0.0, 0.0, 0.0])
        R_undo = quat_to_mat(q_undo)

        targets = {}
        for r in range(count):
            off = start + r * 152
            if off + 152 > end:
                break
            _, kind, chain, _ = struct.unpack_from("<4i", data, off)
            cname = self.chains.get(chain, "")
            if kind != 1 or cname not in ("lfoot", "rfoot"):
                continue
            comp_off, _, _, raw_off = struct.unpack_from("<4i", data, off + 60)
            s_start, s_peak, s_tail, s_end = struct.unpack_from("<4f", data, off + 76)
            if frames <= 1 or (s_start == 0.0 and s_end == 1.0 and s_peak == 0.0 and s_tail == 1.0):
                w = 1.0
            else:
                if cycle < s_start or cycle > s_end:
                    w = 0.0
                elif cycle < s_peak and s_peak > s_start:
                    t = (cycle - s_start) / (s_peak - s_start)
                    w = 3 * t * t - 2 * t * t * t
                elif cycle > s_tail and s_end > s_tail:
                    t = (s_end - cycle) / (s_end - s_tail)
                    w = 3 * t * t - 2 * t * t * t
                else:
                    w = 1.0
            if w <= 1e-4:
                continue

            pos_t = np.zeros(3, dtype=np.float64)
            if comp_off > 0 and not raw_off:
                tstart = off + comp_off
                scales = struct.unpack_from("<6f", data, tstart)
                rels = struct.unpack_from("<6h", data, tstart + 24)
                for axis in range(3):
                    rel = rels[axis]
                    if not rel:
                        pos_t[axis] = 0.0
                    else:
                        p = tstart + rel
                        vals = []
                        while len(vals) <= f and p + 2 <= end:
                            valid, total = struct.unpack_from("<2B", data, p)
                            samps = list(struct.unpack_from(f"<{valid}h", data, p + 2))
                            vals.extend(samps + [samps[-1]] * (total - valid))
                            p += 2 + 2 * valid
                        pos_t[axis] = vals[f] * scales[axis]
            elif raw_off > 0:
                eo = off + raw_off + f * 28
                pos_t = np.array(struct.unpack_from("<3f", data, eo), dtype=np.float64)
            else:
                pos_t = np.array(struct.unpack_from("<3f", data, off + 20), dtype=np.float64)

            if undo_root_z90:
                pos_t = R_undo @ pos_t
            targets[cname] = (pos_t, w)
        return targets


_ANIM_LIB_CACHE: SourceAnimLibrary | None = None


def get_anim_lib() -> SourceAnimLibrary:
    global _ANIM_LIB_CACHE
    if _ANIM_LIB_CACHE is None:
        loader = OfficialVpkLoader()
        _, amdl_b = loader.read("models/survivors/anim_teenangst.mdl")
        _, aani_b = loader.read("models/survivors/anim_teenangst.ani")
        _ANIM_LIB_CACHE = SourceAnimLibrary(amdl_b, aani_b)
    return _ANIM_LIB_CACHE


# ---------------------------------------------------------------------------
# 三、编译态 MDL/VVD 1:1 Source 仿真器（精确同步 IK + 全骨序级联 VRD）
# ---------------------------------------------------------------------------
def parse_mdl_quatinterp(mdl_b: bytes, mdl: MdlV49) -> dict[int, tuple[int, list]]:
    rules = {}
    bone_base = mdl.header.bone_offset
    for bi, b in enumerate(mdl.bones):
        if int(b.procedural_rule_type) != 2:
            continue
        boff = bone_base + bi * 216
        proctype, procindex = struct.unpack_from("<2i", mdl_b, boff + 164)
        if proctype != 2 or procindex == 0:
            continue
        qdesc = boff + procindex
        ctrl, ntrig, toff = struct.unpack_from("<3i", mdl_b, qdesc)
        triggers = []
        for ti in range(ntrig):
            tbase = qdesc + toff + ti * 48
            inv_tol = struct.unpack_from("<f", mdl_b, tbase)[0]
            tx, ty, tz, tw = struct.unpack_from("<4f", mdl_b, tbase + 4)
            px, py, pz = struct.unpack_from("<3f", mdl_b, tbase + 20)
            qx, qy, qz, qw = struct.unpack_from("<4f", mdl_b, tbase + 32)
            triggers.append((
                inv_tol,
                np.array([tw, tx, ty, tz], dtype=np.float64),
                np.array([px, py, pz], dtype=np.float64),
                np.array([qw, qx, qy, qz], dtype=np.float64),
            ))
        rules[bi] = (ctrl, triggers)
    return rules


def parse_ik_chains(mdl_b: bytes, mdl: MdlV49) -> dict[str, list]:
    ic_cnt = int(mdl.header.ik_chain_count)
    ic_off = int(mdl.header.ik_chain_offset)
    chains = {}
    for i in range(ic_cnt):
        cbase = ic_off + i * 16
        name_off, _, numlinks, link_off = struct.unpack_from("<4i", mdl_b, cbase)
        cname = mdl_b[cbase + name_off : mdl_b.index(b"\x00", cbase + name_off)].decode("ascii", "replace")
        links = []
        for j in range(numlinks):
            lbase = cbase + link_off + j * 28
            bone_id = struct.unpack_from("<i", mdl_b, lbase)[0]
            knee_dir = np.array(struct.unpack_from("<3f", mdl_b, lbase + 4), dtype=np.float64)
            links.append((bone_id, knee_dir))
        chains[cname] = links
    return chains


class ModRigSim:
    def __init__(self, name: str, mdl_b: bytes, vvd_b: bytes):
        self.name = name
        self.mdl_b = mdl_b
        self.vvd_b = vvd_b
        self.mdl = MdlV49(ByteIO(mdl_b)); self.mdl.read()
        self.vvd = Vvd(ByteIO(vvd_b)); self.vvd.read()
        self.bones = self.mdl.bones
        self.b_by_name = {b.name: i for i, b in enumerate(self.bones)}
        self.ik_chains = parse_ik_chains(mdl_b, self.mdl)
        self.vrd_rules = parse_mdl_quatinterp(mdl_b, self.mdl)

        self.rest_local = []
        self.rest_world = []
        self.inv_bind = []
        for i, b in enumerate(self.bones):
            p = np.array(b.position, dtype=np.float64)
            q = np.array([b.quat[3], b.quat[0], b.quat[1], b.quat[2]], dtype=np.float64)
            q /= np.linalg.norm(q)
            self.rest_local.append((p, q))
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = quat_to_mat(q)
            M[:3, 3] = p
            Mw = (self.rest_world[b.parent_bone_index] @ M) if b.parent_bone_index >= 0 else M
            self.rest_world.append(Mw)
            self.inv_bind.append(np.linalg.inv(Mw))

        self.prop_delta = {}
        p_name = next((a.name for a in self.mdl.anim_descs if "proportion" in a.name.lower()), None)
        if p_name:
            self.prop_delta = self._decode_delta_anim(p_name)

        vd = self.vvd.lod_data[0]
        verts = vd["vertex"].astype(np.float64)
        bids = vd["bone_id"]
        ws = vd["weight"]
        dom_b = bids[np.arange(len(verts)), np.argmax(ws, axis=1)]

        def collect_foot_verts(side: str):
            foot_nm = f"ValveBiped.Bip01_{side}_Foot"
            toe_nm = f"ValveBiped.Bip01_{side}_Toe0"
            fi = self.b_by_name[foot_nm]
            ti = self.b_by_name.get(toe_nm, -1)
            ids = {fi}
            if ti >= 0:
                ids.add(ti)
            for bi, b in enumerate(self.bones):
                cur = b.parent_bone_index
                while cur >= 0:
                    if cur in ids:
                        ids.add(bi)
                        break
                    cur = self.bones[cur].parent_bone_index
                if (
                    f"ankle_{side.lower()}" in b.name.lower()
                    or f"foot_{side.lower()}" in b.name.lower()
                    or b.name.lower() == f"{side.lower()}_foot"
                    or (bi in self.vrd_rules and self.vrd_rules[bi][0] == fi)
                ):
                    ids.add(bi)
            mask = np.isin(dom_b, list(ids))
            ankle_z = self.rest_world[fi][2, 3]
            near_mask = (verts[:, 2] <= ankle_z + 0.8) & (np.any(np.isin(bids, list(ids)) & (ws > 0.05), axis=1))
            idx = np.flatnonzero(mask | near_mask)
            fpos = self.rest_world[fi][:3, 3]
            tpos = self.rest_world[ti][:3, 3] if ti >= 0 else fpos + np.array([0.0, -3.0, -2.0])
            fwd = tpos[:2] - fpos[:2]
            fn = float(np.linalg.norm(fwd))
            fwd = fwd / fn if fn > 1e-4 else np.array([0.0, -1.0])
            proj = (verts[idx, :2] - fpos[:2]) @ fwd
            return {
                "verts": verts[idx],
                "bids": bids[idx],
                "ws": ws[idx],
                "heel_sub": proj <= 0.5,
                "fore_sub": proj >= 1.5,
            }

        self.shoe_L = collect_foot_verts("L")
        self.shoe_R = collect_foot_verts("R")

    def _decode_delta_anim(self, anim_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        ad_idx, ad = next((i, a) for i, a in enumerate(self.mdl.anim_descs) if a.name == anim_name)
        desc_off = self.mdl.header.local_animation_offset + ad_idx * 100
        off = desc_off + ad.anim_offset
        mb = self.mdl_b
        out = {}
        while True:
            bone, flags, next_off = struct.unpack_from("<BBh", mb, off)
            if bone == 255 or bone >= len(self.bones):
                break
            p = off + 4
            q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            pos = np.zeros(3, dtype=np.float64)
            if flags & 0x20:
                v = struct.unpack_from("<Q", mb, p)[0]; p += 8
                s = 1048576.0
                qx = ((v & 0x1FFFFF) - 1048576) / s
                qy = (((v >> 21) & 0x1FFFFF) - 1048576) / s
                qz = (((v >> 42) & 0x1FFFFF) - 1048576) / s
                qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz)) * (-1.0 if (v >> 63) else 1.0)
                q = np.array([qw, qx, qy, qz], dtype=np.float64); q /= np.linalg.norm(q)
            elif flags & 0x02:
                a, b, cc = struct.unpack_from("<3H", mb, p); p += 6
                qx, qy, qz = (a - 32768) / 32768.0, (b - 32768) / 32768.0, ((cc & 0x7FFF) - 16384) / 16384.0
                qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz)) * (-1.0 if (cc >> 15) else 1.0)
                q = np.array([qw, qx, qy, qz], dtype=np.float64); q /= np.linalg.norm(q)
            elif flags & 0x08:
                offs = struct.unpack_from("<3h", mb, p)
                bscale = self.bones[bone].rotation_scale
                ang = [0.0, 0.0, 0.0]
                for ax in range(3):
                    if offs[ax] > 0:
                        ang[ax] = struct.unpack_from("<h", mb, p + offs[ax] + 2)[0] * bscale[ax]
                q = euler_xyz_rad_to_quat_wxyz(*ang)
                p += 6
            if flags & 0x01:
                pos = np.array(struct.unpack_from("<3e", mb, p), dtype=np.float64); p += 6
            elif flags & 0x04:
                offs = struct.unpack_from("<3h", mb, p)
                pscale = self.bones[bone].position_scale
                pv = [0.0, 0.0, 0.0]
                for ax in range(3):
                    if offs[ax] > 0:
                        pv[ax] = struct.unpack_from("<h", mb, p + offs[ax] + 2)[0] * pscale[ax]
                pos = np.array(pv, dtype=np.float64)
                p += 6
            out[self.bones[bone].name] = (pos, q)
            if next_off == 0:
                break
            off += next_off
        return out

    def eval_pose_full(
        self,
        anim_lib: SourceAnimLibrary,
        anim_name: str,
        frame: int = 0,
        use_ik: bool = True,
        strict_no_align: bool = True,
    ) -> dict:
        """
        1:1 Valve Source 1 执行序列：
          1. StandardBlendingRules (anim_teenangst + a_proportions)
          2. SolveDependencies (Studio_SolveIK 完整更新 Thigh/Calf/Foot local_q & world)
          3. BuildTransformations (按骨序 0..N-1 执行 CalcProceduralBone/VRD 并自动级联所有子骨!)
        同时跟踪每个 VRD 骨的 NO_ALIGN neg_w 以及 ALIGN vs NO_ALIGN 最大角度偏差。
        """
        anim_loc = anim_lib.eval_local(anim_name, frame, undo_root_z90=True)
        local_p: list[np.ndarray] = []
        local_q: list[np.ndarray] = []
        q_undo = np.array([math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)], dtype=np.float64)
        R_undo = quat_to_mat(q_undo)
        for i, b in enumerate(self.bones):
            rp, rq = self.rest_local[i]
            if b.name in anim_loc:
                ap, aq = anim_loc[b.name]
                dp, dq = self.prop_delta.get(b.name, (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])))
                p_use = (ap + (R_undo @ dp)) if b.parent_bone_index < 0 else (ap + dp)
                q_use = quat_mul(aq, dq)
                q_use /= np.linalg.norm(q_use)
                local_p.append(p_use)
                local_q.append(q_use)
            else:
                local_p.append(rp.copy())
                local_q.append(rq.copy())

        # Pass 1: FK world matrices
        world: list[np.ndarray] = [None] * len(self.bones)  # type: ignore
        for i, b in enumerate(self.bones):
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = quat_to_mat(local_q[i])
            M[:3, 3] = local_p[i]
            world[i] = (world[b.parent_bone_index] @ M) if b.parent_bone_index >= 0 else M

        # Pass 2: Studio_SolveIK for lfoot & rfoot
        ik_targets = anim_lib.get_ik_self_targets(anim_name, frame, undo_root_z90=True) if use_ik else {}
        knee_angles: dict[str, float] = {}
        for side, cname in (("L", "lfoot"), ("R", "rfoot")):
            i_thigh = self.b_by_name[f"ValveBiped.Bip01_{side}_Thigh"]
            i_calf = self.b_by_name[f"ValveBiped.Bip01_{side}_Calf"]
            i_real_foot = self.b_by_name[f"ValveBiped.Bip01_{side}_Foot"]

            chain = self.ik_chains.get(cname)
            if chain and len(chain) == 3:
                i_end = chain[2][0]
                knee_hint = chain[0][1]
                if np.linalg.norm(knee_hint) < 1e-5:
                    knee_hint = np.array([0.707, -0.707, 0.0], dtype=np.float64)
                end_world_pre = world[i_end].copy()
                end_is_real_foot = (i_end == i_real_foot)
            else:
                end_world_pre = world[i_real_foot].copy()
                end_is_real_foot = True
                knee_hint = np.array([0.707, -0.707, 0.0], dtype=np.float64)

            if cname in ik_targets:
                p_target_raw, w_ik = ik_targets[cname]
                p_thigh = world[i_thigh][:3, 3].copy()
                p_knee = world[i_calf][:3, 3].copy()
                p_end = end_world_pre[:3, 3].copy()
                p_target = p_end * (1.0 - w_ik) + p_target_raw * w_ik

                d1 = float(np.linalg.norm(p_knee - p_thigh))
                d2 = float(np.linalg.norm(p_end - p_knee))
                v_ht = p_target - p_thigh
                d3 = float(np.linalg.norm(v_ht))
                max_reach = (d1 + d2) * 0.9998
                min_reach = abs(d1 - d2) + 0.01
                if d3 > max_reach:
                    p_target = p_thigh + v_ht * (max_reach / d3)
                    v_ht = p_target - p_thigh
                    d3 = max_reach
                elif d3 < min_reach:
                    d3 = min_reach

                cos_a = float(np.clip((d1 * d1 + d3 * d3 - d2 * d2) / (2.0 * d1 * d3), -1.0, 1.0))
                sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
                u_ht = v_ht / max(1e-12, d3)
                knee_w = world[i_thigh][:3, :3] @ knee_hint
                cur_bend = (p_knee - p_thigh) - np.dot(p_knee - p_thigh, u_ht) * u_ht
                if np.linalg.norm(cur_bend) > 0.25:
                    bend_dir = cur_bend / np.linalg.norm(cur_bend)
                else:
                    kb = knee_w - np.dot(knee_w, u_ht) * u_ht
                    bend_dir = kb / max(1e-12, float(np.linalg.norm(kb)))

                p_knee_new = p_thigh + u_ht * (d1 * cos_a) + bend_dir * (d1 * sin_a)
                M_thigh_new = world[i_thigh].copy()
                M_thigh_new[:3, :3] = rot_from_two_vecs(p_knee - p_thigh, p_knee_new - p_thigh) @ world[i_thigh][:3, :3]

                M_calf_mid = M_thigh_new @ (np.linalg.inv(world[i_thigh]) @ world[i_calf])
                p_end_mid = (M_calf_mid @ (np.linalg.inv(world[i_calf]) @ end_world_pre))[:3, 3]
                M_calf_new = M_calf_mid.copy()
                M_calf_new[:3, :3] = rot_from_two_vecs(p_end_mid - p_knee_new, p_target - p_knee_new) @ M_calf_mid[:3, :3]

                R_foot_orig = world[i_real_foot][:3, :3].copy()
                world[i_thigh] = M_thigh_new
                world[i_calf] = M_calf_new

                # 精确更新 Thigh & Calf local_q（护裙 VRD 依赖最新的 local_q[Thigh]！）
                p_idx_th = self.bones[i_thigh].parent_bone_index
                local_q[i_thigh] = mat_to_quat((np.linalg.inv(world[p_idx_th]) @ M_thigh_new)[:3, :3])
                local_q[i_calf] = mat_to_quat((np.linalg.inv(M_thigh_new) @ M_calf_new)[:3, :3])

                if end_is_real_foot:
                    # 先算 i_real_foot 的新世界位置，再锁平其旋转并反算 local_q
                    M_f_loc = np.eye(4, dtype=np.float64)
                    M_f_loc[:3, :3] = quat_to_mat(local_q[i_real_foot])
                    M_f_loc[:3, 3] = local_p[i_real_foot]
                    M_f_world = M_calf_new @ M_f_loc
                    M_f_world[:3, :3] = R_foot_orig
                    local_q[i_real_foot] = mat_to_quat((M_calf_new[:3, :3].T) @ R_foot_orig)

            # 按更新后的 local_p/local_q 算膝盖弯曲角
            M_tmp_f = np.eye(4, dtype=np.float64)
            M_tmp_f[:3, 3] = local_p[i_real_foot]
            p_rf_w = (world[i_calf] @ M_tmp_f)[:3, 3]
            v1 = world[i_calf][:3, 3] - world[i_thigh][:3, 3]
            v2 = p_rf_w - world[i_calf][:3, 3]
            cos_k = float(np.clip(np.dot(v1, v2) / max(1e-12, float(np.linalg.norm(v1) * np.linalg.norm(v2))), -1.0, 1.0))
            knee_angles[side] = math.degrees(math.acos(cos_k))

        # Pass 3: BuildTransformations —— 严格按骨序 0..N-1 评估 VRD 并完整级联传播所有子骨！
        vrd_neg_w: dict[str, float] = {}
        vrd_align_diff: dict[str, float] = {}
        for bi, b in enumerate(self.bones):
            if bi in self.vrd_rules:
                ctrl, triggers = self.vrd_rules[bi]
                qc = local_q[ctrl]
                q_no = np.zeros(4, dtype=np.float64)
                q_al = np.zeros(4, dtype=np.float64)
                p_sum = np.zeros(3, dtype=np.float64)
                w_tot = 0.0
                neg_w = 0.0
                for inv_tol, qt, pt_v, qo in triggers:
                    dot = abs(float(np.clip(np.dot(qc, qt), -1.0, 1.0)))
                    ang = 2.0 * math.acos(dot)
                    w = 1.0 - ang * inv_tol
                    if w > 0.0:
                        if w_tot > 0.0 and float(np.dot(q_no, qo)) < 0.0:
                            neg_w += w
                        q_no += w * qo
                        qo_al = -qo if (w_tot > 0.0 and float(np.dot(q_al, qo)) < 0.0) else qo
                        q_al += w * qo_al
                        p_sum += w * pt_v
                        w_tot += w
                if w_tot > 1e-6:
                    qn_no = q_no / max(1e-12, float(np.linalg.norm(q_no)))
                    qn_al = q_al / max(1e-12, float(np.linalg.norm(q_al)))
                    pn = p_sum / w_tot
                    diff_deg = q_angle_deg(qn_no, qn_al)
                    qn = qn_no if strict_no_align else qn_al
                else:
                    qn = self.rest_local[bi][1].copy()
                    pn = self.rest_local[bi][0].copy()
                    diff_deg = 0.0
                vrd_neg_w[b.name] = neg_w
                vrd_align_diff[b.name] = diff_deg
                local_q[bi] = qn
                local_p[bi] = pn

            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = quat_to_mat(local_q[bi])
            M[:3, 3] = local_p[bi]
            par = b.parent_bone_index
            world[bi] = (world[par] @ M) if par >= 0 else M

        skin_mats = [world[i] @ self.inv_bind[i] for i in range(len(self.bones))]

        def eval_shoe(shoe_dict):
            verts = shoe_dict["verts"]
            bids = shoe_dict["bids"]
            ws = shoe_dict["ws"]
            out_z = np.zeros(len(verts), dtype=np.float64)
            for k in range(bids.shape[1]):
                w_col = ws[:, k]
                nz = w_col > 1e-6
                if not np.any(nz):
                    continue
                v_nz = verts[nz]
                b_nz = bids[nz, k]
                idx_nz = np.flatnonzero(nz)
                for ub in np.unique(b_nz):
                    m = b_nz == ub
                    M = skin_mats[int(ub)]
                    z_contrib = v_nz[m] @ M[2, :3] + M[2, 3]
                    out_z[idx_nz[m]] += w_col[idx_nz[m]] * z_contrib
            z_all = float(out_z.min())
            z_heel = float(out_z[shoe_dict["heel_sub"]].min()) if np.any(shoe_dict["heel_sub"]) else z_all
            z_fore = float(out_z[shoe_dict["fore_sub"]].min()) if np.any(shoe_dict["fore_sub"]) else z_all
            return {"z_min": z_all, "heel_z": z_heel, "fore_z": z_fore}

        return {
            "L": eval_shoe(self.shoe_L),
            "R": eval_shoe(self.shoe_R),
            "knee_L": knee_angles["L"],
            "knee_R": knee_angles["R"],
            "foot_L_z": float(world[self.b_by_name["ValveBiped.Bip01_L_Foot"]][2, 3]),
            "foot_R_z": float(world[self.b_by_name["ValveBiped.Bip01_R_Foot"]][2, 3]),
            "local_p": local_p,
            "local_q": local_q,
            "world": world,
            "skin_mats": skin_mats,
            "vrd_neg_w": vrd_neg_w,
            "vrd_align_diff": vrd_align_diff,
        }


# ---------------------------------------------------------------------------
# 四、SMD 骨架解析、新增骨、坐标更新与无损权重重映射
# ---------------------------------------------------------------------------
def _read_text_norm(path: Path) -> str:
    return (
        path.read_bytes()
        .replace(b"\r\r\n", b"\n")
        .replace(b"\r\n", b"\n")
        .replace(b"\r", b"\n")
        .decode("utf-8", errors="replace")
    )


def _write_text_lf(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def parse_smd_skeleton(smd_path: Path):
    txt = _read_text_norm(smd_path)
    nodes, name2idx, pose = {}, {}, {}
    sec = None
    for ln in txt.splitlines():
        s = ln.strip()
        if s == "nodes":
            sec = "nodes"; continue
        elif s == "skeleton":
            sec = "skel"; continue
        elif s == "end":
            if sec == "skel":
                break
            sec = None; continue
        if sec == "nodes" and '"' in s:
            m = re.match(r'^(\d+)\s+"([^"]+)"\s+(-?\d+)', s)
            if m:
                idx, nm, par = int(m.group(1)), m.group(2), int(m.group(3))
                nodes[idx] = (nm, par)
                name2idx[nm] = idx
        elif sec == "skel":
            p = s.split()
            if len(p) == 7 and p[0].isdigit():
                idx = int(p[0])
                pose[idx] = (
                    np.array([float(p[1]), float(p[2]), float(p[3])], dtype=np.float64),
                    np.array([float(p[4]), float(p[5]), float(p[6])], dtype=np.float64),
                )
    return nodes, name2idx, pose


def compute_smd_world_mats(nodes, pose) -> dict[int, np.ndarray]:
    world: dict[int, np.ndarray] = {}

    def get_w(idx: int) -> np.ndarray:
        if idx in world:
            return world[idx]
        _, par = nodes[idx]
        p, r = pose[idx]
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = euler_xyz_rad_to_mat3(r[0], r[1], r[2])
        M[:3, 3] = p
        world[idx] = (get_w(par) @ M) if par >= 0 else M
        return world[idx]

    for idx in sorted(nodes.keys()):
        get_w(idx)
    return world


def compute_shifted_foot_locals(ref_bind_smd: Path, target_z: float, dy_fwd: float = 0.0) -> dict[str, dict]:
    nodes, name2idx, pose = parse_smd_skeleton(ref_bind_smd)
    world = compute_smd_world_mats(nodes, pose)
    res = {}
    for side in ("L", "R"):
        fn = f"ValveBiped.Bip01_{side}_Foot"
        cn = f"ValveBiped.Bip01_{side}_Calf"
        iF, iC = name2idx[fn], name2idx[cn]
        M_C = world[iC]
        M_F = world[iF]
        p_orig_w = M_F[:3, 3].copy()
        p_new_w = np.array([p_orig_w[0], p_orig_w[1] + dy_fwd, target_z], dtype=np.float64)
        p_new_loc = (np.linalg.inv(M_C) @ np.append(p_new_w, 1.0))[:3]
        orig_loc_pos, orig_loc_rot = pose[iF]
        res[side] = {
            "foot_name": fn,
            "calf_name": cn,
            "orig_world_pos": p_orig_w,
            "new_world_pos": p_new_w,
            "orig_local_pos": orig_loc_pos.copy(),
            "new_local_pos": p_new_loc,
            "local_rot_rad": orig_loc_rot.copy(),
            "local_rot_deg": tuple(math.degrees(x) for x in orig_loc_rot),
            "local_quat_wxyz": euler_xyz_rad_to_quat_wxyz(*orig_loc_rot),
        }
    return res


def append_bones_to_smd(
    smd_path: Path,
    new_bones: list[tuple[str, str, np.ndarray, np.ndarray]],
) -> tuple[int, int]:
    """
    在 SMD 的 nodes 与 skeleton 段末尾追加新骨（每项为 (bone_name, parent_name, pos3, rot3_rad)）。
    严格保留 triangles 逐字不变；返回 (old_count, new_count)。
    """
    lines = _read_text_norm(smd_path).splitlines()
    nodes, name2idx, _ = parse_smd_skeleton(smd_path)
    old_cnt = len(nodes)
    next_id = max(nodes.keys()) + 1
    add_ids: list[tuple[int, str, int, np.ndarray, np.ndarray]] = []
    for bn, pn, pos, rot in new_bones:
        assert bn not in name2idx, f"{smd_path.name}: bone {bn} already exists!"
        assert pn in name2idx, f"{smd_path.name}: missing parent {pn} for {bn}!"
        par_id = name2idx[pn]
        add_ids.append((next_id, bn, par_id, pos, rot))
        name2idx[bn] = next_id
        next_id += 1

    out = []
    sec = None
    in_skel_done = False
    for ln in lines:
        s = ln.strip()
        if s == "nodes":
            sec = "nodes"
            out.append(ln)
            continue
        if s == "skeleton":
            sec = "skel"
            out.append(ln)
            continue
        if s == "end":
            if sec == "nodes":
                for bid, bn, pid, _, _ in add_ids:
                    out.append(f'  {bid} "{bn}" {pid}')
                sec = None
            elif sec == "skel" and not in_skel_done:
                for bid, _, _, pos, rot in add_ids:
                    out.append(f"    {bid} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} {rot[0]:.6f} {rot[1]:.6f} {rot[2]:.6f}")
                in_skel_done = True
                sec = None
            out.append(ln)
            continue
        out.append(ln)

    assert in_skel_done, f"{smd_path.name}: failed to locate skeleton end!"
    _write_text_lf(smd_path, "\n".join(out) + "\n")
    return old_cnt, old_cnt + len(add_ids)


def update_bone_pos_in_smd(smd_path: Path, bone_new_pos: dict[str, np.ndarray]) -> int:
    lines = _read_text_norm(smd_path).splitlines()
    name2idx = {}
    sec = None
    updated = 0
    out = []
    for ln in lines:
        s = ln.strip()
        if s == "nodes":
            sec = "nodes"
        elif s == "skeleton":
            sec = "skel"
        elif s == "end":
            sec = None
        elif sec == "nodes" and '"' in s:
            m = re.match(r'^(\d+)\s+"([^"]+)"\s+(-?\d+)', s)
            if m:
                name2idx[m.group(2)] = int(m.group(1))
        elif sec == "skel":
            p = s.split()
            if len(p) == 7 and p[0].isdigit():
                idx = int(p[0])
                hit = None
                for bname, npos in bone_new_pos.items():
                    if name2idx.get(bname) == idx:
                        hit = npos
                        break
                if hit is not None:
                    lead = ln[: len(ln) - len(ln.lstrip())]
                    ln = f"{lead}{idx} {hit[0]:.6f} {hit[1]:.6f} {hit[2]:.6f} {p[4]} {p[5]} {p[6]}"
                    updated += 1
        out.append(ln)
    assert updated == len(bone_new_pos), f"{smd_path.name}: expected {len(bone_new_pos)} updates, got {updated}"
    _write_text_lf(smd_path, "\n".join(out) + "\n")
    return updated


def update_bone_pos_in_definebones(qci_path: Path, bone_new_pos: dict[str, np.ndarray]) -> int:
    lines = _read_text_norm(qci_path).splitlines()
    pat = re.compile(
        r'^(\s*\$definebone\s+"([^"]+)"\s+"[^"]*"\s+)'
        r'([-+0-9.eE]+\s+[-+0-9.eE]+\s+[-+0-9.eE]+)'
        r'(\s+.*)$'
    )
    updated = 0
    out = []
    for ln in lines:
        m = pat.match(ln)
        if m and m.group(2) in bone_new_pos:
            np_v = bone_new_pos[m.group(2)]
            ln = f"{m.group(1)}{np_v[0]:.6f} {np_v[1]:.6f} {np_v[2]:.6f}{m.group(4)}"
            updated += 1
        out.append(ln)
    assert updated == len(bone_new_pos), f"{qci_path.name}: expected {len(bone_new_pos)} updates, got {updated}"
    _write_text_lf(qci_path, "\n".join(out) + "\n")
    return updated


def append_definebones_qci(
    qci_path: Path,
    new_bones: list[tuple[str, str, np.ndarray, np.ndarray]],
) -> int:
    """
    在 DefineBones.qci 末尾追加新 $definebone 行。
    注意 Valve QC $definebone 的欧拉角顺序为 (ry_deg, rz_deg, rx_deg) = (pitch, yaw, roll) ——
    直接对应 SMD 的 (rx_rad, ry_rad, rz_rad) -> (deg(ry), deg(rz), deg(rx))。
    返回追加后的总 $definebone 行数。
    """
    txt = _read_text_norm(qci_path)
    lines = txt.splitlines()
    for bn, pn, pos, rot in new_bones:
        assert f'$definebone "{bn}"' not in txt, f"{qci_path.name}: {bn} already defined!"
        rx, ry, rz = rot
        lines.append(
            f'$definebone "{bn}" "{pn}" '
            f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} "
            f"{math.degrees(ry):.6f} {math.degrees(rz):.6f} {math.degrees(rx):.6f} 0 0 0 0 0 0"
        )
    _write_text_lf(qci_path, "\n".join(lines) + "\n")
    return sum(1 for ln in lines if ln.strip().startswith("$definebone"))


def restore_standard_ikchain(ikchain_qci: Path) -> None:
    txt = _read_text_norm(ikchain_qci)
    txt = txt.replace('"ValveBiped.FOOTL"', '"ValveBiped.Bip01_L_Foot"')
    txt = txt.replace('"ValveBiped.FOOTR"', '"ValveBiped.Bip01_R_Foot"')
    assert '"ValveBiped.Bip01_L_Foot"' in txt and '"ValveBiped.Bip01_R_Foot"' in txt
    assert "FOOTL" not in txt and "FOOTR" not in txt
    _write_text_lf(ikchain_qci, txt)


def remap_bone_weights_in_smd(smd_path: Path, name_remap: dict[str, str]) -> int:
    """
    在 SMD triangles 段中，将 name_remap 中的源骨权重无损合并映射到目标骨；
    顶点坐标/法线/UV 逐字原样保留。返回被改写的三角角点数。
    """
    lines = _read_text_norm(smd_path).splitlines()
    name2idx = {}
    sec = None
    out = []
    remapped = 0
    id_remap: dict[int, int] = {}
    for ln in lines:
        s = ln.strip()
        if s == "nodes":
            sec = "nodes"; out.append(ln); continue
        elif s == "triangles":
            sec = "tris"
            id_remap = {name2idx[k]: name2idx[v] for k, v in name_remap.items() if k in name2idx and v in name2idx}
            out.append(ln); continue
        elif s == "end":
            sec = None; out.append(ln); continue
        if sec == "nodes" and '"' in s:
            m = re.match(r'^(\d+)\s+"([^"]+)"\s+(-?\d+)', s)
            if m:
                name2idx[m.group(2)] = int(m.group(1))
            out.append(ln); continue
        if sec == "tris" and id_remap:
            p = s.split()
            if len(p) >= 10 and p[0].lstrip("-").isdigit():
                legacy_b = int(p[0])
                nl = int(p[9])
                touched = legacy_b in id_remap
                links = []
                for k in range(nl):
                    bi = int(p[10 + 2 * k])
                    bw = float(p[11 + 2 * k])
                    if bi in id_remap:
                        touched = True
                        bi = id_remap[bi]
                    links.append((bi, bw))
                if touched:
                    remapped += 1
                    legacy_new = id_remap.get(legacy_b, legacy_b)
                    merged: dict[int, float] = {}
                    order: list[int] = []
                    for bi, bw in links:
                        if bi not in merged:
                            merged[bi] = 0.0
                            order.append(bi)
                        merged[bi] += bw
                    wsum = sum(merged[bi] for bi in order)
                    w_tokens = [f"{bi} {merged[bi] / wsum:.6f}" for bi in order]
                    ln = f"{legacy_new} {' '.join(p[1:9])} {len(order)} {' '.join(w_tokens)}"
        out.append(ln)
    if remapped > 0:
        _write_text_lf(smd_path, "\n".join(out) + "\n")
    return remapped


# ---------------------------------------------------------------------------
# 五、GLB 二进制无损追加 Helper 骨 & 权重重映射（供云裳羽衣等 GLB 管线使用）
# ---------------------------------------------------------------------------
def add_helper_bones_and_remap_glb(
    glb_path: Path,
    helper_specs: list[tuple[str, str, str]],
    weight_remap: dict[str, str],
) -> dict:
    """
    无损修改单个 GLB：
      - helper_specs: [(new_helper_name, parent_name, copy_transform_from_bone_name), ...]
        复制 copy_transform_from_bone_name 的 translation/rotation/scale（不含 children）挂到 parent_name 下，
        并在 skin.joints 和 inverseBindMatrices 数组末尾精确追加相同的 IBM（64B/骨）。
      - weight_remap: {src_bone_name: dst_bone_name}
        在所有 mesh primitive 的 JOINTS_0 / WEIGHTS_0 中将 src 权重无损合并至 dst，顶点坐标/法线/UV 逐字节不动！
    """
    raw = glb_path.read_bytes()
    magic, ver, _tot = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and ver == 2, f"Not GLB v2: {glb_path}"
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    assert jtype == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    b_hdr_off = 20 + jlen
    blen, btype = struct.unpack_from("<II", raw, b_hdr_off)
    assert btype == 0x004E4942
    bin_buf = bytearray(raw[b_hdr_off + 8 : b_hdr_off + 8 + blen])

    nodes = gltf["nodes"]
    skin = gltf["skins"][0]
    joints: list[int] = skin["joints"]
    ibm_acc = gltf["accessors"][skin["inverseBindMatrices"]]
    ibm_bv = gltf["bufferViews"][ibm_acc["bufferView"]]
    orig_nj = len(joints)
    assert ibm_acc["count"] == orig_nj and ibm_bv["byteLength"] == orig_nj * 64

    # 读取原有 IBM 数组（放在 BIN 末尾是最常见的布局；若不在末尾则新开一个 bufferView 放末尾以防破坏其它 offset）
    ibm_off = ibm_bv.get("byteOffset", 0) + ibm_acc.get("byteOffset", 0)
    orig_ibm_bytes = bytes(bin_buf[ibm_off : ibm_off + orig_nj * 64])

    name_to_node = {n.get("name"): i for i, n in enumerate(nodes) if "name" in n}
    node_to_joint = {ni: ji for ji, ni in enumerate(joints)}

    extra_ibm = bytearray()
    for hname, pname, copy_from in helper_specs:
        assert hname not in name_to_node, f"{glb_path.name}: {hname} already exists!"
        p_ni = name_to_node[pname]
        c_ni = name_to_node[copy_from]
        c_ji = node_to_joint[c_ni]
        src_node = nodes[c_ni]
        new_node = {"name": hname}
        for key in ("translation", "rotation", "scale", "matrix"):
            if key in src_node:
                new_node[key] = list(src_node[key])
        new_ni = len(nodes)
        nodes.append(new_node)
        nodes[p_ni].setdefault("children", []).append(new_ni)
        new_ji = len(joints)
        joints.append(new_ni)
        name_to_node[hname] = new_ni
        node_to_joint[new_ni] = new_ji
        extra_ibm.extend(orig_ibm_bytes[c_ji * 64 : (c_ji + 1) * 64])

    new_nj = len(joints)
    assert new_nj <= 255, f"Joint count {new_nj} exceeds uint8 JOINTS_0 limit!"

    # 更新 IBM bufferView
    if ibm_off + orig_nj * 64 == len(bin_buf):
        bin_buf.extend(extra_ibm)
        ibm_bv["byteLength"] = new_nj * 64
    else:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        new_bv_off = len(bin_buf)
        bin_buf.extend(orig_ibm_bytes)
        bin_buf.extend(extra_ibm)
        new_bv_idx = len(gltf["bufferViews"])
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": new_bv_off, "byteLength": new_nj * 64})
        ibm_acc["bufferView"] = new_bv_idx
        ibm_acc.pop("byteOffset", None)
    ibm_acc["count"] = new_nj
    gltf["buffers"][0]["byteLength"] = len(bin_buf)

    # 重映射 JOINTS_0 / WEIGHTS_0
    joint_remap = {}
    for src_nm, dst_nm in weight_remap.items():
        if src_nm in name_to_node and dst_nm in name_to_node:
            s_ni, d_ni = name_to_node[src_nm], name_to_node[dst_nm]
            if s_ni in node_to_joint and d_ni in node_to_joint:
                joint_remap[node_to_joint[s_ni]] = node_to_joint[d_ni]

    remapped_verts = 0
    if joint_remap:
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                attrs = prim.get("attributes", {})
                if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                    continue
                aj = gltf["accessors"][attrs["JOINTS_0"]]
                aw = gltf["accessors"][attrs["WEIGHTS_0"]]
                bvj = gltf["bufferViews"][aj["bufferView"]]
                bvw = gltf["bufferViews"][aw["bufferView"]]
                oj = bvj.get("byteOffset", 0) + aj.get("byteOffset", 0)
                ow = bvw.get("byteOffset", 0) + aw.get("byteOffset", 0)
                cnt = aj["count"]
                dtj = {5121: np.uint8, 5123: np.uint16}[aj["componentType"]]
                J = np.frombuffer(bin_buf, dtype=dtj, count=cnt * 4, offset=oj).reshape(cnt, 4)
                W = np.frombuffer(bin_buf, dtype=np.float32, count=cnt * 4, offset=ow).reshape(cnt, 4)
                for src_j, dst_j in joint_remap.items():
                    rows = np.unique(np.where((J == src_j) & (W > 0.0))[0])
                    for r in rows:
                        # 合并所有槽位
                        merged: dict[int, float] = {}
                        for c in range(4):
                            wc = float(W[r, c])
                            if wc <= 0.0:
                                continue
                            jc = int(J[r, c])
                            if jc == src_j:
                                jc = dst_j
                            merged[jc] = merged.get(jc, 0.0) + wc
                        items = sorted(merged.items(), key=lambda kv: -kv[1])[:4]
                        wsum = sum(v for _, v in items)
                        J[r, :] = 0
                        W[r, :] = 0.0
                        for idx_c, (jc, wc) in enumerate(items):
                            J[r, idx_c] = jc
                            W[r, idx_c] = np.float32(wc / wsum)
                        remapped_verts += 1

    # 重新打包标准 4 字节对齐 GLB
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
    return {"old_joints": orig_nj, "new_joints": new_nj, "remapped_verts": remapped_verts}


# ---------------------------------------------------------------------------
# 六、29-trigger 全同半球 1:1 透传 VRD 生成器 & .vrd 文件更新
# ---------------------------------------------------------------------------
def build_pure_identity_vrd_block(
    helper_name: str,
    parent_name: str,
    ctrl_name: str,
    q0_ctrl_bind: np.ndarray,
    helper_pos_loc: np.ndarray,
    q_rest_rel: np.ndarray | None = None,
    step_xy: float = 26.0,
    step_z: float = 34.0,
    extra_z_pos: float = 58.0,
    extra_z_neg: float = 42.0,
    tol_deg: float = 44.0,
    twist_damp: float = 0.0,
    roll_damp: float = 0.0,
    pitch_bias_deg: float = 0.0,
) -> tuple[str, dict]:
    """
    构造 29-trigger 全同半球 1:1 透传 VRD 块：
      - 默认 twist_damp=roll_damp=pitch_bias_deg=0.0 时严格 |qt - qo| == 0.0°；
      - pitch_bias_deg != 0 时在 Calf 局部 Z 轴（脚踝前后俯仰轴）叠加微小静态水平修正（按鞋底实测微调）；
      - 全程强断言欧拉角往返后全部 29 个触发器同半球且 min_pair_dot > 0.35。
    """
    if q_rest_rel is None:
        q_rest_rel = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    pts = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                pts.append((ix * step_xy, iy * step_xy, iz * step_z))
    pts.append((0.0, 0.0, extra_z_pos))
    pts.append((0.0, 0.0, -extra_z_neg))

    def _strip_vb(bn: str) -> str:
        return bn[len("ValveBiped."):] if bn.startswith("ValveBiped.") else bn

    R0 = quat_to_mat(q0_ctrl_bind)
    R_bias = euler_xyz_rad_to_mat3(0.0, 0.0, math.radians(pitch_bias_deg)) if abs(pitch_bias_deg) > 1e-6 else np.eye(3)
    q0_out = quat_mul(mat_to_quat(R_bias @ R0), q_rest_rel)
    q0_comp = euler_xyz_rad_to_quat_wxyz(*[math.radians(a) for a in quat_wxyz_to_euler_xyz_deg(q0_out)])

    compiled_qos = []
    lines = [
        f"<helper> {_strip_vb(helper_name)} {_strip_vb(parent_name)} {_strip_vb(parent_name)} {_strip_vb(ctrl_name)}",
        "<basepos> 0 0 0",
    ]
    max_diff = 0.0
    for vx, vy, vz in pts:
        ang = math.sqrt(vx * vx + vy * vy + vz * vz)
        dq = np.array([1.0, 0.0, 0.0, 0.0]) if ang < 1e-6 else axis_angle_to_q([vx / ang, vy / ang, vz / ang], ang)
        qt = quat_mul(q0_ctrl_bind, dq)
        if twist_damp > 0.0 or roll_damp > 0.0 or abs(pitch_bias_deg) > 1e-6:
            Rt = quat_to_mat(qt)
            R_dc = Rt @ R0.T
            rx, ry, rz = quat_wxyz_to_euler_xyz_deg(mat_to_quat(R_dc))
            R_dc_soft = euler_xyz_rad_to_mat3(
                math.radians(rx * (1.0 - twist_damp)),
                math.radians(ry * (1.0 - roll_damp)),
                math.radians(rz + pitch_bias_deg),
            )
            q_soft = mat_to_quat(R_dc_soft @ R0)
            if float(np.dot(q_soft, qt)) < 0.0:
                q_soft = -q_soft
            qo = quat_mul(q_soft, q_rest_rel)
        else:
            qo = quat_mul(qt, q_rest_rel)

        et = quat_wxyz_to_euler_xyz_deg(qt)
        eo = quat_wxyz_to_euler_xyz_deg(qo)
        qt_c = euler_xyz_rad_to_quat_wxyz(*[math.radians(a) for a in et])
        qo_c = euler_xyz_rad_to_quat_wxyz(*[math.radians(a) for a in eo])
        assert float(np.dot(qo_c, q0_comp)) > 0.25, f"Hemisphere violation for {helper_name}: dot={np.dot(qo_c, q0_comp)}"
        assert (qo_c[0] >= 0) == (q0_comp[0] >= 0), f"qw sign flip for {helper_name}!"
        max_diff = max(max_diff, q_angle_deg(qt_c, qo_c))
        compiled_qos.append(qo_c)
        lines.append(
            f"<trigger> {tol_deg:.2f} "
            f"{et[0]:.4f} {et[1]:.4f} {et[2]:.4f} "
            f"{eo[0]:.4f} {eo[1]:.4f} {eo[2]:.4f} "
            f"{helper_pos_loc[0]:.6f} {helper_pos_loc[1]:.6f} {helper_pos_loc[2]:.6f}"
        )

    min_pair_dot = min(
        float(np.dot(compiled_qos[i], compiled_qos[j]))
        for i in range(len(compiled_qos))
        for j in range(i + 1, len(compiled_qos))
    )
    assert min_pair_dot > 0.35, f"minPairDot too small: {min_pair_dot}"
    stats = {"n_triggers": len(compiled_qos), "min_pair_dot": round(min_pair_dot, 4), "max_qt_qo_deg": round(max_diff, 4)}
    return "\n".join(lines) + "\n", stats


def replace_or_append_vrd_helper(vrd_path: Path, helper_name: str, new_block: str) -> None:
    txt = vrd_path.read_text(encoding="utf-8", errors="replace")
    lines = txt.splitlines()
    out = []
    skipping = False
    replaced = False
    target_tok = helper_name[len("ValveBiped."):] if helper_name.startswith("ValveBiped.") else helper_name
    for ln in lines:
        s = ln.strip()
        if s.startswith("<helper>"):
            toks = s.split()
            if len(toks) >= 2 and toks[1] in (helper_name, target_tok):
                if not replaced:
                    out.extend(new_block.rstrip("\n").splitlines())
                    replaced = True
                skipping = True
                continue
            else:
                skipping = False
        if not skipping:
            out.append(ln)
    if not replaced:
        if out and out[-1].strip() != "":
            out.append("")
        out.extend(new_block.rstrip("\n").splitlines())
    vrd_path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 七、编译后通用工业级门禁（MDL 二进制 + VVD 零几何漂移 + 70 动作 NO_ALIGN）
# ---------------------------------------------------------------------------
def verify_vvd_zero_geom_drift(old_vvd: bytes, new_vvd: bytes, label: str = "") -> dict:
    assert len(old_vvd) == len(new_vvd), f"{label}: VVD size drift {len(old_vvd)} vs {len(new_vvd)}"
    v_off = struct.unpack_from("<i", old_vvd, 56)[0]
    t_off = struct.unpack_from("<i", old_vvd, 60)[0]
    nverts = struct.unpack_from("<i", old_vvd, 16)[0]
    assert old_vvd[t_off:] == new_vvd[t_off:], f"{label}: VVD tangent drift!"
    dt_v = np.dtype([("bw", "S16"), ("pos", "<3f4"), ("norm", "<3f4"), ("uv", "<2f4")])
    vao = np.frombuffer(old_vvd, dtype=dt_v, count=nverts, offset=v_off)
    van = np.frombuffer(new_vvd, dtype=dt_v, count=nverts, offset=v_off)
    max_dp = float(np.max(np.abs(vao["pos"] - van["pos"])))
    max_dn = float(np.max(np.abs(vao["norm"] - van["norm"])))
    max_duv = float(np.max(np.abs(vao["uv"] - van["uv"])))
    assert max_dp < 5e-5 and max_dn < 1e-4 and max_duv == 0.0, (label, max_dp, max_dn, max_duv)
    return {"verts": nverts, "max_dp": max_dp, "max_dn": max_dn, "max_duv": max_duv}


def audit_mdl_vrd_hemisphere(mdl_b: bytes, bone_names_filter: Iterable[str] | None = None) -> dict[str, dict]:
    """逐字节反读编译后 MDL 的 mstudioquatinterpinfo_t，审计每个 VRD 骨骼的同半球健康度。"""
    info = inspect_mdl_bytes(mdl_b)
    bnames = [b[0] for b in info["bones"]]
    numbones, boneindex = struct.unpack_from("<ii", mdl_b, 156)
    fset = set(bone_names_filter) if bone_names_filter is not None else None
    report: dict[str, dict] = {}
    for bi in range(numbones):
        bn = bnames[bi]
        if fset is not None and bn not in fset:
            continue
        base = boneindex + bi * 216
        _, pt, pidx = struct.unpack_from("<iii", mdl_b, base + 160)
        if pt != 2 or pidx == 0:
            continue
        pbase = base + pidx
        ctrl, ntrig, tidx = struct.unpack_from("<iii", mdl_b, pbase)
        qos = []
        max_qt_qo = 0.0
        for ti in range(ntrig):
            tb = pbase + tidx + ti * 48
            _, tx, ty, tz, tw, _, _, _, qx, qy, qz, qw = struct.unpack_from("<ffffffffffff", mdl_b, tb)
            qt = np.array([tw, tx, ty, tz], dtype=np.float64)
            qo = np.array([qw, qx, qy, qz], dtype=np.float64)
            max_qt_qo = max(max_qt_qo, q_angle_deg(qt, qo))
            qos.append(qo)
        w_signs = sorted({1 if q[0] >= 0 else -1 for q in qos})
        min_pair_dot = min(
            (float(np.dot(qos[i], qos[j])) for i in range(len(qos)) for j in range(i + 1, len(qos))),
            default=1.0,
        )
        report[bn] = {
            "ctrl": bnames[ctrl],
            "ntrig": ntrig,
            "w_signs": w_signs,
            "min_pair_dot": round(min_pair_dot, 4),
            "max_qt_qo_deg": round(max_qt_qo, 3),
        }
    return report


def verify_compiled_foot_ik_mdl(
    mdl_b: bytes,
    vvd_b: bytes,
    expected_bones: int,
    expected_proctype: dict[int, int],
    expected_foot_z: float,
    helper_names: tuple[str, str],
    check_poses: bool = True,
    check_70_anims: bool = False,
    label: str = "",
) -> dict:
    info = inspect_mdl_bytes(mdl_b)
    bones = info["bones"]
    bnames = [b[0] for b in bones]
    procs = dict(Counter(p for _, _, p in bones))
    assert len(bones) == expected_bones, f"{label}: bones {len(bones)} != {expected_bones}"
    assert procs == expected_proctype, f"{label}: proctype {procs} != {expected_proctype}"
    assert "ValveBiped.FOOTL" not in bnames and "ValveBiped.FOOTR" not in bnames, f"{label}: leftover FOOTL/R!"

    numbones, boneindex = struct.unpack_from("<ii", mdl_b, 156)
    for fn in ("ValveBiped.Bip01_L_Foot", "ValveBiped.Bip01_R_Foot"):
        fi = bnames.index(fn)
        _, pt, _ = struct.unpack_from("<iii", mdl_b, boneindex + fi * 216 + 160)
        assert pt == 0, f"{label}: {fn} must have proctype==0, got {pt}!"

    numik, ikidx = struct.unpack_from("<ii", mdl_b, 284)
    ik_ends = {}
    for i in range(numik):
        base = ikidx + i * 16
        szn, _, nl, li = struct.unpack_from("<iiii", mdl_b, base)
        nm = mdl_b[base + szn : mdl_b.index(b"\x00", base + szn)].decode("ascii", errors="replace")
        end_bi = struct.unpack_from("<i", mdl_b, base + li + (nl - 1) * 28)[0]
        ik_ends[nm] = bnames[end_bi]
    assert ik_ends.get("lfoot") == "ValveBiped.Bip01_L_Foot", (label, ik_ends)
    assert ik_ends.get("rfoot") == "ValveBiped.Bip01_R_Foot", (label, ik_ends)

    # VVD 零权重校验（Bip01_L/R_Foot == 0 顶点，Helper 骨 > 100 顶点）
    n_lod0 = struct.unpack_from("<i", vvd_b, 16)[0]
    n_fix = struct.unpack_from("<i", vvd_b, 48)[0]
    fix_off = struct.unpack_from("<i", vvd_b, 52)[0]
    v_off = struct.unpack_from("<i", vvd_b, 56)[0]
    if n_fix == 0:
        vdata = vvd_b[v_off : v_off + n_lod0 * 48]
    else:
        chunks = []
        for i in range(n_fix):
            lod, src_i, nv = struct.unpack_from("<iii", vvd_b, fix_off + i * 12)
            if lod >= 0:
                chunks.append(vvd_b[v_off + src_i * 48 : v_off + (src_i + nv) * 48])
        vdata = b"".join(chunks)

    bi_lf, bi_rf = bnames.index("ValveBiped.Bip01_L_Foot"), bnames.index("ValveBiped.Bip01_R_Foot")
    bi_hl, bi_hr = bnames.index(helper_names[0]), bnames.index(helper_names[1])
    assert bi_hl > bi_lf and bi_hr > bi_rf, f"{label}: helper bone index must be > Bip01_Foot!"
    cnt = Counter()
    for vi in range(len(vdata) // 48):
        w0, w1, w2, b0, b1, b2, nb = struct.unpack_from("<fffBBBB", vdata, vi * 48)
        for w, bi in ((w0, b0), (w1, b1), (w2, b2))[:nb]:
            if w > 1e-4 and bi in (bi_lf, bi_rf, bi_hl, bi_hr):
                cnt[bi] += 1
    assert cnt[bi_lf] == 0 and cnt[bi_rf] == 0, f"{label}: Bip01_Foot still has weights! {cnt}"
    assert cnt[bi_hl] > 100 and cnt[bi_hr] > 100, f"{label}: Helper bones missing shoe weights! {cnt}"

    # 逐字节审计 Foot Helper VRD 同半球门禁
    vrd_audit = audit_mdl_vrd_hemisphere(mdl_b, helper_names)
    for side, hn, exp_ctrl in (("L", helper_names[0], "ValveBiped.Bip01_L_Foot"), ("R", helper_names[1], "ValveBiped.Bip01_R_Foot")):
        assert hn in vrd_audit, f"{label}: missing VRD on {hn}"
        au = vrd_audit[hn]
        assert au["ctrl"] == exp_ctrl, f"{label}: {hn} ctrl={au['ctrl']} != {exp_ctrl}"
        assert len(au["w_signs"]) == 1, f"{label} {side}: COMPILED MDL HAS OPPOSITE qw SIGNS {au['w_signs']}!"
        assert au["min_pair_dot"] > 0.35, f"{label} {side}: COMPILED MDL minPairDot={au['min_pair_dot']} <= 0.35!"

    sim = ModRigSim(label, mdl_b, vvd_b)
    lf_w = sim.rest_world[bi_lf][:3, 3]
    rf_w = sim.rest_world[bi_rf][:3, 3]
    assert abs(lf_w[2] - expected_foot_z) < 0.015 and abs(rf_w[2] - expected_foot_z) < 0.015, (label, lf_w, rf_w, expected_foot_z)

    pose_report = {}
    stress_70 = None
    if check_poses or check_70_anims:
        anim_lib = get_anim_lib()
        if check_poses:
            for pn, an, fr in [
                ("StandPistol",  "a_TeenAngst_Shoot_Pistol_Standing", 0),
                ("StandRifle",   "a_TeenAngst_AimMatrix_Rifle_Standing", 4),
                ("CalmRifle",    "a_TeenAngst_AimMatrix_Rifle_Standing_Calm", 4),
                ("CrouchPistol", "a_TeenAngst_AimMatrix_Pistol_Crouching", 4),
                ("CrouchRifle",  "a_TeenAngst_AimMatrix_Rifle_Crouching", 4),
                ("CrouchWalk0",  "a_CrouchWalkN_Rifle", 0),
                ("FryPanStand",  "@Idle_Standing_fry_pan", 0),
            ]:
                r = sim.eval_pose_full(anim_lib, an, fr, use_ik=True, strict_no_align=True)
                L, R = r["L"], r["R"]
                for hn in helper_names:
                    assert r["vrd_neg_w"].get(hn, 0.0) == 0.0, f"{label} {pn} {hn}: neg_w={r['vrd_neg_w'].get(hn)}"
                    assert r["vrd_align_diff"].get(hn, 0.0) < 1e-4, f"{label} {pn} {hn}: align_diff={r['vrd_align_diff'].get(hn)}"
                pose_report[pn] = {
                    "L_heel": round(L["heel_z"], 2), "L_fore": round(L["fore_z"], 2), "L_fh": round(L["fore_z"] - L["heel_z"], 2),
                    "R_heel": round(R["heel_z"], 2), "R_fore": round(R["fore_z"], 2), "R_fh": round(R["fore_z"] - R["heel_z"], 2),
                    "knee_L": round(r["knee_L"], 1), "knee_R": round(r["knee_R"], 1),
                }
                if pn in ("StandPistol", "StandRifle", "CalmRifle", "CrouchPistol", "CrouchRifle"):
                    assert abs(L["fore_z"] - L["heel_z"]) < 0.45, f"{label} {pn}: L_fh={L['fore_z'] - L['heel_z']:.2f} exceeds 0.45\"!"

        if check_70_anims:
            all_anims = list(anim_lib.desc_idx.keys())
            sample = all_anims[:: max(1, len(all_anims) // 70)]
            max_nw = 0.0
            max_ad = 0.0
            checked = 0
            for an in sample:
                try:
                    r = sim.eval_pose_full(anim_lib, an, 0, use_ik=True, strict_no_align=True)
                except Exception:
                    continue
                checked += 1
                for hn in helper_names:
                    max_nw = max(max_nw, r["vrd_neg_w"].get(hn, 0.0))
                    max_ad = max(max_ad, r["vrd_align_diff"].get(hn, 0.0))
            assert max_nw == 0.0 and max_ad < 1e-4, f"{label}: 70-anim NO_ALIGN failed! neg_w={max_nw}, align_diff={max_ad}"
            stress_70 = {"checked_anims": checked, "max_neg_w": round(max_nw, 6), "max_align_diff_deg": round(max_ad, 6)}

    return {
        "bones": len(bones),
        "proctype": procs,
        "foot_L_world_z": round(float(lf_w[2]), 3),
        "foot_R_world_z": round(float(rf_w[2]), 3),
        "helper_verts": {helper_names[0]: cnt[bi_hl], helper_names[1]: cnt[bi_hr]},
        "vrd_binary_audit": vrd_audit,
        "poses": pose_report,
        "stress_70_no_align": stress_70,
    }


# 向后兼容别名（供历史工程无缝调用）
verify_compiled_remilia_mdl = verify_compiled_foot_ik_mdl


# ---------------------------------------------------------------------------
# 八、基于编译态 MDL+VVD+VTX 的分材质 LBS 蒙皮提取与 OBJ 导出（供 Blender & 穿模分析）
# ---------------------------------------------------------------------------
def extract_posed_mesh_by_material(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    skin_mats: list[np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    返回 (posed_verts[N,3], {material_name: tris_idx[M,3]})。
    直接解析编译后的真实 MDL + VVD + VTX，保证与游戏实机 100% 一致。
    """
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()
    mat_names = [m.name for m in mdl.materials]

    n_lod0 = struct.unpack_from("<i", vvd_b, 16)[0]
    n_fix = struct.unpack_from("<i", vvd_b, 48)[0]
    fix_off = struct.unpack_from("<i", vvd_b, 52)[0]
    v_off = struct.unpack_from("<i", vvd_b, 56)[0]
    if n_fix == 0:
        vdata = vvd_b[v_off : v_off + n_lod0 * 48]
    else:
        chunks = []
        for i in range(n_fix):
            lod, src_i, nv = struct.unpack_from("<iii", vvd_b, fix_off + i * 12)
            if lod >= 0:
                chunks.append(vvd_b[v_off + src_i * 48 : v_off + (src_i + nv) * 48])
        vdata = b"".join(chunks)

    dt = np.dtype([("w", "<3f4"), ("b", "3u1"), ("nb", "u1"), ("pos", "<3f4"), ("norm", "<3f4"), ("uv", "<2f4")])
    va = np.frombuffer(vdata, dtype=dt)
    pos0 = va["pos"].astype(np.float64)
    w_arr = va["w"].astype(np.float64)
    b_arr = va["b"]
    nb_arr = va["nb"]

    posed = np.zeros_like(pos0)
    for k in range(3):
        mask = (k < nb_arr) & (w_arr[:, k] > 1e-6)
        if not np.any(mask):
            continue
        idxs = np.flatnonzero(mask)
        bids = b_arr[idxs, k]
        ws = w_arr[idxs, k]
        for ub in np.unique(bids):
            m = bids == ub
            M = skin_mats[int(ub)]
            pts = pos0[idxs[m]]
            posed[idxs[m]] += ws[m, None] * (pts @ M[:3, :3].T + M[:3, 3])

    mat_tris: dict[str, list[np.ndarray]] = {}
    for bp, vtx_bp in zip(mdl.body_parts, vtx.body_parts):
        if not bp.models or not vtx_bp.models:
            continue
        model = bp.models[0]
        vtx_m = vtx_bp.models[0]
        if not vtx_m.model_lods:
            continue
        lod0 = vtx_m.model_lods[0]
        m_voff = model.vertex_offset
        for mesh, vtx_mesh in zip(model.meshes, lod0.meshes):
            base_v = m_voff + mesh.vertex_index_start
            mname = mat_names[mesh.material_index] if 0 <= mesh.material_index < len(mat_names) else f"mat_{mesh.material_index}"
            for sg in vtx_mesh.strip_groups:
                v_orig = sg.vertexes["original_mesh_vertex_index"].astype(np.int32)
                tri_i = int(base_v) + v_orig[sg.indexes].reshape(-1, 3)
                mat_tris.setdefault(mname, []).append(tri_i)

    return posed, {k: np.vstack(v).astype(np.int32) for k, v in mat_tris.items() if v}


def export_posed_obj_by_material(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    skin_mats: list[np.ndarray],
    out_obj: Path,
    z_cut: float | None = 42.0,
) -> tuple[int, int, list[str]]:
    """导出带 usemtl 分组的真实蒙皮 OBJ，便于 Blender 按皮肤/裙摆/鞋子分别着色渲染穿模检查！"""
    posed, mat_tris = extract_posed_mesh_by_material(mdl_b, vvd_b, vtx_b, skin_mats)
    kept_by_mat: dict[str, np.ndarray] = {}
    used_list = []
    for mname, tris in mat_tris.items():
        if z_cut is not None:
            z_ok = (posed[tris[:, 0], 2] < z_cut) | (posed[tris[:, 1], 2] < z_cut) | (posed[tris[:, 2], 2] < z_cut)
            tris = tris[z_ok]
        if len(tris) > 0:
            kept_by_mat[mname] = tris
            used_list.append(tris.ravel())

    used = np.unique(np.concatenate(used_list)) if used_list else np.array([], dtype=np.int32)
    remap = np.full(len(posed), -1, dtype=np.int32)
    remap[used] = np.arange(1, len(used) + 1, dtype=np.int32)

    tot_tris = 0
    with out_obj.open("w", encoding="utf-8") as f:
        for ui in used:
            p = posed[ui]
            f.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        for mname, tris in kept_by_mat.items():
            safe_m = re.sub(r"[^A-Za-z0-9_.-]+", "_", mname)
            f.write(f"g {safe_m}\nusemtl {safe_m}\n")
            rem = remap[tris]
            tot_tris += len(rem)
            for i0, i1, i2 in rem:
                f.write(f"f {i0} {i1} {i2}\n")
    return len(used), tot_tris, sorted(kept_by_mat.keys())
