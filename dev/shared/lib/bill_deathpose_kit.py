# -*- coding: utf-8 -*-
"""
L4D2 比尔牺牲静态尸体模型（models/survivors/namvet/namvet_deathpose.mdl）跨角色公共构建与验证库
==================================================================================================
路径：dev/shared/lib/bill_deathpose_kit.py
定位：只读公共底座（与 config_8in1.py / rig_pose_kit.py / verify_8in1.py 并列，完全自包含，零单角色硬编码）。

核心能力：
  1. 官方二进制契约与空间坐标常量：
     - 目标路径 models/survivors/namvet/namvet_deathpose.{mdl,vvd,dx90.vtx}（无 .phy、1 骨 static_prop、
       STATIC_PROP 0x10、单序列 ref、0 字节新增贴图复用同包 3P $cdmaterials）。
     - 目标 MDL 空间为 +X 朝前、+Y 朝左、+Z 朝上，背靠 x=0（《短暂时刻》发电机侧壁），坐面 z=0；
       NekoMDL 2.3.0 编译 $staticprop 时对输入 SMD 施加 Rz(+90°)，写出前自动施加逆旋转 Rz(-90°)。
  2. 真实绑定骨架强校验（从源头杜绝误用 Zoey ref.smd 导致 2.8"~4.8" 关节偏移撕裂）：
     - load_bind_skeleton_world(smd_path) & assert_bind_skeleton_matches_meshes(bind_world, bp_smds)
       硬断言全部 bp_*.smd 与 proportions.smd 绑定骨架偏差 < 1e-4"。
  3. 解剖学姿势构建原语与可扩展换姿预设：
     - make_vrded_arm_rot(...)：强制纯单轴铰链屈肘（Forearm rx=0, ry=0）+ 模拟 VRD 的 Ulna(50%)/Wrist(100%)/Hand(100%) 平滑前臂旋前。
     - make_relaxed_fingers_rot(...)：标准 10 根手指自然微曲角。
     - get_default_sitting_pose(...)：经实机验收的靠墙屈膝静坐预设（支持任意覆盖骨骼或追加角色裙/发/尾骨）。
     - build_deathpose_smds(...)：支持参数化 FK 摆姿，亦支持 custom_delta_w 直接注入 Blender/外部动画烘焙姿态，
       内置 VTA 表情叠加、真实人体接地、贴墙防穿、柔软布料 C1 单调台面软托平与多 $body 静态 SMD 写出。
  4. 编译、QC 硬门禁与离线二进制门禁（供 single/ 与 pack8/s1..s2 直接复用）：
     - make_deathpose_qc_text(...) / assert_deathpose_qc_gates(...) / compile_deathpose_qc(...) / verify_deathpose_mdl(...)
  5. 通用 Blender 5.x 6 宫格 + 10 英寸手臂/手指微距 4 宫格验收渲染器：
     - render_deathpose_qa_suite(...)：自动对照官方比尔青色幽灵与 x=0 参考背墙，并按实测手腕坐标自动对焦双手微距。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 路径与跨角色通用常量
# ---------------------------------------------------------------------------
LIB_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = LIB_DIR.parents[2]
TOOLS_DIR = WORKSPACE_ROOT / "tools"
SOURCEIO_PARENT = TOOLS_DIR / "_sourceio"
DEFAULT_BLENDER_EXE = Path(os.environ.get("BLENDER_EXE", r"D:\SteamLibrary\steamapps\common\Blender\blender.exe"))

for _p in (LIB_DIR, TOOLS_DIR, SOURCEIO_PARENT):
    _sp = str(_p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

from config_8in1 import NEKOMDL, inspect_mdl_bytes  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vtx.v7.vtx import Vtx  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

DEATHPOSE_ROLE_KEY = "bill"
DEATHPOSE_MDL_REL = "survivors/namvet/namvet_deathpose.mdl"
EXPECTED_DEATHPOSE_BONES = 1
EXPECTED_DEATHPOSE_BONE_NAME = "static_prop"

# 官方 left4dead2_dlc1 namvet_deathpose.vvd 实测包络参考（面向 +X，背贴 x=0，坐面 z=0）
OFFICIAL_BILL_BBOX_MIN = (-0.239, -14.764, -0.990)
OFFICIAL_BILL_BBOX_MAX = (49.728, 15.310, 28.464)

# NekoMDL 2.3.0 $staticprop 编译会对输入 SMD 施加 Rz(+90°): (x,y,z)->(-y,x,z)
# 我们直接在目标 MDL 空间 (+X 朝前, +Y 朝左, +Z 朝上) 摆姿，写出 SMD 前施加逆旋转 Rz(-90°): (x,y,z)->(y,-x,z)
RZ_P90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
RZ_M90 = RZ_P90.T


# ---------------------------------------------------------------------------
# 基础数学与 SMD / VTA 解析原语
# ---------------------------------------------------------------------------
def rot_axis(axis: str, deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_xyz_world(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> np.ndarray:
    """按 Z -> Y -> X 顺序组合旋转矩阵（先 X，再 Y，最后 Z）。"""
    return rot_axis("z", rz_deg) @ rot_axis("y", ry_deg) @ rot_axis("x", rx_deg)


def _euler_rad_xyz_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Source 1 SMD 标准欧拉角 (弧度): Rz(rz) @ Ry(ry) @ Rx(rx)。"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def load_bind_skeleton_world(smd_path: Path) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray]]:
    """自包含解析任意 Source 1 SMD 的 nodes 与 time 0 世界变换矩阵（须用于加载 proportions.smd）。"""
    lines = [ln.strip() for ln in Path(smd_path).read_text(encoding="utf-8", errors="ignore").splitlines()]
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    nodes: list[tuple[int, str, int]] = []
    for ln in lines[n0:n1]:
        p = ln.split('"')
        if len(p) >= 3:
            nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    id2nm = {bid: nm for bid, nm, _ in nodes}
    id2par = {bid: par for bid, _, par in nodes}
    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    world: dict[str, np.ndarray] = {}
    for ln in lines[t0:t1]:
        ps = ln.split()
        if len(ps) < 7:
            continue
        bid = int(ps[0])
        nm = id2nm[bid]
        par = id2par[bid]
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = _euler_rad_xyz_to_mat(float(ps[4]), float(ps[5]), float(ps[6]))
        M[:3, 3] = np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64)
        world[nm] = M if par < 0 else world[id2nm[par]] @ M
    return nodes, world


def assert_bind_skeleton_matches_meshes(
    bind_world: Mapping[str, np.ndarray],
    bodypart_smds: Sequence[tuple[str, Path]],
    max_tol: float = 1e-4,
) -> float:
    """硬断言所有 bp_*.smd 网格骨架与传入的 bind_world（proportions.smd）偏差 <= max_tol，彻底防误用 ref.smd！"""
    worst = 0.0
    for bp_name, smd_p in bodypart_smds:
        _, wb = load_bind_skeleton_world(smd_p)
        for nm, M in wb.items():
            if nm in bind_world:
                d = float(np.linalg.norm(M[:3, 3] - bind_world[nm][:3, 3]))
                if d > worst:
                    worst = d
                if d > max_tol:
                    raise AssertionError(
                        f"Bind skeleton mismatch on {bp_name}/{nm}: diff={d:.6f}\" > {max_tol}\"! "
                        f"Must load true proportions.smd bind skeleton (NEVER ref.smd)!"
                    )
    return worst


def parse_vta_deltas(
    vta_path: Path,
    frame_weights: Mapping[int, float],
) -> dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]]:
    """解析 bp_face.vta，返回按 frame 0 位置键索引的 (pos_delta, nrm_delta)。"""
    lines = Path(vta_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    v0 = lines.index("vertexanimation") + 1
    frames: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    cur_t = None
    for ln in lines[v0:]:
        s = ln.strip()
        if not s:
            continue
        if s == "end":
            break
        if s.startswith("time "):
            cur_t = int(s.split()[1])
            continue
        ps = s.split()
        if cur_t is not None and len(ps) >= 7:
            vid = int(ps[0])
            p = np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64)
            n = np.array([float(ps[4]), float(ps[5]), float(ps[6])], dtype=np.float64)
            frames[cur_t][vid] = (p, n)

    base = frames[0]
    deltas_by_pos: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]] = {}
    for vid, (p0, n0) in base.items():
        dp = np.zeros(3, dtype=np.float64)
        dn = np.zeros(3, dtype=np.float64)
        for ft, fw in frame_weights.items():
            if ft in frames and vid in frames[ft]:
                pf, nf = frames[ft][vid]
                dp += fw * (pf - p0)
                dn += fw * (nf - n0)
        if float(np.linalg.norm(dp)) > 1e-6 or float(np.linalg.norm(dn)) > 1e-6:
            k = (round(float(p0[0]), 4), round(float(p0[1]), 4), round(float(p0[2]), 4))
            deltas_by_pos[k] = (dp, dn)
    return deltas_by_pos


def parse_smd_triangles(
    smd_path: Path,
) -> tuple[list[tuple[int, str, int]], list[tuple[str, list[tuple[np.ndarray, np.ndarray, tuple[float, float], list[tuple[int, float]]]]]]]:
    lines = Path(smd_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    nodes: list[tuple[int, str, int]] = []
    for ln in lines[n0:n1]:
        p = ln.strip().split('"')
        if len(p) >= 3:
            nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))

    t0 = lines.index("triangles") + 1
    tris = []
    i = t0
    while i < len(lines):
        mat = lines[i].strip()
        if mat == "end":
            break
        verts = []
        for k in range(1, 4):
            ps = lines[i + k].strip().split()
            p = np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64)
            n = np.array([float(ps[4]), float(ps[5]), float(ps[6])], dtype=np.float64)
            uv = (float(ps[7]), float(ps[8]))
            links = []
            if len(ps) > 9:
                nlinks = int(ps[9])
                for l_i in range(nlinks):
                    links.append((int(ps[10 + 2 * l_i]), float(ps[11 + 2 * l_i])))
            else:
                links.append((int(ps[0]), 1.0))
            verts.append((p, n, uv, links))
        tris.append((mat, verts))
        i += 4
    return nodes, tris


# ---------------------------------------------------------------------------
# 解剖学手臂/手指原语与可扩展姿势预设（便于跨角色复用与后续换姿势）
# ---------------------------------------------------------------------------
def make_vrded_arm_rot(
    side: str,
    clavicle: tuple[float, float, float],
    upper_arm: tuple[float, float, float],
    elbow_flex_deg: float,
    pronation_deg: float,
    wrist_flex_deg: float = 0.0,
) -> dict[str, tuple[float, float, float]]:
    """
    生成严格遵守解剖学与 VRD 规律的单侧手臂旋转字典（MDL 空间 +X 朝前, +Y 朝左, +Z 朝上）：
    - side: "L" (+Y 侧) 或 "R" (-Y 侧)
    - elbow_flex_deg: 肘部纯单轴正向屈曲角 (>= 0，仅绕肘折轴 rz，0° 扭转、0° 侧掰，彻底防袖子拧麻花！)
    - pronation_deg: 前臂旋前角（正值使掌心向斜下内侧翻转），按 VRD 规律分配给 Ulna(50%) / Wrist(100%) / Hand(100%)
    - wrist_flex_deg: 腕部自然向掌心微垂角（正值向掌心柔垂）
    """
    assert side in ("L", "R"), f"side must be 'L' or 'R', got {side!r}"
    sgn = 1.0 if side == "L" else -1.0
    return {
        f"ValveBiped.Bip01_{side}_Clavicle": clavicle,
        f"ValveBiped.Bip01_{side}_UpperArm": upper_arm,
        f"ValveBiped.Bip01_{side}_Forearm":  (0.0, 0.0, -sgn * float(elbow_flex_deg)),
        f"ValveBiped.Bip01_{side}_Ulna":     (0.0, float(pronation_deg) * 0.5, 0.0),
        f"ValveBiped.Bip01_{side}_Wrist":    (0.0, float(pronation_deg), 0.0),
        f"ValveBiped.Bip01_{side}_Hand":     (-sgn * float(wrist_flex_deg), float(pronation_deg), 0.0),
    }


def make_relaxed_fingers_rot(scale: float = 1.0) -> dict[str, tuple[float, float, float]]:
    """生成左右手 10 根手指自然放松微曲角（基于真实 proportions.smd 枢纽，从食指到小指自然递增）。"""
    out: dict[str, tuple[float, float, float]] = {}
    s = float(scale)
    for su, sgn in (("L", 1.0), ("R", -1.0)):
        for d in (1, 2, 3, 4):
            out[f"ValveBiped.Bip01_{su}_Finger{d}"]  = (-sgn * (8.0 + d * 3.0) * s, 0.0, 0.0)
            out[f"ValveBiped.Bip01_{su}_Finger{d}1"] = (-sgn * (14.0 + d * 3.0) * s, 0.0, 0.0)
            out[f"ValveBiped.Bip01_{su}_Finger{d}2"] = (-sgn * (10.0 + d * 2.0) * s, 0.0, 0.0)
        out[f"ValveBiped.Bip01_{su}_Finger0"]  = (-sgn * 10.0 * s, 0.0, -sgn * 12.0 * s)
        out[f"ValveBiped.Bip01_{su}_Finger01"] = (-sgn * 8.0 * s,  0.0, -sgn * 8.0 * s)
        out[f"ValveBiped.Bip01_{su}_Finger02"] = (-sgn * 6.0 * s,  0.0, -sgn * 6.0 * s)
    return out


def get_default_sitting_pose(
    foot_helpers: tuple[str, str] | None = None,
    extra_bone_rots: Mapping[str, tuple[float, float, float]] | None = None,
    finger_curl_scale: float = 1.0,
) -> dict[str, tuple[float, float, float]]:
    """
    返回跨角色通用「安详靠墙屈膝静坐」ValveBiped 预设（与官方比尔轮廓 1:1 契合、两腿间预留 M16 枪位）：
    - foot_helpers: 可选 (left_foot_helper, right_foot_helper)，如 ("<prefix>_foot_l", "<prefix>_foot_r")
    - extra_bone_rots: 可选覆盖任意 ValveBiped 骨或追加角色专属二级骨（裙摆/头发/飘带/猫尾等）
    """
    jr: dict[str, tuple[float, float, float]] = {
        # 躯干与头部：Pelvis -13° 稳靠背墙、Spine/1/2 锁直、Spine4 +19° 柔和放松微弓、头微歪低垂
        "ValveBiped.Bip01_Pelvis": (0.0, -13.0, 0.0),
        "ValveBiped.Bip01_Spine":  (0.0, 0.0, 0.0),
        "ValveBiped.Bip01_Spine1": (0.0, 0.0, 0.0),
        "ValveBiped.Bip01_Spine2": (0.0, 0.0, 0.0),
        "ValveBiped.Bip01_Spine4": (2.0, 19.0, -3.0),
        "ValveBiped.Bip01_Neck1":  (4.0, 14.0, -5.0),
        "ValveBiped.Bip01_Head1":  (12.0, 16.0, -8.0),

        # 右腿 (-Y)：屈膝微拱、鞋跟与臀底齐平坐面
        "ValveBiped.Bip01_R_Thigh": (0.0, -101.0, -6.0),
        "ValveBiped.Bip01_R_Calf":  (0.0, 45.0, 0.0),
        "ValveBiped.Bip01_R_Foot":  (-2.0, 24.0, -4.0),

        # 左腿 (+Y)：舒缓微屈错落、两腿间预留地图 M16 空档
        "ValveBiped.Bip01_L_Thigh": (0.0, -91.0, 7.0),
        "ValveBiped.Bip01_L_Calf":  (0.0, 26.0, 0.0),
        "ValveBiped.Bip01_L_Foot":  (4.0, 22.0, 5.0),
    }
    if foot_helpers:
        lh, rh = foot_helpers
        if lh:
            jr[lh] = jr["ValveBiped.Bip01_L_Foot"]
        if rh:
            jr[rh] = jr["ValveBiped.Bip01_R_Foot"]

    # 双臂：纯单轴屈肘 + VRD 平滑前臂旋前，双手轻搭左右大腿表面零穿肉
    jr.update(make_vrded_arm_rot("R", (3.0, 6.0, 6.0), (44.0, -30.0, 26.0), elbow_flex_deg=72.0, pronation_deg=27.0, wrist_flex_deg=12.0))
    jr.update(make_vrded_arm_rot("L", (-3.0, 6.0, -6.0), (-44.0, -20.0, -26.0), elbow_flex_deg=66.0, pronation_deg=19.0, wrist_flex_deg=10.0))
    jr.update(make_relaxed_fingers_rot(scale=finger_curl_scale))

    if extra_bone_rots:
        jr.update(extra_bone_rots)
    return jr


def eval_fk_mdl_space(
    nodes: Sequence[tuple[int, str, int]],
    bind_world_smd: Mapping[str, np.ndarray],
    joint_rot: Mapping[str, tuple[float, float, float]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    在目标 MDL 空间 (+X 朝前, +Y 朝左, +Z 朝上) 按父子拓扑执行严格世界空间 FK，
    返回 (rest_w_mdl, posed_w_mdl, delta_w_mdl)。
    """
    R4 = np.eye(4, dtype=np.float64)
    R4[:3, :3] = RZ_P90
    rest_w: dict[str, np.ndarray] = {nm: R4 @ bind_world_smd[nm] for _, nm, _ in nodes}

    id_to_name = {bid: nm for bid, nm, _ in nodes}
    posed_w: dict[str, np.ndarray] = {}
    delta_w: dict[str, np.ndarray] = {}

    for bid, nm, par in nodes:
        if par < 0:
            base_m = rest_w[nm].copy()
            parent_R_acc = np.eye(3, dtype=np.float64)
        else:
            p_nm = id_to_name[par]
            d_par = delta_w[p_nm]
            base_m = d_par @ rest_w[nm]
            parent_R_acc = d_par[:3, :3]

        if nm in joint_rot:
            rx, ry, rz = joint_rot[nm]
            R_add_local_axes = parent_R_acc @ rot_xyz_world(rx, ry, rz) @ parent_R_acc.T
            piv = base_m[:3, 3].copy()
            M_piv = np.eye(4, dtype=np.float64)
            M_piv[:3, :3] = R_add_local_axes
            M_piv[:3, 3] = piv - R_add_local_axes @ piv
            cur_m = M_piv @ base_m
        else:
            cur_m = base_m

        posed_w[nm] = cur_m
        delta_w[nm] = cur_m @ np.linalg.inv(rest_w[nm])

    return rest_w, posed_w, delta_w


def soft_floor_clamp(p_m: np.ndarray, floor_z: float = 0.05, knee_z: float = 0.45) -> np.ndarray:
    """C1 严格单调光滑台面软托平：z >= knee_z 不动，z < knee_z 渐近托于 z >= floor_z，保法线不反转、零穿台。"""
    if p_m[2] >= knee_z:
        return p_m
    span = max(knee_z - floor_z, 1e-4)
    p_out = p_m.copy()
    p_out[2] = floor_z + span * math.exp((p_m[2] - knee_z) / span)
    return p_out


# ---------------------------------------------------------------------------
# 静态 SMD / QC 写出与一站式构建管线
# ---------------------------------------------------------------------------
def write_static_smd(path: Path, tris_baked: Sequence[tuple[str, Sequence[tuple[np.ndarray, np.ndarray, tuple[float, float]]]]]) -> None:
    lines = [
        "version 1",
        "nodes",
        f'  0 "{EXPECTED_DEATHPOSE_BONE_NAME}" -1',
        "end",
        "skeleton",
        "time 0",
        "  0 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000",
        "end",
        "triangles",
    ]
    for mat, verts in tris_baked:
        lines.append(mat)
        for p, n, (u, v) in verts:
            lines.append(
                f"0 {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f} {u:.6f} {v:.6f} 1 0 1.000000"
            )
    lines.append("end")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_static_idle_smd(path: Path) -> None:
    lines = [
        "version 1",
        "nodes",
        f'  0 "{EXPECTED_DEATHPOSE_BONE_NAME}" -1',
        "end",
        "skeleton",
        "time 0",
        "  0 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000",
        "end",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_deathpose_qc_text(
    bodypart_names: Sequence[str],
    cdmaterials: str,
    smd_prefix: str = "../shared/deathpose",
    extra_qc_lines: Sequence[str] | None = None,
) -> str:
    cd_use = cdmaterials if cdmaterials.endswith("/") else (cdmaterials + "/")
    lines = [
        f'$modelname "{DEATHPOSE_MDL_REL}"',
        "$staticprop",
        "",
    ]
    for bp_name in bodypart_names:
        lines.append(f'$body "{bp_name}" "{smd_prefix}/dp_{bp_name}.smd"')
    lines.extend([
        "",
        '$surfaceprop "flesh"',
        '$contents "solid"',
        "$ambientboost",
        "$mostlyopaque",
        f'$cdmaterials "{cd_use}"',
    ])
    if extra_qc_lines:
        lines.extend(extra_qc_lines)
    lines.extend([
        "",
        f'$sequence "ref" "{smd_prefix}/dp_ref.smd" fps 30',
    ])
    return "\n".join(lines) + "\n"


def assert_deathpose_qc_gates(
    qc_path: Path,
    bodypart_names: Sequence[str],
    mat_3p_rel: str,
    smd_prefix: str = "../shared/deathpose",
    forbidden_substring: str | None = None,
) -> None:
    txt = Path(qc_path).read_text(encoding="utf-8")
    low = txt.lower()
    if forbidden_substring:
        assert forbidden_substring.lower() not in low, f"Forbidden namespace {forbidden_substring!r} leaked in {qc_path.name}"
    cd_lines = [l.strip() for l in txt.splitlines() if l.strip().lower().startswith("$cdmaterials")]
    exp_cd = mat_3p_rel.rstrip("/\\")
    assert cd_lines == [f'$cdmaterials "{exp_cd}/"'], (qc_path.name, cd_lines, exp_cd)
    assert f'$modelname "{DEATHPOSE_MDL_REL}"' in txt
    assert "$staticprop" in low and "$mostlyopaque" in low
    body_cnt = sum(1 for l in txt.splitlines() if l.strip().lower().startswith("$body "))
    assert body_cnt == len(bodypart_names), (qc_path.name, body_cnt, len(bodypart_names))
    for bp_name in bodypart_names:
        smd_p = (Path(qc_path).parent / f"{smd_prefix}/dp_{bp_name}.smd").resolve()
        assert smd_p.is_file(), f"Missing deathpose SMD: {smd_p}"
    ref_p = (Path(qc_path).parent / f"{smd_prefix}/dp_ref.smd").resolve()
    assert ref_p.is_file(), f"Missing deathpose ref SMD: {ref_p}"


def build_deathpose_smds(
    proportions_smd: Path,
    bodypart_smds: Sequence[tuple[str, Path]],
    out_smd_dir: Path,
    joint_rot: Mapping[str, tuple[float, float, float]] | None = None,
    *,
    face_bp_name: str | None = "face",
    face_vta_path: Path | None = None,
    vta_frame_weights: Mapping[int, float] | None = None,
    ground_bp_names: Sequence[str] | None = None,
    soft_floor_bp_names: Sequence[str] = (),
    wall_clearance_x: float = 0.15,
    floor_clearance_z: float = 0.05,
    soft_floor_knee_z: float = 0.45,
    custom_delta_w: Mapping[str, np.ndarray] | None = None,
    custom_posed_w: Mapping[str, np.ndarray] | None = None,
    report_joints: Sequence[str] = (
        "ValveBiped.Bip01_Pelvis",
        "ValveBiped.Bip01_Head1",
        "ValveBiped.Bip01_L_Hand",
        "ValveBiped.Bip01_R_Hand",
        "ValveBiped.Bip01_L_Foot",
        "ValveBiped.Bip01_R_Foot",
    ),
    verbose: bool = True,
) -> dict[str, Any]:
    """
    跨角色一站式比尔尸体静态 SMD 烘焙器：
    1. 加载 proportions.smd 并硬校验全部 bp_*.smd 与其 0.0000" 绑定一致（彻底禁止误用 ref.smd）；
    2. 按 joint_rot 执行 MDL 空间 FK（或接收外部 Blender/动画烘焙的 custom_delta_w），叠加可选 VTA 闭眼/微笑表情；
    3. 以真实人体网格 (ground_bp_names) 精准接地、全网格贴近 x=0 背墙、对柔软布料 (soft_floor_bp_names) 做 C1 台面软托平；
    4. 施加 Rz(-90°) 逆旋转补偿 NekoMDL $staticprop，写出多 $body 静态 SMD 与 dp_ref.smd 至 out_smd_dir。
    """
    nodes_bind, world_bind = load_bind_skeleton_world(proportions_smd)
    max_bind_diff = assert_bind_skeleton_matches_meshes(world_bind, bodypart_smds, max_tol=1e-4)

    if custom_delta_w is not None:
        delta_w = dict(custom_delta_w)
        if custom_posed_w is not None:
            posed_w = dict(custom_posed_w)
        else:
            R4 = np.eye(4, dtype=np.float64)
            R4[:3, :3] = RZ_P90
            posed_w = {nm: delta_w[nm] @ (R4 @ world_bind[nm]) for _, nm, _ in nodes_bind}
    else:
        assert joint_rot is not None, "Must provide either joint_rot or custom_delta_w"
        _, posed_w, delta_w = eval_fk_mdl_space(nodes_bind, world_bind, joint_rot)

    vta_deltas: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray]] = {}
    if face_vta_path is not None and vta_frame_weights:
        vta_deltas = parse_vta_deltas(face_vta_path, vta_frame_weights)
        if verbose:
            print(f"  Loaded VTA expression deltas: {len(vta_deltas)} face verts")

    bp_baked_mdl: dict[str, list] = {}
    all_pts_mdl: list[np.ndarray] = []
    for bp_name, smd_p in bodypart_smds:
        smd_nodes, tris = parse_smd_triangles(smd_p)
        smd_id2nm = {bid: nm for bid, nm, _ in smd_nodes}
        d_by_id = {bid: delta_w[nm] for bid, nm in smd_id2nm.items()}

        baked_tris = []
        is_face = (face_bp_name is not None and bp_name == face_bp_name and bool(vta_deltas))
        for mat, verts in tris:
            bverts = []
            for p_smd, n_smd, uv, links in verts:
                p_use, n_use = p_smd, n_smd
                if is_face:
                    k = (round(float(p_smd[0]), 4), round(float(p_smd[1]), 4), round(float(p_smd[2]), 4))
                    if k in vta_deltas:
                        dp, dn = vta_deltas[k]
                        p_use = p_smd + dp
                        n_use = n_smd + dn

                p0_m = RZ_P90 @ p_use
                n0_m = RZ_P90 @ n_use
                p_acc = np.zeros(3, dtype=np.float64)
                n_acc = np.zeros(3, dtype=np.float64)
                for bid, w in links:
                    M = d_by_id[bid]
                    p_acc += w * (M[:3, :3] @ p0_m + M[:3, 3])
                    n_acc += w * (M[:3, :3] @ n0_m)
                nl = float(np.linalg.norm(n_acc))
                n_out = n_acc / nl if nl > 1e-10 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                bverts.append((p_acc, n_out, uv))
                all_pts_mdl.append(p_acc)
            baked_tris.append((mat, bverts))
        bp_baked_mdl[bp_name] = baked_tris

    # 精准落地与贴墙
    pts_arr = np.array(all_pts_mdl, dtype=np.float64)
    cur_xmin = float(pts_arr[:, 0].min())

    valid_ground_bps = [bp for bp in (ground_bp_names or ()) if bp in bp_baked_mdl]
    if valid_ground_bps:
        ground_z_vals = [p[2] for bp in valid_ground_bps for _, bvs in bp_baked_mdl[bp] for p, _, _ in bvs]
        cur_ground_zmin = float(min(ground_z_vals))
    else:
        cur_ground_zmin = float(pts_arr[:, 2].min())

    pel_y_cur = float(posed_w["ValveBiped.Bip01_Pelvis"][1, 3]) if "ValveBiped.Bip01_Pelvis" in posed_w else 0.0
    shift = np.array([wall_clearance_x - cur_xmin, -pel_y_cur, floor_clearance_z - cur_ground_zmin], dtype=np.float64)

    soft_set = set(soft_floor_bp_names)
    clamped_cnt = 0
    final_pts_list: list[np.ndarray] = []
    for bp_name, _ in bodypart_smds:
        new_tris = []
        apply_soft = bp_name in soft_set
        for mat, bverts in bp_baked_mdl[bp_name]:
            nbv = []
            for p_m, n_m, uv in bverts:
                p_sh = p_m + shift
                if apply_soft and p_sh[2] < soft_floor_knee_z:
                    p_sh = soft_floor_clamp(p_sh, floor_z=floor_clearance_z, knee_z=soft_floor_knee_z)
                    clamped_cnt += 1
                nbv.append((p_sh, n_m, uv))
                final_pts_list.append(p_sh)
            new_tris.append((mat, nbv))
        bp_baked_mdl[bp_name] = new_tris

    shifted_arr = np.array(final_pts_list, dtype=np.float64)
    joint_coords = {}
    for kn in report_joints:
        if kn in posed_w:
            jp = posed_w[kn][:3, 3] + shift
            joint_coords[kn] = [round(float(x), 3) for x in jp]

    if verbose:
        print(f"  Bind skeleton max_diff vs bp_*.smd: {max_bind_diff:.6f}\" (PASS)")
        print(f"  Soft-floor-supported cloth/acc corners: {clamped_cnt}")
        print("  Key joint world coords after grounding:")
        for kn, jp in joint_coords.items():
            print(f"    {kn:26s}: ({jp[0]:+6.2f}, {jp[1]:+6.2f}, {jp[2]:+6.2f})")
        print(
            f"  Posed MDL bbox: min={np.round(shifted_arr.min(axis=0), 2)}, "
            f"max={np.round(shifted_arr.max(axis=0), 2)}, "
            f"size={np.round(shifted_arr.max(axis=0) - shifted_arr.min(axis=0), 2)}"
        )
        print(
            f"  (Official Bill bbox ref: min={[round(float(x), 2) for x in OFFICIAL_BILL_BBOX_MIN]}, "
            f"max={[round(float(x), 2) for x in OFFICIAL_BILL_BBOX_MAX]})"
        )

    # 写出静态 SMD（施加 Rz(-90°) 抵消 NekoMDL $staticprop 的 Rz(+90°) 旋转）
    out_smd_dir = Path(out_smd_dir)
    if out_smd_dir.exists():
        shutil.rmtree(out_smd_dir)
    out_smd_dir.mkdir(parents=True, exist_ok=True)
    write_static_idle_smd(out_smd_dir / "dp_ref.smd")

    total_tris = 0
    for bp_name, _ in bodypart_smds:
        smd_tris = []
        for mat, bverts in bp_baked_mdl[bp_name]:
            sverts = [(RZ_M90 @ p_m, RZ_M90 @ n_m, uv) for p_m, n_m, uv in bverts]
            smd_tris.append((mat, sverts))
        total_tris += len(smd_tris)
        write_static_smd(out_smd_dir / f"dp_{bp_name}.smd", smd_tris)

    return {
        "max_bind_diff": round(max_bind_diff, 6),
        "vta_verts": len(vta_deltas),
        "soft_floor_clamped_corners": clamped_cnt,
        "total_tris": total_tris,
        "joint_coords": joint_coords,
        "posed_bbox_min": [round(float(x), 3) for x in shifted_arr.min(axis=0)],
        "posed_bbox_max": [round(float(x), 3) for x in shifted_arr.max(axis=0)],
        "posed_size": [round(float(x), 3) for x in (shifted_arr.max(axis=0) - shifted_arr.min(axis=0))],
    }


# ---------------------------------------------------------------------------
# 编译与离线二进制硬门禁（single/ 与 pack8/s1..s2 共用）
# ---------------------------------------------------------------------------
def compile_deathpose_qc(
    qc_path: Path,
    outdir: Path,
    log_path: Path | None = None,
    strip_legacy: bool = True,
) -> Path:
    qc_path = Path(qc_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [str(NEKOMDL), "-outdir", str(outdir), "-nowarnings", qc_path.name],
        cwd=str(qc_path.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(res.stdout + "\n" + res.stderr, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"NekoMDL failed for deathpose {qc_path} (rc={res.returncode})")
    if strip_legacy:
        dp_dir = outdir / "models" / Path(DEATHPOSE_MDL_REL).parent
        for ext in ("*.dx80.vtx", "*.sw.vtx"):
            for fp in dp_dir.glob(ext):
                fp.unlink()
    return outdir / "models" / DEATHPOSE_MDL_REL[:-4]


def verify_deathpose_mdl(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    tag: str,
    mat_3p_rel: str,
    *,
    expected_tris: int | None = None,
    require_wall_floor_clear: bool = True,
) -> dict[str, Any]:
    """比尔尸体离线二进制完整门禁（适用于单人调试与 pack8/s2 成品 VPK 解包验收）。"""
    info = inspect_mdl_bytes(mdl_b)
    vvd_chk = verify_vvd_bytes(vvd_b, info["checksum"])
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

    assert (mdl.header.checksum & 0xFFFFFFFF) == (vtx.header.checksum & 0xFFFFFFFF), (tag, "vtx checksum mismatch")
    assert len(mdl.bones) == EXPECTED_DEATHPOSE_BONES and mdl.bones[0].name == EXPECTED_DEATHPOSE_BONE_NAME, (
        tag, len(mdl.bones), [b.name for b in mdl.bones]
    )
    assert (mdl.header.flags & 0x10) == 0x10, f"{tag}: missing STATIC_PROP flag ({mdl.header.flags:#x})"
    seqs = [s[0] for s in info["sequences"]]
    assert seqs == ["ref"], (tag, seqs)
    assert vvd_chk["coincident_vertices_with_different_weights"] == 0, (tag, vvd_chk)
    cd_norm = [c.strip("/\\").replace("\\", "/").lower() for c in mdl.materials_paths]
    exp_mat = mat_3p_rel.strip("/\\").replace("\\", "/").lower()
    assert cd_norm == [exp_mat], (tag, cd_norm, exp_mat)

    tot_tris = sum(
        len(sg.indexes) // 3
        for bp in vtx.body_parts
        for m in bp.models
        for mesh in m.model_lods[0].meshes
        for sg in mesh.strip_groups
    )
    if expected_tris is not None:
        assert tot_tris == expected_tris, (tag, tot_tris, expected_tris)

    cpts = np.array(vvd.lod_data[0]["vertex"], dtype=np.float64)
    bb_min = [round(float(x), 3) for x in cpts.min(axis=0)]
    bb_max = [round(float(x), 3) for x in cpts.max(axis=0)]
    bb_sz = [round(float(x), 3) for x in (cpts.max(axis=0) - cpts.min(axis=0))]
    if require_wall_floor_clear:
        assert bb_min[0] >= 0.0 and bb_min[2] >= 0.0, (tag, "wall/floor penetration", bb_min)

    rep = {
        "model": f"models/{DEATHPOSE_MDL_REL}",
        "bones": len(mdl.bones),
        "bone_name": mdl.bones[0].name,
        "flags_hex": f"0x{mdl.header.flags:x}",
        "static_prop_flag": True,
        "sequences": seqs,
        "tris": tot_tris,
        "vvd_verts": vvd_chk["vertices"],
        "diff_w": 0,
        "cdmaterials": cd_norm,
        "compiled_bbox_min": bb_min,
        "compiled_bbox_max": bb_max,
        "compiled_size": bb_sz,
    }
    del mdl, vvd, vtx
    return rep


# ---------------------------------------------------------------------------
# 通用 Blender 5.x 6 宫格 + 10 英寸手部微距 4 宫格验收渲染器
# ---------------------------------------------------------------------------
def _run_blender_qa_worker(cfg_json_path: Path) -> None:
    import importlib.util
    import bpy
    from mathutils import Vector

    from config_8in1 import OfficialVpkLoader

    j = json.loads(Path(cfg_json_path).read_text(encoding="utf-8"))
    qa_helper_path = j.get("qa_helper_path")
    if qa_helper_path:
        qhp = Path(qa_helper_path)
        if str(qhp.parent) not in sys.path:
            sys.path.insert(0, str(qhp.parent))
        spec = importlib.util.spec_from_file_location("_dp_qa_helper", qhp)
        assert spec and spec.loader
        qah = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qah)
        sbq = qah.patch_sbq()
    else:
        import qa_render_kit as sbq  # noqa: E402

    mdl_stem = Path(j["mdl_stem"])
    roots = [Path(r) for r in j["material_roots"]]
    out_dir = Path(j["renders_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    lh = j.get("l_hand_pos") or [19.0, 5.5, 9.5]
    rh = j.get("r_hand_pos") or [19.4, -5.5, 11.5]
    hd = j.get("head_pos") or [7.0, -1.0, 23.0]

    def add_lights(center):
        for nm, loc, energy, sz in [
            ("Key", Vector((85.0, -55.0, 68.0)), 18000.0, 55.0),
            ("Fill", Vector((55.0, 75.0, 48.0)), 11000.0, 55.0),
            ("Rim", Vector((-45.0, 0.0, 52.0)), 10000.0, 50.0),
        ]:
            ld = bpy.data.lights.new(nm, type="AREA")
            ld.energy = energy
            ld.size = sz
            lo = bpy.data.objects.new(nm, ld)
            lo.location = loc
            lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)

    def make_ghost_mat():
        m = bpy.data.materials.new("Official_Bill_Ghost")
        m.surface_render_method = "BLENDED"
        m.use_backface_culling = False
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.15, 0.80, 1.0, 1.0)
        bsdf.inputs["Emission Color"].default_value = (0.15, 0.80, 1.0, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.25
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = 0.24
        nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        return m

    def add_wall_plane():
        bpy.ops.mesh.primitive_plane_add(size=70.0, location=(0.0, 0.0, 20.0), rotation=(0.0, 1.5707963, 0.0))
        wall = bpy.context.active_object
        m = bpy.data.materials.new("RefWallMat")
        m.surface_render_method = "BLENDED"
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.95, 0.55, 0.15, 1.0)
        bsdf.inputs["Emission Color"].default_value = (0.95, 0.55, 0.15, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.25
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = 0.28
        nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        wall.data.materials.append(m)

    m_mod = sbq.CompiledModel(mdl_stem)
    vpk = OfficialVpkLoader()
    k = f"models/{DEATHPOSE_MDL_REL}"
    _, rm = vpk.read(k)
    _, rv = vpk.read(k[:-4] + ".vvd")
    _, rx = vpk.read(k[:-4] + ".dx90.vtx")
    m_bill = sbq.CompiledModel.from_bytes(rm, rv, rx)

    shots = [
        ("01_front_posX",    (96.0,   0.0, 28.0), (18.0,  0.0, 14.0), 50.0, False, False),
        ("02_right_negY",    (22.0, -90.0, 22.0), (18.0,  0.0, 14.0), 48.0, False, True),
        ("03_left_posY",     (22.0,  90.0, 22.0), (18.0,  0.0, 14.0), 48.0, False, True),
        ("04_3q_closeup",    (70.0, -52.0, 36.0), (16.0, -1.0, 13.0), 52.0, False, False),
        ("05_face_upper",    (hd[0] + 31.0, hd[1] - 7.0, hd[2] - 1.0), (hd[0] + 3.0, hd[1], hd[2] - 2.5), 64.0, False, False),
        ("06_overlay_bill",  (68.0, -64.0, 38.0), (20.0,  0.0, 14.0), 48.0, True,  True),
    ]
    for tag, loc, tgt, lens, show_bill, show_wall in shots:
        scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=12)
        scene.view_settings.view_transform = "Standard"
        add_lights(Vector(tgt))
        sbq.add_ground_grid(80.0, 0.0)
        if show_wall:
            add_wall_plane()
        m_mod.spawn_to_blender(f"mod_{tag}", roots)
        if show_bill:
            before = set(bpy.data.objects)
            m_bill.spawn_to_blender(f"bill_{tag}", [], vpk_loader=vpk)
            ghost = make_ghost_mat()
            for o in bpy.data.objects:
                if o not in before and o.type == "MESH":
                    for i in range(len(o.material_slots)):
                        o.material_slots[i].material = ghost
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 10 英寸手臂/手指微距 4 宫格（按实测手腕坐标自动对焦！）
    hand_shots = [
        ("h1_left_arm_side",  (lh[0] + 3.0, lh[1] + 28.0, lh[2] + 6.5), (lh[0] - 6.0, lh[1] + 0.5, lh[2] + 2.5), 55.0),
        ("h2_left_hand_top",  (lh[0] + 10.0, lh[1] + 10.5, lh[2] + 9.5), (lh[0] + 1.5, lh[1], lh[2] - 1.0), 65.0),
        ("h3_right_arm_side", (rh[0] + 3.0, rh[1] - 28.0, rh[2] + 5.5), (rh[0] - 6.0, rh[1] - 0.5, rh[2] + 1.5), 55.0),
        ("h4_right_hand_top", (rh[0] + 10.0, rh[1] - 10.5, rh[2] + 9.5), (rh[0] + 1.5, rh[1], rh[2] - 1.0), 65.0),
    ]
    for tag, loc, tgt, lens in hand_shots:
        scene = sbq.reset_scene(520, 520, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=12)
        scene.view_settings.view_transform = "Standard"
        add_lights(Vector(tgt))
        m_mod.spawn_to_blender(tag, roots)
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)
    print("DEATHPOSE_KIT_QA_OK")


def render_deathpose_qa_suite(
    mdl_stem: Path,
    material_roots: Sequence[Path],
    out_qa_dir: Path,
    *,
    joint_coords: Mapping[str, Sequence[float]] | None = None,
    qa_helper_path: Path | None = None,
    blender_exe: Path = DEFAULT_BLENDER_EXE,
    prefix: str = "p5b",
) -> tuple[Path, Path]:
    """调用 Blender 5.x 渲染通用 6 宫格全身对照图与 4 宫格 10 英寸手臂/手指微距特写图，并返回两张拼图路径。"""
    from PIL import Image, ImageDraw, ImageFont

    out_qa_dir = Path(out_qa_dir)
    renders_dir = out_qa_dir / f"{prefix}_deathpose_renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    jc = joint_coords or {}
    cfg_json = renders_dir / "_render_cfg.json"
    cfg_json.write_text(json.dumps({
        "mdl_stem": str(Path(mdl_stem)),
        "material_roots": [str(Path(r)) for r in material_roots],
        "renders_dir": str(renders_dir),
        "qa_helper_path": str(Path(qa_helper_path)) if qa_helper_path else None,
        "l_hand_pos": list(jc["ValveBiped.Bip01_L_Hand"]) if "ValveBiped.Bip01_L_Hand" in jc else None,
        "r_hand_pos": list(jc["ValveBiped.Bip01_R_Hand"]) if "ValveBiped.Bip01_R_Hand" in jc else None,
        "head_pos": list(jc["ValveBiped.Bip01_Head1"]) if "ValveBiped.Bip01_Head1" in jc else None,
    }, indent=2), encoding="utf-8")

    cmd = [
        str(blender_exe), "-b", "--factory-startup", "-noaudio",
        "--python-exit-code", "1",
        "--python", str(Path(__file__).resolve()), "--", "--blender-qa", str(cfg_json),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or "DEATHPOSE_KIT_QA_OK" not in res.stdout:
        print(res.stdout[-2500:])
        print(res.stderr[-2500:])
        raise RuntimeError(f"Blender deathpose QA render failed (rc={res.returncode})")

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    except Exception:
        font = ImageFont.load_default()

    full_items = [
        ("01_front_posX.png",   "1. 正面 (+X 视角)"),
        ("02_right_negY.png",   "2. 右侧 + X=0背墙"),
        ("03_left_posY.png",    "3. 左侧 + X=0背墙"),
        ("04_3q_closeup.png",   "4. 右前 3/4 全身"),
        ("05_face_upper.png",   "5. 面部特写"),
        ("06_overlay_bill.png", "6. 与官方比尔青色幽灵叠合"),
    ]
    tw, th = 600, 600
    c_full = Image.new("RGB", (tw * 3, th * 2), (30, 34, 44))
    d_full = ImageDraw.Draw(c_full)
    for idx, (fn, title) in enumerate(full_items):
        im = Image.open(renders_dir / fn).convert("RGB").resize((tw, th))
        x, y = (idx % 3) * tw, (idx // 3) * th
        c_full.paste(im, (x, y))
        d_full.rectangle([x, y, x + tw, y + 34], fill=(22, 26, 36))
        d_full.text((x + 12, y + 5), title, fill=(240, 244, 250), font=font)
    full_p = out_qa_dir / f"{prefix}_deathpose_qa.png"
    c_full.save(full_p)

    hand_items = [
        ("h1_left_arm_side.png",  "1. 左臂与肘部微距 (纯单轴屈肘+VRD旋前)"),
        ("h2_left_hand_top.png",  "2. 左手与五指微距 (真实 proportions 轴心)"),
        ("h3_right_arm_side.png", "3. 右臂与肘部微距 (纯单轴屈肘+VRD旋前)"),
        ("h4_right_hand_top.png", "4. 右手与五指微距 (真实 proportions 轴心)"),
    ]
    hw, hh = 520, 520
    c_hand = Image.new("RGB", (hw * 2, hh * 2), (30, 34, 44))
    d_hand = ImageDraw.Draw(c_hand)
    for idx, (fn, title) in enumerate(hand_items):
        im = Image.open(renders_dir / fn).convert("RGB").resize((hw, hh))
        x, y = (idx % 2) * hw, (idx // 2) * hh
        c_hand.paste(im, (x, y))
        d_hand.rectangle([x, y, x + hw, y + 32], fill=(22, 26, 36))
        d_hand.text((x + 10, y + 5), title, fill=(240, 244, 250), font=font)
    hand_p = out_qa_dir / f"{prefix}_deathpose_hands_qa.png"
    c_hand.save(hand_p)
    return full_p, hand_p


if __name__ == "__main__":
    if "--blender-qa" in sys.argv:
        idx = sys.argv.index("--blender-qa")
        _run_blender_qa_worker(Path(sys.argv[idx + 1]))
