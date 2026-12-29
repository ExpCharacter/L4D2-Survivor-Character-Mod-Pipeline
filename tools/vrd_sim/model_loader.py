# -*- coding: utf-8 -*-
"""
L4D2 VRD & Jigglebone 实时飘动模拟器 — 后端模型/贴图/动画解析模块
====================================================================
直接复用 tools/foot_ik_kit.py 的 1:1 Source 1
VPK/MDL/VVD/VTX/ANI/IK 管线，补充：
  - mstudiojigglebone_t 完整 140B 二进制结构体解析（严格对照 studio.h）
  - VMT -> $basetexture -> VTF RGBA PNG 解码与缓存
  - 骨骼语义自动分类（裙摆 VRD / 脚部 VRD / 前臂 VRD / 裙摆飘骨 / 头发飘骨 / 饰品）
  - 紧凑二进制网格缓冲 & 逐帧动画缓冲（已完成 a_proportions + Studio_SolveIK）
  - 内置合成诊断动画（大腿 0°~125° 匀速扫描 / 站蹲过渡 / 对称迈步 / 标准站姿）
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
import struct
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import foot_ik_kit as kit  # noqa: E402
from SourceIO.library.source1.mdl.v49 import mdl_file as _mdl_v49_mod  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vmt import VMT  # noqa: E402
from SourceIO.library.source1.vtf import load_texture  # noqa: E402
from SourceIO.library.source1.vtx.v7.vtx import Vtx  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

# 兼容带中文/非标准 $keyvalues 的第三方 MDL，防止 SourceIO KV 词法器因非 ASCII 字节中断读取
_OrigKVParser = _mdl_v49_mod.ValveKeyValueParser


class _SafeValveKeyValueParser(_OrigKVParser):
    def parse(self):
        try:
            return super().parse()
        except Exception:
            if hasattr(self, "_tree"):
                self._tree = {}
            return None


_mdl_v49_mod.ValveKeyValueParser = _SafeValveKeyValueParser

# VTFLib 底层为全局非线程安全 C 状态，所有 VTF 解码必须严格串行加锁！
_VTF_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# 一、工作区模型自动发现
# ---------------------------------------------------------------------------
def _first_match(directory: Path, pattern: str) -> Path | None:
    if not directory.exists():
        return None
    hits = sorted(directory.glob(pattern))
    return hits[0] if hits else None


def discover_workspace_models() -> list[dict[str, Any]]:
    """列出工作区全部主流交付 VPK 及对应的源码 .vrd / jigglebone.qci 路径。"""
    candidates = [
        {
            "key": "nocturne",
            "title": "暮紫夜曲 Miku (Nocturne 128b)",
            "vpk": WORKSPACE / "build" / "暮紫夜曲Miku" / "1.0.4" / "整合包" / "【求生之路2】暮紫夜曲Miku_全8人替换_1.0.4.vpk",
            "vpk_fallback": WORKSPACE / "build" / "暮紫夜曲Miku" / "1.0.4" / "独立分包" / "【求生之路2】暮紫夜曲Miku_佐伊替换_1.0.4.vpk",
            "mdl": "models/survivors/survivor_teenangst.mdl",
            "vrd": WORKSPACE / "dev" / "nocturne" / "source" / "shared" / "nocturne_correctives.vrd",
            "jiggle": WORKSPACE / "dev" / "nocturne" / "source" / "shared" / "jigglebone.qci",
        },
        {
            "key": "sugar",
            "title": "彩虹砂糖 Miku (Sugar 126b)",
            "vpk": WORKSPACE / "build" / "彩虹砂糖Miku" / "1.0.8" / "独立分包" / "彩虹砂糖Miku_佐伊.vpk",
            "vpk_fallback": WORKSPACE / "build" / "彩虹砂糖Miku" / "1.0.8" / "整合包" / "彩虹砂糖Miku_全8人完整版.vpk",
            "mdl": "models/survivors/survivor_teenangst.mdl",
            "vrd": WORKSPACE / "dev" / "sugar" / "source" / "shared" / "sugar_correctives.vrd",
            "jiggle": WORKSPACE / "dev" / "sugar" / "source" / "shared" / "jigglebone.qci",
        },
        {
            "key": "chiffon",
            "title": "Chiffon 春装 (128b)",
            "vpk": _first_match(WORKSPACE / "build" / "Chiffon春装" / "1.0.2" / "整合包", "*.vpk"),
            "mdl": "models/survivors/survivor_teenangst.mdl",
            "vrd": WORKSPACE / "dev" / "chiffon" / "source" / "shared" / "chiffon_correctives.vrd",
            "jiggle": WORKSPACE / "dev" / "chiffon" / "source" / "shared" / "jigglebone.qci",
        },
        {
            "key": "shinano_o2",
            "title": "璃纸鸢 服饰2 (Shinano O2 128b)",
            "vpk": _first_match(WORKSPACE / "build" / "诗乃Kotori_璃纸鸢2" / "1.0.2" / "整合包", "*.vpk"),
            "mdl": "models/survivors/survivor_teenangst.mdl",
            "vrd": WORKSPACE / "dev" / "shinano_outfit2" / "source" / "shared" / "shinano_correctives.vrd",
            "jiggle": WORKSPACE / "dev" / "shinano_outfit2" / "source" / "shared" / "jigglebone.qci",
        },
        {
            "key": "shinano_o1",
            "title": "璃纸鸢 服饰1 (Shinano O1 128b)",
            "vpk": _first_match(WORKSPACE / "build" / "璃纸鸢服饰1" / "1.0.2" / "整合包", "*.vpk"),
            "mdl": "models/survivors/survivor_teenangst.mdl",
            "vrd": WORKSPACE / "dev" / "shinano_outfit1" / "source" / "shared" / "shinano_correctives.vrd",
            "jiggle": WORKSPACE / "dev" / "shinano_outfit1" / "source" / "shared" / "jigglebone.qci",
        },
        {
            "key": "yunshang",
            "title": "云裳羽衣 Miku (Yunshang 128b)",
            "vpk": WORKSPACE / "build" / "云裳羽衣Miku" / "3.0.1" / "yunshang_miku_zoey_v3.0.1.vpk",
            "mdl": "models/survivors/survivor_teenangst.mdl",
            "vrd": WORKSPACE / "dev" / "yunshang" / "source" / "compile_301" / "miku_zoey.vrd",
            "jiggle": WORKSPACE / "dev" / "yunshang" / "source" / "jiggle_miku.qci",
        },
        {
            "key": "teto",
            "title": "重音 Teto SV (128b)",
            "vpk": _first_match(WORKSPACE / "build" / "重音Teto_SV" / "1.0.2" / "整合包", "*.vpk"),
            "mdl": "models/survivors/survivor_teenangst.mdl",
            "vrd": WORKSPACE / "dev" / "kasane_teto" / "source" / "shared" / "teto_correctives.vrd",
            "jiggle": WORKSPACE / "dev" / "kasane_teto" / "source" / "shared" / "jigglebone.qci",
        },
    ]

    # 额外探测外部参考模型（通过环境变量 VRD_SIM_REF_VPK 指定本地参考 .vpk 路径）
    ref_vpk_env = os.environ.get("VRD_SIM_REF_VPK", "").strip()
    ref_vpk = Path(ref_vpk_env) if ref_vpk_env else None
    if ref_vpk is not None and ref_vpk.exists():
        candidates.append({
            "key": "external_ref",
            "title": f"[参考对比] {ref_vpk.stem}",
            "vpk": ref_vpk,
            "mdl": "models/survivors/survivor_gambler.mdl",
            "vrd": None,
            "jiggle": None,
        })

    out = []
    for c in candidates:
        vp = c.get("vpk")
        if (vp is None or not Path(vp).exists()) and c.get("vpk_fallback"):
            vp = c["vpk_fallback"]
        if vp is None or not Path(vp).exists():
            continue
        vrd_p = c.get("vrd")
        jig_p = c.get("jiggle")
        out.append({
            "key": c["key"],
            "title": c["title"],
            "vpk": str(vp),
            "mdl": c["mdl"],
            "vrd": str(vrd_p) if (vrd_p and Path(vrd_p).exists()) else "",
            "jiggle": str(jig_p) if (jig_p and Path(jig_p).exists()) else "",
        })
    return out


# ---------------------------------------------------------------------------
# 二、mstudiojigglebone_t 完整解析（严格对照 Source SDK 2013 studio.h）
# ---------------------------------------------------------------------------
JIGGLE_FIELD_NAMES = [
    "flags",
    "length", "tipMass",
    "yawStiffness", "yawDamping",
    "pitchStiffness", "pitchDamping",
    "alongStiffness", "alongDamping",
    "angleLimit",
    "minYaw", "maxYaw", "yawFriction", "yawBounce",
    "minPitch", "maxPitch", "pitchFriction", "pitchBounce",
    "baseMass", "baseStiffness", "baseDamping",
    "baseMinLeft", "baseMaxLeft", "baseLeftFriction",
    "baseMinUp", "baseMaxUp", "baseUpFriction",
    "baseMinForward", "baseMaxForward", "baseForwardFriction",
    "boingImpactSpeed", "boingImpactAngle", "boingDampingRate",
    "boingFrequency", "boingAmplitude",
]


def parse_mdl_jigglebones(mdl_b: bytes, mdl: MdlV49) -> dict[int, dict[str, Any]]:
    """逐字节解析编译态 MDL 中全部 proctype == 5 的 mstudiojigglebone_t (140B)。"""
    out: dict[int, dict[str, Any]] = {}
    bone_base = mdl.header.bone_offset
    for bi, b in enumerate(mdl.bones):
        if int(b.procedural_rule_type) != 5:
            continue
        boff = bone_base + bi * 216
        proctype, procindex = struct.unpack_from("<2i", mdl_b, boff + 164)
        if proctype != 5 or procindex == 0:
            continue
        joff = boff + procindex
        if joff + 140 > len(mdl_b):
            continue
        vals = struct.unpack_from("<i34f", mdl_b, joff)
        d = {name: (int(v) if i == 0 else float(v)) for i, (name, v) in enumerate(zip(JIGGLE_FIELD_NAMES, vals))}
        # 角度字段在二进制中为弧度，顺便附带度数字段方便 UI 展示与编辑
        d["angleLimitDeg"] = math.degrees(d["angleLimit"])
        d["minYawDeg"] = math.degrees(d["minYaw"])
        d["maxYawDeg"] = math.degrees(d["maxYaw"])
        d["minPitchDeg"] = math.degrees(d["minPitch"])
        d["maxPitchDeg"] = math.degrees(d["maxPitch"])
        out[bi] = d
    return out


# ---------------------------------------------------------------------------
# 三、材质分类与 VRD / Jigglebone 语义自动分组
# ---------------------------------------------------------------------------
def classify_mat_role(mname: str) -> str:
    s = mname.lower()
    if any(k in s for k in ("eye", "lash", "brow", "face", "mouth", "teeth", "tongue")):
        return "face"
    if any(k in s for k in ("hair", "twin", "bang", "tail", "kami", "wig", "ahoge")):
        return "hair"
    if any(k in s for k in ("shoe", "boot", "heel", "sole", "kutsu", "sandal")):
        return "shoe"
    if any(k in s for k in ("skin", "body", "leg", "stocking", "socks", "tight", "hada", "flesh", "thigh", "arm")):
        return "skin"
    if any(k in s for k in ("skirt", "dress", "frill", "lace", "petal", "cloth", "coat", "robe", "ribbon", "bow", "sleeve", "apron", "cape")):
        return "skirt"
    return "other"


def classify_vrd_bone(bone_name: str, ctrl_name: str) -> str:
    bn = bone_name.lower()
    cn = ctrl_name.lower()
    if "thigh" in cn:
        return "skirt"
    if "foot" in cn or "ankle" in bn or "foot" in bn or "toe" in bn:
        return "foot"
    if "hand" in cn or "ulna" in bn or "wrist" in bn or "forearm" in bn:
        return "forearm"
    if any(k in bn for k in ("skirt", "dress", "sk", "coat", "robe", "cape")):
        return "skirt"
    return "other"


def classify_jiggle_group(
    bi: int,
    bones: list,
    vrd_categories: dict[int, str],
    rest_world: list[np.ndarray],
    pelvis_pos: np.ndarray,
) -> dict[str, Any]:
    """根据骨名、祖先 VRD 关系、链表深度与空间方位自动为 Jigglebone 归类分组。"""
    name = bones[bi].name
    low = name.lower()

    # 计算在连续 Jigglebone 链中的层级深度 (1 = 第1节/中段, 2 = 第2节/下摆, 3+ = 末端)
    depth = 1
    anc_vrd_cat = None
    anc_vrd_bi = -1
    cur = bones[bi].parent_bone_index
    while cur >= 0:
        if int(bones[cur].procedural_rule_type) == 5:
            depth += 1
        if anc_vrd_cat is None and cur in vrd_categories:
            anc_vrd_cat = vrd_categories[cur]
            anc_vrd_bi = cur
        cur = bones[cur].parent_bone_index

    # 主类别（backrib / monocle 等丝绸长飘带与挂饰归入 accessory，与裙摆独立分组）
    if any(k in low for k in ("backrib", "ribbon", "bow", "tie", "scarf", "sleeve", "cuff", "bell", "charm", "hat", "hood", "lace", "wing", "monocle")):
        category = "accessory"
    elif anc_vrd_cat == "skirt" or any(k in low for k in ("skirt", "dress", "sk", "frill", "apron", "coat", "cape", "gown", "petal", "hem")):
        category = "skirt"
    elif any(k in low for k in ("hair", "twin", "tail", "bang", "kami", "ahoge", "pony", "braid", "ear", "cat_")):
        category = "hair"
    elif any(k in low for k in ("breast", "boob", "bust", "chest", "oppai", "mune")):
        category = "chest"
    else:
        # 兜底按 Z 高度和名称判断：腰以下且挂在 Pelvis 附近多为裙摆/下摆
        pz = float(rest_world[bi][2, 3])
        if pz < float(pelvis_pos[2]) + 4.0 and pz > 8.0:
            category = "skirt"
        else:
            category = "other"

    # 相对骨盆的水平方位角（Source: -Y 为正面，+Y 为背面，+X 为左，-X 为右）
    rel = rest_world[bi][:3, 3] - pelvis_pos
    # front_score > 0 表示在正面（-Y 方向）
    front_y = -float(rel[1])
    side_x = float(rel[0])
    az_deg = math.degrees(math.atan2(side_x, front_y))  # 0=正前, +90=正左, -90=正右, ±180=正后

    if abs(az_deg) <= 38.0:
        zone = "front"
    elif abs(az_deg) <= 105.0:
        zone = "side"
    else:
        zone = "back"

    if side_x > 0.35:
        side = "L"
    elif side_x < -0.35:
        side = "R"
    else:
        side = "C"

    # 计算局部 Left(+X) / Up(+Y) 轴与水平径向朝外方向的点积，供前端全自动计算单向防回穿 yaw/pitch 限角
    W = rest_world[bi]
    out_xy = np.array([side_x, float(rel[1]), 0.0], dtype=np.float64)
    on = float(np.linalg.norm(out_xy))
    if on > 1e-4:
        out_xy /= on
    else:
        out_xy = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    out_left = float(np.dot(W[:3, 0], out_xy))
    out_up = float(np.dot(W[:3, 1], out_xy))

    return {
        "category": category,
        "depth": depth,
        "zone": zone,
        "side": side,
        "azimuthDeg": round(az_deg, 1),
        "ancestorVrdBone": anc_vrd_bi,
        "outwardLocal": [round(out_left, 4), round(out_up, 4)],
    }


def extract_skirt_lift_axis_pelvis(sim: kit.ModRigSim, bi: int) -> list[float]:
    """优先从原 MDL 最大外掀触发器提取外掀轴；若无则根据该骨在 Pelvis 空间的径向方向自动计算。"""
    q0 = sim.rest_local[bi][1]
    R0 = kit.quat_to_mat(q0)
    if bi in sim.vrd_rules:
        _, trigs = sim.vrd_rules[bi]
        best_a, best_dq = 0.0, None
        for _, _, _, qo in trigs:
            a = kit.q_angle_deg(q0, qo)
            if a > best_a:
                best_a = a
                best_dq = kit.mat_to_quat(kit.quat_to_mat(qo) @ R0.T)
        if best_dq is not None and best_a >= 3.0:
            if best_dq[0] < 0.0:
                best_dq = -best_dq
            ax = best_dq[1:]
            n = float(np.linalg.norm(ax))
            if n > 1e-8:
                return [float(x) for x in (ax / n)]

    # 回退：利用 Pelvis 局部空间中骨骼相对于骨盆中心的水平径向方向与向下向量的叉乘计算“向外掀”的旋转轴
    par = sim.bones[bi].parent_bone_index
    W_par = sim.rest_world[par] if par >= 0 else np.eye(4)
    p_pel = sim.rest_world[par][:3, 3] if par >= 0 else np.zeros(3)
    p_b = sim.rest_world[bi][:3, 3]
    radial_w = p_b - p_pel
    radial_w[2] = 0.0
    if float(np.linalg.norm(radial_w)) < 1e-4:
        radial_w = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        radial_w /= np.linalg.norm(radial_w)
    down_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    # 右手定则：使 down_w 向 radial_w 方向抬起的旋转轴 = down_w × radial_w
    axis_w = np.cross(down_w, radial_w)
    axis_w /= max(1e-8, float(np.linalg.norm(axis_w)))
    axis_pel = W_par[:3, :3].T @ axis_w
    axis_pel /= max(1e-8, float(np.linalg.norm(axis_pel)))
    return [float(x) for x in axis_pel]


# ---------------------------------------------------------------------------
# 四、完整已加载模型会话对象（缓存网格二进制、贴图、动画帧）
# ---------------------------------------------------------------------------
class LoadedModel:
    def __init__(
        self,
        model_id: str,
        title: str,
        source_path: str,
        mdl_rel: str,
        mdl_b: bytes,
        vvd_b: bytes,
        vtx_b: bytes,
        vpk_raw: bytes | None = None,
        vpk_idx: dict | None = None,
        vpk_path: Path | None = None,
        loose_root: Path | None = None,
        vrd_path: str = "",
        jiggle_path: str = "",
    ):
        self.model_id = model_id
        self.title = title
        self.source_path = source_path
        self.mdl_rel = mdl_rel
        self.mdl_b = mdl_b
        self.vvd_b = vvd_b
        self.vtx_b = vtx_b
        self.vpk_raw = vpk_raw
        self.vpk_idx = vpk_idx or {}
        self.vpk_path = vpk_path
        self.companion_vpks: list[tuple[Path, bytes, dict]] = []
        self.loose_root = loose_root
        self.vrd_path = vrd_path
        self.jiggle_path = jiggle_path

        self._init_companion_vpks()
        self.sim = kit.ModRigSim(title, mdl_b, vvd_b)
        self.jiggle_rules = parse_mdl_jigglebones(mdl_b, self.sim.mdl)
        self.texture_cache: dict[str, bytes | None] = {}
        self.anim_cache: dict[tuple[str, bool, int | None], dict[str, Any]] = {}

        # 构建材质元数据 + 紧凑二进制网格
        self.materials: list[dict[str, Any]] = []
        self.geometry_bytes: bytes = b""
        self.geometry_header: dict[str, Any] = {}
        self._build_materials_and_geometry()
        self.meta_payload = self._build_meta_payload()

    def _init_companion_vpks(self) -> None:
        """若主 VPK 是拆包（不含模型材质 VMT），自动只读挂载同目录材质前置包及配色子包首项。"""
        if self.vpk_path is None:
            return
        has_model_vmt = any(
            k.endswith(".vmt") and not k.startswith("materials/vgui/")
            for k in self.vpk_idx.keys()
        )
        if has_model_vmt:
            return
        parent = self.vpk_path.parent
        cands: list[Path] = []
        # 1. 同目录材质前置包（优先基础材质包）
        for p in sorted(parent.glob("*.vpk")):
            if p == self.vpk_path:
                continue
            low = p.name.lower()
            if any(k in low for k in ("材质", "material", "texture", "shared", "base", "common")):
                cands.append(p)
        # 2. 一级配色子目录（如 头发颜色/衣服颜色）各取第一个配色 VPK 兜底
        for sub in sorted(parent.iterdir()):
            if sub.is_dir() and any(k in sub.name.lower() for k in ("颜色", "color", "cloth", "hair", "tex", "mat")):
                sub_vpks = sorted(sub.glob("*.vpk"))
                if sub_vpks:
                    cands.append(sub_vpks[0])
        for cp in cands[:12]:
            try:
                craw, cidx = kit.read_vpk_index(cp)
                self.companion_vpks.append((cp, craw, cidx))
            except Exception:
                continue

    def _read_asset_bytes(self, rel_path: str) -> bytes | None:
        key = rel_path.replace("\\", "/").lstrip("/").lower()
        while "//" in key:
            key = key.replace("//", "/")
        if self.vpk_path is not None and self.vpk_raw is not None and key in self.vpk_idx:
            return kit.read_vpk_payload(self.vpk_path, self.vpk_raw, self.vpk_idx[key])
        for cp, craw, cidx in self.companion_vpks:
            if key in cidx:
                return kit.read_vpk_payload(cp, craw, cidx[key])
        if self.loose_root is not None:
            p = self.loose_root / key
            if p.exists():
                return p.read_bytes()
        return None

    def _resolve_vmt_for_material(self, mat_name: str) -> tuple[str | None, dict[str, Any]]:
        info = {"vmtPath": "", "baseTexture": "", "alphaTest": False, "translucent": False, "noCull": False, "hasTexture": False}
        clean_name = mat_name.replace("\\", "/").strip("/")
        search_paths = list(self.sim.mdl.materials_paths) + [""]
        for mp in search_paths:
            mp_clean = mp.replace("\\", "/").strip("/")
            cand = f"materials/{mp_clean}/{clean_name}.vmt" if mp_clean else f"materials/{clean_name}.vmt"
            vmt_b = self._read_asset_bytes(cand)
            if vmt_b is not None:
                info["vmtPath"] = cand.lower()
                try:
                    vmt = VMT(io.BytesIO(vmt_b), cand)
                    bt = vmt.get_string("$basetexture", "") or ""
                    info["baseTexture"] = bt.replace("\\", "/").strip("/")
                    info["alphaTest"] = bool(vmt.get_int("$alphatest", 0))
                    info["translucent"] = bool(vmt.get_int("$translucent", 0))
                    info["noCull"] = bool(vmt.get_int("$nocull", 0))
                except Exception:
                    pass
                # 兜底解析 Patch/insert 或非标准 VMT（如 Manuka 拆分材质包）
                if not info["baseTexture"]:
                    vmt_txt = vmt_b.decode("utf-8", errors="ignore")
                    vmt_txt = re.sub(r"//[^\n]*", "", vmt_txt)
                    m_bt = re.search(r'"?\$basetexture"?\s+"?([^"\s\}]+)"?', vmt_txt, re.IGNORECASE)
                    if m_bt:
                        info["baseTexture"] = m_bt.group(1).replace("\\", "/").strip("/")
                    if re.search(r'"?\$alphatest"?\s+"?1"?', vmt_txt, re.IGNORECASE):
                        info["alphaTest"] = True
                    if re.search(r'"?\$translucent"?\s+"?1"?', vmt_txt, re.IGNORECASE):
                        info["translucent"] = True
                    if re.search(r'"?\$nocull"?\s+"?1"?', vmt_txt, re.IGNORECASE):
                        info["noCull"] = True
                if info["baseTexture"]:
                    vtf_rel = f"materials/{info['baseTexture']}.vtf".lower()
                    if self._read_asset_bytes(vtf_rel) is not None:
                        info["hasTexture"] = True
                return cand.lower(), info
        return None, info

    def get_texture_png(self, mat_index: int) -> bytes | None:
        if mat_index < 0 or mat_index >= len(self.materials):
            return None
        bt = (self.materials[mat_index].get("baseTexture", "") or "").lower()
        if not bt:
            return None
        if bt in self.texture_cache:
            return self.texture_cache[bt]
        with _VTF_LOCK:
            if bt in self.texture_cache:
                return self.texture_cache[bt]
            vtf_b = self._read_asset_bytes(f"materials/{bt}.vtf")
            if vtf_b is None:
                self.texture_cache[bt] = None
                return None
            try:
                rgba, w, h = load_texture(io.BytesIO(vtf_b))
                rgba_copy = np.array(rgba, dtype=np.uint8, copy=True)
                img = Image.fromarray(rgba_copy, mode="RGBA")
                max_dim = 1024
                if w > max_dim or h > max_dim:
                    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="PNG", optimize=False)
                data = buf.getvalue()
                self.texture_cache[bt] = data
                return data
            except Exception:
                self.texture_cache[bt] = None
                return None

    def _build_materials_and_geometry(self) -> None:
        mdl = self.sim.mdl
        vtx = Vtx(ByteIO(self.vtx_b))
        vtx.read()
        mat_names = [m.name for m in mdl.materials]

        # 1. 解析 VVD LOD0 完整顶点数组（pos, norm, uv, bone_ids, weights）
        vvd_b = self.vvd_b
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
        n_verts = len(va)

        pos = np.ascontiguousarray(va["pos"], dtype="<f4")
        norm = np.ascontiguousarray(va["norm"], dtype="<f4")
        uv = np.ascontiguousarray(va["uv"], dtype="<f4")

        # 构造 4 分量 skinIndex (uint16) 和 skinWeight (float32)，严格按 nb 掩码并归一化
        skin_idx = np.zeros((n_verts, 4), dtype="<u2")
        skin_w = np.zeros((n_verts, 4), dtype="<f4")
        nb = va["nb"]
        b_raw = va["b"]
        w_raw = va["w"]
        for k in range(3):
            mask = k < nb
            skin_idx[mask, k] = b_raw[mask, k]
            skin_w[mask, k] = w_raw[mask, k]
        w_sum = skin_w.sum(axis=1, keepdims=True)
        nz = w_sum[:, 0] > 1e-6
        skin_w[nz] /= w_sum[nz]
        skin_w[~nz, 0] = 1.0

        # 2. 按材质收集三角面索引
        mat_tris_map: dict[int, list[np.ndarray]] = {}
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
                mi = int(mesh.material_index)
                for sg in vtx_mesh.strip_groups:
                    v_orig = sg.vertexes["original_mesh_vertex_index"].astype(np.int32)
                    tri_i = int(base_v) + v_orig[sg.indexes].reshape(-1, 3)
                    # Source VTX 绕序：反转 (i0, i2, i1) 以匹配右手系外法线 CCW
                    tri_ccw = tri_i[:, [0, 2, 1]]
                    mat_tris_map.setdefault(mi, []).append(tri_ccw)

        all_indices_list = []
        groups = []
        cur_offset = 0
        self.materials = []
        for mi in sorted(mat_tris_map.keys()):
            mname = mat_names[mi] if 0 <= mi < len(mat_names) else f"mat_{mi}"
            tris = np.vstack(mat_tris_map[mi]).astype("<u4")
            idx_count = int(tris.size)
            all_indices_list.append(tris.ravel())
            _, vmt_info = self._resolve_vmt_for_material(mname)
            mat_entry = {
                "index": len(self.materials),
                "mdlMatIndex": mi,
                "name": mname,
                "role": classify_mat_role(mname),
                "indexOffset": cur_offset,
                "indexCount": idx_count,
                **vmt_info,
            }
            self.materials.append(mat_entry)
            groups.append(mat_entry)
            cur_offset += idx_count

        indices = np.concatenate(all_indices_list) if all_indices_list else np.zeros(0, dtype="<u4")

        # 3. 打包紧凑二进制几何体：[magic 4B][nVerts 4B][nIndices 4B][reserved 4B] + pos + norm + uv + skinIdx + skinW + indices
        # 全程 4 字节对齐！
        header = struct.pack("<4s3I", b"LMG1", n_verts, int(indices.size), 0)
        self.geometry_bytes = b"".join([
            header,
            pos.tobytes(),
            norm.tobytes(),
            uv.tobytes(),
            skin_idx.tobytes(),
            skin_w.tobytes(),
            indices.tobytes(),
        ])
        self.geometry_header = {
            "vertexCount": n_verts,
            "indexCount": int(indices.size),
            "triangleCount": int(indices.size) // 3,
            "groups": groups,
        }

    def _build_meta_payload(self) -> dict[str, Any]:
        sim = self.sim
        pelvis_idx = sim.b_by_name.get("ValveBiped.Bip01_Pelvis", 0)
        pelvis_pos = sim.rest_world[pelvis_idx][:3, 3]

        # 1. 骨架完整信息
        bones_out = []
        for bi, b in enumerate(sim.bones):
            rp, rq = sim.rest_local[bi]
            # 4x4 invBind 按 Three.js 列主序输出（16 floats）
            ibm_col = sim.inv_bind[bi].T.ravel()
            rw_pos = sim.rest_world[bi][:3, 3]
            bones_out.append({
                "index": bi,
                "name": b.name,
                "parent": int(b.parent_bone_index),
                "proctype": int(b.procedural_rule_type),
                "restLocalPos": [float(x) for x in rp],
                "restLocalQuat": [float(x) for x in rq],  # [w, x, y, z]
                "restWorldPos": [float(x) for x in rw_pos],
                "invBindMatrixCol": [float(x) for x in ibm_col],
            })

        # 2. VRD 规则完整信息（附带语义分类、外掀轴、对称信息）
        vrd_categories: dict[int, str] = {}
        vrd_out = []
        for bi, (ctrl_bi, trigs) in sorted(sim.vrd_rules.items()):
            bname = sim.bones[bi].name
            cname = sim.bones[ctrl_bi].name
            par_bi = int(sim.bones[bi].parent_bone_index)
            par_name = sim.bones[par_bi].name if par_bi >= 0 else ""
            cat = classify_vrd_bone(bname, cname)
            vrd_categories[bi] = cat

            rel = sim.rest_world[bi][:3, 3] - pelvis_pos
            front_y = -float(rel[1])
            side_x = float(rel[0])
            az_deg = math.degrees(math.atan2(side_x, front_y))
            side = "L" if ("_l" in cname.lower() or side_x > 0.35) else ("R" if ("_r" in cname.lower() or side_x < -0.35) else "C")
            zone = "front" if abs(az_deg) <= 38.0 else ("side" if abs(az_deg) <= 105.0 else "back")

            trigs_out = []
            for inv_tol, qt, pt_v, qo in trigs:
                tol_deg = math.degrees(1.0 / inv_tol) if inv_tol > 1e-9 else 179.0
                et_deg = kit.quat_wxyz_to_euler_xyz_deg(qt)
                eo_deg = kit.quat_wxyz_to_euler_xyz_deg(qo)
                trigs_out.append({
                    "tolDeg": round(float(tol_deg), 4),
                    "qt": [float(x) for x in qt],
                    "qo": [float(x) for x in qo],
                    "pos": [float(x) for x in pt_v],
                    "etDeg": [round(float(x), 4) for x in et_deg],
                    "eoDeg": [round(float(x), 4) for x in eo_deg],
                })

            lift_axis = extract_skirt_lift_axis_pelvis(sim, bi) if cat == "skirt" else [1.0, 0.0, 0.0]
            # 计算静姿相对 Pelvis 的旋转是否已归零
            rest_angle_deg = kit.q_angle_deg(np.array([1.0, 0.0, 0.0, 0.0]), sim.rest_local[bi][1])
            vrd_out.append({
                "boneIndex": bi,
                "boneName": bname,
                "parentIndex": par_bi,
                "parentName": par_name,
                "ctrlIndex": int(ctrl_bi),
                "ctrlName": cname,
                "category": cat,
                "side": side,
                "zone": zone,
                "azimuthDeg": round(az_deg, 1),
                "restZeroed": rest_angle_deg < 0.5,
                "restLocalPos": [float(x) for x in sim.rest_local[bi][0]],
                "restLocalQuat": [float(x) for x in sim.rest_local[bi][1]],
                "ctrlRestQuat": [float(x) for x in sim.rest_local[ctrl_bi][1]],
                "liftAxisPelvis": lift_axis,
                "triggers": trigs_out,
            })

        # 3. Jigglebone 规则完整信息
        jiggle_out = []
        for bi, jp in sorted(self.jiggle_rules.items()):
            grp = classify_jiggle_group(bi, sim.bones, vrd_categories, sim.rest_world, pelvis_pos)
            jiggle_out.append({
                "boneIndex": bi,
                "boneName": sim.bones[bi].name,
                "parentIndex": int(sim.bones[bi].parent_bone_index),
                "parentName": sim.bones[sim.bones[bi].parent_bone_index].name if sim.bones[bi].parent_bone_index >= 0 else "",
                **grp,
                "params": jp,
            })

        # 计算左/右大腿、Pelvis 索引（供前端大腿角度仪表盘和 Manuka 4-trigger 生成器使用）
        key_bones = {
            "pelvis": pelvis_idx,
            "lThigh": sim.b_by_name.get("ValveBiped.Bip01_L_Thigh", -1),
            "rThigh": sim.b_by_name.get("ValveBiped.Bip01_R_Thigh", -1),
            "lCalf": sim.b_by_name.get("ValveBiped.Bip01_L_Calf", -1),
            "rCalf": sim.b_by_name.get("ValveBiped.Bip01_R_Calf", -1),
            "lFoot": sim.b_by_name.get("ValveBiped.Bip01_L_Foot", -1),
            "rFoot": sim.b_by_name.get("ValveBiped.Bip01_R_Foot", -1),
            "head": sim.b_by_name.get("ValveBiped.Bip01_Head1", -1),
        }

        return {
            "modelId": self.model_id,
            "title": self.title,
            "sourcePath": self.source_path,
            "mdlRel": self.mdl_rel,
            "vrdPath": self.vrd_path,
            "jigglePath": self.jiggle_path,
            "boneCount": len(sim.bones),
            "vrdCount": len(vrd_out),
            "jiggleCount": len(jiggle_out),
            "keyBones": key_bones,
            "bones": bones_out,
            "vrdRules": vrd_out,
            "jiggleRules": jiggle_out,
            "geometry": self.geometry_header,
        }

    # -----------------------------------------------------------------------
    # 五、动画逐帧预解算（Pass 1 动画+proportions + Pass 2 Studio_SolveIK）
    # -----------------------------------------------------------------------
    def _eval_base_pose_ik(
        self,
        anim_lib: kit.SourceAnimLibrary,
        anim_name: str,
        frame: int,
        use_ik: bool,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """执行与 remilia_foot_ik_kit.ModRigSim.eval_pose_full 完全一致的 Pass 1 + Pass 2，返回 (local_p, local_q)。"""
        sim = self.sim
        anim_loc = anim_lib.eval_local(anim_name, frame, undo_root_z90=True)
        local_p: list[np.ndarray] = []
        local_q: list[np.ndarray] = []
        q_undo = np.array([math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)], dtype=np.float64)
        R_undo = kit.quat_to_mat(q_undo)
        for i, b in enumerate(sim.bones):
            rp, rq = sim.rest_local[i]
            if b.name in anim_loc:
                ap, aq = anim_loc[b.name]
                dp, dq = sim.prop_delta.get(b.name, (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])))
                p_use = (ap + (R_undo @ dp)) if b.parent_bone_index < 0 else (ap + dp)
                q_use = kit.quat_mul(aq, dq)
                q_use /= np.linalg.norm(q_use)
                local_p.append(p_use)
                local_q.append(q_use)
            else:
                local_p.append(rp.copy())
                local_q.append(rq.copy())

        if not use_ik:
            return local_p, local_q

        # Pass 1 FK world
        world: list[np.ndarray] = [None] * len(sim.bones)  # type: ignore
        for i, b in enumerate(sim.bones):
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = kit.quat_to_mat(local_q[i])
            M[:3, 3] = local_p[i]
            world[i] = (world[b.parent_bone_index] @ M) if b.parent_bone_index >= 0 else M

        # Pass 2 Studio_SolveIK
        ik_targets = anim_lib.get_ik_self_targets(anim_name, frame, undo_root_z90=True)
        for side, cname in (("L", "lfoot"), ("R", "rfoot")):
            if cname not in ik_targets:
                continue
            i_thigh = sim.b_by_name.get(f"ValveBiped.Bip01_{side}_Thigh", -1)
            i_calf = sim.b_by_name.get(f"ValveBiped.Bip01_{side}_Calf", -1)
            i_real_foot = sim.b_by_name.get(f"ValveBiped.Bip01_{side}_Foot", -1)
            if i_thigh < 0 or i_calf < 0 or i_real_foot < 0:
                continue

            chain = sim.ik_chains.get(cname)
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

            cos_a = float(np.clip((d1 * d1 + d3 * d3 - d2 * d2) / max(1e-12, 2.0 * d1 * d3), -1.0, 1.0))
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
            M_thigh_new[:3, :3] = kit.rot_from_two_vecs(p_knee - p_thigh, p_knee_new - p_thigh) @ world[i_thigh][:3, :3]

            M_calf_mid = M_thigh_new @ (np.linalg.inv(world[i_thigh]) @ world[i_calf])
            p_end_mid = (M_calf_mid @ (np.linalg.inv(world[i_calf]) @ end_world_pre))[:3, 3]
            M_calf_new = M_calf_mid.copy()
            M_calf_new[:3, :3] = kit.rot_from_two_vecs(p_end_mid - p_knee_new, p_target - p_knee_new) @ M_calf_mid[:3, :3]

            R_foot_orig = world[i_real_foot][:3, :3].copy()
            world[i_thigh] = M_thigh_new
            world[i_calf] = M_calf_new

            p_idx_th = sim.bones[i_thigh].parent_bone_index
            local_q[i_thigh] = kit.mat_to_quat((np.linalg.inv(world[p_idx_th]) @ M_thigh_new)[:3, :3])
            local_q[i_calf] = kit.mat_to_quat((np.linalg.inv(M_thigh_new) @ M_calf_new)[:3, :3])

            if end_is_real_foot:
                local_q[i_real_foot] = kit.mat_to_quat((M_calf_new[:3, :3].T) @ R_foot_orig)

        return local_p, local_q

    def _build_synthetic_anim(self, synth_name: str, use_ik: bool) -> dict[str, Any]:
        """内置诊断级合成动画：精准扫描大腿 0°~125° 前抬、站蹲平滑过渡、对称大幅迈步、标准静立。"""
        sim = self.sim
        al = kit.get_anim_lib()
        n_bones = len(sim.bones)

        # 以真实站立持枪第 0 帧作为自然站姿基准（比纯 T-Pose 更贴近游戏！）
        stand_p, stand_q = self._eval_base_pose_ik(al, "a_TeenAngst_Shoot_Pistol_Standing", 0, use_ik=use_ik)

        i_pel = sim.b_by_name.get("ValveBiped.Bip01_Pelvis", 0)
        i_lt = sim.b_by_name.get("ValveBiped.Bip01_L_Thigh", -1)
        i_rt = sim.b_by_name.get("ValveBiped.Bip01_R_Thigh", -1)
        i_lc = sim.b_by_name.get("ValveBiped.Bip01_L_Calf", -1)
        i_rc = sim.b_by_name.get("ValveBiped.Bip01_R_Calf", -1)

        # 在 Pelvis 局部空间计算世界 +X（向人物左侧，右手定则绕 -X / +X 前抬大腿）的轴向
        W_pel = np.eye(4)
        W_pel[:3, :3] = kit.quat_to_mat(stand_q[i_pel])
        W_pel[:3, 3] = stand_p[i_pel]
        # 角色面向 -Y，头顶 +Z，左侧 +X。让下垂的大腿(-Z)朝前(-Y)抬起：
        # (-Z) 绕 (+X) 旋转 +90° 得到 (+Y)（向后）！绕 (-X) 旋转 +90° 得到 (-Y)（向前）！
        # 验证：Rx(a) * [0, 0, -1] = [0, sin(a), -cos(a)] -> a < 0 时 y < 0（向前 -Y）！
        # 所以向前抬腿的旋转轴是世界 -X，在 Pelvis 局部空间中为 W_pel^T @ [-1, 0, 0]。
        fwd_axis_pel = W_pel[:3, :3].T @ np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        fwd_axis_pel /= np.linalg.norm(fwd_axis_pel)
        # 侧向外展轴：左腿向外(+X)抬起 = (-Z) 绕 (+Y) 旋 +90° -> [ -sin, 0, -cos ] 错，Ry(a)*[0,0,-1] = [-sin(a), 0, -cos(a)]，故 a<0 => +X
        abd_l_axis_pel = W_pel[:3, :3].T @ np.array([0.0, -1.0, 0.0], dtype=np.float64)
        abd_l_axis_pel /= np.linalg.norm(abd_l_axis_pel)

        if synth_name == "SYNTH_BIND_POSE":
            frames = [(list(p for p, _ in sim.rest_local), list(q for _, q in sim.rest_local))]
            fps, speed = 30.0, 0.0
        elif synth_name == "SYNTH_STAND_IDLE":
            frames = [(stand_p, stand_q)]
            fps, speed = 30.0, 0.0
        elif synth_name in ("SYNTH_THIGH_SWEEP_L", "SYNTH_THIGH_SWEEP_BOTH"):
            n_f = 90
            frames = []
            for fi in range(n_f):
                # 0 -> 1 -> 0 三角平滑波，前抬 0° -> 125°
                phase = fi / n_f
                u = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)
                ang = 125.0 * u
                lp = [p.copy() for p in stand_p]
                lq = [q.copy() for q in stand_q]
                dq_lift = kit.axis_angle_to_q(fwd_axis_pel, ang)
                if i_lt >= 0:
                    lq[i_lt] = kit.quat_mul(dq_lift, stand_q[i_lt])
                    lq[i_lt] /= np.linalg.norm(lq[i_lt])
                if synth_name == "SYNTH_THIGH_SWEEP_BOTH" and i_rt >= 0:
                    lq[i_rt] = kit.quat_mul(dq_lift, stand_q[i_rt])
                    lq[i_rt] /= np.linalg.norm(lq[i_rt])
                frames.append((lp, lq))
            fps, speed = 30.0, 0.0
        elif synth_name == "SYNTH_STRIDE_SWING":
            # 左右腿交替大幅前抬 +55° / 后摆 -28°（专测走路连续丝滑度 & 后迈不误掀）
            n_f = 60
            frames = []
            for fi in range(n_f):
                s = math.sin(2.0 * math.pi * fi / n_f)
                ang_l = 55.0 * s if s >= 0 else 28.0 * s
                ang_r = -55.0 * s if s < 0 else -28.0 * s
                lp = [p.copy() for p in stand_p]
                lq = [q.copy() for q in stand_q]
                # 微微上下起伏模拟真实跑步骨盆弹跳
                lp[i_pel][2] += 1.4 * abs(math.cos(2.0 * math.pi * fi / n_f))
                if i_lt >= 0:
                    lq[i_lt] = kit.quat_mul(kit.axis_angle_to_q(fwd_axis_pel, ang_l), stand_q[i_lt])
                if i_rt >= 0:
                    lq[i_rt] = kit.quat_mul(kit.axis_angle_to_q(fwd_axis_pel, ang_r), stand_q[i_rt])
                frames.append((lp, lq))
            fps, speed = 30.0, 200.0
        elif synth_name == "SYNTH_CROUCH_TRANSITION":
            # 站立持枪 <-> 步枪下蹲 平滑 SLERP 往返
            cr_p, cr_q = self._eval_base_pose_ik(al, "a_TeenAngst_AimMatrix_Rifle_Crouching", 4, use_ik=use_ik)
            n_f = 72
            frames = []
            for fi in range(n_f):
                u = 0.5 - 0.5 * math.cos(2.0 * math.pi * fi / n_f)
                lp = []
                lq = []
                for bi in range(n_bones):
                    lp.append(stand_p[bi] * (1.0 - u) + cr_p[bi] * u)
                    q1, q2 = stand_q[bi], cr_q[bi]
                    if float(np.dot(q1, q2)) < 0.0:
                        q2 = -q2
                    qm = q1 * (1.0 - u) + q2 * u
                    qm /= max(1e-12, float(np.linalg.norm(qm)))
                    lq.append(qm)
                frames.append((lp, lq))
            fps, speed = 30.0, 0.0
        elif synth_name == "SYNTH_ABDUCT_TEST":
            # 双腿向两侧外展 0° -> 45°（专测中性锚点防误掀 & 分膝）
            n_f = 60
            frames = []
            for fi in range(n_f):
                u = 0.5 - 0.5 * math.cos(2.0 * math.pi * fi / n_f)
                ang = 45.0 * u
                lp = [p.copy() for p in stand_p]
                lq = [q.copy() for q in stand_q]
                if i_lt >= 0:
                    lq[i_lt] = kit.quat_mul(kit.axis_angle_to_q(abd_l_axis_pel, ang), stand_q[i_lt])
                if i_rt >= 0:
                    lq[i_rt] = kit.quat_mul(kit.axis_angle_to_q(abd_l_axis_pel, -ang), stand_q[i_rt])
                frames.append((lp, lq))
            fps, speed = 30.0, 0.0
        else:
            frames = [(stand_p, stand_q)]
            fps, speed = 30.0, 0.0

        return self._pack_anim_frames(synth_name, frames, fps, speed)

    def _pack_anim_frames(
        self,
        name: str,
        frames: list[tuple[list[np.ndarray], list[np.ndarray]]],
        fps: float,
        default_speed: float,
    ) -> dict[str, Any]:
        n_frames = len(frames)
        n_bones = len(self.sim.bones)
        arr = np.zeros((n_frames, n_bones, 7), dtype="<f4")
        for fi, (lp, lq) in enumerate(frames):
            for bi in range(n_bones):
                arr[fi, bi, 0:3] = lp[bi]
                arr[fi, bi, 3:7] = lq[bi]
        # 二进制头：[magic 4B="LMA1"][nFrames u32][nBones u32][fps f32][defaultSpeed f32]
        hdr = struct.pack("<4sIIff", b"LMA1", n_frames, n_bones, float(fps), float(default_speed))
        return {
            "name": name,
            "frameCount": n_frames,
            "boneCount": n_bones,
            "fps": float(fps),
            "defaultSpeed": float(default_speed),
            "bytes": hdr + arr.tobytes(),
        }

    def get_animation_binary(self, anim_name: str, use_ik: bool = True, fixed_frame: int | None = None) -> bytes:
        key = (anim_name, bool(use_ik), fixed_frame)
        if key in self.anim_cache:
            return self.anim_cache[key]["bytes"]

        if anim_name.startswith("SYNTH_"):
            res = self._build_synthetic_anim(anim_name, use_ik=use_ik)
            self.anim_cache[key] = res
            return res["bytes"]

        al = kit.get_anim_lib()
        if anim_name not in al.descs:
            raise KeyError(f"Animation not found: {anim_name}")
        ad = al.descs[anim_name]
        fps = float(getattr(ad, "fps", 30.0) or 30.0)
        n_total = max(1, int(ad.frame_count))

        # 判断默认移动速度（Source inch/s，供跑步机模拟真实奔跑风阻/惯性）
        low = anim_name.lower()
        if "run" in low and "crouch" not in low:
            default_speed = 220.0
        elif "crouchwalk" in low:
            default_speed = 75.0
        elif "walk" in low or "limp" in low:
            default_speed = 88.0
        elif "jump" in low:
            default_speed = 180.0
        else:
            default_speed = 0.0

        if fixed_frame is not None:
            f_idx = max(0, min(int(fixed_frame), n_total - 1))
            frame_indices = [f_idx]
        else:
            # 防止极长动作（如 242 帧 AimMatrix）传输过大，若 > 120 帧自动抽样或截断
            if n_total > 120:
                step = max(1, n_total // 90)
                frame_indices = list(range(0, n_total, step))
                fps = fps / step
            else:
                frame_indices = list(range(n_total))

        frames = [self._eval_base_pose_ik(al, anim_name, f, use_ik=use_ik) for f in frame_indices]
        res = self._pack_anim_frames(anim_name, frames, fps, default_speed)
        self.anim_cache[key] = res
        return res["bytes"]


# ---------------------------------------------------------------------------
# 六、模型加载入口与动作目录
# ---------------------------------------------------------------------------
def get_curated_animations() -> dict[str, Any]:
    """返回精选常用调参动作 + 全量 anim_teenangst 搜索列表。"""
    al = kit.get_anim_lib()
    curated = [
        {
            "group": "⭐ 推荐步态与惯性飘动测试",
            "items": [
                {"id": "a_RunN_Rifle", "label": "前进跑步 (RunN_Rifle)", "frame": None, "desc": "最常用！默认附带 220 in/s 奔跑位移，最直观测试裙摆挤开+飘动波浪"},
                {"id": "a_WalkN_Rifle", "label": "前进慢走 (WalkN_Rifle)", "frame": None, "desc": "小步幅连续过渡，检验 VRD 是否有台阶抖动"},
                {"id": "a_CrouchWalkN_Rifle", "label": "前进蹲走 (CrouchWalkN_Rifle)", "frame": None, "desc": "高危穿模动作！实时检查蹲走裙摆防穿模与轻盈感"},
                {"id": "a_RunNE", "label": "斜前跑 (RunNE)", "frame": None, "desc": "测试侧向/斜向奔跑裙摆甩动"},
                {"id": "a_RunS", "label": "倒退跑 (RunS)", "frame": None, "desc": "测试后迈腿时前裙是否误掀、后裙是否穿模"},
                {"id": "a_RunE", "label": "横移右跑 (RunE)", "frame": None, "desc": "测试侧片裙摆横向摆动"},
                {"id": "a_Jump_N_Rifle", "label": "前跳落地 (Jump_N_Rifle)", "frame": None, "desc": "大幅滞空与落地惯性冲击测试"},
                {"id": "a_LimpWalkN_Rifle", "label": "红血跛行 (LimpWalkN_Rifle)", "frame": None, "desc": "不对称步态测试"},
            ],
        },
        {
            "group": "🔍 静态/极限下蹲穿模体检姿态",
            "items": [
                {"id": "a_TeenAngst_Shoot_Pistol_Standing", "label": "站立持枪 (StandPistol f=0)", "frame": 0, "desc": "检验站立静止 0 乱翘、裙摆自然垂落"},
                {"id": "a_TeenAngst_AimMatrix_Rifle_Standing_Calm", "label": "安全屋站立 (CalmRifle f=0)", "frame": 0, "desc": "站立静姿美观度检查"},
                {"id": "a_TeenAngst_AimMatrix_Rifle_Crouching", "label": "步枪下蹲 (CrouchRifle f=4)", "frame": 4, "desc": "髋角 ~90° 常规下蹲，VRD 核心甜区"},
                {"id": "a_TeenAngst_AimMatrix_Pistol_Crouching", "label": "手枪极限蹲 (CrouchPistol f=4)", "frame": 4, "desc": "髋角 ~130° 最强穿模压力姿态！"},
                {"id": "a_Ladder_Ascend", "label": "爬梯子 (Ladder_Ascend)", "frame": None, "desc": "双腿交替高抬测试"},
            ],
        },
        {
            "group": "🧪 诊断级合成测试动画（专治 VRD 调参）",
            "items": [
                {"id": "SYNTH_THIGH_SWEEP_L", "label": "左大腿 0°→125° 匀速前抬扫描", "frame": None, "desc": "神技！逐度看裙摆从 0° 到 125° 掀开曲线是否丝滑、哪一度开始穿模"},
                {"id": "SYNTH_THIGH_SWEEP_BOTH", "label": "双大腿 0°→125° 同步前抬扫描", "frame": None, "desc": "同时检验左右对称性"},
                {"id": "SYNTH_CROUCH_TRANSITION", "label": "站立 ↔ 步枪下蹲 平滑循环", "frame": None, "desc": "直观观察蹲起瞬间 VRD 掀起与 Jiggle 回弹"},
                {"id": "SYNTH_STRIDE_SWING", "label": "标准大幅迈步摆腿 (前55°/后28°)", "frame": None, "desc": "同时测前掀幅度与后迈零误掀"},
                {"id": "SYNTH_ABDUCT_TEST", "label": "双腿外展 0°→45° 分腿测试", "frame": None, "desc": "检验中性锚点能否压住分腿误掀"},
                {"id": "SYNTH_STAND_IDLE", "label": "纯站立（配合鼠标甩动/风力测试）", "frame": None, "desc": "方便拖鼠标甩角色、吹风、调重力 tip_mass"},
                {"id": "SYNTH_BIND_POSE", "label": "原始绑定静姿 (Bind Pose)", "frame": None, "desc": "无任何动画叠加的模型原始静姿"},
            ],
        },
    ]

    # 过滤掉极少见找不到的名称
    for grp in curated:
        grp["items"] = [it for it in grp["items"] if it["id"].startswith("SYNTH_") or it["id"] in al.descs]

    all_names = sorted(
        k for k in al.descs.keys()
        if not k.startswith("@") and "_down_" not in k and "_up_" not in k and "_mid_" not in k
    )
    return {"curated": curated, "all": all_names, "totalCount": len(al.descs)}


def list_mdls_in_vpk(vpk_path: Path) -> list[str]:
    _, idx = kit.read_vpk_index(vpk_path)
    mdls = sorted(k for k in idx.keys() if k.endswith(".mdl"))
    # 把第三人称角色模型排在最前
    mdls.sort(key=lambda k: (0 if ("survivor_" in k and "v_" not in k and "light" not in k) else 1, k))
    return mdls


def load_model_from_vpk(
    vpk_path: Path,
    mdl_rel: str | None = None,
    title: str | None = None,
    vrd_path: str = "",
    jiggle_path: str = "",
) -> LoadedModel:
    if not vpk_path.exists():
        raise FileNotFoundError(f"VPK not found: {vpk_path}")
    raw, idx = kit.read_vpk_index(vpk_path)
    if not mdl_rel or mdl_rel.lower() not in idx:
        mdls = list_mdls_in_vpk(vpk_path)
        if not mdls:
            raise ValueError(f"No .mdl found in VPK: {vpk_path}")
        mdl_rel = next((m for m in mdls if "teenangst" in m), mdls[0])
    mkey = mdl_rel.lower()
    base = mkey[:-4]
    vvd_key = base + ".vvd"
    vtx_key = base + ".dx90.vtx"
    if vtx_key not in idx:
        vtx_key = next((k for k in idx.keys() if k.startswith(base) and k.endswith(".vtx")), "")
    if vvd_key not in idx or not vtx_key:
        raise ValueError(f"Missing .vvd or .vtx for {mkey} in {vpk_path}")

    mdl_b = kit.read_vpk_payload(vpk_path, raw, idx[mkey])
    vvd_b = kit.read_vpk_payload(vpk_path, raw, idx[vvd_key])
    vtx_b = kit.read_vpk_payload(vpk_path, raw, idx[vtx_key])

    mid = hashlib.md5(f"{vpk_path.resolve()}|{mkey}".encode("utf-8")).hexdigest()[:12]
    return LoadedModel(
        model_id=mid,
        title=title or f"{vpk_path.stem} ({Path(mkey).stem})",
        source_path=str(vpk_path),
        mdl_rel=mkey,
        mdl_b=mdl_b,
        vvd_b=vvd_b,
        vtx_b=vtx_b,
        vpk_raw=raw,
        vpk_idx=idx,
        vpk_path=vpk_path,
        vrd_path=vrd_path,
        jiggle_path=jiggle_path,
    )


def load_model_from_loose_mdl(mdl_path: Path, vrd_path: str = "", jiggle_path: str = "") -> LoadedModel:
    if not mdl_path.exists():
        raise FileNotFoundError(f"MDL not found: {mdl_path}")
    vvd_path = mdl_path.with_suffix(".vvd")
    vtx_path = mdl_path.with_suffix(".dx90.vtx")
    if not vtx_path.exists():
        vtx_path = mdl_path.with_suffix(".vtx")
    if not vvd_path.exists() or not vtx_path.exists():
        raise FileNotFoundError(f"Companion .vvd / .dx90.vtx not found beside {mdl_path}")

    # 向上推断资源根目录（包含 materials/ 的目录）
    loose_root = mdl_path.parent
    for p in mdl_path.parents:
        if (p / "materials").exists():
            loose_root = p
            break

    mid = hashlib.md5(str(mdl_path.resolve()).encode("utf-8")).hexdigest()[:12]
    return LoadedModel(
        model_id=mid,
        title=f"[散装MDL] {mdl_path.stem}",
        source_path=str(mdl_path),
        mdl_rel=mdl_path.name,
        mdl_b=mdl_path.read_bytes(),
        vvd_b=vvd_path.read_bytes(),
        vtx_b=vtx_path.read_bytes(),
        loose_root=loose_root,
        vrd_path=vrd_path,
        jiggle_path=jiggle_path,
    )
