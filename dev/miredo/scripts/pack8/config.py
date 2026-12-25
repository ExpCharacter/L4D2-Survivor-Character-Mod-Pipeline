# -*- coding: utf-8 -*-
"""
米蕾朵（Miredo v1.0.1, Original 原色）1 转 8 全生还者正式版套件配置（1.0.4）。

冻结单人母版契约（已通过 1P 小指/袖裂缝精修 + 3P 头发发尖活度 + 全向移动防暴起 VRD + 全向 32-trigger 无扭转抬手肩带 VRD 与前胸过渡权重精修 + 原厂 Bra_Hide=100 还原）：
- 3P：MODEL_SCALE_3P=1.22、标准 0.0° T-Pose + 16.5° 压肩、接地 0.02"、眼高 57.46"、
  Spine2 零权、128 骨 proctype={0:64, 2:16, 5:48}、5 块 133,184 面 / 92,194 VVD 顶 / 0 diff_w（原厂 ClothUnder.Bra_Hide=100 隐藏文胸与肩带，完整保留下半身内裤）、
  31 挂点（11 武器骨掌心对齐）、59 官控 (jaw_drop@42) + mouth=1 + 22 帧 VTA + 档位 A 干净闭颌、
  双骨足 IK (miredo_foot_l/r) + 双护披领全向无扭转 VRD (miredo_cape_l/r) + 8 链大蓬裙宽容差零暴起 VRD + 48 根全 0x0031 活跃物理骨；
- 1P：标准 Z-up 原生 59 骨、idle=0x0、0 禁用骨、裸手 1 级保形折痕 Loop 细分 + 指蹼回锚 + 腕部防反撬 +
  不透明柔白轻纱灯笼袖（0 Z-Write 自排序裂缝），42,658 面 / 24,438 VVD 顶 / 0 diff_w；
- 比尔牺牲静态尸体：namvet_deathpose.mdl（仅打入 Bill 独立分包与全 8 人整合包，其余 7 分包严格 0 泄漏）；
- 材质：零前置纯 VertexLitGeneric（3P 10 VMT / 10 VTF + 1P 3 VMT / 0 VTF，全无损 VTF 7.2，0 PBR，0 PCF）；
- VGUI：512 纯透明大头 HUD/大厅 + 512×256 倒地背影（全 10 级 Alpha 加权 Mipmap + 0x200C + $nolod 1）；
- 发布路径：build/米蕾朵/1.0.4/（永不覆写历史版本号，严禁自动写入游戏目录）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PACK8_DIR = Path(__file__).resolve().parent
SINGLE_DIR = PACK8_DIR.parent / "single"
PROJECT_ROOT = PACK8_DIR.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]

for p in (
    SINGLE_DIR,
    WORKSPACE_ROOT / "dev" / "shared" / "lib",
    WORKSPACE_ROOT / "tools",
    WORKSPACE_ROOT / "tools" / "_sourceio",
):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

# 显式加载 single/config.py 并确保 sys.modules["config"] 始终指向 single/config.py
_single_cfg_spec = importlib.util.spec_from_file_location("config", SINGLE_DIR / "config.py")
assert _single_cfg_spec and _single_cfg_spec.loader
scfg = importlib.util.module_from_spec(_single_cfg_spec)
sys.modules["config"] = scfg
_single_cfg_spec.loader.exec_module(scfg)  # noqa: E402

import build_sequence_qci as bseq  # noqa: E402
from config_8in1 import (  # noqa: E402
    NEKOMDL,
    OfficialVpkLoader,
    SURVIVORS,
    SurvivorSpec,
    VPK_EXE,
    inspect_mdl_bytes,
    read_vpk_index,
    read_vpk_payload,
)
from verify_8in1 import (  # noqa: E402
    inspect_jpeg_sof,
    verify_addon_metadata,
    verify_materials_reachable,
    verify_split_isolation,
    verify_vgui_entries,
    verify_vpk_integrity,
    verify_vvd_bytes,
)

# ---------------------------------------------------------------------------
# 路径配置
# ---------------------------------------------------------------------------
REFERENCES_DIR = scfg.REFERENCES_DIR
SOURCE_DIR = scfg.SOURCE_DIR
SHARED_DIR = scfg.SHARED_DIR
ARMS_DIR = SOURCE_DIR / "arms"
QC_DIR = scfg.QC_DIR
QC_SPLIT_DIR = SOURCE_DIR / "qc_split"
QC_BUNDLE_DIR = SOURCE_DIR / "qc_bundle"
GAME_REMAKE_DIR = scfg.GAME_REMAKE_DIR
ROLLBACK_DIR = scfg.ROLLBACK_DIR

QA_DIR = scfg.QA_DIR
QA_PACK8_DIR = scfg.QA_DIR / "pack8"

BUILD_8IN1_DIR = PROJECT_ROOT / "build_pack8"
LOGS_8IN1_DIR = BUILD_8IN1_DIR / "logs"
SPLIT_WORK_DIR = BUILD_8IN1_DIR / "split_work"
BUNDLE_WORK_DIR = BUILD_8IN1_DIR / "bundle_work"
DELIVERY_SPLIT_DIR = BUILD_8IN1_DIR / "delivery_split"
DELIVERY_BUNDLE_DIR = BUILD_8IN1_DIR / "delivery_bundle"

DEV_SHARED_SEQUENCES = scfg.DEV_SHARED_SEQUENCES
SOURCE_SHA256_JSON = scfg.SOURCE_SHA256_JSON
L4D2_DIR = scfg.L4D2_DIR
BLENDER_EXE = scfg.BLENDER_EXE
NEKOMDL_EXE = NEKOMDL

# ---------------------------------------------------------------------------
# 正式版 1.0.4 版本号与命名（严格遵守 SKILL 版本号铁律与 GBK <= 60B 红线）
# ---------------------------------------------------------------------------
RELEASE_VERSION = "1.0.4"
CHAR_CN_NAME = "米蕾朵"
RELEASE_DIR = WORKSPACE_ROOT / "build" / CHAR_CN_NAME / RELEASE_VERSION
BUNDLE_VPK_NAME = f"{CHAR_CN_NAME}_全8人完整版_{RELEASE_VERSION}.vpk"

ROLE_CN_SHORT: dict[str, str] = {
    "zoey": "佐伊",
    "bill": "比尔",
    "francis": "弗朗西斯",
    "louis": "路易斯",
    "rochelle": "罗谢尔",
    "nick": "尼克",
    "coach": "教练",
    "ellis": "埃利斯",
}

ROLE_CN: dict[str, str] = {
    "zoey": "佐伊 (Zoey)",
    "bill": "比尔 (Bill)",
    "francis": "弗朗西斯 (Francis)",
    "louis": "路易斯 (Louis)",
    "rochelle": "罗谢尔 (Rochelle)",
    "nick": "尼克 (Nick)",
    "coach": "教练 (Coach)",
    "ellis": "埃利斯 (Ellis)",
}

SPEC_BY_KEY: dict[str, SurvivorSpec] = {s.key: s for s in SURVIVORS}


def split_vpk_name(role_key: str) -> str:
    spec = SPEC_BY_KEY[role_key]
    return f"{CHAR_CN_NAME}_{spec.display_name}_{RELEASE_VERSION}.vpk"


# ---------------------------------------------------------------------------
# 材质隔离命名空间（miredo_<role> / miredo_all）
# ---------------------------------------------------------------------------
MAT_PREFIX = "miredo"
OLD_MAT_3P = scfg.MAT_ROOT_3P  # models/survivors/miredo_zoey
OLD_MAT_1P = scfg.MAT_ROOT_1P  # models/weapons/arms/miredo_zoey


def new_mat_3p(mat_key: str) -> str:
    return f"models/survivors/{MAT_PREFIX}_{mat_key}"


def new_mat_1p(mat_key: str) -> str:
    return f"models/weapons/arms/{MAT_PREFIX}_{mat_key}"


# ---------------------------------------------------------------------------
# 米蕾朵 1.0.0 冻结母版规格契约
# ---------------------------------------------------------------------------
MODEL_SCALE_3P = scfg.MODEL_SCALE_3P
POSE_MODE = scfg.POSE_MODE
ARM_DROP_DEG = scfg.ARM_DROP_DEG
CLAVICLE_DROP_DEG = scfg.CLAVICLE_DROP_DEG
FOOT_IK_TARGET_Z = scfg.FOOT_IK_TARGET_Z
FOOT_HELPER_NAMES = ("miredo_foot_l", "miredo_foot_r")
CAPE_HELPER_NAMES = ("miredo_cape_l", "miredo_cape_r", "miredo_cape_in_l", "miredo_cape_in_r")
SKIRT_VRD_ROOT_BONES = list(scfg.SKIRT_VRD_ROOT_BONES)
ALL_JIGGLE_BONES = list(scfg.ALL_JIGGLE_BONES)
CLEAN_JAW_CLOSE = scfg.CLEAN_JAW_CLOSE

LIGHT_MODELS: dict[str, tuple[str, str]] = {
    "zoey": ("survivors/survivor_teenangst_light.mdl", "animation_teenangst_light.qci"),
    "francis": ("survivors/survivor_biker_light.mdl", "animation_biker_light.qci"),
}

# 比尔牺牲静态尸体模型（仅打入 Bill 独立分包与含 Bill 的全 8 人整合包，其余 7 分包严格不含）
DEATHPOSE_ROLE_KEY = "bill"
DEATHPOSE_MDL_REL = "survivors/namvet/namvet_deathpose.mdl"
EXPECTED_DEATHPOSE_BONES = 1
EXPECTED_DEATHPOSE_TRIS = 133184

EXPECTED_3P_BONES = 128
EXPECTED_LIGHT_BONES = 128
EXPECTED_3P_PROCTYPE = {0: 64, 2: 18, 5: 46}
EXPECTED_3P_JIGGLE_COUNT = 46
EXPECTED_3P_ATTACHMENTS = 31
EXPECTED_3P_FLEX_CONTROLLERS = 59
EXPECTED_3P_FLEX_FRAMES = 22
EXPECTED_3P_MOUTH_COUNT = 1
EXPECTED_3P_VVD_VERTS = 92194
EXPECTED_3P_TRIS = 133184
EXPECTED_3P_EYE_POS = (0.0, 0.0, 57.46)
EXPECTED_3P_ZERO_SPINE_BONES = ("ValveBiped.Bip01_Spine2",)
EXPECTED_3P_BODYPARTS: list[tuple[str, int]] = [
    ("face", 7026),
    ("body_tights_under", 40794),
    ("dress_accessories", 37681),
    ("hair_ears_tail_hat", 39765),
    ("translucent_gauze", 7918),
]
EXPECTED_IKAUTOPLAYLOCKS = [(2, 0.0, 1.0, 0), (3, 0.0, 1.0, 0)]
EXPECTED_LIGHT_SEQS = 11

# 冻结 1P 手模规格契约
EXPECTED_1P_BONES = 59
EXPECTED_1P_PROCTYPE = {0: 59}
EXPECTED_1P_VVD_VERTS = 24438
EXPECTED_1P_TRIS = 42658

# 零前置纯 VertexLitGeneric 材质规格
EXPECTED_3P_VMT_COUNT = 10
EXPECTED_3P_VTF_COUNT = 10
EXPECTED_3P_SHADER_DIST = {"vertexlitgeneric": 10}
EXPECTED_1P_VMT_COUNT = 3
EXPECTED_1P_VTF_COUNT = 0
EXPECTED_1P_SHADER_DIST = {"vertexlitgeneric": 3}

VGUI_SIZES = {
    "panel": (512, 512),
    "select": (512, 512),
    "incap": (512, 256),
}

ADDON_AUTHOR = scfg.ADDON_AUTHOR


def expected_total_seqs(spec: SurvivorSpec) -> int:
    return spec.expected_official_seqs + bseq.DANCE_ALIGN_PAD_COUNTS[spec.key] + 2


def addon_title_for(role_key: str | None) -> str:
    if role_key is None:
        return f"{CHAR_CN_NAME}替换全8人"
    return f"{CHAR_CN_NAME}替换{ROLE_CN_SHORT[role_key]}"


def addon_desc_for(role_key: str | None) -> str:
    return f"{addon_title_for(role_key)}（原模型 © 仮想Voidcat，仅限本地自用）"


# 硬校验全部 9 个 VPK 文件名 GBK 长度 <= 60 字节
for _nm in [BUNDLE_VPK_NAME] + [split_vpk_name(s.key) for s in SURVIVORS]:
    _gbk = len(_nm.encode("gbk", errors="strict"))
    assert _gbk <= 60, f"VPK filename exceeds 60 GBK bytes: {_nm!r} ({_gbk}B)"
