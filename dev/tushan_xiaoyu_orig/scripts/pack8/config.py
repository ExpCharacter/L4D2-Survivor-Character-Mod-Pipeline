# -*- coding: utf-8 -*-
"""
《蓝色星原：旅谣》原皮·涂山小玉 1转8 全角色套件配置（v1.1.0）。

严格遵循工作区技能 l4d2-character-mod-pipeline 规范：
- 仅复用单人实机母版 v1.0.1 冻结资产（1.0167x 对齐兔女郎身高、128 骨满配、R3 双层乳摇、加强护裙 VRD、
  65 骨 1P 完整大广袖+6 物理骨、Kotori 黄金大头占比 512 VGUI），严禁重跑 p1_build_3p / p5_build_1p_arms；
- 独立分包材质命名空间严格隔离：tushan_xiaoyu_orig_<role>（28 对两两 0 文件重叠）；
- 全 8 人整合包共享命名空间：tushan_xiaoyu_orig_all（大贴图仅存 1 份）；
- 发布至全新版本号目录 build/涂山小玉_原皮/1.1.0/（永不覆写 1.0.0 / 1.0.1 旧版本）。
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

# 显式加载 single/config.py 并确保 sys.modules["config"] 始终指向 single/config.py，避免与 pack8/config.py 撞名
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
QC_DIR = scfg.QC_DIR
QC_SPLIT_DIR = SOURCE_DIR / "qc_split"
QC_BUNDLE_DIR = SOURCE_DIR / "qc_bundle"
GAME_REMAKE_DIR = scfg.GAME_REMAKE_DIR

QA_SINGLE_DIR = scfg.QA_SINGLE_DIR
QA_PACK8_DIR = scfg.QA_DIR / "pack8"

BUILD_8IN1_DIR = PROJECT_ROOT / "build_pack8"
LOGS_8IN1_DIR = BUILD_8IN1_DIR / "logs"
SPLIT_WORK_DIR = BUILD_8IN1_DIR / "split_work"
BUNDLE_WORK_DIR = BUILD_8IN1_DIR / "bundle_work"
DELIVERY_SPLIT_DIR = BUILD_8IN1_DIR / "delivery_split"
DELIVERY_BUNDLE_DIR = BUILD_8IN1_DIR / "delivery_bundle"

DEV_SHARED_SEQUENCES = scfg.DEV_SHARED_SEQUENCES
SRC_ZIP_PATH = scfg.SRC_ZIP_PATH
L4D2_DIR = scfg.L4D2_DIR
BLENDER_EXE = scfg.BLENDER_EXE
NEKOMDL_EXE = NEKOMDL

# ---------------------------------------------------------------------------
# 发布版本号与命名（正式定型版从 1.0.0 开始，绝不覆盖旧版本）
# ---------------------------------------------------------------------------
RELEASE_VERSION = "1.0.0"
CHAR_CN_NAME = "涂山小玉_原皮"
RELEASE_DIR = WORKSPACE_ROOT / "build" / CHAR_CN_NAME / RELEASE_VERSION
BUNDLE_VPK_NAME = f"{CHAR_CN_NAME}_全8人完整版_{RELEASE_VERSION}.vpk"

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
# 材质隔离命名空间
# ---------------------------------------------------------------------------
MAT_PREFIX = "tushan_xiaoyu_orig"
OLD_MAT_3P = scfg.MAT_ROOT_3P  # models/survivors/tushan_xiaoyu_orig_zoey
OLD_MAT_1P = scfg.MAT_ROOT_1P  # models/weapons/arms/tushan_xiaoyu_orig_zoey


def new_mat_3p(mat_key: str) -> str:
    return f"models/survivors/{MAT_PREFIX}_{mat_key}"


def new_mat_1p(mat_key: str) -> str:
    return f"models/weapons/arms/{MAT_PREFIX}_{mat_key}"


# ---------------------------------------------------------------------------
# 1 转 8 冻结单人母版规格契约（v1.0.1 实测锁定）
# ---------------------------------------------------------------------------
POSE_MODE = scfg.POSE_MODE
ARM_DROP_DEG = scfg.ARM_DROP_DEG
MODEL_SCALE_3P = scfg.MODEL_SCALE_3P
FOOT_IK_TARGET_Z = scfg.FOOT_IK_TARGET_Z
FOOT_HELPER_NAMES = ("xy0_foot_l", "xy0_foot_r")

LIGHT_MODELS: dict[str, tuple[str, str]] = {
    "zoey": ("survivors/survivor_teenangst_light.mdl", "animation_teenangst_light.qci"),
    "francis": ("survivors/survivor_biker_light.mdl", "animation_biker_light.qci"),
}

EXPECTED_3P_BONES = 128
EXPECTED_LIGHT_BONES = 128
EXPECTED_3P_PROCTYPE = {0: 64, 2: 7, 5: 57}
EXPECTED_3P_JIGGLE_COUNT = 57
EXPECTED_3P_R3_BASE_BONES = ("xy0_breast_l_base", "xy0_breast_r_base")
EXPECTED_3P_ATTACHMENTS = 29
EXPECTED_3P_FLEX_CONTROLLERS = 59
EXPECTED_3P_FLEX_FRAMES = 22
EXPECTED_3P_MOUTH_COUNT = 1
EXPECTED_3P_VVD_VERTS = 53385
EXPECTED_3P_TRIS = 73349
EXPECTED_3P_EYE_POS = (0.0, 0.0, 60.0)
EXPECTED_3P_BODYPARTS: list[tuple[str, int]] = [
    ("face", 3768),
    ("hair_ear_tail", 25559),
    ("cloth_dress", 23374),
    ("body_props", 17674),
    ("translucent", 2974),
]
EXPECTED_IKAUTOPLAYLOCKS = [(2, 0.0, 1.0, 0), (3, 0.0, 1.0, 0)]
EXPECTED_LIGHT_SEQS = 11

EXPECTED_1P_BONES = 65
EXPECTED_1P_PROCTYPE = {0: 59, 5: 6}
EXPECTED_1P_JIGGLE_COUNT = 6
EXPECTED_1P_VVD_VERTS = 8466
EXPECTED_1P_TRIS = 13562

EXPECTED_3P_VMT_COUNT = 16
EXPECTED_3P_VTF_COUNT = 16
EXPECTED_1P_VMT_COUNT = 4
EXPECTED_1P_VTF_COUNT = 0

VGUI_SIZES = {
    "panel": (512, 512),
    "select": (512, 512),
    "incap": (512, 256),
}


def expected_total_seqs(spec: SurvivorSpec) -> int:
    return spec.expected_official_seqs + bseq.DANCE_ALIGN_PAD_COUNTS[spec.key] + 2


def addon_title_for(role_key: str | None) -> str:
    if role_key is None:
        return f"涂山小玉(原皮) - 全8人完整版 v{RELEASE_VERSION}"
    spec = SPEC_BY_KEY[role_key]
    return f"涂山小玉(原皮) - {spec.display_name} 独立分包 v{RELEASE_VERSION}"


def addon_tagline_for(role_key: str | None) -> str:
    if role_key is None:
        return "《蓝色星原：旅谣》原皮·涂山小玉 全8人生还者替换完整版（仅限个人自用）"
    return f"《蓝色星原：旅谣》原皮·涂山小玉 {ROLE_CN[role_key]} 独立分包（仅限个人自用）"


def addon_desc_for(role_key: str | None) -> str:
    base = (
        "【仅限本地个人自用，严禁公开发布与二次配布】《蓝色星原：旅谣》原皮·涂山小玉（Credits: 蓝色星原：旅谣/白泽）。"
        "1.0167x对齐兔女郎身高，128骨满配（64核心官骨+Remilia双骨足IK+加强护裙VRD+57物理骨含R3双层乳摇与前后双飘带[8+4]），"
        "方案A2全员616首舞蹈0偏移兼容，65骨1P完整和风大广袖+6根串联飘动物理骨，Kotori大头占比512 VGUI，16槽纯VertexLitGeneric零前置无损材质。"
    )
    if role_key is None:
        return f"一键替换全8名生还者（含Zoey与Francis过场_light，24组512 VGUI）。与独立分包互斥，请勿同时启用。{base}"
    return f"独立替换 {ROLE_CN[role_key]}（专属隔离材质目录，可与其他分包自由混搭；切勿与整合包同开）。{base}"


# 硬校验全部 9 个 VPK 文件名 GBK 长度 <= 60 字节
for _nm in [BUNDLE_VPK_NAME] + [split_vpk_name(s.key) for s in SURVIVORS]:
    _gbk = len(_nm.encode("gbk", errors="strict"))
    assert _gbk <= 60, f"VPK filename exceeds 60 GBK bytes: {_nm!r} ({_gbk}B)"
