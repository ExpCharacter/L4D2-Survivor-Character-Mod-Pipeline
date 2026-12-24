# -*- coding: utf-8 -*-
"""
《极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依》（Ver 1.0.3，单人路易斯版 v1.0.5 实机验收底座）1转8 全角色包工程总配置。
严格约束：
- 仅限本地个人自用（严格遵守原目录 Credits.txt 借物边界，严禁公开发布/二次配布/商用）；
- 只读引用 luotianyi_louis_remake/、sugar_8in1_remake/ 与官方 L4D2 资产，严禁修改任何只读目录与游戏目录；
- 100% 继承单人路易斯版 v1.0.5 全部实机验收成果：
  * 1.11x 黄金比例尺（鞋底接地 z_min = 0.02"，眼高 60.71"）；
  * 128 骨满编体系 proctype={0:64, 2:11, 5:53}：68 精简 ValveBiped（Pelvis 居中倒地修复 + 6 挂点精确转挂）
    + 2 根 Remilia 双骨足部 IK Helper (lty_foot_l/r) + 4 根前臂旋前 VRD
    + Manuka 式前 3 链局部前向拱门 (00/01/09) & 前侧 2 链 24° 柔随隐形侧膨微撑 (02/08) VRD
    + 53 根锁长 0x0031 物理骨（含内裙 [19] 分段贴合 + 腰下 Pelvis 释放 0 穿模三层大蓬裙、双马尾、长鬓发、前刘海、
      后背/脖颈对称丝带、100% 原比例精灵大翅膀、3 只空中浮蝶、腕垂丝带）；
  * ikautoplaylock 0 1 倒地腿部防扭曲修复；
  * 6-BodyPart 零减面 118,943 编译有效三角面 / 94,102 VVD 顶点 / 0 权重分歧、59 官控 (jaw_drop@42) + mouth 0 + 22 帧纯净 VTA；
  * 1P 63 骨全细节手模（官方 dlc2 原生 59 骨 + 4 根左右手腕双条垂丝带双节锁长物理骨 0x0031，idle=0x0，14,086 三角面）；
  * 纯 VertexLitGeneric 零前置无损材质（3P 25 VMT 全含 $nodecal 1 + 21 无损 VTF；1P 5 VMT 零冗余复用同包 3P VTF）；
- 8 个独立分包材质路径按角色严格隔离，28 对分包两两 100% 严格零文件重叠；
- addonTitle 与 addonDescription 参考砂糖（彩虹砂糖Miku）极简清晰规范。
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _resolve_external_path(env_vars: tuple[str, ...], steam_rel: str, exe_name: str | None = None) -> Path:
    """按 环境变量 -> PATH -> 常见 Steam 库目录 顺序解析外部工具/游戏路径。"""
    for env_var in env_vars:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            return Path(env_val)
    if exe_name:
        found = shutil.which(exe_name)
        if found:
            return Path(found)
    steam_roots = [
        Path(r"C:\Program Files (x86)\Steam"),
        Path(r"C:\Program Files\Steam"),
        Path(r"C:\SteamLibrary"),
        Path(r"D:\SteamLibrary"),
        Path(r"E:\SteamLibrary"),
    ]
    for root in steam_roots:
        cand = root / "steamapps" / "common" / steam_rel
        if cand.exists():
            return cand
    return steam_roots[0] / "steamapps" / "common" / steam_rel

# ---------------------------------------------------------------------------
# 工程目录（独立新建 luotianyi_8in1_remake）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCES_DIR = PROJECT_ROOT / "references"
SOURCE_DIR = PROJECT_ROOT / "source"
SHARED_DIR = SOURCE_DIR / "shared"
QC_DIR = SOURCE_DIR / "qc"
QC_BUNDLE_DIR = SOURCE_DIR / "qc_bundle"
QC_SPLIT_DIR = SOURCE_DIR / "qc_split"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
BUILD_DIR = PROJECT_ROOT / "build"
MAT_MASTER_DIR = BUILD_DIR / "materials_master"
BUNDLE_WORK_DIR = BUILD_DIR / "bundle_work"
SPLIT_WORK_DIR = BUILD_DIR / "split_work"
DELIVERY_DIR = PROJECT_ROOT / "delivery"
DELIVERY_BUNDLE_DIR = DELIVERY_DIR / "bundle"
DELIVERY_SPLIT_DIR = DELIVERY_DIR / "split"
QA_DIR = PROJECT_ROOT / "qa"

RELEASE_VERSION = "1.0.0"
WORKSPACE_ROOT = PROJECT_ROOT.parent
RELEASE_DIR = PROJECT_ROOT.parents[1] / "build" / "极昼星蝶洛天依" / RELEASE_VERSION

# 只读参考工程与固定工具链
LOUIS_ROOT = Path(os.environ.get("LTY_LOUIS_ROOT", str(PROJECT_ROOT)))
SUGAR_ROOT = Path(os.environ.get("LTY_SUGAR_ROOT", str(WORKSPACE_ROOT / "sugar")))
DEV_SHARED_LIB = WORKSPACE_ROOT / "shared" / "lib"
TOOLS_DIR = PROJECT_ROOT.parents[1] / "tools"
SOURCEIO_PARENT = Path(os.environ.get("LTY_SOURCEIO_PARENT", str(TOOLS_DIR / "_sourceio")))

HOST_PYTHON = Path(os.environ.get("LTY_HOST_PYTHON", str(TOOLS_DIR / "python" / "python.exe")))
MOD_BUILDER_LIB = Path(os.environ.get("LTY_MOD_BUILDER_LIB", str(TOOLS_DIR / "lib")))
NEKOMDL_EXE = Path(os.environ.get("LTY_NEKOMDL_EXE", str(TOOLS_DIR / "nekomdl-v2.3.0" / "nekomdl.exe")))
BLENDER_EXE = _resolve_external_path(("LTY_BLENDER_EXE", "BLENDER_EXE"), r"Blender\blender.exe", exe_name="blender")
L4D2_DIR = _resolve_external_path(("LTY_L4D2_DIR", "L4D2_ROOT"), "Left 4 Dead 2")
VPK_EXE = L4D2_DIR / "bin" / "vpk.exe"

for _p in (str(DEV_SHARED_LIB), str(SUGAR_ROOT / "scripts"), str(TOOLS_DIR), str(MOD_BUILDER_LIB), str(SOURCEIO_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config_8in1 import (  # noqa: E402, F401
    SURVIVORS,
    OfficialVpkLoader,
    SurvivorSpec,
    inspect_mdl_bytes,
    read_vpk_index,
    read_vpk_payload,
)
from verify_8in1 import verify_vvd_bytes  # noqa: E402, F401
import build_sequence_qci as bseq  # noqa: E402, F401

# ---------------------------------------------------------------------------
# 角色中文名、过场 _light 模型、材质隔离路径与砂糖风格 VPK/AddonInfo 命名规则
# ---------------------------------------------------------------------------
CHAR_SHORT_NAME = "极昼星蝶洛天依"

SURVIVOR_CN_NAMES = {
    "zoey": "佐伊",
    "bill": "比尔",
    "francis": "弗朗西斯",
    "louis": "路易斯",
    "rochelle": "罗谢尔",
    "nick": "尼克",
    "coach": "教练",
    "ellis": "埃利斯",
}

LIGHT_MODELS = {
    "zoey": ("survivors/survivor_teenangst_light.mdl", "animation_teenangst_light.qci"),
    "francis": ("survivors/survivor_biker_light.mdl", "animation_biker_light.qci"),
}

OLD_MAT_3P = "models/survivors/luotianyi_starry_louis"
OLD_MAT_1P = "models/weapons/arms/luotianyi_starry_louis"


def new_mat_3p(key: str) -> str:
    return f"models/survivors/luotianyi_starry_{key}"


def new_mat_1p(key: str) -> str:
    return f"models/weapons/arms/luotianyi_starry_{key}"


def split_vpk_name(key: str) -> str:
    return f"{CHAR_SHORT_NAME}_{SURVIVOR_CN_NAMES[key]}.vpk"


BUNDLE_VPK_NAME = f"{CHAR_SHORT_NAME}_全8人完整版.vpk"


def addon_title_for(key: str | None) -> str:
    """参考砂糖（彩虹砂糖Miku）addonTitle 风格。"""
    if key is None:
        return f"{CHAR_SHORT_NAME} - 全8人完整版"
    return f"{CHAR_SHORT_NAME} - {SURVIVOR_CN_NAMES[key]}"


def addon_desc_for(key: str | None) -> str:
    """参考砂糖（彩虹砂糖Miku）addonDescription 风格。"""
    if key is None:
        return f"{CHAR_SHORT_NAME}替换全8位生还者"
    return f"{CHAR_SHORT_NAME}替换{SURVIVOR_CN_NAMES[key]}"


def expected_total_seqs(spec: SurvivorSpec) -> int:
    """Plan A2 全 8 人精确序列数 = 官方序列 + DANCE_ALIGN_PAD_COUNTS + reference + proportions。"""
    return spec.expected_official_seqs + bseq.DANCE_ALIGN_PAD_COUNTS[spec.key] + 2


# ---------------------------------------------------------------------------
# 极昼星蝶洛天依 v1.0.5 实机验收基线阈值
# ---------------------------------------------------------------------------
MODEL_SCALE_3P = 1.11
FOOT_IK_TARGET_Z = 2.60

EXPECTED_3P_BONES = 128
EXPECTED_3P_PROC_TYPES = {0: 64, 2: 11, 5: 53}
EXPECTED_3P_JIGGLE_COUNT = 53
EXPECTED_3P_JIGGLE_FLAGS = 0x0031
EXPECTED_IKAUTOPLAYLOCKS = [(2, 0.0, 1.0, 0), (3, 0.0, 1.0, 0)]

EXPECTED_3P_VVD_VERTS = 94102
EXPECTED_3P_TRIS = 118943
EXPECTED_3P_FLEX_CONTROLLERS = 59
EXPECTED_3P_FLEX_FRAMES = 22
EXPECTED_3P_MOUTH_COUNT = 1
EXPECTED_3P_BODYPARTS = [
    ("face", 5058),
    ("hair_back", 31355),
    ("head_acc", 21027),
    ("body_upper", 36074),
    ("skirt_inner", 13460),
    ("sheer_wings", 11969),
]
EXPECTED_3P_EYE_POS = (0.0, 0.0, 60.71)

EXPECTED_1P_BONES = 63
EXPECTED_1P_PROC_TYPES = {0: 59, 5: 4}
EXPECTED_1P_JIGGLE_BONES = (
    "lty_1p_wrib_l_0",
    "lty_1p_wrib_l_1",
    "lty_1p_wrib_r_0",
    "lty_1p_wrib_r_1",
)
EXPECTED_1P_JIGGLE_FLAGS = 0x0031
EXPECTED_1P_VVD_VERTS = 10709
EXPECTED_1P_TRIS = 14086

EXPECTED_LIGHT_BONES = 128
EXPECTED_LIGHT_SEQS = 11

EXPECTED_3P_VMT_COUNT = 25
EXPECTED_3P_VTF_COUNT = 21
EXPECTED_1P_VMT_COUNT = 5
EXPECTED_1P_VTF_COUNT = 0

VGUI_SIZES = {
    "panel": (512, 512),
    "incap": (512, 256),
    "select": (512, 512),
}
