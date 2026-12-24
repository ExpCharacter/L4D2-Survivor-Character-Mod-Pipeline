# -*- coding: utf-8 -*-
"""
《蓝色星原：旅谣》原皮·涂山小玉 -> L4D2 Zoey（佐伊）单人实机母版工程总配置。

全部核心规格严格锁定自 PLAN_HANDOFF.md：
- 工程路径: `dev/tushan_xiaoyu_orig/`
- 替换目标: Zoey (survivor_teenangst.mdl + survivor_teenangst_light.mdl + v_arms_zoey.mdl + 512 VGUI)
- 3P 姿态与骨架: tpose (0.0°), clavicle_drop_deg=23.0, MODEL_SCALE_3P=1.00, SHOES_TARGET_Z_MIN=0.02
  * 纯净 64 核心官骨（删除 4 根前臂 VRD: L/R_Ulna, L/R_Wrist）+ 2 足部 IK Helper + 62 二级骨 = 128 / 128 骨
  * P2 base proctype = {0: 128}
  * P3 vrd  proctype = {0: 121, 2: 7}  (2 足 IK + 5 前/前侧护裙 VRD)
  * P4 final proctype = {0: 64, 2: 7, 5: 57} (57 物理骨含 R3 胸 2×0x0071 + 2×0x0031, 后腰 8 骨, 胸前 4 骨等)
- 1P 手模: 方案 1P-A，基于 rig_pose_kit.load_official_59_arms_zup() 标准 Z-up 原生 59 骨 + arms_bonemerge_59.qci
- 材质: 41 -> 16 槽纯 VertexLitGeneric（全 $nodecal 1），全图无损 VTF 7.2 RGBA8888，暖蜜桃色调对齐兔女郎小玉 v1.1.0
- 成品发布: build/涂山小玉_原皮/1.0.0/涂山小玉_原皮_Zoey_1.0.0.vpk (28 GBK 字节)
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def _resolve_external_path(env_var: str, steam_rel: str, exe_name: str | None = None) -> Path:
    """按 环境变量 -> PATH -> 常见 Steam 库目录 顺序解析外部工具/游戏路径。"""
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
# 工程目录
# ---------------------------------------------------------------------------
_ws_env = os.environ.get("L4D2_WORKSPACE_ROOT", "").strip()
WORKSPACE_ROOT = Path(_ws_env) if _ws_env else Path(__file__).resolve().parents[4]
PROJECT_ROOT = WORKSPACE_ROOT / "dev" / "tushan_xiaoyu_orig"

REFERENCES_DIR = PROJECT_ROOT / "references"
ORIG_RAW_DIR = REFERENCES_DIR / "orig_raw"
ORIG_SRC_DIR = REFERENCES_DIR / "orig_src"
ORIG_TEX_DIR = REFERENCES_DIR / "orig_tex"

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SINGLE_SCRIPTS_DIR = SCRIPTS_DIR / "single"
PACK8_SCRIPTS_DIR = SCRIPTS_DIR / "pack8"

SOURCE_DIR = PROJECT_ROOT / "source"
SHARED_DIR = SOURCE_DIR / "shared"
QC_DIR = SOURCE_DIR / "qc"
ANIMS_DIR = SHARED_DIR / "anims"
LIGHT_ANIMS_DIR = SHARED_DIR / "teenangst_light_anims"

GAME_BASE_DIR = PROJECT_ROOT / "game_base"
GAME_VRD_DIR = PROJECT_ROOT / "game_vrd"
GAME_REMAKE_DIR = PROJECT_ROOT / "game_remake"

QA_DIR = PROJECT_ROOT / "qa"
QA_SINGLE_DIR = QA_DIR / "single"
ROLLBACK_DIR = PROJECT_ROOT / "rollback"

# ---------------------------------------------------------------------------
# 外部只读源、公共底座与固定工具链（严禁修改！可通过环境变量覆写外部路径）
# ---------------------------------------------------------------------------
_src_zip_env = os.environ.get("TUSHAN_ORIG_SRC_ZIP", "").strip()
SRC_ZIP_PATH = (
    Path(_src_zip_env)
    if _src_zip_env
    else (WORKSPACE_ROOT / "assets" / "蓝色星原_涂山小玉.zip")
)
ORIG_PMX_REL = Path("涂山小玉") / "涂山小玉.pmx"
ORIG_PMX_PATH = ORIG_RAW_DIR / ORIG_PMX_REL

TOOLS_DIR = WORKSPACE_ROOT / "tools"
HOST_PYTHON = TOOLS_DIR / "python" / "python.exe"
NEKOMDL_EXE = TOOLS_DIR / "nekomdl-v2.3.0" / "nekomdl.exe"
SOURCEIO_PARENT = TOOLS_DIR / "_sourceio"
BLENDER_EXE = _resolve_external_path("BLENDER_EXE", r"Blender\blender.exe", exe_name="blender")
L4D2_DIR = _resolve_external_path("L4D2_ROOT", "Left 4 Dead 2")
VPK_EXE = L4D2_DIR / "bin" / "vpk.exe"

DEV_SHARED_DIR = WORKSPACE_ROOT / "dev" / "shared"
DEV_SHARED_LIB = DEV_SHARED_DIR / "lib"
DEV_SHARED_SEQUENCES = DEV_SHARED_DIR / "sequences"
DEV_SHARED_QC_TEMPLATES = DEV_SHARED_DIR / "qc_templates"
DEV_SHARED_MATERIALS = DEV_SHARED_DIR / "materials"

LIGHTWARP_ANIME_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime.vtf"
LIGHTWARP_SKIN_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime_skin.vtf"
ZOEY_OFFICIAL_68_REF_SMD = DEV_SHARED_QC_TEMPLATES / "zoey_official_68_ref.smd"
ZOEY_OFFICIAL_PHYSICS_SMD = DEV_SHARED_QC_TEMPLATES / "survivor_teenangst_physics.smd"
ARMS_BONEMERGE_59_QCI_SRC = DEV_SHARED_QC_TEMPLATES / "arms_bonemerge_59.qci"

# 只读参考工程资产（绝不写入！）
BUNNY_XIAOYU_ROOT = WORKSPACE_ROOT / "dev" / "tushan_xiaoyu"
BUNNY_FACE_REF_PNG = BUNNY_XIAOYU_ROOT / "references" / "orange_skin_ref" / "Face.png"

# ---------------------------------------------------------------------------
# Zoey 目标契约与 1.00x 原比例尺
# ---------------------------------------------------------------------------
MMD_TO_METERS = 0.08
METERS_TO_INCHES = 39.37007874
MODEL_SCALE_3P = 1.0167
MMD_TO_INCHES = MMD_TO_METERS * METERS_TO_INCHES * MODEL_SCALE_3P  # 3.2022047244 in/MMD @ 1.0167x (matches Bunny Xiaoyu 1.1.0)

POSE_MODE = "tpose"
ARM_DROP_DEG = 0.0
CLAVICLE_DROP_DEG = 23.0

SHOES_TARGET_Z_MIN = 0.02
FOOT_IK_TARGET_Z = 2.60  # Remilia 双骨足 IK 目标高度（对齐兔女郎 1.1.0）
EYE_POSITION_Z = 60.00

# 纯净 64 官骨：从 zoey_official_68_ref.smd 中删除 4 根前臂 VRD 骨
DROP_4_FOREARM_VRD_BONES: frozenset[str] = frozenset({
    "ValveBiped.Bip01_L_Ulna",
    "ValveBiped.Bip01_L_Wrist",
    "ValveBiped.Bip01_R_Ulna",
    "ValveBiped.Bip01_R_Wrist",
})

ZOEY_3P_MDL_REL = "models/survivors/survivor_teenangst.mdl"
ZOEY_LIGHT_MDL_REL = "models/survivors/survivor_teenangst_light.mdl"
ZOEY_1P_MDL_REL = "models/weapons/arms/v_arms_zoey.mdl"

ZOEY_VGUI_NAMES = {
    "panel": "s_panel_teenangst",
    "incap": "s_panel_teenangst_incap",
    "lobby": "select_zoey",
}

ZOEY_OFFICIAL_SEQS = 947
ZOEY_DANCE_PAD = 0
ZOEY_EXPECTED_SEQS = ZOEY_OFFICIAL_SEQS + ZOEY_DANCE_PAD + 2  # 949 (Plan A2)
ZOEY_EXPECTED_RAGDOLL_IDX = 1
ZOEY_LIGHT_EXPECTED_SEQS = 11

EXPECTED_3P_BONES = 128
EXPECTED_CORE_VALVEBIPED_BONES = 64
EXPECTED_3P_PROCTYPE_BASE = {0: 128}
EXPECTED_3P_PROCTYPE_VRD = {0: 121, 2: 7}
EXPECTED_3P_PROCTYPE_REMAKE = {0: 64, 2: 7, 5: 57}
EXPECTED_1P_BASE_BONES = 59
EXPECTED_RAW_TRIS = 74932
EXPECTED_DROPPED_TRIS = 1583
EXPECTED_3P_TRIS = 73349

# 材质独立隔离命名空间（预留后期 1 转 8 接口）
MAT_ROOT_3P = "models/survivors/tushan_xiaoyu_orig_zoey"
MAT_ROOT_1P = "models/weapons/arms/tushan_xiaoyu_orig_zoey"
CDMATERIALS_3P = [f"{MAT_ROOT_3P}/"]
CDMATERIALS_1P = [f"{MAT_ROOT_1P}/"]

# 发布目录与 VPK 命名（试作单人版采用 beta<数字>）
RELEASE_VERSION = "beta2"
BUILD_RELEASE_DIR = WORKSPACE_ROOT / "build" / "涂山小玉_原皮" / RELEASE_VERSION
DELIVERY_VPK_NAME = f"涂山小玉_原皮_Zoey_{RELEASE_VERSION}.vpk"
DELIVERY_VPK_PATH = BUILD_RELEASE_DIR / DELIVERY_VPK_NAME

ADDON_TITLE = f"涂山小玉(原皮) - Zoey 单人版 v{RELEASE_VERSION}"
ADDON_AUTHOR = "蓝色星原：旅谣/白泽 (L4D2 Port: Local Personal Build)"
ADDON_TAGLINE = "《蓝色星原：旅谣》原皮·涂山小玉 Zoey 3P/1P/_light/VGUI 单人母版（仅限个人自用）"

# ---------------------------------------------------------------------------
# 材质剔除与 41 -> 16 槽精确归并映射
# ---------------------------------------------------------------------------
DROP_PMX_MATS: set[int] = {
    10,  # Eye_Hi (112 tris, coplanar with Eye_)
    11,  # Eye_Hi2 (112 tris, coplanar with Eye_)
    13,  # Hair_Bangs+ (690 tris, 100% coplanar with Hair_Bangs)
    15,  # Hair_Back+ (669 tris, 100% coplanar with Hair_Back)
}

# 注：材质 [30] 按三角形 UV 真实透明度拆分为不透明(-> xy0_prop_opaque, BP3) 与半透明(-> xy0_translucent, BP4)
MAT30_INDEX = 30

PMX_MAT_TO_SOURCE: dict[int, str] = {
    0: "xy0_face",
    1: "xy0_face_detail",
    2: "xy0_face_oral",
    3: "xy0_face_oral",
    4: "xy0_face_oral",
    5: "xy0_face_detail",
    6: "xy0_face_detail",
    7: "xy0_eyewhite",
    8: "xy0_eyebrow",
    9: "xy0_eye",
    12: "xy0_hair",
    14: "xy0_hair01",
    16: "xy0_ear_tail",
    17: "xy0_ear_tail",
    18: "xy0_cloth",
    19: "xy0_cloth",
    20: "xy0_cloth_metal",
    21: "xy0_cloth",
    22: "xy0_cloth",
    23: "xy0_cloth",
    24: "xy0_cloth",
    25: "xy0_cloth",
    26: "xy0_cloth_metal",
    27: "xy0_neck_skin",
    28: "xy0_prop_opaque",
    29: "xy0_prop_opaque",
    30: "xy0_prop_opaque",  # 半透三角在分块/写SMD时改映射为 xy0_translucent
    31: "xy0_prop_opaque",
    32: "xy0_prop_opaque",
    33: "xy0_prop_opaque",
    34: "xy0_prop_opaque",
    35: "xy0_body_skin",
    36: "xy0_nail",
    37: "xy0_translucent",
    38: "xy0_translucent",
    39: "xy0_translucent",
    40: "xy0_translucent",
}

assert (set(PMX_MAT_TO_SOURCE.keys()) | DROP_PMX_MATS) == set(range(41)), "PMX material map must cover 0..40"
assert not (set(PMX_MAT_TO_SOURCE.keys()) & DROP_PMX_MATS), "PMX material map overlaps DROP_PMX_MATS"

ALL_16_3P_MATS: tuple[str, ...] = (
    "xy0_face",
    "xy0_face_detail",
    "xy0_face_oral",
    "xy0_eyewhite",
    "xy0_eyebrow",
    "xy0_eye",
    "xy0_hair",
    "xy0_hair01",
    "xy0_ear_tail",
    "xy0_cloth",
    "xy0_cloth_metal",
    "xy0_neck_skin",
    "xy0_body_skin",
    "xy0_prop_opaque",
    "xy0_nail",
    "xy0_translucent",
)

# 5-BodyPart 分块顺序（BP4 半透明严格由内到外：37 -> 40 -> 30半透 -> 38 -> 39）
BP_FACE_MATS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
BP_HAIR_EAR_TAIL_MATS = [12, 14, 16, 17]
BP_CLOTH_DRESS_MATS = [18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
BP_BODY_PROPS_MATS = [28, 29, 30, 31, 32, 33, 34, 35, 36]  # 30 仅纯不透明连通块 (536 tris)
BP_TRANSLUCENT_ORDER = [37, 40, 30, 38, 39]                 # 30 仅真半透明连通块 (912 tris)

BODYPART_FILES: list[tuple[str, str]] = [
    ("face", "bp_face.smd"),
    ("hair_ear_tail", "bp_hair_ear_tail.smd"),
    ("cloth_dress", "bp_cloth_dress.smd"),
    ("body_props", "bp_body_props.smd"),
    ("translucent", "bp_translucent.smd"),
]

# ---------------------------------------------------------------------------
# 3P 128 骨二级骨架构（64 官骨 + 2 足 IK + 62 二级骨 = 128 / 128）
# ---------------------------------------------------------------------------
FOOT_HELPER_BONES: list[tuple[str, str, str]] = [
    ("xy0_foot_l", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot"),
    ("xy0_foot_r", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot"),
]

SKIRT_ROOT_BONES: list[str] = [f"xy0_skirt_{i}" for i in range(8)]
SKIRT_VRD_BONES: list[str] = ["xy0_skirt_0", "xy0_skirt_1", "xy0_skirt_2", "xy0_skirt_6", "xy0_skirt_7"]
SKIRT_PHYS_ROOT_BONES: list[str] = ["xy0_skirt_3", "xy0_skirt_4", "xy0_skirt_5"]
SKIRT_HEM_BONES: list[str] = [f"xy0_skirt_hem_{i}" for i in (0, 1, 2, 7)]

FOXTAIL_BONES: list[str] = [f"xy0_foxtail_{i}" for i in range(5)]
EAR_BONES: list[str] = [f"xy0_ear_{s}_{i}" for s in ("l", "r") for i in range(2)]
HAIRTAIL_BONES: list[str] = [f"xy0_hairtail_{s}_{i}" for s in ("l", "r") for i in range(5)]
SIDEBELL_BONES: list[str] = [f"xy0_sidebell_{s}_{i}" for s in ("l", "r") for i in range(2)]
BANG_BONES: list[str] = ["xy0_bang_m", "xy0_bang_f_l", "xy0_bang_f_r", "xy0_bang_s_l", "xy0_bang_s_r"]
SLEEVE_BONES: list[str] = [f"xy0_sleeve_{s}_{i}" for s in ("l", "r") for i in range(3)]
WAISTRIB_BONES: list[str] = [f"xy0_waistrib_{s}_{i}" for s in ("l", "r") for i in range(4)]
CHESTRIB_BONES: list[str] = [f"xy0_chestrib_{s}_{i}" for s in ("l", "r") for i in range(2)]
BREAST_BASE_BONES: list[str] = ["xy0_breast_l_base", "xy0_breast_r_base"]
BREAST_TIP_BONES: list[str] = ["xy0_breast_l_tip", "xy0_breast_r_tip"]
BREAST_BONES: list[str] = [
    "xy0_breast_l_base", "xy0_breast_l_tip",
    "xy0_breast_r_base", "xy0_breast_r_tip",
]

ALL_62_SEC_BONES: list[str] = (
    SKIRT_ROOT_BONES
    + SKIRT_HEM_BONES
    + FOXTAIL_BONES
    + EAR_BONES
    + HAIRTAIL_BONES
    + SIDEBELL_BONES
    + BANG_BONES
    + SLEEVE_BONES
    + WAISTRIB_BONES
    + CHESTRIB_BONES
    + BREAST_BONES
)
assert len(ALL_62_SEC_BONES) == 62, f"Expected 62 secondary bones, got {len(ALL_62_SEC_BONES)}"

ALL_57_JIGGLE_BONES: list[str] = (
    SKIRT_PHYS_ROOT_BONES
    + SKIRT_HEM_BONES
    + FOXTAIL_BONES
    + EAR_BONES
    + HAIRTAIL_BONES
    + SIDEBELL_BONES
    + BANG_BONES
    + SLEEVE_BONES
    + WAISTRIB_BONES
    + CHESTRIB_BONES
    + BREAST_BONES
)
assert len(ALL_57_JIGGLE_BONES) == 57, f"Expected 57 jiggle bones, got {len(ALL_57_JIGGLE_BONES)}"

SEC_PARENT_MAP: dict[str, str] = {}
for _i in range(8):
    SEC_PARENT_MAP[f"xy0_skirt_{_i}"] = "ValveBiped.Bip01_Pelvis"
for _i in (0, 1, 2, 7):
    SEC_PARENT_MAP[f"xy0_skirt_hem_{_i}"] = f"xy0_skirt_{_i}"
SEC_PARENT_MAP["xy0_foxtail_0"] = "ValveBiped.Bip01_Pelvis"
for _i in range(1, 5):
    SEC_PARENT_MAP[f"xy0_foxtail_{_i}"] = f"xy0_foxtail_{_i - 1}"
for _s in ("l", "r"):
    SEC_PARENT_MAP[f"xy0_ear_{_s}_0"] = "ValveBiped.Bip01_Head1"
    SEC_PARENT_MAP[f"xy0_ear_{_s}_1"] = f"xy0_ear_{_s}_0"
    SEC_PARENT_MAP[f"xy0_hairtail_{_s}_0"] = "ValveBiped.Bip01_Head1"
    for _i in range(1, 5):
        SEC_PARENT_MAP[f"xy0_hairtail_{_s}_{_i}"] = f"xy0_hairtail_{_s}_{_i - 1}"
    SEC_PARENT_MAP[f"xy0_sidebell_{_s}_0"] = "ValveBiped.Bip01_Head1"
    SEC_PARENT_MAP[f"xy0_sidebell_{_s}_1"] = f"xy0_sidebell_{_s}_0"
    _side_u = "L" if _s == "l" else "R"
    SEC_PARENT_MAP[f"xy0_sleeve_{_s}_0"] = f"ValveBiped.Bip01_{_side_u}_Forearm"
    SEC_PARENT_MAP[f"xy0_sleeve_{_s}_1"] = f"xy0_sleeve_{_s}_0"
    SEC_PARENT_MAP[f"xy0_sleeve_{_s}_2"] = f"xy0_sleeve_{_s}_1"
    SEC_PARENT_MAP[f"xy0_waistrib_{_s}_0"] = "ValveBiped.Bip01_Pelvis"
    for _i in range(1, 4):
        SEC_PARENT_MAP[f"xy0_waistrib_{_s}_{_i}"] = f"xy0_waistrib_{_s}_{_i - 1}"
    SEC_PARENT_MAP[f"xy0_chestrib_{_s}_0"] = "ValveBiped.Bip01_Spine4"
    SEC_PARENT_MAP[f"xy0_chestrib_{_s}_1"] = f"xy0_chestrib_{_s}_0"
    SEC_PARENT_MAP[f"xy0_breast_{_s}_base"] = "ValveBiped.Bip01_Spine4"
    SEC_PARENT_MAP[f"xy0_breast_{_s}_tip"] = f"xy0_breast_{_s}_base"
for _bn in BANG_BONES:
    SEC_PARENT_MAP[_bn] = "ValveBiped.Bip01_Head1"

assert set(SEC_PARENT_MAP.keys()) == set(ALL_62_SEC_BONES)

# VPK 文件名 GBK 长度硬校验（<= 60 字节）
assert len(DELIVERY_VPK_NAME.encode("gbk")) <= 60, (
    f"VPK filename exceeds 60 GBK bytes: {DELIVERY_VPK_NAME!r} ({len(DELIVERY_VPK_NAME.encode('gbk'))}B)"
)
