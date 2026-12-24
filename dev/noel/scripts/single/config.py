# -*- coding: utf-8 -*-
"""
NoelLapislazuli (Ver 1.12) -> L4D2 Zoey（佐伊）单人母版（beta1）工程总配置。

严格对齐 docs/规划/NoelLapislazuli_Zoey_制作规划.md：
- 源资产（绝对只读）：通过环境变量 `NOEL_SRC_ZIP` 指定 `NoelLapislazuliVer1.12.zip`（默认 `assets/NoelLapislazuliVer1.12.zip`） -> NoelLapislazuli.vrm
- 单一工程目录：`dev/noel/`（前缀 noel）
- 首期交付路径：`build/NoelLapislazuli/<RELEASE_VERSION>/NoelLapislazuli_Zoey_<RELEASE_VERSION>.vpk`（严禁自动写入游戏目录）
- 3P 姿态模式：tpose（0.0° 标准正交 T-Pose）
- 身高比例尺：MODEL_SCALE_3P = 1.00（原生 ~59.58" 眼高，鞋底对齐 z_min = 0.0200"）
- 骨骼总计：126 / 128 骨（68 官骨 + 2 足 IK + 56 二级骨，留 2 骨余量）
- 嘴部闭颌策略：CLEAN_JAW_CLOSE = True（档位 A 官模级干净闭颌档）
- 眼镜配置：常驻戴眼镜（固定 $body：bp_glasses_frame + 末尾 bp_glasses_lens）
- 材质与贴图：纯 VertexLitGeneric 零前置 + 全无损 VTF 7.2 RGBA8888
- 1P 手模：标准 Z-up 原生 59 官骨 + 保留原版超大喇叭袖体积 + 裸腕 §6.3 防反撬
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
# 工程目录结构（统一规范 dev/noel/）
# ---------------------------------------------------------------------------
_ws_env = os.environ.get("L4D2_WORKSPACE_ROOT", "").strip()
WORKSPACE_ROOT = Path(_ws_env) if _ws_env else Path(__file__).resolve().parents[4]
PROJECT_ROOT = WORKSPACE_ROOT / "dev" / "noel"
REFERENCES_DIR = PROJECT_ROOT / "references"
ORIG_SRC_DIR = REFERENCES_DIR / "orig_src"
ORIG_TEX_DIR = REFERENCES_DIR / "orig_tex"

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SINGLE_SCRIPTS_DIR = SCRIPTS_DIR / "single"
SOURCE_DIR = PROJECT_ROOT / "source"
SHARED_DIR = SOURCE_DIR / "shared"
QC_DIR = SOURCE_DIR / "qc"
ANIMS_DIR = SHARED_DIR / "anims"
LIGHT_ANIMS_DIR = SHARED_DIR / "teenangst_light_anims"

GAME_BASE_DIR = PROJECT_ROOT / "game_base"
GAME_VRD_DIR = PROJECT_ROOT / "game_vrd"
GAME_REMAKE_DIR = PROJECT_ROOT / "game_remake"
QA_DIR = PROJECT_ROOT / "qa"
ROLLBACK_DIR = PROJECT_ROOT / "rollback"

# 首期 Zoey 单人母版发布路径
CHAR_CN_NAME = "NoelLapislazuli"
CHAR_CODE = "noel"
RELEASE_VERSION = "beta2"
DELIVERY_DIR = WORKSPACE_ROOT / "build" / CHAR_CN_NAME / RELEASE_VERSION
DELIVERY_VPK_NAME = f"{CHAR_CN_NAME}_Zoey_{RELEASE_VERSION}.vpk"
DELIVERY_VPK_PATH = DELIVERY_DIR / DELIVERY_VPK_NAME

# ---------------------------------------------------------------------------
# 只读源资产路径（严禁修改！可通过环境变量 NOEL_SRC_ZIP 覆写本机源包路径）
# ---------------------------------------------------------------------------
_src_zip_env = os.environ.get("NOEL_SRC_ZIP", "").strip()
SRC_ZIP_FILE = Path(_src_zip_env) if _src_zip_env else (WORKSPACE_ROOT / "assets" / "NoelLapislazuliVer1.12.zip")
SRC_VRM_MEMBER = "NoelLapislazuliVer1.12/NoelLapislazuli.vrm"
LOCAL_VRM_COPY = REFERENCES_DIR / "NoelLapislazuli.vrm"

# ---------------------------------------------------------------------------
# 固定工具链与公共只读底座（外部软件可通过 BLENDER_EXE / L4D2_ROOT 覆写）
# ---------------------------------------------------------------------------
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

OFFICIAL_ZOEY_68_REF_SMD = DEV_SHARED_QC_TEMPLATES / "zoey_official_68_ref.smd"
LIGHTWARP_ANIME_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime.vtf"
LIGHTWARP_SKIN_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime_skin.vtf"

# ---------------------------------------------------------------------------
# 核心终定参数
# ---------------------------------------------------------------------------
METERS_TO_INCHES = 39.37007874
MODEL_SCALE_3P = 1.00
POSE_MODE = "tpose"            # 标准 0.0° 正交 T-Pose
ARM_DROP_DEG = 0.0
CLAVICLE_DROP_DEG = 16.5       # 平肩二次元防耸肩压肩角（P2 对比 16.5° vs 23.0° 核验）
SHOES_TARGET_Z_MIN = 0.02
FOOT_IK_TARGET_Z = 2.55        # 高跟/显著跟差短靴：0 权 Bip01_L/R_Foot 下移至官模足 IK 高度

CLEAN_JAW_CLOSE = True         # 档位 A 官模级干净闭颌档
HYBRID_PBR = False             # 纯 VertexLitGeneric 零前置
VTF_LOSSLESS = True            # 全无损 VTF 7.2 RGBA8888

# ---------------------------------------------------------------------------
# Zoey 模型路径、序列与材质隔离命名空间
# ---------------------------------------------------------------------------
ZOEY_3P_MDL_REL = "models/survivors/survivor_teenangst.mdl"
ZOEY_LIGHT_MDL_REL = "models/survivors/survivor_teenangst_light.mdl"
ZOEY_1P_MDL_REL = "models/weapons/arms/v_arms_zoey.mdl"

ZOEY_VGUI_NAMES = {
    "panel": "s_panel_teenangst",
    "incap": "s_panel_teenangst_incap",
    "lobby": "select_zoey",
}

ZOEY_OFFICIAL_SEQS = 947
ZOEY_EXPECTED_SEQS = ZOEY_OFFICIAL_SEQS + 2   # 949 (方案 A2)
ZOEY_EXPECTED_RAGDOLL_IDX = 1
ZOEY_LIGHT_EXPECTED_SEQS = 11

EXPECTED_3P_BONES = 126
EXPECTED_1P_BASE_BONES = 59
EXPECTED_3P_ATTACHMENTS = 31

MAT_ROOT_3P = "models/survivors/noel_zoey"
MAT_ROOT_1P = "models/weapons/arms/noel_zoey"
CDMATERIALS_3P = [f"{MAT_ROOT_3P}/"]
CDMATERIALS_1P = [f"{MAT_ROOT_1P}/"]

# 6 块固定 $body（零减面，常驻戴眼镜，bp_glasses_lens 置末尾）
BODYPARTS_3P = [
    "face",
    "body_shoes",
    "coat",
    "hair_ears_tail",
    "glasses_frame",
    "glasses_lens",
]

# ---------------------------------------------------------------------------
# 126 / 128 骨架构定义（68 官骨 + 2 足 IK + 56 二级骨 = 126）
# ---------------------------------------------------------------------------
FOOT_HELPER_BONES = [
    ("noel_foot_l", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot"),
    ("noel_foot_r", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot"),
]

# 1) 大衣下摆合成护裙 VRD 根骨 (8) + 下游单节物理骨 (8) = 16 骨
COAT_ROOT_BONES = [f"noel_coat_r{i}" for i in range(8)]
COAT_HEM_BONES = [f"noel_coat_h{i}" for i in range(8)]
SKIRT_VRD_ROOT_BONES = list(COAT_ROOT_BONES)  # 全 8 链走护裙 VRD（侧后链深蹲小角收敛）

# 2) 标志性大狐狸尾巴 (5 骨)
TAIL_BONES = [f"noel_tail_{i}" for i in range(1, 6)]

# 3) 猫耳物理骨 (2 骨)
EAR_BONES = ["noel_ear_l", "noel_ear_r"]

# 4) 头发物理骨 (33 骨):
#    披肩后长发 Hair_06..11 (6×3=18)
#    高马尾主束 Hair_18..20 (3×3=9)
#    胸前长鬓角 Hair_12..13 (2×2=4)
#    标志性呆毛 Hair_21     (1×2=2)
HAIR_BACK_CHAINS = [f"Hair_{i:02d}" for i in range(6, 12)]   # 6 chains x 3 = 18
HAIR_PONY_CHAINS = [f"Hair_{i:02d}" for i in range(18, 21)]  # 3 chains x 3 = 9
HAIR_SIDE_CHAINS = ["Hair_12", "Hair_13"]                    # 2 chains x 2 = 4
HAIR_AHO_CHAINS = ["Hair_21"]                                # 1 chain  x 2 = 2

HAIR_PHYS_BONES: list[str] = []
HAIR_CHAIN_SPEC: list[tuple[str, int, str]] = (
    [(c, 3, "back") for c in HAIR_BACK_CHAINS]
    + [(c, 3, "pony") for c in HAIR_PONY_CHAINS]
    + [(c, 2, "side") for c in HAIR_SIDE_CHAINS]
    + [(c, 2, "aho") for c in HAIR_AHO_CHAINS]
)
for _cname, _nseg, _grp in HAIR_CHAIN_SPEC:
    for _k in range(1, _nseg + 1):
        HAIR_PHYS_BONES.append(f"noel_{_cname.lower()}_{_k}")

ALL_56_SEC_BONES = (
    [b for i in range(8) for b in (COAT_ROOT_BONES[i], COAT_HEM_BONES[i])]
    + TAIL_BONES
    + EAR_BONES
    + HAIR_PHYS_BONES
)
assert len(ALL_56_SEC_BONES) == 56, f"Expected 56 sec bones, got {len(ALL_56_SEC_BONES)}"
assert len(set(ALL_56_SEC_BONES)) == 56

SEC_PARENT_MAP: dict[str, str] = {}
for _i in range(8):
    SEC_PARENT_MAP[COAT_ROOT_BONES[_i]] = "ValveBiped.Bip01_Pelvis"
    SEC_PARENT_MAP[COAT_HEM_BONES[_i]] = COAT_ROOT_BONES[_i]

for _i, _tb in enumerate(TAIL_BONES):
    SEC_PARENT_MAP[_tb] = "ValveBiped.Bip01_Pelvis" if _i == 0 else TAIL_BONES[_i - 1]

for _eb in EAR_BONES:
    SEC_PARENT_MAP[_eb] = "ValveBiped.Bip01_Head1"

for _cname, _nseg, _grp in HAIR_CHAIN_SPEC:
    for _k in range(1, _nseg + 1):
        bn = f"noel_{_cname.lower()}_{_k}"
        SEC_PARENT_MAP[bn] = "ValveBiped.Bip01_Head1" if _k == 1 else f"noel_{_cname.lower()}_{_k - 1}"

assert set(SEC_PARENT_MAP.keys()) == set(ALL_56_SEC_BONES)

# P3 VRD: 4 前臂 + 2 足 IK + 8 护裙根 = 14 根
# P4 Jiggle: 56 - 8 = 48 根（8 大衣下摆 + 5 狐尾 + 2 猫耳 + 33 头发）
ALL_JIGGLE_BONES = [b for b in ALL_56_SEC_BONES if b not in set(SKIRT_VRD_ROOT_BONES)]
assert len(ALL_JIGGLE_BONES) == 48, f"Expected 48 jiggle bones, got {len(ALL_JIGGLE_BONES)}"

EXPECTED_3P_PROCTYPE_BASE = {0: 126}
EXPECTED_3P_PROCTYPE_VRD = {0: 112, 2: 14}
EXPECTED_3P_PROCTYPE_REMAKE = {0: 64, 2: 14, 5: 48}

# Metadata（严格遵守门禁 2 与规划文档规范）
ADDON_AUTHOR = "Gemini Neon"
ADDON_TITLE_ZOEY = f"{CHAR_CN_NAME}替换佐伊"
ADDON_DESC_ZOEY = f"{CHAR_CN_NAME}替换佐伊（原模型 ©のえらぴあたおか製作所）"
