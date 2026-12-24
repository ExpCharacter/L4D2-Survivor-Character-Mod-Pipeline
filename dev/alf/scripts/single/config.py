# -*- coding: utf-8 -*-
"""
《白银之城》阿芙（Alf）-> L4D2 Zoey（佐伊）单人试作版（beta1）工程总配置。

核心规格与安全红线：
- 只读源资产：通过环境变量 `ALF_SRC_ROOT` 指定源资产目录（默认 `assets/SilverPalace_Mod_Extract`）下的 `Blender_Projects/Alf/Alf_Assembled.blend`
  与同级 `Extracted/SilverPalace/Content/ArtRes/CharRes/Hero/Alf/Default/Role/Materials/Combat/*.json` 及 `Textures/`
  严禁修改源目录与历史工程。
- 单一工程目录：`dev/alf/`（预留 `scripts/pack8/` 后续 1 转 8 装配）
- 首期交付目标：build/阿芙/beta1/阿芙_Zoey_beta1.vpk（严禁自动写入游戏 addons 目录）
- 3P 姿态模式：tpose（0.0° 标准正交 T-Pose），MODEL_SCALE_3P = 1.00（参数化以便后续微调）
- 材质路线：混合 PBR（NekoShader PBR + VertexLitGeneric + UnlitGeneric）+ 全无损 VTF 7.2 RGBA8888
- 骨骼硬上限：严格 128 / 128 骨（68 官骨 + 2 足 IK + 24 护裙/垂带 + 26 头发/头饰 + 4 S型猫尾 + 4 领结/腰饰；0 胸骨）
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
# 工程目录结构（严格遵循统一规范 dev/alf/）
# ---------------------------------------------------------------------------
_ws_env = os.environ.get("L4D2_WORKSPACE_ROOT", "").strip()
WORKSPACE_ROOT = Path(_ws_env) if _ws_env else Path(__file__).resolve().parents[4]
PROJECT_ROOT = WORKSPACE_ROOT / "dev" / "alf"
REFERENCES_DIR = PROJECT_ROOT / "references"
ORIG_SRC_DIR = REFERENCES_DIR / "orig_src"
ORIG_TEX_DIR = REFERENCES_DIR / "orig_tex"
ORIG_TEX_BLEND_DIR = REFERENCES_DIR / "orig_tex_blend"
ORIG_MAT_JSON_DIR = REFERENCES_DIR / "orig_mat_json"
GAME_REF_TAIL_IMG = REFERENCES_DIR / "game_ref_tail.jpg"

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

# 首期 Zoey 单人试作版发布路径
CHAR_CN_NAME = "阿芙"
RELEASE_VERSION = "beta6"
DELIVERY_DIR = WORKSPACE_ROOT / "build" / CHAR_CN_NAME / RELEASE_VERSION
DELIVERY_VPK_NAME = f"{CHAR_CN_NAME}_Zoey_{RELEASE_VERSION}.vpk"
DELIVERY_VPK_PATH = DELIVERY_DIR / DELIVERY_VPK_NAME

# ---------------------------------------------------------------------------
# 只读源资产路径（严禁修改！可通过环境变量 ALF_SRC_ROOT 覆写本机源目录）
# ---------------------------------------------------------------------------
_src_root_env = os.environ.get("ALF_SRC_ROOT", "").strip()
SRC_ROOT = Path(_src_root_env) if _src_root_env else (WORKSPACE_ROOT / "assets" / "SilverPalace_Mod_Extract")
SRC_BLEND_FILE = SRC_ROOT / "Blender_Projects" / "Alf" / "Alf_Assembled.blend"
SRC_EXTRACTED_ROOT = SRC_ROOT / "Extracted" / "SilverPalace" / "Content" / "ArtRes"
SRC_ROLE_DIR = SRC_EXTRACTED_ROOT / "CharRes" / "Hero" / "Alf" / "Default" / "Role"
SRC_MAT_JSON_DIR = SRC_ROLE_DIR / "Materials" / "Combat"
SRC_ROLE_TEX_DIR = SRC_ROLE_DIR / "Textures"
SRC_DUCT_TEX_FILE = (
    SRC_EXTRACTED_ROOT
    / "CharRes"
    / "Hero"
    / "Alf"
    / "Default"
    / "Weapon"
    / "Textures"
    / "T_AlfDefault_Ducta01_A_D.png"
)
SRC_FX_NORMAL_400_FILE = (
    SRC_EXTRACTED_ROOT / "EffectRes" / "Assets" / "Textures" / "Normal" / "T_FX_Normal_400_N.png"
)
SRC_FX_NORMAL_703_FILE = (
    SRC_EXTRACTED_ROOT / "EffectRes" / "Assets" / "Textures" / "Normal" / "T_FX_Normal_703.png"
)

ROLE_COLLECTION_NAME = "Alf_Role"
ROLE_ARMATURE_NAME = "Alf_Armature"
ROLE_MESH_NAMES = [
    "SK_AlfDefault_C_Body01",
    "SK_AlfDefault_C_Face01",
    "SK_AlfDefault_C_Hair01",
    "SK_AlfDefault_C_Hat01",
]
DROP_SRC_MATERIALS = {"MI_AlfDefault_C_Special01_A"}

# ---------------------------------------------------------------------------
# 固定工具链与公共只读底座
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
# 核心锁定参数（依据 PLAN.md，支持参数化微调）
# ---------------------------------------------------------------------------
METERS_TO_INCHES = 39.37007874
MODEL_SCALE_3P = 1.14
POSE_MODE = "tpose"          # 标准 0.0° 正交 T-Pose
ARM_DROP_DEG = 0.0
CLAVICLE_DROP_DEG = 16.5     # 温和压肩角，消除平肩模型持枪/走路抬肩偏高告警（经 P2 实拍验证）
SHOES_TARGET_Z_MIN = 0.02
FOOT_IK_TARGET_Z = 2.75      # Remilia 双骨足部 IK 目标 Z（1.14x 真实脚踝高 ~3.41"）

HYBRID_PBR = True
HAIR_SHADER_MODE = "H0"      # "H0": beta1-beta3 初版纯平 VLG + lightwarp_anime + 原版发色(无 hair_n); "H1": PBR; "H2": VLG + lightwarp_hair
VTF_LOSSLESS = True          # 全无损 VTF 7.2 RGBA8888
NORMAL_DX_GREEN_DOWN = True  # Source 1 / NekoShader PBR 严格 DirectX (-Y) 法线
BASE_EMISSIVE_FLOOR = 0.030  # 通用基础托底
SKIN_EMISSIVE_FLOOR = 0.048  # 脸/皮肤清透夜图托底，与头发 (0.045) / PBR 衣服 (0.055) 统一明度
PBR_EMISSION_TINT = "[0.055 0.055 0.058]"  # C1 PBR 衣服/金属微冷清透托底，防弱 cubemap 图沉暗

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
ZOEY_EXPECTED_SEQS = ZOEY_OFFICIAL_SEQS + 2   # 949 (方案 A2: + reference + proportions)
ZOEY_EXPECTED_RAGDOLL_IDX = 1
ZOEY_LIGHT_EXPECTED_SEQS = 11

EXPECTED_3P_BONES = 128
EXPECTED_1P_BASE_BONES = 59
EXPECTED_3P_TRIS = 92730     # 94,779 raw - 2,049 dropped MI_AlfDefault_C_Special01_A

MAT_ROOT_3P = "models/survivors/alf_zoey"
MAT_ROOT_1P = "models/weapons/arms/alf_zoey"
CDMATERIALS_3P = [f"{MAT_ROOT_3P}/"]
CDMATERIALS_1P = [f"{MAT_ROOT_1P}/"]

# ---------------------------------------------------------------------------
# 源材质 -> Source 1 材质名映射与 7 块零减面 BodyPart 划分
# ---------------------------------------------------------------------------
SRC_MAT_TO_SOURCE: dict[str, str] = {
    # BP[0] face（含 4 层眼部叠片，严格由内到外）
    "MI_AlfDefault_C_Face01_A": "face",
    "MI_AlfDefault_C_Pupil01_A": "eye",
    "MI_AlfDefault_C_IrisRing01_A": "eye_iris_ring",
    "MI_AlfDefault_C_Cornea01_A": "eye_cornea",
    "MI_AlfDefault_C_LashShadow01_A": "eye_lash_shadow",
    # BP[1] body_dress
    "MI_AlfDefault_C_Body01_A": "body_a",
    # BP[2] body_acc
    "MI_AlfDefault_C_Body01_B01": "body_b01",
    "MI_AlfDefault_C_Body01_B03": "body_b03",
    "MI_AlfDefault_C_Duct01_A": "duct",
    # BP[3] skin_tights
    "MI_AlfDefault_C_Skin01_A": "skin",
    "MI_AlfDefault_C_Body01_B02": "body_b02",
    # BP[4] hair（合并 Hair01_A01 / A02）
    "MI_AlfDefault_C_Hair01_A01": "hair",
    "MI_AlfDefault_C_Hair01_A02": "hair",
    # BP[5] hat
    "MI_AlfDefault_C_Hat01_A": "hat",
    # BP[6] glass（真半透明外玻璃罩，严格置于末尾 BodyPart）
    "MI_AlfDefault_C_Glass01_A": "glass",
}

BODYPARTS_3P = [
    ("face", ["face", "eye", "eye_iris_ring", "eye_cornea", "eye_lash_shadow"]),
    ("body_dress", ["body_a", "body_a_sided"]),
    ("body_acc", ["body_b01", "body_b01_sided", "body_b03", "duct"]),
    ("skin_tights", ["skin", "body_b02"]),
    ("hair", ["hair"]),
    ("hat", ["hat"]),
    ("glass", ["glass"]),
]

# BP[0] 面部材质严格由内到外排序（确保眼部 4 层叠片深度渲染无穿帮）
FACE_MAT_ORDER = [
    "face",
    "eye",
    "eye_iris_ring",
    "eye_cornea",
    "eye_lash_shadow",
]

# ---------------------------------------------------------------------------
# 后腰 S 型猫尾弧线控制点（原始米制坐标系下 YZ 轮廓，按 references/game_ref_tail.jpg 精确保长弯曲）
# 接口起点: (y=0.08193, z=0.93605)，原始直管总长 L = 0.55142 m (至 y=0.63335)
# 后裙轮廓正中 (|x|<0.07): z=0.91 max_y=0.110, z=0.83 max_y=0.234, z=0.75 max_y=0.261, z=0.71 max_y=0.266
# ---------------------------------------------------------------------------
TAIL_S_CURVE_ENABLED = True
TAIL_BONE_PREFIX = "dyn_pipeback_"
TAIL_CTRL_YZ_M = [
    (0.08193, 0.93605),   # 接口根部（切向近似水平微上，紧接金色圆口）
    (0.15500, 0.93800),   # 柔和拱过后裙上沿
    (0.23500, 0.88500),   # 贴着后裙外廓上斜弧顺滑下滑（净空 > 3.5 cm）
    (0.29500, 0.77500),   # 顺后裙外侧垂落（净空 > 3.5 cm）
    (0.32500, 0.67500),   # 掠过裙底外侧抵达优雅弧底（大腿中上部）
    (0.41000, 0.65800),   # 温柔反弯向上勾起
    (0.49500, 0.70000),   # 尾尖自然上挑
    (0.55500, 0.73500),   # 棕金金属头微扬（实际按总弧长精确截断至 L = 0.55142m）
]

# ---------------------------------------------------------------------------
# 128 / 128 骨精确架构定义（68 官骨 + 2 足 IK + 58 二级骨 = 128）
# ---------------------------------------------------------------------------
FOOT_HELPER_BONES = [
    ("alf_foot_l", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot"),
    ("alf_foot_r", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot"),
]

# 1) 护裙 10 链 × 2 节 = 20 骨（全部 root 挂 Pelvis 且局部归零 R'_B = I）
# 顺序：00=正前, 01=左前, 02=左前侧, 03=左侧, 04=左后侧, 05=正后, 06=右后侧, 07=右侧, 08=右前侧, 09=右前
SKIRT_CHAIN_SPECS = [
    (0, "dyn_skirtfront_01_m",     "dyn_skirtfront_03_m"),
    (1, "dyn_skirtfront_01_l",     "dyn_skirtfront_03_l"),
    (2, "dyn_skirtfrontside_01_l", "dyn_skirtfrontside_03_l"),
    (3, "dyn_skirtside_01_l",      "dyn_skirtside_03_l"),
    (4, "dyn_skirtbackside_01_l",  "dyn_skirtbackside_04_l"),
    (5, "dyn_skirtback_01_m",      "dyn_skirtback_03_m"),
    (6, "dyn_skirtbackside_01_r",  "dyn_skirtbackside_04_r"),
    (7, "dyn_skirtside_01_r",      "dyn_skirtside_03_r"),
    (8, "dyn_skirtfrontside_01_r", "dyn_skirtfrontside_03_r"),
    (9, "dyn_skirtfront_01_r",     "dyn_skirtfront_03_r"),
]
SKIRT_ROOT_BONES = [f"alf_skirt_{c:02d}_root" for c in range(10)]
SKIRT_HEM_BONES = [f"alf_skirt_{c:02d}_hem" for c in range(10)]
# 洛天依式 5 链局部柔拱护裙 VRD（00 正前柔垂、01/09 大腿正上局部拉伸、02/08 低角侧膨），正侧 03/07 与后 3 链 (04/05/06) 全自由物理垂落防飞碟！
SKIRT_VRD_ROOT_BONES = [f"alf_skirt_{c:02d}_root" for c in (0, 1, 2, 8, 9)]
SKIRT_JIGGLE_ROOT_BONES = [f"alf_skirt_{c:02d}_root" for c in (3, 4, 5, 6, 7)]
PHYS_SKIRT_BONES = [b for c in range(10) for b in (f"alf_skirt_{c:02d}_root", f"alf_skirt_{c:02d}_hem")]

# 左右 2 根双节猫爪金属环垂带 = 4 骨（挂在对应前侧裙根 alf_skirt_02/08_root，蹲姿随裙摆外张不穿腿！）
PHYS_RIBBON_BONES = [
    "alf_ribbon_l_0", "alf_ribbon_l_1",
    "alf_ribbon_r_0", "alf_ribbon_r_1",
]

# 2) 头发 & 头饰 26 骨（全部挂 Head1）
PHYS_HAIR_BONES = [
    # 后发 5 链 × 2 节 = 10 骨
    "alf_hback_m_0", "alf_hback_m_1",
    "alf_hback_l_0", "alf_hback_l_1",
    "alf_hback_r_0", "alf_hback_r_1",
    "alf_hbside_l_0", "alf_hbside_l_1",
    "alf_hbside_r_0", "alf_hbside_r_1",
    # 侧发/下侧发 4 链 × 2 节 = 8 骨
    "alf_hside_l_0", "alf_hside_l_1",
    "alf_hside_r_0", "alf_hside_r_1",
    "alf_hsidedn_l_0", "alf_hsidedn_l_1",
    "alf_hsidedn_r_0", "alf_hsidedn_r_1",
    # 驱动 Hat01 白色蕾丝耳饰的左右 dyn_pigtail 2 链 × 2 节 = 4 骨
    "alf_pigtail_l_0", "alf_pigtail_l_1",
    "alf_pigtail_r_0", "alf_pigtail_r_1",
    # 前侧发 2 链 × 1 节 = 2 骨
    "alf_hfront_l", "alf_hfront_r",
    # 头顶呆毛 2 节 = 2 骨
    "alf_ahoge_0", "alf_ahoge_1",
]

# 3) 后腰 S 型猫尾能量管 4 骨（挂 Pelvis）
PHYS_TAIL_BONES = ["alf_tail_01", "alf_tail_02", "alf_tail_03", "alf_tail_04"]

# 4) 领结 & 腰饰 4 骨（0 胸骨）
PHYS_ACC_BONES = [
    "alf_bow_l", "alf_bow_r",           # 胸前大红领结下摆（挂 Spine4）
    "alf_pendant_r", "alf_chain_r",     # 右腰猫耳怀表与链条（挂 Pelvis）
]

ALL_58_SEC_BONES = (
    PHYS_SKIRT_BONES
    + PHYS_RIBBON_BONES
    + PHYS_HAIR_BONES
    + PHYS_TAIL_BONES
    + PHYS_ACC_BONES
)
assert len(ALL_58_SEC_BONES) == 58, f"Expected 58 sec bones, got {len(ALL_58_SEC_BONES)}"
assert len(set(ALL_58_SEC_BONES)) == 58

# 父骨映射表（严格满足父骨先于子骨）
SEC_PARENT_MAP: dict[str, str] = {}
for _c in range(10):
    SEC_PARENT_MAP[f"alf_skirt_{_c:02d}_root"] = "ValveBiped.Bip01_Pelvis"
    SEC_PARENT_MAP[f"alf_skirt_{_c:02d}_hem"] = f"alf_skirt_{_c:02d}_root"

SEC_PARENT_MAP["alf_ribbon_l_0"] = "alf_skirt_02_root"
SEC_PARENT_MAP["alf_ribbon_l_1"] = "alf_ribbon_l_0"
SEC_PARENT_MAP["alf_ribbon_r_0"] = "alf_skirt_08_root"
SEC_PARENT_MAP["alf_ribbon_r_1"] = "alf_ribbon_r_0"

for _pref in ("alf_hback_m", "alf_hback_l", "alf_hback_r", "alf_hbside_l", "alf_hbside_r",
              "alf_hside_l", "alf_hside_r", "alf_hsidedn_l", "alf_hsidedn_r",
              "alf_pigtail_l", "alf_pigtail_r"):
    SEC_PARENT_MAP[f"{_pref}_0"] = "ValveBiped.Bip01_Head1"
    SEC_PARENT_MAP[f"{_pref}_1"] = f"{_pref}_0"

SEC_PARENT_MAP["alf_hfront_l"] = "ValveBiped.Bip01_Head1"
SEC_PARENT_MAP["alf_hfront_r"] = "ValveBiped.Bip01_Head1"
SEC_PARENT_MAP["alf_ahoge_0"] = "ValveBiped.Bip01_Head1"
SEC_PARENT_MAP["alf_ahoge_1"] = "alf_ahoge_0"

SEC_PARENT_MAP["alf_tail_01"] = "ValveBiped.Bip01_Pelvis"
SEC_PARENT_MAP["alf_tail_02"] = "alf_tail_01"
SEC_PARENT_MAP["alf_tail_03"] = "alf_tail_02"
SEC_PARENT_MAP["alf_tail_04"] = "alf_tail_03"

SEC_PARENT_MAP["alf_bow_l"] = "ValveBiped.Bip01_Spine4"
SEC_PARENT_MAP["alf_bow_r"] = "ValveBiped.Bip01_Spine4"
SEC_PARENT_MAP["alf_pendant_r"] = "ValveBiped.Bip01_Pelvis"
SEC_PARENT_MAP["alf_chain_r"] = "ValveBiped.Bip01_Pelvis"

assert set(SEC_PARENT_MAP.keys()) == set(ALL_58_SEC_BONES)

# P3 VRD 骨数：4 前臂 (Ulna/Wrist) + 2 足 IK (alf_foot_l/r) + 5 洛天依式局部柔拱护裙根 = 11 根
# P4 Jiggle 骨数：58 - 5 = 53 根（全部锁长 0x0031）
ALL_JIGGLE_BONES = [b for b in ALL_58_SEC_BONES if b not in set(SKIRT_VRD_ROOT_BONES)]
assert len(ALL_JIGGLE_BONES) == 53, f"Expected 53 jiggle bones, got {len(ALL_JIGGLE_BONES)}"

EXPECTED_3P_PROCTYPE_BASE = {0: 128}
EXPECTED_3P_PROCTYPE_VRD = {0: 117, 2: 11}
EXPECTED_3P_PROCTYPE_REMAKE = {0: 64, 2: 11, 5: 53}

# Metadata（严格遵守门禁 2 规范）
ADDON_AUTHOR = "Gemini 4 Neon"
ADDON_TITLE_ZOEY = f"{CHAR_CN_NAME}替换佐伊"
ADDON_DESC_ZOEY = f"{CHAR_CN_NAME}替换佐伊"
