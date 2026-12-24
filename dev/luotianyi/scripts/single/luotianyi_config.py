# -*- coding: utf-8 -*-
"""
《极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依》（Ver 1.0.3）-> L4D2 路易斯（Louis / manager）单人替换工程总配置。

已与用户确认锁定的核心规格：
- 版权与使用边界：仅限本地个人自用（严格遵守原目录 Credits.txt 借物边界，严禁公开发布/二次配布/商用，严禁改动原只读目录）
- 替换目标：Louis（路易斯）单人完整闭环（官方无 _light 过场模）：
  * 3P 主模: models/survivors/survivor_manager.mdl（方案 A2 1164 序列 = 1013 官方 + 149 pad + reference/proportions，
    ragdoll@10，Gate 8 616/616 舞蹈 1341..1956 零偏移零撞车）
  * 1P 手模: models/weapons/arms/v_arms_louis.mdl（官方 dlc2 原生 59 骨零偏差底座 + 4 根左右手腕垂丝带双节锁长物理骨 = 63 骨，
    idle 严格 0x0 无 loop；完整保留手臂皮肤 + 10 片蓝美甲 + 缠绕丝带 + 半透明薄纱泡泡袖含金边/金线 + 水晶手镯 + 腕结与飘动垂带）
  * VGUI: s_panel_manager (512^2 0x000C) / select_louis (512^2 0x000C) / s_panel_manager_incap (512x256 透明扩边 0x200C)
    + 256^2 Baseline RGB addonimage.jpg
- 3P 身高比例：MODEL_SCALE_3P = 1.00 原比例（1 MMD = 0.08m = 3.1496063"，鞋底接地 z_min = 0.02"，眼高 ~54.36"）
- 材质着色：纯 VertexLitGeneric 零前置（不使用 PBR / NekoShader / NekoToon）：
  * 删除 5 个 100% 共面 AL 叠壳与 2 个头内隐藏面，零减面保留全部 120,335 有效三角面（6-BodyPart 分块）
  * 束腰 AL 烘焙为独立 $EmissiveBlendBaseTexture；4 处真半透明薄纱将 AL 金纹/金脉无损 Alpha-Over 烘焙进 $basetexture
    （$translucent 材质不混开 $EmissiveBlendEnabled，杜绝 Source 1 multi-pass 深度排序冲突）
  * 4 张纯色贴图合并为 256^2 2x2 调色板，5 张小饰品贴图合并为 1024x512 图集，全量 VTF 7.2 RGBA8888 + 40 轮 UV Padding
  * 3P 全部 VMT 强制携带 $nodecal 1，总材质数 <= 32
- 翅膀与蝴蝶：精灵大翅膀 100% 保留原比例；5 只蝴蝶全保留（opaque + $nocull 0 消除 88.4% 共面反向面闪烁与排序穿帮）
- 3P 骨骼体系（128 / 128 骨，含 2026-12-06 倒地 Pelvis 居中与 ikautoplaylock 修复）：
  * 70 骨底座 = 68 精简 Zoey ValveBiped（Pelvis 对齐髋中点，6 挂点骨精确转挂，保留 29 官方挂点）+ 2 根 Remilia 双骨足部 IK Helper
  * 58 根二级骨 = 30 共享 10 链三层大蓬裙 (10 归零 VRD 根骨 + 10 mid + 10 hem) + 8 双马尾 (4x2) + 6 长鬓发 (3x2)
                 + 3 前刘海/八字鬓 + 4 后背/脖颈对称丝带 + 2 精灵大翅膀 + 3 空中浮蝶 + 2 左右手腕垂丝带
  * proctype = {0: 64, 2: 16, 5: 48}（4 前臂 VRD + 2 脚部 IK VRD + 10 归零护裙 VRD；48 根全锁长 0x0031 物理骨）
"""
from __future__ import annotations

import os
import shutil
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
# 工程目录
# ---------------------------------------------------------------------------
_ws_env = os.environ.get("L4D2_WORKSPACE_ROOT", "").strip()
WORKSPACE_ROOT = Path(_ws_env) if _ws_env else Path(__file__).resolve().parents[4]
PROJECT_ROOT = WORKSPACE_ROOT / "dev" / "luotianyi"
REFERENCES_DIR = PROJECT_ROOT / "references"
ORIG_SRC_DIR = REFERENCES_DIR / "orig_src"
ORIG_TEX_DIR = REFERENCES_DIR / "orig_tex"

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SOURCE_DIR = PROJECT_ROOT / "source"
SHARED_DIR = SOURCE_DIR / "shared"
QC_DIR = SOURCE_DIR / "qc"
ANIMS_DIR = SHARED_DIR / "anims"

GAME_BASE_DIR = PROJECT_ROOT / "game_base"
GAME_VRD_DIR = PROJECT_ROOT / "game_vrd"
GAME_REMAKE_DIR = PROJECT_ROOT / "game_remake"
QA_DIR = PROJECT_ROOT / "qa"
ROLLBACK_DIR = PROJECT_ROOT / "rollback"
DELIVERY_DIR = PROJECT_ROOT / "delivery"

# ---------------------------------------------------------------------------
# 外部只读源与固定工具链（严禁修改！可通过环境变量覆写外部路径）
# ---------------------------------------------------------------------------
_src_pmx_env = os.environ.get("LTY_SRC_PMX_DIR", "").strip()
SRC_PMX_DIR = (
    Path(_src_pmx_env)
    if _src_pmx_env
    else (WORKSPACE_ROOT / "assets" / "[Ver1.0.3]极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依")
)
SRC_PMX_FILE = SRC_PMX_DIR / "极昼星蝶 · 夜蝶回想圆舞曲 · 洛天依.Pmx"

TOOLS_DIR = WORKSPACE_ROOT / "tools"
HOST_PYTHON = TOOLS_DIR / "python" / "python.exe"
NEKOMDL_EXE = TOOLS_DIR / "nekomdl-v2.3.0" / "nekomdl.exe"
BLENDER_EXE = _resolve_external_path(("LTY_BLENDER_EXE", "BLENDER_EXE"), r"Blender\blender.exe", exe_name="blender")
L4D2_DIR = _resolve_external_path(("LTY_L4D2_DIR", "L4D2_ROOT"), "Left 4 Dead 2")
VPK_EXE = L4D2_DIR / "bin" / "vpk.exe"

SUGAR_8IN1_DIR = WORKSPACE_ROOT / "dev" / "sugar"
NOCTURNE_ZOEY_DIR = WORKSPACE_ROOT / "dev" / "nocturne"
SHINANO_8IN1_DIR = WORKSPACE_ROOT / "dev" / "shinano_outfit1"
XIAOYU_DIR = WORKSPACE_ROOT / "dev" / "tushan_xiaoyu"
SOURCEIO_PARENT = TOOLS_DIR / "_sourceio"

DEV_SHARED_MATERIALS = WORKSPACE_ROOT / "dev" / "shared" / "materials"
LIGHTWARP_ANIME_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime.vtf"
LIGHTWARP_SKIN_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime_skin.vtf"

# ---------------------------------------------------------------------------
# Louis 目标契约与 1.00x 原比例尺
# ---------------------------------------------------------------------------
MMD_TO_METERS = 0.08
METERS_TO_INCHES = 39.37007874
MODEL_SCALE_3P = 1.11
MMD_TO_INCHES = MMD_TO_METERS * METERS_TO_INCHES * MODEL_SCALE_3P  # 3.496062992 in/MMD @ 1.11x (eye_z ~ 60.7")
SHOES_TARGET_Z_MIN = 0.02
FOOT_IK_TARGET_Z = 2.60  # Remilia 双骨足部 IK：零权重 Bip01_L/R_Foot 下移目标 Z，专治水晶高跟鞋站蹲陷地与翘尖

LOUIS_3P_MDL_REL = "models/survivors/survivor_manager.mdl"
LOUIS_1P_MDL_REL = "models/weapons/arms/v_arms_louis.mdl"

LOUIS_VGUI_NAMES = {
    "panel": "s_panel_manager",
    "incap": "s_panel_manager_incap",
    "lobby": "select_louis",
}

LOUIS_OFFICIAL_SEQS = 1013
LOUIS_DANCE_PAD = 149
LOUIS_EXPECTED_SEQS = LOUIS_OFFICIAL_SEQS + LOUIS_DANCE_PAD + 2  # 1164 (Plan A2)
LOUIS_EXPECTED_RAGDOLL_IDX = 10

EXPECTED_3P_BONES = 128
EXPECTED_3P_PROCTYPE = {0: 64, 2: 11, 5: 53}
EXPECTED_1P_BASE_BONES = 59
EXPECTED_1P_JIGGLE_BONES = 4
EXPECTED_1P_BONES = EXPECTED_1P_BASE_BONES + EXPECTED_1P_JIGGLE_BONES  # 63
EXPECTED_3P_TRIS = 120335          # SMD 总输出三角面（含原厂蝴蝶 [66] 自带 1,392 个零面积退化面）
EXPECTED_3P_COMPILED_TRIS = 118943 # NekoMDL 2.3.0 自动剔除 1,392 个零面积退化面后的 100% 有效可见三角面

# 材质独立隔离路径（预留 1转8 复用接口）
MAT_ROOT_3P = "models/survivors/luotianyi_starry_louis"
MAT_ROOT_1P = "models/weapons/arms/luotianyi_starry_louis"
CDMATERIALS_3P = [f"{MAT_ROOT_3P}/"]
CDMATERIALS_1P = [f"{MAT_ROOT_1P}/"]

RELEASE_VERSION = "1.0.5"
DELIVERY_VPK_NAME = f"【求生之路2】极昼星蝶洛天依_路易斯替换_{RELEASE_VERSION}.vpk"

# ---------------------------------------------------------------------------
# 材质清理与归并配置（69 PMX 材质 -> 21 基础 Source 材质 + 少量 *_sided <= 32）
# ---------------------------------------------------------------------------
# 剔除的 7 个 PMX 材质：
#   5 个 100% 共面 AL 自发光叠壳（无损吸收烘焙至对应基础层）: 17(束腰AL), 50(外裙AL), 52(外裙2AL), 55(手袖AL), 68(翅膀AL)
#   2 个头内隐藏叠面: 9(表情), 65(脸红)
DROP_PMX_MATS: set[int] = {9, 17, 50, 52, 55, 65, 68}

PMX_MAT_TO_SOURCE: dict[int, str] = {
    # Face & Eyes
    0: "lty_face", 1: "lty_face", 2: "lty_face", 3: "lty_face", 4: "lty_face", 5: "lty_face",
    6: "lty_eyelash",
    7: "lty_eye",
    8: "lty_eye_hl",
    # Body & Nails
    10: "lty_body", 11: "lty_body",
    # Solid Palette Cloth (matte cloth/ribbons/inner skirt/panties/feathers/hairbands)
    12: "lty_palette_cloth", 13: "lty_palette_cloth", 14: "lty_palette_cloth", 15: "lty_palette_cloth",
    19: "lty_palette_cloth", 23: "lty_palette_cloth", 24: "lty_palette_cloth", 25: "lty_palette_cloth",
    32: "lty_palette_cloth", 33: "lty_palette_cloth", 34: "lty_palette_cloth", 35: "lty_palette_cloth",
    38: "lty_palette_cloth",
    # Solid Palette Gold/Trim/Gems (glossy trim/earrings/necklace/hair highlights)
    21: "lty_palette_gold", 28: "lty_palette_gold", 30: "lty_palette_gold", 31: "lty_palette_gold",
    36: "lty_palette_gold", 37: "lty_palette_gold", 39: "lty_palette_gold", 45: "lty_palette_gold",
    53: "lty_palette_gold",
    # Corset (opaque + EmissiveBlend from [17])
    16: "lty_corset",
    # 5-in-1 Accessory Atlas (opaque)
    18: "lty_acc_atlas", 20: "lty_acc_atlas", 26: "lty_acc_atlas", 58: "lty_acc_atlas",
    62: "lty_acc_atlas", 63: "lty_acc_atlas",
    # Crystal (shoes/crown/bracelets/chest gem -> opaque glossy)
    22: "lty_crystal", 27: "lty_crystal", 29: "lty_crystal", 57: "lty_crystal",
    # Hair
    40: "lty_hair_front", 41: "lty_hair_front", 42: "lty_hair_front",
    43: "lty_hair_back", 44: "lty_hair_back", 46: "lty_hair_back", 47: "lty_hair_back", 48: "lty_hair_back",
    # Cutout / Opaque Ribbon / Flowers / Butterflies
    56: "lty_leg_frill",
    59: "lty_ribbon",
    60: "lty_flower", 64: "lty_flower",
    61: "lty_stamen",
    66: "lty_butterfly",
    # 4 True Translucent Sheer Layers (strictly back-to-front in final BodyPart)
    49: "lty_skirt_outer1",
    51: "lty_skirt_outer2",
    54: "lty_sleeve",
    67: "lty_wings",
}
assert (set(PMX_MAT_TO_SOURCE.keys()) | DROP_PMX_MATS) == set(range(69)), "PMX material mapping incomplete!"
assert not (set(PMX_MAT_TO_SOURCE.keys()) & DROP_PMX_MATS), "PMX material overlap with DROP!"

# 4 张纯色贴图 -> 256x256 2x2 调色板槽位 (qx, qy)
PALETTE_TEX_QUADS: dict[str, tuple[int, int]] = {
    "tex/1.png": (0, 0),  # 亮金黄 (255, 240, 0)
    "tex/2.png": (1, 0),  # 深靛蓝 (63, 76, 141)
    "tex/3.png": (0, 1),  # 深海蓝 (49, 74, 110)
    "tex/z.png": (1, 1),  # 浅冰蓝 (175, 198, 233)
}

# 5 张全不透明小饰品贴图 -> 1024x512 (4x2 槽位, 每格 256x256 = 236x236 内容 + 10px 边缘复制防渗色)
ACC_ATLAS_SLOTS: dict[int, tuple[str, int, int]] = {
    18: ("Tex1/PD00072_D.png",          0, 0),
    20: ("Tex1/S0055ANE_2_01_01_D.png", 1, 0),
    58: ("Tex1/S0055ANE_2_01_01_D.png", 1, 0),
    26: ("Tex1/PAHE00008_01_D.png",     2, 0),
    62: ("Tex1/PANE00026_01_01_D.png",  3, 0),
    63: ("Tex1/PANE00026_01_02_D.png",  0, 1),
}

# 薄壁反向面明确需单面化 ($nocull 0) 的特定原 PMX 材质（自动拆出 *_sided 槽避免 Z-fighting 闪烁）
SIDED_PMX_MAT_OVERRIDES: dict[int, str] = {
    35: "lty_palette_cloth_sided",  # 髪饰-2 (薄壁 52%~100%)
    36: "lty_palette_gold_sided",   # 髪饰-3 (薄壁 52%~100%)
    48: "lty_hair_back_sided",      # 八字鬓 (薄壁 7.3%)
    63: "lty_acc_atlas_sided",      # 花朵镶边 (薄壁 13.5%)
}

# 3P 6-BodyPart 无损分块（120,335 有效三角面零减面，bp_sheer_wings 置末且仅含 4 真半透明层控序）
BODYPARTS_3P = [
    ("face",        [0, 1, 2, 3, 4, 5, 6, 7, 8]),                                                     # 5,058 tris (BP0 承载 22 帧纯净 VTA)
    ("hair_back",   [43, 44, 45, 46, 47, 48]),                                                        # 31,355 tris
    ("head_acc",    [24, 25, 26, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 60, 61, 64]),# 21,027 tris
    ("body_upper",  [10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 27, 53, 56, 57, 58, 59, 62, 63]),# 36,074 tris
    ("skirt_inner", [19, 28, 66]),                                                                    # 14,852 tris (内裙 + 裙宝石 + 不透明蝴蝶，早于半透绘制)
    ("sheer_wings", [49, 51, 54, 67]),                                                                # 11,969 tris (4 真半透按 内外顺序严格排序)
]
_bp_all = [m for _, ms in BODYPARTS_3P for m in ms]
assert len(_bp_all) == len(set(_bp_all)), "Duplicate PMX mat across BodyParts!"
assert set(_bp_all) == set(PMX_MAT_TO_SOURCE.keys()), "BodyParts must partition all non-dropped PMX mats!"

# bp_sheer_wings 内部严格由内到外的绘制次序
SHEER_MAT_ORDER = ["lty_skirt_outer1", "lty_skirt_outer2", "lty_sleeve", "lty_wings"]

# ---------------------------------------------------------------------------
# 3P 128 骨方案：70 骨底座 + 58 根二级骨 = 128 / 128 骨
# ---------------------------------------------------------------------------
DROP_6_ATTACHMENT_BONES = {
    "ValveBiped.attachment_armL_T",
    "ValveBiped.attachment_armR_T",
    "ValveBiped.attachment_bandage_armL",
    "ValveBiped.attachment_bandage_legL",
    "ValveBiped.attachment_bandage_legR",
    "ValveBiped.forward",
}

FOOT_HELPER_BONES = [
    ("lty_foot_l", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot"),
    ("lty_foot_r", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot"),
]

# 1. 共享 10 链三层大蓬裙 30 骨 (Manuka 式前 3 链前向局部拱门 + 前侧 02/08 隐形侧膨柔随 VRD + 后 5 链纯柔软物理根 + 10 mid + 10 hem)
SKIRT_ROOT_BONES = [f"lty_skirt_{c:02d}_root" for c in range(10)]
SKIRT_VRD_ROOT_BONES = [f"lty_skirt_{c:02d}_root" for c in (0, 1, 2, 8, 9)]
SKIRT_JIGGLE_ROOT_BONES = [f"lty_skirt_{c:02d}_root" for c in (3, 4, 5, 6, 7)]
SKIRT_MID_BONES = [f"lty_skirt_{c:02d}_mid" for c in range(10)]
SKIRT_HEM_BONES = [f"lty_skirt_{c:02d}_hem" for c in range(10)]
PHYS_SKIRT_BONES = [b for c in range(10) for b in (f"lty_skirt_{c:02d}_root", f"lty_skirt_{c:02d}_mid", f"lty_skirt_{c:02d}_hem")]

# 2. 双马尾长发 8 骨 (4x2，含纠偏后的左/右马尾丝带)
PHYS_TWINTAIL_BONES = [f"lty_twintail_{s}_{i}" for s in ("l", "r") for i in range(4)]

# 3. 左右前侧长鬓发 6 骨 (3x2)
PHYS_SIDEHAIR_BONES = [f"lty_sidehair_{s}_{i}" for s in ("l", "r") for i in range(3)]

# 4. 前刘海 / 左右八字鬓 3 骨
PHYS_BANG_BONES = ["lty_bang_m", "lty_bang_l", "lty_bang_r"]

# 5. 后背 / 脖颈对称主丝带 4 骨
PHYS_RIBBON_BONES = ["lty_backrib_l", "lty_backrib_r", "lty_neckrib_l", "lty_neckrib_r"]

# 6. 精灵大翅膀 2 骨 (原比例保留)
PHYS_WING_BONES = ["lty_wing_l", "lty_wing_r"]

# 7. 3 只空中漂浮蝴蝶 3 骨
PHYS_BFLY_BONES = ["lty_bfly_a", "lty_bfly_b", "lty_bfly_c"]

# 8. 左右手腕垂丝带 2 骨
PHYS_WRIB_BONES = ["lty_wrib_l", "lty_wrib_r"]

ALL_58_SEC_BONES = (
    PHYS_SKIRT_BONES
    + PHYS_TWINTAIL_BONES
    + PHYS_SIDEHAIR_BONES
    + PHYS_BANG_BONES
    + PHYS_RIBBON_BONES
    + PHYS_WING_BONES
    + PHYS_BFLY_BONES
    + PHYS_WRIB_BONES
)
assert len(ALL_58_SEC_BONES) == 58, f"Expected 58 sec bones, got {len(ALL_58_SEC_BONES)}"
assert len(set(ALL_58_SEC_BONES)) == 58

ALL_JIGGLE_BONES = [b for b in ALL_58_SEC_BONES if b not in set(SKIRT_VRD_ROOT_BONES)]
assert len(ALL_JIGGLE_BONES) == 53, f"Expected 53 jiggle bones, got {len(ALL_JIGGLE_BONES)}"
ALL_48_JIGGLE_BONES = ALL_JIGGLE_BONES  # 向后兼容别名

# 二级骨父骨映射（严格保证父骨排在子骨之前）
SEC_PARENT_MAP: dict[str, str] = {}
for _c in range(10):
    SEC_PARENT_MAP[f"lty_skirt_{_c:02d}_root"] = "ValveBiped.Bip01_Pelvis"
    SEC_PARENT_MAP[f"lty_skirt_{_c:02d}_mid"] = f"lty_skirt_{_c:02d}_root"
    SEC_PARENT_MAP[f"lty_skirt_{_c:02d}_hem"] = f"lty_skirt_{_c:02d}_mid"

for _s in ("l", "r"):
    SEC_PARENT_MAP[f"lty_twintail_{_s}_0"] = "ValveBiped.Bip01_Head1"
    for _i in range(1, 4):
        SEC_PARENT_MAP[f"lty_twintail_{_s}_{_i}"] = f"lty_twintail_{_s}_{_i - 1}"
    SEC_PARENT_MAP[f"lty_sidehair_{_s}_0"] = "ValveBiped.Bip01_Head1"
    SEC_PARENT_MAP[f"lty_sidehair_{_s}_1"] = f"lty_sidehair_{_s}_0"
    SEC_PARENT_MAP[f"lty_sidehair_{_s}_2"] = f"lty_sidehair_{_s}_1"

for _b in PHYS_BANG_BONES:
    SEC_PARENT_MAP[_b] = "ValveBiped.Bip01_Head1"

for _b in PHYS_RIBBON_BONES:
    SEC_PARENT_MAP[_b] = "ValveBiped.Bip01_Spine4"

SEC_PARENT_MAP["lty_wing_l"] = "ValveBiped.Bip01_Spine4"
SEC_PARENT_MAP["lty_wing_r"] = "ValveBiped.Bip01_Spine4"

SEC_PARENT_MAP["lty_bfly_a"] = "ValveBiped.Bip01_Spine4"
SEC_PARENT_MAP["lty_bfly_b"] = "ValveBiped.Bip01_Pelvis"
SEC_PARENT_MAP["lty_bfly_c"] = "ValveBiped.Bip01_Spine4"

SEC_PARENT_MAP["lty_wrib_l"] = "ValveBiped.Bip01_L_Wrist"
SEC_PARENT_MAP["lty_wrib_r"] = "ValveBiped.Bip01_R_Wrist"

assert set(SEC_PARENT_MAP.keys()) == set(ALL_58_SEC_BONES)

# 1P 手模追加 4 根双节物理飘动骨（左右手腕垂丝带）
ARMS_1P_JIGGLE_BONES = [
    ("lty_1p_wrib_l_0", "ValveBiped.Bip01_L_Hand"),
    ("lty_1p_wrib_l_1", "lty_1p_wrib_l_0"),
    ("lty_1p_wrib_r_0", "ValveBiped.Bip01_R_Hand"),
    ("lty_1p_wrib_r_1", "lty_1p_wrib_r_0"),
]

# 所有需要只读拷贝的源贴图（28 张）
SOURCE_TEX_FILES = [
    r"Tex\1.png",
    r"Tex\2.png",
    r"Tex\3.png",
    r"Tex\z.png",
    r"Tex\Morpho.bmp",
    r"Tex\Skin1.png",
    r"Tex\face_MikuAp02.png",
    r"Tex\tianyi.png",
    r"Tex\tianyi2.png",
    r"Tex1\03.png",
    r"Tex1\03-1.png",
    r"Tex1\Jade1_D.png",
    r"Tex1\PAHE00008_01_D.png",
    r"Tex1\PANE00026_01_01_D.png",
    r"Tex1\PANE00026_01_02_D.png",
    r"Tex1\PD00072_D.png",
    r"Tex1\S0012S_2_01_01_D.png",
    r"Tex1\S0043D_02_02_D.png",
    r"Tex1\S0043D_02_04_D.png",
    r"Tex1\S0050_2D_01_01_D.png",
    r"Tex1\S0050_2D_01_02_D.png",
    r"Tex1\S0055ANE_2_01_01_D.png",
    r"Tex1\S0057_2_11_01_D.png",
    r"Tex1\S0066_2ANE_01_01_D.png",
    r"Tex1\S0094_2D_01_01_D.png",
    r"Tex1\S0094_2D_01_02_D.png",
    r"Tex1\S0178D_06_01_D.png",
    r"Tex1\S0178D_06_02_D.png",
]
