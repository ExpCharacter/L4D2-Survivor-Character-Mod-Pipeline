# -*- coding: utf-8 -*-
"""
米蕾朵（Miredo v1.0.1, Original 原色）-> L4D2 Zoey（佐伊）单人母版（beta1）工程总配置。

严格对齐 docs/规划/Miredo_Zoey_制作规划.md 与用户拍板锁定参数：
- 源资产（绝对只读）：通过环境变量 `MIREDO_SRC_ZIP` 指定 `Miredo_Unitypackage_v1.0.1.zip`（默认 `assets/Miredo_Unitypackage_v1.0.1.zip`） -> Miredo.fbx + Original 原色贴图
- 单一工程目录：`dev/miredo/`（前缀 miredo）
- 首期交付路径：build/米蕾朵/beta1/米蕾朵_Zoey_beta1.vpk（严禁自动写入游戏 addons/ 或 addonlist.txt）
- 3P 姿态模式：tpose（0.0° 标准正交 T-Pose）
- 身高比例尺：MODEL_SCALE_3P = 1.22（眼高 ~57.46"，鞋底对齐 z_min = 0.0200"）
- 骨骼总计：126 / 128 骨（68 官骨 + 2 足 IK + 56 二级骨，留 2 骨余量）
- 嘴部闭颌策略：CLEAN_JAW_CLOSE = True（档位 A 官模级干净闭颌档）
- 材质与贴图：零前置纯 VertexLitGeneric + 全无损 2K VTF 7.2 RGBA8888
- 1P 手模：标准 Z-up 原生 59 官骨 + 裸手 Loop 细分/指蹼回锚/腕部防反撬 + 半透明白纱灯笼袖
- 版权红线：VN3 License（虚拟猫/蛸乃ゆえ），严禁公开再分发，仅作本地自用包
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
# 工程目录结构（统一规范 dev/miredo/）
# ---------------------------------------------------------------------------
_ws_env = os.environ.get("L4D2_WORKSPACE_ROOT", "").strip()
WORKSPACE_ROOT = Path(_ws_env) if _ws_env else Path(__file__).resolve().parents[4]
PROJECT_ROOT = WORKSPACE_ROOT / "dev" / "miredo"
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
CHAR_CN_NAME = "米蕾朵"
CHAR_CODE = "miredo"
RELEASE_VERSION = "beta4"
DELIVERY_DIR = WORKSPACE_ROOT / "build" / CHAR_CN_NAME / RELEASE_VERSION
DELIVERY_VPK_NAME = f"{CHAR_CN_NAME}_Zoey_{RELEASE_VERSION}.vpk"
DELIVERY_VPK_PATH = DELIVERY_DIR / DELIVERY_VPK_NAME

# ---------------------------------------------------------------------------
# 只读源资产路径（严禁修改！可通过环境变量 MIREDO_SRC_ZIP 覆写本机源包路径）
# ---------------------------------------------------------------------------
_src_zip_env = os.environ.get("MIREDO_SRC_ZIP", "").strip()
SRC_ZIP_FILE = Path(_src_zip_env) if _src_zip_env else (WORKSPACE_ROOT / "assets" / "Miredo_Unitypackage_v1.0.1.zip")
SRC_UNITYPACKAGE_MEMBER = "Miredo Unitypackage v1.0.1/Unitypackage/MiredoVRC.unitypackage"
LOCAL_FBX_COPY = REFERENCES_DIR / "Miredo.fbx"
LOCAL_PREFAB_COPY = REFERENCES_DIR / "Miredo.prefab"
SOURCE_SHA256_JSON = REFERENCES_DIR / "source_sha256.json"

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
GAME_ADDONS_VPK_CHECK = L4D2_DIR / "left4dead2" / "addons" / DELIVERY_VPK_NAME

DEV_SHARED_DIR = WORKSPACE_ROOT / "dev" / "shared"
DEV_SHARED_LIB = DEV_SHARED_DIR / "lib"
DEV_SHARED_SEQUENCES = DEV_SHARED_DIR / "sequences"
DEV_SHARED_QC_TEMPLATES = DEV_SHARED_DIR / "qc_templates"
DEV_SHARED_MATERIALS = DEV_SHARED_DIR / "materials"

OFFICIAL_ZOEY_68_REF_SMD = DEV_SHARED_QC_TEMPLATES / "zoey_official_68_ref.smd"
LIGHTWARP_ANIME_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime.vtf"
LIGHTWARP_SKIN_SRC = DEV_SHARED_MATERIALS / "lightwarp_anime_skin.vtf"

# ---------------------------------------------------------------------------
# 核心锁定参数（已拍板，严禁偏离）
# ---------------------------------------------------------------------------
METERS_TO_INCHES = 39.37007874
MODEL_SCALE_3P = 1.22
POSE_MODE = "tpose"            # 标准 0.0° 正交 T-Pose
ARM_DROP_DEG = 0.0
CLAVICLE_DROP_DEG = 16.5       # 平肩防耸肩初稿压肩角（P2 对比 16.5° vs 23.0° 核验）
SHOES_TARGET_Z_MIN = 0.02
FOOT_IK_TARGET_Z = 2.55        # 厚底粗方高跟玛丽珍鞋（真实跟差 ~1.01"@1.22x）：双骨隔离足 IK 高度

CLEAN_JAW_CLOSE = True         # 档位 A 官模级干净闭颌档
HYBRID_PBR = False             # 零前置纯 VertexLitGeneric
VTF_LOSSLESS = True            # 全无损 2K VTF 7.2 RGBA8888

# Unity Miredo.prefab 默认非零形态键（P0 校验并以 prefab 实测结果复核）
UNITY_DEFAULT_SHAPEKEYS: dict[str, dict[str, float]] = {
    "Body2": {
        "Body_FootHeelHigh": 0.53,
        "BodyShrinkAnker_L": 1.0,
        "BodyShrinkAnker_R": 1.0,
        "BodyShrinkLowerLeg_L": 1.0,
        "BodyShrinkLowerLeg_R": 1.0,
        "BodyShrinkKnee_L": 1.0,
        "BodyShrinkKnee_R": 1.0,
        "BodyShrinkUpperLeg1_L": 1.0,
        "BodyShrinkUpperLeg1_R": 1.0,
        "BodyShrinkUpperLeg2_L": 1.0,
        "BodyShrinkUpperLeg2_R": 1.0,
    },
    "ClothTigth": {
        "Body_FootHeelHigh": 0.53,
    },
    "ClothOnepiece": {
        "Onepiece_Tail": 1.0,
    },
}

# 剔除的隐藏叠面/默认不显示物件与材质
EXCLUDED_MESH_NAMES = frozenset({"ClothWristBand"})
EXCLUDED_MAT_PAIRS = frozenset({
    ("Body", "Expression"),
    ("Body", "ExpressionTearFlow"),
    ("Body2", "Expression"),
})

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

EXPECTED_3P_BONES = 128
EXPECTED_1P_BASE_BONES = 59
EXPECTED_3P_ATTACHMENTS = 31

MAT_ROOT_3P = "models/survivors/miredo_zoey"
MAT_ROOT_1P = "models/weapons/arms/miredo_zoey"
CDMATERIALS_3P = [f"{MAT_ROOT_3P}/"]
CDMATERIALS_1P = [f"{MAT_ROOT_1P}/"]

# 5 块固定 $body（零减面，bp_face 为 [0]，bp_translucent_gauze 置末尾）
BODYPARTS_3P = [
    "face",
    "body_tights_under",
    "dress_accessories",
    "hair_ears_tail_hat",
    "translucent_gauze",
]

# ---------------------------------------------------------------------------
# 128 / 128 骨架构定义（68 官骨 + 2 足 IK + 2 护披领 VRD + 56 二级骨 = 128 满编）
# ---------------------------------------------------------------------------
FOOT_HELPER_BONES = [
    ("miredo_foot_l", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot"),
    ("miredo_foot_r", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot"),
]

# 4 根护水手披领 VRD 矫正骨（挂于 L/R_Clavicle，枢纽对齐 L/R_UpperArm，
# 1:1 复刻原厂 Miredo.prefab __SodeNoTwist + __SodeAxisSplit(NT_XOnly) 双层解耦机制：
#   - miredo_cape_in_{l,r}: 内环单轴 Elev-Only（仅上下抬放、0 前摆、0 自转），保护前胸/内侧零撕裂且举枪零凹抹胸；
#   - miredo_cape_{l,r}:    外环全 3D 纯 Swing（步枪/双枪/手枪 100% 跟手包袖零穿模）！）
CAPE_HELPER_BONES = [
    ("miredo_cape_l",    "ValveBiped.Bip01_L_Clavicle", "ValveBiped.Bip01_L_UpperArm"),
    ("miredo_cape_r",    "ValveBiped.Bip01_R_Clavicle", "ValveBiped.Bip01_R_UpperArm"),
    ("miredo_cape_in_l", "ValveBiped.Bip01_L_Clavicle", "ValveBiped.Bip01_L_UpperArm"),
    ("miredo_cape_in_r", "ValveBiped.Bip01_R_Clavicle", "ValveBiped.Bip01_R_UpperArm"),
]

# 1) 8 链护裙 VRD 根骨 + 8 链下游物理骨 = 16 骨
SKIRT_VRD_ROOT_BONES = [f"miredo_skirt_r{i}" for i in range(8)]
SKIRT_HEM_BONES = [f"miredo_skirt_h{i}" for i in range(8)]

# 2) 后腰大燕尾长飘带 (2 链 × 2 节 = 4 骨)
BACKRIB_BONES = [
    "miredo_backrib_l_1", "miredo_backrib_l_2",
    "miredo_backrib_r_1", "miredo_backrib_r_2",
]

# 3) 标志性 C 字长猫尾 (1 链 × 5 节 = 5 骨)
TAIL_BONES = [f"miredo_tail_{i}" for i in range(1, 6)]

# 4) 双猫耳 (2 链 × 2 节 = 4 骨)
EAR_BONES = [
    "miredo_ear_l_1", "miredo_ear_l_2",
    "miredo_ear_r_1", "miredo_ear_r_2",
]

# 5) 双马尾主束 (2 链 × 3 节 = 6 骨)
TWINTAIL_BONES = [
    "miredo_twintail_l_1", "miredo_twintail_l_2", "miredo_twintail_l_3",
    "miredo_twintail_r_1", "miredo_twintail_r_2", "miredo_twintail_r_3",
]

# 6) 披肩大波浪后长发 (5 主链 × 3 节 = 15 骨)
HAIRBACK_CHAIN_KEYS = ("c", "l1", "r1", "l2", "r2")
HAIRBACK_BONES = [
    f"miredo_hairback_{ck}_{seg}"
    for ck in HAIRBACK_CHAIN_KEYS
    for seg in (1, 2, 3)
]

# 7) 颊侧长鬓角 (2) + 呆毛 (1) + 小老鼠斜挎包本体 (1) = 4 骨（原贝雷帽 2 根 79 顶小装饰飘带并回 Head1，腾出 2 骨给双层护披领内环）
SIDEHAIR_BONES = ["miredo_sidehair_l", "miredo_sidehair_r"]
AHOGE_BONES = ["miredo_ahoge"]
HATRIB_BONES: list[str] = []
BAG_BONES = ["miredo_bag"]

ALL_56_SEC_BONES = (
    [b for i in range(8) for b in (SKIRT_VRD_ROOT_BONES[i], SKIRT_HEM_BONES[i])]
    + BACKRIB_BONES
    + TAIL_BONES
    + EAR_BONES
    + TWINTAIL_BONES
    + HAIRBACK_BONES
    + SIDEHAIR_BONES
    + AHOGE_BONES
    + HATRIB_BONES
    + BAG_BONES
)
assert len(ALL_56_SEC_BONES) == 54, f"Expected 54 sec bones, got {len(ALL_56_SEC_BONES)}"
assert len(set(ALL_56_SEC_BONES)) == 54

SEC_PARENT_MAP: dict[str, str] = {}
for _i in range(8):
    SEC_PARENT_MAP[SKIRT_VRD_ROOT_BONES[_i]] = "ValveBiped.Bip01_Pelvis"
    SEC_PARENT_MAP[SKIRT_HEM_BONES[_i]] = SKIRT_VRD_ROOT_BONES[_i]

for _s in ("l", "r"):
    SEC_PARENT_MAP[f"miredo_backrib_{_s}_1"] = "ValveBiped.Bip01_Pelvis"
    SEC_PARENT_MAP[f"miredo_backrib_{_s}_2"] = f"miredo_backrib_{_s}_1"

for _i, _tb in enumerate(TAIL_BONES):
    SEC_PARENT_MAP[_tb] = "ValveBiped.Bip01_Pelvis" if _i == 0 else TAIL_BONES[_i - 1]

for _s in ("l", "r"):
    SEC_PARENT_MAP[f"miredo_ear_{_s}_1"] = "ValveBiped.Bip01_Head1"
    SEC_PARENT_MAP[f"miredo_ear_{_s}_2"] = f"miredo_ear_{_s}_1"

for _s in ("l", "r"):
    SEC_PARENT_MAP[f"miredo_twintail_{_s}_1"] = "ValveBiped.Bip01_Head1"
    SEC_PARENT_MAP[f"miredo_twintail_{_s}_2"] = f"miredo_twintail_{_s}_1"
    SEC_PARENT_MAP[f"miredo_twintail_{_s}_3"] = f"miredo_twintail_{_s}_2"

for _ck in HAIRBACK_CHAIN_KEYS:
    SEC_PARENT_MAP[f"miredo_hairback_{_ck}_1"] = "ValveBiped.Bip01_Head1"
    SEC_PARENT_MAP[f"miredo_hairback_{_ck}_2"] = f"miredo_hairback_{_ck}_1"
    SEC_PARENT_MAP[f"miredo_hairback_{_ck}_3"] = f"miredo_hairback_{_ck}_2"

SEC_PARENT_MAP["miredo_sidehair_l"] = "ValveBiped.Bip01_Head1"
SEC_PARENT_MAP["miredo_sidehair_r"] = "ValveBiped.Bip01_Head1"
SEC_PARENT_MAP["miredo_ahoge"] = "ValveBiped.Bip01_Head1"
SEC_PARENT_MAP["miredo_bag"] = "ValveBiped.Bip01_Pelvis"

assert set(SEC_PARENT_MAP.keys()) == set(ALL_56_SEC_BONES)

# P3 VRD: 4 前臂 + 2 足 IK + 4 双层护披领 + 8 护裙根 = 18 根
# P4 Jiggle: 54 - 8 = 46 根（8 护裙下摆 + 4 后飘带 + 5 猫尾 + 4 猫耳 + 6 双马尾 + 15 后发 + 2 鬓角 + 1 呆毛 + 1 小老鼠包）
ALL_JIGGLE_BONES = [b for b in ALL_56_SEC_BONES if b not in set(SKIRT_VRD_ROOT_BONES)]
assert len(ALL_JIGGLE_BONES) == 46, f"Expected 46 jiggle bones, got {len(ALL_JIGGLE_BONES)}"

EXPECTED_3P_PROCTYPE_BASE = {0: 128}
EXPECTED_3P_PROCTYPE_VRD = {0: 110, 2: 18}
EXPECTED_3P_PROCTYPE_REMAKE = {0: 64, 2: 18, 5: 46}

# Metadata（严格遵守门禁 2 与规划文档）
ADDON_AUTHOR = "Gemini Neon"
ADDON_TITLE_ZOEY = f"{CHAR_CN_NAME}替换佐伊"
ADDON_DESC_ZOEY = f"{CHAR_CN_NAME}替换佐伊（原模型 © 仮想Voidcat，仅限本地自用）"


def shorten_miredo_sleeves_to_wrist(
    v_pos: "np.ndarray",
    tri_v: "np.ndarray",
    tri_mat: "np.ndarray",
    tri_mesh: "np.ndarray",
    meta: dict,
    src_bpos: dict,
    shift_in: float = 2.48,
    rad_scale: float = 1.00,
) -> tuple["np.ndarray", dict]:
    """
    3P / 1P 共享原语：将米蕾朵过长的盖手背萌袖缩短至手腕处（严格保留上臂/肩头/肘部不动）。
    - 双扣袖口（Cloth2 外筒/滚边/两颗猫耳扣子）刚体级沿 Forearm->Hand 轴回移 -shift_in，
      截面按 rad_scale 温和收拢并居中对准新手腕截面中心，四周均匀净空、防偏心穿皮肤；
    - 白纱灯笼袖（Cloth2Transparent）在肘部以下 (0 < t <= t_tip) 单调光滑回缩并过渡收口，
      袖端保持严密插入双扣袖口内部 0.76"，零裂缝、零折痕、保留蓬松灯笼袖弧度。
    """
    import numpy as np

    pos = v_pos.copy()
    mat_names = meta["material_names"]
    mesh_names = [m["name"] for m in meta["meshes"]]
    cs_idx = mesh_names.index("ClothSleeves")
    b2_idx = mesh_names.index("Body2")
    m_c2 = mat_names.index("Cloth2")
    m_c2t = mat_names.index("Cloth2Transparent")
    m_b2 = mat_names.index("Body2")

    cs_tris = np.flatnonzero(tri_mesh == cs_idx)
    b2_tris = np.flatnonzero((tri_mesh == b2_idx) & (tri_mat == m_b2))
    b2_vs = np.unique(tri_v[b2_tris].ravel())

    def _sstep(x: float) -> float:
        x = max(0.0, min(1.0, x))
        return x * x * (3.0 - 2.0 * x)

    info: dict = {"shift_in": shift_in, "rad_scale": rad_scale, "sides": {}}
    cuff_all: set[int] = set()
    slv_all: set[int] = set()

    for su in ("L", "R"):
        sgn = +1.0 if su == "L" else -1.0
        FA = np.asarray(src_bpos[f"LowerArm_{su}"], dtype=np.float64)
        HA = np.asarray(src_bpos[f"Hand_{su}"], dtype=np.float64)
        ax = HA - FA
        L_fa = float(np.linalg.norm(ax))
        u = ax / L_fa

        # 该侧双扣袖口顶点（含猫耳扣子，|x| > 15" 严格排除水手披领）
        cuff_vs = sorted({
            int(v)
            for ti in cs_tris
            if int(tri_mat[ti]) == m_c2
            for v in tri_v[ti]
            if pos[v, 0] * sgn > 15.0
        })
        # 该侧白纱灯笼袖顶点（|x| > 4.5" 严格排除水手披领）
        slv_vs = sorted({
            int(v)
            for ti in cs_tris
            if int(tri_mat[ti]) == m_c2t
            for v in tri_v[ti]
            if pos[v, 0] * sgn > 4.5
        })
        cuff_all.update(cuff_vs)
        slv_all.update(slv_vs)

        # 计算新手腕区（t ∈ [0.72, 1.04]）Body2 皮肤垂直于轴线的截面中心（用于袖口居中防擦手背）
        b2_side = b2_vs[(pos[b2_vs, 0] * sgn > 10.0) & (pos[b2_vs, 2] > 42.0) & (pos[b2_vs, 2] < 58.0)]
        t_b2 = np.dot(pos[b2_side] - FA, u) / L_fa
        wrist_b2 = pos[b2_side[(t_b2 >= 0.72) & (t_b2 <= 1.04)]]
        wrist_perp = wrist_b2 - (FA + np.outer(np.dot(wrist_b2 - FA, u), u))
        wrist_perp_ctr = wrist_perp.mean(axis=0)

        # 原袖口垂直于轴线的截面中心
        pc = pos[cuff_vs]
        cuff_perp = pc - (FA + np.outer(np.dot(pc - FA, u), u))
        cuff_perp_ctr = cuff_perp.mean(axis=0)

        # 1. 双扣袖口整体回移 -shift_in 并居中收拢至 rad_scale
        for vi in cuff_vs:
            p0 = pos[vi]
            s_proj = float(np.dot(p0 - FA, u))
            p_ax = FA + s_proj * u
            perp = p0 - p_ax
            new_perp = wrist_perp_ctr + (perp - cuff_perp_ctr) * rad_scale
            pos[vi] = FA + (s_proj - shift_in) * u + new_perp

        # 2. 白纱灯笼袖肘下 (0 < t <= t_tip) 光滑回缩与过渡收口
        ps = pos[slv_vs]
        t_slv = np.dot(ps - FA, u) / L_fa
        t_tip = float(t_slv.max())
        for idx_i, vi in enumerate(slv_vs):
            ti_val = float(t_slv[idx_i])
            if ti_val <= 0.0:
                continue
            p0 = pos[vi]
            s_proj = ti_val * L_fa
            p_ax = FA + s_proj * u
            perp = p0 - p_ax
            w_ax = (min(ti_val, t_tip) / max(1e-6, t_tip)) ** 1.15
            w_rad = _sstep((ti_val - 0.35) / max(0.10, t_tip - 0.35))
            # 径向从原位平滑过渡到居中 + rad_scale，确保袖端与袖口无缝衔接
            target_perp = wrist_perp_ctr + (perp - cuff_perp_ctr) * rad_scale
            new_perp = (1.0 - w_rad) * perp + w_rad * target_perp
            pos[vi] = FA + (s_proj - w_ax * shift_in) * u + new_perp

        # 记录回移后实测范围
        pc_n = pos[cuff_vs]
        ps_n = pos[slv_vs]
        dfh_c = np.dot(pc_n - FA, u) - L_fa
        dfh_s = np.dot(ps_n - FA, u) - L_fa
        info["sides"][su] = {
            "cuff_verts": len(cuff_vs),
            "slv_verts": len(slv_vs),
            "cuff_dist_from_Hand": [round(float(dfh_c.min()), 2), round(float(dfh_c.max()), 2)],
            "slv_tip_dist_from_Hand": round(float(dfh_s.max()), 2),
        }

    info["cuff_vids"] = cuff_all
    info["slv_vids"] = slv_all
    return pos, info
