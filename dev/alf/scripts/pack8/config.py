# -*- coding: utf-8 -*-
"""
《白银之城》阿芙（Alf）1 转 8 全生还者正式版套件配置（1.0.0）。

严格遵循工作区技能 l4d2-character-mod-pipeline 与交接契约：
- 仅复用经实机定型的单人 Zoey beta6（3P 继承 beta5_H1 零字节改动 + 精修 1P 手模）：
  * 3P：MODEL_SCALE_3P=1.14、标准 0.0° T-Pose + 16.5° 压肩、接地 0.02"、眼高 59.40"、
    Spine/Spine1/Spine2 三零权、128 骨满编 proctype={0:64, 2:11, 5:53}、
    7 块零减面 92,730 面 / 68,228 VVD 顶 / 0 共点权重分歧、29 挂点、59 官控 (jaw_drop@42) + mouth=1 + 22 帧 VTA、
    Remilia 双骨足 IK (alf_foot_l/r) + 5 链前侧柔拱护裙 VRD + 53 根全 0x0031 物理骨（含 S 型猫尾流光能量管与玻璃罩）；
  * 1P：标准 Z-up 原生 59 骨、idle=0x0、0 禁用骨、1 级保形折痕 Loop 细分裸手 + 袖口微扩净空 + 对称宽幅 PIP/DIP，
    28,496 面 / 16,670 VVD 顶 / 0 共点权重分歧；
  * 材质：已定型混合 PBR 路线（H1 奶樱粉 PBR 头发 + C1 净化 PBR 服装/配饰/头饰 + 白桃瓷白皮肤/脸/眼 + 暖橙红猫尾脉冲流光），
    3P 16 VMT (8 PBR, 6 VLG, 2 Unlit) / 27 VTF + 1P 5 VMT (4 PBR, 1 VLG) / 0 VTF + 4 张磁盘校验 MRAO；
  * VGUI：直接复用 qa/vgui_raw/ 已验收 Kotori 黄金大头占比原图生成全 8 人 24 组 512 VGUI 与 256 Baseline 封面；
- 独立分包材质命名空间严格隔离：alf_<role>（28 对两两 0 文件重叠）；
- 全 8 人整合包共享命名空间：alf_all（大贴图仅存 1 份）；
- 发布至正式版根目录 build/阿芙/1.0.0/（永不覆写 beta1..beta6 试作版本，严禁自动写入游戏目录）。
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
SRC_BLEND_FILE = scfg.SRC_BLEND_FILE
L4D2_DIR = scfg.L4D2_DIR
BLENDER_EXE = scfg.BLENDER_EXE
NEKOMDL_EXE = NEKOMDL

# ---------------------------------------------------------------------------
# 1.1.9 正式版（严格基于 1.1.7 手模基线 + §3.1 指蹼鞍点/虎口零跨指污染防拉伸修复 + §7.4 宽袖水密清零 Forearm 修复）：
# - 100% 保留 1.1.7 全部 3P/过场/比尔尸体模型、31 挂点与近战握持、全部 3P 材质（D2_C3 樱粉发 + 1.1.5 瓷白粉桃肌 + 混合 PBR）、
#   全部 5 份 1P VMT 与 512 VGUI 零变动，且 1P 16,670 顶点 / 28,496 三角面几何与 1.1.7 严格一致（max_3d_nn_diff <= 2.5e-5"）；
# - 1P 权重精准升级：
#   1) §3.1 解剖指蹼正中鞍点回锚（掌心 Hand 0.466~0.552 对称 50/50 两指过渡，保护独立指干零葫芦收腰）+ 虎口 F0-F1..4 跨指污染 110 -> 0；
#   2) §7.4 测试项修复：0 切开 / 0 收缩 / 0 新增内衬，全袖体 Forearm 权重清零 (0.000000)，puff_stripe & inner_cap 沿 t∈[0.20,0.825]
#      线性过渡 Forearm_driven -> Driven_ulna 并与翻边袖口接缝环逐点同权，三流派武器 (流派A/B/C + Hand Tester) 零脱轴零月牙缝零麻花扭曲。
# ---------------------------------------------------------------------------
RELEASE_VERSION = "1.1.9"
CHAR_CN_NAME = "阿芙"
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
# 材质隔离命名空间（alf_<role> / alf_all）
# ---------------------------------------------------------------------------
MAT_PREFIX = "alf"
OLD_MAT_3P = scfg.MAT_ROOT_3P  # models/survivors/alf_zoey
OLD_MAT_1P = scfg.MAT_ROOT_1P  # models/weapons/arms/alf_zoey


def new_mat_3p(mat_key: str) -> str:
    return f"models/survivors/{MAT_PREFIX}_{mat_key}"


def new_mat_1p(mat_key: str) -> str:
    return f"models/weapons/arms/{MAT_PREFIX}_{mat_key}"


# ---------------------------------------------------------------------------
# 阿芙 1.0.0 冻结母版规格契约（beta5_H1 3P + beta6 精修 1P 锁定）
# ---------------------------------------------------------------------------
MODEL_SCALE_3P = scfg.MODEL_SCALE_3P
POSE_MODE = scfg.POSE_MODE
ARM_DROP_DEG = scfg.ARM_DROP_DEG
CLAVICLE_DROP_DEG = scfg.CLAVICLE_DROP_DEG
FOOT_IK_TARGET_Z = scfg.FOOT_IK_TARGET_Z
FOOT_HELPER_NAMES = ("alf_foot_l", "alf_foot_r")
PBR_EMISSION_TINT = scfg.PBR_EMISSION_TINT  # "[0.055 0.055 0.058]"

LIGHT_MODELS: dict[str, tuple[str, str]] = {
    "zoey": ("survivors/survivor_teenangst_light.mdl", "animation_teenangst_light.qci"),
    "francis": ("survivors/survivor_biker_light.mdl", "animation_biker_light.qci"),
}

# 比尔牺牲静态尸体模型（仅打入 Bill 独立分包与含 Bill 的全 8 人整合包，其余 7 分包严格不含）
DEATHPOSE_ROLE_KEY = "bill"
DEATHPOSE_MDL_REL = "survivors/namvet/namvet_deathpose.mdl"
EXPECTED_DEATHPOSE_BONES = 1
EXPECTED_DEATHPOSE_TRIS = 92730

EXPECTED_3P_BONES = 128
EXPECTED_LIGHT_BONES = 128
EXPECTED_3P_PROCTYPE = {0: 64, 2: 11, 5: 53}
EXPECTED_3P_JIGGLE_COUNT = 53
EXPECTED_3P_ATTACHMENTS = 31
EXPECTED_3P_FLEX_CONTROLLERS = 59
EXPECTED_3P_FLEX_FRAMES = 22
EXPECTED_3P_MOUTH_COUNT = 1
EXPECTED_3P_VVD_VERTS = 68228
EXPECTED_3P_TRIS = 92730
EXPECTED_3P_EYE_POS = (0.0, 0.0, 59.4)
EXPECTED_3P_ZERO_SPINE_BONES = (
    "ValveBiped.Bip01_Spine",
    "ValveBiped.Bip01_Spine1",
    "ValveBiped.Bip01_Spine2",
)
EXPECTED_3P_BODYPARTS: list[tuple[str, int]] = [
    ("face", 4988),
    ("body_dress", 28565),
    ("body_acc", 25129),
    ("skin_tights", 11182),
    ("hair", 19984),
    ("hat", 1548),
    ("glass", 1334),
]
EXPECTED_IKAUTOPLAYLOCKS = [(2, 0.0, 1.0, 0), (3, 0.0, 1.0, 0)]
EXPECTED_LIGHT_SEQS = 11

# Phase 1 beta6 实测验收锁定的 1P 冻结契约
EXPECTED_1P_BONES = 59
EXPECTED_1P_PROCTYPE = {0: 59}
EXPECTED_1P_VVD_VERTS = 16670
EXPECTED_1P_TRIS = 28496

# 混合 PBR 材质规格（1.1.2 方案 A：VLG 樱粉发 + lightwarp_hair + hair_n + 方案 A 混合 PBR 服装/配饰/白丝/头饰 + 瓷润肤色）
EXPECTED_3P_VMT_COUNT = 16
EXPECTED_3P_VTF_COUNT = 27
EXPECTED_3P_SHADER_DIST = {"pbr": 7, "vertexlitgeneric": 7, "unlitgeneric": 2}
EXPECTED_1P_VMT_COUNT = 5
EXPECTED_1P_VTF_COUNT = 0
EXPECTED_1P_SHADER_DIST = {"pbr": 4, "vertexlitgeneric": 1}
EXPECTED_TOTAL_PBR_VMTS = 11
EXPECTED_MRAO_FILES = (
    "body_a_mrao.vtf",
    "body_b_mrao.vtf",
    "hat_mrao.vtf",
)

VGUI_SIZES = {
    "panel": (512, 512),
    "select": (512, 512),
    "incap": (512, 256),
}

ADDON_AUTHOR = scfg.ADDON_AUTHOR  # "Gemini Neon"


def expected_total_seqs(spec: SurvivorSpec) -> int:
    return spec.expected_official_seqs + bseq.DANCE_ALIGN_PAD_COUNTS[spec.key] + 2


def addon_title_for(role_key: str | None) -> str:
    """严格遵循 SKILL 门禁 2：只写 <角色名>替换<目标>，不含版本号与技术参数。"""
    if role_key is None:
        return f"{CHAR_CN_NAME}替换全8人"
    return f"{CHAR_CN_NAME}替换{ROLE_CN_SHORT[role_key]}"


def addon_desc_for(role_key: str | None) -> str:
    """严格遵循 SKILL 门禁 2 与交接文档：仅写角色替换说明，不含版本号/技术参数/互斥说明。"""
    return addon_title_for(role_key)


# 硬校验全部 9 个 VPK 文件名 GBK 长度 <= 60 字节
for _nm in [BUNDLE_VPK_NAME] + [split_vpk_name(s.key) for s in SURVIVORS]:
    _gbk = len(_nm.encode("gbk", errors="strict"))
    assert _gbk <= 60, f"VPK filename exceeds 60 GBK bytes: {_nm!r} ({_gbk}B)"
