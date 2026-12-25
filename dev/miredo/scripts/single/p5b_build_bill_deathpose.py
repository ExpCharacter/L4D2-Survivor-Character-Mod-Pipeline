# -*- coding: utf-8 -*-
"""
米蕾朵（Miredo）P5b 比尔牺牲静态尸体（models/survivors/namvet/namvet_deathpose.mdl）构建脚本：
直接调用公共底座 dev/shared/lib/bill_deathpose_kit.py，按米蕾朵 128 骨真实 proportions.smd 体型、
大蓬裙、C 字长猫尾、后腰大燕尾飘带、披肩大波浪后发/双马尾与小老鼠斜挎包逐模定制姿态参数。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import bill_deathpose_kit as dpkit  # noqa: E402

DEATHPOSE_SMD_DIR = cfg.SHARED_DIR / "deathpose"
DEATHPOSE_BP_NAMES = list(cfg.BODYPARTS_3P)
EXPECTED_3P_TRIS = 133184

# 米蕾朵专属二级骨微调（叠加在公共库 get_default_sitting_pose 靠墙屈膝静坐预设之上）
# MDL 空间：+X 朝前，+Y 朝左，+Z 朝上；Pelvis 已后仰 -13° 贴靠 x=0 背墙
MIREDO_SECONDARY_BONE_ROTS: dict[str, tuple[float, float, float]] = {
    # 0) 双层护露肩水手披领 VRD 骨（内环纯下垂零前摆、外环下垂+柔和前摆，0° 滚转，防止坐姿披领穿胸衣或牛角翘角）
    "miredo_cape_l":    (-40.0, 0.0, -14.0),
    "miredo_cape_r":    (40.0, 0.0, 14.0),
    "miredo_cape_in_l": (-34.0, 0.0, 0.0),
    "miredo_cape_in_r": (34.0, 0.0, 0.0),

    # 1) 8 链蓬松短裙（r0/r1 正前左/右, r2/r3 前侧左/右, r4/r5 后侧左/右, r6/r7 正后左/右）
    "miredo_skirt_r0": (2.0, -52.0, 2.0),
    "miredo_skirt_h0": (0.0, 24.0, 0.0),
    "miredo_skirt_r1": (-2.0, -60.0, -2.0),
    "miredo_skirt_h1": (0.0, 22.0, 0.0),
    "miredo_skirt_r2": (16.0, -40.0, 2.0),
    "miredo_skirt_h2": (6.0, 18.0, 0.0),
    "miredo_skirt_r3": (-16.0, -46.0, -2.0),
    "miredo_skirt_h3": (-6.0, 18.0, 0.0),
    "miredo_skirt_r4": (26.0, -20.0, 0.0),
    "miredo_skirt_h4": (10.0, -10.0, 0.0),
    "miredo_skirt_r5": (-26.0, -20.0, 0.0),
    "miredo_skirt_h5": (-10.0, -10.0, 0.0),
    "miredo_skirt_r6": (10.0, -36.0, 0.0),
    "miredo_skirt_h6": (4.0, -20.0, 0.0),
    "miredo_skirt_r7": (-10.0, -36.0, 0.0),
    "miredo_skirt_h7": (-4.0, -20.0, 0.0),

    # 2) 后腰大燕尾长飘带（顺左右侧前绕避开 x=0 背墙，绝不把人物顶离墙壁）
    "miredo_backrib_l_1": (22.0, -28.0, -58.0),
    "miredo_backrib_l_2": (12.0, -14.0, -30.0),
    "miredo_backrib_r_1": (-22.0, -28.0, 58.0),
    "miredo_backrib_r_2": (-12.0, -14.0, 30.0),

    # 3) 标志性 C 字长猫尾（原向后伸出 20"，紧绕右侧 -Y 裙外沿向前盘伏，严格贴墙且控宽于 y >= -17" 内）
    "miredo_tail_1": (0.0, 26.0, 108.0),
    "miredo_tail_2": (0.0, 12.0, 44.0),
    "miredo_tail_3": (0.0, 4.0, 32.0),
    "miredo_tail_4": (0.0, -4.0, 24.0),
    "miredo_tail_5": (0.0, -4.0, 18.0),

    # 4) 披肩大波浪后发（5 链 × 3 节：柔和前贴避开背墙，绝不把躯干顶离墙壁）
    "miredo_hairback_c_1":  (0.0, -24.0, 0.0),
    "miredo_hairback_c_2":  (0.0, -16.0, 0.0),
    "miredo_hairback_c_3":  (0.0, -10.0, 0.0),
    "miredo_hairback_l1_1": (8.0, -22.0, -10.0),
    "miredo_hairback_l1_2": (6.0, -14.0, -6.0),
    "miredo_hairback_l1_3": (4.0, -8.0, 0.0),
    "miredo_hairback_r1_1": (-8.0, -22.0, 10.0),
    "miredo_hairback_r1_2": (-6.0, -14.0, 6.0),
    "miredo_hairback_r1_3": (-4.0, -8.0, 0.0),
    "miredo_hairback_l2_1": (12.0, -20.0, -14.0),
    "miredo_hairback_l2_2": (8.0, -12.0, -6.0),
    "miredo_hairback_l2_3": (4.0, -6.0, 0.0),
    "miredo_hairback_r2_1": (-12.0, -20.0, 14.0),
    "miredo_hairback_r2_2": (-8.0, -12.0, 6.0),
    "miredo_hairback_r2_3": (-4.0, -6.0, 0.0),

    # 5) 双马尾主束（顺双肩柔和前垂）
    "miredo_twintail_l_1": (10.0, -14.0, -8.0),
    "miredo_twintail_l_2": (6.0, -10.0, -4.0),
    "miredo_twintail_l_3": (4.0, -6.0, 0.0),
    "miredo_twintail_r_1": (-10.0, -14.0, 8.0),
    "miredo_twintail_r_2": (-6.0, -10.0, 4.0),
    "miredo_twintail_r_3": (-4.0, -6.0, 0.0),

    # 6) 颊侧鬓角、猫耳、呆毛、贝雷帽飘带、小老鼠斜挎包
    "miredo_sidehair_l": (6.0, -10.0, 0.0),
    "miredo_sidehair_r": (-6.0, -10.0, 0.0),
    "miredo_ear_l_1":    (4.0, 6.0, 0.0),
    "miredo_ear_r_1":    (-4.0, 6.0, 0.0),
    "miredo_bag":        (-10.0, -34.0, -4.0),
}


def make_deathpose_qc_text(cdmaterials: str, smd_prefix: str = "../shared/deathpose") -> str:
    return dpkit.make_deathpose_qc_text(DEATHPOSE_BP_NAMES, cdmaterials, smd_prefix=smd_prefix)


def main(render_qa: bool = False) -> None:
    print("=== [P5b Miredo Bill Deathpose] Building via Shared bill_deathpose_kit ===")
    joint_rot = dpkit.get_default_sitting_pose(
        foot_helpers=("miredo_foot_l", "miredo_foot_r"),
        extra_bone_rots=MIREDO_SECONDARY_BONE_ROTS,
    )
    bp_smds = [(bp_name, cfg.SHARED_DIR / f"bp_{bp_name}.smd") for bp_name in DEATHPOSE_BP_NAMES]
    build_info = dpkit.build_deathpose_smds(
        proportions_smd=cfg.SHARED_DIR / "proportions.smd",
        bodypart_smds=bp_smds,
        out_smd_dir=DEATHPOSE_SMD_DIR,
        joint_rot=joint_rot,
        face_bp_name="face",
        face_vta_path=cfg.SHARED_DIR / "bp_face.vta",
        vta_frame_weights={1: 1.0, 2: 1.0, 7: 0.30},
        ground_bp_names=("body_tights_under",),
        soft_floor_bp_names=("dress_accessories", "hair_ears_tail_hat", "translucent_gauze"),
        report_joints=(
            "ValveBiped.Bip01_Pelvis",
            "ValveBiped.Bip01_Head1",
            "ValveBiped.Bip01_L_Hand",
            "ValveBiped.Bip01_R_Hand",
            "ValveBiped.Bip01_L_Foot",
            "ValveBiped.Bip01_R_Foot",
            "miredo_tail_5",
        ),
    )

    qc_path = cfg.QC_DIR / "namvet_deathpose.qc"
    qc_path.write_text(make_deathpose_qc_text(f"{cfg.MAT_ROOT_3P}/"), encoding="utf-8")
    dpkit.assert_deathpose_qc_gates(qc_path, DEATHPOSE_BP_NAMES, cfg.MAT_ROOT_3P)

    print("\n=== [P5b Miredo Bill Deathpose] Compiling via NekoMDL 2.3.0 & Verifying Binary ===")
    dp_base = dpkit.compile_deathpose_qc(qc_path, cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p5b_nekomdl_deathpose.log")
    rep = dpkit.verify_deathpose_mdl(
        dp_base.with_suffix(".mdl").read_bytes(),
        dp_base.with_suffix(".vvd").read_bytes(),
        dp_base.with_suffix(".dx90.vtx").read_bytes(),
        tag="miredo_p5b_deathpose",
        mat_3p_rel=cfg.MAT_ROOT_3P,
        expected_tris=EXPECTED_3P_TRIS,
    )
    rep["build_info"] = build_info
    (cfg.QA_DIR / "p5b_deathpose_verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Deathpose PASS] {rep['model']} bones={rep['bones']} tris={rep['tris']} bbox={rep['compiled_bbox_min']}..{rep['compiled_bbox_max']}")

    if render_qa:
        full_p, hand_p = dpkit.render_deathpose_qa_suite(
            dp_base,
            [cfg.GAME_REMAKE_DIR],
            cfg.QA_DIR,
            joint_coords=build_info["joint_coords"],
            qa_helper_path=SCRIPT_DIR / "qa_helper.py",
            blender_exe=cfg.BLENDER_EXE,
            prefix="p5b",
        )
        print(f"  [QA Rendered] {full_p} & {hand_p}")


if __name__ == "__main__":
    main(render_qa=("--render" in sys.argv))
