# -*- coding: utf-8 -*-
"""
《白银之城》阿芙（Alf）P5b 比尔牺牲静态尸体构建薄封装：
直接调用跨角色公共库 dev/shared/lib/bill_deathpose_kit.py，仅声明阿芙角色专属的裙摆/猫尾/头发/饰品微调参数。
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
DEATHPOSE_BP_NAMES = [bp_name for bp_name, _ in cfg.BODYPARTS_3P]

# 阿芙专属二级骨微调（叠加在公共库 get_default_sitting_pose 标准靠墙屈膝坐姿预设之上）
ALF_SECONDARY_BONE_ROTS: dict[str, tuple[float, float, float]] = {
    # 10 链裙摆（精准护腿防走光且彻底包住裙腰能量管）
    "alf_skirt_00_root": (0.0, -40.0, 0.0),
    "alf_skirt_00_hem":  (0.0, 42.0, 0.0),
    "alf_skirt_01_root": (2.0, -53.0, 2.0),
    "alf_skirt_01_hem":  (0.0, 22.0, 0.0),
    "alf_skirt_09_root": (-2.0, -63.0, -2.0),
    "alf_skirt_09_hem":  (0.0, 20.0, 0.0),
    "alf_skirt_02_root": (14.0, -39.0, 2.0),
    "alf_skirt_02_hem":  (6.0, 18.0, 0.0),
    "alf_skirt_08_root": (-14.0, -45.0, -2.0),
    "alf_skirt_08_hem":  (-6.0, 18.0, 0.0),
    "alf_skirt_03_root": (24.0, -18.0, 0.0),
    "alf_skirt_03_hem":  (10.0, 10.0, 0.0),
    "alf_skirt_07_root": (-24.0, -18.0, 0.0),
    "alf_skirt_07_hem":  (-10.0, 10.0, 0.0),
    "alf_skirt_04_root": (32.0, -26.0, 0.0),
    "alf_skirt_04_hem":  (12.0, -12.0, 0.0),
    "alf_skirt_05_root": (0.0, -40.0, 0.0),
    "alf_skirt_05_hem":  (0.0, -26.0, 0.0),
    "alf_skirt_06_root": (-32.0, -26.0, 0.0),
    "alf_skirt_06_hem":  (-12.0, -12.0, 0.0),

    # 左右猫爪金属垂带（父骨为 skirt_02/08_root，温柔顺侧裙垂落不横翘）
    "alf_ribbon_l_0": (-4.0, 10.0, 0.0),
    "alf_ribbon_l_1": (6.0, 12.0, 0.0),
    "alf_ribbon_r_0": (4.0, 10.0, 0.0),
    "alf_ribbon_r_1": (-6.0, 12.0, 0.0),

    # S 型发光猫尾 4 节：绕右侧裙外沿舒展盘伏
    "alf_tail_01": (0.0, 32.0, 82.0),
    "alf_tail_02": (0.0, 12.0, 38.0),
    "alf_tail_03": (0.0, 0.0, 30.0),
    "alf_tail_04": (0.0, 0.0, 22.0),

    # 后发 5 链：温和顺肩前贴，0 穿墙
    "alf_hback_m_0":  (0.0, -20.0, 0.0),
    "alf_hback_m_1":  (0.0, -12.0, 0.0),
    "alf_hback_l_0":  (6.0, -18.0, -6.0),
    "alf_hback_l_1":  (4.0, -10.0, 0.0),
    "alf_hback_r_0":  (-6.0, -18.0, 6.0),
    "alf_hback_r_1":  (-4.0, -10.0, 0.0),
    "alf_hbside_l_0": (8.0, -18.0, -8.0),
    "alf_hbside_l_1": (4.0, -10.0, 0.0),
    "alf_hbside_r_0": (-8.0, -18.0, 8.0),
    "alf_hbside_r_1": (-4.0, -10.0, 0.0),

    # 侧发 & 蕾丝耳饰：随低头自然垂挂
    "alf_hside_l_0":   (8.0, -10.0, 0.0),
    "alf_hside_l_1":   (4.0, -6.0, 0.0),
    "alf_hside_r_0":   (-8.0, -10.0, 0.0),
    "alf_hside_r_1":   (-4.0, -6.0, 0.0),
    "alf_hsidedn_l_0": (6.0, -10.0, 0.0),
    "alf_hsidedn_l_1": (4.0, -6.0, 0.0),
    "alf_hsidedn_r_0": (-6.0, -10.0, 0.0),
    "alf_hsidedn_r_1": (-4.0, -6.0, 0.0),
    "alf_pigtail_l_0": (8.0, -10.0, 0.0),
    "alf_pigtail_l_1": (4.0, -6.0, 0.0),
    "alf_pigtail_r_0": (-8.0, -10.0, 0.0),
    "alf_pigtail_r_1": (-4.0, -6.0, 0.0),
    "alf_hfront_l":    (6.0, -8.0, 0.0),
    "alf_hfront_r":    (-6.0, -8.0, 0.0),

    # 胸前大红领结 & 右腰怀表
    "alf_bow_l":     (0.0, -14.0, 0.0),
    "alf_bow_r":     (0.0, -14.0, 0.0),
    "alf_pendant_r": (-22.0, -34.0, 0.0),
    "alf_chain_r":   (-18.0, -28.0, 0.0),
}


def make_deathpose_qc_text(cdmaterials: str, smd_prefix: str = "../shared/deathpose") -> str:
    return dpkit.make_deathpose_qc_text(DEATHPOSE_BP_NAMES, cdmaterials, smd_prefix=smd_prefix)


def main(render_qa: bool = False) -> None:
    print("=== [P5b Alf Bill Deathpose] Building via Shared bill_deathpose_kit ===")
    joint_rot = dpkit.get_default_sitting_pose(
        foot_helpers=("alf_foot_l", "alf_foot_r"),
        extra_bone_rots=ALF_SECONDARY_BONE_ROTS,
    )
    bp_smds = [(bp_name, cfg.SHARED_DIR / f"bp_{bp_name}.smd") for bp_name in DEATHPOSE_BP_NAMES]
    build_info = dpkit.build_deathpose_smds(
        proportions_smd=cfg.SHARED_DIR / "proportions.smd",
        bodypart_smds=bp_smds,
        out_smd_dir=DEATHPOSE_SMD_DIR,
        joint_rot=joint_rot,
        face_bp_name="face",
        face_vta_path=cfg.SHARED_DIR / "bp_face.vta",
        vta_frame_weights={1: 1.0, 2: 1.0, 7: 0.28},
        ground_bp_names=("skin_tights",),
        soft_floor_bp_names=("body_dress", "body_acc", "glass"),
        report_joints=(
            "ValveBiped.Bip01_Pelvis",
            "ValveBiped.Bip01_Head1",
            "ValveBiped.Bip01_L_Hand",
            "ValveBiped.Bip01_R_Hand",
            "ValveBiped.Bip01_L_Foot",
            "ValveBiped.Bip01_R_Foot",
            "alf_tail_04",
        ),
    )

    qc_path = cfg.QC_DIR / "namvet_deathpose.qc"
    qc_path.write_text(make_deathpose_qc_text(f"{cfg.MAT_ROOT_3P}/"), encoding="utf-8")
    dpkit.assert_deathpose_qc_gates(qc_path, DEATHPOSE_BP_NAMES, cfg.MAT_ROOT_3P)

    print("\n=== [P5b Alf Bill Deathpose] Compiling via NekoMDL 2.3.0 & Verifying Binary ===")
    dp_base = dpkit.compile_deathpose_qc(qc_path, cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p5b_nekomdl_deathpose.log")
    rep = dpkit.verify_deathpose_mdl(
        dp_base.with_suffix(".mdl").read_bytes(),
        dp_base.with_suffix(".vvd").read_bytes(),
        dp_base.with_suffix(".dx90.vtx").read_bytes(),
        tag="alf_p5b_deathpose",
        mat_3p_rel=cfg.MAT_ROOT_3P,
        expected_tris=cfg.EXPECTED_3P_TRIS,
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
