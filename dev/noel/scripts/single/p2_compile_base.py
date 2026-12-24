# -*- coding: utf-8 -*-
"""
P2 基础本体编译与验证脚本（game_base/）— NoelLapislazuli
接入公共库 pack_pipeline_kit / rig_pose_kit / qa_render_kit：
- NekoMDL 2.3.0 编译 survivor_teenangst_base.qc -> game_base/
- 全量二进制门禁（126 骨 / 949 序列 / 31 挂点含 weapon_bone & L_weapon_bone / Gate 8 / 档位 A 闭颌字节码 / 16-bit VTX / VMT）
- diagnose_standing_rig() 编译态站姿仿真体检
- diagnose_melee_weapon_grip() 全 15 种官方近战 + 枪械 + 3/4/5 槽握拳口袋门禁
- verify_tpose_and_phy_constraints() T-Pose 轴向与 .phy 对称肩约束核验
- Blender 5.3.1 9 宫格视觉审图（含真实官方 w_eq_* 挂身 + 近战手持 + 12° 扭腰近景 + 肩窝衣领）
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import pack_pipeline_kit as ppk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402

eval_mdl_flex_rules = ppk.eval_mdl_flex_rules


def compile_qc(qc_path: Path, outdir: Path, log_path: Path) -> None:
    print(f"  Running NekoMDL 2.3.0: {qc_path.name} -> {outdir}")
    ppk.compile_qc_nekomdl(qc_path, outdir, log_path, nekomdl_exe=cfg.NEKOMDL_EXE)
    print(f"  NekoMDL 2.3.0 compile PASS (rc=0) -> {log_path}")


def verify_compiled_3p(
    game_dir: Path,
    stage: str,
    expect_proctype: dict[int, int],
    mat_root: str = cfg.MAT_ROOT_3P,
    check_gate8: bool = True,
    is_light: bool = False,
) -> dict:
    rep = ppk.verify_compiled_3p_mdl(
        game_dir=game_dir,
        stage=stage,
        expect_bones=cfg.EXPECTED_3P_BONES,
        expect_proctype=expect_proctype,
        mat_root=mat_root,
        expected_seqs=cfg.ZOEY_EXPECTED_SEQS,
        expected_ragdoll_idx=cfg.ZOEY_EXPECTED_RAGDOLL_IDX,
        expected_light_seqs=cfg.ZOEY_LIGHT_EXPECTED_SEQS,
        expected_attachments=cfg.EXPECTED_3P_ATTACHMENTS,
        check_gate8=check_gate8,
        check_tier_a_flex=cfg.CLEAN_JAW_CLOSE,
        is_light=is_light,
    )
    ta = rep["tier_a_flex_check"] or {}
    print(
        f"  [Verify {stage}/{rep['stem']}] PASS! bones={rep['bones']}, proctype={rep['proctype']}, seqs={rep['sequences']}, "
        f"att={rep['attachments']}, tris={rep['compiled_tris']:,}, vvd_v={rep['vvd_vertices']:,}, "
        f"max_sg_v={rep['max_stripgroup_verts']:,}, mats={rep['materials_count']}/32, "
        f"TierA(idle={ta.get('idle_max_open')}, angry1={ta.get('angry1_max_open')}, jaw1={ta.get('jaw_1_0_mouth_open')})"
    )
    return rep


def render_p2_grid() -> Path:
    cmd = [
        str(cfg.BLENDER_EXE),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(cfg.SINGLE_SCRIPTS_DIR / "p2_render_base_qa.py"),
    ]
    print("=== [P2 Render QA] Running Blender 5.3.1 9-Panel Visual Audit ===")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if res.returncode != 0:
        print(res.stdout[-2500:])
        print(res.stderr[-2500:])
        raise RuntimeError(f"P2 Blender QA render failed (rc={res.returncode})")

    out_dir = cfg.QA_DIR / "p2_renders"
    meta_p = out_dir / "p2_render_meta.json"
    pmeta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}

    cp_p = out_dir / "05_calm_pan_front.png"
    cp_ov = out_dir / "05_calm_pan_front_axis.png"
    if cp_p.is_file() and "calm_pan_head_u" in pmeta:
        im = Image.open(cp_p).convert("RGB")
        dr = ImageDraw.Draw(im)
        w, h = im.size
        xh = int(round(pmeta["calm_pan_head_u"] * w))
        xp = int(round(pmeta["calm_pan_pelvis_u"] * w))
        dr.line([(xh, 0), (xh, h)], fill=(255, 65, 65), width=2)
        dr.line([(xp, 0), (xp, h)], fill=(65, 235, 255), width=2)
        im.save(cp_ov)
    else:
        cp_ov = cp_p

    dx_s = f" (Hd-PelX={pmeta.get('calm_pan_hd_pel_dx_in', 0.0):+.2f}\")" if "calm_pan_hd_pel_dx_in" in pmeta else ""
    panels = [
        (out_dir / "00_front_tpose.png",       "01. Front T-Pose (1.00x, 0.0 deg)"),
        (out_dir / "01_back_tail_hair.png",    "02. Back (FoxTail 26.7\" + Long Hair)"),
        (out_dir / "02_walkn_shoulder.png",    "03. WalkN_Rifle & Shoulder/Collar"),
        (out_dir / "03_face_glasses.png",      "04. Face Neutral (Iris + Glasses Lens)"),
        (out_dir / "04_face_vta_test.png",     "05. Face VTA (Open 0.95 + Wink L)"),
        (cp_ov,                                f"06. Calm_Pan Axis{dx_s}"),
        (out_dir / "06_calm_pistol_waist.png", "07. Calm_Pistol 12deg Waist Close-Up"),
        (out_dir / "07_melee_grip.png",        "08. Melee Grip (w_frying_pan + w_bat)"),
        (out_dir / "08_attachments_prop.png",  "09. Attachments (w_eq_medkit/pills/mol/pipe)"),
    ]
    grid_p = cfg.QA_DIR / "p2_base_qa_grid.png"
    qah.stitch_grid(panels, grid_p, cols=3, cell_size=(540, 540))
    print(f"  P2 9-panel grid saved -> {grid_p}")
    return grid_p


def main() -> None:
    print("=== [P2 Compile Base] NekoMDL 2.3.0 -> game_base/ ===")
    qc_p = cfg.QC_DIR / "survivor_teenangst_base.qc"
    log_p = cfg.QA_DIR / "p2_compile_base.log"
    compile_qc(qc_p, cfg.GAME_BASE_DIR, log_p)

    ver_rep = verify_compiled_3p(cfg.GAME_BASE_DIR, "base", cfg.EXPECTED_3P_PROCTYPE_BASE, check_gate8=True)

    mdl_p = cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.mdl"
    vvd_p = mdl_p.with_suffix(".vvd")
    phy_p = mdl_p.with_suffix(".phy")
    mdl_b = mdl_p.read_bytes()
    vvd_b = vvd_p.read_bytes()
    phy_b = phy_p.read_bytes()

    # T-Pose 轴向与 .phy 约束硬断言
    max_dq, phy_rc = ppk.verify_tpose_and_phy_constraints(mdl_b, vvd_b, phy_b, pose_mode=cfg.POSE_MODE, arm_drop_deg=cfg.ARM_DROP_DEG)
    ver_rep["max_prop_dq_deg"] = max_dq
    ver_rep["phy_upperarm_constraints"] = phy_rc
    print(f"  [T-Pose & PHY] PASS! max_prop_dq={max_dq:.5f}°")

    # 编译态站姿仿真体检
    _, zw_off = rpk.load_official_zoey_ref(drop_6_attachments=True)
    _, rig_w = rpk.load_zoey_ref_smd(cfg.SHARED_DIR / "proportions.smd", drop_6_attachments=False, valvebiped_only=False)
    diag = rpk.diagnose_standing_rig(rig_w, zw_off, mdl_bytes=mdl_b, vvd_bytes=vvd_b, verbose=True)
    ver_rep["standing_diag"] = diag

    # 全 15 种官方近战 + 枪械 + 3/4/5 槽手持握拳口袋门禁
    grip_diag = rpk.diagnose_melee_weapon_grip(mdl_b, vvd_b, verbose=True)
    ver_rep["melee_grip_diag"] = grip_diag
    assert grip_diag["pass"], f"Melee grip gate FAILED: {grip_diag}"
    print(
        f"  [Melee Grip Gate] PASS! pocket_err_R={grip_diag.get('pocket_err_R_in')}\", "
        f"pocket_err_L={grip_diag.get('pocket_err_L_in')}\", "
        f"max_excess_vs_zoey={grip_diag.get('max_excess_vs_zoey_in')}\""
    )

    (cfg.QA_DIR / "p2_base_verify.json").write_text(json.dumps(ver_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "base_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_BASE_DIR / "models", snap / "models")

    render_p2_grid()
    print("=== [P2 Compile Base] DONE ===")


if __name__ == "__main__":
    main()
