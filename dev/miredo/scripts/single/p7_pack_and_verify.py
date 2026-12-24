# -*- coding: utf-8 -*-
"""
P7 安全封包 + 从成品 VPK 直接解包全量 10 道离线二进制硬门禁 + 视觉终审 — 米蕾朵（Miredo）
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import foot_ik_kit as fik  # noqa: E402
import jiggle_z_align_kit as jzk  # noqa: E402
import material_vtf_kit as mvk  # noqa: E402
import pack_pipeline_kit as ppk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402
import verify_8in1 as v8  # noqa: E402
import view_arms_kit as vak  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def write_readme(doc_dir: Path, sha: str, sz_bytes: int) -> None:
    txt = "\n".join([
        "============================================================",
        "  米蕾朵（Original 原色）替换佐伊（Zoey）— L4D2 本地自用 Mod",
        "============================================================",
        f"版本：{cfg.RELEASE_VERSION}",
        f"文件名：{cfg.DELIVERY_VPK_NAME}",
        f"体积：{sz_bytes / 1024 / 1024:.2f} MB ({sz_bytes:,} bytes)",
        f"SHA-256：{sha}",
        "",
        "【版权与使用限制 — 必读】",
        "  - 原模型：Original 3D Avatar 米蕾朵 -Miredo- (v1.0.1)",
        "  - 版权方：仮想Voidcat / 蛸乃ゆえ",
        "  - 依据 VN3 License 条款：仅限本地个人自用，严禁公开再分发、上传创意工坊或商用。",
        "",
        "【技术规格】",
        "  - 前置依赖：零前置（纯 VertexLitGeneric，无 NekoShader/PBR/PCF 冲突）",
        "  - 贴图规格：全无损 2K/1K VTF 7.2 RGBA8888 + 完整 Mipmap 链",
        "  - 骨架与动作：126/128 骨标准 T-Pose、方案 A2 949 序列（616/616 舞蹈对齐）",
        "  - 物理与 VRD：4 旋前 + 2 双骨隔离足 IK + 8 链归零护裙 VRD + 48 锁长物理骨 (0x0031)",
        "  - 面部表情：59 官控 + 22 帧 VTA + 档位 A 官模级干净闭颌",
        "  - 第一人称手模：标准 Z-up 原生 59 官骨 + 裸手 1 级 Loop 细分 + 指蹼回锚 + 腕部防反撬",
        "  - 挂点与武器：11 武器骨掌心对齐 + 31 标准挂点（覆盖全 15 种近战与 3/4/5 槽道具）",
        "  - VGUI：512x512 纯透明大头 HUD/大厅 + 512x256 实机倒地背影（全 10 级 Mipmap + 0x200C）",
        "",
        "【安装方法】",
        f"  将 {cfg.DELIVERY_VPK_NAME} 复制到 L4D2 游戏目录 left4dead2\\addons\\ 下，",
        "  重启游戏并在附加组件菜单中勾选启用（与其它替换佐伊的角色 Mod 互斥）。",
        "",
    ])
    (doc_dir / "使用说明.txt").write_text(txt, encoding="utf-8")


def main() -> None:
    print(f"=== [P7 Pack & Verify] 米蕾朵 Zoey {cfg.RELEASE_VERSION} ASCII 安全封包 + 10 道离线硬门禁 ===")
    ai_txt = ppk.build_addoninfo_text(
        title=cfg.ADDON_TITLE_ZOEY,
        version=cfg.RELEASE_VERSION,
        author=cfg.ADDON_AUTHOR,
        description=cfg.ADDON_DESC_ZOEY,
    )

    work_dir = cfg.PROJECT_ROOT / "_pack_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    final_vpk, sha, sz, listed, gbk_len = ppk.pack_vpk_ascii_safe(
        src_game_dir=cfg.GAME_REMAKE_DIR,
        final_vpk_path=cfg.DELIVERY_VPK_PATH,
        addoninfo_text=ai_txt,
        work_dir=work_dir,
        vpk_exe=cfg.VPK_EXE,
        allow_pcf=False,
        max_gbk_bytes=60,
        overwrite=True,
    )
    print(f"  [PACKED] {final_vpk} | {sz/1024/1024:.2f} MB | name_gbk={gbk_len}B | entries={len(listed)} | SHA256={sha}")

    # 直接从成品 VPK 解包全部条目至临时目录逐项校验
    ext_dir = work_dir / "extracted"
    ppk.extract_and_verify_vpk_crc(final_vpk, listed, ext_dir, allow_pcf=False)

    # Gate 1: VPK 完整纯净与文件名红线
    payloads, g1 = v8.verify_vpk_integrity(final_vpk, max_gbk_name_bytes=60, allow_pcf=False)
    print(f"  [Gate 1] PASS: {g1}")

    # Gate 2: 元数据与 Baseline RGB 256×256 封面
    g2 = v8.verify_addon_metadata(payloads)
    print(f"  [Gate 2] PASS: {g2}")

    # Gate 3 & 4: 3P 核心指标 + T-Pose & PHY + 站姿体检 + 18 武器握持 + 方案 A2 / Gate 8
    mdl_3p_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd_3p_b = (ext_dir / cfg.ZOEY_3P_MDL_REL.replace(".mdl", ".vvd")).read_bytes()
    phy_3p_b = (ext_dir / cfg.ZOEY_3P_MDL_REL.replace(".mdl", ".phy")).read_bytes()
    g3_4 = ppk.verify_compiled_3p_mdl(
        ext_dir, "vpk_final", cfg.EXPECTED_3P_BONES, cfg.EXPECTED_3P_PROCTYPE_REMAKE,
        cfg.MAT_ROOT_3P, expected_seqs=cfg.ZOEY_EXPECTED_SEQS,
        expected_ragdoll_idx=cfg.ZOEY_EXPECTED_RAGDOLL_IDX,
        expected_attachments=cfg.EXPECTED_3P_ATTACHMENTS,
        check_gate8=True, check_tier_a_flex=cfg.CLEAN_JAW_CLOSE, is_light=False,
    )
    max_dq, phy_rc = ppk.verify_tpose_and_phy_constraints(mdl_3p_b, vvd_3p_b, phy_3p_b, cfg.POSE_MODE, cfg.ARM_DROP_DEG)
    _, zw_off = rpk.load_official_zoey_ref(drop_6_attachments=True)
    _, rig_w = rpk.load_zoey_ref_smd(cfg.SHARED_DIR / "proportions.smd", drop_6_attachments=False, valvebiped_only=False)
    stand_diag = rpk.diagnose_standing_rig(rig_w, zw_off, mdl_bytes=mdl_3p_b, vvd_bytes=vvd_3p_b, verbose=False)
    high_stand = [w for w in stand_diag.get("warnings", []) if w.startswith("[HIGH]")]
    assert not high_stand, f"Standing rig HIGH warning: {high_stand}"
    grip_diag = rpk.diagnose_melee_weapon_grip(mdl_3p_b, vvd_3p_b, verbose=False)
    assert grip_diag["pass"], f"Melee grip gate FAILED: {grip_diag['warnings']}"
    print(f"  [Gate 3/4] PASS: max_dq={max_dq:.5f}°, grip_err=({grip_diag['pocket_err_R_in']}\", {grip_diag['pocket_err_L_in']}\"), Gate8={g3_4['gate8']}")

    # Gate 5: 解包态 VRD 71 动画零负 w + 13 姿 3D 裙-腿穿模硬门禁 + 18 动作全向移动/转圈防暴起门禁
    vrd_gate = tuner.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl_3p_b, vvd_3p_b, ("miredo_foot_l", "miredo_foot_r"), label="vpk_final")
    clip_audit = tuner.audit_skirt_thigh_penetration(
        mdl_3p_b, vvd_3p_b, skirt_bone_prefixes="miredo_skirt_",
        skin_materials=("body2", "cloth2"), require_zero_thigh_weight=True,
        max_stand_vrd_leak_deg=6.0, max_crouch_core_pen_in=0.25, max_crouch_walk_pen_in=0.35,
        label="vpk_final_skirt",
    )
    sim_chk = fik.ModRigSim("vpk_final_strafe_gate", mdl_3p_b, vvd_3p_b)
    alib_chk = fik.get_anim_lib()
    sk_bis = [sim_chk.b_by_name[bn] for bn in cfg.SKIRT_VRD_ROOT_BONES]
    strafe_anms = [
        "a_Walk_RifleW", "a_Run_RifleW", "a_RunW", "a_Run_RifleNW", "a_Run_RifleSW",
        "a_Walk_RifleE", "a_Run_RifleE", "a_RunE", "a_RunN_Rifle", "a_WalkN_Rifle",
        "a_RunS_Rifle", "a_WalkS_Rifle", "a_LimpRun_RifleW", "a_LimpWalk_PistolW",
        "@Turn", "@Turn_02", "@Idle_Calm_Frying_Pan", "a_TeenAngst_AimMatrix_Rifle_Standing",
    ]
    worst_min_w, worst_ang, worst_jump, worst_dp = 999.0, 0.0, 0.0, 0.0
    for an in strafe_anms:
        if an not in alib_chk.desc_idx:
            continue
        desc = alib_chk.mdl.anim_descs[alib_chk.desc_idx[an]]
        prev = None
        for fr in range(max(1, int(desc.frame_count))):
            rr = sim_chk.eval_pose_full(alib_chk, an, frame=fr, use_ik=True, strict_no_align=True)
            cur = {}
            for bi in sk_bis:
                bn = sim_chk.bones[bi].name
                q0, p0 = sim_chk.rest_local[bi][1], sim_chk.rest_local[bi][0]
                ang = fik.q_angle_deg(q0, rr["local_q"][bi])
                dp = float(np.linalg.norm(rr["local_p"][bi] - p0))
                cbi, trs = sim_chk.vrd_rules[bi]
                qc = rr["local_q"][cbi]
                ws = sum(max(0.0, 1.0 - fik.q_angle_deg(qc, qt) / (math.degrees(1.0 / inv_t) if inv_t > 1e-9 else 179.0)) for inv_t, qt, _, _ in trs)
                cur[bn] = ang
                worst_min_w = min(worst_min_w, ws)
                worst_ang = max(worst_ang, ang)
                worst_dp = max(worst_dp, dp)
                if prev is not None:
                    worst_jump = max(worst_jump, abs(ang - prev[bn]))
            prev = cur
    assert worst_min_w >= 0.30, f"VPK skirt VRD weight dropped in strafe/turn: min_w={worst_min_w}"
    assert worst_ang <= 38.0, f"VPK skirt VRD popped in strafe/turn: max_ang={worst_ang:.1f}°"
    assert worst_jump <= 18.0, f"VPK skirt VRD jump in strafe/turn: max_jump={worst_jump:.1f}°"
    strafe_summary = {"worst_min_w": round(worst_min_w, 3), "max_ang": round(worst_ang, 1), "max_dp": round(worst_dp, 2), "max_jump": round(worst_jump, 1)}
    print(f"  [Gate 5] PASS: max_neg_w={vrd_gate['max_neg_w']:.4f}, thigh_leak={clip_audit['thigh_weight_leak_verts']}, stand_vrd_max={clip_audit['stand_calm_max_vrd_deg']}°, strafe={strafe_summary}")

    # Gate 6: 48/48 物理骨全员锁长 0x0031 + 全员带有效绑定顶点 (0 空壳死锁)
    jflags = jzk.inspect_compiled_jiggle_flags(mdl_3p_b)
    assert len(jflags) == len(cfg.ALL_JIGGLE_BONES) and all(v == 0x0031 for v in jflags.values())
    _m_j = MdlV49(ByteIO(mdl_3p_b)); _m_j.read()
    _v_j = Vvd(ByteIO(vvd_3p_b)); _v_j.read()
    _vd = _v_j.lod_data[0]
    _b2i_j = {b.name: i for i, b in enumerate(_m_j.bones)}
    zero_jiggle_bones = [
        bn for bn in cfg.ALL_JIGGLE_BONES
        if int(np.any((_vd["bone_id"] == _b2i_j[bn]) & (_vd["weight"] > 1e-4), axis=1).sum()) == 0
    ]
    del _m_j, _v_j
    assert not zero_jiggle_bones, f"VPK compiled 0-vertex dead jigglebones: {zero_jiggle_bones}"
    print(f"  [Gate 6] PASS: {len(jflags)}/{len(jflags)} jigglebones == 0x0031 & active verts > 0 (0 dead tips)")

    # Gate 7: _light 11 序列 + diff_w == 0
    g7 = ppk.verify_compiled_3p_mdl(
        ext_dir, "vpk_final", cfg.EXPECTED_3P_BONES, cfg.EXPECTED_3P_PROCTYPE_REMAKE,
        cfg.MAT_ROOT_3P, expected_light_seqs=cfg.ZOEY_LIGHT_EXPECTED_SEQS,
        expected_attachments=cfg.EXPECTED_3P_ATTACHMENTS,
        check_gate8=False, check_tier_a_flex=cfg.CLEAN_JAW_CLOSE, is_light=True,
    )
    print(f"  [Gate 7] PASS: _light seqs={g7['sequences']}, diff_w={g7['coincident_diff_w']}")

    # Gate 8 (1P 手模硬指标：含解包态 30 指节居中 <= 0.15" 与 §6.4 左右腕切片)
    import p5_build_1p_arms as p5a  # noqa: E402
    mdl_1p_b = (ext_dir / cfg.ZOEY_1P_MDL_REL).read_bytes()
    vvd_1p_b = (ext_dir / cfg.ZOEY_1P_MDL_REL.replace(".mdl", ".vvd")).read_bytes()
    g8_1p = vak.verify_compiled_1p_arms(mdl_1p_b, vvd_1p_b, expected_bones=59)
    g8_wf = p5a.audit_wrist_slices_and_fingers(mdl_1p_b, vvd_1p_b)
    assert g8_wf["max_finger_center_err_in"] <= 0.15, f"1P finger center err too high: {g8_wf['max_finger_center_err_in']}"
    for su in ("L", "R"):
        ws = g8_wf["wrist_slices"][su]["windows"]
        assert ws["9.20"]["HA"] <= 0.13, f"{su} 9.20 HA > 0.13: {ws['9.20']}"
        assert ws["10.42"]["FA"] + ws["10.42"]["FD"] <= 1e-4, f"{su} 10.42 FA+FD > 1e-4: {ws['10.42']}"
        assert 0.45 <= ws["10.42"]["DU"] <= 0.52, f"{su} 10.42 DU out of [0.45,0.52]: {ws['10.42']}"
        assert 0.48 <= ws["10.42"]["HA"] <= 0.55, f"{su} 10.42 HA out of [0.48,0.55]: {ws['10.42']}"
        assert ws["11.00"]["FA"] + ws["11.00"]["FD"] <= 1e-4, f"{su} 11.00 FA+FD > 1e-4: {ws['11.00']}"
        assert 0.15 <= ws["11.00"]["DU"] <= 0.22, f"{su} 11.00 DU out of [0.15,0.22]: {ws['11.00']}"
    g8_1p["wrist_and_fingers"] = g8_wf
    print(f"  [Gate 8 1P] PASS: {g8_1p['1p_bones']} bones, idle={g8_1p['1p_idle_flags']}, diff_w={g8_1p['1p_diff_w']}, finger_err={g8_wf['max_finger_center_err_in']}\"")

    # Gate 9: 512 VGUI (10-mip 0x200C) + 双向材质审计
    g9_vgui = v8.verify_vgui_entries(payloads, ("zoey",), expect_square_size=512)
    g9_mat = mvk.audit_game_materials_baseline(
        ext_dir,
        mdl_rels={"3p": cfg.ZOEY_3P_MDL_REL, "light": cfg.ZOEY_LIGHT_MDL_REL, "1p": cfg.ZOEY_1P_MDL_REL},
        mat_root_3p=cfg.MAT_ROOT_3P, mat_root_1p=cfg.MAT_ROOT_1P,
        allowed_1p_vtfs=(), allow_pbr=False, require_lossless_72=True,
    )
    print(f"  [Gate 9] PASS: vgui={g9_vgui}, mats={g9_mat['vmt_total']} vmts / {g9_mat['vtf_total']} vtfs ({g9_mat['vtf_total_mb']} MB)")

    # 安全防线检查：只读源资产 SHA-256 零篡改 + 游戏 addons/ 零写入
    src_cnt = ppk.verify_readonly_sources_and_game_addons(cfg.SOURCE_SHA256_JSON, cfg.GAME_ADDONS_VPK_CHECK)
    print(f"  [Safety] PASS: {src_cnt} read-only source files intact, game addons/ untouched.")

    # 复制立绘与输出校验清单 & 使用说明
    doc_dir = cfg.DELIVERY_DIR / "立绘与说明"
    doc_dir.mkdir(parents=True, exist_ok=True)
    png_bk = cfg.QA_DIR / "p6_vgui_pngs"
    if png_bk.is_dir():
        for src_nm, dst_nm in (
            ("s_panel_teenangst.png", "HUD头像_512.png"),
            ("select_zoey.png", "大厅头像_512.png"),
            ("s_panel_teenangst_incap.png", "倒地立绘_512x256.png"),
        ):
            sp = png_bk / src_nm
            if sp.is_file():
                shutil.copy2(sp, doc_dir / dst_nm)

    manifest = {
        "name": cfg.CHAR_CN_NAME,
        "target": "Zoey",
        "version": cfg.RELEASE_VERSION,
        "author": cfg.ADDON_AUTHOR,
        "vpk_path": str(final_vpk),
        "vpk_size_mb": round(sz / 1024 / 1024, 2),
        "vpk_sha256": sha,
        "gbk_name_bytes": gbk_len,
        "gate1_vpk": g1,
        "gate2_meta": g2,
        "gate3_4_3p": {
            "bones": g3_4["bones"], "proctype": g3_4["proctype"], "seqs": g3_4["sequences"],
            "attachments": g3_4["attachments"], "max_prop_dq_deg": max_dq,
            "tier_a_flex": g3_4["tier_a_flex_check"], "gate8": g3_4["gate8"],
            "melee_grip": {
                "pocket_err_R_in": grip_diag["pocket_err_R_in"],
                "pocket_err_L_in": grip_diag["pocket_err_L_in"],
                "max_excess_vs_zoey_in": grip_diag["max_excess_vs_zoey_in"],
                "weapons_tested": len(grip_diag["weapons"]),
            },
            "standing_rig_static": stand_diag["static"],
            "standing_rig_sim": stand_diag.get("compiled_sim"),
        },
        "gate5_vrd": {"max_neg_w": vrd_gate["max_neg_w"], "skirt_angles": vrd_gate["skirt_angles"], "clip_audit": clip_audit["summary_by_group"], "strafe_anti_pop": strafe_summary},
        "gate6_jiggle": {"count": len(jflags), "all_0x0031": True, "zero_vert_bones": 0},
        "gate7_light": {"seqs": g7["sequences"], "diff_w": g7["coincident_diff_w"]},
        "gate8_1p": g8_1p,
        "gate9_materials_vgui": {"vgui": g9_vgui, "materials": g9_mat},
        "readonly_sources_verified": src_cnt,
        "game_addons_untouched": True,
    }
    (doc_dir / "成品校验清单.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (cfg.QA_DIR / "p7_final_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(doc_dir, sha, sz)

    # Gate 10: 从成品 VPK 解包态直接渲染 9 宫格视觉终审图
    print("  [Gate 10] Rendering final 9-panel visual QA directly from extracted VPK...")
    res = subprocess.run(
        [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(cfg.SINGLE_SCRIPTS_DIR / "p7_render_qa.py")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    print(res.stdout[-1500:])
    if res.returncode != 0:
        print(res.stderr[-2000:])
        raise RuntimeError(f"P7 final render failed rc={res.returncode}")

    od = cfg.QA_DIR / "p7_renders"
    panels = [
        (od / "00_vpk_front.png",       "01. VPK 3P Front (1.22x T-Pose)"),
        (od / "01_vpk_back.png",        "02. VPK 3P Back (CatTail + Ribbons)"),
        (od / "02_vpk_face_open.png",   "03. VPK Face VTA (Open + Wink L)"),
        (od / "03_vpk_calm_pan.png",    "04. VPK Calm_Pan Stand"),
        (od / "04_vpk_crouch_red.png",  "05. VPK Rifle_Crouch (Red-Leg 44\")"),
        (od / "05_vpk_bat_grip.png",    "06. VPK L_weapon_bone (w_bat)"),
        (od / "06_vpk_attachments.png", "07. VPK Attachments (medkit/pills/mol/pipe)"),
        (od / "07_vpk_1p_open.png",     "08. VPK 1P Hand Tester a_fingers@826"),
        (od / "08_vpk_1p_rifle.png",    "09. VPK 1P 91° FOV M16 Rifle"),
    ]
    grid_p = cfg.QA_DIR / "p7_final_qa_grid.png"
    qah.stitch_grid(panels, grid_p, cols=3, cell_size=(560, 420))
    print(f"  P7 final 9-panel grid saved -> {grid_p}")
    print(f"=== [P7 Pack & Verify] ALL 10 GATES PASSED! -> {final_vpk} ===")


if __name__ == "__main__":
    main()
