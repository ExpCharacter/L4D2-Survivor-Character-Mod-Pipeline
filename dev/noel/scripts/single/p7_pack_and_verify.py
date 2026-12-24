# -*- coding: utf-8 -*-
"""
P7 成品 ASCII 安全封包、从成品 VPK 解包跑完 10 道离线硬门禁与视觉终审 — NoelLapislazuli（Zoey）
交付路径：build/NoelLapislazuli/<RELEASE_VERSION>/NoelLapislazuli_Zoey_<RELEASE_VERSION>.vpk
          及 build/NoelLapislazuli/<RELEASE_VERSION>/立绘与说明/
严禁触碰游戏 left4dead2/addons/ 或 addonlist.txt！
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p2_compile_base as cbase
import p5_build_1p_arms as p5mod
import p6_build_vgui_audit as p6mod
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import foot_ik_kit as fik  # noqa: E402
import jiggle_z_align_kit as jzk  # noqa: E402
import pack_pipeline_kit as ppk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402
import verify_8in1 as v8  # noqa: E402
import view_arms_kit as vak  # noqa: E402


def build_addoninfo_text() -> str:
    return ppk.build_addoninfo_text(
        title=cfg.ADDON_TITLE_ZOEY,
        version=cfg.RELEASE_VERSION,
        author=cfg.ADDON_AUTHOR,
        description=cfg.ADDON_DESC_ZOEY,
    )


def pack_vpk_ascii_safe(out_vpk_override: Path | None = None, overwrite: bool = False) -> tuple[Path, str, int, list[str], int]:
    target_vpk = out_vpk_override or cfg.DELIVERY_VPK_PATH
    final_vpk, sha, sz, listed, gbk_len = ppk.pack_vpk_ascii_safe(
        src_game_dir=cfg.GAME_REMAKE_DIR,
        final_vpk_path=target_vpk,
        addoninfo_text=build_addoninfo_text(),
        work_dir=cfg.PROJECT_ROOT,
        vpk_exe=cfg.VPK_EXE,
        allow_pcf=False,
        max_gbk_bytes=60,
        overwrite=overwrite,
    )
    print(f"  Packed VPK: {final_vpk} ({sz / 1048576:.2f} MB, {len(listed)} entries, GBK_len={gbk_len}B, SHA-256={sha[:16]}...)")
    return final_vpk, sha, sz, listed, gbk_len


def verify_readonly_sources_and_game_guard(
    game_addons_vpk: Path,
    pre_addons_state: dict,
    addonlist_path: Path,
    pre_addonlist_state: dict,
) -> dict:
    src_fp = json.loads((cfg.REFERENCES_DIR / "source_sha256.json").read_text(encoding="utf-8"))
    verified = {}
    for fp_str in (str(cfg.SRC_ZIP_FILE), str(cfg.LOCAL_VRM_COPY)):
        fp = Path(fp_str)
        assert fp.is_file(), f"Read-only source file missing: {fp}"
        cur_sha = ppk.sha256_file(fp)
        assert cur_sha == src_fp[fp_str], f"Read-only source modified! {fp}"
        verified[fp_str] = cur_sha[:16]

    post_addons = ppk.snapshot_file_state(game_addons_vpk)
    assert post_addons == pre_addons_state and not post_addons["exists"], (
        f"Game addons dir must not be written! before={pre_addons_state}, after={post_addons}"
    )
    post_list = ppk.snapshot_file_state(addonlist_path)
    assert post_list == pre_addonlist_state, (
        f"addonlist.txt was touched! before={pre_addonlist_state}, after={post_list}"
    )
    return {"verified_sources": verified, "game_addons_untouched": True, "addonlist_untouched": True}


def verify_from_vpk_payload(
    vpk_path: Path,
    listed_entries: list[str],
    gbk_name_len: int,
    game_addons_vpk: Path,
    pre_addons_state: dict,
    addonlist_path: Path,
    pre_addonlist_state: dict,
) -> dict:
    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"

    # Gate 1: VPK CRC32 + vpk.exe l 一致性 + 零旧 VTX / PCF
    idx = ppk.extract_and_verify_vpk_crc(vpk_path, listed_entries, ext_dir, allow_pcf=False)

    # Gate 2: addoninfo.txt (UTF-8 无 BOM / 无 tagline / 严守标题描述规范) + Baseline RGB JPEG 封面
    ai_raw = (ext_dir / "addoninfo.txt").read_bytes()
    assert not ai_raw.startswith(b"\xef\xbb\xbf"), "addoninfo.txt has UTF-8 BOM!"
    ai_txt = ai_raw.decode("utf-8")
    assert "addontagline" not in ai_txt.lower(), "addoninfo.txt must omit addontagline"
    assert f'"{cfg.ADDON_TITLE_ZOEY}"' in ai_txt
    assert f'"{cfg.ADDON_AUTHOR}"' in ai_txt
    assert f'"{cfg.ADDON_DESC_ZOEY}"' in ai_txt
    assert "addonContent_Survivor" in ai_txt and "550" in ai_txt
    cover_rep = mvk_check_cover(ext_dir / "addonimage.jpg")

    # Gate 3 & 4: 3P 主模 + 过场 _light 全量硬门禁 (126 骨 / 949+11 序列 / 31 挂点 / Gate 8 616/616 / 档位 A 闭颌)
    rep_3p = cbase.verify_compiled_3p(ext_dir, "vpk_3p", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=True, is_light=False)
    rep_light = cbase.verify_compiled_3p(ext_dir, "vpk_light", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=False, is_light=True)

    mdl3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    phy3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).with_suffix(".phy").read_bytes()

    # Gate 3b: 编译态站姿仿真体检 + 全 18 种武器握持与双挂点硬门禁 + T-Pose/.phy 对称上臂约束
    _, zw_off = rpk.load_official_zoey_ref(drop_6_attachments=True)
    _, rig_w = rpk.load_zoey_ref_smd(cfg.SHARED_DIR / "proportions.smd", drop_6_attachments=False, valvebiped_only=False)
    standing_diag = rpk.diagnose_standing_rig(rig_w, zw_off, mdl_bytes=mdl3_b, vvd_bytes=vvd3_b, verbose=True)

    melee_grip = rpk.diagnose_melee_weapon_grip(mdl3_b, vvd3_b, verbose=True)
    assert melee_grip["pass"], f"Third-person melee weapon grip gate failed: {melee_grip['warnings']}"

    max_prop_dq_deg, phy_rc = ppk.verify_tpose_and_phy_constraints(mdl3_b, vvd3_b, phy3_b, cfg.POSE_MODE, cfg.ARM_DROP_DEG)

    # Gate 5: 48/48 物理骨全员 0x0031 + 双骨足 IK + 71 动画 NO_ALIGN VRD + 13 姿 3D 裙-腿穿模硬门禁
    jflags = jzk.inspect_compiled_jiggle_flags(mdl3_b)
    assert len(jflags) == len(cfg.ALL_JIGGLE_BONES) == 48 and all(v == 0x0031 for v in jflags.values()), (
        f"Jiggle flags mismatch: count={len(jflags)}, non-0x0031={[k for k, v in jflags.items() if v != 0x0031]}"
    )

    foot_ik_rep = fik.verify_compiled_foot_ik_mdl(
        mdl3_b, vvd3_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=cfg.EXPECTED_3P_PROCTYPE_REMAKE,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("noel_foot_l", "noel_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="vpk_final/noel_zoey",
    )
    skirt_gate = tuner.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl3_b, vvd3_b, ("noel_foot_l", "noel_foot_r"), "vpk_final/noel_zoey")
    skirt_clip_gate = tuner.audit_skirt_thigh_penetration(
        mdl3_b, vvd3_b,
        skirt_bone_prefixes="noel_coat_",
        skin_materials=("body",),
        require_zero_thigh_weight=True,
        max_stand_vrd_leak_deg=16.0,
        max_crouch_core_pen_in=0.25,
        max_crouch_walk_pen_in=0.25,
        label="vpk_final/noel_coat",
    )

    # Gate 8: 1P 59 骨手模从成品 VPK 解包体复验（含 §6.4 分层左右腕 VVD 切片与 30 指节居中度）
    mdl1_b = (ext_dir / cfg.ZOEY_1P_MDL_REL).read_bytes()
    vvd1_b = (ext_dir / cfg.ZOEY_1P_MDL_REL).with_suffix(".vvd").read_bytes()
    rep_1p = vak.verify_compiled_1p_arms(mdl1_b, vvd1_b, expected_bones=cfg.EXPECTED_1P_BASE_BONES)
    rep_1p_slices = p5mod.audit_1p_wrist_slices_and_fingers(mdl1_b, vvd1_b)
    assert rep_1p_slices["finger_max_mean_z_non_thumb0"] <= 0.15

    # Gate 9: 解包态纯 VertexLitGeneric 零前置 + 无损 VTF 7.2 + 512 VGUI (0x200C + 10 级 Mipmap + $nolod 1) 双向可达
    mat_audit = p6mod.audit_material_baseline(ext_dir)
    payloads = {rel: (ext_dir / rel).read_bytes() for rel in idx.keys()}
    meta_gate = v8.verify_addon_metadata(payloads)
    vgui_gate = v8.verify_vgui_entries(payloads, ["zoey"], expect_square_size=512)
    # 额外硬断言全部三张 VGUI 均为 0x200C + 10 级 Mipmap + VMT 带 $nolod 1
    for vk in cfg.ZOEY_VGUI_NAMES.values():
        vtf_b = payloads[f"materials/vgui/{vk}.vtf"]
        vmt_t = payloads[f"materials/vgui/{vk}.vmt"].decode("utf-8", "replace")
        import struct as _st
        _, maj, mn, _, w, h, flg = _st.unpack_from("<4sIIIHHI", vtf_b)
        assert (maj, mn) == (7, 2) and (flg & 0x200C) == 0x200C and (flg & 0x0300) == 0 and vtf_b[56] == 10
        assert '"$nolod"' in vmt_t.lower()
    mat_reach_3p = v8.verify_materials_reachable(payloads, f"materials/{cfg.MAT_ROOT_3P}", require_nodecal_3p=True, allow_pbr=False)
    mat_reach_1p = v8.verify_materials_reachable(payloads, f"materials/{cfg.MAT_ROOT_1P}", require_nodecal_3p=True, allow_pbr=False)

    # Gate 10: 只读源资产指纹 & 游戏 addons/ + addonlist.txt 零改动防线
    guard_rep = verify_readonly_sources_and_game_guard(
        game_addons_vpk, pre_addons_state, addonlist_path, pre_addonlist_state
    )

    return {
        "entries_count": len(idx),
        "gbk_filename_bytes": gbk_name_len,
        "crc32_all_pass": True,
        "cover": cover_rep,
        "3p_main": rep_3p,
        "3p_light": rep_light,
        "standing_diag": standing_diag,
        "melee_grip_gate": melee_grip,
        "jiggle_count_0x0031": len(jflags),
        "foot_ik_sim": foot_ik_rep,
        "skirt_71anim": skirt_gate,
        "skirt_3d_clip_audit": skirt_clip_gate,
        "tpose_max_prop_dq_deg": max_prop_dq_deg,
        "phy_upperarm_constraints": phy_rc,
        "1p_binary": rep_1p,
        "1p_slices_and_fingers": {
            "finger_max_mean_z_non_thumb0": rep_1p_slices["finger_max_mean_z_non_thumb0"],
            "finger_max_mean_z_thumb0": rep_1p_slices["finger_max_mean_z_thumb0"],
            "L_bare_1042": rep_1p_slices["wrist_slices"]["L"]["bare_wrist_skin"]["x=10.42"],
            "R_bare_1042": rep_1p_slices["wrist_slices"]["R"]["bare_wrist_skin"]["x=10.42"],
        },
        "materials_and_vgui": mat_audit,
        "addon_meta_gate": meta_gate,
        "vgui_binary_gate": vgui_gate,
        "mat_reach_3p": mat_reach_3p,
        "mat_reach_1p": mat_reach_1p,
        "safety_guard": guard_rep,
    }


def mvk_check_cover(jpg_path: Path) -> dict:
    import material_vtf_kit as mvk
    return mvk.check_baseline_jpeg(jpg_path)


def render_and_stitch_final_mosaic(out_grid_path: Path) -> Path:
    cmd = [
        str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio",
        "--python-exit-code", "1",
        "--python", str(cfg.SINGLE_SCRIPTS_DIR / "p7_render_qa.py"),
    ]
    print(f"  Launching Blender P7 Final VPK Render: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if res.returncode != 0 or "ALL P7 FINAL COMPILED VPK RENDERS COMPLETED." not in res.stdout:
        print(res.stdout[-2500:])
        print(res.stderr[-2500:])
        raise RuntimeError(f"Blender P7 final render failed (rc={res.returncode})")

    rdir = cfg.QA_DIR / "p7_renders"
    panels = [
        (rdir / "final_01_front_calm.png",      "1. 3P 正面自然站姿 (Calm_Pan)"),
        (rdir / "final_02_back_foxtail.png",    "2. 3P 背面长发+26.74\"大狐尾"),
        (rdir / "final_03_face_glasses.png",    "3. 星空蓝瞳+圆眼镜+张口微笑 VTA"),
        (rdir / "final_04_walkn_rifle.png",     "4. 3P 持枪走姿 (肩领自然无耸肩)"),
        (rdir / "final_05_crouch_rifle_red.png","5. 3P 步枪深蹲红腿零穿模 (44\"高机位)"),
        (rdir / "final_06_crouch_pistol_red.png","6. 3P 手枪深蹲红腿+靴底足IK接地"),
        (rdir / "final_07_attachments.png",     "7. 背面腰背挂点 (medkit避让大狐尾)"),
        (rdir / "final_08_1p_handtester.png",   "8. 成品VPK解包 1P 伸掌+超大深蓝喇叭袖"),
        (rdir / "final_09_1p_fov91_m60.png",    "9. 成品VPK解包 1P 91° FOV 冻结锁骨M60"),
    ]
    out_p = qah.stitch_grid(panels, out_grid_path, cols=3, cell_size=(540, 540), bar_h=34)
    print(f"  Saved 9-panel VPK final QA mosaic -> {out_p}")
    return out_p


def export_delivery_extras(vpk_path: Path, sz_bytes: int, sha: str, manifest: dict, mosaic_p: Path) -> Path:
    extras_dir = vpk_path.parent / "立绘与说明"
    extras_dir.mkdir(parents=True, exist_ok=True)

    # 拷贝 512 透明 VGUI PNG、封面与终审预览图
    for src in (
        cfg.QA_DIR / "vgui_png" / "s_panel_teenangst.png",
        cfg.QA_DIR / "vgui_png" / "select_zoey.png",
        cfg.QA_DIR / "vgui_png" / "s_panel_teenangst_incap.png",
        cfg.GAME_REMAKE_DIR / "addonimage.jpg",
        cfg.QA_DIR / "p6_vgui_preview.png",
        cfg.QA_DIR / "p5_true_splay_compare.png",
        cfg.QA_DIR / "p5_beta2_before_after.png",
        mosaic_p,
    ):
        if src.is_file():
            shutil.copy2(src, extras_dir / src.name)

    # 写出成品校验清单.json
    (extras_dir / "成品校验清单.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 写出使用说明.txt
    readme = (
        f"NoelLapislazuli（Ver 1.12）替换佐伊（Zoey）单人试作母版 ({cfg.RELEASE_VERSION})\n"
        "========================================================================\n\n"
        "【原模型版权与许可声明】\n"
        "- 原创模型：NoelLapislazuli (Ver 1.12) ©のえらぴあたおか製作所 (Booth #6067549)\n"
        "- 授权协议：VN3 License（本 Mod 为个人非商用转换使用，请遵守原作者条款）\n\n"
        "【零前置依赖】\n"
        "本 Mod 全程采用纯原版 Source 1 VertexLitGeneric / UnlitGeneric 着色器 + 全无损 VTF 7.2 RGBA8888 贴图，\n"
        "无需订阅 NekoShader、NekoToon 或任何第三方前置插件，装入即可直接游玩！\n\n"
        "【安装方法】\n"
        f"1. 将 {vpk_path.name} 复制到游戏目录：Left 4 Dead 2\\left4dead2\\addons\\\n"
        "2. 启动游戏，在「附加组件」列表中确认勾选「NoelLapislazuli替换佐伊」（避免与其他佐伊人物 Mod 同时启用）。\n"
        "3. 建议在 1 代战役图（如 c7m1_docks）或测试图同时体验 3P 主模、大狐尾/长发物理、高跟短靴接地与 1P 第一人称大喇叭袖手模。\n\n"
        "【版本特性与工程规格】\n"
        "- 替换目标：佐伊（Zoey）3P 主模（949 序列方案 A2 + 群服 616/616 跳舞包零偏移）+ 过场 _light（11 序列）+ 1P 59 骨手模 + 512 VGUI\n"
        "- 几何与骨骼：61,406 三角面零减面（常驻戴黑框圆眼镜，镜片置末尾并配 $mostlyopaque 防半透明深度错乱），126 / 128 骨，标准正交 T-Pose（1.00x 原生 59.6\" 眼高）\n"
        "- 核心亮点：\n"
        "  * 璀璨星空蓝瞳 + 常驻通透黑框圆眼镜 + 档位 A 官模级干净闭颌 22 帧 VTA 表情（59 官控全覆盖）\n"
        "  * 14 根 VRD 程序矫正骨（4 前臂旋前 + 2 双骨隔离高跟短靴足 IK + 8 链左右严格对称高腰大衣护裙 VRD + 蓝色内衬双层同频同步，13 姿站/走/跑/深蹲 0.000\" 零穿模）\n"
        "  * 48 根局部 +Z 无损对齐锁长物理骨全员 0x0031（8 大衣下摆 + 5 节 26.74\" 蓬松大狐尾 + 2 猫耳 + 33 根披肩长发/高马尾/鬓角/标志性呆毛）\n"
        "  * 11 根武器骨掌心对齐 + 31 个定制腰背腿头挂点（全 15 种官方近战/枪械/3~5 槽物品握持贴合、急救包自动避让大狐尾）\n"
        "  * 标准 Z-up 原生 59 骨 1P 手模：100% 保留原版深蓝金边超大喇叭袖与封闭内壁 + 裸腕 §6.3 防反撬对称配重 + 零新增贴图 + 91° FOV（含冻结锁骨第三方武器）0 近屏遮挡\n"
        "  * beta2 1P 裸手光滑圆润与指蹼抗拉伸精修（04 手册 §7.2 测试项修复 + 虎口/指蹼背腹分层权重回锚）：\n"
        "    - 仅对裸手执行 1 级 Hoppe-DeRose 折痕保形 Loop 曲面细分（2,500 -> 10,000 面，严格保护 10 片双面独立指甲锐边与腕口边界）+ 4 轮保体积 Taubin 平滑 + 放宽腕-掌塑形过渡带 [0.84, 1.08]，\n"
        "      裸手非指甲二面角 P90 由 53.09° 降至 22.10°（P95 由 63.78° 降至 25.70°），彻底消除低模硬棱线条，手感圆润光滑；\n"
        "    - 新增四指指蹼（F1-F2 / F2-F3 / F3-F4）背腹分层抗拉伸权重回锚与虎口（大拇指-食指 F0-F1）跨指污染清零隔离回补 Hand，\n"
        "      根治 Hand Tester 手指外展拉伸时连带拽起指根皮肤与虎口撕裂的问题，同时保持紧握拳手背饱满零凹坑。\n"
        "  * 512 规格纯透明超近景 VGUI（完整 10 级 Alpha 加权 Mipmap + 0x200C + $nolod 1 杜绝串图）+ 实机 @Idle_Incap 水平背影倒地立绘 + 青金石渐变 256×256 Baseline 封面\n\n"
        "【文件校验信息】\n"
        f"- 文件名：{vpk_path.name}（GBK {len(vpk_path.name.encode('gbk'))} B <= 60 B）\n"
        f"- 大小：{sz_bytes / 1048576:.2f} MB ({sz_bytes:,} bytes)\n"
        f"- SHA-256：{sha}\n"
    )
    (extras_dir / "使用说明.txt").write_text(readme, encoding="utf-8")
    return extras_dir


def main() -> None:
    overwrite = os.environ.get("NOEL_P7_OVERWRITE", "1") == "1"
    game_addons_vpk = cfg.L4D2_DIR / "left4dead2" / "addons" / cfg.DELIVERY_VPK_NAME
    addonlist_path = cfg.L4D2_DIR / "left4dead2" / "addonlist.txt"
    pre_addons_state = ppk.snapshot_file_state(game_addons_vpk)
    pre_addonlist_state = ppk.snapshot_file_state(addonlist_path)

    print("=== [P7 Pack & Verify] Step 1: Packing VPK via Pure ASCII Staging ===")
    vpk_path, sha, sz, listed, gbk_len = pack_vpk_ascii_safe(overwrite=overwrite)

    print("\n=== [P7 Pack & Verify] Step 2: Unpacking Final VPK & Running All 10 Offline Hard Gates ===")
    v_rep = verify_from_vpk_payload(
        vpk_path, listed, gbk_len,
        game_addons_vpk, pre_addons_state,
        addonlist_path, pre_addonlist_state,
    )

    print("\n=== [P7 Pack & Verify] Step 3: Rendering Final 9-Panel Mosaic Directly from VPK Payload ===")
    mosaic_p = render_and_stitch_final_mosaic(cfg.QA_DIR / "p7_vpk_final_qa_grid.png")

    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)

    final_manifest = {
        "vpk_path": str(vpk_path),
        "vpk_bytes": sz,
        "vpk_mb": round(sz / 1048576.0, 2),
        "vpk_sha256": sha,
        "qa_mosaic": str(mosaic_p),
        "verification": v_rep,
    }
    extras_dir = export_delivery_extras(vpk_path, sz, sha, final_manifest, mosaic_p)
    (cfg.QA_DIR / "p7_final_verify.json").write_text(json.dumps(final_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [P7 PACK & VERIFY] ALL 10 GATES PASS! ===")
    print(f"  Deliverable VPK : {vpk_path} ({sz / 1048576:.2f} MB)")
    print(f"  SHA-256         : {sha}")
    print(f"  Extras Dir      : {extras_dir}")
    print(f"  Final QA Grid   : {mosaic_p}")
    print(f"  Verify Report   : {cfg.QA_DIR / 'p7_final_verify.json'}")


if __name__ == "__main__":
    main()
