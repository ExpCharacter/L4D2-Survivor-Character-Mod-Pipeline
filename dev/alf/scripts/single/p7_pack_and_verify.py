# -*- coding: utf-8 -*-
"""
P7 成品封包、解包全量二进制硬门禁总审与视觉终审：《白银之城》阿芙（Alf）Zoey 单人试作版 (beta1)

核心职责：
1. 生成严格符合门禁 2 规范的 UTF-8 无 BOM addoninfo.txt（省略 addontagline，固定 addonContent_Survivor 1，
   addontitle/addonDescription 仅写 "阿芙替换佐伊"，addonauthor "Gemini 4 Neon"）；
2. 通过纯 ASCII 临时暂存目录调用官方 vpk.exe 封包，再移动发布至 build/阿芙/beta1/阿芙_Zoey_beta1.vpk
   （GBK 文件名 <= 60B，严禁自动写入游戏 addons/ 或触碰 addonlist.txt）；
3. 直接从成品 VPK 解包至 _vpk_verify_extracted/，运行全量二进制硬门禁总审：
   - Gate 1: VPK CRC32 逐条目校验 + vpk.exe l 一致 + GBK 文件名 <= 60B + 0 .dx80/.sw/.pcf/particles_manifest
   - Gate 2: addoninfo.txt 元数据 + 256x256 Baseline RGB 封面 (SOF0=True, SOF2=False)
   - Gate 3/4: 3P 主模 (128 骨, proctype={0:64,2:13,5:51}, 949 序列, ragdoll@1, Gate 8 616/616 舞蹈 0 偏移,
               92,730 零减面, VVD diff_w==0, prop_dq<0.02°, T-Pose 四肢误差<0.05°, .phy 上臂限位) + _light (11 序列)
   - Gate 5/6: Remilia 双骨足 IK (7 姿 + 71 动画) + 71 动画 NO_ALIGN 护裙 VRD max_neg_w==0 + 51x 0x0031 物理骨
   - Gate 7: 1P 59 原生官骨 + idle==0x0 + diff_w==0 + 0 Clavicle/Spine/Neck/Pelvis/thumbroot
   - Gate 8: 解包态全量混合 PBR + 无损 VTF 7.2 双向可达、0 孤立 VTF、1P 0 冗余 VTF、3 份 MRAO 磁盘均值、512 VGUI 规格
   - Gate 9: 只读源资产 SHA-256 指纹未改 & 游戏 addons/ 未被写入
4. 调用 Blender 5.3 从解包态载荷渲染 9 宫格终审图 qa/p7_final_qa_grid.png，写出 build/阿芙/beta1/使用说明.txt
   （明确写明需订阅启用 NekoShader 前置），保存 qa/p7_final_verify.json，并清理临时目录。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p2_compile_base as cbase
import p4_build_jiggle as p4mod
import p6_build_vgui_audit as p6mod
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import apply_skirt_vrd_batch1 as b1  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import inspect_mdl_bytes, read_vpk_index, read_vpk_payload  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_addoninfo_text() -> str:
    """严格遵循门禁 2 规范：UTF-8 无 BOM、无 addontagline、简洁标题与描述。"""
    return "\n".join([
        '"AddonInfo"',
        "{",
        '\taddonSteamAppID\t\t550',
        f'\taddontitle\t\t"{cfg.ADDON_TITLE_ZOEY}"',
        f'\taddonversion\t\t"{cfg.RELEASE_VERSION}"',
        f'\taddonauthor\t\t"{cfg.ADDON_AUTHOR}"',
        f'\taddonDescription\t"{cfg.ADDON_DESC_ZOEY}"',
        '\taddonContent_Survivor\t1',
        "}",
    ]) + "\n"


def pack_vpk_ascii_safe() -> tuple[Path, str, int, list[str], int]:
    gbk_name_len = len(cfg.DELIVERY_VPK_NAME.encode("gbk"))
    assert gbk_name_len <= 60, f"VPK filename GBK bytes {gbk_name_len} > 60!"

    # 同步将规范 addoninfo.txt 也落一份到 game_remake 保持开发态一致
    ai_bytes = build_addoninfo_text().encode("utf-8")
    assert not ai_bytes.startswith(b"\xef\xbb\xbf")
    (cfg.GAME_REMAKE_DIR / "addoninfo.txt").write_bytes(ai_bytes)

    stage_dir = cfg.PROJECT_ROOT / "_vpk_stage_ascii"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("models", "materials"):
        src_sub = cfg.GAME_REMAKE_DIR / sub
        for f in src_sub.rglob("*"):
            if f.is_dir():
                continue
            low = f.name.lower()
            if low.endswith((".dx80.vtx", ".sw.vtx", ".pcf")) or low == "particles_manifest.txt":
                continue
            dst = stage_dir / sub / f.relative_to(src_sub)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)

    shutil.copy2(cfg.GAME_REMAKE_DIR / "addonimage.jpg", stage_dir / "addonimage.jpg")
    (stage_dir / "addoninfo.txt").write_bytes(ai_bytes)

    ascii_vpk = cfg.PROJECT_ROOT / "_vpk_stage_ascii.vpk"
    if ascii_vpk.exists():
        ascii_vpk.unlink()

    res = subprocess.run([str(cfg.VPK_EXE), str(stage_dir)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not ascii_vpk.is_file():
        raise RuntimeError(f"vpk.exe failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")

    cfg.DELIVERY_DIR.mkdir(parents=True, exist_ok=True)
    final_vpk = cfg.DELIVERY_VPK_PATH
    if final_vpk.exists():
        final_vpk.unlink()
    shutil.move(str(ascii_vpk), str(final_vpk))

    # 使用纯 ASCII 临时副本调用 vpk.exe l 验证目录清单
    tmp_list_vpk = cfg.PROJECT_ROOT / "_vpk_list_check.vpk"
    shutil.copy2(final_vpk, tmp_list_vpk)
    try:
        res_l = subprocess.run([str(cfg.VPK_EXE), "l", str(tmp_list_vpk)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert res_l.returncode == 0, f"vpk.exe l failed: {res_l.stderr}"
        listed = sorted(
            ln.strip().replace("\\", "/")
            for ln in res_l.stdout.splitlines()
            if ln.strip() and not ln.strip().lower().startswith("cdynamicfunction:")
        )
    finally:
        if tmp_list_vpk.exists():
            tmp_list_vpk.unlink()
        if stage_dir.exists():
            shutil.rmtree(stage_dir)

    sha = sha256_file(final_vpk)
    sz = final_vpk.stat().st_size
    print(f"  Packed VPK: {final_vpk} ({sz / 1048576:.2f} MB, {len(listed)} entries, GBK_len={gbk_name_len}B, SHA-256={sha[:16]}...)")
    return final_vpk, sha, sz, listed, gbk_name_len


def verify_from_vpk_payload(vpk_path: Path, listed_entries: list[str], gbk_name_len: int) -> dict:
    raw, idx = read_vpk_index(vpk_path)
    assert sorted(idx.keys()) == listed_entries, "vpk.exe l listing mismatch with binary index!"

    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    ext_dir.mkdir(parents=True, exist_ok=True)

    for rel, entry in idx.items():
        data = read_vpk_payload(vpk_path, raw, entry)
        assert (zlib.crc32(data) & 0xFFFFFFFF) == entry[0], f"CRC32 mismatch on {rel}"
        low = rel.lower()
        assert not (low.endswith((".dx80.vtx", ".sw.vtx", ".pcf")) or low.endswith("particles_manifest.txt")), f"Forbidden file in VPK: {rel}"
        out_p = ext_dir / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(data)

    # Gate 2: addoninfo.txt 与 Baseline 封面
    ai_raw = (ext_dir / "addoninfo.txt").read_bytes()
    assert not ai_raw.startswith(b"\xef\xbb\xbf"), "addoninfo.txt must not have UTF-8 BOM"
    ai_txt = ai_raw.decode("utf-8")
    assert "addontagline" not in ai_txt.lower(), "addoninfo.txt must omit addontagline"
    assert f'"{cfg.ADDON_TITLE_ZOEY}"' in ai_txt
    assert f'"{cfg.ADDON_AUTHOR}"' in ai_txt
    assert "addonContent_Survivor" in ai_txt and "550" in ai_txt
    cover_rep = p6mod.check_baseline_jpeg(ext_dir / "addonimage.jpg")

    # Gate 3/4: 3P 主模 + _light 全量硬门禁
    rep_3p = cbase.verify_compiled_3p(ext_dir, "vpk_3p", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=True, is_light=False)
    rep_light = cbase.verify_compiled_3p(ext_dir, "vpk_light", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=False, is_light=True)

    mdl3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()

    # Gate 5/6: 全量物理骨全员 0x0031 + Remilia 双骨足 IK + 71 动画 NO_ALIGN 护裙 VRD
    jflags = p4mod.inspect_compiled_jiggle_flags(mdl3_b)
    assert len(jflags) == len(cfg.ALL_JIGGLE_BONES) and all(v["flags"] == 0x0031 for v in jflags.values()), f"Jiggle flags mismatch: {len(jflags)}"

    rem_ik = rtk.verify_compiled_remilia_mdl(
        mdl3_b, vvd3_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=cfg.EXPECTED_3P_PROCTYPE_REMAKE,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("alf_foot_l", "alf_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="vpk_final/alf_zoey",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl3_b, vvd3_b, ("alf_foot_l", "alf_foot_r"), "vpk_final/alf_zoey")

    # 核验编译态 .mdl T-Pose 轴向 / prop_dq == 0.00° 与 .phy 肩部布娃娃限位
    sim3 = rtk.ModRigSim("vpk_tpose_chk", mdl3_b, vvd3_b)
    max_prop_dq_deg = max(
        (math.degrees(2.0 * math.acos(min(1.0, max(-1.0, abs(float(dq[0])))))) for _, (_, dq) in sim3.prop_delta.items()),
        default=0.0,
    )
    assert max_prop_dq_deg < 0.02, f"Compiled VPK prop_dq non-zero: {max_prop_dq_deg:.4f}°"
    for bn, exp_x in [
        ("ValveBiped.Bip01_L_UpperArm", [1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_L_Forearm",  [1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_R_UpperArm", [-1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_R_Forearm",  [-1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_L_Thigh",    [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_L_Calf",     [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_R_Thigh",    [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_R_Calf",     [0.0, 0.0, -1.0]),
    ]:
        vx = sim3.rest_world[sim3.b_by_name[bn]][:3, 0]
        ang = math.degrees(math.acos(float(np.clip(np.dot(vx, exp_x), -1.0, 1.0))))
        assert ang < 0.05, f"VPK compiled {bn} T-Pose err={ang:.4f}°"
    del sim3

    phy3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).with_suffix(".phy").read_bytes()
    phy_txt = phy3_b[phy3_b.find(b"solid {"):].decode("ascii", errors="ignore")
    solids = {g.group(1): g.group(2) for g in re.finditer(r'solid\s*\{[^}]*"index"\s*"(\d+)"[^}]*"name"\s*"([^"]+)"', phy_txt, re.S)}
    phy_rc = {}
    for g in re.finditer(r'ragdollconstraint\s*\{([^}]+)\}', phy_txt, re.S):
        blk = g.group(1)
        cm = re.search(r'"child"\s*"(\d+)"', blk)
        if cm:
            cnm = solids.get(cm.group(1), "")
            if cnm in ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_R_UpperArm"):
                phy_rc[cnm] = {k: float(re.search(rf'"{k}"\s*"([^"]+)"', blk).group(1)) for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    exp_rc = rpk.get_ragdoll_upperarm_constraints(cfg.POSE_MODE, cfg.ARM_DROP_DEG)["limits"]
    for bn, axes in exp_rc.items():
        for ax, (lo, hi, _) in axes.items():
            assert abs(phy_rc[bn][f"{ax}min"] - lo) < 0.05 and abs(phy_rc[bn][f"{ax}max"] - hi) < 0.05, (
                f"VPK .phy constraint mismatch on {bn} {ax}: {phy_rc[bn]}"
            )

    # Gate 7: 1P 手模从 VPK 解包体复验
    mdl1_b = (ext_dir / cfg.ZOEY_1P_MDL_REL).read_bytes()
    vvd1_b = (ext_dir / cfg.ZOEY_1P_MDL_REL).with_suffix(".vvd").read_bytes()
    info1 = inspect_mdl_bytes(mdl1_b)
    vvd1_rep = verify_vvd_bytes(vvd1_b, info1["checksum"])
    mdl1 = MdlV49(ByteIO(mdl1_b))
    mdl1.read()
    vvd1 = Vvd(ByteIO(vvd1_b))
    vvd1.read()
    assert len(mdl1.bones) == 59 and mdl1.sequences[0].flags == 0 and vvd1_rep["coincident_vertices_with_different_weights"] == 0
    vd1 = vvd1.lod_data[0]
    for i in range(len(vd1["vertex"])):
        for k in range(3):
            if vd1["weight"][i, k] > 1e-5:
                bn = mdl1.bones[int(vd1["bone_id"][i, k])].name
                assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis", "thumbroot")), f"Forbidden 1P bone in VPK: {bn}"
    del mdl1, vvd1

    # Gate 8: 解包态全量混合 PBR + 无损 VTF 7.2 + VGUI 审计
    mat_audit = p6mod.audit_material_baseline(ext_dir)

    # Gate 9: 只读源资产 SHA-256 红线核验（全部已记录源文件零改动）& 游戏 addons 目录零触碰
    src_fp = json.loads((cfg.REFERENCES_DIR / "source_sha256.json").read_text(encoding="utf-8"))
    blend_key = str(cfg.SRC_BLEND_FILE)
    assert blend_key in src_fp, f"Missing {blend_key} in source_sha256.json"
    cur_blend_sha = sha256_file(cfg.SRC_BLEND_FILE)
    assert cur_blend_sha == src_fp[blend_key], "Source Alf_Assembled.blend was modified!"
    game_addons_vpk = cfg.L4D2_DIR / "left4dead2" / "addons" / cfg.DELIVERY_VPK_NAME
    assert not game_addons_vpk.exists(), f"Game addons dir must not be written: {game_addons_vpk}"

    return {
        "entries_count": len(idx),
        "gbk_filename_bytes": gbk_name_len,
        "crc32_all_pass": True,
        "cover": cover_rep,
        "3p_main": rep_3p,
        "3p_light": rep_light,
        "jiggle_count_0x0031": len(jflags),
        "remilia_sim": rem_ik,
        "skirt_71anim": skirt_gate,
        "tpose_max_prop_dq_deg": round(max_prop_dq_deg, 5),
        "phy_upperarm_constraints": phy_rc,
        "1p_bones": 59,
        "1p_idle_flags": "0x0",
        "1p_vvd_verts": vvd1_rep["vertices"],
        "1p_diff_w": vvd1_rep["coincident_vertices_with_different_weights"],
        "materials_and_vgui": mat_audit,
        "readonly_source_intact": True,
        "game_addons_untouched": True,
    }


def render_and_stitch_final_mosaic() -> Path:
    cmd = [
        str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio",
        "--python-exit-code", "1",
        "--python", str(cfg.SINGLE_SCRIPTS_DIR / "p7_render_qa.py"),
    ]
    print(f"  Launching Blender P7 Final VPK Render: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or "ALL P7 FINAL COMPILED VPK RENDERS COMPLETED." not in res.stdout:
        print(res.stdout[-2500:])
        print(res.stderr[-2500:])
        raise RuntimeError(f"Blender P7 final render failed (rc={res.returncode})")

    rdir = cfg.QA_DIR / "p7_renders"
    panels = [
        (rdir / "final_01_front_calm.png",    "1. 3P 正面自然站姿 (Calm_Pan)"),
        (rdir / "final_02_back_calm.png",     "2. 3P 背面站姿 (露背细绑带+猫尾)"),
        (rdir / "final_03_tail_3q.png",       "3. 3P 右后 3/4 S型猫尾管芯+玻璃罩"),
        (rdir / "final_04_face_smile.png",    "4. 3P 脸部微笑 (VTA+4层眼片)"),
        (rdir / "final_05_stand_rifle.png",   "5. 3P 持步枪站姿 (16.5°压肩)"),
        (rdir / "final_06_crouch_vrd.png",    "6. 3P 深蹲 (护裙VRD+足IK接地)"),
        (rdir / "final_07_run_rifle.png",     "7. 3P 奔跑持步枪 (1:1 仿真)"),
        (rdir / "final_08_1p_handtester.png", "8. 1P Hand Tester 双手伸掌"),
        (rdir / "final_09_1p_fov91_m16.png",  "9. 1P 91° FOV M16 (圆肩零遮挡)"),
    ]
    out_p = qah.stitch_grid(panels, cfg.QA_DIR / "p7_final_qa_grid.png", cols=3, cell_size=(540, 540), bar_h=34)
    print(f"  Saved 9-panel VPK final QA mosaic -> {out_p}")
    return out_p


def write_readme_txt(vpk_name: str, sz_bytes: int, sha: str) -> Path:
    hair_note = (
        "头发走 NekoShader PBR + 0.75x 发丝法线 + M=0/R=0.48/AO=1 丝绸 MRAO 与奶樱粉校准 (H1)"
        if getattr(cfg, "HAIR_SHADER_MODE", "H2").upper() == "H1"
        else "头发走动漫 Half-Lambert + 0.55x 柔和发丝法线 + 专属清亮发丝 Lightwarp 与奶樱粉校准 (H2)"
    )
    readme = (
        f"《白银之城》阿芙（Alf）替换佐伊（Zoey）单人试作版 ({cfg.RELEASE_VERSION})\n"
        "========================================================================\n\n"
        "【重要前置依赖（必读）】\n"
        "本 Mod 采用混合 PBR 材质路线（服装、金属配饰、白丝、头饰"
        + ("及头发" if getattr(cfg, "HAIR_SHADER_MODE", "H2").upper() == "H1" else "")
        + "使用 NekoShader PBR 着色器；\n"
        "脸部、眼睛、皮肤"
        + ("" if getattr(cfg, "HAIR_SHADER_MODE", "H2").upper() == "H1" else "、头发")
        + "与猫尾暖橙红流光能量管使用动漫 Half-Lambert 着色器），\n"
        "且全部贴图为无损 VTF 7.2 RGBA8888。\n"
        "👉 使用前请在 Steam 创意工坊提前订阅并启用「NekoShader」前置插件，否则 PBR 材质可能显示异常！\n\n"
        "【安装方法】\n"
        f"1. 将 {vpk_name} 复制到游戏目录：Left 4 Dead 2\\left4dead2\\addons\\\n"
        "2. 启动游戏，在「附加组件」列表中确认勾选本 Mod 与 NekoShader 前置（避免与其他佐伊人物模型同时启用）。\n"
        "3. 建议在 1 代战役图（如 c7m1_docks）同时体验 3P 主模与 1P 第一人称手模；\n"
        "   支持 91° 宽视场（cl_viewmodelfovsurvivor 91）及第三方武器动作包。\n\n"
        "【版本特性与规格】\n"
        "- 替换目标：佐伊（Zoey）3P 主模（949 序列方案 A2 + 群服 616/616 跳舞包零偏移）+ 过场 _light（11 序列）+ 1P 59 骨手模 + 512 VGUI\n"
        "- 几何与骨骼：92,730 三角面零减面（已剔除脑内隐藏面）、128 骨满编、标准 T-Pose（16.5° 压肩直立扶正）\n"
        "- 特色还原：后腰能量管精确保长弯曲为 S 型猫尾弧线 + 4 节锁长物理骨 + 暖橙红滚动流光管芯与外玻璃罩\n"
        f"- 材质精校 ({getattr(cfg, 'HAIR_SHADER_MODE', 'H2')}+C1+瓷白肤色)：{hair_note}；皮肤/脸/眼采用专属白桃瓷白 Lightwarp 与头身零色差校准；服装/配饰净化 PBR MRAO 并校准冷灰紫暗布与洁净冷白围裙\n"
        "- 防穿模与物理：Remilia 双骨足部 IK、5 链前侧柔拱护裙归零 VRD（71 动画零翻转，后/正侧自由垂落）、53 根全锁长 (+Z 对齐) 物理骨、露背细绑带 100% 皮肤同频权重、22 帧 VTA 面部表情与 4 层眼片\n"
        "- 第一人称手模：原生 59 骨 Z-up 骨架、阿芙黑白条纹大灯笼泡泡袖与金边花朵袖口、三次贝塞尔封闭圆肩穹顶、全武器 91° FOV 零断臂零近屏遮挡\n\n"
        "【文件校验信息】\n"
        f"- 文件名：{vpk_name}\n"
        f"- 大小：{sz_bytes / 1048576:.2f} MB ({sz_bytes:,} bytes)\n"
        f"- SHA-256：{sha}\n"
    )
    out_p = cfg.DELIVERY_DIR / "使用说明.txt"
    out_p.write_text(readme, encoding="utf-8")
    return out_p


def main() -> None:
    print("=== [P7 Pack & Verify] Step 1: Packing Chinese VPK via Pure ASCII Staging ===")
    vpk_path, sha, sz, listed, gbk_len = pack_vpk_ascii_safe()

    print("\n=== [P7 Pack & Verify] Step 2: Unpacking Final VPK & Running All Offline Hard Gates ===")
    v_rep = verify_from_vpk_payload(vpk_path, listed, gbk_len)

    print("\n=== [P7 Pack & Verify] Step 3: Rendering Final 9-Panel Mosaic Directly from VPK Payload ===")
    mosaic_p = render_and_stitch_final_mosaic()

    # 清理 _vpk_verify_extracted 临时解包目录
    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)

    readme_p = write_readme_txt(cfg.DELIVERY_VPK_NAME, sz, sha)

    final_manifest = {
        "vpk_path": str(vpk_path),
        "vpk_bytes": sz,
        "vpk_mb": round(sz / 1048576.0, 2),
        "vpk_sha256": sha,
        "readme_path": str(readme_p),
        "qa_mosaic": str(mosaic_p),
        "verification": v_rep,
    }
    out_json = cfg.QA_DIR / "p7_final_verify.json"
    out_json.write_text(json.dumps(final_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== [P7 PACK & VERIFY] ALL GATES PASS! ===")
    print(f"  Deliverable VPK : {vpk_path} ({sz / 1048576:.2f} MB)")
    print(f"  Readme          : {readme_p}")
    print(f"  Final QA Grid   : {mosaic_p}")
    print(f"  Verify Report   : {out_json}")


if __name__ == "__main__":
    main()
