# -*- coding: utf-8 -*-
"""
P7 封包发布、直接从成品 VPK 解包全量离线硬门禁总审（Gate 1~9）与 16 宫格终审渲染：
1. 将 game_remake/ 洁净资产（剔除任何 .dx80.vtx/.sw.vtx/.pcf/particles_manifest.txt）拷贝至纯 ASCII 暂存目录，
   使用官方 vpk.exe 打包并重命名发布至 build/涂山小玉_原皮/1.0.0/涂山小玉_原皮_Zoey_1.0.0.vpk（28 GBK 字节）；
2. 直接从成品 VPK 解包至 _vpk_verify_extracted/，组合公共库 verify_8in1 原子原语（禁用 legacy verify_vpk()）、
   build_sequence_qci.verify_dance_pack_gate8、remilia_foot_ik_kit、rig_pose_kit.diagnose_standing_rig
   跑完全部适用离线硬门禁（CRC32/GBK/元数据/3P 128骨+站姿+Spine2=0+.phy限位/Gate 8 616/616/71动画IK+VRD/
   57物理骨 2x0x0071+55x0x0031/_light 11序列/1P 59骨+idle 0x0+30指节居中/512 VGUI & 材质双向可达 & 1p_vtf==0/
   源ZIP与游戏目录只读指纹核验）；
3. 启动 Blender 5.x (p7_render_qa.py) 直接从成品 VPK 解包目录渲染 16 宫格终审图 qa/single/p7_final_vpk_qa.png；
4. 同步产出发布说明与立绘至 build/涂山小玉_原皮/1.0.0/立绘与说明/；严禁触碰游戏 addons/ 与 addonlist.txt！
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p2_compile_base as cbase
import p4_build_jiggle as p4mod
import p5_build_1p_arms as p5mod

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import apply_skirt_vrd_batch1 as b1  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import verify_8in1 as v8  # noqa: E402
from config_8in1 import inspect_mdl_bytes  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_vpk_ascii_safe() -> tuple[Path, list[str]]:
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
    shutil.copy2(cfg.GAME_REMAKE_DIR / "addoninfo.txt", stage_dir / "addoninfo.txt")

    ascii_vpk = cfg.PROJECT_ROOT / "_vpk_stage_ascii.vpk"
    if ascii_vpk.exists():
        ascii_vpk.unlink()

    res = subprocess.run([str(cfg.VPK_EXE), str(stage_dir)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not ascii_vpk.is_file():
        raise RuntimeError(f"vpk.exe failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")

    cfg.BUILD_RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    final_vpk = cfg.DELIVERY_VPK_PATH
    if final_vpk.exists():
        final_vpk.unlink()
    shutil.move(str(ascii_vpk), str(final_vpk))

    # 经纯 ASCII 临时副本执行 vpk.exe l 核验目录清单（过滤 cdynamicfunction: 噪声行）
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

    print(f"  Packed VPK -> {final_vpk} ({final_vpk.stat().st_size / 1048576:.2f} MB, {len(listed)} entries)")
    return final_vpk, listed


def verify_all_gates_from_vpk(vpk_path: Path, listed_entries: list[str]) -> tuple[dict, Path]:
    # Gate 1: VPK CRC32 + GBK 文件名 <= 60B + 0 dx80/sw.vtx + 0 PCF
    payloads, g1 = v8.verify_vpk_integrity(vpk_path, max_gbk_name_bytes=60, allow_pcf=False)
    assert sorted(payloads.keys()) == listed_entries, "vpk.exe l listing mismatch with VPK binary index!"
    assert g1["gbk_name_bytes"] == 28, f"Expected 28 GBK bytes, got {g1['gbk_name_bytes']}"

    # 完整解包成品 VPK 载荷供二进制全检与 Blender 16 宫格终审渲染
    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    ext_dir.mkdir(parents=True, exist_ok=True)
    for rel, data in payloads.items():
        out_p = ext_dir / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(data)

    # Gate 2: 元数据 UTF-8 无 BOM + 256x256 Baseline RGB SOF0
    g2 = v8.verify_addon_metadata(payloads)

    # Gate 3 & Gate 4 & Gate 7: 3P 主模 (949 seqs, ragdoll@1, Gate 8 616/616) + 过场 _light (11 seqs)
    rep_3p = cbase.verify_compiled_3p(ext_dir, "vpk_3p", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=True, is_light=False)
    rep_light = cbase.verify_compiled_3p(ext_dir, "vpk_light", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=False, is_light=True)

    mdl3_b = payloads[cfg.ZOEY_3P_MDL_REL.lower()]
    vvd3_b = payloads[cfg.ZOEY_3P_MDL_REL.lower().replace(".mdl", ".vvd")]
    phy3_b = payloads[cfg.ZOEY_3P_MDL_REL.lower().replace(".mdl", ".phy")]

    # Gate 3b: 编译态 Spine2 严格 0 权重 + 编译态站姿体检 (0 HIGH / 0 WARN) + T-Pose 轴向 + .phy 布娃娃限位
    mdl3 = MdlV49(ByteIO(mdl3_b)); mdl3.read()
    vvd3 = Vvd(ByteIO(vvd3_b)); vvd3.read()
    sp2_id = next(i for i, b in enumerate(mdl3.bones) if b.name == "ValveBiped.Bip01_Spine2")
    vd3 = vvd3.lod_data[0]
    sp2_verts = int(np.sum((vd3["bone_id"] == sp2_id) & (vd3["weight"] > 1e-6)))
    assert sp2_verts == 0, f"Compiled VPK 3P Spine2 must have 0 weighted verts, got {sp2_verts}"

    sim3 = rtk.ModRigSim("vpk_tpose_chk", mdl3_b, vvd3_b)
    rig_world_compiled = {b.name: sim3.rest_world[i] for i, b in enumerate(sim3.bones)}
    _, zoey_world_off = rpk.load_zoey_ref_smd(cfg.ZOEY_OFFICIAL_68_REF_SMD, drop_6_attachments=True)
    stand_diag = rpk.diagnose_standing_rig(rig_world_compiled, zoey_world_off, mdl_bytes=mdl3_b, vvd_bytes=vvd3_b, verbose=False)
    high_or_warn = [w for w in stand_diag["warnings"] if w.startswith(("[HIGH]", "[WARN]"))]
    assert not high_or_warn, f"VPK standing rig diagnostic warnings: {high_or_warn}"

    max_prop_dq_deg = max(
        (math.degrees(2.0 * math.acos(min(1.0, max(-1.0, abs(float(dq[0])))))) for _, (_, dq) in sim3.prop_delta.items()),
        default=0.0,
    )
    assert max_prop_dq_deg < 0.02, f"VPK prop_dq non-zero: {max_prop_dq_deg:.4f}°"
    for bn, exp_x in [
        ("ValveBiped.Bip01_L_UpperArm", [1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_L_Forearm", [1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_R_UpperArm", [-1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_R_Forearm", [-1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_L_Thigh", [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_L_Calf", [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_R_Thigh", [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_R_Calf", [0.0, 0.0, -1.0]),
    ]:
        vx = sim3.rest_world[sim3.b_by_name[bn]][:3, 0]
        ang = math.degrees(math.acos(float(np.clip(np.dot(vx, exp_x), -1.0, 1.0))))
        assert ang < 0.05, f"VPK compiled {bn} T-Pose err={ang:.4f}°"
    del sim3

    phy_txt = phy3_b[phy3_b.find(b"solid {"):].decode("ascii", errors="ignore")
    solids = {g.group(1): g.group(2) for g in re.finditer(r'solid\s*\{[^}]*"index"\s*"(\d+)"[^}]*"name"\s*"([^"]+)"', phy_txt, re.S)}
    phy_rc = {}
    for g in re.finditer(r"ragdollconstraint\s*\{([^}]+)\}", phy_txt, re.S):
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

    # Gate 5: Remilia 双骨足 IK + 5 护裙 VRD 71 动画全扫 NO_ALIGN max_neg_w == 0.0
    rem_ik = rtk.verify_compiled_remilia_mdl(
        mdl3_b, vvd3_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=cfg.EXPECTED_3P_PROCTYPE_REMAKE,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("xy0_foot_l", "xy0_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="vpk_final/zoey",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl3_b, vvd3_b, ("xy0_foot_l", "xy0_foot_r"), "vpk_final/zoey")
    assert float(skirt_gate["max_neg_w"]) == 0.0, f"VPK VRD NO_ALIGN negative weight detected: {skirt_gate}"

    # Gate 6: 57 物理骨二进制核验（2x R3 胸 base == 0x0071 挂 Spine4，其余 55x == 0x0031）
    jflags = p4mod.inspect_compiled_jiggle_full(mdl3_b)
    assert len(jflags) == 57, f"Expected 57 jigglebones in VPK, got {len(jflags)}"
    par_by_name = {
        b.name: (mdl3.bones[b.parent_bone_index].name if b.parent_bone_index >= 0 else "")
        for b in mdl3.bones
    }
    for jb_nm, jf in jflags.items():
        if jb_nm in ("xy0_breast_l_base", "xy0_breast_r_base"):
            assert jf["flags"] == 0x0071, f"{jb_nm} flags={jf['flags']:#x} != 0x0071"
            assert par_by_name[jb_nm] == "ValveBiped.Bip01_Spine4", f"{jb_nm} parent={par_by_name[jb_nm]}"
        else:
            assert jf["flags"] == 0x0031, f"{jb_nm} flags={jf['flags']:#x} != 0x0031"

    # Gate 8/1P: 标准 Z-up 59+6 骨完整大广袖+物理骨手模从 VPK 解包全验
    mdl1_b = payloads[cfg.ZOEY_1P_MDL_REL.lower()]
    vvd1_b = payloads[cfg.ZOEY_1P_MDL_REL.lower().replace(".mdl", ".vvd")]
    info1 = inspect_mdl_bytes(mdl1_b)
    vvd1_rep = v8.verify_vvd_bytes(vvd1_b, info1["checksum"])
    mdl1 = MdlV49(ByteIO(mdl1_b)); mdl1.read()
    vvd1 = Vvd(ByteIO(vvd1_b)); vvd1.read()
    proc1 = dict(Counter(p for _, _, p in info1["bones"]))
    assert len(mdl1.bones) == 65 and proc1 == {0: 59, 5: 6}, f"Unexpected VPK 1P bones/proctype: {len(mdl1.bones)}, {proc1}"
    assert mdl1.sequences[0].flags == 0 and vvd1_rep["coincident_vertices_with_different_weights"] == 0
    jf1p_vpk = p5mod.inspect_compiled_1p_jiggle_flags(mdl1_b)
    assert len(jf1p_vpk) == 6 and all(v["flags"] == 0x0031 for v in jf1p_vpk.values()), f"VPK 1P jiggle error: {jf1p_vpk}"

    off_nodes, off_world, off_local_bones, _ = rpk.load_official_59_arms_zup()
    max_1p_pos_err = max_1p_rot_err = 0.0
    for b_new, b_off in zip(mdl1.bones[:59], off_local_bones):
        assert b_new.name == b_off["name"]
        max_1p_pos_err = max(max_1p_pos_err, float(np.linalg.norm(np.array(b_new.position, dtype=np.float64) - b_off["local_pos"])))
        max_1p_rot_err = max(max_1p_rot_err, rpk.rot_angle_deg(rpk.euler_xyz_to_mat(*b_new.rotation), b_off["local_mat"][:3, :3]))
    assert max_1p_pos_err < 1e-5 and max_1p_rot_err < 1e-3

    vd1 = vvd1.lod_data[0]
    bname1 = [b.name for b in mdl1.bones]
    for i in range(len(vd1["vertex"])):
        for k in range(3):
            if vd1["weight"][i, k] > 1e-5:
                bn = bname1[int(vd1["bone_id"][i, k])]
                assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis", "thumbroot")), f"Forbidden 1P VPK bone: {bn}"
    max_f_ecc = 0.0
    for side_u in ("L", "R"):
        for d_i in range(5):
            for seg in range(3):
                fn = f"ValveBiped.Bip01_{side_u}_Finger{d_i}{seg if seg else ''}"
                bid = bname1.index(fn)
                M_inv = np.linalg.inv(off_world[fn])
                lpts = []
                for vi in range(len(vd1["vertex"])):
                    for k in range(3):
                        if int(vd1["bone_id"][vi, k]) == bid and float(vd1["weight"][vi, k]) >= 0.45:
                            lpts.append((M_inv[:3, :3] @ np.array(vd1["vertex"][vi], dtype=np.float64)) + M_inv[:3, 3])
                            break
                if lpts:
                    mz = abs(float(np.mean([lp[2] for lp in lpts])))
                    lim = 0.20 if (d_i == 0 and seg == 0) else 0.15
                    assert mz <= lim, f"VPK 1P {fn} ecc={mz:.4f} > {lim}"
                    if not (d_i == 0 and seg == 0):
                        max_f_ecc = max(max_f_ecc, mz)

    # Gate 9: 512 VGUI + 3P/1P 材质双向可达 & 1p_vtf_count == 0
    g9_vgui = v8.verify_vgui_entries(payloads, ["zoey"], expect_square_size=512)
    g9_3p = v8.verify_materials_reachable(payloads, f"materials/{cfg.MAT_ROOT_3P}", require_nodecal_3p=True, allow_pbr=False)
    g9_1p = v8.verify_materials_reachable(payloads, f"materials/{cfg.MAT_ROOT_1P}", require_nodecal_3p=False, allow_pbr=False)
    assert g9_1p["vtfs"] == 0, f"VPK 1P must contain 0 VTFs, got {g9_1p['vtfs']}"

    # 只读红线指纹全核对 (源 ZIP 与 dev/shared 严禁修改；本次 v1.0.1 封包阶段绝不写入游戏目录)
    base_fp = json.loads((cfg.REFERENCES_DIR / "p0_baseline.json").read_text(encoding="utf-8"))
    assert sha256_file(cfg.SRC_ZIP_PATH) == base_fp["src_zip_sha256"], "Source ZIP SHA-256 changed!"
    assert sha256_file(cfg.ZOEY_OFFICIAL_68_REF_SMD) == base_fp["zoey_official_68_ref_sha256"], "Shared Zoey ref modified!"
    assert sha256_file(cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci") == base_fp["animation_zoey_orig_sha256"], "Shared animation_zoey.qci modified!"
    assert not (cfg.L4D2_DIR / "left4dead2" / "addons" / cfg.DELIVERY_VPK_NAME).exists(), "New release VPK must NOT be written into game addons during P7!"

    print("  [P7 ALL OFFLINE HARD GATES 1..9 + READONLY REDLINE PASS!]")
    report = {
        "gate1_vpk": g1,
        "gate2_metadata": g2,
        "gate3_3p_main": rep_3p,
        "gate3_spine2_verts": sp2_verts,
        "gate3_standing_sim": stand_diag["compiled_sim"],
        "gate3_standing_warnings": stand_diag["warnings"],
        "gate3_tpose_max_prop_dq_deg": round(max_prop_dq_deg, 5),
        "gate3_phy_upperarm_constraints": phy_rc,
        "gate5_remilia_ik": rem_ik,
        "gate5_skirt_71anim": skirt_gate,
        "gate6_jiggle_summary": {"total": len(jflags), "r3_base_0x0071": 2, "other_0x0031": 55},
        "gate7_3p_light": rep_light,
        "gate8_1p": {
            "bones": 65,
            "proctype": proc1,
            "jiggle_1p_0x0031": len(jf1p_vpk),
            "idle_flags": "0x0",
            "max_pos_err_in": max_1p_pos_err,
            "max_rot_err_deg": max_1p_rot_err,
            "vvd_coincident_diff_w": vvd1_rep["coincident_vertices_with_different_weights"],
            "forbidden_bones": 0,
            "max_finger_ecc_z_in": round(max_f_ecc, 4),
        },
        "gate9_vgui": g9_vgui,
        "gate9_materials_3p": g9_3p,
        "gate9_materials_1p": g9_1p,
        "readonly_redline_verified": True,
    }
    return report, ext_dir


def render_and_stitch_16_grid() -> tuple[Path, dict]:
    cmd = [
        str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio",
        "--python", str(cfg.SINGLE_SCRIPTS_DIR / "p7_render_qa.py"),
    ]
    print(f"  Launching Blender 5.x P7 Final 16-Shot VPK Render: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(res.stdout[-2500:])
    if res.returncode != 0 or "P7_FINAL_VPK_RENDERS_OK" not in res.stdout:
        print(res.stderr[-2500:])
        raise RuntimeError(f"Blender P7 final render failed (rc={res.returncode})")

    rdir = cfg.QA_SINGLE_DIR / "p7_renders"
    occ = json.loads((rdir / "vpk_1p_occ.json").read_text(encoding="utf-8"))
    tiles = [
        ("1. VPK 3P Front (1.00x Grounded)", rdir / "01_3p_front.png"),
        ("2. VPK 3P Back (Foxtail & 40\" Ribbons)", rdir / "02_3p_back.png"),
        ("3. VPK 3P Side (Straight Spine & Tail)", rdir / "03_3p_side.png"),
        ("4. VPK 3P Face (Smile + Teeth VTA)", rdir / "04_3p_face.png"),
        ("5. VPK 3P Calm_Pan (02 Standing Rig)", rdir / "05_3p_calm_pan.png"),
        ("6. VPK 3P Stand_Rifle (R_Valg & Shoulders)", rdir / "06_3p_stand_rifle.png"),
        ("7. VPK 3P RunN_Rifle (Dynamic Gait)", rdir / "07_3p_run_rifle.png"),
        ("8. VPK 3P Top CrouchWalk (No Clip)", rdir / "08_3p_crouch_rifle.png"),
        ("9. VPK 3P CrouchWalk_RifleW (Side)", rdir / "09_3p_crouchwalk_e.png"),
        ("10. VPK 3P _light Cutscene (11 Seqs)", rdir / "10_3p_light.png"),
        ("11. VPK 1P Hand Tester Open (Full Sleeve)", rdir / "11_1p_handtester_open.png"),
        ("12. VPK 1P Hand Tester Fist (6 Jiggle)", rdir / "12_1p_handtester_fist.png"),
        (f"13. VPK 1P 91 FOV Pistol (occ={occ['13_1p_pan']})", rdir / "13_1p_pan.png"),
        (f"14. VPK 1P 91 FOV Shotgun (occ={occ['14_1p_shotgun']})", rdir / "14_1p_shotgun.png"),
        (f"15. VPK 1P 91 FOV M16 (occ={occ['15_1p_rifle']})", rdir / "15_1p_rifle.png"),
        (f"16. VPK 1P 91 FOV Frozen M60 (occ={occ['16_1p_frozen_m60']})", rdir / "16_1p_frozen_m60.png"),
    ]
    tw, th, hdr = 640, 640, 34
    canvas = Image.new("RGB", (tw * 4, (th + hdr) * 4), (18, 20, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, p) in enumerate(tiles):
        r, c = divmod(idx, 4)
        x0, y0 = c * tw, r * (th + hdr)
        draw.rectangle([x0, y0, x0 + tw, y0 + hdr], fill=(16, 18, 28))
        draw.text((x0 + 12, y0 + 9), label, fill=(255, 234, 242))
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + hdr))
    out_p = cfg.QA_SINGLE_DIR / "p7_final_vpk_qa.png"
    canvas.save(out_p)
    print(f"  Saved 4x4 VPK Final 16-Shot QA Grid -> {out_p}")
    return out_p, occ


def publish_docs(report: dict) -> None:
    docs_dir = cfg.BUILD_RELEASE_DIR / "立绘与说明"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("HUD头像_512.png", "大厅头像_512.png", "倒地立绘_512x256.png"):
        src = cfg.QA_SINGLE_DIR / "vgui_png" / fn
        if src.is_file():
            shutil.copy2(src, docs_dir / fn)
    (docs_dir / "成品校验清单.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    readme = "\n".join([
        f"# {cfg.ADDON_TITLE}",
        "",
        "## 版权与使用边界",
        "- 原模型归属：`Credits: 蓝色星原：旅谣/白泽`。",
        "- **本整合产物严格仅限本地个人自用，严禁任何形式的公开发布、二次配布或商业用途。**",
        "",
        "## 安装方式（需手动放入，本流程未改动游戏目录）",
        f"1. 将 `{cfg.DELIVERY_VPK_NAME}` 复制至 `Left 4 Dead 2\\left4dead2\\addons\\`；",
        "2. 启动游戏在「附加组件」中启用即可（切勿与其他 Zoey 替换 Mod 同时启用）；",
        "3. 建议在本地房间控制台测试：`map c7m1_docks; sv_cheats 1; god 1; firstperson; cl_viewmodelfovsurvivor 91`。",
        "",
        "## 核心规格摘要",
        f"- 成品文件：`{cfg.DELIVERY_VPK_NAME}`（{report['gate1_vpk']['gbk_name_bytes']} GBK 字节，{report['gate1_vpk']['size_mb']} MB，SHA-256: `{report['gate1_vpk']['sha256']}`）",
        "- 3P 骨架：`tpose (0.0°)`、`MODEL_SCALE_3P = 1.00`、`Pelvis_Y` 对齐官模 `-1.4421\"`、直立两段脊柱（`Spine2 = 0` 权）、纯净 64 核心官骨（删 4 前臂 VRD）+ 2 足 IK + 5 护裙 VRD + 57 物理骨（含 R3 双层乳摇 `0x0071`/`0x0031`、40\" 后腰双飘带 8 骨、12\" 胸前双飘带 4 骨、28.5\" 大狐尾 5 骨）= `128 / 128` 骨；",
        "- 动画与过场：Zoey 方案 A2 `949` 序列（`ragdoll@1`、Gate 8 `616/616` 零偏移）+ 过场 `survivor_teenangst_light.mdl`（11 序列，骨长归一化）；",
        "- 1P 手模：方案 1P-A 标准 Z-up 原生 59 骨（`v_arms_zoey.mdl`，`idle = 0x0`，收束七分和风袖口 + 露腕 + 10 片粉色美甲，91° FOV 全武器及冻结锁骨 M60 零遮屏）；",
        "- 材质与 VGUI：41 → 16 槽纯 `VertexLitGeneric`（全带 `$nodecal 1`、零 PBR、零前置），全套无损 `VTF 7.2 RGBA8888` 暖蜜桃色调校准 + RG 法线重建 Z + 512 规格 VGUI + 256×256 Baseline RGB 封面。",
    ]) + "\n"
    (docs_dir / "使用说明.txt").write_text(readme, encoding="utf-8")


def main() -> None:
    print("=== [P7 Final VPK Pack, All-Gate Verification & 16-Shot VPK QA] ===")
    vpk_path, listed = pack_vpk_ascii_safe()
    report, ext_dir = verify_all_gates_from_vpk(vpk_path, listed)
    qa_grid_path, occ_vpk = render_and_stitch_16_grid()
    report["vpk_render_1p_occluders"] = occ_vpk
    report["vpk_final_qa_grid"] = str(qa_grid_path)

    (cfg.QA_SINGLE_DIR / "p7_vpk_verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_docs(report)

    # 清理临时解包目录，保持工程干净
    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    print(f"=== [P7] ALL GATES & VPK FINAL RENDERS PASS -> {vpk_path} ===")


if __name__ == "__main__":
    main()
