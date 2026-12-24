# -*- coding: utf-8 -*-
"""
《极昼星蝶 · 洛天依》1转8：S10 Blender 5.3 成品 VPK 16 宫格终审渲染脚本
严格直接从最终发布目录 build/极昼星蝶洛天依/1.0.0/ 的全部 9 个成品 VPK 解包二进制载荷渲染！
渲染 16 宫格总览图 qa/qa_8in1_final_vpk.png：
- Row 1：独立分包 Zoey / Zoey _light / Francis / Francis _light
- Row 2：独立分包 Rochelle / Ellis / Bill / Louis
- Row 3：独立分包 Nick / Coach / 整合包共享材质 3P 背面大翅膀 / 整合包共享材质 3P 脸部微距微笑特写
- Row 4：整合包深蹲手枪俯视 (v1.0.5 0穿模裙摆 + Remilia IK) / 整合包倒地 Idle_Incap_Pistol (ikautoplaylock 0 1 实拍) /
         独立分包 Zoey 1P M16 @ 91° FOV (63B+腕丝带) / 整合包 Rochelle 1P 双持 (10蓝美甲+薄纱泡袖) @ 91° FOV
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config_luotianyi8 as cfg


def run_inside_blender() -> None:
    import bpy
    from mathutils import Quaternion, Vector

    sys.path.insert(0, str(cfg.LOUIS_ROOT / "scripts"))
    import luotianyi_qa_helper as qah
    import render_p7_final_qa as p7r
    import remilia_foot_ik_kit as rtk

    sbq = qah.patch_sbq()

    def extract_vpk_to(vpk_path: Path, dst_dir: Path) -> None:
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        raw, idx = cfg.read_vpk_index(vpk_path)
        for rel, ent in idx.items():
            data = cfg.read_vpk_payload(vpk_path, raw, ent)
            out_p = dst_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(data)

    ext_root = cfg.BUILD_DIR / "_vpk_qa_extract"
    out_dir = cfg.QA_DIR / "vpk_qa_renders"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rel_bundle = cfg.RELEASE_DIR / "整合包" / cfg.BUNDLE_VPK_NAME
    assert rel_bundle.is_file(), f"Missing release bundle VPK: {rel_bundle}"
    bundle_dir = ext_root / "bundle"
    extract_vpk_to(rel_bundle, bundle_dir)

    split_dirs = {}
    for spec in cfg.SURVIVORS:
        vp = cfg.RELEASE_DIR / "独立分包" / cfg.split_vpk_name(spec.key)
        assert vp.is_file(), f"Missing release split VPK: {vp}"
        sd = ext_root / f"split_{spec.key}"
        extract_vpk_to(vp, sd)
        split_dirs[spec.key] = sd

    s = cfg.MODEL_SCALE_3P
    tiles: list[tuple[str, str]] = []

    def render_3p_rest(tag: str, title: str, root_dir: Path, mdl_stem_rel: str, loc, tgt, lens: float, flex=None):
        m = sbq.CompiledModel(root_dir / "models" / mdl_stem_rel)
        scene = sbq.reset_scene(560, 560, transparent=False, bg_color=(0.14, 0.16, 0.22), samples=12)
        scene.view_settings.view_transform = "Standard"
        p7r.setup_bright_qa_studio()
        sbq.add_ground_grid(80.0, 0.0)
        m.spawn_to_blender(tag, [root_dir], flex_weights=flex)
        p7r.soften_anime_preview_shaders()
        sbq.aim_camera(loc, tgt, lens=lens)
        p = out_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        tiles.append((title, str(p)))

    front_loc = (0.0, -138.0 * s, 34.0 * s)
    front_tgt = (0.0, 0.0, 33.0 * s)

    # Row 1: Zoey + Zoey _light + Francis + Francis _light
    render_3p_rest("01_zoey", "1. Split Zoey (949 seqs | Gate8 616)", split_dirs["zoey"], "survivors/survivor_teenangst", front_loc, front_tgt, 46.0)
    render_3p_rest("02_zoey_light", "2. Split Zoey _light (Cutscene 11)", split_dirs["zoey"], "survivors/survivor_teenangst_light", (-36.0 * s, -132.0 * s, 34.0 * s), front_tgt, 46.0)
    render_3p_rest("03_francis", "3. Split Francis (1167 | ragdoll@13)", split_dirs["francis"], "survivors/survivor_biker", front_loc, front_tgt, 46.0)
    render_3p_rest("04_francis_light", "4. Split Francis _light (Cutscene 11)", split_dirs["francis"], "survivors/survivor_biker_light", (36.0 * s, -132.0 * s, 34.0 * s), front_tgt, 46.0)

    # Row 2: Rochelle + Ellis + Bill + Louis
    render_3p_rest("05_rochelle", "5. Split Rochelle (939 | Gate8 616)", split_dirs["rochelle"], "survivors/survivor_producer", front_loc, front_tgt, 46.0)
    render_3p_rest("06_ellis", "6. Split Ellis (1073 | Gate8 616)", split_dirs["ellis"], "survivors/survivor_mechanic", front_loc, front_tgt, 46.0)
    render_3p_rest("07_bill", "7. Split Bill (1090 | Gate8 616)", split_dirs["bill"], "survivors/survivor_namvet", front_loc, front_tgt, 46.0)
    render_3p_rest("08_louis", "8. Split Louis (1164 | ragdoll@10)", split_dirs["louis"], "survivors/survivor_manager", front_loc, front_tgt, 46.0)

    # Row 3: Nick + Coach + Bundle Back (Full-Scale Wings) + Bundle Face Smile Macro
    render_3p_rest("09_nick", "9. Split Nick (1077 | Gate8 616)", split_dirs["nick"], "survivors/survivor_gambler", front_loc, front_tgt, 46.0)
    render_3p_rest("10_coach", "10. Split Coach (1012 | Gate8 616)", split_dirs["coach"], "survivors/survivor_coach", front_loc, front_tgt, 46.0)
    render_3p_rest("11_bundle_back", "11. Bundle All-8 Back (Full Wings)", bundle_dir, "survivors/survivor_teenangst", (0.0, 138.0 * s, 34.0 * s), front_tgt, 46.0)
    render_3p_rest(
        "12_bundle_face",
        "12. Bundle All-8 Face Smile (22 VTA)",
        bundle_dir,
        "survivors/survivor_producer",
        (3.0 * s, -30.0 * s, 55.2 * s),
        (0.0, -0.5 * s, 54.4 * s),
        60.0,
        flex={"smile": 0.65},
    )

    # Row 4 Cols 1-2: 整合包深蹲手枪俯视 (v1.0.5 0穿模裙摆) & 倒地 Idle_Incap_Pistol (ikautoplaylock 0 1)
    anim_lib = rtk.get_anim_lib()
    b_zoey_stem = bundle_dir / "models" / "survivors" / "survivor_teenangst"
    sim_b = rtk.ModRigSim("bundle_zoey", b_zoey_stem.with_suffix(".mdl").read_bytes(), b_zoey_stem.with_suffix(".vvd").read_bytes())
    m_bz = sbq.CompiledModel(b_zoey_stem)

    incap_anm = anim_lib.mdl.anim_descs[int(anim_lib.seqs["Idle_Incap_Pistol"].anim[0])].name
    for tag, title, anm, fr, use_ik, loc, tgt, lens in [
        ("13_bundle_crouch", "13. Bundle Crouch (v1.0.5 Skirt VRD)", "a_TeenAngst_AimMatrix_Pistol_Crouching", 4, True, (14.0 * s, -84.0 * s, 54.0 * s), (0.0, -2.0 * s, 21.0 * s), 42.0),
        ("14_bundle_incap", "14. Bundle Incap (ikautoplaylock 0 1)", incap_anm, 0, False, (58.0 * s, -76.0 * s, 36.0 * s), (0.0, -4.0 * s, 12.0 * s), 46.0),
    ]:
        scene = sbq.reset_scene(560, 560, transparent=False, bg_color=(0.14, 0.16, 0.22), samples=12)
        scene.view_settings.view_transform = "Standard"
        p7r.setup_bright_qa_studio()
        sbq.add_ground_grid(80.0, 0.0)
        res = sim_b.eval_pose_full(anim_lib, anm, frame=fr, use_ik=use_ik, strict_no_align=True)
        pose = {b.name: (Vector(res["local_p"][i]), Quaternion(res["local_q"][i])) for i, b in enumerate(sim_b.bones)}
        m_bz.spawn_to_blender(tag, [bundle_dir], local_pose=pose)
        p7r.soften_anime_preview_shaders()
        sbq.aim_camera(loc, tgt, lens=lens)
        p = out_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        tiles.append((title, str(p)))

    # Row 4 Cols 3-4: 1P 91° FOV 63B (独立分包 Zoey M16 + 整合包 Rochelle 双持，含 4 根腕丝带物理骨展开)
    vpk = cfg.OfficialVpkLoader()
    for tag, title, root_dir, arms_stem, w_rel in [
        ("15_split_zoey_1p_m16", "15. Split Zoey 1P M16 (63B+Ribbon)", split_dirs["zoey"], "weapons/arms/v_arms_zoey", "models/v_models/v_rifle.mdl"),
        ("16_bundle_roch_1p_dual", "16. Bundle Rochelle 1P Dual (91 FOV)", bundle_dir, "weapons/arms/v_arms_producer_new", "models/v_models/v_dual_pistolA.mdl"),
    ]:
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        m1p = sbq.CompiledModel(root_dir / "models" / arms_stem)
        anm = next((a for a in ("idle", "@idle", "a_idle_1") if any(d.name == a for d in mw.mdl.anim_descs)), mw.mdl.anim_descs[0].name)
        w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
        w_ext = p7r.extend_world_with_children(m1p, w_world)
        cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
        lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
        rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
        if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
            cam_p = Vector((0.0, 0.0, 0.0))
        scene = sbq.reset_scene(560, 560, transparent=False, bg_color=(0.14, 0.16, 0.22), samples=12)
        scene.view_settings.view_transform = "Standard"
        p7r.setup_1p_viewmodel_lights(cam_p + Vector((14.0, 0.0, -4.0)))
        m1p.spawn_to_blender(f"{tag}_arm", [root_dir], override_world_mats=w_ext)
        mw.spawn_to_blender(f"{tag}_w", [root_dir], override_world_mats=w_world, vpk_loader=vpk)
        p7r.soften_anime_preview_shaders()
        p7r.aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
        p = out_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        tiles.append((title, str(p)))

    (out_dir / "tiles_manifest.json").write_text(__import__("json").dumps(tiles, indent=2, ensure_ascii=False), encoding="utf-8")
    print("S10_VPK_QA_RENDER_OK")


def stitch_16_grid() -> Path:
    import json
    from PIL import Image, ImageDraw

    out_dir = cfg.QA_DIR / "vpk_qa_renders"
    tiles = json.loads((out_dir / "tiles_manifest.json").read_text(encoding="utf-8"))
    assert len(tiles) == 16
    tw, th, hh = 560, 560, 32
    canvas = Image.new("RGB", (tw * 4, (th + hh) * 4), (16, 20, 32))
    dr = ImageDraw.Draw(canvas)
    for i, (lbl, p) in enumerate(tiles):
        r, c = divmod(i, 4)
        x0, y0 = c * tw, r * (th + hh)
        dr.rectangle([x0, y0, x0 + tw, y0 + hh], fill=(14, 18, 30))
        dr.text((x0 + 10, y0 + 9), lbl, fill=(230, 242, 255))
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + hh))
    final_p = cfg.QA_DIR / "qa_8in1_final_vpk.png"
    canvas.save(final_p)
    print(f"Stitched 16-tile final VPK overview -> {final_p} ({canvas.size[0]}x{canvas.size[1]})")
    return final_p


if __name__ == "__main__":
    if "--blender" in sys.argv:
        run_inside_blender()
    else:
        cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio", "--python", str(Path(__file__).resolve()), "--", "--blender"]
        print("Launching Blender 5.3 S10 16-tile VPK QA render...")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(res.stdout[-1500:])
        if res.returncode != 0 or "S10_VPK_QA_RENDER_OK" not in res.stdout:
            print(res.stderr[-1500:])
            raise RuntimeError(f"Blender S10 render failed (rc={res.returncode})")
        stitch_16_grid()
        print("=== [S10] ALL 16 VPK QA RENDERS & OVERVIEW COMPLETED ===")
