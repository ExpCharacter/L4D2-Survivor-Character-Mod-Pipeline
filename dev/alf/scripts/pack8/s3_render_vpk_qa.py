# -*- coding: utf-8 -*-
"""
Pack8 Step 3 (s3_render_vpk_qa.py) — 《白银之城》阿芙（Alf）1.0.0 成品 VPK 解包 16 宫格终审渲染：
严格直接从最终发布目录 build/阿芙/1.0.0/ 的全部 9 个成品 VPK 解包真实二进制载荷，
在 Blender 5.x 渲染 16 宫格终审验收图 qa/pack8/qa_8in1_final_vpk.png（并硬断言 1P 91° FOV 0 遮屏）：
- Row 1: 独立分包 Zoey / Zoey _light / Francis / Francis _light
- Row 2: 独立分包 Rochelle / Ellis / Bill / Louis
- Row 3: 独立分包 Nick / Coach / 整合包背面（大露背细绑带 + S型猫尾流光管芯 + 玻璃罩）/ 整合包面部微笑特写 (22 VTA + 4层眼片)
- Row 4: 整合包平静站姿 (Idle_Calm_Frying_Pan) / 整合包蹲走 (CrouchWalk_RifleN 护裙VRD+足IK) /
         独立分包 Zoey 1P 91° FOV 单手手枪 / 整合包 Rochelle 1P 91° FOV M16
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

PACK8_DIR = Path(__file__).resolve().parent
_p8_spec = importlib.util.spec_from_file_location("pack8_config", PACK8_DIR / "config.py")
assert _p8_spec and _p8_spec.loader
cfg = importlib.util.module_from_spec(_p8_spec)
sys.modules["pack8_config"] = cfg
_p8_spec.loader.exec_module(cfg)  # noqa: E402


def run_inside_blender() -> None:
    import bpy
    from mathutils import Matrix, Quaternion, Vector

    import qa_helper as qah
    import remilia_foot_ik_kit as rtk

    sbq = qah.patch_sbq()

    def add_studio_lights(center_z: float = 34.0, back_boost: bool = False):
        key_d = bpy.data.lights.new("QAKey", type="AREA")
        key_d.energy = 16000.0
        key_d.size = 60.0
        key_d.color = (1.0, 0.99, 0.97)
        key_o = bpy.data.objects.new("QAKey", key_d)
        key_o.location = Vector((-42.0, -90.0, center_z + 36.0))
        key_o.rotation_euler = (Vector((0.0, 0.0, center_z)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(key_o)

        rim_d = bpy.data.lights.new("QARim", type="AREA")
        rim_d.energy = 24000.0 if back_boost else 12000.0
        rim_d.size = 55.0
        rim_d.color = (0.94, 0.96, 1.0)
        rim_o = bpy.data.objects.new("QARim", rim_d)
        rim_o.location = Vector((45.0, 95.0, center_z + 30.0))
        rim_o.rotation_euler = (Vector((0.0, 0.0, center_z)) - rim_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(rim_o)

    def aim_camera_fov(loc, target, fov_deg: float = 91.0):
        cam_data = bpy.data.cameras.new("CamFOV")
        cam_data.type = "PERSP"
        cam_data.lens_unit = "FOV"
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.angle = math.radians(fov_deg)
        cam_data.clip_start = 0.1
        cam_data.clip_end = 1000.0
        cam = bpy.data.objects.new("CamFOV", cam_data)
        cam.location = Vector(loc)
        cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(cam)
        bpy.context.scene.camera = cam
        return cam

    def resolve_1p_world_mats(m1p, w_world: dict[str, Matrix]) -> dict[str, Matrix]:
        w_cur: dict[str, Matrix] = {}
        for b in m1p.mdl.bones:
            if b.name in w_world:
                w_cur[b.name] = w_world[b.name].copy()
            else:
                pos, q = m1p.rest_local[b.name]
                m_loc = q.to_matrix().to_4x4()
                m_loc.translation = pos
                if b.parent_bone_index >= 0:
                    w_cur[b.name] = w_cur[m1p.mdl.bones[b.parent_bone_index].name] @ m_loc
                else:
                    w_cur[b.name] = m_loc
        return w_cur

    def count_near_screen_occluders(m1p, w_world: dict[str, Matrix], cam_p: Vector) -> int:
        rest_w = m1p.compute_world_mats(m1p.rest_local)
        w_cur = resolve_1p_world_mats(m1p, w_world)
        bone_deltas = {i: (w_cur[b.name] @ rest_w[b.name].inverted()) for i, b in enumerate(m1p.mdl.bones)}
        occ = 0
        tan_h = math.tan(math.radians(45.5))
        tan_v = tan_h
        vd = m1p.vvd.lod_data[0]
        for vi in range(len(vd["vertex"])):
            v0 = Vector(vd["vertex"][vi])
            p_out = Vector((0.0, 0.0, 0.0))
            for k in range(3):
                w = float(vd["weight"][vi, k])
                if w > 1e-6:
                    p_out += w * (bone_deltas[int(vd["bone_id"][vi, k])] @ v0)
            rel = p_out - cam_p
            if 0.1 < rel.x < 4.5:
                if abs(rel.y) < rel.x * tan_h * 0.80 and abs(rel.z) < rel.x * tan_v * 0.85:
                    occ += 1
        return occ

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

    ext_root = cfg.BUILD_8IN1_DIR / "_vpk_qa_extract"
    out_dir = cfg.QA_PACK8_DIR / "vpk_qa_8in1_renders"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rel_bundle = cfg.RELEASE_DIR / "整合包" / cfg.BUNDLE_VPK_NAME
    assert rel_bundle.is_file(), f"Missing release bundle VPK: {rel_bundle}"
    bundle_dir = ext_root / "bundle"
    extract_vpk_to(rel_bundle, bundle_dir)

    split_dirs: dict[str, Path] = {}
    for spec in cfg.SURVIVORS:
        vp = cfg.RELEASE_DIR / "独立分包" / cfg.split_vpk_name(spec.key)
        assert vp.is_file(), f"Missing release split VPK: {vp}"
        sd = ext_root / f"split_{spec.key}"
        extract_vpk_to(vp, sd)
        split_dirs[spec.key] = sd

    sc = float(cfg.MODEL_SCALE_3P)
    tiles: list[tuple[str, str]] = []

    def render_3p_rest(
        tag: str,
        title: str,
        root_dir: Path,
        mdl_stem_rel: str,
        loc,
        tgt,
        lens: float,
        flex=None,
        back_boost: bool = False,
        center_z: float = 34.0,
    ):
        m = sbq.CompiledModel(root_dir / "models" / mdl_stem_rel)
        scene = sbq.reset_scene(560, 560, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=12)
        scene.view_settings.view_transform = "Standard"
        add_studio_lights(center_z=center_z, back_boost=back_boost)
        sbq.add_ground_grid(80.0, 0.0)
        m.spawn_to_blender(tag, [root_dir], flex_weights=flex)
        sbq.aim_camera(loc, tgt, lens=lens)
        p = out_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        tiles.append((title, str(p)))

    front_loc = (0.0, -118.0 * sc, 32.0 * sc)
    front_tgt = (0.0, -1.0, 29.5 * sc)

    # Row 1: Zoey + Zoey _light + Francis + Francis _light
    render_3p_rest("01_zoey", "1. Split Zoey (949 | Gate8 616)", split_dirs["zoey"], "survivors/survivor_teenangst", front_loc, front_tgt, 50.0)
    render_3p_rest("02_zoey_light", "2. Split Zoey _light (11 seqs)", split_dirs["zoey"], "survivors/survivor_teenangst_light", (-30.0 * sc, -114.0 * sc, 32.0 * sc), front_tgt, 50.0)
    render_3p_rest("03_francis", "3. Split Francis (1167 | rag@13)", split_dirs["francis"], "survivors/survivor_biker", front_loc, front_tgt, 50.0)
    render_3p_rest("04_francis_light", "4. Split Francis _light (11 seqs)", split_dirs["francis"], "survivors/survivor_biker_light", (30.0 * sc, -114.0 * sc, 32.0 * sc), front_tgt, 50.0)

    # Row 2: Rochelle + Ellis + Bill + Louis
    render_3p_rest("05_rochelle", "5. Split Rochelle (939 | Gate8 616)", split_dirs["rochelle"], "survivors/survivor_producer", front_loc, front_tgt, 50.0)
    render_3p_rest("06_ellis", "6. Split Ellis (1073 | Gate8 616)", split_dirs["ellis"], "survivors/survivor_mechanic", front_loc, front_tgt, 50.0)
    render_3p_rest("07_bill", "7. Split Bill (1090 | Gate8 616)", split_dirs["bill"], "survivors/survivor_namvet", front_loc, front_tgt, 50.0)
    render_3p_rest("08_louis", "8. Split Louis (1164 | rag@10)", split_dirs["louis"], "survivors/survivor_manager", front_loc, front_tgt, 50.0)

    # Row 3: Nick + Coach + Bundle Back (露背+S型暖橙红猫尾流光+玻璃罩) + Bundle Face Smile (22 VTA + 4层眼片)
    render_3p_rest("09_nick", "9. Split Nick (1077 | Gate8 616)", split_dirs["nick"], "survivors/survivor_gambler", front_loc, front_tgt, 50.0)
    render_3p_rest("10_coach", "10. Split Coach (1012 | Gate8 616)", split_dirs["coach"], "survivors/survivor_coach", front_loc, front_tgt, 50.0)
    render_3p_rest(
        "11_bundle_back",
        "11. Bundle Back (Open-Back + Glow Tail)",
        bundle_dir,
        "survivors/survivor_teenangst",
        (-28.0 * sc, 108.0 * sc, 32.0 * sc),
        (0.0, 2.0, 29.5 * sc),
        50.0,
        back_boost=True,
    )

    m_face_probe = sbq.CompiledModel(bundle_dir / "models" / "survivors" / "survivor_producer")
    pel_y = float(m_face_probe.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    eye_z = float(m_face_probe.mdl.header.eye_position[2])
    del m_face_probe
    render_3p_rest(
        "12_bundle_face",
        "12. Bundle Face Smile (22 VTA + 4L Eye)",
        bundle_dir,
        "survivors/survivor_producer",
        (2.5 * sc, pel_y - 26.0 * sc, eye_z + 0.3 * sc),
        (0.0, pel_y - 1.5 * sc, eye_z - 0.3 * sc),
        64.0,
        flex={"smile": 0.72, "brow_up_l": 0.15, "brow_up_r": 0.15},
        center_z=eye_z,
    )

    # Row 4 Cols 1-2: 整合包平静站姿 & 步枪蹲走 (1:1 ModRigSim: proportions + Remilia Foot IK + 5链护裙 VRD)
    anim_lib = rtk.get_anim_lib()
    b_zoey_stem = bundle_dir / "models" / "survivors" / "survivor_teenangst"
    sim_b = rtk.ModRigSim("bundle_zoey", b_zoey_stem.with_suffix(".mdl").read_bytes(), b_zoey_stem.with_suffix(".vvd").read_bytes())
    m_bz = sbq.CompiledModel(b_zoey_stem)

    for tag, title, anm, fr, loc, tgt, lens in [
        ("13_bundle_calm_stand", "13. Bundle Calm_Pan (16.5deg & FootIK)", "@Idle_Calm_Frying_Pan", 0, (0.0, -118.0 * sc, 32.0 * sc), (0.0, -1.0, 29.0 * sc), 50.0),
        ("14_bundle_crouchwalk", "14. Bundle CrouchWalk (5-Chain SkirtVRD)", "a_CrouchWalk_RifleN", 12, (26.0 * sc, -72.0 * sc, 32.0 * sc), (0.0, -1.5, 22.0 * sc), 52.0),
    ]:
        scene = sbq.reset_scene(560, 560, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=12)
        scene.view_settings.view_transform = "Standard"
        add_studio_lights(center_z=30.0)
        sbq.add_ground_grid(80.0, 0.0)
        res = sim_b.eval_pose_full(anim_lib, anm, frame=fr, use_ik=True, strict_no_align=True)
        pose = {b.name: (Vector(res["local_p"][i]), Quaternion(res["local_q"][i])) for i, b in enumerate(sim_b.bones)}
        m_bz.spawn_to_blender(tag, [bundle_dir], local_pose=pose)
        sbq.aim_camera(loc, tgt, lens=lens)
        p = out_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        tiles.append((title, str(p)))

    # Row 4 Cols 3-4: 1P 91° FOV（独立分包 Zoey 单手手枪 + 整合包 Rochelle M16）
    vpk = cfg.OfficialVpkLoader()
    occ_rep = {}
    for tag, title_tpl, root_dir, arms_stem, w_rel in [
        ("15_split_zoey_1p_pistol", "15. Split Zoey 1P Pistol (occ={occ})", split_dirs["zoey"], "weapons/arms/v_arms_zoey", "models/v_models/v_pistolA.mdl"),
        ("16_bundle_roch_1p_m16", "16. Bundle Rochelle 1P M16 (occ={occ})", bundle_dir, "weapons/arms/v_arms_producer_new", "models/v_models/v_rifle.mdl"),
    ]:
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        m1p = sbq.CompiledModel(root_dir / "models" / arms_stem)
        anm = next((a for a in ("idle", "@idle", "a_idle_1") if any(d.name == a for d in mw.mdl.anim_descs)), mw.mdl.anim_descs[0].name)
        w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
        cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
        lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
        rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
        if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
            cam_p = Vector((0.0, 0.0, 0.0))
        full_1p_world = resolve_1p_world_mats(m1p, w_world)
        occ = count_near_screen_occluders(m1p, w_world, cam_p)
        occ_rep[tag] = occ
        assert occ == 0, f"1P near-screen occluders detected on {tag}: {occ}"
        scene = sbq.reset_scene(560, 560, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=12)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender(f"{tag}_arm", [root_dir], override_world_mats=full_1p_world)
        mw.spawn_to_blender(f"{tag}_w", [root_dir], override_world_mats=w_world, vpk_loader=vpk)
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
        p = out_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        tiles.append((title_tpl.format(occ=occ), str(p)))

    # 额外专项终审：从已发布的阿芙_Bill 分包 (alf_bill) 与全 8 人整合包 (alf_all) 解包比尔牺牲尸体渲染 4 宫格！
    def add_dp_lights(center=Vector((18.0, 0.0, 15.0))):
        for nm, loc, energy, sz in [
            ("DPKey", Vector((85.0, -55.0, 68.0)), 18000.0, 55.0),
            ("DPFill", Vector((55.0, 75.0, 48.0)), 11000.0, 55.0),
            ("DPRim", Vector((-45.0, 0.0, 52.0)), 10000.0, 50.0),
        ]:
            ld = bpy.data.lights.new(nm, type="AREA")
            ld.energy = energy
            ld.size = sz
            lo = bpy.data.objects.new(nm, ld)
            lo.location = loc
            lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)

    def add_dp_wall():
        bpy.ops.mesh.primitive_plane_add(size=70.0, location=(0.0, 0.0, 20.0), rotation=(0.0, 1.5707963, 0.0))
        wall = bpy.context.active_object
        m = bpy.data.materials.new("DPWallMat")
        m.surface_render_method = "BLENDED"
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.95, 0.55, 0.15, 1.0)
        bsdf.inputs["Emission Color"].default_value = (0.95, 0.55, 0.15, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.25
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = 0.28
        nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        wall.data.materials.append(m)

    dp_tiles: list[tuple[str, str]] = []
    dp_shots = [
        ("dp_01_split_front", "1. Split Bill VPK: Front (+X) [alf_bill]", split_dirs["bill"], (96.0, 0.0, 28.0), (18.0, 0.0, 14.0), 50.0, False),
        ("dp_02_split_hands", "2. Split Bill VPK: Hands Macro [alf_bill]", split_dirs["bill"], (29.0, -16.0, 21.0), (20.5, -5.0, 10.5), 65.0, False),
        ("dp_03_bundle_side", "3. Bundle All-8 VPK: Right + Wall [alf_all]", bundle_dir, (22.0, -90.0, 22.0), (18.0, 0.0, 14.0), 48.0, True),
        ("dp_04_bundle_face", "4. Bundle All-8 VPK: Sleep Smile [alf_all]",  bundle_dir, (38.0, -8.0, 22.0), (10.0, -1.0, 20.5), 64.0, False),
    ]
    for tag, title, root_dir, loc, tgt, lens, show_wall in dp_shots:
        m_dp = sbq.CompiledModel(root_dir / "models" / cfg.DEATHPOSE_MDL_REL[:-4])
        scene = sbq.reset_scene(560, 560, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=12)
        scene.view_settings.view_transform = "Standard"
        add_dp_lights(Vector(tgt))
        sbq.add_ground_grid(80.0, 0.0)
        if show_wall:
            add_dp_wall()
        m_dp.spawn_to_blender(tag, [root_dir])
        sbq.aim_camera(loc, tgt, lens=lens)
        p = out_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        dp_tiles.append((title, str(p)))

    (out_dir / "tiles_manifest.json").write_text(json.dumps(tiles, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "dp_tiles_manifest.json").write_text(json.dumps(dp_tiles, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "vpk_1p_occ.json").write_text(json.dumps(occ_rep, indent=2), encoding="utf-8")
    shutil.rmtree(ext_root, ignore_errors=True)
    print(f"  [Pack8 VPK 1P Occluders]: {occ_rep}")
    print("PACK8_VPK_QA_RENDER_OK")


def stitch_16_grid() -> Path:
    from PIL import Image, ImageDraw

    out_dir = cfg.QA_PACK8_DIR / "vpk_qa_8in1_renders"
    tiles = json.loads((out_dir / "tiles_manifest.json").read_text(encoding="utf-8"))
    assert len(tiles) == 16
    tw, th, hh = 560, 560, 32
    canvas = Image.new("RGB", (tw * 4, (th + hh) * 4), (16, 20, 30))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, img_p) in enumerate(tiles):
        r, c = divmod(idx, 4)
        x0, y0 = c * tw, r * (th + hh)
        draw.rectangle([x0, y0, x0 + tw, y0 + hh], fill=(12, 14, 22))
        draw.text((x0 + 10, y0 + 8), title, fill=(240, 236, 255))
        im = Image.open(img_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + hh))
    out_p = cfg.QA_PACK8_DIR / "qa_8in1_final_vpk.png"
    canvas.save(out_p)
    print(f"Saved 16-panel 8in1 VPK QA mosaic -> {out_p}")

    dp_tiles = json.loads((out_dir / "dp_tiles_manifest.json").read_text(encoding="utf-8"))
    assert len(dp_tiles) == 4
    dp_canvas = Image.new("RGB", (tw * 2, (th + hh) * 2), (16, 20, 30))
    dp_draw = ImageDraw.Draw(dp_canvas)
    for idx, (title, img_p) in enumerate(dp_tiles):
        r, c = divmod(idx, 2)
        x0, y0 = c * tw, r * (th + hh)
        dp_draw.rectangle([x0, y0, x0 + tw, y0 + hh], fill=(12, 14, 22))
        dp_draw.text((x0 + 10, y0 + 8), title, fill=(240, 236, 255))
        im = Image.open(img_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        dp_canvas.paste(im, (x0, y0 + hh))
    dp_out = cfg.QA_PACK8_DIR / f"qa_{cfg.RELEASE_VERSION.replace('.', '_')}_deathpose_vpk.png"
    dp_canvas.save(dp_out)
    print(f"Saved 4-panel Bill deathpose VPK QA mosaic -> {dp_out}")
    return out_p


if __name__ == "__main__":
    if "--blender" in sys.argv:
        run_inside_blender()
    else:
        cmd = [
            str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio",
            "--python-exit-code", "1",
            "--python", str(Path(__file__).resolve()), "--", "--blender",
        ]
        print(f"Launching Blender 5.x Pack8 16-Panel VPK QA Render: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0 or "PACK8_VPK_QA_RENDER_OK" not in res.stdout:
            print(res.stdout[-2500:])
            print(res.stderr[-2500:])
            raise RuntimeError(f"Blender Pack8 QA render failed (rc={res.returncode})")
        print(res.stdout[-1500:])
        stitch_16_grid()
        print("=== PACK8 16-PANEL VPK QA COMPLETED ===")
