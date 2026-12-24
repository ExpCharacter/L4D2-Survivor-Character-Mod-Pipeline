# -*- coding: utf-8 -*-
"""
P5 Blender 5.3.1 1P 手模 9 宫格视觉与 91° FOV 零近屏遮挡验收渲染脚本 — 米蕾朵（Miredo）
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

qrk = qah.get_render_kit()

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import OfficialVpkLoader, read_vpk_index, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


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
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def build_hand_tester_pose(mdl_off, mode: str) -> dict[str, Matrix]:
    w_mats = {}
    for b in mdl_off.bones:
        rx, ry, rz = float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2])
        if mode == "open_spread":
            if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                if b.name.endswith("1") or b.name.endswith("2"):
                    rz = 0.0
                else:
                    rz = rz * 0.20
            elif "_Finger01" in b.name:
                rz = 0.0; ry = 0.0
            elif "_Finger02" in b.name:
                rz = 0.0
        elif mode == "fist_flex":
            if b.name.endswith("_Hand"):
                rz += math.radians(-45.0)
            elif "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                rz += math.radians(-34.0 if b.name.endswith("1") else (-30.0 if b.name.endswith("2") else -26.0))
            elif "_Finger01" in b.name:
                rz += math.radians(-22.0)
            elif "_Finger02" in b.name:
                rz += math.radians(-24.0)
        q_b = qrk.smd_euler_to_quat(rx, ry, rz)
        M_f = q_b.to_matrix().to_4x4()
        M_f.translation = Vector(b.position)
        if b.parent_bone_index >= 0:
            M_f = w_mats[mdl_off.bones[b.parent_bone_index].name] @ M_f
        w_mats[b.name] = M_f
    return w_mats


def count_near_screen_occluders(m1p, w_world: dict[str, Matrix], cam_p: Vector) -> int:
    rest_w = m1p.compute_world_mats(m1p.rest_local)
    bone_deltas = {}
    for i, b in enumerate(m1p.mdl.bones):
        bone_deltas[i] = (w_world[b.name] @ rest_w[b.name].inverted()) if b.name in w_world else Matrix.Identity(4)

    occ = 0
    tan_h = math.tan(math.radians(45.5))
    tan_v = tan_h * (480.0 / 720.0)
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


def main() -> None:
    out_dir = cfg.QA_DIR / "p5_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    m1p = qrk.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey")
    roots = [cfg.GAME_REMAKE_DIR]
    vpk = OfficialVpkLoader()

    _, _, _, off_meta = rpk.load_official_59_arms_zup()
    mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"]))
    mdl_off.read()

    # 1~3. 优先使用真实工坊 Hand Tester (workshop/469986973.vpk -> v_hand_inspect.mdl) 实机动作帧
    vp_ht = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "469986973.vpk"
    if vp_ht.is_file():
        import p5_preview_render as ppr
        raw_ht, idx_ht = read_vpk_index(vp_ht)
        rm_ht = read_vpk_payload(vp_ht, raw_ht, idx_ht["models/weapons/melee/v_hand_inspect.mdl"])
        rv_ht = read_vpk_payload(vp_ht, raw_ht, idx_ht["models/weapons/melee/v_hand_inspect.vvd"])
        rx_ht = read_vpk_payload(vp_ht, raw_ht, idx_ht["models/weapons/melee/v_hand_inspect.dx90.vtx"])
        m_ht = qrk.CompiledModel.from_bytes(rm_ht, rv_ht, rx_ht)
        for fn_out, anm_ht, fr_ht in (
            ("1p_01_open_palm.png", "a_fingers", 826),
            ("1p_02_open_both.png", "a_fingers", 700),
            ("1p_03_fist_flex.png", "a_armsout", 690),
        ):
            w_ht = ppr.eval_hand_tester_world(m_ht.mdl, rm_ht, anm_ht, fr_ht)
            scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
            scene.view_settings.view_transform = "Standard"
            qrk.add_studio_fill(22.0)
            m1p.spawn_to_blender(f"ht_{fn_out}", roots, override_world_mats=w_ht)
            aim_camera_fov((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), fov_deg=91.0)
            scene.render.filepath = str(out_dir / fn_out)
            bpy.ops.render.render(write_still=True)
        del m_ht
    else:
        w_open = build_hand_tester_pose(mdl_off, "open_spread")
        w_flex = build_hand_tester_pose(mdl_off, "fist_flex")
        lh = w_open["ValveBiped.Bip01_L_Hand"].translation
        lf21 = w_open["ValveBiped.Bip01_L_Finger21"].translation
        mid_l = 0.50 * lh + 0.50 * lf21
        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("ht_open_palm", roots, override_world_mats=w_open)
        qrk.aim_camera((mid_l.x - 10.0, mid_l.y - 16.0, mid_l.z - 5.5), (mid_l.x, mid_l.y, mid_l.z - 0.5), lens=38.0)
        scene.render.filepath = str(out_dir / "1p_01_open_palm.png")
        bpy.ops.render.render(write_still=True)

        rh = w_open["ValveBiped.Bip01_R_Hand"].translation
        mid_both = 0.5 * (lh + rh)
        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("ht_open_both", roots, override_world_mats=w_open)
        qrk.aim_camera((0.0, mid_both.y - 36.0, mid_both.z - 2.0), (0.0, mid_both.y, mid_both.z - 2.5), lens=28.0)
        scene.render.filepath = str(out_dir / "1p_02_open_both.png")
        bpy.ops.render.render(write_still=True)

        lh_f = w_flex["ValveBiped.Bip01_L_Hand"].translation
        lfa_f = w_flex["ValveBiped.Bip01_L_Forearm"].translation
        mid_f = 0.72 * lh_f + 0.28 * lfa_f
        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("ht_fist_flex", roots, override_world_mats=w_flex)
        qrk.aim_camera((mid_f.x - 12.0, mid_f.y - 15.0, mid_f.z - 3.0), (mid_f.x, mid_f.y, mid_f.z - 0.5), lens=38.0)
        scene.render.filepath = str(out_dir / "1p_03_fist_flex.png")
        bpy.ops.render.render(write_still=True)

    # 4~8. 五把官方武器 @ 91° FOV
    weaps = [
        ("1p_04_fov91_pan",     "models/weapons/melee/v_frying_pan.mdl",  ("a_idle", "a_idle_01", "idle", "@idle", "@idle2")),
        ("1p_05_fov91_shotgun", "models/v_models/v_shotgun_chrome.mdl",   ("idle", "@idle", "a_idle_1")),
        ("1p_06_fov91_rifle",   "models/v_models/v_rifle.mdl",            ("idle", "@idle", "a_idle_1")),
        ("1p_07_fov91_dual",    "models/v_models/v_dual_pistolA.mdl",     ("a_idle_1", "idle", "@idle")),
        ("1p_08_fov91_katana",  "models/weapons/melee/v_katana.mdl",      ("a_idle", "a_idle_01", "idle", "@idle")),
    ]
    occ_audit = {}
    for tag, w_rel, prefs in weaps:
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = qrk.CompiledModel.from_bytes(rm, rv, rx)
        valid_anms = [d.name for d in mw.mdl.anim_descs if not (int(d.flags) & 0x0004)]
        anm = next((a for a in prefs if a in valid_anms), valid_anms[0])
        w_world = qrk.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)

        cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
        lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
        rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
        if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
            cam_p = Vector((0.0, 0.0, 0.0))
        tgt_p = cam_p + Vector((20.0, 0.0, 0.0))
        occ_audit[tag] = count_near_screen_occluders(m1p, w_world, cam_p)

        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender(f"arm_{tag}", roots, override_world_mats=w_world)
        mw.spawn_to_blender(f"w_{tag}", roots, override_world_mats=w_world, vpk_loader=vpk)
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=91.0)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 9. 真实第三方工坊冻结锁骨 M60（如本机存在）
    ws_m60 = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "2867375022.vpk"
    if ws_m60.is_file():
        raw_v, idx_v = read_vpk_index(ws_m60)

        class _MultiVpkLoader:
            def read(self, rel_path: str):
                key = rel_path.replace("\\", "/").lstrip("/").lower()
                if key in idx_v:
                    return key, read_vpk_payload(ws_m60, raw_v, idx_v[key])
                return vpk.read(rel_path)

        rm = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.mdl"])
        rv = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.vvd"])
        rx = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.dx90.vtx"])
        mw = qrk.CompiledModel.from_bytes(rm, rv, rx)
        anm = next((d.name for d in mw.mdl.anim_descs if "idle" in d.name.lower() and not (int(d.flags) & 0x0004)), mw.mdl.anim_descs[0].name)
        w_world = qrk.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
        cam_p = Vector((0.0, 0.0, 0.0))
        tgt_p = Vector((20.0, 0.0, 0.0))
        occ_audit["frozen_clavicle_m60"] = count_near_screen_occluders(m1p, w_world, cam_p)
        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("arm_m60", roots, override_world_mats=w_world)
        mw.spawn_to_blender("w_m60", roots, override_world_mats=w_world, vpk_loader=_MultiVpkLoader())
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=91.0)
        scene.render.filepath = str(out_dir / "1p_09_frozen_m60.png")
        bpy.ops.render.render(write_still=True)

    print(f"  [1P Near-Screen Occluder Audit]: {occ_audit}")
    (cfg.QA_DIR / "p5_1p_occluder_audit.json").write_text(json.dumps(occ_audit, indent=2), encoding="utf-8")
    assert all(v == 0 for v in occ_audit.values()), f"Near-screen occluders detected: {occ_audit}"

    del mdl_off, m1p
    print("ALL P5 1P VERIFY RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
