# -*- coding: utf-8 -*-
"""
P7 成品 VPK 解包态 9 宫格视觉终审渲染脚本（直接读取 _pack_tmp/extracted/）。
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah
import p2_render_base_qa as p2r
import p3_render_vrd_qa as p3r
import p5_render_1p_qa as p5r

qrk = qah.get_render_kit()
sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import foot_ik_kit as fik  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import OfficialVpkLoader  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def main() -> None:
    ext_dir = cfg.PROJECT_ROOT / "_pack_tmp" / "extracted"
    out_dir = cfg.QA_DIR / "p7_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [ext_dir]

    mdl_3p_stem = ext_dir / "models" / "survivors" / "survivor_teenangst"
    m3p = qrk.CompiledModel(mdl_3p_stem)
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    eye_z = float(m3p.mdl.header.eye_position[2])

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = fik.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    rig_sim = fik.ModRigSim("vpk_final_3p", mdl_3p_stem.with_suffix(".mdl").read_bytes(), mdl_3p_stem.with_suffix(".vvd").read_bytes())
    b2i = {b.name: i for i, b in enumerate(rig_sim.bones)}

    # [0, 1] 正反 T-Pose
    scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("p7_rest", roots)
    cam = qrk.aim_camera((0.0, pel_y - 128.0, 35.0), (0.0, pel_y, 34.0), lens=42.0)
    scene.render.filepath = str(out_dir / "00_vpk_front.png")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam, do_unlink=True)
    qrk.aim_camera((-28.0, pel_y + 124.0, 36.0), (0.0, pel_y + 8.0, 34.0), lens=42.0)
    scene.render.filepath = str(out_dir / "01_vpk_back.png")
    bpy.ops.render.render(write_still=True)

    # [2] Face VTA
    scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
    scene.view_settings.view_transform = "Standard"
    m3p.spawn_to_blender("p7_vta", roots, flex_weights={"mouth_open": 0.95, "upper_left_lowerer": 1.0})
    qrk.aim_camera((0.0, pel_y - 24.0, eye_z + 0.4), (0.0, pel_y - 1.5, eye_z - 0.3), lens=64.0)
    scene.render.filepath = str(out_dir / "02_vpk_face_open.png")
    bpy.ops.render.render(write_still=True)

    # [3] Calm_Pan
    pose_pan, res_pan = p2r.eval_pose_dict(rig_sim, anim_lib, "@Idle_Calm_Frying_Pan", 0)
    scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("p7_pan", roots, local_pose=pose_pan)
    qrk.aim_camera((0.0, pel_y - 122.0, 33.0), (0.0, pel_y, 32.0), lens=42.0)
    scene.render.filepath = str(out_dir / "03_vpk_calm_pan.png")
    bpy.ops.render.render(write_still=True)

    # [4] Rifle_Crouching 红腿 44"
    pose_cr, _ = p2r.eval_pose_dict(rig_sim, anim_lib, "a_TeenAngst_AimMatrix_Rifle_Crouching", 4)
    scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(28.0)
    qrk.add_ground_grid(80.0, 0.0)
    objs = m3p.spawn_to_blender("p7_cr", roots, local_pose=pose_cr)
    p3r.paint_red_legs(objs)
    qrk.aim_camera((20.0, pel_y - 44.0, 44.0), (0.0, pel_y - 2.0, 22.0), lens=48.0)
    scene.render.filepath = str(out_dir / "04_vpk_crouch_red.png")
    bpy.ops.render.render(write_still=True)

    # [5, 6] L_weapon_bone (w_bat) & 腰背挂身道具
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td)
        pose_bat, res_bat = p2r.eval_pose_dict(rig_sim, anim_lib, "@idle_standing_bat", 0)
        scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_ground_grid(80.0, 0.0)
        m3p.spawn_to_blender("p7_bat", roots, local_pose=pose_bat)
        p2r.spawn_bonemerged_weapon(vpk, tmp_p, "models/weapons/melee/w_bat.mdl", "w_bat", res_bat, b2i, (0.72, 0.56, 0.34, 1.0))
        p_lh = Vector(res_bat["world"][b2i["ValveBiped.Bip01_L_Hand"]][:3, 3])
        qrk.aim_camera((p_lh.x + 28.0, p_lh.y - 36.0, p_lh.z + 10.0), (p_lh.x - 2.0, p_lh.y, p_lh.z + 4.0), lens=48.0)
        scene.render.filepath = str(out_dir / "05_vpk_bat_grip.png")
        bpy.ops.render.render(write_still=True)

        scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_ground_grid(80.0, 0.0)
        m3p.spawn_to_blender("p7_att", roots, local_pose=pose_pan)
        att_map = {att.name: att for att in m3p.mdl.attachments}

        def att_world_mat(name: str) -> Matrix:
            att = att_map[name]
            M_bone = Matrix([list(r) for r in res_pan["world"][int(att.parent_bone)]])
            lm = np.asarray(att.local_mat, dtype=np.float64).ravel()
            arr4 = np.eye(4, dtype=np.float64)
            if len(lm) == 12: arr4[:3, :4] = lm.reshape(3, 4)
            elif len(lm) == 16: arr4[:, :] = lm.reshape(4, 4)
            return M_bone @ Matrix([list(r) for r in arr4])

        for aname, mrel, rgba in (
            ("medkit",  "models/w_models/weapons/w_eq_medkit.mdl",    (0.85, 0.15, 0.15, 1.0)),
            ("pills",   "models/w_models/weapons/w_eq_painpills.mdl", (0.95, 0.72, 0.15, 1.0)),
            ("molotov", "models/w_models/weapons/w_eq_molotov.mdl",   (0.20, 0.85, 0.35, 1.0)),
            ("grenade", "models/w_models/weapons/w_eq_pipebomb.mdl",  (0.25, 0.65, 0.95, 1.0)),
            ("pistol",  "models/w_models/weapons/w_pistol_a.mdl",     (0.82, 0.35, 0.88, 1.0)),
        ):
            if aname in att_map:
                p2r.spawn_official_prop_at_matrix(vpk, tmp_p, mrel, aname, att_world_mat(aname), rgba)
        qrk.aim_camera((58.0, pel_y + 72.0, 42.0), (0.0, pel_y + 4.0, 39.0), lens=44.0)
        scene.render.filepath = str(out_dir / "06_vpk_attachments.png")
        bpy.ops.render.render(write_still=True)

    # [7, 8] 1P 解包态 Hand Tester 真动作 a_fingers@826 (91° FOV) + 91° FOV M16
    m1p = qrk.CompiledModel(ext_dir / "models" / "weapons" / "arms" / "v_arms_zoey")
    vp_ht = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "469986973.vpk"
    if vp_ht.is_file():
        from config_8in1 import read_vpk_index, read_vpk_payload
        import p5_preview_render as ppr
        raw_ht, idx_ht = read_vpk_index(vp_ht)
        rm_ht = read_vpk_payload(vp_ht, raw_ht, idx_ht["models/weapons/melee/v_hand_inspect.mdl"])
        rv_ht = read_vpk_payload(vp_ht, raw_ht, idx_ht["models/weapons/melee/v_hand_inspect.vvd"])
        rx_ht = read_vpk_payload(vp_ht, raw_ht, idx_ht["models/weapons/melee/v_hand_inspect.dx90.vtx"])
        m_ht = qrk.CompiledModel.from_bytes(rm_ht, rv_ht, rx_ht)
        w_ht = ppr.eval_hand_tester_world(m_ht.mdl, rm_ht, "a_fingers", 826)
        scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_studio_fill(22.0)
        m1p.spawn_to_blender("p7_1p_open", roots, override_world_mats=w_ht)
        p5r.aim_camera_fov((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), fov_deg=91.0)
        scene.render.filepath = str(out_dir / "07_vpk_1p_open.png")
        bpy.ops.render.render(write_still=True)
        del m_ht
    else:
        _, _, _, off_meta = rpk.load_official_59_arms_zup()
        mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"])); mdl_off.read()
        w_open = p5r.build_hand_tester_pose(mdl_off, "open_spread")
        lh = w_open["ValveBiped.Bip01_L_Hand"].translation
        lf21 = w_open["ValveBiped.Bip01_L_Finger21"].translation
        mid_l = 0.50 * lh + 0.50 * lf21
        scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("p7_1p_open", roots, override_world_mats=w_open)
        qrk.aim_camera((mid_l.x - 10.0, mid_l.y - 16.0, mid_l.z - 5.5), (mid_l.x, mid_l.y, mid_l.z - 0.5), lens=36.0)
        scene.render.filepath = str(out_dir / "07_vpk_1p_open.png")
        bpy.ops.render.render(write_still=True)

    _, rm = vpk.read("models/v_models/v_rifle.mdl")
    _, rv = vpk.read("models/v_models/v_rifle.vvd")
    _, rx = vpk.read("models/v_models/v_rifle.dx90.vtx")
    mw = qrk.CompiledModel.from_bytes(rm, rv, rx)
    anm = next(d.name for d in mw.mdl.anim_descs if d.name in ("idle", "@idle", "a_idle_1") and not (int(d.flags) & 0x0004))
    w_world = qrk.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
    cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
    if abs(cam_p.z - 0.5 * (w_world["ValveBiped.Bip01_L_Hand"].translation.z + w_world["ValveBiped.Bip01_R_Hand"].translation.z)) > 25.0:
        cam_p = Vector((0.0, 0.0, 0.0))
    scene = qrk.reset_scene(640, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("p7_1p_rifle", roots, override_world_mats=w_world)
    mw.spawn_to_blender("p7_w_rifle", roots, override_world_mats=w_world, vpk_loader=vpk)
    p5r.aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
    scene.render.filepath = str(out_dir / "08_vpk_1p_rifle.png")
    bpy.ops.render.render(write_still=True)

    print("[P7 Render] DONE 9 final VPK panels.")


if __name__ == "__main__":
    main()
