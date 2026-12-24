# -*- coding: utf-8 -*-
"""
P7 成品 VPK 解包载荷 Blender 5.x 16 宫格终审渲染：
严格直接从成品 VPK 解包目录 _vpk_verify_extracted/ 读取全部二进制 (.mdl/.vvd/.dx90.vtx/.vmt/.vtf)！
所有 3P 动画严格调用 remilia_foot_ik_kit.ModRigSim.eval_pose_full(..., use_ik=True, strict_no_align=True)；
所有 1P 视角显式设置 PERSP 透视相机！
输出 16 张单图至 qa/single/p7_renders/，由 p7_pack_and_verify.py 拼合为 qa/single/p7_final_vpk_qa.png。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sbq = qah.patch_sbq()
sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import remilia_foot_ik_kit as rtk  # noqa: E402
from config_8in1 import OfficialVpkLoader, read_vpk_index, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def sim_pose_to_local(rig_sim: rtk.ModRigSim, anim_lib: rtk.SourceAnimLibrary, anim_name: str, frame: int):
    res = rig_sim.eval_pose_full(anim_lib, anim_name, frame=frame, use_ik=True, strict_no_align=True)
    pose = {}
    for i, b in enumerate(rig_sim.bones):
        p = res["local_p"][i]
        q = res["local_q"][i]
        pose[b.name] = (
            Vector((float(p[0]), float(p[1]), float(p[2]))),
            Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
        )
    return pose


def aim_camera_persp(loc, target, lens: float = 48.0):
    cam_data = bpy.data.cameras.new("CamPersp")
    cam_data.type = "PERSP"
    cam_data.lens = float(lens)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new("CamPersp", cam_data)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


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


def build_hand_tester_pose(mdl_off, mode: str) -> dict[str, Matrix]:
    w_mats = {}
    for b in mdl_off.bones:
        rx, ry, rz = float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2])
        if mode == "open_spread":
            if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                rz = 0.0 if (b.name.endswith("1") or b.name.endswith("2")) else rz * 0.20
            elif "_Finger01" in b.name:
                rz = 0.0
                ry = 0.0
            elif "_Finger02" in b.name:
                rz = 0.0
        elif mode == "fist":
            if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                rz += math.radians(-32.0 if b.name.endswith("1") else (-30.0 if b.name.endswith("2") else -26.0))
            elif "_Finger01" in b.name:
                rz += math.radians(-22.0)
            elif "_Finger02" in b.name:
                rz += math.radians(-25.0)
        q_b = sbq.smd_euler_to_quat(rx, ry, rz)
        M_f = q_b.to_matrix().to_4x4()
        M_f.translation = Vector(b.position)
        if b.parent_bone_index >= 0:
            M_f = w_mats[mdl_off.bones[b.parent_bone_index].name] @ M_f
        w_mats[b.name] = M_f
    return w_mats


def count_near_screen_occluders(m1p, w_world: dict[str, Matrix], cam_p: Vector) -> int:
    rest_w = m1p.compute_world_mats(m1p.rest_local)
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
    bone_deltas = {
        i: (w_cur[b.name] @ rest_w[b.name].inverted())
        for i, b in enumerate(m1p.mdl.bones)
    }
    occ = 0
    tan_h = math.tan(math.radians(45.5))
    tan_v = tan_h * (640.0 / 640.0)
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
    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    out_dir = cfg.QA_SINGLE_DIR / "p7_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [ext_dir]

    m3p = sbq.CompiledModel(ext_dir / "models" / "survivors" / "survivor_teenangst")
    mlight = sbq.CompiledModel(ext_dir / "models" / "survivors" / "survivor_teenangst_light")
    m1p = sbq.CompiledModel(ext_dir / "models" / "weapons" / "arms" / "v_arms_zoey")
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

    # 1~4: 3P 静姿正/背/侧/面部微张口微笑特写
    scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    sbq.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("vpk_rest", roots, flex_weights={"smile": 0.60, "mouth_open": 0.45})
    cam = None
    for tag, loc, tgt, lens in [
        ("01_3p_front", (0.0, pel_y - 134.0, 36.5), (0.0, pel_y, 35.0), 48.0),
        ("02_3p_back", (0.0, pel_y + 146.0, 36.5), (0.0, pel_y + 8.0, 35.0), 48.0),
        ("03_3p_side", (128.0, pel_y - 24.0, 37.5), (0.0, pel_y + 6.0, 35.0), 48.0),
        ("04_3p_face", (2.8, pel_y - 31.0, 59.8), (0.0, pel_y - 1.0, 59.0), 68.0),
    ]:
        if cam is not None:
            bpy.data.objects.remove(cam, do_unlink=True)
        cam = aim_camera_persp(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 5~9: 3P 1:1 Source 仿真动画回放 (Calm_Pan / Stand_Rifle / RunN_Rifle / Crouch_Rifle / CrouchWalkE_Rifle)
    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    mdl3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    rig_sim = rtk.ModRigSim("vpk_final_zoey", mdl3_b, vvd3_b)

    anim_shots = [
        ("05_3p_calm_pan", "@Idle_Calm_Frying_Pan", 0, (0.0, -130.0, 36.5), (0.0, 0.0, 34.5), 50.0),
        ("06_3p_stand_rifle", "a_TeenAngst_AimMatrix_Rifle_Standing", 4, (14.0, -126.0, 36.5), (0.0, 0.0, 34.5), 50.0),
        ("07_3p_run_rifle", "a_RunN_Rifle", 28, (76.0, -102.0, 40.0), (0.0, 2.0, 34.0), 50.0),
        ("08_3p_crouch_rifle", "a_CrouchWalk_RifleN", 12, (10.0, -56.0, 62.0), (0.0, -4.0, 22.0), 48.0),
        ("09_3p_crouchwalk_e", "a_CrouchWalk_RifleW", 23, (20.0, -84.0, 27.0), (0.0, -1.0, 23.0), 52.0),
    ]
    for tag, anm, fr, loc, tgt, lens in anim_shots:
        scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        sbq.add_ground_grid(80.0, 0.0)
        pose = sim_pose_to_local(rig_sim, anim_lib, anm, fr)
        m3p.spawn_to_blender(f"vpk_{tag}", roots, local_pose=pose)
        aim_camera_persp(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 10: 过场 _light 模型正面全身核验
    scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    sbq.add_ground_grid(80.0, 0.0)
    mlight.spawn_to_blender("vpk_light", roots, flex_weights={"smile": 0.55})
    aim_camera_persp((0.0, pel_y - 134.0, 36.5), (0.0, pel_y, 35.0), lens=48.0)
    scene.render.filepath = str(out_dir / "10_3p_light.png")
    bpy.ops.render.render(write_still=True)

    # 11~12: 成品 VPK 解包 1P Hand Tester 伸掌 & 握拳特写 (显式 PERSP)
    _, rm_off = vpk.read("models/weapons/arms/v_arms_mechanic_new.mdl")
    mdl_off = MdlV49(ByteIO(rm_off))
    mdl_off.read()
    w_open = build_hand_tester_pose(mdl_off, "open_spread")
    w_fist = build_hand_tester_pose(mdl_off, "fist")

    lh = w_open["ValveBiped.Bip01_L_Hand"].translation
    lf21 = w_open["ValveBiped.Bip01_L_Finger21"].translation
    mid_l = 0.55 * lh + 0.45 * lf21
    scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("vpk_1p_open", roots, override_world_mats=w_open)
    aim_camera_persp((mid_l.x + 12.5, mid_l.y - 11.5, mid_l.z + 3.5), (mid_l.x - 0.8, mid_l.y, mid_l.z + 1.5), lens=38.0)
    scene.render.filepath = str(out_dir / "11_1p_handtester_open.png")
    bpy.ops.render.render(write_still=True)

    lh_f = w_fist["ValveBiped.Bip01_L_Hand"].translation
    lf21_f = w_fist["ValveBiped.Bip01_L_Finger21"].translation
    mid_f = 0.55 * lh_f + 0.45 * lf21_f
    scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("vpk_1p_fist", roots, override_world_mats=w_fist)
    aim_camera_persp((mid_f.x - 11.5, mid_f.y - 12.0, mid_f.z + 2.0), (mid_f.x, mid_f.y, mid_f.z + 1.0), lens=38.0)
    scene.render.filepath = str(out_dir / "12_1p_handtester_fist.png")
    bpy.ops.render.render(write_still=True)

    # 13~15: 成品 VPK 解包 1P @ 91° FOV 官方武器（平底锅 / 铁喷 / M16）
    occ_vpk = {}
    for tag, w_rel, prefs in [
        ("13_1p_pan", "models/v_models/v_pistolA.mdl", ("idle", "@idle", "a_idle_1")),
        ("14_1p_shotgun", "models/v_models/v_shotgun_chrome.mdl", ("idle", "@idle", "a_idle_1")),
        ("15_1p_rifle", "models/v_models/v_rifle.mdl", ("idle", "@idle", "a_idle_1")),
    ]:
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        anm = next((a for a in prefs if any(d.name == a for d in mw.mdl.anim_descs)), mw.mdl.anim_descs[0].name)
        w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
        cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
        lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
        rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
        if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
            cam_p = Vector((0.0, 0.0, 0.0))
        occ_vpk[tag] = count_near_screen_occluders(m1p, w_world, cam_p)
        scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender(f"vpk_{tag}_arm", roots, override_world_mats=w_world)
        mw.spawn_to_blender(f"vpk_{tag}_w", roots, override_world_mats=w_world, vpk_loader=vpk)
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 16: 成品 VPK 解包 1P @ 91° FOV 第三方冻结锁骨 M60
    ws_m60 = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "2867375022.vpk"
    raw_v, idx_v = read_vpk_index(ws_m60)
    rm = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.mdl"])
    rv = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.vvd"])
    rx = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.dx90.vtx"])
    mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
    anm = next((d.name for d in mw.mdl.anim_descs if "idle" in d.name.lower() and not (int(getattr(d, "flags", 0)) & 4)), mw.mdl.anim_descs[0].name)
    w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
    cam_p = Vector((0.0, 0.0, 0.0))
    occ_vpk["16_1p_frozen_m60"] = count_near_screen_occluders(m1p, w_world, cam_p)
    scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("vpk_16_arm", roots, override_world_mats=w_world)
    mw.spawn_to_blender("vpk_16_w", roots, override_world_mats=w_world, vpk_loader=vpk)
    aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
    scene.render.filepath = str(out_dir / "16_1p_frozen_m60.png")
    bpy.ops.render.render(write_still=True)

    (out_dir / "vpk_1p_occ.json").write_text(json.dumps(occ_vpk, indent=2), encoding="utf-8")
    assert all(v == 0 for v in occ_vpk.values()), f"VPK 1P near-screen occluders non-zero: {occ_vpk}"
    print(f"  [VPK Final 1P Occluders]: {occ_vpk}")
    print("P7_FINAL_VPK_RENDERS_OK")


if __name__ == "__main__":
    main()
