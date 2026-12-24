# -*- coding: utf-8 -*-
"""
P7 最终成品 VPK 解包态 Blender 5.3 九宫格视觉终审渲染：
严格直接从成品 VPK 解包的 _vpk_verify_extracted/ 二进制载荷 (.mdl/.vvd/.dx90.vtx/.vmt/.vtf) 读取并渲染：
  1. 3P 正面自然站姿（Calm_Pan，检查整体比例与 02 直立扶正）
  2. 3P 背面自然站姿（检查大露背细绑带、S 型猫尾与发丝）
  3. 3P 右后 3/4 S 型猫尾能量管特写（检查暖橙红流光管芯 + 玻璃罩 + 外掠后裙）
  4. 3P 脸部微笑特写（VTA smile + 4 层眼部叠片）
  5. 3P 持步枪站姿（Stand_Rifle，16.5° 压肩举枪不挡下巴 + 露背零穿背）
  6. 3P 深蹲持平底锅（1:1 ModRigSim：护裙 VRD + Remilia 足 IK 接地 + 零穿裙）
  7. 3P 奔跑持步枪（a_RunN_Rifle 1:1 仿真）
  8. 1P Hand Tester 伸掌双手（成品解包 1P 五指与灯笼袖）
  9. 1P 91° 水平透视 FOV 持 M16（成品解包 1P 圆肩穹顶 + 金边花袖口 + 0 近屏遮挡）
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
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import remilia_foot_ik_kit as rtk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import OfficialVpkLoader  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def build_sim_pose(rig_sim: rtk.ModRigSim, anim_lib: rtk.SourceAnimLibrary, anim_name: str, frame: int) -> dict:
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


def build_hand_tester_open(mdl_off) -> dict[str, Matrix]:
    w_mats = {}
    for b in mdl_off.bones:
        rx, ry, rz = float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2])
        if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
            if b.name.endswith("1") or b.name.endswith("2"):
                rz = 0.0
            else:
                rz = rz * 0.20
        elif "_Finger01" in b.name:
            rz = 0.0
            ry = 0.0
        elif "_Finger02" in b.name:
            rz = 0.0
        q_b = sbq.smd_euler_to_quat(rx, ry, rz)
        M_f = q_b.to_matrix().to_4x4()
        M_f.translation = Vector(b.position)
        if b.parent_bone_index >= 0:
            M_f = w_mats[mdl_off.bones[b.parent_bone_index].name] @ M_f
        w_mats[b.name] = M_f
    return w_mats


def add_studio_fill(center_z: float = 34.0):
    key_d = bpy.data.lights.new("QAKey", type="AREA")
    key_d.energy = 16000.0
    key_d.size = 60.0
    key_d.color = (1.0, 0.99, 0.97)
    key_o = bpy.data.objects.new("QAKey", key_d)
    key_o.location = Vector((-42.0, -90.0, center_z + 36.0))
    key_o.rotation_euler = (Vector((0.0, 0.0, center_z)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(key_o)

    rim_d = bpy.data.lights.new("QARim", type="AREA")
    rim_d.energy = 12000.0
    rim_d.size = 55.0
    rim_d.color = (0.90, 0.95, 1.0)
    rim_o = bpy.data.objects.new("QARim", rim_d)
    rim_o.location = Vector((55.0, 95.0, center_z + 30.0))
    rim_o.rotation_euler = (Vector((0.0, 0.0, center_z)) - rim_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(rim_o)


def main() -> None:
    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    out_dir = cfg.QA_DIR / "p7_renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])

    m3p = sbq.CompiledModel(ext_dir / "models" / "survivors" / "survivor_teenangst")
    m1p = sbq.CompiledModel(ext_dir / "models" / "weapons" / "arms" / "v_arms_zoey")
    roots = [ext_dir]

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)

    mdl3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    rig_sim = rtk.ModRigSim("alf_vpk_final", mdl3_b, vvd3_b)

    sc = float(cfg.MODEL_SCALE_3P)
    # 1~3: 3P 自然站姿 (@Idle_Calm_Frying_Pan: 正面 / 背面 / 右后 3/4 猫尾特写)
    pose_calm = build_sim_pose(rig_sim, anim_lib, "@Idle_Calm_Frying_Pan", 0)
    scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    add_studio_fill(30.0 * sc)
    sbq.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("final_calm", roots, local_pose=pose_calm, flex_weights={"smile": 0.55})
    cam = None
    for tag, loc, tgt, lens in [
        ("01_front_calm", (0.0, -118.0 * sc, 32.0 * sc), (0.0, -1.0, 29.0 * sc), 50.0),
        ("02_back_calm",  (0.0,  118.0 * sc, 32.0 * sc), (0.0, -1.0, 29.0 * sc), 50.0),
        ("03_tail_3q",    (-44.0 * sc, 48.0 * sc, 31.0 * sc), (0.0,  6.0 * sc, 29.0 * sc), 54.0),
    ]:
        if cam is not None:
            bpy.data.objects.remove(cam, do_unlink=True)
        cam = sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"final_{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 4: 3P 脸部微笑近景（Rest 态确保正面端正）
    scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=18)
    scene.view_settings.view_transform = "Standard"
    add_studio_fill(eye_z)
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    m3p.spawn_to_blender("final_face", roots, flex_weights={"smile": 0.72, "brow_up_l": 0.15, "brow_up_r": 0.15})
    sbq.aim_camera((2.5 * sc, pel_y - 26.0 * sc, eye_z + 0.3 * sc), (0.0, pel_y - 1.5 * sc, eye_z - 0.3 * sc), lens=64.0)
    scene.render.filepath = str(out_dir / "final_04_face_smile.png")
    bpy.ops.render.render(write_still=True)

    # 5~7: 3P 动画 VRD + IK + proportions 1:1 回放（持枪站姿 / 深蹲 / 奔跑）
    for tag, anm, fr, loc, tgt, lens in [
        ("05_stand_rifle", "a_TeenAngst_AimMatrix_Rifle_Standing", 4, (-48.0 * sc, -88.0 * sc, 40.0 * sc), (0.0, -1.0, 34.0 * sc), 52.0),
        ("06_crouch_vrd",  "@Idle_Crouching_Frying_Pan",           0, (22.0 * sc,  -72.0 * sc, 27.0 * sc), (0.0, -1.5, 21.0 * sc), 54.0),
        ("07_run_rifle",   "a_RunN_Rifle",                        28, (64.0 * sc,  -88.0 * sc, 35.0 * sc), (0.0,  0.0, 30.0 * sc), 52.0),
    ]:
        scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        add_studio_fill(28.0)
        sbq.add_ground_grid(80.0, 0.0)
        pose = build_sim_pose(rig_sim, anim_lib, anm, fr)
        m3p.spawn_to_blender(f"final_{tag}", roots, local_pose=pose)
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"final_{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 8: 成品 VPK 解包 1P Hand Tester 双手伸掌
    _, _, _, off_meta = rpk.load_official_59_arms_zup()
    mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"]))
    mdl_off.read()
    w_open = build_hand_tester_open(mdl_off)
    lh = w_open["ValveBiped.Bip01_L_Hand"].translation
    rh = w_open["ValveBiped.Bip01_R_Hand"].translation
    mid_both = 0.5 * (lh + rh)
    scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("final_1p_open", roots, override_world_mats=w_open)
    sbq.aim_camera((0.0, mid_both.y - 31.0, mid_both.z - 2.0), (0.0, mid_both.y, mid_both.z - 2.0), lens=32.0)
    scene.render.filepath = str(out_dir / "final_08_1p_handtester.png")
    bpy.ops.render.render(write_still=True)

    # 9: 成品 VPK 解包 1P 91° 水平透视 FOV M16
    w_rel = "models/v_models/v_rifle.mdl"
    _, rm = vpk.read(w_rel)
    _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
    _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
    mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
    anm = next((a for a in ("idle", "@idle", "a_idle_1") if any(d.name == a for d in mw.mdl.anim_descs)), mw.mdl.anim_descs[0].name)
    w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
    cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
    if abs(cam_p.z - 0.5 * (w_world["ValveBiped.Bip01_L_Hand"].translation.z + w_world["ValveBiped.Bip01_R_Hand"].translation.z)) > 25.0:
        cam_p = Vector((0.0, 0.0, 0.0))
    scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("final_1p_m16_arm", roots, override_world_mats=w_world)
    mw.spawn_to_blender("final_1p_m16_w", roots, override_world_mats=w_world, vpk_loader=vpk)
    aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
    scene.render.filepath = str(out_dir / "final_09_1p_fov91_m16.png")
    bpy.ops.render.render(write_still=True)

    del m3p, m1p, mdl_off, rig_sim, mw
    print("ALL P7 FINAL COMPILED VPK RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
