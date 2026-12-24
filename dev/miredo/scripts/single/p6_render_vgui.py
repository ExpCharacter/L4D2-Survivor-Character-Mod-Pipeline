# -*- coding: utf-8 -*-
"""
P6 Blender 5.3.1 编译态 512 VGUI 透明超近景肖像 + 实机 @Idle_Incap 水平背影倒地立绘渲染脚本 — 米蕾朵
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

qrk = qah.get_render_kit()

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import foot_ik_kit as fik  # noqa: E402
from config_8in1 import OfficialVpkLoader  # noqa: E402


def eval_pose_dict(rig_sim: fik.ModRigSim, anim_lib: fik.SourceAnimLibrary, anim_name: str, frame: int):
    res = rig_sim.eval_pose_full(anim_lib, anim_name, frame=frame, use_ik=True, strict_no_align=True)
    pose = {}
    for i, b in enumerate(rig_sim.bones):
        p = res["local_p"][i]
        q = res["local_q"][i]
        pose[b.name] = (
            Vector((float(p[0]), float(p[1]), float(p[2]))),
            Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
        )
    return pose, res


def drop_arms_for_portrait(m3p, local_pose: dict) -> dict:
    """在 T-Pose 下将左右上臂自然下垂 58°（rz=0 防前挤露肩领），避免张臂抢镜或裁边。"""
    p = dict(local_pose)
    # L_UpperArm 绕局部 +Y 正角下垂；R_UpperArm 绕局部 -Y 负角下垂
    for bn, ry_deg, rz_deg in (
        ("ValveBiped.Bip01_L_UpperArm", +58.0, 0.0),
        ("ValveBiped.Bip01_R_UpperArm", -58.0, 0.0),
    ):
        if bn in p:
            t0, q0 = p[bn]
            dq = Euler((0.0, math.radians(ry_deg), math.radians(rz_deg)), "XYZ").to_quaternion()
            p[bn] = (t0, q0 @ dq)
    return p


def main() -> None:
    out_dir = cfg.QA_DIR / "p6_vgui_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    mdl_stem = cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst"
    roots = [cfg.GAME_REMAKE_DIR]
    m3p = qrk.CompiledModel(mdl_stem)
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    eye_z = float(m3p.mdl.header.eye_position[2])
    print(f"[P6 Render] pel_y={pel_y:+.3f}\", eye_z={eye_z:.2f}\"")

    # 肖像姿态：自然垂臂 + 柔和微微笑
    pose_port = drop_arms_for_portrait(m3p, m3p.rest_local)

    # 1. HUD 头像 (1024x1024 纯透明超近景大头特写：聚焦人脸、紫罗兰瞳、音符发卡、双猫耳与帽沿)
    scene = qrk.reset_scene(1024, 1024, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(26.0)
    m3p.spawn_to_blender("hud_port", roots, local_pose=pose_port, flex_weights={"smile": 0.28})
    qrk.aim_camera((0.8, pel_y - 23.0, eye_z + 1.0), (0.0, pel_y - 0.8, eye_z + 0.5), lens=54.0)
    scene.render.filepath = str(out_dir / "raw_hud.png")
    bpy.ops.render.render(write_still=True)

    # 2. 大厅选人 (1024x1024 纯透明超近景肖像：较 HUD 略退 ~16% 完整保留贝雷帽、猫耳与胸前领结)
    scene = qrk.reset_scene(1024, 1024, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(26.0)
    m3p.spawn_to_blender("lobby_port", roots, local_pose=pose_port, flex_weights={"smile": 0.35})
    qrk.aim_camera((1.6, pel_y - 31.0, eye_z + 0.4), (0.0, pel_y - 0.5, eye_z - 0.8), lens=50.0)
    scene.render.filepath = str(out_dir / "raw_lobby.png")
    bpy.ops.render.render(write_still=True)

    # 3. 倒地立绘 (1280x640 纯透明实机 @Idle_Incap 水平背影，头左、贝雷帽/披肩发/连衣裙/猫尾向右舒展)
    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = fik.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    rig_sim = fik.ModRigSim("miredo_incap", mdl_stem.with_suffix(".mdl").read_bytes(), mdl_stem.with_suffix(".vvd").read_bytes())

    anm_incap = "@Idle_Incap" if "@Idle_Incap" in anim_lib.desc_idx else next(
        n for n in anim_lib.desc_idx if "incap" in n.lower() and "idle" in n.lower()
    )
    print(f"[P6 Render] Incap anim = {anm_incap}")
    pose_inc, res_inc = eval_pose_dict(rig_sim, anim_lib, anm_incap, 0)

    b2i = {b.name: i for i, b in enumerate(rig_sim.bones)}
    p_hd = Vector(res_inc["world"][b2i["ValveBiped.Bip01_Head1"]][:3, 3])
    p_pel = Vector(res_inc["world"][b2i["ValveBiped.Bip01_Pelvis"]][:3, 3])
    p_ft = 0.5 * (
        Vector(res_inc["world"][b2i["ValveBiped.Bip01_L_Foot"]][:3, 3])
        + Vector(res_inc["world"][b2i["ValveBiped.Bip01_R_Foot"]][:3, 3])
    )
    # 沿倒地身体轴 (头 -> 脚) 建立背侧水平正交视角，保证头在左侧、脚/猫尾在右侧
    axis_hf = (p_ft - p_hd)
    axis_hf.z = 0.0
    if axis_hf.length < 1e-3:
        axis_hf = Vector((0.0, 1.0, 0.0))
    axis_hf.normalize()
    up_w = Vector((0.0, 0.0, 1.0))
    # 相机视线从右侧/背侧看向身体中点，使 screen_right = axis_hf (头左脚右!)
    cam_back = up_w.cross(axis_hf).normalized()
    # 确认在背侧（点乘 Pelvis 后背方向）
    M_pel_w = res_inc["world"][b2i["ValveBiped.Bip01_Pelvis"]]
    mid_body = 0.45 * p_hd + 0.30 * p_pel + 0.25 * p_ft
    mid_body.z = max(mid_body.z, 8.0)
    # 用较远正对角保证 4 边绝对 0 裁切（后处理再精确紧凑裁切至 512x256）
    cam_loc = mid_body - cam_back * 96.0 + Vector((0.0, 0.0, 26.0))
    # 检查若 cam_back 导致头在右，则翻转
    scene = qrk.reset_scene(1280, 640, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(26.0)
    m3p.spawn_to_blender("incap_pose", roots, local_pose=pose_inc)
    cam = qrk.aim_camera(tuple(cam_loc), tuple(mid_body), lens=36.0)
    bpy.context.view_layer.update()
    from bpy_extras.object_utils import world_to_camera_view
    u_hd = float(world_to_camera_view(scene, cam, p_hd).x)
    u_ft = float(world_to_camera_view(scene, cam, p_ft).x)
    if u_hd > u_ft:
        # 翻到另一侧使头严格在左 (u_hd < u_ft)
        cam_loc = mid_body + cam_back * 96.0 + Vector((0.0, 0.0, 26.0))
        bpy.data.objects.remove(cam, do_unlink=True)
        cam = qrk.aim_camera(tuple(cam_loc), tuple(mid_body), lens=36.0)
        bpy.context.view_layer.update()
        u_hd = float(world_to_camera_view(scene, cam, p_hd).x)
        u_ft = float(world_to_camera_view(scene, cam, p_ft).x)
    print(f"[P6 Render] Incap screen X: head={u_hd:.3f}, foot={u_ft:.3f} (head-left OK={u_hd < u_ft})")
    scene.render.filepath = str(out_dir / "raw_incap.png")
    bpy.ops.render.render(write_still=True)

    print("[P6 Render] DONE 3 raw VGUI renders.")


if __name__ == "__main__":
    main()
