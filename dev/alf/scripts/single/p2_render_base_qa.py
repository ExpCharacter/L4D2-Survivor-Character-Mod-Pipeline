# -*- coding: utf-8 -*-
"""
P2 基础本体 (game_base) Blender 5.3.1 9 宫格视觉审图渲染脚本：
动态锚定编译态 Pelvis_Y 与 eye_z，渲染以下 9 张关键验收帧：
  [0] front_tpose      : 正面 T-Pose 全身（核验比例、0.0° 水平臂与肩袖）
  [1] back_tpose       : 背面 T-Pose 全身（核验 S 型猫尾、露背、后裙、猫爪垂带）
  [2] tail_3q_ref      : 右后 3/4 全身（对照 game_ref_tail.jpg 核验 S 型猫尾与暖橙红流光、后裙净空）
  [3] back_strap_rifle : Stand_Rifle 持枪弯腰露背近景（核验露背细绑带 0 穿背）
  [4] face_neutral     : 脸部基态特写（核验 4 层眼片、球面法线、无脑内隐藏面）
  [5] face_vta_test    : 表情测试（mouth_open=0.85 + upper_left_lowerer=1.0 左眼单眨，核验 VTA 与口腔/闭眼防穿皮）
  [6] calm_pan_front   : Calm_Pan 平静站姿正面（核验 02 站姿扶正、正面居中、白色竖缝围裙不斜切）
  [7] stand_rifle_front: Stand_Rifle 战斗站姿正面（核验右膝直腿、胸衣与肩窝）
  [8] walkn_rifle_front: WalkN_Rifle 走路持枪正面（重点核验平肩锁骨抬肩与衣领肩托）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sbq = qah.patch_sbq()
from config_8in1 import OfficialVpkLoader  # noqa: E402

sys.path.insert(0, str(cfg.WORKSPACE_ROOT / "tools"))
import remilia_foot_ik_kit as rtk  # noqa: E402


def eval_pose_dict(rig_sim: rtk.ModRigSim, anim_lib: rtk.SourceAnimLibrary, anim_name: str, frame: int):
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


def main() -> None:
    out_dir = cfg.QA_DIR / "p2_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [cfg.GAME_BASE_DIR]

    mdl_stem = cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst"
    m3p = sbq.CompiledModel(mdl_stem)
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    eye_z = float(m3p.mdl.header.eye_position[2])
    print(f"[P2 Render] Loaded compiled base 3P: pel_y={pel_y:+.3f}\", eye_z={eye_z:.2f}\"")

    # 1~5: 静态 T-Pose 多视角 + 脸部基态 & VTA 实测
    scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    sbq.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("p2_rest", roots)

    cam = None
    for tag, loc, tgt, lens in [
        ("00_front_tpose", (0.0, pel_y - 122.0, 32.0), (0.0, pel_y, 30.0), 50.0),
        ("01_back_tpose",  (0.0, pel_y + 122.0, 32.0), (0.0, pel_y, 30.0), 50.0),
        ("02_tail_3q_ref", (-78.0, pel_y + 72.0, 34.0), (0.0, pel_y + 5.0, 29.0), 50.0),
        ("04_face_neutral", (0.0, pel_y - 26.0, eye_z + 0.4), (0.0, pel_y - 1.5, eye_z - 0.1), 72.0),
    ]:
        if cam is not None:
            bpy.data.objects.remove(cam, do_unlink=True)
        cam = sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # [5] 表情实编译核验：张口 (mouth_open=0.90) + 左眼单眨 (upper_left_lowerer=1.0)
    scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    m3p.spawn_to_blender(
        "p2_vta",
        roots,
        flex_weights={"mouth_open": 0.90, "upper_left_lowerer": 1.0, "smile": 0.25},
    )
    sbq.aim_camera((0.0, pel_y - 26.0, eye_z + 0.4), (0.0, pel_y - 1.5, eye_z - 0.3), lens=72.0)
    scene.render.filepath = str(out_dir / "05_face_vta_test.png")
    bpy.ops.render.render(write_still=True)

    # 6~9: 1:1 Source 动力学仿真（Calm_Pan / Stand_Rifle / 露背近景 / WalkN_Rifle）
    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    rig_sim = rtk.ModRigSim(
        "alf_base",
        (mdl_stem.with_suffix(".mdl")).read_bytes(),
        (mdl_stem.with_suffix(".vvd")).read_bytes(),
    )

    # 辅助：记录 Calm_Pan 下 Head1 与 Pelvis 的屏幕 X 投影坐标以绘制红/青双中轴线
    pose_meta = {}

    for tag, anm, fr, loc, tgt, lens in [
        ("03_back_strap_rifle", "a_TeenAngst_AimMatrix_Rifle_Standing", 4, (10.0, pel_y + 40.0, 44.0), (0.0, pel_y + 1.0, 41.0), 58.0),
        ("06_calm_pan_front",   "@Idle_Calm_Frying_Pan",                0, (0.0, pel_y - 115.0, 30.0), (0.0, pel_y, 29.0), 52.0),
        ("07_stand_rifle_front","a_TeenAngst_AimMatrix_Rifle_Standing", 4, (0.0, pel_y - 115.0, 30.0), (0.0, pel_y, 29.0), 52.0),
        ("08_walkn_rifle_front","a_WalkN_Rifle",                        8, (0.0, pel_y - 110.0, 33.0), (0.0, pel_y, 31.0), 54.0),
    ]:
        scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
        scene.view_settings.view_transform = "Standard"
        sbq.add_ground_grid(80.0, 0.0)
        pose, res = eval_pose_dict(rig_sim, anim_lib, anm, fr)
        m3p.spawn_to_blender(f"p2_{tag}", roots, local_pose=pose)
        cam = sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

        if tag == "06_calm_pan_front":
            # 计算头部与骨盆 3D 世界坐标的归一化投影 X (0..1)
            from bpy_extras.object_utils import world_to_camera_view
            bmap = {b.name: i for i, b in enumerate(rig_sim.bones)}
            p_hd = Vector(res["world"][bmap["ValveBiped.Bip01_Head1"]][:3, 3])
            p_pel = Vector(res["world"][bmap["ValveBiped.Bip01_Pelvis"]][:3, 3])
            pose_meta["calm_pan_head_u"] = float(world_to_camera_view(scene, cam, p_hd).x)
            pose_meta["calm_pan_pelvis_u"] = float(world_to_camera_view(scene, cam, p_pel).x)
            pose_meta["calm_pan_hd_pel_dx_in"] = float(p_hd.x - p_pel.x)

    (out_dir / "p2_render_meta.json").write_text(json.dumps(pose_meta, indent=2), encoding="utf-8")
    print("ALL P2 BASE RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
