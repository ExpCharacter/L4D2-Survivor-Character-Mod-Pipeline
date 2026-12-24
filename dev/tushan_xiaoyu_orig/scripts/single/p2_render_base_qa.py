# -*- coding: utf-8 -*-
"""
P2 Base 编译态 Blender 5.x 9 宫格审图脚本（由 p2_compile_base.py 调用）：
严格直接读取 game_base/models/survivors/survivor_teenangst.mdl/.vvd/.dx90.vtx，
动画严格经 ModRigSim.eval_pose_full() 叠加 a_proportions + Studio_SolveIK 1:1 回放：
  1. T-Pose 正面全身
  2. T-Pose 背面全身（大狐尾/后腰双飘带/双马尾）
  3. 腋下/肩窝/广袖近景（查 T-Pose 35.45° 抬臂无拉扯脱位）
  4. Calm_Pan 正面站姿 + 红(Head)/青(Pelvis) 中轴参考线
  5. 12° 扭腰露腰近景（AimMatrix_Pistol_Standing_Calm 躯干 + Calm_Pan 垂臂）
  6. Stand_Rifle 战斗站姿（查右膝 R_Valg / 肩线 / 广袖）
  7. WalkN_Rifle 走路肩线峰值帧（查锁骨/衣领/肩头是否耸肩）
  8. 面部近景 jaw_drop = 0.5（对应 mouth_open = 0.525）
  9. 面部近景 jaw_drop = 1.0（对应 mouth_open = 1.000）
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sbq = qah.patch_sbq()
from config_8in1 import OfficialVpkLoader  # noqa: E402

sys.path.insert(0, str(cfg.WORKSPACE_ROOT / "tools"))
import remilia_foot_ik_kit as rtk  # noqa: E402


def sim_pose_to_local(rig_sim: rtk.ModRigSim, res: dict) -> dict[str, tuple[Vector, Quaternion]]:
    pose = {}
    for i, b in enumerate(rig_sim.bones):
        p = res["local_p"][i]
        q = res["local_q"][i]
        pose[b.name] = (
            Vector((float(p[0]), float(p[1]), float(p[2]))),
            Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
        )
    return pose


def add_vertical_line(name: str, x: float, y: float, z0: float, z1: float, rgba: tuple[float, float, float, float]) -> None:
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.14
    sp = curve.splines.new("POLY")
    sp.points.add(1)
    sp.points[0].co = (x, y, z0, 1.0)
    sp.points[1].co = (x, y, z1, 1.0)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    mat = bpy.data.materials.new(f"{name}_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = rgba
    em.inputs["Strength"].default_value = 1.2
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    obj.data.materials.append(mat)


def main() -> None:
    game_dir = cfg.GAME_BASE_DIR
    out_dir = cfg.QA_SINGLE_DIR / "p2_renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    mdl_stem = game_dir / "models" / "survivors" / "survivor_teenangst"
    m3p = sbq.CompiledModel(mdl_stem)
    roots = [game_dir]

    # 自适应 Pelvis_Y 偏移（禁止写死 Y=0）
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    rig_sim = rtk.ModRigSim(
        "xy0_p2",
        mdl_stem.with_suffix(".mdl").read_bytes(),
        mdl_stem.with_suffix(".vvd").read_bytes(),
    )

    def render_shot(fn: str, loc, tgt, lens: float, local_pose=None, flex_weights=None, extra_lines=None):
        scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        sbq.add_ground_grid(80.0, 0.0)
        m3p.spawn_to_blender(f"p2_{fn}", roots, local_pose=local_pose, flex_weights=flex_weights)
        if extra_lines:
            for lname, x, y, z0, z1, col in extra_lines:
                add_vertical_line(lname, x, y, z0, z1, col)
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / fn)
        bpy.ops.render.render(write_still=True)
        print(f"  Rendered {fn}")

    # 1~3: T-Pose 正面、背面、左肩腋下广袖近景
    render_shot("01_tpose_front.png", (0.0, pel_y - 134.0, 38.0), (0.0, pel_y, 35.5), 48.0)
    render_shot("02_tpose_back.png", (0.0, pel_y + 138.0, 38.0), (0.0, pel_y + 6.0, 35.5), 48.0)
    render_shot("03_axilla_sleeve.png", (10.0, pel_y - 46.0, 48.5), (6.5, pel_y, 48.0), 56.0)

    # 4: Calm_Pan 正面全身 + 红(Head)/青(Pelvis) 中轴线
    res_pan = rig_sim.eval_pose_full(anim_lib, "@Idle_Calm_Frying_Pan", frame=0, use_ik=True, strict_no_align=True)
    pose_pan = sim_pose_to_local(rig_sim, res_pan)
    i_hd = rig_sim.b_by_name["ValveBiped.Bip01_Head1"]
    i_pel = rig_sim.b_by_name["ValveBiped.Bip01_Pelvis"]
    hd_x = float(res_pan["world"][i_hd][0, 3])
    pel_x = float(res_pan["world"][i_pel][0, 3])
    render_shot(
        "04_calm_pan_front.png",
        (0.0, pel_y - 130.0, 36.0), (0.0, pel_y, 34.5), 50.0,
        local_pose=pose_pan,
        extra_lines=[
            ("line_head", hd_x, pel_y - 10.0, 0.0, 68.0, (1.0, 0.12, 0.12, 1.0)),
            ("line_pelvis", pel_x, pel_y - 10.0, 0.0, 68.0, (0.10, 0.90, 1.0, 1.0)),
        ],
    )

    # 5: 12° 扭腰露腰近景（AimMatrix_Pistol_Standing_Calm frame=4 躯干 + Calm_Pan 垂臂防遮挡）
    res_pis = rig_sim.eval_pose_full(anim_lib, "a_TeenAngst_AimMatrix_Pistol_Standing_Calm", frame=4, use_ik=True, strict_no_align=True)
    pose_twist = sim_pose_to_local(rig_sim, res_pis)
    for bn in list(pose_twist.keys()):
        if any(tag in bn for tag in ("_Clavicle", "_UpperArm", "_Forearm", "_Hand", "_Finger", "xy0_sleeve_")):
            pose_twist[bn] = pose_pan[bn]
    render_shot(
        "05_twist12_waist.png",
        (0.0, pel_y - 44.0, 45.0), (0.0, pel_y, 44.0), 62.0,
        local_pose=pose_twist,
    )

    # 6: Stand_Rifle 战斗持枪全身
    res_rif = rig_sim.eval_pose_full(anim_lib, "a_TeenAngst_AimMatrix_Rifle_Standing", frame=4, use_ik=True, strict_no_align=True)
    pose_rif = sim_pose_to_local(rig_sim, res_rif)
    render_shot(
        "06_stand_rifle.png",
        (16.0, pel_y - 122.0, 36.0), (0.0, pel_y, 34.0), 50.0,
        local_pose=pose_rif,
    )

    # 7: WalkN_Rifle 走路抬肩峰值帧（取 L_UpperArm.Z - L_Clavicle.Z 最大帧）
    i_lcl = rig_sim.b_by_name["ValveBiped.Bip01_L_Clavicle"]
    i_lua = rig_sim.b_by_name["ValveBiped.Bip01_L_UpperArm"]
    n_wf = int(anim_lib.descs["a_WalkN_Rifle"].frame_count)
    best_fr, best_val, best_res = 0, -999.0, None
    for fr in range(0, n_wf, 2):
        r_w = rig_sim.eval_pose_full(anim_lib, "a_WalkN_Rifle", frame=fr, use_ik=False, strict_no_align=True)
        val = float(r_w["world"][i_lua][2, 3] - r_w["world"][i_lcl][2, 3])
        if val > best_val:
            best_val, best_fr, best_res = val, fr, r_w
    pose_wk = sim_pose_to_local(rig_sim, best_res)
    render_shot(
        "07_walk_rifle_peak.png",
        (10.0, pel_y - 52.0, 52.5), (0.0, pel_y, 50.5), 58.0,
        local_pose=pose_wk,
    )

    # 8~9: 面部近景 jaw_drop = 0.5 & 1.0 (对应 QC mouth_open = min(1, jaw_drop*1.05))
    render_shot(
        "08_face_jaw05.png",
        (2.0, pel_y - 24.0, 58.6), (0.0, pel_y - 1.5, 58.4), 76.0,
        flex_weights={"mouth_open": 0.525},
    )
    render_shot(
        "09_face_jaw10.png",
        (2.0, pel_y - 24.0, 58.6), (0.0, pel_y - 1.5, 58.4), 76.0,
        flex_weights={"mouth_open": 1.000},
    )
    print(f"ALL 9 P2 BASE QA RENDERS DONE (WalkN peak frame={best_fr}, L_UA-Clav={best_val:+.3f}\")")


if __name__ == "__main__":
    main()
