# -*- coding: utf-8 -*-
"""
P3 VRD 编译态 Blender 5.x 6 宫格蹲姿与足部接地对比审图（由 p3_build_vrd.py 调用）：
  1. Base (无 VRD) @ Crouch_Pan 3/4（对照穿腿）
  2. VRD (足IK+护裙) @ Crouch_Pan 3/4（验证护裙零穿大腿 + 高跟鞋平贴地）
  3. VRD @ Crouch_Rifle 正面（验证前/前侧护裙弧度自然不翻盖）
  4. VRD @ CrouchWalk_RifleN 步枪蹲走（验证连贯抬腿零穿裙）
  5. VRD @ CrouchWalk_RifleW 横蹲走（验证 T2 外展锚点零掉零抽搐）
  6. VRD @ Crouch_Pan 脚部接地近景（验证 Remilia 双骨足 IK 零陷地零翘尖）
"""
from __future__ import annotations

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


def main() -> None:
    out_dir = cfg.QA_SINGLE_DIR / "p3_renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_stem = cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst"
    vrd_stem = cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst"

    m_base = sbq.CompiledModel(base_stem)
    m_vrd = sbq.CompiledModel(vrd_stem)
    pel_y = float(m_vrd.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)

    sim_base = rtk.ModRigSim("xy0_base_cmp", base_stem.with_suffix(".mdl").read_bytes(), base_stem.with_suffix(".vvd").read_bytes())
    sim_vrd = rtk.ModRigSim("xy0_vrd_cmp", vrd_stem.with_suffix(".mdl").read_bytes(), vrd_stem.with_suffix(".vvd").read_bytes())

    shots = [
        ("01_base_crouch_pan.png", m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "a_CrouchWalk_RifleN", 12, (8.0, pel_y - 54.0, 62.0), (0.0, pel_y - 4.0, 22.0), 48.0),
        ("02_vrd_crouch_pan.png",  m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "@Idle_Crouching_Frying_Pan", 0, (12.0, pel_y - 56.0, 60.0), (0.0, pel_y - 3.0, 22.0), 48.0),
        ("03_vrd_crouch_rif.png",  m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "a_TeenAngst_AimMatrix_Rifle_Crouching", 4, (6.0, pel_y - 72.0, 30.0), (0.0, pel_y, 23.0), 56.0),
        ("04_vrd_cw_n.png",        m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "a_CrouchWalk_RifleN", 12, (26.0, pel_y - 78.0, 28.0), (0.0, pel_y, 23.0), 54.0),
        ("05_vrd_cw_w.png",        m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "a_CrouchWalk_RifleW", 47, (-28.0, pel_y - 78.0, 28.0), (0.0, pel_y, 23.0), 54.0),
        ("06_vrd_foot_cu.png",     m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "@Idle_Crouching_Frying_Pan", 0, (32.0, pel_y - 38.0, 9.0), (0.0, pel_y, 4.5), 62.0),
    ]

    for fn, cm, sim, roots, anm, fr, loc, tgt, lens in shots:
        scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        sbq.add_ground_grid(80.0, 0.0)
        res = sim.eval_pose_full(anim_lib, anm, frame=fr, use_ik=True, strict_no_align=True)
        pose = sim_pose_to_local(sim, res)
        cm.spawn_to_blender(f"p3_{fn}", roots, local_pose=pose)
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / fn)
        bpy.ops.render.render(write_still=True)
        print(f"  Rendered {fn}")
    print("ALL 6 P3 VRD QA RENDERS DONE.")


if __name__ == "__main__":
    main()
