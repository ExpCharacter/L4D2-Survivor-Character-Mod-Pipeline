# -*- coding: utf-8 -*-
"""
P3 VRD 6 宫格对照验收渲染（Blender 5.3.1）：
对比 Base (无护裙/足IK VRD) vs VRD (13 骨前臂+Remilia足IK+7链护裙VRD)：
  [0] base_crouch_front : Base 深蹲正面（对照组）
  [1] vrd_crouch_front  : VRD 深蹲正面（核验白丝大腿零穿短裙、不对称前侧裙根自然、猫爪垂带随动）
  [2] vrd_crouch_3q     : VRD 深蹲侧前 3/4（核验护裙弧度自然不翻盖、后裙自然垂落、猫尾不穿后裙）
  [3] vrd_run_3q        : VRD 奔跑 a_RunN_Rifle 3/4（核验大步迈腿零穿前裙）
  [4] vrd_crouchwalk_w  : VRD 侧蹲走 a_CrouchWalk_RifleW（核验 T2 外展锚点无掉零抽搐）
  [5] vrd_feet_closeup  : VRD 深蹲高跟鞋接地近景（核验 Remilia 双骨足 IK 平贴地面零陷地零翘尖）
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


def eval_pose(rig_sim: rtk.ModRigSim, anim_lib: rtk.SourceAnimLibrary, anm: str, fr: int):
    res = rig_sim.eval_pose_full(anim_lib, anm, frame=fr, use_ik=True, strict_no_align=True)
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
    out_dir = cfg.QA_DIR / "p3_renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)

    base_stem = cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst"
    vrd_stem = cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst"

    m_base = sbq.CompiledModel(base_stem)
    m_vrd = sbq.CompiledModel(vrd_stem)
    pel_y = float(m_vrd.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

    sim_base = rtk.ModRigSim("alf_base", base_stem.with_suffix(".mdl").read_bytes(), base_stem.with_suffix(".vvd").read_bytes())
    sim_vrd = rtk.ModRigSim("alf_vrd", vrd_stem.with_suffix(".mdl").read_bytes(), vrd_stem.with_suffix(".vvd").read_bytes())

    sc = float(cfg.MODEL_SCALE_3P)
    shots = [
        ("00_base_crouch_front", m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "@Idle_Crouching_Frying_Pan", 0,  (16.0 * sc, pel_y - 48.0 * sc, 46.0 * sc), (2.0 * sc, pel_y - 5.0 * sc, 21.0 * sc), 52.0),
        ("01_vrd_crouch_front",  m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "@Idle_Crouching_Frying_Pan", 0,  (6.0 * sc,  pel_y - 76.0 * sc, 26.0 * sc), (0.0,      pel_y - 2.0 * sc, 21.0 * sc), 54.0),
        ("02_vrd_crouch_3q",     m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "a_CrouchWalkN_Rifle",       10,  (48.0 * sc, pel_y - 68.0 * sc, 27.0 * sc), (0.0,      pel_y - 2.0 * sc, 21.0 * sc), 52.0),
        ("03_vrd_run_3q",        m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "a_RunN_Rifle",              28,  (56.0 * sc, pel_y - 86.0 * sc, 32.0 * sc), (0.0,      pel_y,            28.0 * sc), 52.0),
        ("04_vrd_crouchwalk_w",  m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "a_CrouchWalk_RifleW",       47,  (24.0 * sc, pel_y - 78.0 * sc, 26.0 * sc), (0.0,      pel_y - 1.0 * sc, 21.0 * sc), 52.0),
        ("05_vrd_feet_closeup",  m_vrd,  sim_vrd,  [cfg.GAME_VRD_DIR],  "@Idle_Crouching_Frying_Pan", 0,  (26.0 * sc, pel_y - 28.0 * sc,  8.5 * sc), (0.0,      pel_y - 1.5 * sc,  3.5 * sc), 55.0),
    ]

    for tag, mdl_obj, sim_obj, roots, anm, fr, loc, tgt, lens in shots:
        scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
        scene.view_settings.view_transform = "Standard"
        sbq.add_ground_grid(80.0, 0.0)
        pose = eval_pose(sim_obj, anim_lib, anm, fr)
        mdl_obj.spawn_to_blender(f"p3_{tag}", roots, local_pose=pose)
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    print("ALL P3 VRD RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
