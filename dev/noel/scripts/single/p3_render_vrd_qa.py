# -*- coding: utf-8 -*-
"""
P3 VRD + 足部 IK 42"~46" 高机位红腿 9 宫格审图脚本（game_vrd/）：
将大腿材质 "body" 临时染为高对比亮红色，保留原色白蓝大衣，在 Z=44" 高机位俯视近景核验
Calm_Pan / Stand_Rifle / WalkN_Rifle / Rifle_Crouching / Shotgun_Crouching / Pistol_Crouching /
CrouchWalk_RifleN / CrouchWalk_RifleW 零红腿穿出、零后摆翻盖撞狐尾与靴底接地。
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

qrk = qah.get_render_kit()
from config_8in1 import OfficialVpkLoader  # noqa: E402

sys.path.insert(0, str(cfg.WORKSPACE_ROOT / "tools"))
import foot_ik_kit as rtk  # noqa: E402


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
    out_dir = cfg.QA_DIR / "p3_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [cfg.GAME_VRD_DIR]
    mdl_stem = cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst"
    m3p = qrk.CompiledModel(mdl_stem)
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    rig_sim = rtk.ModRigSim(
        "noel_vrd",
        (mdl_stem.with_suffix(".mdl")).read_bytes(),
        (mdl_stem.with_suffix(".vvd")).read_bytes(),
    )

    shots = [
        ("00_calm_pan",       "@Idle_Calm_Frying_Pan",                   0,  (0.0,   pel_y - 122.0, 34.0), (0.0,  pel_y,       32.0), 48.0, False),
        ("01_calm_pan_r34",   "@Idle_Calm_Frying_Pan",                   0,  (-48.0, pel_y + 42.0,  40.0), (0.0,  pel_y + 4.0, 34.0), 50.0, True),
        ("02_stand_rifle",    "a_TeenAngst_AimMatrix_Rifle_Standing",    4,  (24.0,  pel_y - 48.0,  44.0), (0.0,  pel_y,       30.0), 52.0, True),
        ("03_walkn_rifle",    "a_WalkN_Rifle",                           8,  (22.0,  pel_y - 48.0,  44.0), (0.0,  pel_y,       30.0), 52.0, True),
        ("04_crouch_rifle",   "a_TeenAngst_AimMatrix_Rifle_Crouching",   4,  (18.0,  pel_y - 44.0,  44.0), (0.0,  pel_y - 2.0, 22.0), 54.0, True),
        ("05_crouch_shotgun", "a_TeenAngst_AimMatrix_Shotgun_Crouching", 4,  (26.0,  pel_y - 40.0,  44.0), (0.0,  pel_y - 2.0, 22.0), 54.0, True),
        ("06_crouch_pistol",  "a_TeenAngst_AimMatrix_Pistol_Crouching",  4,  (24.0,  pel_y - 38.0,  44.0), (0.0,  pel_y - 3.0, 20.0), 54.0, True),
        ("07_crouchwalk_n",   "a_CrouchWalk_RifleN",                     0,  (22.0,  pel_y - 42.0,  44.0), (0.0,  pel_y - 2.0, 22.0), 54.0, True),
        ("08_crouchwalk_w48", "a_CrouchWalk_RifleW",                     48, (30.0,  pel_y - 34.0,  44.0), (0.0,  pel_y,       22.0), 54.0, True),
    ]

    for tag, anm, fr, loc, tgt, lens, red_leg_mode in shots:
        scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_studio_fill(28.0)
        qrk.add_ground_grid(80.0, 0.0)
        pose, _ = eval_pose_dict(rig_sim, anim_lib, anm, fr)
        objs = m3p.spawn_to_blender(f"p3_{tag}", roots, local_pose=pose)
        if red_leg_mode:
            for o in objs:
                if o.type != "MESH":
                    continue
                for slot in o.material_slots:
                    bm = slot.material
                    if bm is None or not bm.use_nodes:
                        continue
                    nm = bm.name.lower()
                    if nm == "body" or nm.endswith("_body"):
                        bs = bm.node_tree.nodes.get("Principled BSDF")
                        if bs is not None:
                            for lk in list(bs.inputs["Base Color"].links):
                                bm.node_tree.links.remove(lk)
                            bs.inputs["Base Color"].default_value = (1.0, 0.05, 0.05, 1.0)
        qrk.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    print("[P3 Render] DONE 9 panels.")


if __name__ == "__main__":
    main()
