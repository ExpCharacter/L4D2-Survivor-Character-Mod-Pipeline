# -*- coding: utf-8 -*-
"""
P4 物理骨与 _light 编译态 Blender 5.x 6 宫格审图（由 p4_build_jiggle.py 调用）：
  1. game_remake 3P 静姿正面（验证 +Z 对齐后静姿零漂移）
  2. game_remake 3P 静姿背面（验证大狐尾/双马尾/40" 后腰双飘带零变形）
  3. R3 乳摇弹跳极限向上/前移近景（base_spring up=+0.38" fwd=+0.20" + tip 摆 14°，验证跨层无穿衣撕裂）
  4. R3 乳摇下压向后极限近景（base_spring up=-0.38" fwd=-0.10" + tip 摆 -12°，验证严防陷穿胸腔）
  5. 奔跑动态仿真综合态（a_RunN_Rifle + 广袖垂落/狐尾后摆/双马尾与双飘带飘动，验证无拉丝撕裂）
  6. 过场 survivor_teenangst_light.mdl 11 序列模型正面全身核验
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
    out_dir = cfg.QA_SINGLE_DIR / "p4_renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    rem_stem = cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst"
    light_stem = cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst_light"
    m3p = sbq.CompiledModel(rem_stem)
    mlight = sbq.CompiledModel(light_stem)
    roots = [cfg.GAME_REMAKE_DIR]
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    sim = rtk.ModRigSim("xy0_p4", rem_stem.with_suffix(".mdl").read_bytes(), rem_stem.with_suffix(".vvd").read_bytes())

    def render(fn: str, cm, loc, tgt, lens: float, local_pose=None):
        scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        sbq.add_ground_grid(80.0, 0.0)
        cm.spawn_to_blender(f"p4_{fn}", roots, local_pose=local_pose)
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / fn)
        bpy.ops.render.render(write_still=True)
        print(f"  Rendered {fn}")

    # 1~2: 静态正/背
    render("01_rest_front.png", m3p, (0.0, pel_y - 134.0, 38.0), (0.0, pel_y, 35.5), 48.0)
    render("02_rest_back.png", m3p, (0.0, pel_y + 138.0, 38.0), (0.0, pel_y + 6.0, 35.5), 48.0)

    # 3~4: R3 乳摇正交基极限位移 + 旋转模拟 (在 Calm_Pan 垂臂下观察无遮挡)
    res_pan = sim.eval_pose_full(anim_lib, "@Idle_Calm_Frying_Pan", frame=0, use_ik=True, strict_no_align=True)
    base_pan = sim_pose_to_local(sim, res_pan)

    # R3 局部轴已严格对齐: +Z=前(胸峰), +Y=世界正上, +X=左右
    pose_up = {k: (v[0].copy(), v[1].copy()) for k, v in base_pan.items()}
    for s in ("l", "r"):
        bn_b = f"xy0_breast_{s}_base"
        bn_t = f"xy0_breast_{s}_tip"
        p0, q0 = pose_up[bn_b]
        # 向上 +0.38" (local +Y), 向前 +0.20" (local +Z), 绕局部 +X 仰角 -12°
        dq_b = Quaternion((1, 0, 0), math.radians(-12.0))
        dloc = q0 @ Vector((0.0, +0.38, +0.20))
        pose_up[bn_b] = (p0 + dloc, (q0 @ dq_b).normalized())
        pt, qt = pose_up[bn_t]
        pose_up[bn_t] = (pt, (qt @ Quaternion((1, 0, 0), math.radians(-14.0))).normalized())
    render("03_r3_bounce_up.png", m3p, (14.0, pel_y - 36.0, 49.5), (0.0, pel_y - 2.0, 48.0), 66.0, local_pose=pose_up)

    pose_dn = {k: (v[0].copy(), v[1].copy()) for k, v in base_pan.items()}
    for s in ("l", "r"):
        bn_b = f"xy0_breast_{s}_base"
        bn_t = f"xy0_breast_{s}_tip"
        p0, q0 = pose_dn[bn_b]
        dq_b = Quaternion((1, 0, 0), math.radians(+11.0))
        dloc = q0 @ Vector((0.0, -0.38, -0.10))
        pose_dn[bn_b] = (p0 + dloc, (q0 @ dq_b).normalized())
        pt, qt = pose_dn[bn_t]
        pose_dn[bn_t] = (pt, (qt @ Quaternion((1, 0, 0), math.radians(+13.0))).normalized())
    render("04_r3_bounce_down.png", m3p, (14.0, pel_y - 36.0, 49.5), (0.0, pel_y - 2.0, 48.0), 66.0, local_pose=pose_dn)

    # 5: 奔跑动态物理摆动综合验证（a_RunN_Rifle + 狐尾/广袖/双马尾/后腰飘带物理后摆）
    res_run = sim.eval_pose_full(anim_lib, "a_RunN_Rifle", frame=24, use_ik=True, strict_no_align=True)
    pose_run = sim_pose_to_local(sim, res_run)
    for bn, deg_x, deg_y in [
        ("xy0_foxtail_0", +8.0, +10.0), ("xy0_foxtail_1", +10.0, +12.0), ("xy0_foxtail_2", +12.0, +12.0),
        ("xy0_waistrib_l_0", +12.0, +6.0), ("xy0_waistrib_l_1", +15.0, +8.0), ("xy0_waistrib_l_2", +18.0, +8.0),
        ("xy0_waistrib_r_0", +12.0, -6.0), ("xy0_waistrib_r_1", +15.0, -8.0), ("xy0_waistrib_r_2", +18.0, -8.0),
        ("xy0_hairtail_l_0", +10.0, +5.0), ("xy0_hairtail_l_1", +12.0, +6.0), ("xy0_hairtail_l_2", +14.0, +6.0),
        ("xy0_hairtail_r_0", +10.0, -5.0), ("xy0_hairtail_r_1", +12.0, -6.0), ("xy0_hairtail_r_2", +14.0, -6.0),
        ("xy0_sleeve_l_0", +12.0, 0.0), ("xy0_sleeve_l_1", +14.0, 0.0),
        ("xy0_sleeve_r_0", +12.0, 0.0), ("xy0_sleeve_r_1", +14.0, 0.0),
    ]:
        if bn in pose_run:
            p0, q0 = pose_run[bn]
            dq = Euler((math.radians(deg_x), math.radians(deg_y), 0.0), "XYZ").to_quaternion()
            pose_run[bn] = (p0, (q0 @ dq).normalized())
    render("05_run_jiggle_sim.png", m3p, (84.0, pel_y - 88.0, 42.0), (0.0, pel_y + 4.0, 36.0), 50.0, local_pose=pose_run)

    # 6: _light 过场模型正面全身核验
    render("06_light_front.png", mlight, (0.0, pel_y - 134.0, 38.0), (0.0, pel_y, 35.5), 48.0)
    print("ALL 6 P4 JIGGLE & LIGHT QA RENDERS DONE.")


if __name__ == "__main__":
    main()
