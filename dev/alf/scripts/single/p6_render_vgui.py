# -*- coding: utf-8 -*-
"""
P6 Blender 5.3 从编译态 game_remake 3P 模型渲染 512 规格《白银之城》阿芙专属 VGUI 原图：
1. s_panel_teenangst_fg.png (512x512 透明前景，Kotori 黄金大头占比标准：人脸核心占画幅 55%~70%，元气微笑)；
2. select_zoey_fg.png (512x512 透明前景，偏近胸上肖像，完整呈现头饰、璀璨猫眼与胸前大红蝴蝶结)；
6. s_panel_teenangst_incap.png (512x256 透明 Alpha，对标 Manuka / 月谣夜华：
   通过 ModRigSim 1:1 加载 L4D2 游戏内真实实机倒地动作 @Idle_Incap 水平拍背影，
   1280x640 超采样零裁切居中下采样至 512x256，完整呈现大露背细绑带、发光猫尾、黑蕾丝大蓬蓬裙与白丝小鞋)。

严格动态跟随编译态 Pelvis_Y 与 eye_z，且适配 T-Pose 双臂自然下垂至体侧。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
if str(cfg.TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(cfg.TOOLS_DIR))


def run_inside_blender(incap_only: bool = False, portraits_only: bool = False) -> None:
    import bpy
    from mathutils import Quaternion, Vector
    import qa_helper as qah
    import remilia_foot_ik_kit as rtk

    sbq = qah.patch_sbq()

    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])  # ~52.11"

    m3p = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst")
    roots = [cfg.GAME_REMAKE_DIR]
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)  # ~-1.44"

    def boost_portrait_light():
        # Manuka 风格柔嫩通透奶白柔光：控光还原白桃粉红腮红与星眸层次，彻底消下巴/刘海灰暗影
        for nm, loc, energy, sz, col, tgt in [
            ("PortraitMain", Vector((-8.0,  pel_y - 46.0, eye_z + 4.0)),  15000.0, 52.0, (1.0, 0.985, 0.975), Vector((0.0, pel_y, eye_z - 0.5))),
            ("PortraitFill", Vector((14.0,  pel_y - 42.0, eye_z - 4.0)),   8000.0, 48.0, (1.0, 0.98, 0.985),  Vector((0.0, pel_y, eye_z - 1.0))),
            ("PortraitTop",  Vector(( 0.0,  pel_y - 22.0, eye_z + 24.0)),  5000.0, 42.0, (1.0, 0.99, 1.0),    Vector((0.0, pel_y, eye_z + 2.0))),
            ("PortraitRim",  Vector((18.0,  pel_y + 28.0, eye_z + 12.0)),  8500.0, 38.0, (0.92, 0.95, 1.0),   Vector((0.0, pel_y, eye_z))),
        ]:
            ld = bpy.data.lights.new(nm, type="AREA")
            ld.energy = energy
            ld.size = sz
            ld.color = col
            lo = bpy.data.objects.new(nm, ld)
            lo.location = loc
            lo.rotation_euler = (tgt - lo.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)

    def relax_arms_pose(head_rot: Quaternion) -> dict:
        pose = {k: (v[0].copy(), v[1].copy()) for k, v in m3p.rest_local.items()}
        p_h, q_h = pose["ValveBiped.Bip01_Head1"]
        pose["ValveBiped.Bip01_Head1"] = (p_h, q_h @ head_rot)
        # T-Pose (0°) 下双臂水平，左右 UpperArm 绕局部 Y 左右反号下垂 68° 并温和前收 12° 至自然体侧
        drop_need = max(0.0, 68.0 - float(cfg.ARM_DROP_DEG))
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            u_nm = f"ValveBiped.Bip01_{side}_UpperArm"
            p_u, q_u = pose[u_nm]
            q_drop = Quaternion(Vector((0, 1, 0)), math.radians(drop_need * sgn))
            q_fwd = Quaternion(Vector((0, 0, 1)), math.radians(-12.0))
            pose[u_nm] = (p_u, q_u @ q_drop @ q_fwd)
        return pose

    out_dir = cfg.QA_DIR / "vgui_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    sc = float(cfg.MODEL_SCALE_3P)
    if not incap_only:
        # 1. HUD 血条头像 (Manuka 风格纯透明超近景大头特写，1024x1024 超采样 -> 512x512，呆毛/头饰 0 裁切、居中饱满)
        scene = sbq.reset_scene(1024, 1024, transparent=True, samples=28)
        scene.view_settings.view_transform = "Standard"
        boost_portrait_light()
        pose_hud = relax_arms_pose(Quaternion(Vector((0, 0, 1)), math.radians(-2.2)))
        m3p.spawn_to_blender("vgui_hud", roots, local_pose=pose_hud, flex_weights={"smile": 0.45, "brow_up_l": 0.12, "brow_up_r": 0.12})
        sbq.aim_camera((0.4 * sc, pel_y - 20.6 * sc, eye_z + 1.45 * sc), (0.05 * sc, pel_y - 1.5 * sc, eye_z + 1.35 * sc), lens=57.0)
        scene.render.filepath = str(out_dir / "_s_panel_teenangst_fg_1024.png")
        bpy.ops.render.render(write_still=True)

        # 2. 大厅选人肖像 & 封面源图 (Manuka 风格纯透明超近景 + 完整大红蝴蝶结，1024x1024 超采样 -> 512x512)
        scene = sbq.reset_scene(1024, 1024, transparent=True, samples=28)
        scene.view_settings.view_transform = "Standard"
        boost_portrait_light()
        pose_lob = relax_arms_pose(
            Quaternion(Vector((1, 0, 0)), math.radians(2.2)) @ Quaternion(Vector((0, 0, 1)), math.radians(2.5))
        )
        m3p.spawn_to_blender("vgui_lobby", roots, local_pose=pose_lob, flex_weights={"smile": 0.54, "brow_up_l": 0.15, "brow_up_r": 0.15})
        sbq.aim_camera((-1.6 * sc, pel_y - 23.6 * sc, eye_z + 0.55 * sc), (-0.1 * sc, pel_y - 1.4 * sc, eye_z + 0.25 * sc), lens=54.0)
        scene.render.filepath = str(out_dir / "_select_zoey_fg_1024.png")
        bpy.ops.render.render(write_still=True)

    if portraits_only:
        del m3p
        print("P6_VGUI_RAW_RENDER_OK")
        return

    # 3. 倒地求救 HUD（对标 Manuka / 月谣夜华：游戏内真实实机倒地动作 @Idle_Incap 水平拍背影！）
    #    通过 ModRigSim.eval_pose_full 1:1 真实解算 proportions + Foot IK + 护裙 VRD，
    #    以 1280x640 超采样透明渲染（保证大露背细绑带、发光猫尾、黑玫瑰大蓬蓬裙与白丝小鞋 0 裁切），再居中下采样至 512x256！
    anim_lib = rtk.get_anim_lib()
    stem = cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst"
    sim = rtk.ModRigSim("alf_vgui_incap", stem.with_suffix(".mdl").read_bytes(), stem.with_suffix(".vvd").read_bytes())
    res_inc = sim.eval_pose_full(anim_lib, "@Idle_Incap", frame=0, use_ik=True, strict_no_align=True)
    pose_inc = {b.name: (Vector(res_inc["local_p"][i]), Quaternion(res_inc["local_q"][i])) for i, b in enumerate(sim.bones)}
    w_inc = m3p.compute_world_mats(pose_inc)
    p_hd = w_inc["ValveBiped.Bip01_Head1"].translation
    p_pel = w_inc["ValveBiped.Bip01_Pelvis"].translation
    p_foot = 0.5 * (w_inc["ValveBiped.Bip01_L_Foot"].translation + w_inc["ValveBiped.Bip01_R_Foot"].translation)
    p_mid = (p_hd + p_pel + p_foot) / 3.0
    v_h2f = p_foot - p_hd
    v_flat = Vector((v_h2f.x, v_h2f.y, 0.0)).normalized()
    # 角色背侧水平方向（使头在画幅左侧、大露背在左中、黑玫瑰大蓬裙与小皮鞋向右舒展）
    back_side = Vector((v_flat.y, -v_flat.x, 0.0))

    scene = sbq.reset_scene(1280, 640, transparent=True, samples=28)
    scene.view_settings.view_transform = "Standard"
    m3p.spawn_to_blender("vgui_incap", roots, local_pose=pose_inc)

    # 柔美通透的背影棚拍光：提亮白桃大露背与粉发头饰，同时清晰勾勒黑蕾丝花朵立体暗纹与暖橙发光猫尾！
    tgt = p_mid + Vector((0.0, 0.0, -1.8))
    for nm, loc, energy, sz, col in [
        ("IncBackMain", tgt + back_side * 66.0 + Vector((0.0, 0.0, 26.0)), 22000.0, 58.0, (1.0, 0.985, 0.975)),
        ("IncBackFill", tgt + back_side * 54.0 - v_flat * 36.0 + Vector((0.0, 0.0, 12.0)), 14000.0, 50.0, (1.0, 0.98, 0.99)),
        ("IncTopSoft",  tgt + Vector((0.0, 0.0, 64.0)), 15000.0, 55.0, (0.98, 0.98, 1.0)),
        ("IncRim",      tgt - back_side * 55.0 + Vector((0.0, 0.0, 32.0)), 12000.0, 48.0, (0.92, 0.95, 1.0)),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy; ld.size = sz; ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (tgt - lo.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    # 水平略高 11" 拍摄背影，距离拉至 86" 确保完整发光猫尾尖、粉发头饰与白丝鞋跟 4 边严格 0 裁切！
    cam_pos = tgt + back_side * 86.0 + Vector((0.0, 0.0, 11.0))
    sbq.aim_camera(cam_pos, tgt, lens=46.0)
    scene.render.filepath = str(out_dir / "_s_panel_teenangst_incap_1280x640.png")
    bpy.ops.render.render(write_still=True)

    del m3p
    print("P6_VGUI_RAW_RENDER_OK")


def finalize_incap_512x256(out_dir: Path) -> None:
    from PIL import Image

    raw_p = out_dir / "_s_panel_teenangst_incap_1280x640.png"
    raw_im = Image.open(raw_p).convert("RGBA")
    arr_a = np.array(raw_im.getchannel("A"))
    ys, xs = np.where(arr_a > 12)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    assert x0 > 0 and x1 < raw_im.width - 1 and y0 > 0 and y1 < raw_im.height - 1, (
        f"Incap 1280x640 clipped edge! bbox=({x0},{y0})..({x1},{y1})"
    )
    crop = raw_im.crop((x0, y0, x1 + 1, y1 + 1))

    W, H = 512, 256
    max_w, max_h = int(W * 0.93), int(H * 0.94)
    scale = min(max_w / crop.width, max_h / crop.height)
    nw = max(1, int(round(crop.width * scale)))
    nh = max(1, int(round(crop.height * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    final_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    final_im.paste(resized, ((W - nw) // 2, (H - nh) // 2), resized)
    dst_p = out_dir / "s_panel_teenangst_incap.png"
    final_im.save(dst_p)
    raw_p.unlink(missing_ok=True)
    print(f"  Finalized horizontal full-body incap 512x256 -> {dst_p} (W={nw/W*100:.1f}%, H={nh/H*100:.1f}%, 0 edge clip)")


def finalize_portraits_512(out_dir: Path) -> None:
    from PIL import Image

    for src_nm, dst_nm in (
        ("_s_panel_teenangst_fg_1024.png", "s_panel_teenangst_fg.png"),
        ("_select_zoey_fg_1024.png", "select_zoey_fg.png"),
    ):
        sp = out_dir / src_nm
        if not sp.is_file():
            continue
        im = Image.open(sp).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
        im.save(out_dir / dst_nm)
        sp.unlink(missing_ok=True)
        print(f"  Finalized Manuka-style transparent portrait 512x512 -> {out_dir / dst_nm}")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        inc_only = "--incap-only" in sys.argv
        port_only = "--portraits-only" in sys.argv
        run_inside_blender(incap_only=inc_only, portraits_only=port_only)
    else:
        inc_only = "--incap-only" in sys.argv
        port_only = "--portraits-only" in sys.argv
        out_dir = cfg.QA_DIR / "vgui_raw"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio",
            "--python-exit-code", "1",
            "--python", str(Path(__file__).resolve()), "--", "--blender",
        ]
        if inc_only:
            cmd.append("--incap-only")
        if port_only:
            cmd.append("--portraits-only")
        print(f"Launching Blender P6 VGUI Raw Render: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0 or "P6_VGUI_RAW_RENDER_OK" not in res.stdout:
            print(res.stdout[-2500:])
            print(res.stderr[-2500:])
            raise RuntimeError(f"Blender P6 VGUI render failed (rc={res.returncode})")
        if not inc_only:
            finalize_portraits_512(out_dir)
        if not port_only:
            finalize_incap_512x256(out_dir)
        print("=== P6 VGUI RAW RENDER COMPLETED ===")
