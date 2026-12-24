# -*- coding: utf-8 -*-
"""
P6 Blender 5.3.1 从编译态 game_remake 3P 模型渲染 512 规格 NoelLapislazuli 专属 VGUI 原图：
1. s_panel_teenangst_fg.png (512x512 透明前景，超近景大头特写：聚焦星空蓝瞳/黑框圆眼镜/猫耳核心，头宽 85%~95%，人脸核心 55%~70%)；
2. select_zoey_fg.png (512x512 透明前景，略退超近景肖像：完整展现猫耳/呆毛/圆眼镜/领口蓝花蝴蝶结)；
3. s_panel_teenangst_incap.png (512x256 透明 Alpha，ModRigSim 1:1 真实倒地动作 @Idle_Incap 水平背影，
   头左、蓝白金线大衣长袍与 26.74" 蓬松大狐尾向右舒展，1280x640 超采样硬断言 4 边严格 0 裁切)。
"""
from __future__ import annotations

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
    import foot_ik_kit as rtk

    qrk = qah.get_render_kit()

    stem = cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst"
    m3p = qrk.CompiledModel(stem)
    roots = [cfg.GAME_REMAKE_DIR]
    # 动态同步编译态眼高与 Pelvis_Y（严禁写死静态坐标）
    eye_z = float(m3p.mdl.header.eye_position[2])
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    print(f"  [P6 Dynamic Anchors] eye_z={eye_z:.3f}\", pel_y={pel_y:.4f}\"")

    def boost_portrait_light():
        # 柔和斜前侧柔光：提亮白皙肤色与星空蓝瞳、避免正前方高光在黑框圆镜片上泛白
        for nm, loc, energy, sz, col, tgt in [
            ("PortraitMain", Vector((-16.0, pel_y - 44.0, eye_z + 8.0)),  15000.0, 56.0, (1.0, 0.99, 0.985), Vector((0.0, pel_y, eye_z - 0.5))),
            ("PortraitFill", Vector(( 18.0, pel_y - 40.0, eye_z - 2.0)),   9500.0, 52.0, (0.98, 0.99, 1.0),  Vector((0.0, pel_y, eye_z - 1.0))),
            ("PortraitTop",  Vector((  0.0, pel_y - 20.0, eye_z + 26.0)),  5500.0, 44.0, (1.0, 0.995, 1.0),  Vector((0.0, pel_y, eye_z + 2.0))),
            ("PortraitRim",  Vector(( 20.0, pel_y + 28.0, eye_z + 14.0)),  9000.0, 40.0, (0.92, 0.96, 1.0),  Vector((0.0, pel_y, eye_z))),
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
        # T-Pose (0°) 下左右 UpperArm 自然下垂 68° 并温和前收 12°
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            u_nm = f"ValveBiped.Bip01_{side}_UpperArm"
            p_u, q_u = pose[u_nm]
            q_drop = Quaternion(Vector((0, 1, 0)), math.radians(68.0 * sgn))
            q_fwd = Quaternion(Vector((0, 0, 1)), math.radians(-12.0))
            pose[u_nm] = (p_u, q_u @ q_drop @ q_fwd)
        return pose

    out_dir = cfg.QA_DIR / "vgui_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = float(cfg.MODEL_SCALE_3P)

    if not incap_only:
        # 1. HUD 血条头像 (纯透明超近景大头特写：星空蓝瞳 + 黑框圆眼镜 + 猫耳核心，不因硬塞呆毛拉远五官)
        scene = qrk.reset_scene(1024, 1024, transparent=True, samples=28)
        scene.view_settings.view_transform = "Standard"
        boost_portrait_light()
        pose_hud = relax_arms_pose(Quaternion(Vector((0, 0, 1)), math.radians(-2.0)))
        m3p.spawn_to_blender(
            "vgui_hud", roots, local_pose=pose_hud,
            flex_weights={"smile": 0.45, "brow_up_l": 0.12, "brow_up_r": 0.12},
        )
        qrk.aim_camera(
            (0.3 * sc, pel_y - 21.8 * sc, eye_z + 1.1 * sc),
            (0.0 * sc, pel_y - 1.5 * sc, eye_z + 0.9 * sc),
            lens=56.0,
        )
        scene.render.filepath = str(out_dir / "_s_panel_teenangst_fg_1024.png")
        bpy.ops.render.render(write_still=True)

        # 2. 大厅选人肖像 & 封面源图 (纯透明超近景胸上肖像：完整保留猫耳、呆毛、黑框眼镜与蓝花蝴蝶结领口)
        scene = qrk.reset_scene(1024, 1024, transparent=True, samples=28)
        scene.view_settings.view_transform = "Standard"
        boost_portrait_light()
        pose_lob = relax_arms_pose(
            Quaternion(Vector((1, 0, 0)), math.radians(1.5)) @ Quaternion(Vector((0, 0, 1)), math.radians(2.2))
        )
        m3p.spawn_to_blender(
            "vgui_lobby", roots, local_pose=pose_lob,
            flex_weights={"smile": 0.52, "brow_up_l": 0.14, "brow_up_r": 0.14},
        )
        qrk.aim_camera(
            (-1.5 * sc, pel_y - 34.0 * sc, eye_z - 0.2 * sc),
            (0.0 * sc, pel_y - 1.5 * sc, eye_z - 1.0 * sc),
            lens=50.0,
        )
        scene.render.filepath = str(out_dir / "_select_zoey_fg_1024.png")
        bpy.ops.render.render(write_still=True)

    if portraits_only:
        del m3p
        print("P6_VGUI_RAW_RENDER_OK")
        return

    # 3. 倒地求救立绘（@Idle_Incap 1:1 实机倒地水平背影：头左、白蓝金边长袍与 26.74" 大狐尾向右舒展）
    anim_lib = rtk.get_anim_lib()
    sim = rtk.ModRigSim("noel_vgui_incap", stem.with_suffix(".mdl").read_bytes(), stem.with_suffix(".vvd").read_bytes())
    res_inc = sim.eval_pose_full(anim_lib, "@Idle_Incap", frame=0, use_ik=True, strict_no_align=True)
    pose_inc = {b.name: (Vector(res_inc["local_p"][i]), Quaternion(res_inc["local_q"][i])) for i, b in enumerate(sim.bones)}
    w_inc = m3p.compute_world_mats(pose_inc)
    p_hd = w_inc["ValveBiped.Bip01_Head1"].translation
    p_pel = w_inc["ValveBiped.Bip01_Pelvis"].translation
    p_foot = 0.5 * (w_inc["ValveBiped.Bip01_L_Foot"].translation + w_inc["ValveBiped.Bip01_R_Foot"].translation)
    p_mid = (p_hd + p_pel + p_foot) / 3.0
    v_h2f = p_foot - p_hd
    v_flat = Vector((v_h2f.x, v_h2f.y, 0.0)).normalized()
    back_side = Vector((v_flat.y, -v_flat.x, 0.0))

    scene = qrk.reset_scene(1280, 640, transparent=True, samples=28)
    scene.view_settings.view_transform = "Standard"
    m3p.spawn_to_blender("vgui_incap", roots, local_pose=pose_inc)

    tgt = p_mid + Vector((0.0, 0.0, -2.5))
    for nm, loc, energy, sz, col in [
        ("IncBackMain", tgt + back_side * 66.0 + Vector((0.0, 0.0, 28.0)), 22000.0, 58.0, (1.0, 0.99, 0.985)),
        ("IncBackFill", tgt + back_side * 54.0 - v_flat * 36.0 + Vector((0.0, 0.0, 14.0)), 14500.0, 50.0, (0.98, 0.99, 1.0)),
        ("IncTopSoft",  tgt + Vector((0.0, 0.0, 64.0)), 15500.0, 55.0, (0.99, 0.995, 1.0)),
        ("IncRim",      tgt - back_side * 55.0 + Vector((0.0, 0.0, 32.0)), 12000.0, 48.0, (0.94, 0.97, 1.0)),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy; ld.size = sz; ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (tgt - lo.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)

    # 拉开足够安全距离确保猫耳/长发/26.74" 大狐尾/短靴 4 边严格 0 裁切
    cam_pos = tgt + back_side * 116.0 + Vector((0.0, 0.0, 18.0))
    qrk.aim_camera(cam_pos, tgt, lens=42.0)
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
    max_w, max_h = int(W * 0.92), int(H * 0.94)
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
        arr_a = np.array(im.getchannel("A"))
        ys, xs = np.where(arr_a > 12)
        w_pct = (int(xs.max()) - int(xs.min()) + 1) / 512.0 * 100.0
        h_pct = (int(ys.max()) - int(ys.min()) + 1) / 512.0 * 100.0
        im.save(out_dir / dst_nm)
        sp.unlink(missing_ok=True)
        print(f"  Finalized transparent portrait 512x512 -> {out_dir / dst_nm} (bbox W={w_pct:.1f}%, H={h_pct:.1f}%, top_y={int(ys.min())})")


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
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        if res.returncode != 0 or "P6_VGUI_RAW_RENDER_OK" not in res.stdout:
            print(res.stdout[-2500:])
            print(res.stderr[-2500:])
            raise RuntimeError(f"Blender P6 VGUI render failed (rc={res.returncode})")
        for ln in res.stdout.splitlines():
            if "Dynamic Anchors" in ln or "P6_VGUI" in ln:
                print(ln)
        if not inc_only:
            finalize_portraits_512(out_dir)
        if not port_only:
            finalize_incap_512x256(out_dir)
        print("=== P6 VGUI RAW RENDER COMPLETED ===")
