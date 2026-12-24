# -*- coding: utf-8 -*-
"""
P6 Blender 5.x 从编译态 game_remake 3P 模型渲染 512 规格《蓝色星原：旅谣》原皮·涂山小玉专属 VGUI 原图：
1. s_panel_teenangst_fg.png (512x512 透明前景：元气甜美微笑 + 完整白粉大狐耳 + 耳侧红绳金铃铛)
2. select_zoey_fg.png       (512x512 透明前景：微侧头甜美半身肖像，完整呈现狐耳、红花衣领与自然下垂广袖)
3. s_panel_teenangst_incap.png (512x256 透明 Alpha：半闭眼微皱眉倒地求救神情)

严格遵循 05 手册第 4 节：
- T-Pose 静姿下将左右 UpperArm 绕局部 Y（左 +68° / 右 -68°）自然下垂并绕局部 Z 前收 -12°；
- 相机位置与目标点 Y 动态同步 Pelvis_Y 偏移（实测 -1.4421"），绝不写死 Y=0；
- 留足顶部空间完整容纳含大狐耳总高 68.65" 的双耳尖。
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg


def run_inside_blender() -> None:
    import bpy
    from mathutils import Quaternion, Vector
    import qa_helper as qah

    sbq = qah.patch_sbq()

    def boost_portrait_light(pel_y: float) -> None:
        key_d = bpy.data.lights.new("PortraitKey", type="AREA")
        key_d.energy = 19000.0
        key_d.size = 50.0
        key_d.color = (1.0, 0.985, 0.97)  # 暖柔蜜桃主光
        key_o = bpy.data.objects.new("PortraitKey", key_d)
        key_o.location = Vector((-16.0, pel_y - 54.0, 68.0))
        key_o.rotation_euler = (Vector((0.0, pel_y, 58.0)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(key_o)

        rim_d = bpy.data.lights.new("PortraitRim", type="AREA")
        rim_d.energy = 9000.0
        rim_d.size = 38.0
        rim_d.color = (1.0, 0.88, 0.93)  # 樱花粉轮廓逆光
        rim_o = bpy.data.objects.new("PortraitRim", rim_d)
        rim_o.location = Vector((26.0, pel_y + 34.0, 74.0))
        rim_o.rotation_euler = (Vector((0.0, pel_y, 60.0)) - rim_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(rim_o)

    def relax_arms_pose(m3p, head_rot: Quaternion) -> dict:
        pose = {k: (v[0].copy(), v[1].copy()) for k, v in m3p.rest_local.items()}
        p_h, q_h = pose["ValveBiped.Bip01_Head1"]
        pose["ValveBiped.Bip01_Head1"] = (p_h, q_h @ head_rot)
        # T-Pose (0.0°) 静姿双臂水平：按 05 手册将 L/R UpperArm 绕局部 Y 下垂 68° 并绕 Z 前收 -12°
        drop_need = max(0.0, 68.0 - (0.0 if cfg.POSE_MODE == "tpose" else float(cfg.ARM_DROP_DEG)))
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            u_nm = f"ValveBiped.Bip01_{side}_UpperArm"
            p_u, q_u = pose[u_nm]
            q_drop = Quaternion(Vector((0, 1, 0)), math.radians(drop_need * sgn))
            q_fwd = Quaternion(Vector((0, 0, 1)), math.radians(-12.0))
            pose[u_nm] = (p_u, q_u @ q_drop @ q_fwd)
        return pose

    out_dir = cfg.QA_SINGLE_DIR / "vgui_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    m3p = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst")
    roots = [cfg.GAME_REMAKE_DIR]

    # 动态读取 Pelvis_Y 与编译态 eye_z（1.0167x 实测 eye_z ≈ 60.00"）
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    eye_z = float(m3p.mdl.header.eye_position[2])
    print(f"  [P6 VGUI] Adaptive Pelvis_Y = {pel_y:+.4f}\", eye_z = {eye_z:.2f}\"")

    # 1. HUD 头像 (512x512 透明前景：对标 Kotori 黄金大头占比，脸部占满小方框核心区 + 露领口红结与狐耳下缘)
    scene = sbq.reset_scene(512, 512, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    boost_portrait_light(pel_y)
    pose_hud = relax_arms_pose(m3p, Quaternion(Vector((0, 0, 1)), math.radians(-3.5)))
    m3p.spawn_to_blender("vgui_hud", roots, local_pose=pose_hud, flex_weights={"smile": 0.75})
    sbq.aim_camera((2.2, pel_y - 19.5, eye_z + 0.7), (0.0, pel_y - 2.2, eye_z + 0.5), lens=52.0)
    scene.render.filepath = str(out_dir / "s_panel_teenangst_fg.png")
    bpy.ops.render.render(write_still=True)

    # 2. 大厅选人半身肖像 (512x512 透明前景：适度拉近放大脸部，同时完整保留大狐耳尖、红绳金铃铛与胸前和风衣领)
    scene = sbq.reset_scene(512, 512, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    boost_portrait_light(pel_y)
    pose_lob = relax_arms_pose(
        m3p,
        Quaternion(Vector((1, 0, 0)), math.radians(3.0)) @ Quaternion(Vector((0, 0, 1)), math.radians(4.0)),
    )
    m3p.spawn_to_blender(
        "vgui_lobby", roots, local_pose=pose_lob,
        flex_weights={"smile": 0.78, "brow_up_l": 0.18, "brow_up_r": 0.18},
    )
    sbq.aim_camera((-5.4, pel_y - 35.5, eye_z + 0.4), (0.0, pel_y - 1.2, eye_z - 0.5), lens=46.0)
    scene.render.filepath = str(out_dir / "select_zoey_fg.png")
    bpy.ops.render.render(write_still=True)

    # 3. 倒地求救立绘 (512x256 透明 Alpha：拉近聚焦半闭眼委屈求救五官与耳侧红绳铃铛)
    scene = sbq.reset_scene(512, 256, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    boost_portrait_light(pel_y)
    pose_inc = relax_arms_pose(
        m3p,
        Quaternion(Vector((0, 0, 1)), math.radians(6.0)) @ Quaternion(Vector((0, 1, 0)), math.radians(4.5)),
    )
    m3p.spawn_to_blender(
        "vgui_incap",
        roots,
        local_pose=pose_inc,
        flex_weights={
            "upper_left_lowerer": 0.54,
            "upper_right_lowerer": 0.54,
            "concern": 0.74,
            "mouth_sad": 0.58,
        },
    )
    sbq.aim_camera((4.0, pel_y - 29.0, eye_z + 1.2), (0.0, pel_y - 1.8, eye_z + 0.8), lens=48.0)
    scene.render.filepath = str(out_dir / "s_panel_teenangst_incap.png")
    bpy.ops.render.render(write_still=True)

    print("P6_VGUI_RAW_RENDER_OK")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        run_inside_blender()
    else:
        cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio", "--python", str(Path(__file__).resolve()), "--", "--blender"]
        print(f"Launching Blender 5.x P6 VGUI Raw Render: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(res.stdout[-2000:])
        if res.returncode != 0 or "P6_VGUI_RAW_RENDER_OK" not in res.stdout:
            print(res.stderr[-2000:])
            raise RuntimeError(f"Blender P6 VGUI render failed (rc={res.returncode})")
        print("=== P6 VGUI RAW RENDER COMPLETED ===")
