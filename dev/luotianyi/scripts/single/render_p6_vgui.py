# -*- coding: utf-8 -*-
"""
P6 Blender 5.3 从编译态 game_remake 3P 模型渲染 512 规格《极昼星蝶 · 洛天依》Louis 专属 VGUI 原图：
1. s_panel_manager (512x512 透明前景，甜美微笑黄金胸像，完整呈现翡翠星眸、水晶王冠、蓝白头花与背后精灵翅尖)
2. select_louis (512x512 透明前景，优雅微侧头半身肖像，完整呈现王冠、双马尾、金绣束腰、薄纱泡袖与原比例精灵大翅膀)
3. s_panel_manager_incap (512x256 透明 Alpha，半闭眼委屈求救神情，完整留出王冠与侧发轮廓)
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import luotianyi_config as cfg


def run_inside_blender():
    import bpy
    from mathutils import Quaternion, Vector
    import luotianyi_qa_helper as qah

    sbq = qah.patch_sbq()

    def setup_starry_portrait_lighting():
        """极昼星蝶高明度清透肖像棚拍布光：星光白环境漫反射 + 柔光正面主光 + 冰蓝补光 + 暖金轮廓光。"""
        world = bpy.context.scene.world
        if world is None:
            world = bpy.data.worlds.new("StarryPortraitWorld")
            bpy.context.scene.world = world
        world.use_nodes = True
        bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg is not None:
            bg.inputs[0].default_value = (0.90, 0.94, 1.00, 1.0)
            bg.inputs[1].default_value = 0.60

        key_d = bpy.data.lights.new("PortraitKey", type="AREA")
        key_d.energy = 9800.0
        key_d.size = 58.0
        key_d.color = (1.00, 0.98, 0.97)
        key_o = bpy.data.objects.new("PortraitKey", key_d)
        key_o.location = Vector((-14.0, -52.0, 62.0))
        key_o.rotation_euler = (Vector((0.0, 0.0, 53.0)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(key_o)

        fill_d = bpy.data.lights.new("PortraitFill", type="AREA")
        fill_d.energy = 5400.0
        fill_d.size = 52.0
        fill_d.color = (0.90, 0.96, 1.00)
        fill_o = bpy.data.objects.new("PortraitFill", fill_d)
        fill_o.location = Vector((22.0, -44.0, 48.0))
        fill_o.rotation_euler = (Vector((0.0, 0.0, 53.0)) - fill_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(fill_o)

        rim_d = bpy.data.lights.new("PortraitRim", type="AREA")
        rim_d.energy = 5800.0
        rim_d.size = 42.0
        rim_d.color = (1.00, 0.94, 0.80)
        rim_o = bpy.data.objects.new("PortraitRim", rim_d)
        rim_o.location = Vector((22.0, 30.0, 68.0))
        rim_o.rotation_euler = (Vector((0.0, 0.0, 54.0)) - rim_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(rim_o)

    def soften_anime_vgui_shaders():
        """在 Blender 肖像棚拍渲染中还原二次元 VertexLitGeneric 柔和清透明度，保留王冠/金边微高光与眼高光纯白。"""
        for mat in bpy.data.materials:
            if not mat.use_nodes:
                continue
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            mlow = mat.name.lower()
            if "eye_hl" in mlow:
                continue
            is_metallic_acc = any(k in mlow for k in ("crystal", "gold", "butterfly"))
            bsdf.inputs["Roughness"].default_value = 0.34 if is_metallic_acc else 0.74
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.42 if is_metallic_acc else 0.20
            if "Emission Strength" in bsdf.inputs:
                cur_em = float(bsdf.inputs["Emission Strength"].default_value)
                min_em = 0.14 if any(k in mlow for k in ("wings", "sleeve", "corset")) else 0.09
                bsdf.inputs["Emission Strength"].default_value = max(min_em, cur_em)
                if not bsdf.inputs["Emission Color"].is_linked:
                    tex_base = next(
                        (n for n in nt.nodes if n.type == "TEX_IMAGE" and any(lk.to_socket == bsdf.inputs["Base Color"] for lk in n.outputs["Color"].links)),
                        None,
                    )
                    if tex_base is not None:
                        nt.links.new(tex_base.outputs["Color"], bsdf.inputs["Emission Color"])

    def build_portrait_pose(m3p, head_rot: Quaternion) -> dict:
        pose = {k: (v[0].copy(), v[1].copy()) for k, v in m3p.rest_local.items()}
        p_h, q_h = pose["ValveBiped.Bip01_Head1"]
        pose["ValveBiped.Bip01_Head1"] = (p_h, q_h @ head_rot)
        return pose

    out_dir = cfg.QA_DIR / "vgui_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    m3p = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_manager")
    roots = [cfg.GAME_REMAKE_DIR]

    s = cfg.MODEL_SCALE_3P
    # 1. HUD 血条头像 s_panel_manager (512x512 黄金大脸+水晶王冠+头花+锁骨胸像构图)
    scene = sbq.reset_scene(512, 512, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    setup_starry_portrait_lighting()
    pose_hud = build_portrait_pose(m3p, Quaternion(Vector((0, 0, 1)), math.radians(-4.5)))
    m3p.spawn_to_blender(
        "vgui_hud",
        roots,
        local_pose=pose_hud,
        flex_weights={"smile": 0.68, "brow_up_l": 0.16, "brow_up_r": 0.16},
    )
    soften_anime_vgui_shaders()
    sbq.aim_camera((2.8 * s, -32.0 * s, 55.2 * s), (0.0, -0.5 * s, 54.4 * s), lens=44.0)
    scene.render.filepath = str(out_dir / "s_panel_manager_fg.png")
    bpy.ops.render.render(write_still=True)

    # 2. 大厅选人半身肖像 select_louis (512x512 优雅微侧头半身肖像，完整呈现王冠、金绣束腰、薄纱泡袖与精灵大翅膀)
    scene = sbq.reset_scene(512, 512, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    setup_starry_portrait_lighting()
    pose_lob = build_portrait_pose(
        m3p,
        Quaternion(Vector((1, 0, 0)), math.radians(3.0)) @ Quaternion(Vector((0, 0, 1)), math.radians(5.5)),
    )
    m3p.spawn_to_blender(
        "vgui_lobby",
        roots,
        local_pose=pose_lob,
        flex_weights={"smile": 0.74, "brow_up_l": 0.22, "brow_up_r": 0.22},
    )
    soften_anime_vgui_shaders()
    sbq.aim_camera((-6.8 * s, -42.5 * s, 52.8 * s), (0.0, -0.5 * s, 51.0 * s), lens=40.0)
    scene.render.filepath = str(out_dir / "select_louis_fg.png")
    bpy.ops.render.render(write_still=True)

    # 3. 倒地求救 HUD s_panel_manager_incap (512x256 透明 Alpha，半闭眼委屈求救特写)
    scene = sbq.reset_scene(512, 256, transparent=True, samples=24)
    scene.view_settings.view_transform = "Standard"
    setup_starry_portrait_lighting()
    pose_inc = build_portrait_pose(
        m3p,
        Quaternion(Vector((0, 0, 1)), math.radians(7.0)) @ Quaternion(Vector((0, 1, 0)), math.radians(4.5)),
    )
    m3p.spawn_to_blender(
        "vgui_incap",
        roots,
        local_pose=pose_inc,
        flex_weights={
            "upper_left_lowerer": 0.56,
            "upper_right_lowerer": 0.56,
            "concern": 0.78,
            "mouth_sad": 0.58,
        },
    )
    soften_anime_vgui_shaders()
    sbq.aim_camera((5.5 * s, -39.0 * s, 56.2 * s), (0.2 * s, -0.5 * s, 55.6 * s), lens=34.0)
    scene.render.filepath = str(out_dir / "s_panel_manager_incap.png")
    bpy.ops.render.render(write_still=True)

    print("P6_VGUI_RAW_RENDER_OK")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        run_inside_blender()
    else:
        cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio", "--python", str(Path(__file__).resolve()), "--", "--blender"]
        print(f"Launching Blender 5.3 P6 VGUI Raw Render: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(res.stdout[-1500:])
        if res.returncode != 0 or "P6_VGUI_RAW_RENDER_OK" not in res.stdout:
            print(res.stderr[-1500:])
            raise RuntimeError(f"Blender P6 VGUI render failed (rc={res.returncode})")
        print("=== P6 VGUI RAW RENDER COMPLETED ===")
