# -*- coding: utf-8 -*-
"""Blender 5.x 6 宫格实拍：阿芙比尔尸体 (namvet_deathpose.mdl) 与官方比尔尸体同场逐角核验。"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sbq = qah.patch_sbq()

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
from config_8in1 import OfficialVpkLoader  # noqa: E402


def add_lights(center=Vector((18.0, 0.0, 15.0))):
    for nm, loc, energy, sz in [
        ("Key", Vector((85.0, -55.0, 68.0)), 18000.0, 55.0),
        ("Fill", Vector((55.0, 75.0, 48.0)), 11000.0, 55.0),
        ("Rim", Vector((-45.0, 0.0, 52.0)), 10000.0, 50.0),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy
        ld.size = sz
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)


def make_ghost_mat():
    m = bpy.data.materials.new("Official_Bill_Ghost")
    m.use_nodes = True
    m.surface_render_method = "BLENDED"
    m.use_backface_culling = False
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.15, 0.80, 1.0, 1.0)
    bsdf.inputs["Emission Color"].default_value = (0.15, 0.80, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.25
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.24
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def add_wall_plane():
    """在 x = 0 处放一面极薄半透明参考背墙，检查后背/头发/猫尾 0 穿墙！"""
    bpy.ops.mesh.primitive_plane_add(size=70.0, location=(0.0, 0.0, 20.0), rotation=(0.0, 1.5707963, 0.0))
    wall = bpy.context.active_object
    wall.name = "RefWall_X0"
    m = bpy.data.materials.new("RefWallMat")
    m.use_nodes = True
    m.surface_render_method = "BLENDED"
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.95, 0.55, 0.15, 1.0)
    bsdf.inputs["Emission Color"].default_value = (0.95, 0.55, 0.15, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.25
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.28
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    wall.data.materials.append(m)


def main():
    out_dir = cfg.QA_DIR / "p5b_deathpose_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_alf = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "survivors" / "namvet" / "namvet_deathpose")
    roots = [cfg.GAME_REMAKE_DIR]

    vpk = OfficialVpkLoader()
    k = "models/survivors/namvet/namvet_deathpose.mdl"
    _, rm = vpk.read(k)
    _, rv = vpk.read(k[:-4] + ".vvd")
    _, rx = vpk.read(k[:-4] + ".dx90.vtx")
    m_bill = sbq.CompiledModel.from_bytes(rm, rv, rx)

    shots = [
        ("01_front_posX",    (96.0,   0.0, 28.0), (18.0,  0.0, 14.0), 50.0, False, False),
        ("02_right_negY",    (22.0, -90.0, 22.0), (18.0,  0.0, 14.0), 48.0, False, True),
        ("03_left_posY",     (22.0,  90.0, 22.0), (18.0,  0.0, 14.0), 48.0, False, True),
        ("04_3q_closeup",    (70.0, -52.0, 36.0), (16.0, -1.0, 13.0), 52.0, False, False),
        ("05_face_upper",    (38.0, -8.0, 22.0), (10.0, -1.0, 20.5), 64.0, False, False),
        ("06_overlay_bill",  (68.0, -64.0, 38.0), (20.0,  0.0, 14.0), 48.0, True,  True),
    ]
    for tag, loc, tgt, lens, show_bill, show_wall in shots:
        scene = sbq.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=14)
        scene.view_settings.view_transform = "Standard"
        add_lights(Vector(tgt))
        sbq.add_ground_grid(80.0, 0.0)
        if show_wall:
            add_wall_plane()
        m_alf.spawn_to_blender(f"alf_{tag}", roots)
        if show_bill:
            before = set(bpy.data.objects)
            m_bill.spawn_to_blender(f"bill_{tag}", [], vpk_loader=vpk)
            ghost = make_ghost_mat()
            for o in bpy.data.objects:
                if o not in before and o.type == "MESH":
                    for i in range(len(o.material_slots)):
                        o.material_slots[i].material = ghost
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 额外 4 张 10 英寸微距特写：严格放大审查左右大臂、肘部泡泡袖、白翻边袖口、手腕与 10 根手指零畸变零穿肉！
    hand_shots = [
        ("h1_left_arm_side",  (22.0,  34.0, 16.0), (13.0,  6.0, 12.0), 55.0),
        ("h2_left_hand_top",  (29.0,  16.0, 19.0), (20.5,  5.5,  8.5), 65.0),
        ("h3_right_arm_side", (22.0, -34.0, 17.0), (13.0, -6.0, 13.0), 55.0),
        ("h4_right_hand_top", (29.0, -16.0, 21.0), (20.5, -5.0, 10.5), 65.0),
    ]
    for tag, loc, tgt, lens in hand_shots:
        scene = sbq.reset_scene(520, 520, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=14)
        scene.view_settings.view_transform = "Standard"
        add_lights(Vector(tgt))
        m_alf.spawn_to_blender(tag, roots)
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)
    print("DEATHPOSE_6VIEWS_OK")


if __name__ == "__main__":
    main()
