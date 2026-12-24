# -*- coding: utf-8 -*-
"""
P5 1P 手模 8 宫格同机位 X 光 / 线框 / 极限弯腕旋腕曲肘对照验收渲染（qa/p5_1p_xray_after_fix.png）：
1. Fist Dorsal (User Angle)        - 握拳手背近景（实材质，核验掌缘圆润、指甲锐利、白袖口花饰贴合）
2. Fist Dorsal + Wireframe         - 同机位叠加黑线框（核验 1 级保形 Loop 细分均匀度与无三角硬棱）
3. Fist Side + Wireframe           - 握拳侧视叠加黑线框（核验指节 PIP/DIP 弯曲平滑弧度）
4. Sleeve Stripped (Full Inner)    - 剥袖全景（核验上臂穹顶与深藏袖内的裸腕边界）
5. X-Ray Cuff & Wrist Rest         - 静止态红皮/半透蓝袖 X 光（核验静止净空与袖内藏臂）
6. Wrist Bend -52deg X-Ray         - 极限 -52° 屈腕红皮/半透蓝袖 X 光（核验 t=1.02 零断崖 & 零蹭穿袖口）
7. Wrist Twist 80deg               - +80° 旋腕握拳实材质（核验前臂->袖口->手背连续旋前无硬折）
8. Elbow Bend 95deg X-Ray          - 95° 曲肘 X 光全景（核验灯笼袖与圆肩穹顶无穿插）
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sbq = qah.patch_sbq()

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import rig_pose_kit as rpk  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def rot_mat(axis: str, deg: float) -> Matrix:
    return Matrix.Rotation(math.radians(deg), 4, axis.upper())


def build_pose(
    mdl_off,
    fist: bool = False,
    wrist_flex_deg: float = 0.0,
    wrist_twist_deg: float = 0.0,
    elbow_bend_deg: float = 0.0,
) -> dict[str, Matrix]:
    w_mats: dict[str, Matrix] = {}
    for b in mdl_off.bones:
        rx, ry, rz = float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2])
        q_b = sbq.smd_euler_to_quat(rx, ry, rz)
        M_f = q_b.to_matrix().to_4x4()
        M_f.translation = Vector(b.position)

        nm = b.name
        if elbow_bend_deg != 0.0 and nm.endswith("_Forearm"):
            M_f = M_f @ rot_mat("Y", elbow_bend_deg)
        if wrist_twist_deg != 0.0:
            if nm.endswith("_Forearm_driven"):
                M_f = M_f @ rot_mat("X", wrist_twist_deg * 0.38)
            elif nm.endswith("_Driven_ulna"):
                M_f = M_f @ rot_mat("X", wrist_twist_deg * 0.72)
            elif nm.endswith("_Hand"):
                M_f = M_f @ rot_mat("X", wrist_twist_deg)
        if wrist_flex_deg != 0.0 and nm.endswith("_Hand"):
            M_f = M_f @ rot_mat("Z", wrist_flex_deg)
        if fist:
            if "_Finger" in nm and not any(nm.endswith("Finger0" + s) for s in ("", "1", "2")):
                ang = -68.0 if nm.endswith("1") else (-60.0 if nm.endswith("2") else -52.0)
                M_f = M_f @ rot_mat("Z", ang)
            elif "_Finger01" in nm:
                M_f = M_f @ rot_mat("Z", -36.0)
            elif "_Finger02" in nm:
                M_f = M_f @ rot_mat("Z", -42.0)

        if b.parent_bone_index >= 0:
            M_f = w_mats[mdl_off.bones[b.parent_bone_index].name] @ M_f
        w_mats[nm] = M_f
    return w_mats


def make_xray_materials():
    # 不透明珊瑚红皮肤材质
    m_skin = bpy.data.materials.new("XRay_Skin_Red")
    m_skin.use_nodes = True
    nt = m_skin.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.78, 0.24, 0.24, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Emission Color"].default_value = (0.78, 0.24, 0.24, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.10
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 半透明青蓝袖子材质
    m_slv = bpy.data.materials.new("XRay_Sleeve_Blue")
    m_slv.use_nodes = True
    m_slv.surface_render_method = "BLENDED"
    m_slv.use_backface_culling = False
    nt2 = m_slv.node_tree
    nt2.nodes.clear()
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    tr = nt2.nodes.new("ShaderNodeBsdfTransparent")
    bsdf2 = nt2.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf2.inputs["Base Color"].default_value = (0.20, 0.62, 0.85, 1.0)
    bsdf2.inputs["Roughness"].default_value = 0.45
    bsdf2.inputs["Emission Color"].default_value = (0.18, 0.58, 0.82, 1.0)
    bsdf2.inputs["Emission Strength"].default_value = 0.16
    mix = nt2.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.30
    nt2.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt2.links.new(bsdf2.outputs["BSDF"], mix.inputs[2])
    nt2.links.new(mix.outputs["Shader"], out2.inputs["Surface"])
    return m_skin, m_slv


def apply_xray_override(objs):
    m_skin, m_slv = make_xray_materials()
    for obj in objs:
        if obj.type != "MESH":
            continue
        for i, slot in enumerate(obj.material_slots):
            nm = (slot.material.name.lower() if slot.material else "")
            if "skin" in nm:
                obj.material_slots[i].material = m_skin
            else:
                obj.material_slots[i].material = m_slv


def strip_sleeve_mats(objs):
    m_hide = bpy.data.materials.new("Hidden_Transparent")
    m_hide.use_nodes = True
    m_hide.surface_render_method = "BLENDED"
    nt = m_hide.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr.outputs["BSDF"], out.inputs["Surface"])
    for obj in objs:
        if obj.type != "MESH":
            continue
        for i, slot in enumerate(obj.material_slots):
            nm = (slot.material.name.lower() if slot.material else "")
            if "skin" not in nm:
                obj.material_slots[i].material = m_hide


def add_wireframe_overlay(objs, thickness: float = 0.011):
    m_wire = bpy.data.materials.new("Black_Wire")
    m_wire.use_nodes = True
    nt = m_wire.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.04, 0.04, 0.06, 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    for obj in list(objs):
        if obj.type != "MESH":
            continue
        dup = obj.copy()
        dup.data = obj.data.copy()
        dup.name = obj.name + "_wire"
        dup.data.materials.clear()
        dup.data.materials.append(m_wire)
        bpy.context.collection.objects.link(dup)
        mod = dup.modifiers.new(name="Wire", type="WIREFRAME")
        mod.thickness = thickness
        mod.use_replace = True
        mod.offset = 0.008


def add_soft_lights(target: Vector):
    for nm, off, energy, sz in [
        ("KeyL", Vector((-16.0, -24.0, 22.0)), 4200.0, 28.0),
        ("FillR", Vector((20.0, -18.0, -12.0)), 2400.0, 32.0),
        ("RimB", Vector((0.0, 24.0, 18.0)), 2200.0, 26.0),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy
        ld.size = sz
        lo = bpy.data.objects.new(nm, ld)
        lo.location = target + off
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)


def spawn_objs(m1p, name, roots, w_mats):
    before = set(bpy.data.objects)
    m1p.spawn_to_blender(name, roots, override_world_mats=w_mats)
    return [o for o in bpy.data.objects if o not in before]


def render_shot(m1p, roots, w_mats, cam_loc, cam_tgt, lens, out_path: Path, mode: str = "shaded", wire: bool = False):
    scene = sbq.reset_scene(720, 720, transparent=False, bg_color=(0.35, 0.39, 0.46), samples=16)
    scene.view_settings.view_transform = "Standard"
    objs = spawn_objs(m1p, out_path.stem, roots, w_mats)
    if mode == "xray":
        apply_xray_override(objs)
    elif mode == "strip":
        strip_sleeve_mats(objs)
    if wire:
        add_wireframe_overlay(objs, thickness=0.010)
    add_soft_lights(Vector(cam_tgt))
    sbq.aim_camera(cam_loc, cam_tgt, lens=lens)
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def main() -> None:
    out_dir = cfg.QA_DIR / "p5_xray_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    m1p = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey")
    roots = [cfg.GAME_REMAKE_DIR]

    _, _, _, off_meta = rpk.load_official_59_arms_zup()
    mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"]))
    mdl_off.read()

    w_rest = build_pose(mdl_off)
    w_fist = build_pose(mdl_off, fist=True)
    w_bend = build_pose(mdl_off, fist=True, wrist_flex_deg=-52.0)
    w_twist = build_pose(mdl_off, fist=True, wrist_twist_deg=80.0)
    w_elbow = build_pose(mdl_off, fist=False, elbow_bend_deg=95.0)

    # Local basis on Left hand for consistent dorsal / side / cuff framing
    lh = w_fist["ValveBiped.Bip01_L_Hand"].translation
    lfa = w_fist["ValveBiped.Bip01_L_Forearm"].translation
    lf2 = w_fist["ValveBiped.Bip01_L_Finger2"].translation
    R_lh = w_fist["ValveBiped.Bip01_L_Hand"].to_3x3()
    # L_Hand X = forearm->fingers, Y = dorsal(-e_z), Z = radial(+e_y)
    dorsal = R_lh @ Vector((0.0, 1.0, 0.0))
    radial = R_lh @ Vector((0.0, 0.0, 1.0))
    along = (lf2 - lh).normalized()

    # 1 & 2: Fist Dorsal (User Angle) + Wireframe
    tgt1 = lh + along * 0.45 - dorsal * 0.15
    cam1 = tgt1 + dorsal * 12.5 - along * 3.8 + radial * 1.5
    render_shot(m1p, roots, w_fist, cam1, tgt1, 50.0, out_dir / "xray_01_fist_dorsal.png", mode="shaded", wire=False)
    render_shot(m1p, roots, w_fist, cam1, tgt1, 50.0, out_dir / "xray_02_fist_dorsal_wire.png", mode="shaded", wire=True)

    # 3: Fist Side + Wireframe (ulnar/dorsal-side angle showing finger curls & palm edge)
    tgt3 = lh + along * 1.15 - radial * 0.35
    cam3 = tgt3 + dorsal * 8.5 - radial * 9.5 + along * 2.5
    render_shot(m1p, roots, w_fist, cam3, tgt3, 50.0, out_dir / "xray_03_fist_side_wire.png", mode="shaded", wire=True)

    # 4: Sleeve Stripped (Full Inner)
    lu = w_rest["ValveBiped.Bip01_L_UpperArm"].translation
    ru = w_rest["ValveBiped.Bip01_R_UpperArm"].translation
    mid_top = 0.5 * (lu + ru) - Vector((0.0, 0.0, 4.0))
    render_shot(m1p, roots, w_rest, (0.0, mid_top.y - 38.0, mid_top.z + 2.0), mid_top, 38.0, out_dir / "xray_04_sleeve_stripped.png", mode="strip")

    # 5: X-Ray Cuff & Wrist Rest (side/oblique view showing cuff interior clearance)
    lh_r = w_rest["ValveBiped.Bip01_L_Hand"].translation
    lfa_r = w_rest["ValveBiped.Bip01_L_Forearm"].translation
    R_r = w_rest["ValveBiped.Bip01_L_Hand"].to_3x3()
    dors_r = R_r @ Vector((0.0, 1.0, 0.0))
    rad_r = R_r @ Vector((0.0, 0.0, 1.0))
    al_r = (lh_r - lfa_r).normalized()
    tgt5 = lh_r - al_r * 0.4
    cam5 = tgt5 + rad_r * 13.5 + dors_r * 4.5 + al_r * 0.5
    render_shot(m1p, roots, w_rest, cam5, tgt5, 48.0, out_dir / "xray_05_cuff_rest_xray.png", mode="xray")

    # 6: Wrist Bend -52deg X-Ray (strictly same side camera relative to forearm/wrist!)
    render_shot(m1p, roots, w_bend, cam5, tgt5 + al_r * 0.3, 48.0, out_dir / "xray_06_wrist_bend_m52_xray.png", mode="xray")

    # 7: Wrist Twist 80deg (dorsal close-up showing smooth wrist-cuff pronation)
    tgt7 = lh_r + al_r * 0.5
    cam7 = tgt7 + dors_r * 12.5 - al_r * 3.5 + rad_r * 2.0
    render_shot(m1p, roots, w_twist, cam7, tgt7, 50.0, out_dir / "xray_07_wrist_twist_80.png", mode="shaded")

    # 8: Elbow Bend 95deg X-Ray
    tgt8 = 0.5 * (w_elbow["ValveBiped.Bip01_L_UpperArm"].translation + w_elbow["ValveBiped.Bip01_L_Forearm"].translation)
    cam8 = Vector((0.0, tgt8.y - 34.0, tgt8.z + 2.0))
    render_shot(m1p, roots, w_elbow, cam8, (0.0, tgt8.y, tgt8.z - 2.0), 36.0, out_dir / "xray_08_elbow_bend_95_xray.png", mode="xray")

    # 9 (bonus): Extra ultra-close-up of fingertips/nails in open palm to verify sharp nail edges & UV integrity!
    w_open = build_pose(mdl_off, fist=False)
    for b in mdl_off.bones:
        if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
            pass
    # Reuse hand tester open spread pose from p5_render_1p_verify
    import p5_render_1p_verify as p5v
    w_op = p5v.build_hand_tester_pose(mdl_off, "open_spread")
    lf21_o = w_op["ValveBiped.Bip01_L_Finger21"].translation
    lf22_o = w_op["ValveBiped.Bip01_L_Finger22"].translation
    R_f2 = w_op["ValveBiped.Bip01_L_Hand"].to_3x3()
    dors_o = R_f2 @ Vector((0.0, 1.0, 0.0))
    tgt_n = 0.35 * lf21_o + 0.65 * lf22_o
    cam_n = tgt_n + dors_o * 7.5 + (lf22_o - lf21_o).normalized() * 1.5
    render_shot(m1p, roots, w_op, cam_n, tgt_n, 55.0, out_dir / "xray_09_nails_closeup.png", mode="shaded")

    del mdl_off, m1p
    print("ALL P5 1P XRAY AFTER-FIX RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
