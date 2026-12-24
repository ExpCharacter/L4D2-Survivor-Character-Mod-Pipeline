# -*- coding: utf-8 -*-
"""
P7 最终编译态成品 VPK 解包 Blender 5.3 终审渲染：
严格直接读取从成品 delivery/【求生之路2】极昼星蝶洛天依_路易斯替换_1.0.0.vpk 解包的二进制载荷！
渲染 6 帧 3P 终审（正面 / 背面 / 侧面大翅膀 / 面部微笑特写 / 深蹲步枪 Remilia IK + 10 链优雅大蓬裙 / 奔跑步枪 VRD）
+ 2 帧 1P 终审（91° FOV M16 / 双持手枪，清晰展现完整手臂皮肤 + 10 蓝美甲 + 薄纱泡袖 + 手镯 + 腕结物理垂丝带），
供 p7_pack_and_verify.py 拼合为最终 9 宫格总览图 qa/qa_final_compiled.png。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import luotianyi_config as cfg
import luotianyi_qa_helper as qah

sbq = qah.patch_sbq()
sys.path.insert(0, str(cfg.SUGAR_8IN1_DIR / "scripts"))
sys.path.insert(0, str(cfg.TOOLS_DIR))
from config_8in1 import OfficialVpkLoader  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402


def setup_bright_qa_studio():
    """明亮通透极昼星蝶终审棚拍灯光。"""
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("QAStudioWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs[0].default_value = (0.17, 0.19, 0.26, 1.0)
        bg.inputs[1].default_value = 0.72

    key_d = bpy.data.lights.new("QAKey", type="AREA")
    key_d.energy = 26000.0
    key_d.size = 76.0
    key_d.color = (1.00, 0.98, 0.97)
    key_o = bpy.data.objects.new("QAKey", key_d)
    key_o.location = Vector((-24.0, -86.0, 72.0))
    key_o.rotation_euler = (Vector((0.0, 0.0, 34.0)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(key_o)

    back_d = bpy.data.lights.new("QABack", type="AREA")
    back_d.energy = 22000.0
    back_d.size = 76.0
    back_d.color = (0.94, 0.97, 1.00)
    back_o = bpy.data.objects.new("QABack", back_d)
    back_o.location = Vector((24.0, 90.0, 70.0))
    back_o.rotation_euler = (Vector((0.0, 0.0, 34.0)) - back_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(back_o)


def setup_1p_viewmodel_lights(center: Vector):
    for nm, loc, energy, sz, col in (
        ("Key",  center + Vector((6.0, -14.0, 18.0)), 260.0, 18.0, (1.00, 0.98, 0.96)),
        ("Fill", center + Vector((4.0,  16.0, 10.0)), 150.0, 22.0, (0.90, 0.95, 1.00)),
        ("Rim",  center + Vector((24.0,  0.0, 14.0)), 130.0, 16.0, (0.95, 0.97, 1.00)),
    ):
        ld = bpy.data.lights.new(f"L1P_{nm}", type="AREA")
        ld.energy = energy
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(f"L1P_{nm}", ld)
        lo.location = loc
        lo.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)


def soften_anime_preview_shaders():
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or "eye_hl" in mat.name.lower():
            continue
        is_shiny = any(k in mat.name.lower() for k in ("crystal", "gold", "butterfly"))
        bsdf.inputs["Roughness"].default_value = 0.34 if is_shiny else 0.74
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.42 if is_shiny else 0.20
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = max(
                0.14, float(bsdf.inputs["Emission Strength"].default_value)
            )
            if not bsdf.inputs["Emission Color"].is_linked:
                tex_base = next(
                    (n for n in nt.nodes if n.type == "TEX_IMAGE" and any(lk.to_socket == bsdf.inputs["Base Color"] for lk in n.outputs["Color"].links)),
                    None,
                )
                if tex_base is not None:
                    nt.links.new(tex_base.outputs["Color"], bsdf.inputs["Emission Color"])


def extend_world_with_children(m1p, base_world: dict[str, Matrix]) -> dict[str, Matrix]:
    out = dict(base_world)
    rest_w = m1p.compute_world_mats(m1p.rest_local)
    for b in m1p.mdl.bones:
        if b.name in out:
            continue
        if b.parent_bone_index >= 0:
            pnm = m1p.mdl.bones[b.parent_bone_index].name
            if pnm in out:
                out[b.name] = out[pnm] @ (rest_w[pnm].inverted() @ rest_w[b.name])
                continue
        out[b.name] = rest_w[b.name].copy()
    return out


def aim_camera_fov(loc, target, fov_deg: float = 91.0):
    cam_data = bpy.data.cameras.new("CamFOV")
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new("CamFOV", cam_data)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def main():
    vpk_extract_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    out_dir = cfg.QA_DIR / "p7_renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    stem_3p = vpk_extract_dir / "models" / "survivors" / "survivor_manager"
    stem_1p = vpk_extract_dir / "models" / "weapons" / "arms" / "v_arms_louis"
    m3p = sbq.CompiledModel(stem_3p)
    m1p = sbq.CompiledModel(stem_1p)
    roots = [vpk_extract_dir]

    s = cfg.MODEL_SCALE_3P
    # 1~4: 成品 VPK 解包 3P 正/背/侧大翅膀/面部微笑特写
    scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    setup_bright_qa_studio()
    sbq.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("final_rest", roots, flex_weights={"smile": 0.65})
    soften_anime_preview_shaders()
    cam = None
    for tag, loc, tgt, lens in [
        ("front", (0.0, -138.0 * s, 34.0 * s),  (0.0, 0.0, 33.0 * s), 46.0),
        ("back",  (0.0,  138.0 * s, 34.0 * s),  (0.0, 0.0, 33.0 * s), 46.0),
        ("side",  (108.0 * s, -64.0 * s, 36.0 * s), (0.0, 2.0 * s, 33.0 * s), 46.0),
        ("face",  (3.0 * s,  -30.0 * s, 55.2 * s),  (0.0, -0.5 * s, 54.4 * s), 60.0),
    ]:
        if cam is not None:
            bpy.data.objects.remove(cam, do_unlink=True)
        cam = sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"final_{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 5~6: 成品 VPK 解包 3P 动画 Remilia IK + 前 5 链护膝 VRD + 软裙 1:1 仿真（深蹲手枪俯视防穿膝 & 奔跑步枪）
    anim_lib = rtk.get_anim_lib()
    sim_vpk = rtk.ModRigSim(
        "vpk_final",
        stem_3p.with_suffix(".mdl").read_bytes(),
        stem_3p.with_suffix(".vvd").read_bytes(),
    )
    run_an = next(k for k in anim_lib.descs if "RunN" in k and "Rifle" in k)
    for tag, anm, fr, loc, tgt, lens in [
        ("crouch", "a_TeenAngst_AimMatrix_Pistol_Crouching", 4, (14.0 * s, -84.0 * s, 54.0 * s), (0.0, -2.0 * s, 21.0 * s), 42.0),
        ("run",    run_an,                                  28, (82.0 * s, -94.0 * s, 34.0 * s), (0.0,  0.0, 30.0 * s), 46.0),
    ]:
        scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.22), samples=16)
        scene.view_settings.view_transform = "Standard"
        setup_bright_qa_studio()
        sbq.add_ground_grid(80.0, 0.0)
        res = sim_vpk.eval_pose_full(anim_lib, anm, frame=fr, use_ik=True, strict_no_align=True)
        pose = {
            b.name: (Vector(res["local_p"][i]), Quaternion(res["local_q"][i]))
            for i, b in enumerate(sim_vpk.bones)
        }
        m3p.spawn_to_blender(f"final_{tag}", roots, local_pose=pose)
        soften_anime_preview_shaders()
        sbq.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"final_{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 7~8: 成品 VPK 解包 1P 63 骨全细节飘动手模（91° FOV M16 + 91° FOV 双持手枪）
    vpk = OfficialVpkLoader()
    for tag, w_rel in (("1p_m16", "models/v_models/v_rifle.mdl"), ("1p_dual", "models/v_models/v_dual_pistolA.mdl")):
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        anm = next((a for a in ("idle", "@idle", "a_idle_1") if any(d.name == a for d in mw.mdl.anim_descs)), mw.mdl.anim_descs[0].name)
        w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
        w_ext = extend_world_with_children(m1p, w_world)
        cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
        lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
        rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
        if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
            cam_p = Vector((0.0, 0.0, 0.0))
        scene = sbq.reset_scene(640, 640, transparent=False, bg_color=(0.14, 0.16, 0.22), samples=16)
        scene.view_settings.view_transform = "Standard"
        setup_1p_viewmodel_lights(cam_p + Vector((14.0, 0.0, -4.0)))
        m1p.spawn_to_blender(f"final_{tag}_arm", roots, override_world_mats=w_ext)
        mw.spawn_to_blender(f"final_{tag}_w", roots, override_world_mats=w_world, vpk_loader=vpk)
        soften_anime_preview_shaders()
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
        scene.render.filepath = str(out_dir / f"final_{tag}.png")
        bpy.ops.render.render(write_still=True)

    print("ALL P7 FINAL COMPILED VPK RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
