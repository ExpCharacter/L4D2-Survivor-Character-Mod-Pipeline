# -*- coding: utf-8 -*-
"""
P7 最终成品 VPK 解包态 Blender 5.3.1 九宫格视觉终审渲染 — NoelLapislazuli（Zoey beta1）：
严格直接从成品 VPK 解包的 _vpk_verify_extracted/ 二进制载荷读取并渲染：
  1. 3P 正面自然站姿（Calm_Pan）
  2. 3P 背面完整轮廓（26.74" 大狐尾 + 披肩长发 + 高马尾）
  3. 3P 脸部星空蓝瞳 + 黑框圆眼镜 + 张口微笑 VTA 特写
  4. 3P 持步枪走姿（WalkN_Rifle，肩领自然无耸肩）
  5. 3P 步枪深蹲红腿零穿模复核（Rifle_Crouching 44" 高机位）
  6. 3P 手枪深蹲红腿零穿模 + 靴底足 IK 接地复核（Pistol_Crouching 44" 高机位）
  7. 3P 背面挂点实拍（真实官方 w_eq_medkit/pills/molotov/pipebomb 避让大狐尾）
  8. 1P Hand Tester 双手伸掌（成品解包 1P 五指 + 原版超大深蓝喇叭袖）
  9. 1P 91° FOV 冻结锁骨 M60（成品解包 1P 零断臂零近屏遮挡）
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

qrk = qah.get_render_kit()

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import foot_ik_kit as rtk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import OfficialVpkLoader, read_vpk_index, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def tint_body_red(objs) -> None:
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


def main() -> None:
    ext_dir = cfg.PROJECT_ROOT / "_vpk_verify_extracted"
    out_dir = cfg.QA_DIR / "p7_renders"
    out_dir.mkdir(parents=True, exist_ok=True)

    m3p = qrk.CompiledModel(ext_dir / "models" / "survivors" / "survivor_teenangst")
    m1p = qrk.CompiledModel(ext_dir / "models" / "weapons" / "arms" / "v_arms_zoey")
    roots = [ext_dir]

    eye_z = float(m3p.mdl.header.eye_position[2])
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)

    mdl3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd3_b = (ext_dir / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    rig_sim = rtk.ModRigSim("noel_vpk_final", mdl3_b, vvd3_b)

    # 1. 3P 正面自然站姿 (Calm_Pan)
    pose_calm, res_calm = qrk.build_sim_pose(rig_sim, anim_lib, "@Idle_Calm_Frying_Pan", 0)
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(34.0)
    qrk.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("final_calm", roots, local_pose=pose_calm, flex_weights={"smile": 0.45})
    qrk.aim_camera((0.0, pel_y - 126.0, 35.0), (0.0, pel_y, 34.0), lens=48.0)
    scene.render.filepath = str(out_dir / "final_01_front_calm.png")
    bpy.ops.render.render(write_still=True)

    # 2. 3P 背面大狐尾 + 披肩长发 + 高马尾
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(34.0)
    qrk.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("final_back", roots, local_pose=pose_calm)
    qrk.aim_camera((-22.0, pel_y + 122.0, 38.0), (0.0, pel_y + 2.0, 33.0), lens=48.0)
    scene.render.filepath = str(out_dir / "final_02_back_foxtail.png")
    bpy.ops.render.render(write_still=True)

    # 3. 脸部星空蓝瞳 + 黑框圆眼镜 + 张口微笑 VTA 特写
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=18)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(eye_z)
    m3p.spawn_to_blender("final_face", roots, flex_weights={"mouth_open": 0.78, "smile": 0.40})
    qrk.aim_camera((1.5, pel_y - 24.5, eye_z + 0.4), (0.0, pel_y - 1.5, eye_z - 0.3), lens=66.0)
    scene.render.filepath = str(out_dir / "final_03_face_glasses.png")
    bpy.ops.render.render(write_still=True)

    # 4. 3P 持枪走姿 (WalkN_Rifle)
    pose_walk, _ = qrk.build_sim_pose(rig_sim, anim_lib, "a_WalkN_Rifle", 8)
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(32.0)
    qrk.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("final_walk", roots, local_pose=pose_walk)
    qrk.aim_camera((-44.0, pel_y - 88.0, 42.0), (0.0, pel_y, 35.0), lens=50.0)
    scene.render.filepath = str(out_dir / "final_04_walkn_rifle.png")
    bpy.ops.render.render(write_still=True)

    # 5 & 6. 3P 步枪深蹲 / 手枪深蹲 44" 高机位红腿零穿模 + 足 IK 接地复核
    for tag, anm, fr, loc, tgt, lens in [
        ("05_crouch_rifle_red",  "a_TeenAngst_AimMatrix_Rifle_Crouching",  4, (18.0, pel_y - 44.0, 44.0), (0.0, pel_y - 2.0, 22.0), 54.0),
        ("06_crouch_pistol_red", "a_TeenAngst_AimMatrix_Pistol_Crouching", 4, (24.0, pel_y - 40.0, 44.0), (0.0, pel_y - 2.5, 20.0), 52.0),
    ]:
        scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_studio_fill(28.0)
        qrk.add_ground_grid(80.0, 0.0)
        pose, _ = qrk.build_sim_pose(rig_sim, anim_lib, anm, fr)
        objs = m3p.spawn_to_blender(f"final_{tag}", roots, local_pose=pose)
        tint_body_red(objs)
        qrk.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"final_{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 7. 背面挂点实拍（确认 medkit/pills/molotov/grenade 避让大狐尾且不埋入厚大衣）
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(38.0)
    qrk.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("final_attach", roots, local_pose=pose_calm)
    att_map = {att.name: att for att in m3p.mdl.attachments}

    def att_world_mat(name: str) -> Matrix:
        att = att_map[name]
        bi = int(att.parent_bone)
        M_bone = Matrix([list(r) for r in res_calm["world"][bi]])
        lm = np.asarray(att.local_mat, dtype=np.float64).ravel()
        arr4 = np.eye(4, dtype=np.float64)
        arr4[:3, :4] = lm.reshape(3, 4) if len(lm) == 12 else lm.reshape(4, 4)[:3, :4]
        return M_bone @ Matrix([list(r) for r in arr4])

    for aname, rgba, dims in [
        ("medkit",  (0.85, 0.15, 0.15, 1.0), (10.5, 4.5, 11.5)),
        ("pills",   (0.95, 0.65, 0.10, 1.0), (2.4, 2.4, 5.2)),
        ("molotov", (0.20, 0.85, 0.35, 1.0), (3.0, 3.0, 10.5)),
        ("grenade", (0.25, 0.65, 0.95, 1.0), (3.2, 3.2, 9.5)),
    ]:
        if aname not in att_map:
            continue
        mw = att_world_mat(aname)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        cobj = bpy.context.active_object
        cobj.name = f"prop_{aname}"
        cobj.matrix_world = mw @ Matrix.Diagonal((dims[0], dims[1], dims[2], 1.0))
        bm = bpy.data.materials.new(name=f"mat_{aname}")
        bm.use_nodes = True
        bm.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = rgba
        cobj.data.materials.append(bm)
    qrk.aim_camera((-58.0, pel_y + 82.0, 44.0), (0.0, pel_y + 6.0, 38.0), lens=48.0)
    scene.render.filepath = str(out_dir / "final_07_attachments.png")
    bpy.ops.render.render(write_still=True)

    # 8. 成品 VPK 解包 1P Hand Tester 双手伸掌 + 超大深蓝喇叭袖
    _, _, _, off_meta = rpk.load_official_59_arms_zup()
    mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"]))
    mdl_off.read()
    w_open = qrk.build_hand_tester_open(mdl_off)
    mid_both = 0.5 * (w_open["ValveBiped.Bip01_L_Hand"].translation + w_open["ValveBiped.Bip01_R_Hand"].translation)
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("final_1p_open", roots, override_world_mats=w_open)
    qrk.aim_camera((0.0, mid_both.y - 34.0, mid_both.z - 2.0), (0.0, mid_both.y, mid_both.z - 2.5), lens=30.0)
    scene.render.filepath = str(out_dir / "final_08_1p_handtester.png")
    bpy.ops.render.render(write_still=True)

    # 9. 成品 VPK 解包 1P 91° 水平透视 FOV 冻结锁骨 M60
    ws_m60 = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "2867375022.vpk"
    raw_v, idx_v = read_vpk_index(ws_m60)

    class _MultiVpkLoader:
        def read(self, rel_path: str):
            key = rel_path.replace("\\", "/").lstrip("/").lower()
            if key in idx_v:
                return key, read_vpk_payload(ws_m60, raw_v, idx_v[key])
            return vpk.read(rel_path)

    rm = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.mdl"])
    rv = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.vvd"])
    rx = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.dx90.vtx"])
    mw = qrk.CompiledModel.from_bytes(rm, rv, rx)
    anm = next((d.name for d in mw.mdl.anim_descs if "idle" in d.name.lower() and not (int(d.flags) & 0x0004)), mw.mdl.anim_descs[0].name)
    w_world = qrk.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("final_1p_m60_arm", roots, override_world_mats=w_world)
    mw.spawn_to_blender("final_1p_m60_w", roots, override_world_mats=w_world, vpk_loader=_MultiVpkLoader())
    qrk.aim_camera_fov((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), fov_deg=91.0)
    scene.render.filepath = str(out_dir / "final_09_1p_fov91_m60.png")
    bpy.ops.render.render(write_still=True)

    del m3p, m1p, mdl_off, rig_sim, mw
    print("ALL P7 FINAL COMPILED VPK RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
