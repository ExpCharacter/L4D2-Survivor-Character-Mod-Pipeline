# -*- coding: utf-8 -*-
"""
P5 Blender 5.3 三维度 1P 手模验收渲染（9 宫格 qa/p5_1p_verify.png）：
1. Hand Tester 正面伸掌左手特写（五指自然伸直、指甲细节、黑白泡泡袖/白翻边袖口 0 穿掌）；
2. Hand Tester 双手伸掌全景（左右十指与泡泡袖对称无怪爪）；
3. Hand Tester 极限握拳特写（指关节平滑折叠、MCP 无凹陷、不飞点）；
4~8. 真实 91° 水平透视 FOV 五把官方武器（平底锅 / 铁喷 / M16 / 双枪 / 武士刀）；
9. 真实第三方工坊冻结锁骨 M60（workshop/2867375022.vpk）@ 91° FOV 零近屏遮挡实测，
   并硬断言全武器 near_screen_occluders == 0！
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

sbq = qah.patch_sbq()

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import OfficialVpkLoader, read_vpk_index, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def aim_camera_fov(loc, target, fov_deg: float = 91.0):
    cam_data = bpy.data.cameras.new("CamFOV")
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new("CamFOV", cam_data)
    cam.location = Vector(loc)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def build_hand_tester_pose(mdl_off, mode: str) -> dict[str, Matrix]:
    w_mats = {}
    for b in mdl_off.bones:
        rx, ry, rz = float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2])
        if mode == "open_spread":
            if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                if b.name.endswith("1") or b.name.endswith("2"):
                    rz = 0.0
                else:
                    rz = rz * 0.20
            elif "_Finger01" in b.name:
                rz = 0.0
                ry = 0.0
            elif "_Finger02" in b.name:
                rz = 0.0
        elif mode == "fist":
            if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                rz += math.radians(-32.0 if b.name.endswith("1") else (-30.0 if b.name.endswith("2") else -26.0))
            elif "_Finger01" in b.name:
                rz += math.radians(-22.0)
            elif "_Finger02" in b.name:
                rz += math.radians(-25.0)
        q_b = sbq.smd_euler_to_quat(rx, ry, rz)
        M_f = q_b.to_matrix().to_4x4()
        M_f.translation = Vector(b.position)
        if b.parent_bone_index >= 0:
            M_f = w_mats[mdl_off.bones[b.parent_bone_index].name] @ M_f
        w_mats[b.name] = M_f
    return w_mats


def count_near_screen_occluders(m1p, w_world: dict[str, Matrix], cam_p: Vector) -> int:
    """统计落入相机核心视野近屏区 (0.1" < dx < 4.5") 的穿屏遮挡顶点数。"""
    rest_w = m1p.compute_world_mats(m1p.rest_local)
    bone_deltas = {}
    for i, b in enumerate(m1p.mdl.bones):
        if b.name in w_world:
            bone_deltas[i] = w_world[b.name] @ rest_w[b.name].inverted()
        else:
            bone_deltas[i] = Matrix.Identity(4)

    occ = 0
    tan_h = math.tan(math.radians(45.5))
    tan_v = tan_h * (480.0 / 720.0)
    vd = m1p.vvd.lod_data[0]
    for vi in range(len(vd["vertex"])):
        v0 = Vector(vd["vertex"][vi])
        p_out = Vector((0.0, 0.0, 0.0))
        for k in range(3):
            w = float(vd["weight"][vi, k])
            if w > 1e-6:
                bid = int(vd["bone_id"][vi, k])
                p_out += w * (bone_deltas[bid] @ v0)
        rel = p_out - cam_p
        if 0.1 < rel.x < 4.5:
            if abs(rel.y) < rel.x * tan_h * 0.80 and abs(rel.z) < rel.x * tan_v * 0.85:
                occ += 1
    return occ


def main() -> None:
    out_dir = cfg.QA_DIR / "p5_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    m1p = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey")
    roots = [cfg.GAME_REMAKE_DIR]
    vpk = OfficialVpkLoader()

    _, _, _, off_meta = rpk.load_official_59_arms_zup()
    mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"]))
    mdl_off.read()

    w_open = build_hand_tester_pose(mdl_off, "open_spread")
    w_fist = build_hand_tester_pose(mdl_off, "fist")

    # 1. Hand Tester 伸掌左手特写
    lh = w_open["ValveBiped.Bip01_L_Hand"].translation
    lf21 = w_open["ValveBiped.Bip01_L_Finger21"].translation
    mid_l = 0.50 * lh + 0.50 * lf21
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("ht_open_palm", roots, override_world_mats=w_open)
    sbq.aim_camera((mid_l.x - 9.0, mid_l.y - 14.0, mid_l.z - 5.5), (mid_l.x, mid_l.y, mid_l.z - 0.5), lens=38.0)
    scene.render.filepath = str(out_dir / "1p_01_handtester_open_palm.png")
    bpy.ops.render.render(write_still=True)

    # 2. Hand Tester 双手伸掌全景
    rh = w_open["ValveBiped.Bip01_R_Hand"].translation
    mid_both = 0.5 * (lh + rh)
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("ht_open_both", roots, override_world_mats=w_open)
    sbq.aim_camera((0.0, mid_both.y - 34.0, mid_both.z - 2.0), (0.0, mid_both.y, mid_both.z - 2.5), lens=28.0)
    scene.render.filepath = str(out_dir / "1p_02_handtester_open_both.png")
    bpy.ops.render.render(write_still=True)

    # 3. Hand Tester 握拳特写
    lh_f = w_fist["ValveBiped.Bip01_L_Hand"].translation
    lf21_f = w_fist["ValveBiped.Bip01_L_Finger21"].translation
    mid_f = 0.50 * lh_f + 0.50 * lf21_f
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("ht_fist", roots, override_world_mats=w_fist)
    sbq.aim_camera((mid_f.x - 8.0, mid_f.y - 13.0, mid_f.z - 5.0), (mid_f.x, mid_f.y, mid_f.z - 0.5), lens=38.0)
    scene.render.filepath = str(out_dir / "1p_03_handtester_fist.png")
    bpy.ops.render.render(write_still=True)

    # 4~8. 五把官方武器 @ 91° 水平透视 FOV
    weaps = [
        ("1p_04_fov91_fryingpan", "models/weapons/melee/v_frying_pan.mdl", ("a_idle_01", "idle", "@idle", "a_idle_1")),
        ("1p_05_fov91_shotgun", "models/v_models/v_shotgun_chrome.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_06_fov91_rifle", "models/v_models/v_rifle.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_07_fov91_dual", "models/v_models/v_dual_pistolA.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_08_fov91_katana", "models/weapons/melee/v_katana.mdl", ("a_idle_01", "idle", "@idle", "a_idle_1")),
    ]
    occ_audit = {}
    for tag, w_rel, prefs in weaps:
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        anm = next((a for a in prefs if any(d.name == a for d in mw.mdl.anim_descs)), mw.mdl.anim_descs[0].name)
        w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)

        cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
        lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
        rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
        if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
            cam_p = Vector((0.0, 0.0, 0.0))
        tgt_p = cam_p + Vector((20.0, 0.0, 0.0))
        occ_audit[tag] = count_near_screen_occluders(m1p, w_world, cam_p)

        scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender(f"arm_{tag}", roots, override_world_mats=w_world)
        mw.spawn_to_blender(f"w_{tag}", roots, override_world_mats=w_world, vpk_loader=vpk)
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=91.0)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 9. 真实第三方工坊冻结锁骨 M60（workshop/2867375022.vpk）@ 91° FOV
    ws_m60 = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "2867375022.vpk"
    shot9_path = out_dir / "1p_09_frozen_m60.png"
    assert ws_m60.is_file(), f"Missing workshop frozen-clavicle M60 test VPK: {ws_m60}"
    raw_v, idx_v = read_vpk_index(ws_m60)
    rm = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.mdl"])
    rv = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.vvd"])
    rx = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.dx90.vtx"])
    mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
    anm = next((d.name for d in mw.mdl.anim_descs if "idle" in d.name.lower()), mw.mdl.anim_descs[0].name)
    w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
    cam_p = Vector((0.0, 0.0, 0.0))
    tgt_p = Vector((20.0, 0.0, 0.0))
    occ_audit["reimu_m60_frozen_clavicle"] = count_near_screen_occluders(m1p, w_world, cam_p)
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("arm_reimu_m60", roots, override_world_mats=w_world)
    mw.spawn_to_blender("w_reimu_m60", roots, override_world_mats=w_world, vpk_loader=vpk)
    aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=91.0)
    scene.render.filepath = str(shot9_path)
    bpy.ops.render.render(write_still=True)

    print(f"  [1P Near-Screen Occluder Audit]: {occ_audit}")
    (cfg.QA_DIR / "p5_1p_occluder_audit.json").write_text(json.dumps(occ_audit, indent=2), encoding="utf-8")
    assert all(v == 0 for v in occ_audit.values()), f"Near-screen occluders detected: {occ_audit}"

    del mdl_off, m1p
    print("ALL P5 1P VERIFY RENDERS COMPLETED.")


if __name__ == "__main__":
    main()
