# -*- coding: utf-8 -*-
"""
P5 Blender 5.x 1P 手模双重视觉实拍验收（12 格 4x3 拼图 · 显式 PERSP 透视相机）：
  1. Hand Tester 左手伸掌手背+七分和风袖口+5片粉色美甲特写
  2. Hand Tester 双手伸掌正面全景（双肩穹顶 |X|=2.45" + 上臂轻纱/红绳小花 + 七分袖口 + 十指对称）
  3. Hand Tester 左手握拳掌心斜特写（验证虎口/指节折弯/美甲/露腕衔接零穿帮）
  4~11. 真实 91° 水平 FOV 八把官方武器（平底锅 / 铁喷 / 连喷 / M16 / 双枪 / 武士刀 / 军狙 / 冲锋枪）
  12. 真实 91° 水平 FOV 第三方冻结锁骨武器（花骑士灵梦 M60 workshop/2867375022.vpk）
  + 全武器（跳过 look_* / *_layer / DELTA 0x0004 叠加层）定量扫描 near_screen_occluders == 0！
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg


def run_inside_blender() -> None:
    import bpy
    from mathutils import Matrix, Vector
    import qa_helper as qah

    sbq = qah.patch_sbq()
    sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
    from config_8in1 import OfficialVpkLoader, read_vpk_index, read_vpk_payload
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    def aim_camera_persp(loc, target, lens: float = 38.0):
        cam_data = bpy.data.cameras.new("CamPersp")
        cam_data.type = "PERSP"
        cam_data.lens = float(lens)
        cam_data.clip_start = 0.1
        cam_data.clip_end = 1000.0
        cam = bpy.data.objects.new("CamPersp", cam_data)
        cam.location = Vector(loc)
        cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(cam)
        bpy.context.scene.camera = cam
        return cam

    def aim_camera_fov(loc, target, fov_deg: float = 91.0):
        cam_data = bpy.data.cameras.new("CamFOV")
        cam_data.type = "PERSP"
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

    def is_overlay_anim(desc) -> bool:
        nm = str(desc.name).lower()
        flags = int(getattr(desc, "flags", 0))
        if flags & 0x0004:  # STUDIO_DELTA
            return True
        if nm.startswith("look_") or "_layer" in nm or "delta" in nm or nm.startswith("layer_"):
            return True
        return False

    def pick_main_anim(mw, prefs: tuple[str, ...]) -> str:
        non_ov = [d for d in mw.mdl.anim_descs if not is_overlay_anim(d)]
        pool = non_ov if non_ov else list(mw.mdl.anim_descs)
        for p in prefs:
            for d in pool:
                if d.name == p:
                    return d.name
        for d in pool:
            if "idle" in d.name.lower():
                return d.name
        return pool[0].name

    def count_near_screen_occluders(m1p, w_world: dict[str, Matrix], cam_p: Vector) -> int:
        rest_w = m1p.compute_world_mats(m1p.rest_local)
        w_cur: dict[str, Matrix] = {}
        for b in m1p.mdl.bones:
            if b.name in w_world:
                w_cur[b.name] = w_world[b.name].copy()
            else:
                pos, q = m1p.rest_local[b.name]
                m_loc = q.to_matrix().to_4x4()
                m_loc.translation = pos
                if b.parent_bone_index >= 0:
                    w_cur[b.name] = w_cur[m1p.mdl.bones[b.parent_bone_index].name] @ m_loc
                else:
                    w_cur[b.name] = m_loc
        bone_deltas = {
            i: (w_cur[b.name] @ rest_w[b.name].inverted())
            for i, b in enumerate(m1p.mdl.bones)
        }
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
                    p_out += w * (bone_deltas[int(vd["bone_id"][vi, k])] @ v0)
            rel = p_out - cam_p
            if 0.1 < rel.x < 4.5:
                if abs(rel.y) < rel.x * tan_h * 0.80 and abs(rel.z) < rel.x * tan_v * 0.85:
                    occ += 1
        return occ

    out_dir = cfg.QA_SINGLE_DIR / "p5_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    m1p = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_zoey")
    roots = [cfg.GAME_REMAKE_DIR]
    vpk = OfficialVpkLoader()

    # 读取标准 Z-up 59 骨官方基线用于 Hand Tester 驱动
    _, rm_off = vpk.read("models/weapons/arms/v_arms_mechanic_new.mdl")
    mdl_off = MdlV49(ByteIO(rm_off))
    mdl_off.read()

    w_open = build_hand_tester_pose(mdl_off, "open_spread")
    w_fist = build_hand_tester_pose(mdl_off, "fist")

    # 1. Hand Tester 左手伸掌手背+七分和风袖口+5片美甲特写 (Z-up: +X 左, -Y 前, +Z 上)
    lh = w_open["ValveBiped.Bip01_L_Hand"].translation
    lfa = w_open["ValveBiped.Bip01_L_Forearm"].translation
    lf21 = w_open["ValveBiped.Bip01_L_Finger21"].translation
    mid_l = 0.55 * lh + 0.45 * lf21
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("ht_open_palm", roots, override_world_mats=w_open)
    aim_camera_persp((mid_l.x + 12.5, mid_l.y - 11.5, mid_l.z + 3.5), (mid_l.x - 0.8, mid_l.y, mid_l.z + 1.5), lens=38.0)
    scene.render.filepath = str(out_dir / "1p_01_handtester_open_palm.png")
    bpy.ops.render.render(write_still=True)

    # 2. Hand Tester 双手伸掌正面全景（含肩穹顶、上臂轻纱/红绳花、七分和风袖口与十指对称）
    rh = w_open["ValveBiped.Bip01_R_Hand"].translation
    lua = w_open["ValveBiped.Bip01_L_UpperArm"].translation
    mid_both = 0.5 * (lh + rh)
    z_center = 0.5 * (mid_both.z + lua.z) - 1.5
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("ht_open_both", roots, override_world_mats=w_open)
    aim_camera_persp((0.0, mid_both.y - 44.0, z_center + 2.0), (0.0, mid_both.y, z_center), lens=32.0)
    scene.render.filepath = str(out_dir / "1p_02_handtester_open_both.png")
    bpy.ops.render.render(write_still=True)

    # 3. Hand Tester 左手极限握拳掌心斜内特写
    lh_f = w_fist["ValveBiped.Bip01_L_Hand"].translation
    lf21_f = w_fist["ValveBiped.Bip01_L_Finger21"].translation
    mid_f = 0.55 * lh_f + 0.45 * lf21_f
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("ht_fist", roots, override_world_mats=w_fist)
    aim_camera_persp((mid_f.x - 11.5, mid_f.y - 12.0, mid_f.z + 2.0), (mid_f.x, mid_f.y, mid_f.z + 1.0), lens=38.0)
    scene.render.filepath = str(out_dir / "1p_03_handtester_fist.png")
    bpy.ops.render.render(write_still=True)

    # 4~11. 8 把官方武器 @ 91° FOV
    weaps = [
        ("1p_04_fov91_fryingpan", "models/weapons/melee/v_frying_pan.mdl", ("a_idle_01", "idle", "@idle", "a_idle_1")),
        ("1p_05_fov91_shotgun", "models/v_models/v_shotgun_chrome.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_06_fov91_autoshot", "models/v_models/v_autoshotgun.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_07_fov91_rifle", "models/v_models/v_rifle.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_08_fov91_dual", "models/v_models/v_pistolA.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_09_fov91_katana", "models/weapons/melee/v_katana.mdl", ("a_idle_01", "idle", "@idle", "a_idle_1")),
        ("1p_10_fov91_sniper", "models/v_models/v_sniper_military.mdl", ("idle", "@idle", "a_idle_1")),
        ("1p_11_fov91_smg", "models/v_models/v_smg.mdl", ("idle", "@idle", "a_idle_1")),
    ]
    occ_audit = {}
    for tag, w_rel, prefs in weaps:
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        anm = pick_main_anim(mw, prefs)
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

    # 12. 第三方冻结锁骨武器（花骑士灵梦 M60 workshop/2867375022.vpk）@ 91° FOV
    ws_m60 = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "2867375022.vpk"
    assert ws_m60.is_file(), f"Missing frozen-clavicle M60 workshop VPK: {ws_m60}"
    raw_v, idx_v = read_vpk_index(ws_m60)
    rm = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.mdl"])
    rv = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.vvd"])
    rx = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.dx90.vtx"])
    mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
    anm = pick_main_anim(mw, ("idle", "@idle", "a_idle_1"))
    w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
    cam_p = Vector((0.0, 0.0, 0.0))
    tgt_p = Vector((20.0, 0.0, 0.0))
    occ_audit["reimu_m60_frozen_clavicle"] = count_near_screen_occluders(m1p, w_world, cam_p)
    # 顺带遍历 M60 所有非叠加层动画首帧做近屏遮挡硬扫
    m60_all_occ = {}
    for d in mw.mdl.anim_descs:
        if is_overlay_anim(d):
            continue
        ww_d = sbq.decode_viewmodel_anim_world(mw.mdl, rm, d.name, frame=0)
        m60_all_occ[d.name] = count_near_screen_occluders(m1p, ww_d, cam_p)
    occ_audit["reimu_m60_all_non_overlay_max"] = max(m60_all_occ.values()) if m60_all_occ else 0

    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender("arm_reimu_m60", roots, override_world_mats=w_world)
    mw.spawn_to_blender("w_reimu_m60", roots, override_world_mats=w_world, vpk_loader=vpk)
    aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=91.0)
    scene.render.filepath = str(out_dir / "1p_12_fov91_frozen_m60.png")
    bpy.ops.render.render(write_still=True)

    print(f"  [1P Near-Screen Occluder Audit]: {occ_audit}")
    (cfg.QA_SINGLE_DIR / "p5_1p_occluder_audit.json").write_text(
        json.dumps({"summary": occ_audit, "m60_per_anim": m60_all_occ}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    assert all(v == 0 for v in occ_audit.values()), f"Near-screen occluders detected: {occ_audit}"
    print("P5_1P_VERIFY_RENDER_OK")


def stitch_grid() -> None:
    from PIL import Image, ImageDraw
    out_dir = cfg.QA_SINGLE_DIR / "p5_renders"
    occ = json.loads((cfg.QA_SINGLE_DIR / "p5_1p_occluder_audit.json").read_text(encoding="utf-8"))["summary"]
    items = [
        ("1p_01_handtester_open_palm.png", "1. Hand Tester Open Palm L (Nails + 1P-A Cuff)"),
        ("1p_02_handtester_open_both.png", "2. Hand Tester Open Both (Domes |X|=2.45\" + Sleeve)"),
        ("1p_03_handtester_fist.png", "3. Hand Tester Fist L (Palm / Thumb / Cuff)"),
        ("1p_04_fov91_fryingpan.png", f"4. 91 FOV Frying Pan (occ={occ['1p_04_fov91_fryingpan']})"),
        ("1p_05_fov91_shotgun.png", f"5. 91 FOV Chrome Shotgun (occ={occ['1p_05_fov91_shotgun']})"),
        ("1p_06_fov91_autoshot.png", f"6. 91 FOV Auto Shotgun (occ={occ['1p_06_fov91_autoshot']})"),
        ("1p_07_fov91_rifle.png", f"7. 91 FOV M16 Rifle (occ={occ['1p_07_fov91_rifle']})"),
        ("1p_08_fov91_dual.png", f"8. 91 FOV Pistol (occ={occ['1p_08_fov91_dual']})"),
        ("1p_09_fov91_katana.png", f"9. 91 FOV Katana (occ={occ['1p_09_fov91_katana']})"),
        ("1p_10_fov91_sniper.png", f"10. 91 FOV Military Sniper (occ={occ['1p_10_fov91_sniper']})"),
        ("1p_11_fov91_smg.png", f"11. 91 FOV SMG (occ={occ['1p_11_fov91_smg']})"),
        ("1p_12_fov91_frozen_m60.png", f"12. 91 FOV Frozen-Clavicle M60 (occ={occ['reimu_m60_frozen_clavicle']})"),
    ]
    tw, th, hh = 720, 480, 32
    grid = Image.new("RGB", (tw * 4, (th + hh) * 3), (18, 20, 26))
    dr = ImageDraw.Draw(grid)
    for idx, (fn, label) in enumerate(items):
        r, c = idx // 4, idx % 4
        x0, y0 = c * tw, r * (th + hh)
        dr.rectangle([x0, y0, x0 + tw, y0 + hh], fill=(26, 28, 38))
        dr.text((x0 + 12, y0 + 9), label, fill=(238, 232, 255))
        im = Image.open(out_dir / fn).convert("RGB")
        grid.paste(im, (x0, y0 + hh))
    out_p = cfg.QA_SINGLE_DIR / "p5_1p_qa_grid.png"
    grid.save(out_p)
    print(f"  Saved 4x3 1P QA Grid -> {out_p}")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        run_inside_blender()
    else:
        cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio", "--python", str(Path(__file__).resolve()), "--", "--blender"]
        print(f"Launching Blender 5.x P5 1P 12-Shot QA: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(res.stdout[-2500:])
        if res.returncode != 0 or "P5_1P_VERIFY_RENDER_OK" not in res.stdout:
            print(res.stderr[-2500:])
            raise RuntimeError(f"Blender P5 render failed (rc={res.returncode})")
        stitch_grid()
        print("=== P5 1P ARMS VISUAL QA COMPLETED ===")
