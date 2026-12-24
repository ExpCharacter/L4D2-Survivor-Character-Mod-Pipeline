# -*- coding: utf-8 -*-
"""
P5 Blender 5.3 三维度 Louis 1P 全细节手模验收渲染（9 格 3x3 拼图）：
1. Hand Tester 正面伸掌左手特写（五指自然伸直、10 片蓝美甲、水晶手镯、手腕蝴蝶结与双条物理垂丝带、半透明薄纱泡袖）；
2. Hand Tester 双手伸掌全景（左右对称、完整泡袖内侧手臂皮肤、肩穹顶 |X|=2.45"、双侧不对称手镯与飘带）；
3. Hand Tester 极限握拳特写（指关节平滑折叠、蓝美甲零飞点零拉扯）；
4~8. 真实 91° 水平 FOV 五把官方武器（平底锅 / 铁喷 / M16 / 双持手枪 / 武士刀）；
9. 真实第三方工坊冻结锁骨武器（花骑士灵梦 M60 workshop/2867375022.vpk）@ 91° FOV 零左屏遮挡实测，
   同时定量计算 near_screen_occluder_verts == 0！
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import luotianyi_config as cfg


def run_inside_blender():
    import bpy
    from mathutils import Matrix, Vector
    import luotianyi_qa_helper as qah

    sbq = qah.patch_sbq()
    sys.path.insert(0, str(cfg.SUGAR_8IN1_DIR / "scripts"))
    from config_8in1 import OfficialVpkLoader, read_vpk_index, read_vpk_payload
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    def add_1p_lights(center: Vector, is_viewmodel: bool = False):
        """围绕 1P 手掌/视角布设 3 盏柔和摄影灯，使肤色通透、美甲与水晶手镯高光清晰。"""
        specs = (
            [
                ("Key",  center + Vector((6.0, -14.0, 18.0)),  260.0, 18.0, (1.00, 0.98, 0.96)),
                ("Fill", center + Vector((4.0,  16.0, 10.0)),  150.0, 22.0, (0.90, 0.95, 1.00)),
                ("Rim",  center + Vector((24.0,  0.0, 14.0)),  130.0, 16.0, (0.95, 0.97, 1.00)),
            ]
            if is_viewmodel
            else [
                ("Key",  center + Vector((-12.0, -24.0, 14.0)), 420.0, 20.0, (1.00, 0.98, 0.96)),
                ("Fill", center + Vector((18.0,  -18.0, -8.0)), 220.0, 24.0, (0.90, 0.95, 1.00)),
                ("Rim",  center + Vector((0.0,    20.0, 16.0)), 180.0, 20.0, (0.96, 0.97, 1.00)),
            ]
        )
        for nm, loc, energy, sz, col in specs:
            ld = bpy.data.lights.new(f"L1P_{nm}", type="AREA")
            ld.energy = energy
            ld.size = sz
            ld.color = col
            lo = bpy.data.objects.new(f"L1P_{nm}", ld)
            lo.location = loc
            lo.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)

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

    def extend_world_with_children(m1p, base_world: dict[str, Matrix]) -> dict[str, Matrix]:
        """将 4 根附加 1P 手腕垂丝带物理骨沿父骨 (L/R_Hand) 的动画世界矩阵严格级联，还原游戏内跟随效果。"""
        out = dict(base_world)
        rest_w = m1p.compute_world_mats(m1p.rest_local)
        for b in m1p.mdl.bones:
            if b.name in out:
                continue
            if b.parent_bone_index >= 0:
                pnm = m1p.mdl.bones[b.parent_bone_index].name
                if pnm in out:
                    M_loc_rest = rest_w[pnm].inverted() @ rest_w[b.name]
                    out[b.name] = out[pnm] @ M_loc_rest
                    continue
            out[b.name] = rest_w[b.name].copy()
        return out

    def build_hand_tester_pose(mdl_off, m1p, mode: str) -> dict[str, Matrix]:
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
        return extend_world_with_children(m1p, w_mats)

    def count_near_screen_occluders(m1p, w_world: dict[str, Matrix], cam_p: Vector) -> int:
        rest_w = m1p.compute_world_mats(m1p.rest_local)
        w_ext = extend_world_with_children(m1p, w_world)
        bone_deltas = {
            i: (w_ext[b.name] @ rest_w[b.name].inverted() if b.name in w_ext else Matrix.Identity(4))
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

    out_dir = cfg.QA_DIR / "p5_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    m1p = sbq.CompiledModel(cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_louis")
    roots = [cfg.GAME_REMAKE_DIR]
    vpk = OfficialVpkLoader()

    rm_off = (cfg.REFERENCES_DIR / "official_v_arms_louis_dlc2.mdl").read_bytes()
    mdl_off = MdlV49(ByteIO(rm_off))
    mdl_off.read()

    w_open = build_hand_tester_pose(mdl_off, m1p, "open_spread")
    w_fist = build_hand_tester_pose(mdl_off, m1p, "fist")

    # 1. Hand Tester 伸掌左手特写（10 蓝美甲 + 水晶手镯 + 腕蝴蝶结与双条垂丝带 + 薄纱泡袖）
    lh = w_open["ValveBiped.Bip01_L_Hand"].translation
    lf21 = w_open["ValveBiped.Bip01_L_Finger21"].translation
    mid_l = 0.50 * lh + 0.50 * lf21
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    add_1p_lights(mid_l, is_viewmodel=False)
    m1p.spawn_to_blender("ht_open_palm", roots, override_world_mats=w_open)
    sbq.aim_camera((mid_l.x - 10.0, mid_l.y - 16.0, mid_l.z - 6.0), (mid_l.x - 0.8, mid_l.y + 1.5, mid_l.z - 0.5), lens=36.0)
    scene.render.filepath = str(out_dir / "1p_01_handtester_open_palm.png")
    bpy.ops.render.render(write_still=True)

    # 2. Hand Tester 双手伸掌全景（检查双侧薄纱泡袖/金边/缠绕丝带/手镯/腕结与垂丝带/肩穹顶）
    rh = w_open["ValveBiped.Bip01_R_Hand"].translation
    mid_both = 0.5 * (lh + rh)
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    add_1p_lights(mid_both, is_viewmodel=False)
    m1p.spawn_to_blender("ht_open_both", roots, override_world_mats=w_open)
    sbq.aim_camera((0.0, mid_both.y - 36.0, mid_both.z - 2.0), (0.0, mid_both.y + 3.0, mid_both.z - 2.5), lens=28.0)
    scene.render.filepath = str(out_dir / "1p_02_handtester_open_both.png")
    bpy.ops.render.render(write_still=True)

    # 3. Hand Tester 握拳特写（检验蓝美甲与指关节折弯零拉扯 + 腕结/手镯）
    lh_f = w_fist["ValveBiped.Bip01_L_Hand"].translation
    lf21_f = w_fist["ValveBiped.Bip01_L_Finger21"].translation
    mid_f = 0.50 * lh_f + 0.50 * lf21_f
    scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
    scene.view_settings.view_transform = "Standard"
    add_1p_lights(mid_f, is_viewmodel=False)
    m1p.spawn_to_blender("ht_fist", roots, override_world_mats=w_fist)
    sbq.aim_camera((mid_f.x - 9.0, mid_f.y - 14.5, mid_f.z - 5.5), (mid_f.x - 0.5, mid_f.y + 0.5, mid_f.z - 0.5), lens=36.0)
    scene.render.filepath = str(out_dir / "1p_03_handtester_fist.png")
    bpy.ops.render.render(write_still=True)

    # 4~8. 5 把官方武器 @ 91° FOV
    weaps = [
        ("1p_04_fov91_fryingpan", "models/weapons/melee/v_frying_pan.mdl", ("a_idle_01", "idle", "@idle", "a_idle_1")),
        ("1p_05_fov91_shotgun",   "models/v_models/v_shotgun_chrome.mdl",  ("idle", "@idle", "a_idle_1")),
        ("1p_06_fov91_rifle",     "models/v_models/v_rifle.mdl",           ("idle", "@idle", "a_idle_1")),
        ("1p_07_fov91_dual",      "models/v_models/v_dual_pistolA.mdl",    ("idle", "@idle", "a_idle_1")),
        ("1p_08_fov91_katana",    "models/weapons/melee/v_katana.mdl",     ("a_idle_01", "idle", "@idle", "a_idle_1")),
    ]
    occ_audit = {}
    for tag, w_rel, prefs in weaps:
        _, rm = vpk.read(w_rel)
        _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
        _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        anm = next((a for a in prefs if any(d.name == a for d in mw.mdl.anim_descs)), mw.mdl.anim_descs[0].name)
        w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
        w_ext = extend_world_with_children(m1p, w_world)

        cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
        lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
        rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
        if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
            cam_p = Vector((0.0, 0.0, 0.0))
        tgt_p = cam_p + Vector((20.0, 0.0, 0.0))
        occ_audit[tag] = count_near_screen_occluders(m1p, w_world, cam_p)

        scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        add_1p_lights(cam_p + Vector((14.0, 0.0, -4.0)), is_viewmodel=True)
        m1p.spawn_to_blender(f"arm_{tag}", roots, override_world_mats=w_ext)
        mw.spawn_to_blender(f"w_{tag}", roots, override_world_mats=w_world, vpk_loader=vpk)
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=91.0)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # 9. 第三方冻结锁骨武器（花骑士灵梦 M60）@ 91° FOV
    ws_m60 = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "2867375022.vpk"
    shot9_label = "9. Wrist Bow & Hanging Ribbon Close-Up"
    shot9_path = out_dir / "1p_09_check.png"
    if ws_m60.exists():
        raw_v, idx_v = read_vpk_index(ws_m60)
        rm = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.mdl"])
        rv = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.vvd"])
        rx = read_vpk_payload(ws_m60, raw_v, idx_v["models/v_models/v_m60.dx90.vtx"])
        mw = sbq.CompiledModel.from_bytes(rm, rv, rx)
        anm = next((d.name for d in mw.mdl.anim_descs if "idle" in d.name.lower()), mw.mdl.anim_descs[0].name)
        w_world = sbq.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)
        w_ext = extend_world_with_children(m1p, w_world)
        cam_p = Vector((0.0, 0.0, 0.0))
        tgt_p = Vector((20.0, 0.0, 0.0))
        occ_audit["reimu_m60_frozen_clavicle"] = count_near_screen_occluders(m1p, w_world, cam_p)
        scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        add_1p_lights(cam_p + Vector((14.0, 0.0, -4.0)), is_viewmodel=True)
        m1p.spawn_to_blender("arm_reimu_m60", roots, override_world_mats=w_ext)
        mw.spawn_to_blender("w_reimu_m60", roots, override_world_mats=w_world, vpk_loader=vpk)
        aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=91.0)
        scene.render.filepath = str(shot9_path)
        bpy.ops.render.render(write_still=True)
        shot9_label = f"9. 91 FOV Frozen-Clavicle M60 (occ={occ_audit['reimu_m60_frozen_clavicle']})"
    else:
        scene = sbq.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("1p_wrist_closeup", roots, override_world_mats=w_open)
        sbq.aim_camera((lh.x + 7.5, lh.y - 8.5, lh.z + 5.5), (lh.x - 1.0, lh.y + 1.0, lh.z - 0.5), lens=42.0)
        scene.render.filepath = str(shot9_path)
        bpy.ops.render.render(write_still=True)

    print(f"  [1P Near-Screen Occluder Audit]: {occ_audit}")
    (cfg.QA_DIR / "p5_1p_occluder_audit.json").write_text(json.dumps(occ_audit, indent=2), encoding="utf-8")
    (out_dir / "shot9_label.txt").write_text(shot9_label, encoding="utf-8")
    assert all(v == 0 for v in occ_audit.values()), f"Near-screen occluders detected: {occ_audit}"
    print("P5_1P_VERIFY_RENDER_OK")


def stitch_grid():
    from PIL import Image, ImageDraw
    out_dir = cfg.QA_DIR / "p5_renders"
    shot9_label = (out_dir / "shot9_label.txt").read_text(encoding="utf-8").strip()
    items = [
        ("1p_01_handtester_open_palm.png", "1. Hand Tester Open Palm (L - Nails/Bracelet/Ribbon)"),
        ("1p_02_handtester_open_both.png", "2. Hand Tester Open Both (Puff Sleeve & Domes)"),
        ("1p_03_handtester_fist.png",      "3. Hand Tester Fist (L)"),
        ("1p_04_fov91_fryingpan.png",      "4. 91 FOV Frying Pan"),
        ("1p_05_fov91_shotgun.png",        "5. 91 FOV Chrome Shotgun"),
        ("1p_06_fov91_rifle.png",          "6. 91 FOV M16 Rifle"),
        ("1p_07_fov91_dual.png",           "7. 91 FOV Dual Pistols"),
        ("1p_08_fov91_katana.png",         "8. 91 FOV Katana"),
        ("1p_09_check.png",                shot9_label),
    ]
    tw, th, hh = 720, 480, 32
    grid = Image.new("RGB", (tw * 3, (th + hh) * 3), (18, 20, 26))
    dr = ImageDraw.Draw(grid)
    for idx, (fn, label) in enumerate(items):
        r, c = idx // 3, idx % 3
        x0, y0 = c * tw, r * (th + hh)
        dr.rectangle([x0, y0, x0 + tw, y0 + hh], fill=(26, 28, 38))
        dr.text((x0 + 12, y0 + 9), label, fill=(238, 232, 255))
        im = Image.open(out_dir / fn).convert("RGB")
        grid.paste(im, (x0, y0 + hh))
    out_p = cfg.QA_DIR / "p5_1p_verify.png"
    grid.save(out_p)
    print(f"  Saved 3x3 1P Verify Grid -> {out_p}")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        run_inside_blender()
    else:
        cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio", "--python", str(Path(__file__).resolve()), "--", "--blender"]
        print(f"Launching Blender 5.3 P5 1P Arms Verify: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(res.stdout[-2500:])
        if res.returncode != 0 or "P5_1P_VERIFY_RENDER_OK" not in res.stdout:
            print(res.stderr[-2500:])
            raise RuntimeError(f"Blender P5 render failed (rc={res.returncode})")
        stitch_grid()
        print("=== P5 1P ARMS VERIFY COMPLETED ===")
