# -*- coding: utf-8 -*-
"""
通用示例预览 4：1P 第一人称手模 91° FOV 多武器 + 伸掌/极限掌屈腕部防反撬 + 可选第三方武器扫描预览。

适用场景：修改 1P 手模、腕部防反撬权重、指蹼/虎口或宽袖前，先出游戏内 91° 透视 FOV 与手部极限动作等价预览图。

用法：
    python preview_1p_arms_fov91_and_wrist.py --input <game_dir_or_vpk> --role zoey --out <out_dir>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _preview_common as pc  # noqa: E402


def _build_hand_pose(mdl_off, mode: str, qrk) -> dict:
    from mathutils import Vector

    w_mats = {}
    for b in mdl_off.bones:
        rx, ry, rz = float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2])
        if mode == "open_spread":
            if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                rz = 0.0 if (b.name.endswith("1") or b.name.endswith("2")) else rz * 0.20
            elif "_Finger01" in b.name:
                rz = 0.0
                ry = 0.0
            elif "_Finger02" in b.name:
                rz = 0.0
        elif mode == "fist_flex":
            if b.name.endswith("_Hand"):
                rz += math.radians(-45.0)
            elif "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
                rz += math.radians(-34.0 if b.name.endswith("1") else (-30.0 if b.name.endswith("2") else -26.0))
            elif "_Finger01" in b.name:
                rz += math.radians(-22.0)
            elif "_Finger02" in b.name:
                rz += math.radians(-24.0)
        q_b = qrk.smd_euler_to_quat(rx, ry, rz)
        M_f = q_b.to_matrix().to_4x4()
        M_f.translation = Vector(b.position)
        if b.parent_bone_index >= 0:
            M_f = w_mats[mdl_off.bones[b.parent_bone_index].name] @ M_f
        w_mats[b.name] = M_f
    return w_mats


def _count_near_screen_occluders(m1p, w_world: dict, cam_p) -> int:
    from mathutils import Matrix, Vector

    rest_w = m1p.compute_world_mats(m1p.rest_local)
    bone_deltas = {
        i: (w_world[b.name] @ rest_w[b.name].inverted() if b.name in w_world else Matrix.Identity(4))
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
        if 0.1 < rel.x < 4.5 and abs(rel.y) < rel.x * tan_h * 0.80 and abs(rel.z) < rel.x * tan_v * 0.85:
            occ += 1
    return occ


def render_in_blender(input_path: Path, role: str, out_dir: Path, fov_deg: float = 91.0) -> None:
    import bpy
    from mathutils import Vector
    import qa_render_kit as qrk
    import rig_pose_kit as rpk
    from config_8in1 import OfficialVpkLoader
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    out_dir.mkdir(parents=True, exist_ok=True)
    _, arms_rel = pc.resolve_role_paths(role)
    vpk = OfficialVpkLoader()
    _, _, _, off_meta = rpk.load_official_59_arms_zup()
    mdl_off = MdlV49(ByteIO(off_meta["raw_mdl_bytes"]))
    mdl_off.read()
    w_open = _build_hand_pose(mdl_off, "open_spread", qrk)
    w_flex = _build_hand_pose(mdl_off, "fist_flex", qrk)
    occ_audit = {}

    with pc.open_model_root(input_path) as root:
        m1p = qrk.CompiledModel((root / arms_rel).with_suffix(""))
        roots = [root]

        # 1) 伸掌左手特写（指蹼与虎口）
        lh = w_open["ValveBiped.Bip01_L_Hand"].translation
        lf21 = w_open["ValveBiped.Bip01_L_Finger21"].translation
        mid_l = 0.50 * lh + 0.50 * lf21
        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("ht_open", roots, override_world_mats=w_open)
        qrk.aim_camera((mid_l.x - 10.0, mid_l.y - 16.0, mid_l.z - 5.5), (mid_l.x, mid_l.y, mid_l.z - 0.5), lens=38.0)
        scene.render.filepath = str(out_dir / "01_open_palm.png")
        bpy.ops.render.render(write_still=True)

        # 2) 握拳 + 极限掌屈腕部特写（§6.3 防反撬）
        lh_f = w_flex["ValveBiped.Bip01_L_Hand"].translation
        lfa_f = w_flex["ValveBiped.Bip01_L_Forearm"].translation
        mid_f = 0.72 * lh_f + 0.28 * lfa_f
        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
        scene.view_settings.view_transform = "Standard"
        m1p.spawn_to_blender("ht_flex", roots, override_world_mats=w_flex)
        qrk.aim_camera((mid_f.x - 12.0, mid_f.y - 15.0, mid_f.z - 3.0), (mid_f.x, mid_f.y, mid_f.z - 0.5), lens=38.0)
        scene.render.filepath = str(out_dir / "02_wrist_fist_flex.png")
        bpy.ops.render.render(write_still=True)

        # 3~6) 四把代表性官方武器 @ 91° 水平透视 FOV
        weaps = [
            ("03_fov91_pan",     "models/weapons/melee/v_frying_pan.mdl", ("a_idle", "a_idle_01", "idle", "@idle")),
            ("04_fov91_shotgun", "models/v_models/v_shotgun_chrome.mdl",  ("idle", "@idle", "a_idle_1")),
            ("05_fov91_rifle",   "models/v_models/v_rifle.mdl",           ("idle", "@idle", "a_idle_1")),
            ("06_fov91_dual",    "models/v_models/v_dual_pistolA.mdl",    ("a_idle_1", "idle", "@idle")),
        ]
        for tag, w_rel, prefs in weaps:
            _, rm = vpk.read(w_rel)
            _, rv = vpk.read(w_rel.replace(".mdl", ".vvd"))
            _, rx = vpk.read(w_rel.replace(".mdl", ".dx90.vtx"))
            mw = qrk.CompiledModel.from_bytes(rm, rv, rx)
            valid_anms = [d.name for d in mw.mdl.anim_descs if not (int(d.flags) & 0x0004)]
            anm = next((a for a in prefs if a in valid_anms), valid_anms[0])
            w_world = qrk.decode_viewmodel_anim_world(mw.mdl, rm, anm, frame=0)

            cam_p = w_world["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_world else Vector((0.0, 0.0, 0.0))
            lh_p = w_world["ValveBiped.Bip01_L_Hand"].translation
            rh_p = w_world["ValveBiped.Bip01_R_Hand"].translation
            if abs(cam_p.z - 0.5 * (lh_p.z + rh_p.z)) > 25.0:
                cam_p = Vector((0.0, 0.0, 0.0))
            tgt_p = cam_p + Vector((20.0, 0.0, 0.0))
            occ_audit[tag] = _count_near_screen_occluders(m1p, w_world, cam_p)

            scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.13, 0.16, 0.21), samples=16)
            scene.view_settings.view_transform = "Standard"
            m1p.spawn_to_blender(f"arm_{tag}", roots, override_world_mats=w_world)
            mw.spawn_to_blender(f"w_{tag}", roots, override_world_mats=w_world, vpk_loader=vpk)
            qrk.aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (tgt_p.x, tgt_p.y, tgt_p.z), fov_deg=fov_deg)
            scene.render.filepath = str(out_dir / f"{tag}.png")
            bpy.ops.render.render(write_still=True)

        del m1p
    del mdl_off
    (out_dir / "1p_occluder_audit.json").write_text(json.dumps(occ_audit, indent=2), encoding="utf-8")
    print(f"[Preview 1P Arms] Rendered 6 panels, occluders={occ_audit}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="1P view arms 91deg FOV weapons & wrist flexion preview")
    ap.add_argument("--input", required=True, help="Compiled game dir or .vpk file")
    ap.add_argument("--role", default="zoey", help="Survivor role key")
    ap.add_argument("--fov", type=float, default=91.0, help="Horizontal FOV in degrees (default: 91.0)")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--blender", default=None, help="Optional explicit Blender executable path")
    ap.add_argument("--in-blender", action="store_true", help="Internal flag when running inside Blender")
    args = ap.parse_args(argv)

    out_dir = Path(args.out).resolve()
    if args.in_blender:
        render_in_blender(Path(args.input), args.role, out_dir, fov_deg=args.fov)
        return

    pc.launch_blender_script(
        Path(__file__).resolve(),
        ["--in-blender", "--input", str(Path(args.input).resolve()), "--role", args.role, "--fov", str(args.fov), "--out", str(out_dir)],
        blender_exe=Path(args.blender) if args.blender else None,
    )
    import qa_render_kit as qrk

    panels = [
        (out_dir / "01_open_palm.png", "1. Open Palm (Webbing & Fingers)"),
        (out_dir / "02_wrist_fist_flex.png", "2. Fist + Wrist Flexion (S6.3)"),
        (out_dir / "03_fov91_pan.png", f"3. Pan @ {args.fov:.0f}deg FOV"),
        (out_dir / "04_fov91_shotgun.png", f"4. Shotgun @ {args.fov:.0f}deg FOV"),
        (out_dir / "05_fov91_rifle.png", f"5. Rifle @ {args.fov:.0f}deg FOV"),
        (out_dir / "06_fov91_dual.png", f"6. Dual Pistols @ {args.fov:.0f}deg FOV"),
    ]
    grid_path = out_dir / "preview_1p_arms_grid.png"
    qrk.stitch_grid(panels, grid_path, cols=3, cell_size=(720, 480))
    print(f"[Preview 1P Arms] Grid saved: {grid_path}")


if __name__ == "__main__":
    main()
