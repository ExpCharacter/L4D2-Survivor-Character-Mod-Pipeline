# -*- coding: utf-8 -*-
"""
通用示例预览 2：44" 高机位亮红大腿多蹲姿护裙 VRD + 侧面鞋底接地等价预览。

适用场景：修改护裙 VRD、裙身权重或双骨足部 IK 前，先在 44" 高机位俯视 + 亮红皮肤对比下锁定穿模与陷地位置。

用法：
    python preview_3p_skirt_and_foot_ik.py --input <game_dir_or_vpk> --role zoey --skin-mats body,skin --out <out_dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _preview_common as pc  # noqa: E402


def _tint_skin_red(objs, skin_keywords: tuple[str, ...]) -> None:
    for o in objs:
        if o.type != "MESH":
            continue
        for slot in o.material_slots:
            bm = slot.material
            if bm is None or not bm.use_nodes:
                continue
            nm = bm.name.lower()
            if any(nm == k or nm.endswith(f"_{k}") or nm.startswith(f"{k}_") for k in skin_keywords):
                bs = bm.node_tree.nodes.get("Principled BSDF")
                if bs is not None:
                    for lk in list(bs.inputs["Base Color"].links):
                        bm.node_tree.links.remove(lk)
                    bs.inputs["Base Color"].default_value = (1.0, 0.05, 0.05, 1.0)


def render_in_blender(
    input_path: Path,
    role: str,
    out_dir: Path,
    skin_mats: tuple[str, ...],
    size: int = 600,
) -> None:
    import bpy
    import foot_ik_kit as rtk
    import qa_render_kit as qrk
    from config_8in1 import OfficialVpkLoader

    out_dir.mkdir(parents=True, exist_ok=True)
    mdl_rel, _ = pc.resolve_role_paths(role)
    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)

    with pc.open_model_root(input_path) as root:
        mdl_stem = (root / mdl_rel).with_suffix("")
        m3p = qrk.CompiledModel(mdl_stem)
        pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
        rig_sim = rtk.ModRigSim(
            f"skirt_{role}",
            mdl_stem.with_suffix(".mdl").read_bytes(),
            mdl_stem.with_suffix(".vvd").read_bytes(),
        )
        roots = [root]

        shots = [
            ("01_calm_pan",        "@Idle_Calm_Frying_Pan",                   0,  (0.0,   pel_y - 120.0, 34.0), (0.0, pel_y,       32.0), 48.0, False),
            ("02_crouch_rifle",    "a_TeenAngst_AimMatrix_Rifle_Crouching",   4,  (18.0,  pel_y - 44.0,  44.0), (0.0, pel_y - 2.0, 22.0), 54.0, True),
            ("03_crouch_shotgun",  "a_TeenAngst_AimMatrix_Shotgun_Crouching", 4,  (26.0,  pel_y - 40.0,  44.0), (0.0, pel_y - 2.0, 22.0), 54.0, True),
            ("04_crouch_pistol",   "a_TeenAngst_AimMatrix_Pistol_Crouching",  4,  (24.0,  pel_y - 38.0,  44.0), (0.0, pel_y - 3.0, 20.0), 54.0, True),
            ("05_crouchwalk_n",    "a_CrouchWalk_RifleN",                     0,  (22.0,  pel_y - 42.0,  44.0), (0.0, pel_y - 2.0, 22.0), 54.0, True),
            ("06_foot_ik_side",    "a_TeenAngst_AimMatrix_Rifle_Crouching",   4,  (66.0,  pel_y - 12.0,  12.0), (0.0, pel_y + 4.0,  9.0), 42.0, False),
        ]

        for tag, anm, fr, loc, tgt, lens, red_leg in shots:
            scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.14, 0.16, 0.21), samples=16)
            scene.view_settings.view_transform = "Standard"
            qrk.add_studio_fill(28.0)
            qrk.add_ground_grid(80.0, 0.0)
            pose, _ = pc.eval_pose_dict(rig_sim, anim_lib, anm, fr)
            objs = m3p.spawn_to_blender(f"sk_{tag}", roots, local_pose=pose)
            if red_leg:
                _tint_skin_red(objs, skin_mats)
            qrk.aim_camera(loc, tgt, lens=lens)
            scene.render.filepath = str(out_dir / f"{tag}.png")
            bpy.ops.render.render(write_still=True)

        del m3p, rig_sim
    print(f"[Preview Skirt & Foot IK] Rendered 6 panels to {out_dir}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="High-angle red-thigh skirt VRD & foot IK grounding preview")
    ap.add_argument("--input", required=True, help="Compiled game dir or .vpk file")
    ap.add_argument("--role", default="zoey", help="Survivor role key")
    ap.add_argument("--skin-mats", default="body,skin,body_skin", help="Comma-separated base skin material names to tint red")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--size", type=int, default=600, help="Square panel size in px")
    ap.add_argument("--blender", default=None, help="Optional explicit Blender executable path")
    ap.add_argument("--in-blender", action="store_true", help="Internal flag when running inside Blender")
    args = ap.parse_args(argv)

    out_dir = Path(args.out).resolve()
    skin_mats = tuple(x.strip().lower() for x in args.skin_mats.split(",") if x.strip())
    if args.in_blender:
        render_in_blender(Path(args.input), args.role, out_dir, skin_mats=skin_mats, size=args.size)
        return

    pc.launch_blender_script(
        Path(__file__).resolve(),
        [
            "--in-blender", "--input", str(Path(args.input).resolve()),
            "--role", args.role, "--skin-mats", ",".join(skin_mats),
            "--out", str(out_dir), "--size", str(args.size),
        ],
        blender_exe=Path(args.blender) if args.blender else None,
    )
    import qa_render_kit as qrk

    panels = [
        (out_dir / "01_calm_pan.png", "1. Calm_Pan Rest"),
        (out_dir / "02_crouch_rifle.png", "2. Rifle Crouch (44\" Red Thigh)"),
        (out_dir / "03_crouch_shotgun.png", "3. Shotgun Crouch (44\" Red Thigh)"),
        (out_dir / "04_crouch_pistol.png", "4. Pistol Crouch (44\" Red Thigh)"),
        (out_dir / "05_crouchwalk_n.png", "5. CrouchWalkN (44\" Red Thigh)"),
        (out_dir / "06_foot_ik_side.png", "6. Crouch Foot Grounding Side"),
    ]
    grid_path = out_dir / "preview_3p_skirt_and_foot_ik_grid.png"
    qrk.stitch_grid(panels, grid_path, cols=3, cell_size=(args.size, args.size))
    print(f"[Preview Skirt & Foot IK] Grid saved: {grid_path}")


if __name__ == "__main__":
    main()
