# -*- coding: utf-8 -*-
"""
通用示例预览 1：3P 站姿中轴、12° 扭腰、官方近战掌心握持（EF_BONEMERGE）与 3/4/5 槽腰背挂点等价预览。

适用场景：修改站姿/脊柱、躯干权重、11 根武器骨或 31 挂点前，先出游戏内 1:1 等价预览图确认问题位置。

用法（宿主机 Python 一键自动调起 Blender + 拼图）：
    python preview_3p_posture_and_weapons.py --input <game_dir_or_vpk> --role zoey --out <out_dir>
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _preview_common as pc  # noqa: E402


def _load_official_prop(vpk, tmp_dir: Path, mdl_rel: str, qrk):
    base = Path(mdl_rel).with_suffix("")
    for ext in (".mdl", ".vvd", ".dx90.vtx"):
        p_rel = str(base).replace("\\", "/") + ext
        _, b = vpk.read(p_rel)
        dst = tmp_dir / p_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b)
    return qrk.CompiledModel(tmp_dir / base)


def _spawn_prop_at_matrix(vpk, tmp_dir: Path, mdl_rel: str, tag: str, mat_world, rgba, qrk):
    import bpy

    cm = _load_official_prop(vpk, tmp_dir, mdl_rel, qrk)
    objs = cm.spawn_to_blender(tag, [tmp_dir])
    mat = bpy.data.materials.new(name=f"prop_{tag}")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = rgba
    bs.inputs["Roughness"].default_value = 0.42
    for o in objs:
        o.matrix_world = mat_world @ o.matrix_world
        o.data.materials.clear()
        o.data.materials.append(mat)
    return objs


def _spawn_bonemerged_weapon(vpk, tmp_dir: Path, mdl_rel: str, tag: str, char_res, b2i, rgba, qrk):
    import bpy
    from mathutils import Matrix

    cm = _load_official_prop(vpk, tmp_dir, mdl_rel, qrk)
    w_bones = cm.mdl.bones
    w_world = {}
    for bi, b in enumerate(w_bones):
        if b.name in b2i:
            w_world[bi] = Matrix([list(r) for r in char_res["world"][b2i[b.name]]])
        else:
            p_loc, q_loc = cm.rest_local[b.name]
            M_loc = Matrix.Translation(p_loc) @ q_loc.to_matrix().to_4x4()
            par = int(b.parent_bone_index)
            w_world[bi] = (w_world[par] @ M_loc) if (par >= 0 and par in w_world) else M_loc

    local_pose = {}
    for bi, b in enumerate(w_bones):
        par = int(b.parent_bone_index)
        M_loc = (w_world[par].inverted() @ w_world[bi]) if (par >= 0 and par in w_world) else w_world[bi]
        t, q, _ = M_loc.decompose()
        local_pose[b.name] = (t, q)

    objs = cm.spawn_to_blender(tag, [tmp_dir], local_pose=local_pose)
    mat = bpy.data.materials.new(name=f"wpn_{tag}")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = rgba
    bs.inputs["Roughness"].default_value = 0.38
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)
    return objs


def render_in_blender(input_path: Path, role: str, out_dir: Path, size: int = 600) -> None:
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector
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
            f"preview_{role}",
            mdl_stem.with_suffix(".mdl").read_bytes(),
            mdl_stem.with_suffix(".vvd").read_bytes(),
        )
        b2i = {b.name: i for i, b in enumerate(rig_sim.bones)}
        roots = [root]

        pose_pan, res_pan = pc.eval_pose_dict(rig_sim, anim_lib, "@Idle_Calm_Frying_Pan", 0)
        pose_pis, _ = pc.eval_pose_dict(rig_sim, anim_lib, "a_TeenAngst_AimMatrix_Pistol_Standing_Calm", 4)
        pose_walk, _ = pc.eval_pose_dict(rig_sim, anim_lib, "a_WalkN_Rifle", 8)
        pose_fry, res_fry = pc.eval_pose_dict(rig_sim, anim_lib, "@Idle_Standing_fry_pan", 0)
        pose_bat, res_bat = pc.eval_pose_dict(rig_sim, anim_lib, "@idle_standing_bat", 0)

        # 1) Calm_Pan 正面站姿
        scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_studio_fill(34.0)
        qrk.add_ground_grid(80.0, 0.0)
        m3p.spawn_to_blender("pan", roots, local_pose=pose_pan)
        qrk.aim_camera((0.0, pel_y - 128.0, 34.0), (0.0, pel_y, 33.0), lens=48.0)
        scene.render.filepath = str(out_dir / "01_calm_pan.png")
        bpy.ops.render.render(write_still=True)

        # 2) Calm_Pistol 12° 扭腰近景（手臂沿用 Calm_Pan 垂体侧防遮挡）
        pose_waist = dict(pose_pis)
        for bnm in list(pose_waist.keys()):
            if any(k in bnm for k in ("_Clavicle", "_UpperArm", "_Forearm", "_Hand", "_Finger")):
                pose_waist[bnm] = pose_pan[bnm]
        scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_studio_fill(42.0)
        m3p.spawn_to_blender("waist", roots, local_pose=pose_waist)
        qrk.aim_camera((0.0, pel_y - 46.0, 44.0), (0.0, pel_y - 1.0, 42.5), lens=58.0)
        scene.render.filepath = str(out_dir / "02_calm_pistol_waist.png")
        bpy.ops.render.render(write_still=True)

        # 3) WalkN_Rifle 肩窝/衣领正面
        scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_studio_fill(46.0)
        qrk.add_ground_grid(80.0, 0.0)
        m3p.spawn_to_blender("walkn", roots, local_pose=pose_walk)
        qrk.aim_camera((0.0, pel_y - 82.0, 48.0), (0.0, pel_y, 46.0), lens=54.0)
        scene.render.filepath = str(out_dir / "03_walkn_shoulder.png")
        bpy.ops.render.render(write_still=True)

        with tempfile.TemporaryDirectory(prefix="l4d2_props_") as td:
            tmp_p = Path(td)

            # 4) weapon_bone 右手近战握持（w_frying_pan）
            scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
            scene.view_settings.view_transform = "Standard"
            qrk.add_studio_fill(38.0)
            m3p.spawn_to_blender("fry", roots, local_pose=pose_fry)
            _spawn_bonemerged_weapon(
                vpk, tmp_p, "models/weapons/melee/w_frying_pan.mdl", "frypan",
                res_fry, b2i, (0.28, 0.30, 0.36, 1.0), qrk
            )
            p_rh = Vector(res_fry["world"][b2i["ValveBiped.Bip01_R_Hand"]][:3, 3])
            qrk.aim_camera((p_rh.x - 28.0, p_rh.y - 36.0, p_rh.z + 10.0), (p_rh.x + 2.0, p_rh.y, p_rh.z - 2.0), lens=54.0)
            scene.render.filepath = str(out_dir / "04_grip_weapon_bone_pan.png")
            bpy.ops.render.render(write_still=True)

            # 5) L_weapon_bone 左手近战握持（w_bat）
            scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
            scene.view_settings.view_transform = "Standard"
            qrk.add_studio_fill(38.0)
            m3p.spawn_to_blender("bat", roots, local_pose=pose_bat)
            _spawn_bonemerged_weapon(
                vpk, tmp_p, "models/weapons/melee/w_bat.mdl", "bat",
                res_bat, b2i, (0.68, 0.45, 0.24, 1.0), qrk
            )
            p_lh = Vector(res_bat["world"][b2i["ValveBiped.Bip01_L_Hand"]][:3, 3])
            qrk.aim_camera((p_lh.x + 26.0, p_lh.y - 36.0, p_lh.z + 10.0), (p_lh.x - 2.0, p_lh.y, p_lh.z - 2.0), lens=54.0)
            scene.render.filepath = str(out_dir / "05_grip_l_weapon_bone_bat.png")
            bpy.ops.render.render(write_still=True)

            # 6) 3/4/5 槽未手持腰背挂点实拍（medkit / pills / molotov / grenade / pistol）
            scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.16, 0.18, 0.23), samples=16)
            scene.view_settings.view_transform = "Standard"
            qrk.add_studio_fill(40.0)
            qrk.add_ground_grid(80.0, 0.0)
            m3p.spawn_to_blender("att", roots, local_pose=pose_pan)
            att_map = {a.name: a for a in m3p.mdl.attachments}

            def att_world(aname: str) -> Matrix:
                att = att_map[aname]
                M_b = Matrix([list(r) for r in res_pan["world"][int(att.parent_bone)]])
                lm = np.asarray(att.local_mat, dtype=np.float64).ravel()
                arr4 = np.eye(4, dtype=np.float64)
                if len(lm) == 12:
                    arr4[:3, :4] = lm.reshape(3, 4)
                elif len(lm) == 16:
                    arr4[:, :] = lm.reshape(4, 4)
                return M_b @ Matrix([list(r) for r in arr4])

            for aname, mrel, rgba in [
                ("medkit",  "models/w_models/weapons/w_eq_medkit.mdl",    (0.85, 0.15, 0.15, 1.0)),
                ("pills",   "models/w_models/weapons/w_eq_painpills.mdl", (0.95, 0.72, 0.15, 1.0)),
                ("molotov", "models/w_models/weapons/w_eq_molotov.mdl",   (0.20, 0.85, 0.35, 1.0)),
                ("grenade", "models/w_models/weapons/w_eq_pipebomb.mdl",  (0.25, 0.65, 0.95, 1.0)),
                ("pistol",  "models/w_models/weapons/w_pistol_a.mdl",     (0.82, 0.35, 0.88, 1.0)),
            ]:
                if aname in att_map:
                    _spawn_prop_at_matrix(vpk, tmp_p, mrel, aname, att_world(aname), rgba, qrk)

            qrk.aim_camera((58.0, pel_y + 72.0, 44.0), (0.0, pel_y + 4.0, 41.0), lens=48.0)
            scene.render.filepath = str(out_dir / "06_attachments_3_4_5_slots.png")
            bpy.ops.render.render(write_still=True)

        del m3p, rig_sim
    print(f"[Preview 3P Posture & Weapons] Rendered 6 panels to {out_dir}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="3P posture, melee grip, and attachment game-equivalent preview")
    ap.add_argument("--input", required=True, help="Compiled game dir (with models/ & materials/) or .vpk file")
    ap.add_argument("--role", default="zoey", help="Survivor role key (zoey/bill/francis/louis/rochelle/nick/coach/ellis)")
    ap.add_argument("--out", required=True, help="Output directory for panels and stitched grid")
    ap.add_argument("--size", type=int, default=600, help="Square panel size in px (default: 600)")
    ap.add_argument("--blender", default=None, help="Optional explicit Blender executable path")
    ap.add_argument("--in-blender", action="store_true", help="Internal flag when running inside Blender")
    args = ap.parse_args(argv)

    out_dir = Path(args.out).resolve()
    if args.in_blender:
        render_in_blender(Path(args.input), args.role, out_dir, size=args.size)
        return

    pc.launch_blender_script(
        Path(__file__).resolve(),
        ["--in-blender", "--input", str(Path(args.input).resolve()), "--role", args.role, "--out", str(out_dir), "--size", str(args.size)],
        blender_exe=Path(args.blender) if args.blender else None,
    )
    import qa_render_kit as qrk

    panels = [
        (out_dir / "01_calm_pan.png", "1. Calm_Pan Standing"),
        (out_dir / "02_calm_pistol_waist.png", "2. Calm_Pistol 12deg Waist"),
        (out_dir / "03_walkn_shoulder.png", "3. WalkN_Rifle Shoulder"),
        (out_dir / "04_grip_weapon_bone_pan.png", "4. R-Grip (weapon_bone: Pan)"),
        (out_dir / "05_grip_l_weapon_bone_bat.png", "5. L-Grip (L_weapon_bone: Bat)"),
        (out_dir / "06_attachments_3_4_5_slots.png", "6. Back/Waist Attachments (3/4/5)"),
    ]
    grid_path = out_dir / "preview_3p_posture_and_weapons_grid.png"
    qrk.stitch_grid(panels, grid_path, cols=3, cell_size=(args.size, args.size))
    print(f"[Preview 3P Posture & Weapons] Grid saved: {grid_path}")


if __name__ == "__main__":
    main()
