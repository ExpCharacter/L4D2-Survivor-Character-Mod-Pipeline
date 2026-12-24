# -*- coding: utf-8 -*-
"""
Blender 5.3.1 1:1 真实工坊 Hand Tester (workshop/469986973.vpk -> v_hand_inspect.mdl) 对比渲染：
- 原模型 Miredo.fbx 原始左手 vs beta2 vs 方案A圆润手 vs 方案B纤细手
- 100% 复现游戏内实机 Hand Tester 五指伸展 (a_fingers f=760)、握拳 (a_idle f=0)、
  双臂手背 (a_armsout f=450)、极限屈腕 (a_armsout f=690) 与 91° FOV M16！
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p5_render_1p_qa as p5r
import qa_helper as qah

qrk = qah.get_render_kit()
sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
from config_8in1 import OfficialVpkLoader, read_vpk_index, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.mdl.structs.animation import AnimationFlags, _decode_anim_track_rle  # noqa: E402
from SourceIO.library.source1.mdl.structs.compressed_vectors import Quat48, Quat64  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

PREVIEW_ROOT = cfg.QA_DIR / "hand_style_preview"
OUT_DIR = PREVIEW_ROOT / "renders"


def _decode_vm_local(mdl, raw_mdl: bytes, anim_name: str, frame: int = 0):
    ad = next(a for a in mdl.anim_descs if a.name == anim_name)
    is_delta_anim = bool(ad.flags & 0x04)
    f = max(0, min(frame, max(0, ad.frame_count - 1)))
    sec = ad.find_section(f)
    lf = f - sec.first_frame
    r = ByteIO(raw_mdl)
    out = {}
    for bi, b in enumerate(mdl.bones):
        tr = sec.anim_data.tracks.get(bi)
        if is_delta_anim:
            pos = Vector((0.0, 0.0, 0.0))
            q = qrk.smd_euler_to_quat(0.0, 0.0, 0.0)
        else:
            pos = Vector(b.position)
            q = qrk.smd_euler_to_quat(*b.rotation)
        if tr is not None:
            r.seek(tr.offset + 4)
            fl = tr.flags
            if fl & AnimationFlags.RAWROT:
                qx, qy, qz, qw = Quat48.read(r)
                q = Quaternion((qw, qx, qy, qz)).normalized()
            elif fl & AnimationFlags.RAWROT2:
                qx, qy, qz, qw = Quat64.read(r)
                q = Quaternion((qw, qx, qy, qz)).normalized()
            elif fl & AnimationFlags.ANIMROT:
                off = r.tell()
                rx = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.rotation_scale[0])
                ry = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.rotation_scale[1])
                rz = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.rotation_scale[2])
                if not (fl & AnimationFlags.DELTA) and not is_delta_anim:
                    rx += b.rotation[0]; ry += b.rotation[1]; rz += b.rotation[2]
                q = qrk.smd_euler_to_quat(rx, ry, rz)
            if fl & AnimationFlags.RAWPOS:
                pos = Vector(r.read_fmt("3e"))
            elif fl & AnimationFlags.ANIMPOS:
                off = r.tell()
                px = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.position_scale[0])
                py = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.position_scale[1])
                pz = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.position_scale[2])
                if not (fl & AnimationFlags.DELTA) and not is_delta_anim:
                    px += b.position[0]; py += b.position[1]; pz += b.position[2]
                pos = Vector((px, py, pz))
        out[b.name] = (pos, q, tr is not None)
    return out


def eval_hand_tester_world(mdl, raw_mdl: bytes, delta_anim: str | None, frame: int) -> dict[str, Matrix]:
    base = _decode_vm_local(mdl, raw_mdl, "a_idle", 0)
    delt = _decode_vm_local(mdl, raw_mdl, delta_anim, frame) if delta_anim else None
    w = {}
    for b in mdl.bones:
        pb, qb, _ = base[b.name]
        if delt is not None:
            pd, qd, has = delt[b.name]
            if has:
                pb = pb + pd
                qb = (qb @ qd).normalized()
        m = qb.to_matrix().to_4x4()
        m.translation = pb
        if b.parent_bone_index >= 0:
            m = w[mdl.bones[b.parent_bone_index].name] @ m
        w[b.name] = m
    return w


def render_orig_miredo_left_hand(dst_png: Path) -> None:
    """直接渲染 Miredo.fbx 原始未变形左手掌心正视图（+X 指尖竖直向上）。"""
    meta = json.loads((cfg.ORIG_SRC_DIR / "meta.json").read_text(encoding="utf-8"))
    d = np.load(cfg.ORIG_SRC_DIR / "data.npz", allow_pickle=True)
    p1 = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    scale = float(p1["scale"])
    shift = np.array([0.0, float(p1["y_shift0"]), float(p1["z_shift0"])])
    pos = d["v_pos"].astype(np.float64) * scale + shift
    tri_v = d["tri_v"]; tri_uv = d["tri_uv"]; tri_mat = d["tri_mat"]; tri_mesh = d["tri_mesh"]
    bnames = meta["bone_names"]; bmats = d["bone_mats"].astype(np.float64)
    HA = bmats[bnames.index("Hand_L"), :3, 3] * scale + shift
    F2 = bmats[bnames.index("Middle_Proximal_L"), :3, 3] * scale + shift

    ms = {m["name"]: m for m in meta["meshes"]}
    b2_idx = ms["Body2"]["index"]; b2_mid = meta["material_names"].index("Body2")
    tis = np.flatnonzero((tri_mesh == b2_idx) & (tri_mat == b2_mid))
    keep = [int(ti) for ti in tis if all(pos[int(tri_v[ti, c]), 0] > HA[0] - 4.0 and 42.0 < pos[int(tri_v[ti, c]), 2] < 58.0 for c in range(3))]

    scene = qrk.reset_scene(760, 560, transparent=False, bg_color=(0.14, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(20.0)

    vmap = {}; verts = []; faces = []; uvs = []
    for ti in keep:
        f = []
        for c in range(3):
            ov = int(tri_v[ti, c])
            if ov not in vmap:
                vmap[ov] = len(verts)
                verts.append(tuple(pos[ov]))
            f.append(vmap[ov])
            uvs.append((float(tri_uv[ti, c, 0]), float(tri_uv[ti, c, 1])))
        faces.append(tuple(f))
    mesh = bpy.data.meshes.new("OrigHand")
    mesh.from_pydata(verts, [], faces)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for li, uv in enumerate(uvs):
        uv_layer.data[li].uv = uv
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.update()
    obj = bpy.data.objects.new("OrigHand", mesh)
    bpy.context.collection.objects.link(obj)

    mat = bpy.data.materials.new("OrigBody2")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(cfg.ORIG_TEX_DIR / "Original" / "Body2.png"))
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    obj.data.materials.append(mat)

    mid = 0.5 * (Vector(HA) + Vector(F2)) + Vector((1.5, 0.0, 0.0))
    cam_data = bpy.data.cameras.new("CamOrig")
    cam_data.lens = 48.0
    cam = bpy.data.objects.new("CamOrig", cam_data)
    cam_loc = Vector((mid.x, mid.y - 0.3, mid.z - 16.0))
    z_axis = (cam_loc - mid).normalized()
    y_axis = (Vector((1.0, 0.0, 0.0)) - z_axis * Vector((1.0, 0.0, 0.0)).dot(z_axis)).normalized()
    x_axis = y_axis.cross(z_axis).normalized()
    cam.matrix_world = Matrix((
        (x_axis.x, y_axis.x, z_axis.x, cam_loc.x),
        (x_axis.y, y_axis.y, z_axis.y, cam_loc.y),
        (x_axis.z, y_axis.z, z_axis.z, cam_loc.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    bpy.context.collection.objects.link(cam)
    scene.camera = cam
    scene.render.filepath = str(dst_png)
    bpy.ops.render.render(write_still=True)


def render_ht_palm_closeup(m1p, roots, w_spread, dst_png: Path) -> None:
    """在真实 Hand Tester a_fingers f=760（实机笔直五指张开！）下正对左手掌心微距特写。"""
    lh = w_spread["ValveBiped.Bip01_L_Hand"].translation
    lf21 = w_spread["ValveBiped.Bip01_L_Finger21"].translation
    lf1 = w_spread["ValveBiped.Bip01_L_Finger1"].translation
    lf4 = w_spread["ValveBiped.Bip01_L_Finger4"].translation
    u_ax = (lf21 - lh).normalized()
    v_ax = (lf1 - lf4).normalized()
    mid = lh + u_ax * 3.6
    # 掌心面向相机 (在 Hand Tester f=760 中左手掌心正朝向玩家眼睛 -X 侧)
    n_palm = u_ax.cross(v_ax).normalized()
    if n_palm.dot(Vector((0.0, 0.0, 0.0)) - mid) < 0:
        n_palm = -n_palm
    cam_loc = mid + n_palm * 18.5
    scene = qrk.reset_scene(760, 560, transparent=False, bg_color=(0.14, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(22.0)
    m1p.spawn_to_blender("palm_cu", roots, override_world_mats=w_spread)
    cam_data = bpy.data.cameras.new("CamPalm")
    cam_data.lens = 48.0
    cam = bpy.data.objects.new("CamPalm", cam_data)
    z_axis = (cam_loc - mid).normalized()
    y_axis = (u_ax - z_axis * u_ax.dot(z_axis)).normalized()
    x_axis = y_axis.cross(z_axis).normalized()
    cam.matrix_world = Matrix((
        (x_axis.x, y_axis.x, z_axis.x, cam_loc.x),
        (x_axis.y, y_axis.y, z_axis.y, cam_loc.y),
        (x_axis.z, y_axis.z, z_axis.z, cam_loc.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    bpy.context.collection.objects.link(cam)
    scene.camera = cam
    scene.render.filepath = str(dst_png)
    bpy.ops.render.render(write_still=True)


def render_style_suite(tag: str, game_dir: Path, ht_poses: dict, w_rifle, mw_rifle, vpk) -> None:
    roots = [game_dir, cfg.GAME_REMAKE_DIR]
    m1p = qrk.CompiledModel(game_dir / "models" / "weapons" / "arms" / "v_arms_zoey")

    # 1~4: 100% 实机第一人称视野 (相机严格在 (0,0,0) 看向 (+20,0,0))
    for fn, pkey, fov_d in (
        (f"{tag}_01_ht_spread.png",  "spread",  91.0),
        (f"{tag}_02_ht_palm80.png",  "palm80",  91.0),
        (f"{tag}_03_ht_fist.png",    "fist",    91.0),
        (f"{tag}_04_ht_flex690.png", "flex690", 91.0),
    ):
        scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.14, 0.17, 0.22), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_studio_fill(22.0)
        m1p.spawn_to_blender(f"{tag}_{pkey}", roots, override_world_mats=ht_poses[pkey])
        p5r.aim_camera_fov((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), fov_deg=fov_d)
        scene.render.filepath = str(OUT_DIR / fn)
        bpy.ops.render.render(write_still=True)

    # 5. 91° FOV M16 实景
    cam_p = w_rifle["ValveBiped.Camera"].translation if "ValveBiped.Camera" in w_rifle else Vector((0.0, 0.0, 0.0))
    if abs(cam_p.z - 0.5 * (w_rifle["ValveBiped.Bip01_L_Hand"].translation.z + w_rifle["ValveBiped.Bip01_R_Hand"].translation.z)) > 25.0:
        cam_p = Vector((0.0, 0.0, 0.0))
    scene = qrk.reset_scene(720, 480, transparent=False, bg_color=(0.14, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    m1p.spawn_to_blender(f"{tag}_m16_a", roots, override_world_mats=w_rifle)
    mw_rifle.spawn_to_blender(f"{tag}_m16_w", roots, override_world_mats=w_rifle, vpk_loader=vpk)
    p5r.aim_camera_fov((cam_p.x, cam_p.y, cam_p.z), (cam_p.x + 20.0, cam_p.y, cam_p.z), fov_deg=91.0)
    scene.render.filepath = str(OUT_DIR / f"{tag}_05_m16.png")
    bpy.ops.render.render(write_still=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 载入真实工坊 Hand Tester (workshop/469986973.vpk -> v_hand_inspect.mdl)
    vp_ht = cfg.L4D2_DIR / "left4dead2" / "addons" / "workshop" / "469986973.vpk"
    assert vp_ht.is_file(), f"Missing real Hand Tester VPK: {vp_ht}"
    raw_v, idx_v = read_vpk_index(vp_ht)
    rm_ht = read_vpk_payload(vp_ht, raw_v, idx_v["models/weapons/melee/v_hand_inspect.mdl"])
    rv_ht = read_vpk_payload(vp_ht, raw_v, idx_v["models/weapons/melee/v_hand_inspect.vvd"])
    rx_ht = read_vpk_payload(vp_ht, raw_v, idx_v["models/weapons/melee/v_hand_inspect.dx90.vtx"])
    m_ht = qrk.CompiledModel.from_bytes(rm_ht, rv_ht, rx_ht)

    ht_poses = {
        "spread":  eval_hand_tester_world(m_ht.mdl, rm_ht, "a_fingers", 760),
        "palm80":  eval_hand_tester_world(m_ht.mdl, rm_ht, "a_fingers", 80),
        "fist":    eval_hand_tester_world(m_ht.mdl, rm_ht, None, 0),
        "flex690": eval_hand_tester_world(m_ht.mdl, rm_ht, "a_armsout", 690),
    }

    vpk = OfficialVpkLoader()
    _, rm = vpk.read("models/v_models/v_rifle.mdl")
    _, rv = vpk.read("models/v_models/v_rifle.vvd")
    _, rx = vpk.read("models/v_models/v_rifle.dx90.vtx")
    mw_rifle = qrk.CompiledModel.from_bytes(rm, rv, rx)
    anm = next(d.name for d in mw_rifle.mdl.anim_descs if d.name in ("idle", "@idle", "a_idle_1") and not (int(d.flags) & 0x0004))
    w_rifle = qrk.decode_viewmodel_anim_world(mw_rifle.mdl, rm, anm, frame=0)

    # 1. 四方正面对比（原模型 vs 尼克_Miredo参考 vs 方案A圆润手 vs 方案B纤细手）
    render_orig_miredo_left_hand(OUT_DIR / "palm_01_orig.png")
    import os
    import tempfile
    vp_nk = Path(os.environ.get("MIREDO_REF_NICK_VPK", str(cfg.WORKSPACE_ROOT / "assets" / "尼克_Miredo.vpk")))
    raw_nk, idx_nk = read_vpk_index(vp_nk)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for k, ent in idx_nk.items():
            if k.startswith("models/weapons/arms/") or k.startswith("materials/"):
                dst = tp / k
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(read_vpk_payload(vp_nk, raw_nk, ent))
        m_nk = qrk.CompiledModel(tp / "models" / "weapons" / "arms" / "v_arms_gambler_new")
        render_ht_palm_closeup(m_nk, [tp], ht_poses["spread"], OUT_DIR / "palm_02_nick.png")
        del m_nk

    for sk, fn in (("round", "palm_03_round.png"), ("slender", "palm_04_slender.png")):
        gdir = PREVIEW_ROOT / f"game_{sk}"
        ms = qrk.CompiledModel(gdir / "models" / "weapons" / "arms" / "v_arms_zoey")
        render_ht_palm_closeup(ms, [gdir, cfg.GAME_REMAKE_DIR], ht_poses["spread"], OUT_DIR / fn)
        render_style_suite(sk, gdir, ht_poses, w_rifle, mw_rifle, vpk)

    print("[PREVIEW RENDER] DONE all 14 real Hand Tester comparison renders.")


if __name__ == "__main__":
    main()
