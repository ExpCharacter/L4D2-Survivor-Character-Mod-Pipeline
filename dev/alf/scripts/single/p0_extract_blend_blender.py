# -*- coding: utf-8 -*-
"""
Blender 5.x 后台只读提取脚本（P0）：
从只读源资产 Alf_Assembled.blend 中提取 Alf_Role 集合下的 Armature 与 4 个角色网格：
- 全量 433 骨世界变换 (head_w / tail_w / 4x4 正交 world_mat) 与父子关系；
- 4 个角色网格的世界坐标 pos (米)、loop 法线 norm、loop UV0 (UVMap)、三角面材质索引、全量非零骨骼权重、全量形态键增量；
- 将 .blend 中打包的角色相关贴图无损另存至指定目录，供 P0 与 Extracted 目录贴图逐通道比对。

严格只读：绝不向源 .blend 写入任何数据。
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
import bpy

argv = sys.argv
idx = argv.index("--") + 1
blend_path = argv[idx]
out_npz = argv[idx + 1]
out_json = argv[idx + 2]
out_blend_tex_dir = Path(argv[idx + 3])

ROLE_MESHES = [
    "SK_AlfDefault_C_Body01",
    "SK_AlfDefault_C_Face01",
    "SK_AlfDefault_C_Hair01",
    "SK_AlfDefault_C_Hat01",
]
ARM_NAME = "Alf_Armature"

bpy.ops.wm.open_mainfile(filepath=blend_path, load_ui=False)

meta = {"blend_path": blend_path, "meshes": {}, "armature": {}, "blend_images": []}
arrays = {}

# 1. 导出 Armature（强制 REST pose，确保零动画姿势污染）
arm_obj = bpy.data.objects.get(ARM_NAME)
assert arm_obj is not None and arm_obj.type == "ARMATURE", f"Missing armature {ARM_NAME}"
arm_obj.data.pose_position = "REST"
bpy.context.view_layer.update()

amw = np.array(arm_obj.matrix_world, dtype=np.float64)
bones_meta = []
for b in arm_obj.data.bones:
    ml = np.array(b.matrix_local, dtype=np.float64)
    mw = amw @ ml
    R = mw[:3, :3].copy()
    for c in range(3):
        n = np.linalg.norm(R[:, c])
        if n > 1e-12:
            R[:, c] /= n
    M_clean = np.eye(4, dtype=np.float64)
    M_clean[:3, :3] = R
    M_clean[:3, 3] = mw[:3, 3]
    head_w = (amw @ np.array([b.head_local.x, b.head_local.y, b.head_local.z, 1.0], dtype=np.float64))[:3]
    tail_w = (amw @ np.array([b.tail_local.x, b.tail_local.y, b.tail_local.z, 1.0], dtype=np.float64))[:3]
    bones_meta.append({
        "name": b.name,
        "parent": b.parent.name if b.parent else None,
        "head_w": head_w.tolist(),
        "tail_w": tail_w.tolist(),
        "world_mat": M_clean.tolist(),
    })

meta["armature"] = {
    "name": arm_obj.name,
    "matrix_world": amw.tolist(),
    "bones": bones_meta,
}

# 2. 导出 4 个角色 Mesh
for mname_obj in ROLE_MESHES:
    obj = bpy.data.objects.get(mname_obj)
    assert obj is not None and obj.type == "MESH", f"Missing mesh {mname_obj}"
    me = obj.data
    mw = np.array(obj.matrix_world, dtype=np.float64)
    R_rot = mw[:3, :3].copy()
    for c in range(3):
        n = np.linalg.norm(R_rot[:, c])
        if n > 1e-12:
            R_rot[:, c] /= n

    n_verts = len(me.vertices)
    pos_local = np.array([[v.co.x, v.co.y, v.co.z] for v in me.vertices], dtype=np.float64)
    pos_w = (pos_local @ mw[:3, :3].T) + mw[:3, 3]

    vg_names = [vg.name for vg in obj.vertex_groups]
    max_k = max([len(v.groups) for v in me.vertices] + [1])
    bw = np.zeros((n_verts, max_k), dtype=np.float64)
    bi = np.zeros((n_verts, max_k), dtype=np.int32)
    for vi, v in enumerate(me.vertices):
        gs = sorted(
            [(g.group, g.weight) for g in v.groups if g.weight > 1e-6 and g.group < len(vg_names)],
            key=lambda x: -x[1],
        )
        for k, (gi, gw) in enumerate(gs[:max_k]):
            bi[vi, k] = gi
            bw[vi, k] = gw

    assert "UVMap" in me.uv_layers, f"{obj.name} missing UVMap layer, got {[u.name for u in me.uv_layers]}"
    uv_layer = me.uv_layers["UVMap"].data
    n_polys = len(me.polygons)
    assert all(len(p.vertices) == 3 for p in me.polygons), f"{obj.name} has non-triangle polygons!"
    n_loops = n_polys * 3
    pi = np.zeros(n_loops, dtype=np.int32)
    norm_w = np.zeros((n_loops, 3), dtype=np.float64)
    uv0 = np.zeros((n_loops, 2), dtype=np.float64)
    tri_mats = []

    c = 0
    for p in me.polygons:
        mat_slot = me.materials[p.material_index] if (p.material_index < len(me.materials)) else None
        mname = mat_slot.name if mat_slot else "__none__"
        tri_mats.append(mname)
        for li in p.loop_indices:
            pi[c] = me.loops[li].vertex_index
            ln = me.loops[li].normal
            nv = R_rot @ np.array([ln.x, ln.y, ln.z], dtype=np.float64)
            nlen = float(np.linalg.norm(nv))
            norm_w[c] = (nv / nlen) if nlen > 1e-10 else np.array([0.0, 0.0, 1.0])
            u = uv_layer[li].uv
            uv0[c, 0] = u.x
            uv0[c, 1] = u.y
            c += 1

    # 形态键世界坐标增量
    sk_names = []
    if me.shape_keys and len(me.shape_keys.key_blocks) > 0:
        basis_kb = me.shape_keys.key_blocks[0]
        basis_local = np.array([[v.co.x, v.co.y, v.co.z] for v in basis_kb.data], dtype=np.float64)
        basis_w = (basis_local @ mw[:3, :3].T) + mw[:3, 3]
        for kb in me.shape_keys.key_blocks[1:]:
            kl = np.array([[v.co.x, v.co.y, v.co.z] for v in kb.data], dtype=np.float64)
            kw = (kl @ mw[:3, :3].T) + mw[:3, 3]
            delta_w = kw - basis_w
            sk_names.append(kb.name)
            arrays[f"mesh__{obj.name}__sk__{kb.name}"] = delta_w.astype(np.float32)

    arrays[f"mesh__{obj.name}__pos"] = pos_w
    arrays[f"mesh__{obj.name}__pi"] = pi
    arrays[f"mesh__{obj.name}__norm"] = norm_w
    arrays[f"mesh__{obj.name}__uv0"] = uv0
    arrays[f"mesh__{obj.name}__bw"] = bw
    arrays[f"mesh__{obj.name}__bi"] = bi

    uniq_mats = sorted(set(tri_mats))
    mat_to_idx = {m: i for i, m in enumerate(uniq_mats)}
    tri_mat_idx = np.array([mat_to_idx[m] for m in tri_mats], dtype=np.int32)
    arrays[f"mesh__{obj.name}__tri_mat_idx"] = tri_mat_idx

    mat_tri_counts = {m: int(np.sum(tri_mat_idx == mat_to_idx[m])) for m in uniq_mats}
    meta["meshes"][obj.name] = {
        "verts": n_verts,
        "tris": n_polys,
        "max_k_weights": int(max_k),
        "jlist": vg_names,
        "materials": uniq_mats,
        "mat_tri_counts": mat_tri_counts,
        "shape_keys": sk_names,
    }

# 3. 无损导出 .blend 中打包的角色相关贴图（排除 Rifle / Suitcase 武器图）
out_blend_tex_dir.mkdir(parents=True, exist_ok=True)
skip_sub = ("Rifle", "Suitcase", "Render Result", "Viewer Node")
for img in sorted(bpy.data.images, key=lambda x: x.name):
    if any(s in img.name for s in skip_sub):
        continue
    if img.size[0] <= 0 or img.size[1] <= 0:
        continue
    stem = img.name
    if not stem.lower().endswith(".png"):
        out_p = out_blend_tex_dir / f"{stem}.png"
    else:
        out_p = out_blend_tex_dir / stem
    if img.packed_file is not None:
        # 若 packed 原始字节就是 PNG，直接无损写原始字节，避免 Blender 色彩管理改动像素值！
        raw_bytes = bytes(img.packed_file.data)
        if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            out_p.write_bytes(raw_bytes)
            export_mode = "raw_packed_png"
        else:
            img.filepath_raw = str(out_p)
            img.file_format = "PNG"
            img.save()
            export_mode = "blender_save"
        meta["blend_images"].append({
            "name": img.name,
            "file": out_p.name,
            "size": [int(img.size[0]), int(img.size[1])],
            "colorspace": img.colorspace_settings.name,
            "mode": export_mode,
        })

np.savez_compressed(out_npz, **arrays)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print(
    f"EXTRACTED OK: {len(meta['meshes'])} meshes, {len(bones_meta)} bones, "
    f"{len(meta['blend_images'])} packed images -> {out_npz}"
)
