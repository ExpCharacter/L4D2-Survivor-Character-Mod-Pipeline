# -*- coding: utf-8 -*-
"""
P0 (Blender 5.3.1): 一次性从 Miredo.fbx 提取全部网格、Loop 法线、UV、8 槽权重、
438 骨架与全部 Shape Keys（同步烘焙 Unity 默认非零形态键并核实法线），
序列化为 references/orig_src/meta.json + data.npz，下游纯 Python 完全解耦。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

METERS_TO_INCHES = 39.37007874
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FBX_PATH = PROJECT_ROOT / "references" / "Miredo.fbx"
OUT_DIR = PROJECT_ROOT / "references" / "orig_src"

UNITY_DEFAULT_SHAPEKEYS: dict[str, dict[str, float]] = {
    "Body2": {
        "Body_FootHeelHigh": 0.53,
        "BodyShrinkAnker_L": 1.0,
        "BodyShrinkAnker_R": 1.0,
        "BodyShrinkLowerLeg_L": 1.0,
        "BodyShrinkLowerLeg_R": 1.0,
        "BodyShrinkKnee_L": 1.0,
        "BodyShrinkKnee_R": 1.0,
        "BodyShrinkUpperLeg1_L": 1.0,
        "BodyShrinkUpperLeg1_R": 1.0,
        "BodyShrinkUpperLeg2_L": 1.0,
        "BodyShrinkUpperLeg2_R": 1.0,
    },
    "ClothTigth": {
        "Body_FootHeelHigh": 0.53,
    },
    "ClothOnepiece": {
        "Onepiece_Tail": 1.0,
    },
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    print(f"[Blender] Importing {FBX_PATH}")
    bpy.ops.import_scene.fbx(
        filepath=str(FBX_PATH),
        use_custom_normals=True,
        ignore_leaf_bones=False,
        automatic_bone_orientation=False,
        use_image_search=False,
    )

    arm_objs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    mesh_objs = sorted([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: o.name)
    assert len(arm_objs) == 1, f"Expected 1 armature, got {[o.name for o in arm_objs]}"
    arm = arm_objs[0]
    print(f"[Blender] Armature={arm.name}, bones={len(arm.data.bones)}, meshes={len(mesh_objs)}")

    # 应用 Armature 与所有 Mesh 世界矩阵（不含骨骼动画，只读静姿）
    arm_mw = np.array(arm.matrix_world, dtype=np.float64)
    bone_names = [b.name for b in arm.data.bones]
    bone_to_idx = {n: i for i, n in enumerate(bone_names)}
    bone_parents = [b.parent.name if b.parent else None for b in arm.data.bones]
    bone_heads = np.zeros((len(bone_names), 3), dtype=np.float64)
    bone_tails = np.zeros((len(bone_names), 3), dtype=np.float64)
    bone_mats = np.zeros((len(bone_names), 4, 4), dtype=np.float64)
    for i, b in enumerate(arm.data.bones):
        ml = np.array(b.matrix_local, dtype=np.float64)
        mw = arm_mw @ ml
        mw_in = mw.copy()
        mw_in[:3, 3] *= METERS_TO_INCHES
        bone_mats[i] = mw_in
        h_w = (arm_mw @ np.array([b.head_local[0], b.head_local[1], b.head_local[2], 1.0]))[:3] * METERS_TO_INCHES
        t_w = (arm_mw @ np.array([b.tail_local[0], b.tail_local[1], b.tail_local[2], 1.0]))[:3] * METERS_TO_INCHES
        bone_heads[i] = h_w
        bone_tails[i] = t_w

    # 汇总全局数组
    all_v_pos = []
    all_v_bidx = []
    all_v_bwgt = []
    all_tri_v = []
    all_tri_n = []
    all_tri_uv = []
    all_tri_mat = []
    all_tri_mesh = []

    mat_names: list[str] = []
    mat_to_id: dict[str, int] = {}
    mesh_meta: list[dict] = []
    npz_payload: dict[str, np.ndarray] = {}

    v_offset = 0
    # 读入 prefab_blendshapes.json 交叉校验（如存在）
    prefab_bs_path = OUT_DIR / "prefab_blendshapes.json"
    prefab_bs = json.loads(prefab_bs_path.read_text(encoding="utf-8")) if prefab_bs_path.is_file() else {}

    for mi, obj in enumerate(mesh_objs):
        me = obj.data
        mw = np.array(obj.matrix_world, dtype=np.float64)
        R_mw = mw[:3, :3]
        # 法线变换矩阵 = inv(R_mw)^T
        try:
            N_mw = np.linalg.inv(R_mw).T
        except np.linalg.LinAlgError:
            N_mw = R_mw.copy()

        # 先记录并校验 Shape Keys
        sk_data = me.shape_keys
        applied_sk: dict[str, float] = {}
        sk_names: list[str] = []
        if sk_data and sk_data.key_blocks:
            sk_names = [kb.name for kb in sk_data.key_blocks]
            # 先重置全部为 0
            for kb in sk_data.key_blocks:
                if kb.name != sk_names[0]:
                    kb.value = 0.0
            # 与 Unity prefab 核对
            if obj.name in prefab_bs:
                print(f"  [PREFAB CHECK] {obj.name}:")
                for k_idx_str, w_val in prefab_bs[obj.name].items():
                    k_idx = int(k_idx_str)
                    # Unity blendshape index 不含 Basis（0），所以对应 key_blocks[k_idx + 1]
                    kb_name = sk_names[k_idx + 1] if (k_idx + 1) < len(sk_names) else f"OUT_OF_RANGE_{k_idx}"
                    print(f"    Unity[{k_idx}] = {w_val} -> Blender KB[{k_idx + 1}] = {kb_name}")
            # 烘焙默认非零形态键
            want = UNITY_DEFAULT_SHAPEKEYS.get(obj.name, {})
            for kb_nm, val in want.items():
                assert kb_nm in sk_data.key_blocks, f"Missing expected shapekey {kb_nm!r} on {obj.name}!"
                sk_data.key_blocks[kb_nm].value = float(val)
                applied_sk[kb_nm] = float(val)

        # 如果存在要烘焙的形态键，先保存原 Basis 坐标供核对，再用 depsgraph 求值获得精确顶点与角法线
        n_verts = len(me.vertices)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        eval_me = eval_obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        assert len(eval_me.vertices) == n_verts, f"Eval vert count mismatch on {obj.name}"

        # 采样顶点位置（已应用 Unity 默认形态键 + 世界变换 + 转英寸）
        co_flat = np.empty(n_verts * 3, dtype=np.float32)
        eval_me.vertices.foreach_get("co", co_flat)
        v_co_local = co_flat.reshape(n_verts, 3).astype(np.float64)
        v_co_w = (v_co_local @ mw[:3, :3].T + mw[:3, 3]) * METERS_TO_INCHES

        # 采样原始 8 槽顶点权重
        vg_names = [vg.name for vg in obj.vertex_groups]
        v_bidx = np.full((n_verts, 8), -1, dtype=np.int32)
        v_bwgt = np.zeros((n_verts, 8), dtype=np.float32)
        unknown_vgs = set()
        for v in me.vertices:
            pairs = []
            for g in v.groups:
                gn = vg_names[g.group]
                if gn in bone_to_idx:
                    if g.weight > 1e-7:
                        pairs.append((bone_to_idx[gn], float(g.weight)))
                elif g.weight > 1e-7:
                    unknown_vgs.add(gn)
            pairs.sort(key=lambda x: -x[1])
            for k, (bi, wt) in enumerate(pairs[:8]):
                v_bidx[v.index, k] = bi
                v_bwgt[v.index, k] = wt

        # 三角化并读取角法线与 UV
        eval_me.calc_loop_triangles()
        n_tris = len(eval_me.loop_triangles)
        tri_loops = np.empty(n_tris * 3, dtype=np.int32)
        eval_me.loop_triangles.foreach_get("loops", tri_loops)
        tri_loops = tri_loops.reshape(n_tris, 3)

        tri_v_local = np.empty(n_tris * 3, dtype=np.int32)
        eval_me.loop_triangles.foreach_get("vertices", tri_v_local)
        tri_v_local = tri_v_local.reshape(n_tris, 3)

        tri_mat_local = np.empty(n_tris, dtype=np.int32)
        eval_me.loop_triangles.foreach_get("material_index", tri_mat_local)

        # 读取 corner_normals（Blender 4.1+ / 5.x 原生）
        n_loops = len(eval_me.loops)
        ln_flat = np.empty(n_loops * 3, dtype=np.float32)
        eval_me.corner_normals.foreach_get("vector", ln_flat)
        ln_local = ln_flat.reshape(n_loops, 3).astype(np.float64)
        ln_w = ln_local @ N_mw.T
        norms = np.linalg.norm(ln_w, axis=1, keepdims=True)
        ln_w = np.where(norms > 1e-10, ln_w / np.maximum(norms, 1e-10), np.array([[0.0, 0.0, 1.0]]))
        tri_n = ln_w[tri_loops].astype(np.float32)

        # 读取 active UV（Blender 原生左下原点 V，与 SMD 一致无需翻转！）
        uv_layer = eval_me.uv_layers.active
        if uv_layer is not None:
            uv_flat = np.empty(n_loops * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", uv_flat)
            uv_loops = uv_flat.reshape(n_loops, 2)
            tri_uv = uv_loops[tri_loops].astype(np.float32)
        else:
            tri_uv = np.zeros((n_tris, 3, 2), dtype=np.float32)

        # 映射材质名
        obj_mat_names = [slot.material.name if slot.material else "__none__" for slot in obj.material_slots]
        local_to_global_mat = []
        for mn in obj_mat_names:
            if mn not in mat_to_id:
                mat_to_id[mn] = len(mat_names)
                mat_names.append(mn)
            local_to_global_mat.append(mat_to_id[mn])
        if not local_to_global_mat:
            if "__none__" not in mat_to_id:
                mat_to_id["__none__"] = len(mat_names)
                mat_names.append("__none__")
            local_to_global_mat = [mat_to_id["__none__"]]
        l2g_arr = np.array(local_to_global_mat, dtype=np.int32)
        tri_mat_g = l2g_arr[np.clip(tri_mat_local, 0, len(l2g_arr) - 1)]

        # 提取 Shape Keys 增量（对于 Body 全部 535 条；其他 mesh 如有必要也存关键非零）
        sk_saved_names = []
        if obj.name == "Body" and sk_data and sk_data.key_blocks:
            basis_co = np.empty(n_verts * 3, dtype=np.float32)
            sk_data.key_blocks[0].data.foreach_get("co", basis_co)
            basis_co_w = (basis_co.reshape(n_verts, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]) * METERS_TO_INCHES
            # 验证 Body 基态与 eval 完全一致
            assert float(np.max(np.abs(basis_co_w - v_co_w))) < 1e-4, "Body should have zero default shapekey!"
            deltas = {}
            for kb in sk_data.key_blocks[1:]:
                kco = np.empty(n_verts * 3, dtype=np.float32)
                kb.data.foreach_get("co", kco)
                kco_w = (kco.reshape(n_verts, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]) * METERS_TO_INCHES
                diff = (kco_w - basis_co_w).astype(np.float32)
                if float(np.max(np.abs(diff))) > 1e-6:
                    deltas[kb.name] = diff
                    sk_saved_names.append(kb.name)
            # 稀疏保存 Body shape keys（大幅减小 npz 体积与读写耗时）
            npz_payload["body_sk_names"] = np.array(sk_saved_names, dtype=object)
            v_idx_list = []
            d_val_list = []
            offsets = [0]
            for sn in sk_saved_names:
                d = deltas[sn]
                nz = np.flatnonzero(np.linalg.norm(d, axis=1) > 1e-6).astype(np.int32)
                v_idx_list.append(nz)
                d_val_list.append(d[nz])
                offsets.append(offsets[-1] + len(nz))
            npz_payload["body_sk_vidx"] = np.concatenate(v_idx_list) if v_idx_list else np.zeros(0, dtype=np.int32)
            npz_payload["body_sk_delta"] = np.concatenate(d_val_list) if d_val_list else np.zeros((0, 3), dtype=np.float32)
            npz_payload["body_sk_offsets"] = np.array(offsets, dtype=np.int32)

        eval_obj.to_mesh_clear()

        all_v_pos.append(v_co_w.astype(np.float32))
        all_v_bidx.append(v_bidx)
        all_v_bwgt.append(v_bwgt)
        all_tri_v.append((tri_v_local + v_offset).astype(np.int32))
        all_tri_n.append(tri_n)
        all_tri_uv.append(tri_uv)
        all_tri_mat.append(tri_mat_g)
        all_tri_mesh.append(np.full(n_tris, mi, dtype=np.int32))

        mesh_meta.append({
            "index": mi,
            "name": obj.name,
            "v_start": v_offset,
            "v_count": n_verts,
            "tri_count": n_tris,
            "materials": obj_mat_names,
            "applied_shapekeys": applied_sk,
            "shapekey_count": len(sk_names),
            "unknown_vgs": sorted(unknown_vgs),
            "z_min": round(float(v_co_w[:, 2].min()), 4),
            "z_max": round(float(v_co_w[:, 2].max()), 4),
        })
        print(
            f"  [MESH {mi:02d}] {obj.name:20s} | V={n_verts:5d} T={n_tris:5d} | "
            f"mats={obj_mat_names} | baked_sk={applied_sk}"
        )
        v_offset += n_verts

    v_pos_all = np.concatenate(all_v_pos, axis=0)
    v_bidx_all = np.concatenate(all_v_bidx, axis=0)
    v_bwgt_all = np.concatenate(all_v_bwgt, axis=0)
    tri_v_all = np.concatenate(all_tri_v, axis=0)
    tri_n_all = np.concatenate(all_tri_n, axis=0)
    tri_uv_all = np.concatenate(all_tri_uv, axis=0)
    tri_mat_all = np.concatenate(all_tri_mat, axis=0)
    tri_mesh_all = np.concatenate(all_tri_mesh, axis=0)

    npz_payload.update({
        "bone_heads": bone_heads.astype(np.float64),
        "bone_tails": bone_tails.astype(np.float64),
        "bone_mats": bone_mats.astype(np.float64),
        "v_pos": v_pos_all,
        "v_bidx": v_bidx_all,
        "v_bwgt": v_bwgt_all,
        "tri_v": tri_v_all,
        "tri_n": tri_n_all,
        "tri_uv": tri_uv_all,
        "tri_mat": tri_mat_all,
        "tri_mesh": tri_mesh_all,
    })

    np.savez_compressed(OUT_DIR / "data.npz", **npz_payload)

    meta = {
        "fbx_path": str(FBX_PATH),
        "meters_to_inches": METERS_TO_INCHES,
        "bone_names": bone_names,
        "bone_parents": bone_parents,
        "material_names": mat_names,
        "meshes": mesh_meta,
        "total_verts": int(len(v_pos_all)),
        "total_tris": int(len(tri_v_all)),
        "body_shapekeys_saved": int(len(npz_payload.get("body_sk_names", []))),
        "body_shapekey_names": [str(x) for x in npz_payload.get("body_sk_names", [])],
        "bbox_min_in": [round(float(x), 4) for x in v_pos_all.min(axis=0)],
        "bbox_max_in": [round(float(x), 4) for x in v_pos_all.max(axis=0)],
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Blender] DONE: total V={meta['total_verts']}, T={meta['total_tris']}, "
        f"bones={len(bone_names)}, mats={len(mat_names)}, Body SK saved={meta['body_shapekeys_saved']}"
    )
    print(f"[Blender] bbox min={meta['bbox_min_in']} max={meta['bbox_max_in']}")


if __name__ == "__main__":
    main()
