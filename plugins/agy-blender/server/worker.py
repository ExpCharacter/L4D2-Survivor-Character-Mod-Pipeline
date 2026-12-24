# -*- coding: utf-8 -*-
"""AGY Blender Persistent Headless Worker (Blender 4.x / 5.x compatible).

Runs under `blender -b --factory-startup --python worker.py -- --port <port>`.
Accepts newline-delimited JSON requests on the main thread so every `bpy` call
executes safely on Blender's main thread while keeping scene state and kernel `K`
alive across calls.
"""

import base64
import contextlib
import hashlib
import io
import json
import math
import os
import socket
import sys
import tempfile
import time
import traceback
import types

WORKER_VERSION = 1
_started = time.time()
_calls = 0
_errors = 0
_seq = 0


def _j(obj):
    return json.dumps(obj, ensure_ascii=False, default=str)


def _arg(name, default=None):
    argv = sys.argv
    if name in argv:
        idx = argv.index(name)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return default


def _frame_dir():
    d = str(_arg("--frame-dir", None) or os.environ.get("AGY_BLENDER_FRAMES_DIR") or tempfile.gettempdir())
    os.makedirs(d, exist_ok=True)
    return d


def _resolve_eevee_engine_id(bpy):
    sc = bpy.context.scene
    enum_ids = [e.identifier for e in sc.render.bl_rna.properties["engine"].enum_items]
    for cand in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        if cand in enum_ids:
            return cand
    for cand in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            old = sc.render.engine
            sc.render.engine = cand
            sc.render.engine = old
            return cand
        except Exception:
            pass
    return "BLENDER_EEVEE"


def _describe_property(prop):
    entry = {
        "identifier": prop.identifier,
        "name": prop.name,
        "type": prop.type,
        "description": prop.description,
    }
    for attr in ("is_required", "is_readonly", "is_argument_optional", "array_length"):
        val = getattr(prop, attr, None)
        if val is not None:
            entry[attr] = val
    if prop.type == "ENUM":
        try:
            entry["enum_items"] = [item.identifier for item in prop.enum_items]
        except Exception:
            pass
        try:
            entry["default"] = prop.default
        except Exception:
            pass
    elif prop.type in ("FLOAT", "INT"):
        try:
            entry["default"] = list(prop.default_array) if getattr(prop, "array_length", 0) else prop.default
        except Exception:
            pass
        for attr in ("hard_min", "hard_max", "soft_min", "soft_max", "subtype", "unit", "step"):
            val = getattr(prop, attr, None)
            if val is not None:
                entry[attr] = val
    elif prop.type == "BOOLEAN":
        try:
            entry["default"] = prop.default
        except Exception:
            pass
    elif prop.type == "STRING":
        try:
            entry["default"] = prop.default
        except Exception:
            pass
    elif prop.type in ("POINTER", "COLLECTION"):
        fixed = getattr(prop, "fixed_type", None)
        if fixed is not None:
            entry["fixed_type"] = fixed.identifier
    return entry


def bpy_api_lookup(query):
    import bpy

    query = (query or "").strip()
    if not query:
        return {"error": "Empty query"}
    q = query[4:] if query.startswith("bpy.") else query
    if q.startswith("ops."):
        parts = [p.split("(")[0] for p in q[4:].split(".") if p]
        if len(parts) < 2:
            return {"error": f"Expected bpy.ops.<category>.<name>, got: {query}"}
        cat, name = parts[0], parts[1]
        group = getattr(bpy.ops, cat, None)
        op = getattr(group, name, None) if group is not None else None
        if op is None:
            return {"error": f"Unknown operator: bpy.ops.{cat}.{name}"}
        rna = op.get_rna_type()
        return {
            "kind": "operator",
            "idname": f"bpy.ops.{cat}.{name}",
            "label": rna.name,
            "description": rna.description,
            "parameters": [_describe_property(p) for p in rna.properties if p.identifier != "rna_type"],
        }
    parts = [p for p in q.split(".") if p and p != "types"]
    if not parts:
        return {"error": "Empty query"}
    cls = getattr(bpy.types, parts[0], None)
    if cls is None:
        matches = sorted(n for n in dir(bpy.types) if parts[0].lower() in n.lower())[:20]
        return {"error": f"Unknown type: {parts[0]}", "did_you_mean": matches}
    bl_rna = getattr(cls, "bl_rna", None)
    if bl_rna is None:
        return {"type": parts[0], "dir": [a for a in dir(cls) if not a.startswith("_")][:60]}
    if len(parts) == 1:
        return {
            "kind": "type",
            "name": parts[0],
            "description": getattr(bl_rna, "description", ""),
            "properties": [_describe_property(p) for p in bl_rna.properties if p.identifier != "rna_type"],
            "functions": [f.identifier for f in getattr(bl_rna, "functions", [])],
        }
    prop_name = parts[1]
    prop = bl_rna.properties.get(prop_name)
    if prop is not None:
        return {"kind": "property", "owner": parts[0], "property": _describe_property(prop)}
    fn = bl_rna.functions.get(prop_name) if hasattr(bl_rna, "functions") else None
    if fn is not None:
        return {
            "kind": "function",
            "owner": parts[0],
            "identifier": fn.identifier,
            "description": fn.description,
            "parameters": [_describe_property(p) for p in fn.parameters],
        }
    return {"error": f"Member {prop_name} not found on {parts[0]}"}


def describe_node_type(bl_idname, property_overrides=None):
    import bpy

    cls = getattr(bpy.types, bl_idname, None)
    if cls is None or not (isinstance(cls, type) and issubclass(cls, bpy.types.Node)):
        matches = sorted(n for n in dir(bpy.types) if "Node" in n and bl_idname.lower() in n.lower())[:20]
        return {"error": f"Unknown node type: {bl_idname}", "did_you_mean": matches}

    tree = None
    node = None
    used_tree_type = None
    for ttype in ("ShaderNodeTree", "GeometryNodeTree", "CompositorNodeTree", "TextureNodeTree"):
        tmp = None
        try:
            tmp = bpy.data.node_groups.new(name="__agy_introspect__", type=ttype)
            node = tmp.nodes.new(type=bl_idname)
            tree = tmp
            used_tree_type = ttype
            break
        except Exception:
            if tmp is not None:
                try:
                    bpy.data.node_groups.remove(tmp)
                except Exception:
                    pass
    if node is None:
        return {"error": f"Could not instantiate {bl_idname}"}
    try:
        warnings = []
        if property_overrides:
            for k, v in property_overrides.items():
                try:
                    setattr(node, k, v)
                except Exception as exc:
                    warnings.append(f"{k}={v!r}: {exc}")
        base_props = set(bpy.types.Node.bl_rna.properties.keys())
        props = [_describe_property(p) for p in node.bl_rna.properties if p.identifier not in base_props]

        def _sockets(socks):
            out = []
            for idx, s in enumerate(socks):
                item = {
                    "index": idx,
                    "identifier": s.identifier,
                    "name": s.name,
                    "type": s.type,
                    "is_linked": s.is_linked,
                }
                if hasattr(s, "default_value"):
                    try:
                        dv = s.default_value
                        item["default_value"] = list(dv) if hasattr(dv, "__len__") and not isinstance(dv, str) else dv
                    except Exception:
                        pass
                out.append(item)
            return out

        res = {
            "bl_idname": bl_idname,
            "label": node.bl_label,
            "tree_type": used_tree_type,
            "properties": props,
            "inputs": _sockets(node.inputs),
            "outputs": _sockets(node.outputs),
        }
        if warnings:
            res["warnings"] = warnings
        return res
    finally:
        try:
            bpy.data.node_groups.remove(tree)
        except Exception:
            pass


def inspect_scene():
    import bpy
    from mathutils import Vector

    sc = bpy.context.scene
    objs = []
    for o in sc.objects:
        entry = {
            "name": o.name,
            "type": o.type,
            "visible": o.visible_get(),
            "location": [round(float(v), 5) for v in o.location],
            "parent": o.parent.name if o.parent else None,
            "collections": [c.name for c in o.users_collection],
        }
        if o.type == "MESH" and o.data:
            entry["vertices"] = len(o.data.vertices)
            entry["polygons"] = len(o.data.polygons)
            entry["materials"] = len(o.material_slots)
            pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
            entry["world_bbox"] = [
                [round(min(p[i] for p in pts), 5) for i in range(3)],
                [round(max(p[i] for p in pts), 5) for i in range(3)],
            ]
        elif o.type == "ARMATURE" and o.data:
            entry["bones"] = len(o.data.bones)
        objs.append(entry)

    return {
        "filepath": bpy.data.filepath or None,
        "blender_version": bpy.app.version_string,
        "scene": sc.name,
        "render_engine": sc.render.engine,
        "frame_current": sc.frame_current,
        "frame_range": [sc.frame_start, sc.frame_end],
        "object_count": len(objs),
        "objects": objs,
        "materials": [m.name for m in bpy.data.materials],
        "images": [
            {
                "name": img.name,
                "filepath": img.filepath,
                "abspath": bpy.path.abspath(img.filepath) if img.filepath else None,
                "size": list(img.size),
                "packed": bool(img.packed_file),
            }
            for img in bpy.data.images
            if img.name not in ("Render Result", "Viewer Node")
        ],
    }


def inspect_object(name):
    import bpy
    from mathutils import Vector

    obj = bpy.data.objects.get(name)
    if obj is None:
        return {"error": f"Object not found: {name}", "available": [o.name for o in bpy.data.objects]}
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    info = {
        "name": obj.name,
        "type": obj.type,
        "visible": obj.visible_get(),
        "location": [round(float(v), 6) for v in obj.location],
        "rotation_euler": [round(float(v), 6) for v in obj.rotation_euler],
        "scale": [round(float(v), 6) for v in obj.scale],
        "world_bbox": [
            [round(min(p[i] for p in pts), 5) for i in range(3)],
            [round(max(p[i] for p in pts), 5) for i in range(3)],
        ],
        "modifiers": [{"name": m.name, "type": m.type} for m in obj.modifiers],
        "vertex_groups_count": len(obj.vertex_groups),
        "materials": [],
    }
    if obj.type == "MESH" and obj.data:
        mesh = obj.data
        slot_counts = {i: 0 for i in range(len(obj.material_slots))}
        for poly in mesh.polygons:
            slot_counts[poly.material_index] = slot_counts.get(poly.material_index, 0) + 1
        for i, slot in enumerate(obj.material_slots):
            info["materials"].append({
                "slot": i,
                "name": slot.material.name if slot.material else None,
                "polygons": slot_counts.get(i, 0),
            })
        max_w = 0
        zero_w = 0
        for v in mesh.vertices:
            nz = sum(1 for g in v.groups if g.weight > 1e-6)
            if nz > max_w:
                max_w = nz
            if nz == 0:
                zero_w += 1
        info["mesh"] = {
            "vertices": len(mesh.vertices),
            "edges": len(mesh.edges),
            "polygons": len(mesh.polygons),
            "triangles": sum(max(1, len(p.vertices) - 2) for p in mesh.polygons),
            "uv_layers": [uv.name for uv in mesh.uv_layers],
            "shape_keys": [k.name for k in mesh.shape_keys.key_blocks] if mesh.shape_keys else [],
            "max_weights_per_vertex": max_w,
            "unweighted_vertices": zero_w,
        }
    elif obj.type == "ARMATURE" and obj.data:
        info["bones"] = [b.name for b in obj.data.bones]
    return info


def _analyze_image_alpha(img):
    import numpy as np

    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return {"size": [w, h], "error": "empty_image"}
    n = w * h
    buf = np.empty(n * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    a = np.clip(np.rint(buf[3::4] * 255.0), 0, 255).astype(np.uint8)
    zero = int((a == 0).sum())
    full = int((a == 255).sum())
    semi = int(n - zero - full)
    return {
        "size": [w, h],
        "pixels": n,
        "alpha_min": int(a.min()),
        "alpha_max": int(a.max()),
        "alpha_mean": round(float(a.mean()), 2),
        "zero_pct": round(zero * 100.0 / n, 2),
        "semi_pct": round(semi * 100.0 / n, 2),
        "full_pct": round(full * 100.0 / n, 2),
    }


def inspect_materials(object_name=None):
    import bpy

    if object_name:
        obj = bpy.data.objects.get(object_name)
        if obj is None:
            return {"error": f"Object not found: {object_name}"}
        slots = [(i, s.material) for i, s in enumerate(obj.material_slots) if s.material]
        poly_counts = {}
        if obj.type == "MESH" and obj.data:
            for p in obj.data.polygons:
                poly_counts[p.material_index] = poly_counts.get(p.material_index, 0) + 1
    else:
        slots = [(i, m) for i, m in enumerate(bpy.data.materials)]
        poly_counts = {}

    img_cache = {}
    out = []
    for idx, mat in slots:
        info = {
            "index": idx,
            "name": mat.name,
            "polygons": poly_counts.get(idx) if object_name else None,
            "use_nodes": bool(mat.use_nodes),
            "use_backface_culling": bool(getattr(mat, "use_backface_culling", False)),
            "blend_method": getattr(mat, "blend_method", None),
            "surface_render_method": getattr(mat, "surface_render_method", None),
            "alpha_threshold": round(float(getattr(mat, "alpha_threshold", 0.5)), 4),
            "textures": [],
            "links": [],
        }
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE":
                    img = node.image
                    tex_entry = {"node": node.name, "image": img.name if img else None}
                    if img:
                        tex_entry["filepath"] = img.filepath
                        tex_entry["abspath"] = bpy.path.abspath(img.filepath) if img.filepath else None
                        tex_entry["colorspace"] = img.colorspace_settings.name if hasattr(img, "colorspace_settings") else None
                        if img.name not in img_cache:
                            try:
                                img_cache[img.name] = _analyze_image_alpha(img)
                            except Exception as exc:
                                img_cache[img.name] = {"error": str(exc)}
                        tex_entry["alpha_stats"] = img_cache[img.name]
                    info["textures"].append(tex_entry)
            for link in mat.node_tree.links:
                info["links"].append(
                    f"{link.from_node.name}.{link.from_socket.name} -> {link.to_node.name}.{link.to_socket.name}"
                )
        out.append(info)
    return {"object": object_name, "count": len(out), "materials": out}


def audit_coplanar_faces(object_name, tol=1e-4):
    import bpy
    import bmesh
    from collections import defaultdict

    obj = bpy.data.objects.get(object_name)
    if obj is None or obj.type != "MESH":
        return {"error": f"Mesh object not found: {object_name}"}

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    inv = 1.0 / max(tol, 1e-8)

    def _qpos(co):
        return (round(co.x * inv), round(co.y * inv), round(co.z * inv))

    buckets = defaultdict(list)
    degenerate = 0
    for f in bm.faces:
        if f.calc_area() < 1e-10:
            degenerate += 1
        pts = tuple(sorted(_qpos(v.co) for v in f.verts))
        buckets[pts].append(f)

    same_winding = []
    opposite_winding = []
    mat_names = [s.material.name if s.material else None for s in obj.material_slots]

    for key, faces in buckets.items():
        if len(faces) < 2:
            continue
        f0 = faces[0]
        n0 = f0.normal
        m0 = mat_names[f0.material_index] if f0.material_index < len(mat_names) else None
        for fi in faces[1:]:
            mi = mat_names[fi.material_index] if fi.material_index < len(mat_names) else None
            pair = f"{m0} <-> {mi}"
            dot = n0.dot(fi.normal)
            if dot >= 0:
                same_winding.append(pair)
            else:
                opposite_winding.append(pair)

    def _hist(items):
        counts = {}
        for x in items:
            counts[x] = counts.get(x, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    total_tris = len(bm.faces)
    bm.free()
    return {
        "object": object_name,
        "total_triangles": total_tris,
        "degenerate_triangles": degenerate,
        "same_winding_overlaps": len(same_winding),
        "opposite_winding_overlaps": len(opposite_winding),
        "same_winding_pairs": _hist(same_winding),
        "opposite_winding_pairs": _hist(opposite_winding),
    }


def _kernel_bootstrap():
    K = sys.modules.get("agy_rt_kernel")
    if K is None:
        K = types.ModuleType("agy_rt_kernel")
        sys.modules["agy_rt_kernel"] = K
    import bpy, bmesh, math, mathutils

    K.bpy = bpy
    K.bmesh = bmesh
    K.math = math
    K.mathutils = mathutils
    K.Vector = mathutils.Vector
    K.Matrix = mathutils.Matrix
    K.inspect_scene = inspect_scene
    K.inspect_object = inspect_object
    K.inspect_materials = inspect_materials
    K.audit_coplanar_faces = audit_coplanar_faces
    K.bpy_api_lookup = bpy_api_lookup
    K.describe_node_type = describe_node_type
    return K


def _gpu_setup(mode):
    import bpy

    info = {"mode": mode}
    if str(mode).lower() in ("false", "off", "none", "0"):
        info["skipped"] = True
        info["ok"] = True
        return info
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type != "CPU"]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = d.type != "CPU"
                    info["device_type"] = dev_type
                    info["gpus"] = [d.name for d in gpu_devs]
                    info["ok"] = True
                    return info
            except Exception:
                continue
    except Exception as exc:
        info["error"] = str(exc)
    info["ok"] = True
    info["device_type"] = "CPU"
    return info


def _engine_setup(gpu_mode, engine="keep"):
    import bpy

    sc = bpy.context.scene
    info = {"requested_engine": engine, "before": sc.render.engine}
    eng = str(engine or "keep").lower()
    if eng == "keep":
        info["after"] = sc.render.engine
        info["ok"] = True
        return info
    if eng == "workbench":
        sc.render.engine = "BLENDER_WORKBENCH"
    elif eng == "cycles":
        info["gpu"] = _gpu_setup(gpu_mode)
        sc.render.engine = "CYCLES"
        if info["gpu"].get("gpus"):
            try:
                sc.cycles.device = "GPU"
            except Exception:
                pass
    elif eng in ("eevee", "material"):
        sc.render.engine = _resolve_eevee_engine_id(bpy)
    info["after"] = sc.render.engine
    info["ok"] = True
    return info


def _apply_temporary_lights(sc, lights_spec, world_strength=None):
    import bpy
    from mathutils import Vector

    created = []
    saved_world = {}
    if world_strength is not None and sc.world and sc.world.use_nodes and sc.world.node_tree:
        for node in sc.world.node_tree.nodes:
            if node.type == "BACKGROUND" and "Strength" in node.inputs:
                saved_world[node] = float(node.inputs["Strength"].default_value)
                node.inputs["Strength"].default_value = float(world_strength)

    for idx, ls in enumerate(lights_spec or []):
        ltype = str(ls.get("type") or "POINT").upper()
        ldata = bpy.data.lights.new(f"__agy_tmp_light_{idx}", type=ltype)
        ldata.energy = float(ls.get("energy", 50.0))
        if ls.get("color"):
            ldata.color = tuple(float(c) for c in ls["color"][:3])
        if hasattr(ldata, "shadow_soft_size") and ls.get("radius") is not None:
            ldata.shadow_soft_size = float(ls["radius"])
        lobj = bpy.data.objects.new(f"__agy_tmp_light_{idx}", ldata)
        sc.collection.objects.link(lobj)
        loc = ls.get("location") or [2.0, -2.0, 2.0]
        lobj.location = tuple(float(v) for v in loc[:3])
        if ls.get("look_at"):
            tgt = Vector(tuple(float(v) for v in ls["look_at"][:3]))
            lobj.rotation_euler = (tgt - Vector(lobj.location)).to_track_quat("-Z", "Y").to_euler()
        created.append(lobj)
    return created, saved_world


def _see(spec=None):
    global _seq
    import bpy
    import numpy as np
    from mathutils import Vector

    spec = dict(spec or {})
    frm = [float(v) for v in (spec.get("from") or [0.0, -3.5, 1.0])[:3]]
    look_at = [float(v) for v in (spec.get("look_at") or [0.0, 0.0, 1.0])[:3]]
    width = int(spec.get("width") or spec.get("max_size") or 640)
    height = int(spec.get("height") or max(128, round(width * 9.0 / 16.0)))
    width = max(64, min(2560, width))
    height = max(64, min(2560, height))
    view_mode = str(spec.get("view_mode") or "workbench").lower()

    sc = bpy.context.scene
    saved = {
        "engine": sc.render.engine,
        "rx": sc.render.resolution_x,
        "ry": sc.render.resolution_y,
        "pct": sc.render.resolution_percentage,
        "fp": sc.render.filepath,
        "fmt": sc.render.image_settings.file_format,
        "cm": sc.render.image_settings.color_mode,
        "transparent": bool(getattr(sc.render, "film_transparent", False)),
        "camera": sc.camera,
    }

    sh = getattr(sc.display, "shading", None)
    saved_sh = {}
    if sh is not None:
        for attr in ("light", "color_type", "show_cavity", "show_shadows", "show_backface_culling"):
            if hasattr(sh, attr):
                saved_sh[attr] = getattr(sh, attr)

    hidden_restore = []
    only_objs = set(spec.get("only_objects") or [])
    hide_objs = set(spec.get("hide_objects") or [])
    if only_objs or hide_objs:
        for o in sc.objects:
            was = o.hide_render
            if only_objs:
                should_hide = (o.type == "MESH" and o.name not in only_objs) or (o.name in hide_objs)
            else:
                should_hide = o.name in hide_objs
            if should_hide != was:
                hidden_restore.append((o, was))
                o.hide_render = should_hide

    # Optional face orientation override via temporary shader materials
    mat_override_restore = []
    tmp_mats = []
    cam = None
    tmp_lights = []
    saved_world = {}
    t0 = time.time()

    try:
        cd = bpy.data.cameras.new("__agy_see_cam")
        cam = bpy.data.objects.new("__agy_see_cam", cd)
        sc.collection.objects.link(cam)
        cam.location = tuple(frm)
        d = Vector(look_at) - Vector(frm)
        if d.length < 1e-8:
            d = Vector((0.0, 1.0, 0.0))
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        cd.lens = float(spec.get("lens") or 50.0)
        cd.clip_start = float(spec.get("clip_start") or 0.01)
        cd.clip_end = float(spec.get("clip_end") or 1000.0)
        if spec.get("ortho"):
            cd.type = "ORTHO"
            cd.ortho_scale = float(spec.get("ortho_scale") or 2.5)
        sc.camera = cam

        if view_mode in ("eevee", "material", "rendered"):
            sc.render.engine = _resolve_eevee_engine_id(bpy)
            ee = getattr(sc, "eevee", None)
            if ee and hasattr(ee, "taa_render_samples"):
                ee.taa_render_samples = int(spec.get("samples") or 32)
        elif view_mode == "cycles":
            sc.render.engine = "CYCLES"
        elif view_mode == "face_orientation":
            sc.render.engine = _resolve_eevee_engine_id(bpy)
            fo_mat = bpy.data.materials.new("__agy_face_orientation__")
            fo_mat.use_nodes = True
            nt = fo_mat.node_tree
            nt.nodes.clear()
            geom = nt.nodes.new("ShaderNodeNewGeometry")
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            rgba_ins = [s for s in mix.inputs if s.type == "RGBA"]
            rgba_outs = [s for s in mix.outputs if s.type == "RGBA"]
            fac_in = next((s for s in mix.inputs if s.name == "Factor" and s.enabled), mix.inputs[0])
            rgba_ins[0].default_value = (0.12, 0.35, 0.95, 1.0)  # front = blue
            rgba_ins[1].default_value = (0.95, 0.15, 0.12, 1.0)  # back = red
            emis = nt.nodes.new("ShaderNodeEmission")
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(geom.outputs["Backfacing"], fac_in)
            nt.links.new(rgba_outs[0], emis.inputs["Color"])
            nt.links.new(emis.outputs["Emission"], out_n.inputs["Surface"])
            tmp_mats.append(fo_mat)
            for o in sc.objects:
                if o.type == "MESH" and not o.hide_render:
                    orig_mats = [s.material for s in o.material_slots]
                    mat_override_restore.append((o, orig_mats))
                    if len(o.material_slots) == 0:
                        o.data.materials.append(fo_mat)
                    else:
                        for s in o.material_slots:
                            s.material = fo_mat
        else:
            sc.render.engine = "BLENDER_WORKBENCH"
            if sh is not None:
                if view_mode == "texture":
                    sh.color_type = str(spec.get("color_type") or "TEXTURE").upper()
                    sh.light = str(spec.get("shading_light") or "FLAT").upper()
                elif view_mode == "backface":
                    sh.color_type = str(spec.get("color_type") or "SINGLE").upper()
                    sh.light = str(spec.get("shading_light") or "STUDIO").upper()
                    if hasattr(sh, "show_backface_culling"):
                        sh.show_backface_culling = True
                else:
                    sh.color_type = str(spec.get("color_type") or "MATERIAL").upper()
                    sh.light = str(spec.get("shading_light") or "STUDIO").upper()
                if spec.get("backface_culling") is not None and hasattr(sh, "show_backface_culling"):
                    sh.show_backface_culling = bool(spec["backface_culling"])
                if hasattr(sh, "show_cavity"):
                    sh.show_cavity = bool(spec.get("cavity", view_mode != "texture"))
                if hasattr(sh, "show_shadows"):
                    sh.show_shadows = bool(spec.get("shadows", False))

        if spec.get("test_lights") or spec.get("world_strength") is not None:
            tmp_lights, saved_world = _apply_temporary_lights(
                sc, spec.get("test_lights"), spec.get("world_strength")
            )

        sc.render.resolution_x = width
        sc.render.resolution_y = height
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGBA"
        try:
            sc.render.film_transparent = bool(spec.get("transparent", False))
        except Exception:
            pass

        _seq += 1
        out_path = str(spec.get("save_path") or os.path.join(_frame_dir(), f"agy_see_{os.getpid()}_{_seq}.png"))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        sc.render.filepath = out_path

        t_ren = time.time()
        bpy.ops.render.render(write_still=True)
        render_ms = int((time.time() - t_ren) * 1000)
        data = open(out_path, "rb").read()

        return {
            "ok": True,
            "view_mode": view_mode,
            "engine_used": sc.render.engine,
            "path": out_path,
            "width": width,
            "height": height,
            "bytes": len(data),
            "render_ms": render_ms,
            "ms": int((time.time() - t0) * 1000),
            "png_b64": base64.b64encode(data).decode("ascii"),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-2500:],
            "ms": int((time.time() - t0) * 1000),
        }
    finally:
        for o, orig_mats in mat_override_restore:
            try:
                if len(orig_mats) == 0 and len(o.data.materials) > 0:
                    o.data.materials.clear()
                else:
                    for idx, m in enumerate(orig_mats):
                        o.material_slots[idx].material = m
            except Exception:
                pass
        for m in tmp_mats:
            try:
                bpy.data.materials.remove(m)
            except Exception:
                pass
        for lobj in tmp_lights:
            try:
                ldata = lobj.data
                bpy.data.objects.remove(lobj, do_unlink=True)
                if ldata and ldata.users == 0:
                    bpy.data.lights.remove(ldata)
            except Exception:
                pass
        for node, val in saved_world.items():
            try:
                node.inputs["Strength"].default_value = val
            except Exception:
                pass
        for o, was in hidden_restore:
            try:
                o.hide_render = was
            except Exception:
                pass
        if cam is not None:
            try:
                cd = cam.data
                bpy.data.objects.remove(cam, do_unlink=True)
                if cd and cd.users == 0:
                    bpy.data.cameras.remove(cd)
            except Exception:
                pass
        try:
            sc.render.engine = saved["engine"]
            sc.render.resolution_x = saved["rx"]
            sc.render.resolution_y = saved["ry"]
            sc.render.resolution_percentage = saved["pct"]
            sc.render.filepath = saved["fp"]
            sc.render.image_settings.file_format = saved["fmt"]
            sc.render.image_settings.color_mode = saved["cm"]
            sc.render.film_transparent = saved["transparent"]
            sc.camera = saved["camera"]
            if sh is not None:
                for attr, val in saved_sh.items():
                    try:
                        setattr(sh, attr, val)
                    except Exception:
                        pass
            bpy.context.view_layer.update()
        except Exception:
            pass


def _load_rgba_array(png_path):
    import bpy
    import numpy as np

    img = bpy.data.images.load(png_path, check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape((h, w, 4))
    finally:
        bpy.data.images.remove(img)


def _watch(spec=None):
    import bpy
    import numpy as np

    spec = dict(spec or {})
    t0 = time.time()
    sc = bpy.context.scene
    saved_frame = int(getattr(sc, "frame_current", 1) or 1)

    if spec.get("code"):
        cr = _exec(str(spec["code"]))
        if not cr.get("ok"):
            return {"ok": False, "stage": "code", "code_result": cr}

    base_see = {
        "width": int(spec.get("width") or 480),
        "height": int(spec.get("height") or 270),
        "view_mode": spec.get("view_mode") or "eevee",
        "lens": spec.get("lens") or 50.0,
        "samples": spec.get("samples") or 16,
        "backface_culling": spec.get("backface_culling"),
        "hide_objects": spec.get("hide_objects"),
        "only_objects": spec.get("only_objects"),
        "world_strength": spec.get("world_strength"),
        "test_lights": spec.get("test_lights"),
    }

    steps = []
    if isinstance(spec.get("cameras"), list) and spec["cameras"]:
        for idx, c in enumerate(spec["cameras"][:16]):
            steps.append({"label": c.get("name") or f"cam_{idx}", "from": c["from"], "look_at": c.get("look_at") or spec.get("look_at") or [0, 0, 1]})
    elif isinstance(spec.get("orbit"), dict):
        orb = spec["orbit"]
        center = orb.get("center") or spec.get("look_at") or [0.0, 0.0, 1.0]
        radius = float(orb.get("radius") or 2.0)
        z = float(orb.get("z") if orb.get("z") is not None else center[2])
        count = max(2, min(16, int(orb.get("count") or 6)))
        sdeg = float(orb.get("start_deg") or -90.0)
        edeg = float(orb.get("end_deg") or 270.0)
        for i in range(count):
            ang = math.radians(sdeg + (edeg - sdeg) * (i / max(1, count - 1)))
            steps.append({
                "label": f"deg_{int(round(math.degrees(ang)))}",
                "from": [center[0] + radius * math.cos(ang), center[1] + radius * math.sin(ang), z],
                "look_at": center,
            })
    else:
        frames = spec.get("frames")
        if not frames:
            fs = int(spec.get("frame_start") if spec.get("frame_start") is not None else sc.frame_start)
            fe = int(spec.get("frame_end") if spec.get("frame_end") is not None else sc.frame_end)
            count = max(2, min(12, int(spec.get("max_frames") or 6)))
            if fe <= fs:
                frames = [saved_frame] * count
            else:
                step = max(1, (fe - fs) // max(1, count - 1))
                frames = list(range(fs, fe + 1, step))[:count]
        for f in frames[:16]:
            steps.append({
                "label": f"frame_{f}",
                "frame": int(f),
                "from": spec.get("from") or [0.0, -3.5, 1.0],
                "look_at": spec.get("look_at") or [0.0, 0.0, 1.0],
            })

    shots = []
    prev_arr = None
    try:
        for i, st in enumerate(steps):
            if "frame" in st:
                sc.frame_set(st["frame"])
            call_spec = dict(base_see)
            call_spec["from"] = st["from"]
            call_spec["look_at"] = st["look_at"]
            res = _see(call_spec)
            if not res.get("ok"):
                shots.append({"i": i, "label": st["label"], "ok": False, "error": res.get("error")})
                continue
            raw = base64.b64decode(res["png_b64"])
            digest = hashlib.md5(raw).hexdigest()[:12]
            diff_metrics = None
            try:
                arr = _load_rgba_array(res["path"])
                if prev_arr is not None and prev_arr.shape == arr.shape:
                    d = np.abs(arr[:, :, :3] - prev_arr[:, :, :3])
                    diff_metrics = {
                        "mean_abs": round(float(d.mean()), 5),
                        "max_abs": round(float(d.max()), 5),
                        "changed_px_pct": round(float((d.max(axis=2) > 0.05).mean() * 100.0), 2),
                    }
                prev_arr = arr
            except Exception:
                pass
            shots.append({
                "i": i,
                "label": st["label"],
                "ok": True,
                "hash": digest,
                "path": res["path"],
                "diff_from_prev": diff_metrics,
                "png_b64": res["png_b64"],
            })

        ok_shots = [s for s in shots if s.get("ok")]
        distinct = len({s["hash"] for s in ok_shots})
        if len(ok_shots) <= 6:
            picks = ok_shots
        else:
            idxs = [int(round(k * (len(ok_shots) - 1) / 5)) for k in range(6)]
            picks = [ok_shots[j] for j in idxs]
        pick_ids = {p["i"] for p in picks}
        summary_frames = [
            {k: v for k, v in s.items() if k != "png_b64"}
            for s in shots
        ]
        return {
            "ok": True,
            "sampled": len(shots),
            "distinct": distinct,
            "changed": distinct > 1,
            "frames": summary_frames,
            "picks": [
                {"i": p["i"], "label": p["label"], "hash": p["hash"], "path": p["path"], "png_b64": p["png_b64"]}
                for p in shots if p["i"] in pick_ids
            ],
            "ms": int((time.time() - t0) * 1000),
        }
    finally:
        try:
            sc.frame_set(saved_frame)
        except Exception:
            pass


def _exec(code):
    global _calls, _errors
    _calls += 1
    K = _kernel_bootstrap()
    t0 = time.time()
    out, err = io.StringIO(), io.StringIO()
    ok, errmsg, tb = True, None, None
    ns = {
        "K": K,
        "bpy": K.bpy,
        "bmesh": K.bmesh,
        "math": K.math,
        "mathutils": K.mathutils,
        "Vector": K.Vector,
        "Matrix": K.Matrix,
    }
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            exec(compile(code, "<agy_worker>", "exec"), ns)
    except Exception as exc:
        ok = False
        errmsg = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc()
        _errors += 1

    stdout = out.getvalue()
    result = None
    lines = [ln for ln in stdout.splitlines() if ln.startswith("HEADLESS ")]
    if lines:
        try:
            result = json.loads(lines[-1][len("HEADLESS "):].strip())
        except Exception as exc:
            result = {"_parse_error": str(exc), "raw": lines[-1][:300]}

    return {
        "ok": ok,
        "ms": int((time.time() - t0) * 1000),
        "stdout": stdout[-12000:],
        "stderr": err.getvalue()[-4000:],
        "result": result,
        "error": errmsg,
        "traceback": tb,
    }


def _open_file(filepath):
    import bpy

    if not os.path.exists(filepath):
        return {"ok": False, "error": f"File not found: {filepath}"}
    bpy.ops.wm.open_mainfile(filepath=filepath)
    _kernel_bootstrap()
    return {"ok": True, "filepath": bpy.data.filepath, "objects": len(bpy.data.objects)}


def _snapshot(filepath):
    import bpy

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=filepath, copy=True)
    return {"ok": True, "snapshot": filepath, "bytes": os.path.getsize(filepath)}


def _restore(filepath):
    return _open_file(filepath)


def _reset():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _kernel_bootstrap()
    return {"ok": True, "objects": len(bpy.data.objects)}


def _status(gpu_info):
    import bpy

    return {
        "ok": True,
        "version": WORKER_VERSION,
        "pid": os.getpid(),
        "blender": bpy.app.version_string,
        "uptime_s": int(time.time() - _started),
        "calls": _calls,
        "errors": _errors,
        "filepath": bpy.data.filepath or None,
        "objects": len(bpy.data.objects),
        "engine": bpy.context.scene.render.engine,
        "frame_dir": _frame_dir(),
        "gpu": gpu_info,
    }


def main():
    port = int(_arg("--port", "29879"))
    host = _arg("--host", "127.0.0.1")
    gpu_mode = _arg("--gpu", "auto")
    engine = _arg("--engine", "keep")
    preload_file = _arg("--file", None)

    _kernel_bootstrap()
    file_info = None
    if preload_file and os.path.exists(preload_file):
        file_info = _open_file(preload_file)
    engine_info = _engine_setup(gpu_mode, engine)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(4)
    print(
        "AGY_WORKER "
        + _j({
            "ready": True,
            "port": port,
            "pid": os.getpid(),
            "version": WORKER_VERSION,
            "blender": __import__("bpy").app.version_string,
            "engine": engine_info,
            "file": file_info,
        }),
        flush=True,
    )

    stop = False
    while not stop:
        try:
            conn, _addr = srv.accept()
        except Exception as exc:
            print("AGY_WORKER_ERR " + _j({"accept": str(exc)}), flush=True)
            time.sleep(0.1)
            continue
        conn.settimeout(None)
        fh = conn.makefile("rwb")
        try:
            for raw in fh:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except Exception as exc:
                    fh.write((_j({"id": None, "ok": False, "error": f"bad json: {exc}"}) + "\n").encode("utf-8"))
                    fh.flush()
                    continue
                rid = req.get("id")
                op = str(req.get("op") or "ping")
                try:
                    if op == "ping":
                        resp = {"id": rid, "ok": True, "pong": True, "uptime_s": int(time.time() - _started)}
                    elif op == "status":
                        resp = {"id": rid, **_status(engine_info)}
                    elif op == "open":
                        resp = {"id": rid, **_open_file(str(req.get("filepath") or ""))}
                    elif op == "snapshot":
                        resp = {"id": rid, **_snapshot(str(req.get("filepath") or ""))}
                    elif op == "restore":
                        resp = {"id": rid, **_restore(str(req.get("filepath") or ""))}
                    elif op == "reset":
                        resp = {"id": rid, **_reset()}
                    elif op == "exec":
                        resp = {"id": rid, **_exec(str(req.get("code") or ""))}
                    elif op == "see":
                        resp = {"id": rid, **_see(req.get("spec") or {})}
                    elif op == "watch":
                        resp = {"id": rid, **_watch(req.get("spec") or {})}
                    elif op == "inspect":
                        target = str(req.get("target") or "scene")
                        if target == "scene":
                            r = inspect_scene()
                        elif target == "object":
                            r = inspect_object(str(req.get("name") or ""))
                        elif target == "materials":
                            r = inspect_materials(req.get("name"))
                        elif target == "coplanar":
                            r = audit_coplanar_faces(str(req.get("name") or ""), float(req.get("tol") or 1e-4))
                        elif target == "bpy_api":
                            r = bpy_api_lookup(str(req.get("name") or ""))
                        elif target == "node_type":
                            r = describe_node_type(str(req.get("name") or ""), req.get("property_overrides"))
                        else:
                            r = {"error": f"Unknown inspect target: {target}"}
                        resp = {"id": rid, "ok": "error" not in r, "data": r}
                    elif op == "shutdown":
                        resp = {"id": rid, "ok": True, "bye": True}
                        fh.write((_j(resp) + "\n").encode("utf-8"))
                        fh.flush()
                        stop = True
                        break
                    else:
                        resp = {"id": rid, "ok": False, "error": f"Unknown op: {op}"}
                except Exception as exc:
                    resp = {"id": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
                fh.write((_j(resp) + "\n").encode("utf-8"))
                fh.flush()
        finally:
            try:
                fh.close()
                conn.close()
            except Exception:
                pass
    try:
        srv.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
