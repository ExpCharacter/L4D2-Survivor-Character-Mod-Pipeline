# -*- coding: utf-8 -*-
"""
《极昼星蝶 · 洛天依》通用 Blender 5.3 编译态渲染辅助模块：
- 在内存中增强 source_blender_qa.make_blender_material，完整还原纯 VertexLitGeneric 路线：
  * VTF 7.2 RGBA8888 原生无损解码；
  * $alphatest + $alphatestreference + DITHERED（腿荷叶边、头花、花蕊）；
  * $translucent + BLENDED（4 真半透明薄纱：外裙1 / 外裙2 / 薄纱泡袖 / 精灵大翅膀）；
  * $EmissiveBlendEnabled + $EmissiveBlendBaseTexture（眼部、脸部、束腰金绣、蝴蝶等温和自发光）；
  * UnlitGeneric (vgui/white 眼高光) 与 $nocull 双面/单面精确控制。
"""
from __future__ import annotations

import io
import os
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import luotianyi_config as cfg

SHINANO_ELLIS_SCRIPTS = Path(
    os.environ.get("LTY_QA_BASE_SCRIPTS", str(cfg.WORKSPACE_ROOT / "dev" / "shared" / "lib"))
)
if str(SHINANO_ELLIS_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SHINANO_ELLIS_SCRIPTS))
import source_blender_qa as sbq  # noqa: E402


def _decode_vtf_raw(raw: bytes) -> tuple[np.ndarray, int, int]:
    sig, vmaj, vmin, hdr_sz, w, h, flags = struct.unpack_from("<4sIIIHHI", raw, 0)
    if sig == b"VTF\0" and vmaj == 7 and vmin in (1, 2, 3, 4, 5):
        bump, img_fmt, mip_cnt = struct.unpack_from("<fIB", raw, 48)
        if img_fmt == 0:
            nbytes = w * h * 4
            arr = np.frombuffer(raw[len(raw) - nbytes :], dtype=np.uint8).reshape(h, w, 4)
            return np.flipud(arr).copy(), w, h
        if img_fmt == 2:
            nbytes = w * h * 3
            rgb = np.frombuffer(raw[len(raw) - nbytes :], dtype=np.uint8).reshape(h, w, 3)
            rgba = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)
            return np.flipud(rgba).copy(), w, h
    rgba, w, h = sbq.load_texture(io.BytesIO(raw))
    return rgba, w, h


def load_vtf_to_bpy_image_lty(
    vtf_rel: str,
    search_roots: list[Path],
    cache: dict[str, bpy.types.Image],
    vpk_loader=None,
) -> bpy.types.Image | None:
    rel = vtf_rel.strip("/\\").replace("\\", "/")
    if rel.lower() == "vgui/white":
        if "__white__" not in cache:
            img = bpy.data.images.new(name="vtf_white", width=4, height=4, alpha=True)
            img.pixels.foreach_set([1.0] * (4 * 4 * 4))
            img.pack()
            cache["__white__"] = img
        return cache["__white__"]
    if rel in cache:
        return cache[rel]
    raw_bytes = None
    for root in search_roots:
        p = root / "materials" / f"{rel}.vtf"
        if p.exists():
            raw_bytes = p.read_bytes()
            break
    if raw_bytes is None and vpk_loader is not None:
        try:
            _, raw_bytes = vpk_loader.read(f"materials/{rel}.vtf")
        except Exception:
            raw_bytes = None
    if raw_bytes is None:
        return None
    rgba, w, h = _decode_vtf_raw(raw_bytes)
    arr = (rgba.astype(np.float32) / 255.0).ravel()
    img = bpy.data.images.new(name=f"vtf_{Path(rel).name}", width=w, height=h, alpha=True)
    img.pixels.foreach_set(arr)
    img.pack()
    cache[rel] = img
    return img


def make_blender_material_lty(
    mat_name: str,
    vmt_kv: dict[str, str],
    search_roots: list[Path],
    img_cache: dict[str, bpy.types.Image],
    tag: str = "",
    vpk_loader=None,
) -> tuple[bpy.types.Material, bool]:
    is_nodraw = vmt_kv.get("$no_draw", "0") == "1"
    bmat = bpy.data.materials.new(name=f"{tag}_{mat_name}" if tag else mat_name)
    bmat.use_nodes = True
    nt = bmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    if is_nodraw:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        nt.links.new(tr.outputs["BSDF"], out.inputs["Surface"])
        bmat.surface_render_method = "BLENDED"
        return bmat, True

    nocull = vmt_kv.get("$nocull", "0") == "1"
    bmat.use_backface_culling = not nocull

    bt_rel = vmt_kv.get("$basetexture", "")
    img = load_vtf_to_bpy_image_lty(bt_rel, search_roots, img_cache, vpk_loader=vpk_loader) if bt_rel else None

    shader = vmt_kv.get("_shader", "vertexlitgeneric").lower()
    is_translucent = vmt_kv.get("$translucent", "0") == "1"
    is_alphatest = vmt_kv.get("$alphatest", "0") == "1"
    alpha_ref = float(vmt_kv.get("$alphatestreference", "0.45"))
    phong_b = float(vmt_kv.get("$phongboost", "0.16"))

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if shader == "unlitgeneric":
        bsdf.inputs["Roughness"].default_value = 1.0
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Emission Strength"].default_value = 1.0
    else:
        is_shiny = phong_b >= 0.70
        bsdf.inputs["Metallic"].default_value = 0.35 if is_shiny else 0.0
        bsdf.inputs["Roughness"].default_value = 0.28 if is_shiny else 0.76
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.45 if is_shiny else 0.16

    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if shader == "unlitgeneric":
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])

        if is_alphatest:
            gt = nt.nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
            gt.inputs[1].default_value = alpha_ref
            nt.links.new(gt.outputs[0], bsdf.inputs["Alpha"])
            bmat.surface_render_method = "DITHERED"
        elif is_translucent:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            bmat.surface_render_method = "BLENDED"

        if shader != "unlitgeneric" and vmt_kv.get("$emissiveblendenabled", "0") == "1":
            eb_rel = vmt_kv.get("$emissiveblendbasetexture", bt_rel)
            eb_str = float(vmt_kv.get("$emissiveblendstrength", "0.03"))
            eb_img = load_vtf_to_bpy_image_lty(eb_rel, search_roots, img_cache, vpk_loader=vpk_loader)
            if eb_img is not None:
                etex = nt.nodes.new("ShaderNodeTexImage")
                etex.image = eb_img
                nt.links.new(etex.outputs["Color"], bsdf.inputs["Emission Color"])
                bsdf.inputs["Emission Strength"].default_value = min(0.85, eb_str * 0.70)
    else:
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return bmat, False


def patch_sbq():
    sbq.load_vtf_to_bpy_image = load_vtf_to_bpy_image_lty
    sbq.make_blender_material = make_blender_material_lty
    return sbq
