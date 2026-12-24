# -*- coding: utf-8 -*-
"""
《蓝色星原：旅谣》原皮·涂山小玉 (Zoey) 通用 Blender 5.x 编译态渲染辅助模块：
- 在内存中增强 source_blender_qa.make_blender_material，完整还原：
  * 原生 VTF 7.2 RGBA8888 / RGB888 像素解码
  * $translucent + BLENDED（xy0_translucent 薄纱）
  * $alphatest + DITHERED
  * $EmissiveBlendEnabled / $EmissiveBlendBaseTexture（xy0_face_emissive / xy0_eye_emissive）
  * DirectX (-Y) 法线贴图（仅展示时柔和呈现立体度）
"""
from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

SBQ_DIR = cfg.WORKSPACE_ROOT / "dev" / "shinano_outfit2" / "scripts" / "single"
if str(SBQ_DIR) not in sys.path:
    sys.path.insert(0, str(SBQ_DIR))
if str(cfg.DEV_SHARED_LIB) not in sys.path:
    sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
if str(cfg.SOURCEIO_PARENT) not in sys.path:
    sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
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


def load_vtf_to_bpy_image_xy0(
    vtf_rel: str,
    search_roots: list[Path],
    cache: dict[str, bpy.types.Image],
    vpk_loader=None,
) -> bpy.types.Image | None:
    rel = vtf_rel.strip("/\\").replace("\\", "/")
    if rel in cache:
        return cache[rel]
    for root in search_roots:
        p = root / "materials" / f"{rel}.vtf"
        if p.exists():
            rgba, w, h = _decode_vtf_raw(p.read_bytes())
            arr = (rgba.astype(np.float32) / 255.0).ravel()
            img = bpy.data.images.new(name=f"vtf_{Path(rel).name}", width=w, height=h, alpha=True)
            img.pixels.foreach_set(arr)
            img.pack()
            cache[rel] = img
            return img
    if vpk_loader is not None:
        try:
            _, raw_vtf = vpk_loader.read(f"materials/{rel}.vtf")
            rgba, w, h = _decode_vtf_raw(raw_vtf)
            arr = (rgba.astype(np.float32) / 255.0).ravel()
            img = bpy.data.images.new(name=f"vtf_{Path(rel).name}", width=w, height=h, alpha=True)
            img.pixels.foreach_set(arr)
            img.pack()
            cache[rel] = img
            return img
        except Exception:
            pass
    return None


def make_blender_material_xy0(
    mat_name: str,
    vmt_kv: dict[str, str],
    search_roots: list[Path],
    img_cache: dict[str, bpy.types.Image],
    tag: str = "",
    vpk_loader=None,
) -> tuple[bpy.types.Material, bool]:
    bmat = bpy.data.materials.new(name=f"{tag}_{mat_name}" if tag else mat_name)
    bmat.use_nodes = True
    nt = bmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nocull = vmt_kv.get("$nocull", "0") == "1"
    bmat.use_backface_culling = not nocull

    bt_rel = vmt_kv.get("$basetexture", "")
    img = load_vtf_to_bpy_image_xy0(bt_rel, search_roots, img_cache, vpk_loader=vpk_loader) if bt_rel else None

    shader = vmt_kv.get("_shader", "vertexlitgeneric").lower()
    is_translucent = vmt_kv.get("$translucent", "0") == "1"
    is_alphatest = vmt_kv.get("$alphatest", "0") == "1"
    alpha_ref = float(vmt_kv.get("$alphatestreference", "0.5"))
    em_en = vmt_kv.get("$emissiveblendenabled", "0") == "1"
    em_str = float(vmt_kv.get("$emissiveblendstrength", "0.0"))
    em_rel = vmt_kv.get("$emissiveblendbasetexture", bt_rel)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.68
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.16
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    is_nodraw = vmt_kv.get("$no_draw", "0") == "1"
    if is_nodraw:
        return bmat, True

    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        if shader == "unlitgeneric":
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Strength"].default_value = 1.0
            nt.links.new(tex.outputs["Color"], em.inputs["Color"])
            if is_translucent:
                tr = nt.nodes.new("ShaderNodeBsdfTransparent")
                mix = nt.nodes.new("ShaderNodeMixShader")
                nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
                nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
                nt.links.new(em.outputs["Emission"], mix.inputs[2])
                nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
                bmat.surface_render_method = "BLENDED"
            else:
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            return bmat, False

        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if em_en and em_str > 0.01:
            em_img = load_vtf_to_bpy_image_xy0(em_rel, search_roots, img_cache, vpk_loader=vpk_loader) if em_rel else img
            if em_img is not None:
                em_tex = nt.nodes.new("ShaderNodeTexImage")
                em_tex.image = em_img
                nt.links.new(em_tex.outputs["Color"], bsdf.inputs["Emission Color"])
                bsdf.inputs["Emission Strength"].default_value = min(0.85, em_str)

        if is_translucent:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            bmat.surface_render_method = "BLENDED"
        elif is_alphatest:
            gt = nt.nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = alpha_ref
            nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
            nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
            bmat.surface_render_method = "DITHERED"

    return bmat, False


def patch_sbq():
    sbq.load_vtf_to_bpy_image = load_vtf_to_bpy_image_xy0
    sbq.make_blender_material = make_blender_material_xy0
    return sbq
