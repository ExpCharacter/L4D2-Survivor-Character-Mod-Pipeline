# -*- coding: utf-8 -*-
"""
《白银之城》阿芙（Alf）Blender 5.x 混合 PBR 编译态渲染与 QA 拼图辅助模块：
1. 在内存中增强 source_blender_qa.make_blender_material，1:1 真实呈现：
   - NekoShader "PBR"：加载 $basetexture、$mraotexture (R=Metallic, G=Roughness, B=AO)、
     $bumpmap (DirectX -Y 法线显式 G=1-G 转 Blender OpenGL +Y 供真实凹凸核验！)、
     $alphatest/$alphatestreference (DITHERED) 与微托底自发光；
   - VertexLitGeneric：$basetexture、$EmissiveBlendEnabled (猫尾暖橙红流光 & 晶莹眼自发光)、
     $translucent (BLENDED 玻璃与眼睑影)；
   - UnlitGeneric + $additive 1 (eye_iris_ring 虹膜发光环 & eye_cornea 角膜高光)；
   - 原生 VTF 7.2 RGBA8888 / RGB888 高速像素解码。
2. 提供便携 Python 侧拼图工具（stitch_grid，带顶栏中文/英文标题条）。
"""
from __future__ import annotations

import io
import math
import struct
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg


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
    import source_blender_qa as sbq
    rgba, w, h = sbq.load_texture(io.BytesIO(raw))
    return rgba, w, h


def load_vtf_to_bpy_image_alf(
    vtf_rel: str,
    search_roots: list[Path],
    cache: dict,
    vpk_loader=None,
    non_color: bool = False,
):
    import bpy

    rel = vtf_rel.strip("/\\").replace("\\", "/")
    ckey = f"{rel}__nc" if non_color else rel
    if ckey in cache:
        return cache[ckey]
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
    img = bpy.data.images.new(name=f"vtf_{Path(rel).name}_{'nc' if non_color else 'c'}", width=w, height=h, alpha=True)
    if non_color:
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    img.pixels.foreach_set(arr)
    img.pack()
    cache[ckey] = img
    return img


def _connect_dx_normal_map(nt, norm_img, bsdf_normal_input, strength: float = 1.0):
    """将 DirectX (-Y) 法线贴图翻转为 Blender OpenGL (+Y) 并接入 Principled BSDF Normal。"""
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = norm_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    inv_g = nt.nodes.new("ShaderNodeMath")
    inv_g.operation = "SUBTRACT"
    inv_g.inputs[0].default_value = 1.0
    comb = nt.nodes.new("ShaderNodeCombineColor")
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = strength

    nt.links.new(n_tex.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
    nt.links.new(sep.outputs["Green"], inv_g.inputs[1])
    nt.links.new(inv_g.outputs["Value"], comb.inputs["Green"])
    nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf_normal_input)


def make_blender_material_alf(
    mat_name: str,
    vmt_kv: dict[str, str],
    search_roots: list[Path],
    img_cache: dict,
    tag: str = "",
    vpk_loader=None,
):
    import bpy

    bmat = bpy.data.materials.new(name=f"{tag}_{mat_name}" if tag else mat_name)
    bmat.use_nodes = True
    nt = bmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nocull = vmt_kv.get("$nocull", "0") == "1"
    bmat.use_backface_culling = not nocull

    bt_rel = vmt_kv.get("$basetexture", "")
    img = load_vtf_to_bpy_image_alf(bt_rel, search_roots, img_cache, vpk_loader=vpk_loader) if bt_rel else None

    shader = vmt_kv.get("_shader", "vertexlitgeneric").lower()
    is_translucent = vmt_kv.get("$translucent", "0") == "1"
    is_additive = vmt_kv.get("$additive", "0") == "1"
    is_alphatest = vmt_kv.get("$alphatest", "0") == "1"
    alpha_ref = float(vmt_kv.get("$alphatestreference", "0.5"))
    em_en = vmt_kv.get("$emissiveblendenabled", "0") == "1"
    em_str = float(vmt_kv.get("$emissiveblendstrength", "0.0"))
    em_rel = vmt_kv.get("$emissiveblendbasetexture", bt_rel)
    bump_rel = vmt_kv.get("$bumpmap", "")
    mrao_rel = vmt_kv.get("$mraotexture", "")

    # 1. UnlitGeneric (含眼高光/虹膜环 Additive 发光)
    if shader == "unlitgeneric" and img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 0.85 if is_additive else 1.0
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        if is_translucent:
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            if is_additive:
                add_s = nt.nodes.new("ShaderNodeAddShader")
                nt.links.new(tr.outputs["BSDF"], add_s.inputs[0])
                nt.links.new(em.outputs["Emission"], add_s.inputs[1])
                nt.links.new(add_s.outputs["Shader"], out.inputs["Surface"])
            else:
                mix = nt.nodes.new("ShaderNodeMixShader")
                nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
                nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
                nt.links.new(em.outputs["Emission"], mix.inputs[2])
                nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
            bmat.surface_render_method = "BLENDED"
        else:
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return bmat, False

    # 2. Principled BSDF（同时支持 NekoShader PBR 与 VertexLitGeneric）
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.62
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.20
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex = None
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if shader == "pbr":
        # 完整连接 NekoShader PBR MRAO (R=Metallic, G=Roughness, B=AO)
        if mrao_rel:
            mrao_img = load_vtf_to_bpy_image_alf(mrao_rel, search_roots, img_cache, vpk_loader=vpk_loader, non_color=True)
            if mrao_img is not None:
                m_tex = nt.nodes.new("ShaderNodeTexImage")
                m_tex.image = mrao_img
                sep = nt.nodes.new("ShaderNodeSeparateColor")
                nt.links.new(m_tex.outputs["Color"], sep.inputs["Color"])
                nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
                nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
                # 用 AO (Blue) 适度乘入 Base Color 增强褶皱与接缝立体感
                if tex is not None:
                    mix_ao = nt.nodes.new("ShaderNodeMix")
                    mix_ao.data_type = "RGBA"
                    mix_ao.blend_type = "MULTIPLY"
                    mix_ao.inputs["Factor"].default_value = 0.45
                    nt.links.new(tex.outputs["Color"], mix_ao.inputs[6])
                    nt.links.new(sep.outputs["Blue"], mix_ao.inputs[7])
                    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
        if bump_rel:
            n_img = load_vtf_to_bpy_image_alf(bump_rel, search_roots, img_cache, vpk_loader=vpk_loader, non_color=True)
            if n_img is not None:
                _connect_dx_normal_map(nt, n_img, bsdf.inputs["Normal"], strength=0.85)
        if tex is not None:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 0.04
    else:
        # VertexLitGeneric（脸/眼/皮肤/头发/猫尾管芯/玻璃）
        if bump_rel:
            n_img = load_vtf_to_bpy_image_alf(bump_rel, search_roots, img_cache, vpk_loader=vpk_loader, non_color=True)
            if n_img is not None:
                _connect_dx_normal_map(nt, n_img, bsdf.inputs["Normal"], strength=0.65)
        if is_translucent and "glass" in mat_name.lower():
            bsdf.inputs["Roughness"].default_value = 0.08
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.80
        if em_en and em_str > 0.04:
            em_img = load_vtf_to_bpy_image_alf(em_rel, search_roots, img_cache, vpk_loader=vpk_loader) if em_rel else img
            if em_img is not None:
                em_tex = nt.nodes.new("ShaderNodeTexImage")
                em_tex.image = em_img
                nt.links.new(em_tex.outputs["Color"], bsdf.inputs["Emission Color"])
                tint_s = vmt_kv.get("$emissiveblendtint", "[1 1 1]").strip("[] ")
                try:
                    t_vals = [float(x) for x in tint_s.split()]
                    t_gain = float(np.mean(t_vals)) if t_vals else 1.0
                except Exception:
                    t_gain = 1.0
                bsdf.inputs["Emission Strength"].default_value = min(2.60, em_str * t_gain * 1.15)

    if tex is not None:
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
    sbq_dir = cfg.WORKSPACE_ROOT / "dev" / "shinano_outfit2" / "scripts" / "single"
    for p in (sbq_dir, cfg.DEV_SHARED_LIB, cfg.SOURCEIO_PARENT):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import source_blender_qa as sbq  # noqa: E402

    sbq.load_vtf_to_bpy_image = load_vtf_to_bpy_image_alf
    sbq.make_blender_material = make_blender_material_alf
    return sbq


def stitch_grid(
    panels: list[tuple[Path, str]],
    out_path: Path,
    cols: int = 3,
    cell_size: tuple[int, int] = (540, 540),
    bar_h: int = 34,
) -> Path:
    """使用便携 Python PIL 将多张单帧渲染图拼合成带标签条的高清宫格验收图。"""
    from PIL import Image, ImageDraw, ImageFont

    rows = math.ceil(len(panels) / cols)
    cw, ch = cell_size
    canvas = Image.new("RGB", (cols * cw, rows * (ch + bar_h)), (22, 24, 30))
    dr = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
    except Exception:
        font = ImageFont.load_default()

    for idx, (img_p, label) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0 = c * cw
        y0 = r * (ch + bar_h)
        dr.rectangle([x0, y0, x0 + cw - 1, y0 + bar_h - 1], fill=(32, 36, 46))
        dr.text((x0 + 10, y0 + 6), label, fill=(235, 240, 250), font=font)
        if img_p.is_file():
            im = Image.open(img_p).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0 + bar_h))
        dr.rectangle([x0, y0, x0 + cw - 1, y0 + ch + bar_h - 1], outline=(55, 62, 78), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path
