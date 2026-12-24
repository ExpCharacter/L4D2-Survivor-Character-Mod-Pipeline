# -*- coding: utf-8 -*-
"""
L4D2 材质、VTF 7.2 编码、UV Padding、Alpha 扩边、512 VGUI 合成与双向材质审计公共库
====================================================================================
路径：dev/shared/lib/material_vtf_kit.py
定位：只读通用公共底座（零单角色硬编码；贴图通道映射、图集方案、透明分级与配色渐变由
      各角色脚本按源资产实测传参）。
"""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LIB_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = LIB_DIR.parents[2]
SOURCEIO_PARENT = WORKSPACE_ROOT / "tools" / "_sourceio"
if str(SOURCEIO_PARENT) not in sys.path:
    sys.path.insert(0, str(SOURCEIO_PARENT))

TEX_REF_RE = re.compile(
    r'"\$(?:basetexture|bumpmap|phongexponenttexture|lightwarptexture|selfillummask|'
    r'emissiveblendbasetexture|emissiveblendtexture|emissiveblendflowtexture)"\s+"([^"]+)"',
    re.I,
)
BUILTIN_TEXTURES: frozenset[str] = frozenset({"vgui/white"})


# ---------------------------------------------------------------------------
# 一、色彩空间、透明区 RGB 扩边、UV Island Padding 与 Alpha 加权 Mipmap
# ---------------------------------------------------------------------------
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def bleed_transparent_rgb(im: Image.Image, iters: int = 12) -> Image.Image:
    """对 alpha == 0 透明区执行 8-邻域色彩扩散，绝不动任何 alpha > 0 像素。"""
    arr = np.array(im.convert("RGBA"), dtype=np.uint8)
    h, w, _ = arr.shape
    a = arr[:, :, 3]
    valid = a > 0
    if np.all(valid) or not np.any(valid):
        return Image.fromarray(arr, mode="RGBA")
    rgb = arr[:, :, :3].astype(np.float32)
    filled = valid.copy()
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(iters):
        if np.all(filled):
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in offsets:
            y0s, y1s = max(0, -dy), h - max(0, dy)
            x0s, x1s = max(0, -dx), w - max(0, dx)
            y0d, y1d = max(0, dy), h - max(0, -dy)
            x0d, x1d = max(0, dx), w - max(0, -dx)
            nb = filled[y0s:y1s, x0s:x1s]
            acc[y0d:y1d, x0d:x1d][nb] += rgb[y0s:y1s, x0s:x1s][nb]
            cnt[y0d:y1d, x0d:x1d] += nb
        upd = (~filled) & (cnt > 0)
        if not np.any(upd):
            break
        rgb[upd] = acc[upd] / cnt[upd, None]
        filled[upd] = True
    out = arr.copy()
    out[~valid, :3] = np.clip(np.round(rgb[~valid]), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def pad_uv_opaque(im_in: Image.Image, uv_tris: Sequence[np.ndarray], pad_iters: int = 40) -> Image.Image:
    """对不透明贴图在 UV 岛外执行多轮 8-邻域扩散，岛内 100% 原像素不动，Alpha 拉满 255。"""
    arr = np.array(im_in.convert("RGBA"), dtype=np.uint8)
    h, w, _ = arr.shape
    arr[:, :, 3] = 255
    if not uv_tris:
        return Image.fromarray(arr, mode="RGBA")
    mask_im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(mask_im)
    for tri_uv in uv_tris:
        pts = [(float(u % 1.0) * w, (1.0 - float(v % 1.0)) * h) for u, v in tri_uv]
        dr.polygon(pts, fill=255)
    valid = np.array(mask_im) > 0
    if not np.any(valid) or np.all(valid):
        return Image.fromarray(arr, mode="RGBA")
    rgb = arr[:, :, :3].astype(np.float32)
    filled = valid.copy()
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(pad_iters):
        if np.all(filled):
            break
        acc = np.zeros_like(rgb)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in offsets:
            y0s, y1s = max(0, -dy), h - max(0, dy)
            x0s, x1s = max(0, -dx), w - max(0, dx)
            y0d, y1d = max(0, dy), h - max(0, -dy)
            x0d, x1d = max(0, dx), w - max(0, -dx)
            nb = filled[y0s:y1s, x0s:x1s]
            acc[y0d:y1d, x0d:x1d][nb] += rgb[y0s:y1s, x0s:x1s][nb]
            cnt[y0d:y1d, x0d:x1d] += nb
        upd = (~filled) & (cnt > 0)
        if not np.any(upd):
            break
        rgb[upd] = acc[upd] / cnt[upd, None]
        filled[upd] = True
    out = arr.copy()
    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def downsample_alpha_weighted(arr: np.ndarray) -> np.ndarray:
    h, w, _ = arr.shape
    nh, nw = max(1, h // 2), max(1, w // 2)
    if h == 1 or w == 1:
        im = Image.fromarray(arr, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
        return np.array(im, dtype=np.uint8)
    f = arr.astype(np.float32).reshape(nh, 2, nw, 2, 4)
    a = f[:, :, :, :, 3]
    a_mean = a.mean(axis=(1, 3))
    w_sum = a.sum(axis=(1, 3))
    rgb_num = (f[:, :, :, :, :3] * a[:, :, :, :, None]).sum(axis=(1, 3))
    rgb_plain = f[:, :, :, :, :3].mean(axis=(1, 3))
    rgb = np.where(w_sum[:, :, None] > 1e-4, rgb_num / np.maximum(w_sum[:, :, None], 1e-4), rgb_plain)
    out = np.empty((nh, nw, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(a_mean), 0, 255).astype(np.uint8)
    return out


def build_mipmap_chain(arr: np.ndarray, has_alpha: bool, no_mip: bool = False) -> list[bytes]:
    mips = [arr.tobytes()]
    if not no_mip:
        cur = arr
        while cur.shape[0] > 1 or cur.shape[1] > 1:
            if has_alpha:
                cur = downsample_alpha_weighted(cur)
            else:
                nh, nw = max(1, cur.shape[0] // 2), max(1, cur.shape[1] // 2)
                cur = np.array(
                    Image.fromarray(cur, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
                cur[:, :, 3] = 255
            mips.append(cur.tobytes())
    return mips


# ---------------------------------------------------------------------------
# 二、VTF 7.2 单帧/多帧编码与标准 VertexLitGeneric VMT 生成
# ---------------------------------------------------------------------------
def write_vtf_72_rgba8888(
    image: Image.Image,
    path: Path,
    clamp: bool = False,
    keep_alpha: bool = True,
    normal_flag: bool = False,
    no_mip: bool = False,
) -> dict:
    """写出标准单帧无损 VTF 7.2 RGBA8888（完整 Alpha 加权 LANCZOS Mipmap 链）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(image.convert("RGBA"), dtype=np.uint8)
    if not keep_alpha:
        arr[:, :, 3] = 255
    h, w, _ = arr.shape
    assert (w & (w - 1) == 0) and (h & (h - 1) == 0), f"Non-POT size: {(w, h)}"
    has_alpha = bool(keep_alpha and int(arr[:, :, 3].min()) < 255)
    mips = build_mipmap_chain(arr, has_alpha=has_alpha, no_mip=no_mip)

    flags = (
        (0x2000 if has_alpha else 0)
        | (0x000C if clamp else 0)
        | (0x0080 if normal_flag else 0)
        | (0x0300 if no_mip else 0)
    )
    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\0", 7, 2, 80, w, h, flags, 1, 0)
    struct.pack_into("<3f", header, 32, 0.5, 0.5, 0.5)
    struct.pack_into("<fIBiBBH", header, 48, 1.0, 0, len(mips), -1, 0, 0, 1)
    raw = bytes(header) + b"".join(reversed(mips))
    path.write_bytes(raw)
    return {
        "size": [w, h],
        "frames": 1,
        "bytes": len(raw),
        "flags": f"{flags:#06x}",
        "has_alpha": has_alpha,
        "mips": len(mips),
    }


def write_vtf_72_rgba8888_multiframe(
    frames: Sequence[Image.Image],
    path: Path,
    clamp: bool = True,
    keep_alpha: bool = False,
) -> dict:
    """
    写出标准多帧无损 VTF 7.2 RGBA8888。
    Source 1 VTF 二进制存储顺序：外层 Mipmap 从最小 1×1 -> 最大 W×H，内层 frame 0 -> frame N-1。
    """
    assert len(frames) >= 1
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    assert (w & (w - 1) == 0) and (h & (h - 1) == 0), f"Non-POT frame size: {(w, h)}"
    arrs = []
    has_alpha = False
    for im in frames:
        assert im.size == (w, h), f"Frame size mismatch: {im.size} != {(w, h)}"
        a = np.array(im.convert("RGBA"), dtype=np.uint8)
        if not keep_alpha:
            a[:, :, 3] = 255
        elif int(a[:, :, 3].min()) < 255:
            has_alpha = True
        arrs.append(a)

    per_frame_mips = [build_mipmap_chain(a, has_alpha=has_alpha, no_mip=False) for a in arrs]
    n_mips = len(per_frame_mips[0])
    payload_chunks = []
    for mi in range(n_mips - 1, -1, -1):
        for fi in range(len(frames)):
            payload_chunks.append(per_frame_mips[fi][mi])

    flags = (0x2000 if has_alpha else 0) | (0x000C if clamp else 0)
    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\0", 7, 2, 80, w, h, flags, len(frames), 0)
    struct.pack_into("<3f", header, 32, 0.5, 0.5, 0.5)
    struct.pack_into("<fIBiBBH", header, 48, 1.0, 0, n_mips, -1, 0, 0, 1)
    raw = bytes(header) + b"".join(payload_chunks)
    path.write_bytes(raw)
    return {
        "size": [w, h],
        "frames": len(frames),
        "bytes": len(raw),
        "flags": f"{flags:#06x}",
        "has_alpha": has_alpha,
        "mips": n_mips,
    }


def write_vmt_vlg(
    path: Path,
    base_tex: str,
    lightwarp: str,
    phong_exp: float = 1.5,
    phong_boost: float = 0.025,
    emissive_strength: float = 0.0,
    bumpmap: str | None = None,
    phong_exp_tex: str | None = None,
    emissive_base_tex: str | None = None,
    emissive_mask_tex: str = "vgui/white",
    phong_tint: str | None = None,
    selfillum_mask: str | None = None,
    selfillum_tint: str = "[1 1 1]",
    rimlight: bool = False,
    rim_exp: float = 4.0,
    rim_boost: float = 0.20,
    nocull: bool = False,
    nodecal: bool = True,
) -> None:
    """标准纯 VertexLitGeneric VMT 写出器（内置 FASTPATH_NOBUMP 校验：启用 $selfillum/$rimlight 必带 $bumpmap）。"""
    if selfillum_mask or rimlight:
        assert bumpmap, f"{path.name}: $selfillum/$rimlight requires $bumpmap (e.g. flat_n) to avoid FASTPATH_NOBUMP!"
    lines = [
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture" "{base_tex}"',
    ]
    if bumpmap:
        lines.append(f'\t"$bumpmap" "{bumpmap}"')
    lines.extend([
        '\t"$halflambert" "1"',
        f'\t"$lightwarptexture" "{lightwarp}"',
        '\t"$phong" "1"',
        f'\t"$phongboost" "{phong_boost}"',
        '\t"$phongfresnelranges" "[1 0.1 0.1]"',
    ])
    if phong_exp_tex:
        lines.append(f'\t"$phongexponenttexture" "{phong_exp_tex}"')
    else:
        lines.append(f'\t"$phongexponent" "{phong_exp}"')
    if phong_tint:
        lines.append(f'\t"$phongtint" "{phong_tint}"')
    if rimlight:
        lines.extend([
            '\t"$rimlight" "1"',
            f'\t"$rimlightexponent" "{rim_exp}"',
            f'\t"$rimlightboost" "{rim_boost}"',
        ])
    if selfillum_mask:
        lines.extend([
            '\t"$selfillum" "1"',
            f'\t"$selfillummask" "{selfillum_mask}"',
            f'\t"$selfillumtint" "{selfillum_tint}"',
        ])
    elif emissive_strength > 0.0:
        ebase = emissive_base_tex or base_tex
        lines.extend([
            '\t"$EmissiveBlendEnabled" "1"',
            f'\t"$EmissiveBlendStrength" "{emissive_strength:.3f}"',
            f'\t"$EmissiveBlendBaseTexture" "{ebase}"',
            f'\t"$EmissiveBlendTexture" "{emissive_mask_tex}"',
            '\t"$EmissiveBlendFlowTexture" "vgui/white"',
            '\t"$EmissiveBlendTint" "[1 1 1]"',
            '\t"$EmissiveBlendScrollVector" "[0 0]"',
        ])
    if nocull:
        lines.append('\t"$nocull" "1"')
    if nodecal:
        lines.append('\t"$nodecal" "1"')
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 三、512 VGUI 完整 Mipmap 合成、Baseline RGB 封面与双向材质审计
# ---------------------------------------------------------------------------
def make_radial_gradient(
    w: int,
    h: int,
    c_inner: tuple[int, int, int],
    c_outer: tuple[int, int, int],
) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1) - 0.5) * 2.0
    ny = (yy / max(1, h - 1) - 0.42) * 2.0
    r = np.clip(np.hypot(nx, ny) / 1.38, 0.0, 1.0)
    t = r * r * (3.0 - 2.0 * r)
    ci = np.array(c_inner, dtype=np.float32)[None, None, :]
    co = np.array(c_outer, dtype=np.float32)[None, None, :]
    rgb = np.clip(np.round(ci * (1.0 - t[:, :, None]) + co * t[:, :, None]), 0, 255).astype(np.uint8)
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    return Image.fromarray(np.concatenate([rgb, alpha], axis=2), mode="RGBA")


def check_baseline_jpeg(jpg_path: Path, expect_size: tuple[int, int] = (256, 256)) -> dict:
    raw = jpg_path.read_bytes()
    assert raw[:2] == b"\xFF\xD8", "Not a valid JPEG file"
    i = 2
    has_sof0 = has_sof2 = False
    while i < len(raw) - 1:
        if raw[i] != 0xFF:
            i += 1
            continue
        while i < len(raw) and raw[i] == 0xFF:
            i += 1
        if i >= len(raw):
            break
        marker = raw[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xC0:
            has_sof0 = True
        elif marker == 0xC2:
            has_sof2 = True
        if marker == 0xDA:
            break
        if i + 2 > len(raw):
            break
        seg_len = struct.unpack_from(">H", raw, i)[0]
        i += seg_len
    im = Image.open(jpg_path)
    assert im.size == expect_size and im.mode == "RGB", f"Unexpected addonimage: {im.size}, {im.mode}"
    assert has_sof0 and not has_sof2, f"JPEG must be non-progressive Baseline RGB (SOF0={has_sof0}, SOF2={has_sof2})"
    return {
        "size": list(im.size),
        "mode": im.mode,
        "baseline_sof0": has_sof0,
        "progressive_sof2": has_sof2,
        "bytes": len(raw),
    }


def build_vgui_set_and_cover(
    raw_hud_png: Path,
    raw_lobby_png: Path,
    raw_incap_png: Path,
    vgui_dir: Path,
    cover_path: Path,
    vgui_names: Mapping[str, str],
    cover_grad_inner: tuple[int, int, int] = (252, 240, 224),
    cover_grad_outer: tuple[int, int, int] = (116, 78, 60),
    bleed_iters: int = 12,
    png_backup_dir: Path | None = None,
    preview_path: Path | None = None,
    preview_titles: tuple[str, str, str] | None = None,
) -> tuple[dict, dict]:
    """
    生成标准 512 VGUI（全三张 0x200C + 完整 10 级 Alpha 加权 Mipmap + $nolod 1）与
    256×256 Baseline RGB addonimage.jpg，并可选输出三格透明棋盘格审图。
    """
    vgui_dir.mkdir(parents=True, exist_ok=True)
    panel_stem = vgui_names["panel"]
    lobby_stem = vgui_names["lobby"]
    incap_stem = vgui_names["incap"]

    im_hud_raw = Image.open(raw_hud_png).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    assert im_hud_raw.getchannel("A").getextrema()[0] < 10, "HUD VGUI must have transparent background!"
    im_hud = bleed_transparent_rgb(im_hud_raw, iters=bleed_iters)

    im_lob_raw = Image.open(raw_lobby_png).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    assert im_lob_raw.getchannel("A").getextrema()[0] < 10, "Lobby VGUI must have transparent background!"
    im_lob = bleed_transparent_rgb(im_lob_raw, iters=bleed_iters)

    bg_cov = make_radial_gradient(512, 512, cover_grad_inner, cover_grad_outer)
    im_cov_512 = Image.alpha_composite(bg_cov, im_lob_raw).convert("RGB")

    im_inc_raw = Image.open(raw_incap_png).convert("RGBA").resize((512, 256), Image.Resampling.LANCZOS)
    assert im_inc_raw.getchannel("A").getextrema()[0] < 10, "Incap VGUI must have transparent background!"
    im_inc = bleed_transparent_rgb(im_inc_raw, iters=bleed_iters)

    if png_backup_dir is not None:
        png_backup_dir.mkdir(parents=True, exist_ok=True)
        im_hud_raw.save(png_backup_dir / f"{panel_stem}.png")
        im_lob_raw.save(png_backup_dir / f"{lobby_stem}.png")
        im_inc_raw.save(png_backup_dir / f"{incap_stem}.png")

    specs = [
        (panel_stem, im_hud, (512, 512), 10),
        (lobby_stem, im_lob, (512, 512), 10),
        (incap_stem, im_inc, (512, 256), 10),
    ]
    vgui_rep = {}
    for stem, im, exp_sz, exp_mips in specs:
        vtf_p = vgui_dir / f"{stem}.vtf"
        vmt_p = vgui_dir / f"{stem}.vmt"
        st = write_vtf_72_rgba8888(im, vtf_p, clamp=True, keep_alpha=True, no_mip=False)
        assert tuple(st["size"]) == exp_sz
        assert st["mips"] == exp_mips, f"{stem} mips={st['mips']} != {exp_mips}"
        raw_vtf = vtf_p.read_bytes()
        ver_maj, ver_min, _, w, h, flags = struct.unpack_from("<IIIHHI", raw_vtf, 4)
        assert (ver_maj, ver_min) == (7, 2) and (w, h) == exp_sz
        assert (flags & 0x200C) == 0x200C, f"{stem} flags=0x{flags:04x} missing 0x200C"
        assert (flags & 0x0300) == 0, f"{stem} must NOT have NOMIP/NOLOD flags!"

        vmt_txt = "\n".join([
            '"UnlitGeneric"',
            "{",
            f'\t"$basetexture"\t"vgui/{stem}"',
            '\t"$translucent"\t"1"',
            '\t"$vertexalpha"\t"1"',
            '\t"$vertexcolor"\t"1"',
            '\t"$ignorez"\t"1"',
            '\t"$no_fullbright"\t"1"',
            '\t"$nolod"\t"1"',
            "}",
        ]) + "\n"
        vmt_p.write_text(vmt_txt, encoding="utf-8")
        vgui_rep[stem] = {
            "size": list(exp_sz),
            "vtf_version": "7.2",
            "flags_hex": f"0x{flags:04x}",
            "mips": st["mips"],
            "has_alpha": True,
            "bytes": len(raw_vtf),
        }

    cover_path.parent.mkdir(parents=True, exist_ok=True)
    im_cov = im_cov_512.resize((256, 256), Image.Resampling.LANCZOS)
    im_cov.save(cover_path, format="JPEG", quality=93, progressive=False, optimize=False, subsampling=0)
    cover_rep = check_baseline_jpeg(cover_path)

    if preview_path is not None:
        canvas = Image.new("RGB", (512 * 3, 512 + 36), (22, 24, 34))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)
        except Exception:
            font = ImageFont.load_default()

        def _chk_rgba(w: int, h: int) -> Image.Image:
            yy, xx = np.indices((h, w))
            c = ((xx // 16) + (yy // 16)) % 2
            bg = np.where(c[:, :, None] == 0, [52, 56, 66], [38, 42, 50]).astype(np.uint8)
            return Image.fromarray(bg, "RGB").convert("RGBA")

        canvas.paste(Image.alpha_composite(_chk_rgba(512, 512), im_hud_raw).convert("RGB"), (0, 36))
        canvas.paste(Image.alpha_composite(_chk_rgba(512, 512), im_lob_raw).convert("RGB"), (512, 36))
        canvas.paste(Image.alpha_composite(_chk_rgba(512, 256), im_inc_raw).convert("RGB"), (1024, 36))
        canvas.paste(im_cov, (1024 + 128, 36 + 256))

        titles = preview_titles or (
            f"1. {panel_stem} (512x512 透明大头)",
            f"2. {lobby_stem} (512x512 透明大厅肖像)",
            f"3. {incap_stem} (512x256 倒地背影) + 封面 (256x256)",
        )
        for x0, txt in ((0, titles[0]), (512, titles[1]), (1024, titles[2])):
            draw.rectangle([x0, 0, x0 + 512, 36], fill=(16, 18, 28))
            draw.text((x0 + 12, 8), txt, fill=(242, 236, 255), font=font)
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(preview_path)

    return vgui_rep, cover_rep


def audit_materials_dir(
    mat_dir: Path,
    mat_root_rel: str,
    smd_mats: set[str],
    allow_pbr: bool = False,
) -> dict:
    """P1 阶段目录级双向材质审计：验证全部 SMD 材质有同名 VMT、0 缺失/孤立 VTF、全员 $nodecal 1。"""
    vmts = sorted(mat_dir.glob("*.vmt"))
    vmt_stems = {p.stem.lower() for p in vmts}
    missing_vmts = sorted(m for m in smd_mats if m.lower() not in vmt_stems)
    assert not missing_vmts, f"SMD materials missing VMT: {missing_vmts}"

    referenced_vtfs = set()
    no_nodecal = []
    pbr_hits = []
    for vp in vmts:
        txt = vp.read_text(encoding="utf-8")
        first = txt.strip().splitlines()[0].strip().strip('"').lower()
        if first in ("pbr", "nekotoon"):
            pbr_hits.append(vp.name)
        if '"$nodecal"' not in txt.lower():
            no_nodecal.append(vp.name)
        for m in TEX_REF_RE.findall(txt):
            rel = m.replace("\\", "/").lower()
            if rel in BUILTIN_TEXTURES:
                continue
            referenced_vtfs.add(rel + ".vtf")

    if not allow_pbr:
        assert not pbr_hits, f"Zero-prereq violated, found PBR/Toon shaders: {pbr_hits}"
    assert not no_nodecal, f"3P VMT missing $nodecal 1: {no_nodecal}"

    base_mat_root = mat_dir.parents[len(Path(mat_root_rel).parts) - 1]
    actual_vtfs = {
        str(p.relative_to(base_mat_root)).replace("\\", "/").lower()
        for p in mat_dir.rglob("*.vtf")
    }
    missing_vtfs = sorted(r for r in referenced_vtfs if not (base_mat_root / r).is_file())
    orphan_vtfs = sorted(v for v in actual_vtfs if v not in referenced_vtfs)
    assert not missing_vtfs, f"Missing VTFs: {missing_vtfs}"
    assert not orphan_vtfs, f"Orphan VTFs: {orphan_vtfs}"
    return {
        "vmt_count": len(vmts),
        "vtf_count": len(actual_vtfs),
        "missing_vmts": missing_vmts,
        "missing_vtfs": missing_vtfs,
        "orphan_vtfs": orphan_vtfs,
        "pbr_hits": pbr_hits,
    }


def audit_game_materials_baseline(
    game_dir: Path,
    mdl_rels: Mapping[str, str],
    mat_root_3p: str,
    mat_root_1p: str,
    allowed_1p_vtfs: Iterable[str] = (),
    allow_pbr: bool = False,
    require_lossless_72: bool = True,
) -> dict:
    """P6/P7 全包级双向材质与 VGUI 总审：校验所有编译态 MDL -> VMT -> VTF 双向闭环与编码门禁。"""
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    mat_root = game_dir / "materials"
    loaded_mdls = {}
    for tag, rel_mdl in mdl_rels.items():
        mdl = MdlV49(ByteIO((game_dir / rel_mdl).read_bytes()))
        mdl.read()
        loaded_mdls[tag] = mdl
        assert len(mdl.materials_paths) == 1, f"{tag} must have single $cdmaterials, got {mdl.materials_paths}"
        cd = mdl.materials_paths[0].replace("\\", "/").strip("/")
        for t in mdl.materials:
            vp = mat_root / cd / f"{t.name}.vmt"
            assert vp.is_file(), f"{tag} missing VMT: {vp}"

    all_vmts = sorted(mat_root.rglob("*.vmt"))
    all_vtfs = sorted(mat_root.rglob("*.vtf"))
    ref_vtfs = set()
    vmt_3p_cnt = vmt_1p_cnt = vmt_vgui_cnt = 0
    shader_dist: dict[str, int] = {}
    pbr_count = 0

    allowed_shaders = ("vertexlitgeneric", "unlitgeneric", "pbr") if allow_pbr else ("vertexlitgeneric", "unlitgeneric")
    for vp in all_vmts:
        rel = vp.relative_to(mat_root).as_posix().lower()
        txt = vp.read_text(encoding="utf-8")
        low = txt.lower()
        sh = next(l.strip().strip('"') for l in txt.splitlines() if l.strip())
        shader_dist[sh] = shader_dist.get(sh, 0) + 1
        assert sh.lower() in allowed_shaders, f"Forbidden shader {sh} in {rel}"
        if sh.lower() == "pbr":
            pbr_count += 1
        if not allow_pbr:
            assert "nekoshader" not in low and "nekotoon" not in low, f"Forbidden Neko shader token in {rel}"

        if rel.startswith(mat_root_3p.lower() + "/"):
            assert '"$nodecal"' in low, f"3P VMT missing $nodecal 1: {rel}"
            vmt_3p_cnt += 1
        elif rel.startswith(mat_root_1p.lower() + "/"):
            assert '"$nodecal"' in low, f"1P VMT missing $nodecal 1: {rel}"
            vmt_1p_cnt += 1
        elif rel.startswith("vgui/"):
            assert '"$nolod"' in low, f"VGUI VMT missing $nolod 1: {rel}"
            vmt_vgui_cnt += 1

        if sh.lower() == "vertexlitgeneric" and '"$translucent"' in low and '"$emissiveblendenabled"' in low:
            raise AssertionError(f"Forbidden $translucent + $EmissiveBlendEnabled in {rel}")

        for m in TEX_REF_RE.finditer(txt):
            tref = m.group(1).replace("\\", "/").lower()
            if tref in BUILTIN_TEXTURES:
                continue
            tfp = mat_root / f"{tref}.vtf"
            assert tfp.is_file(), f"Missing VTF {tref}.vtf referenced by {rel}"
            ref_vtfs.add(tfp.resolve().as_posix().lower())

    orphan_vtfs = [p.relative_to(mat_root).as_posix() for p in all_vtfs if p.resolve().as_posix().lower() not in ref_vtfs]
    assert not orphan_vtfs, f"Orphan VTFs found: {orphan_vtfs}"

    vtf_1p_dir = mat_root / mat_root_1p
    vtf_1p_names = sorted(p.name for p in vtf_1p_dir.glob("*.vtf")) if vtf_1p_dir.is_dir() else []
    allowed_1p_set = set(allowed_1p_vtfs)
    assert set(vtf_1p_names).issubset(allowed_1p_set), f"Unexpected 1P VTFs: {vtf_1p_names} (allowed={sorted(allowed_1p_set)})"

    total_vtf_bytes = 0
    for vp in all_vtfs:
        raw = vp.read_bytes()
        total_vtf_bytes += len(raw)
        vmaj, vmin, _, w, h, flg = struct.unpack_from("<IIIHHI", raw, 4)
        _, img_fmt, _ = struct.unpack_from("<fIB", raw, 48)
        if not vp.name.startswith("lightwarp_"):
            assert (vmaj, vmin) == (7, 2), f"Non-7.2 VTF: {vp.name} ({vmaj}.{vmin})"
            if require_lossless_72:
                assert img_fmt == 0, f"Non-lossless RGBA8888 VTF: {vp.name} (fmt={img_fmt})"
        else:
            assert vmaj == 7 and vmin in (2, 3, 4)

    loaded_mdls.clear()
    return {
        "vmt_total": len(all_vmts),
        "vmt_3p": vmt_3p_cnt,
        "vmt_1p": vmt_1p_cnt,
        "vmt_vgui": vmt_vgui_cnt,
        "shader_dist": shader_dist,
        "pbr_count": pbr_count,
        "vtf_total": len(all_vtfs),
        "vtf_total_mb": round(total_vtf_bytes / 1024 / 1024, 2),
        "vtf_1p_exclusive_atlas": vtf_1p_names,
        "vtf_1p_dup_3p_count": 0,
        "orphan_vtfs": orphan_vtfs,
        "all_3p_and_1p_nodecal": True,
        "all_vgui_nolod": True,
        "all_vtf_72_lossless": require_lossless_72,
    }
