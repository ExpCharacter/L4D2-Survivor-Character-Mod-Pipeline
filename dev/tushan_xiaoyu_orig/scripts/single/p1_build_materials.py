# -*- coding: utf-8 -*-
"""
P1 材质与贴图管线（41 -> 16 槽、极致无损 VTF 7.2 RGBA8888、兔女郎 v1.1.0 暖蜜桃色调校准、RG 法线重建 Z）：
1. 全部模型贴图输出标准无损 VTF 7.2 RGBA8888（LANCZOS / Alpha 加权 / 法线单位化完整 Mipmap 链）；
2. 专属无损暖蜜桃皮肤光影曲线 xy0_lightwarp_skin.vtf (256x16 RGBA8888, flags=0x000C) + 复用 lightwarp_anime.vtf；
3. 脸部 xy0_face.vtf：直接复用兔女郎同源暖蜜桃 Face.png (UV 100% 重合) 经黑边净洗 + 融合校色原皮洁白口腔牙齿
   + 眼白 [7] 去紫净化 + 220 轮 UV Padding，中位数对齐 [255, 234, 222]；同步生成 xy0_face_emissive.vtf；
4. 皮肤核心去紫：分别对 Cloth_Skin [27] 与 Prop_Skin [35] 的 UV 掩码（2px 羽化）数值精确求解软肩增益，
   将发紫偏色 (Prop_Skin B-G=+7.0, Cloth_Skin B-G=+2.0) 精准校准对齐至兔女郎成品暖蜜桃体肤 [246, 218, 212] (B-G=-6.0)；
5. 头发 xy0_hair / xy0_hair01：源用 hair_005_all / hair01_005_all（替代剔除叠壳），去灰提亮对齐兔女郎樱花粉 [213, 178, 193]；
6. 眼部 xy0_eye / xy0_eye_emissive：离线 Alpha-Over 烘焙 eye_006_Hi01 + Hi02，线性光空间合成防手电过曝自发光；
7. RG 双通道压缩法线重建 Z：对 cloth_006_n / clothtail_006_n / clothtrans_006_n 仅读 R/G 翻转 DirectX (-Y)
   并由 nz = sqrt(max(0.01, 1 - nx^2 - ny^2)) 重建单位法线 + 合成 ilm G(Metallic)/B(Roughness) Alpha Phong Mask；
8. 半透明薄纱专用 xy0_clothtrans_alpha.vtf：保留真 Alpha + 12 轮透明区 RGB 扩边，xy0_translucent 纯 $translucent 1 + $nocull 1
   严格禁用 $EmissiveBlendEnabled；
9. 16 份纯 VertexLitGeneric 3P VMT 全带 $nodecal 1，硬断言 0 缺失、0 孤立 VTF，并输出色差对比审图。
"""
from __future__ import annotations

import json
import math
import re
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

TEX_REF_RE = re.compile(
    r'"\$(?:basetexture|bumpmap|lightwarptexture|selfillummask|emissiveblendbasetexture|emissiveblendtexture|emissiveblendflowtexture)"\s+"([^"]+)"',
    re.I,
)
BUILTIN_TEXTURES = {"vgui/white"}


# ---------------------------------------------------------------------------
# 通用图像与 VTF 7.2 RGBA8888 编解码原语
# ---------------------------------------------------------------------------
def _dilate_mask_8(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    m = mask.astype(bool, copy=True)
    for _ in range(steps):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = (
            p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        )
    return m


def _rasterize_uv_mask(uv_polys_gl: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    w, h = size
    mask_im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(mask_im)
    for tri_uv in uv_polys_gl:
        pts = [(float(u % 1.0) * w, (1.0 - float(v % 1.0)) * h) for u, v in tri_uv]
        dr.polygon(pts, fill=255)
    return np.array(mask_im) > 0


def _diffuse_from_mask_rgb(rgb_u8: np.ndarray, valid_mask: np.ndarray, iters: int = 8) -> np.ndarray:
    h, w, _ = rgb_u8.shape
    data = rgb_u8.astype(np.float32)
    filled = valid_mask.astype(bool, copy=True)
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(iters):
        if np.all(filled):
            break
        acc = np.zeros_like(data)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in offsets:
            y0s, y1s = max(0, -dy), h - max(0, dy)
            x0s, x1s = max(0, -dx), w - max(0, dx)
            y0d, y1d = max(0, dy), h - max(0, -dy)
            x0d, x1d = max(0, dx), w - max(0, -dx)
            nb_f = filled[y0s:y1s, x0s:x1s].astype(np.float32)
            acc[y0d:y1d, x0d:x1d] += data[y0s:y1s, x0s:x1s] * nb_f[:, :, None]
            cnt[y0d:y1d, x0d:x1d] += nb_f
        upd = (~filled) & (cnt > 0)
        if not np.any(upd):
            break
        data[upd] = acc[upd] / cnt[upd, None]
        filled[upd] = True
    return np.clip(np.round(data), 0, 255).astype(np.uint8)


def clean_black_bg_fringe(
    im_in: Image.Image,
    protect_mask: np.ndarray | None = None,
    black_thresh: int = 12,
    ring_width: int = 2,
) -> Image.Image:
    arr = np.array(im_in.convert("RGBA"), dtype=np.uint8)
    rgb = arr[:, :, :3]
    is_black = rgb.max(axis=2) < black_thresh
    if not np.any(is_black):
        return Image.fromarray(arr, mode="RGBA")
    fringe = _dilate_mask_8(is_black, ring_width) & (~is_black)
    if protect_mask is not None:
        fringe = fringe & (~protect_mask)
    safe_src = (~is_black) & (~fringe)
    if not np.any(safe_src):
        return Image.fromarray(arr, mode="RGBA")
    cleaned_rgb = _diffuse_from_mask_rgb(rgb, safe_src, iters=ring_width + 6)
    out = arr.copy()
    replace_mask = fringe | is_black
    if protect_mask is not None:
        replace_mask = replace_mask & (~protect_mask)
    out[replace_mask, :3] = cleaned_rgb[replace_mask]
    out[:, :, 3] = 255
    return Image.fromarray(out, mode="RGBA")


def bleed_transparent_rgb(im: Image.Image, iters: int = 12, alpha_thresh: int = 8) -> Image.Image:
    """对低 Alpha 透明区执行 8-邻域 RGB 扩边（严格不动 alpha > alpha_thresh 的有效像素），杜绝透明黑边。"""
    arr = np.array(im.convert("RGBA"), dtype=np.uint8)
    h, w, _ = arr.shape
    a = arr[:, :, 3]
    valid = a > alpha_thresh
    if np.all(valid) or not np.any(valid):
        return Image.fromarray(arr, mode="RGBA")
    rgb = _diffuse_from_mask_rgb(arr[:, :, :3], valid, iters=iters)
    out = arr.copy()
    out[~valid, :3] = rgb[~valid]
    return Image.fromarray(out, mode="RGBA")


def pad_uv_islands(
    im_in: Image.Image,
    uv_polys_gl: list[np.ndarray],
    pad_iters: int = 40,
    keep_alpha: bool = False,
) -> Image.Image:
    arr = np.array(im_in.convert("RGBA"), dtype=np.uint8)
    h, w, _ = arr.shape
    if not keep_alpha:
        arr[:, :, 3] = 255
    if not uv_polys_gl:
        return Image.fromarray(arr, mode="RGBA")
    valid = _rasterize_uv_mask(uv_polys_gl, (w, h))
    if not np.any(valid) or np.all(valid):
        return Image.fromarray(arr, mode="RGBA")
    ch = 4 if keep_alpha else 3
    data = arr[:, :, :ch].astype(np.float32)
    filled = valid.copy()
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for _ in range(pad_iters):
        if np.all(filled):
            break
        acc = np.zeros_like(data)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in offsets:
            y0s, y1s = max(0, -dy), h - max(0, dy)
            x0s, x1s = max(0, -dx), w - max(0, dx)
            y0d, y1d = max(0, dy), h - max(0, -dy)
            x0d, x1d = max(0, dx), w - max(0, -dx)
            nb_f = filled[y0s:y1s, x0s:x1s].astype(np.float32)
            acc[y0d:y1d, x0d:x1d] += data[y0s:y1s, x0s:x1s] * nb_f[:, :, None]
            cnt[y0d:y1d, x0d:x1d] += nb_f
        upd = (~filled) & (cnt > 0)
        if not np.any(upd):
            break
        data[upd] = acc[upd] / cnt[upd, None]
        filled[upd] = True
    out = arr.copy()
    out[:, :, :ch] = np.clip(np.round(data), 0, 255).astype(np.uint8)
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


def downsample_normal_with_mask(arr: np.ndarray) -> np.ndarray:
    h, w, _ = arr.shape
    nh, nw = max(1, h // 2), max(1, w // 2)
    if h == 1 or w == 1:
        im = Image.fromarray(arr, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
        return np.array(im, dtype=np.uint8)
    f = arr.astype(np.float32).reshape(nh, 2, nw, 2, 4)
    nvec = f[:, :, :, :, :3] / 127.5 - 1.0
    nmean = nvec.mean(axis=(1, 3))
    nlen = np.linalg.norm(nmean, axis=-1, keepdims=True)
    nunit = np.where(nlen > 1e-4, nmean / np.maximum(nlen, 1e-4), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    amean = f[:, :, :, :, 3].mean(axis=(1, 3))
    out = np.empty((nh, nw, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(np.round((nunit * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(amean), 0, 255).astype(np.uint8)
    return out


def write_vtf_72_rgba8888(
    image: Image.Image,
    path: Path,
    clamp: bool = False,
    keep_alpha: bool = True,
    is_normal: bool = False,
) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = image.convert("RGBA")
    arr = np.array(im, dtype=np.uint8)
    if not keep_alpha:
        arr[:, :, 3] = 255
    h, w, _ = arr.shape
    assert (w & (w - 1) == 0) and (h & (h - 1) == 0), f"Non-POT texture size: {(w, h)}"
    has_alpha = bool(keep_alpha and int(arr[:, :, 3].min()) < 255)
    mips = [arr.tobytes()]
    cur = arr
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        if is_normal:
            cur = downsample_normal_with_mask(cur)
        elif has_alpha:
            cur = downsample_alpha_weighted(cur)
        else:
            nh, nw = max(1, cur.shape[0] // 2), max(1, cur.shape[1] // 2)
            cur = np.array(Image.fromarray(cur, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
            cur[:, :, 3] = 255
        mips.append(cur.tobytes())
    flags = (0x2000 if has_alpha else 0) | (0x000C if clamp else 0) | (0x0080 if is_normal else 0)
    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\0", 7, 2, 80, w, h, flags, 1, 0)
    struct.pack_into("<3f", header, 32, 0.5, 0.5, 0.5)
    struct.pack_into("<fIBiBBH", header, 48, 1.0, 0, len(mips), -1, 0, 0, 1)
    path.write_bytes(header + b"".join(reversed(mips)))
    return (w, h)


# ---------------------------------------------------------------------------
# 色彩校准、法线重建 Z、眼部烘焙与 VMT 生成器
# ---------------------------------------------------------------------------
def apply_soft_anime_gain_arr(
    arr_rgba: np.ndarray,
    gains: tuple[float, float, float],
    shadow_protect: float = 0.26,
    knee: float = 0.90,
) -> np.ndarray:
    x = arr_rgba[:, :, :3].astype(np.float32) / 255.0
    lum = 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
    t_sh = np.clip((lum - 0.05) / max(1e-4, shadow_protect - 0.05), 0.0, 1.0)
    w_sh = t_sh * t_sh * (3.0 - 2.0 * t_sh)
    g = np.array(gains, dtype=np.float32)[None, None, :]
    eff_g = 1.0 + w_sh[:, :, None] * (g - 1.0)
    y = x * eff_g
    over = y > knee
    y_soft = np.where(over, knee + (1.0 - knee) * np.tanh((y - knee) / max(1e-4, 1.0 - knee)), y)
    out = arr_rgba.copy()
    out[:, :, :3] = np.clip(np.round(y_soft * 255.0), 0, 255).astype(np.uint8)
    return out


def solve_soft_gains_for_median(
    arr_rgba: np.ndarray,
    mask: np.ndarray,
    target_med: tuple[float, float, float],
    shadow_protect: float = 0.22,
    knee: float = 0.90,
) -> tuple[float, float, float]:
    """针对单张贴图指定 UV 掩码区，二分精确求解三通道软肩增益，使输出中位数误差 < 0.5 阶。"""
    px = arr_rgba[mask, :3].astype(np.float32) / 255.0
    lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
    t_sh = np.clip((lum - 0.05) / max(1e-4, shadow_protect - 0.05), 0.0, 1.0)
    w_sh = t_sh * t_sh * (3.0 - 2.0 * t_sh)
    gains = []
    for c in range(3):
        lo, hi = 0.70, 2.20
        tgt = target_med[c] / 255.0
        xc = px[:, c]
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            yc = xc * (1.0 + w_sh * (mid - 1.0))
            yc_s = np.where(yc > knee, knee + (1.0 - knee) * np.tanh((yc - knee) / max(1e-4, 1.0 - knee)), yc)
            if float(np.median(yc_s)) < tgt:
                lo = mid
            else:
                hi = mid
        gains.append(round(0.5 * (lo + hi), 4))
    return (gains[0], gains[1], gains[2])


def rgb_hue_deg(rgb: tuple[float, float, float]) -> float:
    r, g, b = [x / 255.0 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d < 1e-6:
        return 0.0
    if mx == r:
        h = ((g - b) / d) % 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return round(h * 60.0, 2)


def build_directx_normal_reconstruct_z(
    norm_rg_path: Path,
    ilm_path: Path,
    uv_polys_gl: list[np.ndarray],
    normal_strength: float = 0.72,
    pad_iters: int = 40,
) -> Image.Image:
    """
    针对 RG 双通道压缩法线（cloth_006_n / clothtail_006_n / clothtrans_006_n）：
    仅读取 R/G 通道，执行 OpenGL(+Y) -> DirectX(-Y) 翻转，按 nz = sqrt(max(0.01, 1 - nx^2 - ny^2))
    单位化重建 B 通道，并由 *_ilm.png 的 G(Metallic) / B(Roughness) 合成 Alpha Phong Specular Mask。
    """
    n_im = Image.open(norm_rg_path).convert("RGB")
    ilm_im = Image.open(ilm_path).convert("RGB")
    if ilm_im.size != n_im.size:
        ilm_im = ilm_im.resize(n_im.size, Image.Resampling.LANCZOS)

    n_arr = np.array(n_im, dtype=np.float32) / 127.5 - 1.0
    nx = np.clip(n_arr[:, :, 0], -1.0, 1.0) * normal_strength
    ny = -np.clip(n_arr[:, :, 1], -1.0, 1.0) * normal_strength  # OpenGL +Y -> DirectX -Y
    nz = np.sqrt(np.maximum(0.01, 1.0 - np.clip(nx * nx + ny * ny, 0.0, 0.99)))
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= n_len
    ny /= n_len
    nz /= n_len

    ilm = np.array(ilm_im, dtype=np.float32) / 255.0
    metallic = ilm[:, :, 1]   # G = Metallic
    roughness = ilm[:, :, 2]  # B = Roughness
    smoothness = 1.0 - roughness
    phong_mask = np.clip(0.14 + 0.42 * (smoothness ** 1.4) + 0.48 * metallic, 0.08, 0.98)

    out = np.empty((n_arr.shape[0], n_arr.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = np.clip(np.round((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(np.round((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(np.round((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(phong_mask * 255.0), 0, 255).astype(np.uint8)

    im_out = Image.fromarray(out, mode="RGBA")
    return pad_uv_islands(im_out, uv_polys_gl, pad_iters=pad_iters, keep_alpha=True)


def build_warm_skin_lightwarp(width: int = 256, height: int = 16) -> Image.Image:
    """100% 复刻兔女郎小玉 v1.1.0 专属无损暖蜜桃皮肤光影曲线 ([74, 60, 57] -> [76, 76, 76], 42%..58%)。"""
    t = np.linspace(0.0, 1.0, width, dtype=np.float32)
    u = np.clip((t - 0.42) / (0.58 - 0.42), 0.0, 1.0)
    s = u * u * (3.0 - 2.0 * u)
    c_dark = np.array([74.0, 60.0, 57.0], dtype=np.float32)[None, :]
    c_bright = np.array([76.0, 76.0, 76.0], dtype=np.float32)[None, :]
    row_rgb = c_dark * (1.0 - s[:, None]) + c_bright * s[:, None]
    row_u8 = np.clip(np.round(row_rgb), 0, 255).astype(np.uint8)
    grid = np.broadcast_to(row_u8[None, :, :], (height, width, 3)).copy()
    alpha = np.full((height, width, 1), 255, dtype=np.uint8)
    return Image.fromarray(np.concatenate([grid, alpha], axis=2), mode="RGBA")


def build_baked_eye_and_emissive(
    eye_path: Path,
    hi1_path: Path,
    hi2_path: Path,
    uv_polys_eye: list[np.ndarray],
) -> tuple[Image.Image, Image.Image]:
    """离线将 eye_006_Hi01 + Hi02 Alpha-Over 烘焙进 xy0_eye，并在线性光空间合成 xy0_eye_emissive。"""
    base = Image.open(eye_path).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    hi1 = Image.open(hi1_path).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    hi2 = Image.open(hi2_path).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)

    baked = Image.alpha_composite(Image.alpha_composite(base, hi1), hi2)
    im_eye = pad_uv_islands(baked, uv_polys_eye, pad_iters=40, keep_alpha=False)

    rgb = np.array(im_eye, dtype=np.float32)[:, :, :3] / 255.0
    a1 = np.array(hi1, dtype=np.float32)[:, :, 3] / 255.0
    a2 = np.array(hi2, dtype=np.float32)[:, :, 3] / 255.0
    hl_energy = np.clip(a1 + 0.85 * a2, 0.0, 1.0)

    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    is_sclera = (lum > 0.62) & (sat < 0.16) & (hl_energy < 0.20)
    t_iris = np.clip((lum - 0.10) / 0.55, 0.0, 1.0)
    iris_fac = 0.03 + 0.25 * t_iris
    iris_fac = np.where(lum < 0.04, 0.01, iris_fac)
    base_fac = np.where(is_sclera, 0.068, iris_fac)
    lin_fac = np.maximum(base_fac, 0.85 * (hl_energy ** 1.15))

    lin_rgb = (np.clip(rgb, 0.0, 1.0) ** 2.2) * lin_fac[:, :, None]
    out_srgb = np.clip(lin_rgb, 0.0, 1.0) ** (1.0 / 2.2)
    u8 = np.clip(np.round(out_srgb * 255.0), 0, 255).astype(np.uint8)
    im_em = Image.fromarray(np.dstack([u8, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")
    return im_eye, im_em


def build_face_emissive_image(face_im: Image.Image, strength: float = 0.030) -> Image.Image:
    im = face_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32) / 255.0
    lin_rgb = (np.clip(arr, 0.0, 1.0) ** 2.2) * strength
    out_srgb = np.clip(lin_rgb, 0.0, 1.0) ** (1.0 / 2.2)
    u8 = np.clip(np.round(out_srgb * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([u8, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")


def make_vmt_vlg(
    basetexture: str,
    lightwarp: str,
    nocull: int = 0,
    nodecal: int = 1,
    bumpmap: str | None = None,
    phongboost: float = 0.16,
    phongexponent: int = 8,
    phongalbedotint: bool = False,
    rimlightboost: float = 0.18,
    rimlightexponent: int = 4,
    emissive_strength: float | None = 0.030,
    emissive_base: str | None = None,
    translucent: bool = False,
) -> str:
    lines = [
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture"\t"{basetexture}"',
    ]
    if bumpmap:
        lines.append(f'\t"$bumpmap"\t"{bumpmap}"')
    lines.extend([
        f'\t"$lightwarptexture"\t"{lightwarp}"',
        f'\t"$nocull"\t"{nocull}"',
    ])
    if nodecal:
        lines.append('\t"$nodecal"\t"1"')
    if translucent:
        lines.append('\t"$translucent"\t"1"')
    lines.extend([
        '\t"$halflambert"\t"1"',
        '\t"$phong"\t"1"',
        f'\t"$phongboost"\t"{phongboost:.2f}"',
        f'\t"$phongexponent"\t"{phongexponent}"',
        '\t"$phongfresnelranges"\t"[0.2 0.6 1.0]"',
    ])
    if phongalbedotint:
        lines.append('\t"$phongalbedotint"\t"1"')
    lines.extend([
        '\t"$rimlight"\t"1"',
        f'\t"$rimlightexponent"\t"{rimlightexponent}"',
        f'\t"$rimlightboost"\t"{rimlightboost:.2f}"',
    ])
    # 真半透明材质严禁开启 $EmissiveBlendEnabled（防多 Pass 深度排序错乱）
    if (not translucent) and (emissive_strength is not None):
        ebase = emissive_base or basetexture
        lines.extend([
            '\t"$EmissiveBlendEnabled"\t"1"',
            f'\t"$EmissiveBlendStrength"\t"{emissive_strength:.3f}"',
            '\t"$EmissiveBlendTexture"\t"vgui/white"',
            '\t"$EmissiveBlendFlowTexture"\t"vgui/white"',
            f'\t"$EmissiveBlendBaseTexture"\t"{ebase}"',
            '\t"$EmissiveBlendTint"\t"[1 1 1]"',
            '\t"$EmissiveBlendScrollVector"\t"[0 0]"',
        ])
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 构建全部 16 槽 3P 材质 + 无损 VTF 7.2 + 色差审图
# ---------------------------------------------------------------------------
def build_all_3p_materials(target_game_dirs: list[Path]) -> dict:
    print("=== [P1 Materials] Building 16-Slot Lossless VTF 7.2 RGBA8888 + Warm Peach Calibration ===")
    npz = np.load(cfg.ORIG_SRC_DIR / "orig_xiaoyu_data.npz")
    uv_gl = npz["uv_gl"].astype(np.float64)
    tris = npz["tris"].astype(np.int32)
    tmi = npz["tri_mat_idx"].astype(np.int32)

    uv_polys_by_pmx: dict[int, list[np.ndarray]] = defaultdict(list)
    for mi in range(41):
        mf = tris[tmi == mi]
        uv_polys_by_pmx[mi] = [uv_gl[tri] for tri in mf]

    master_dir = cfg.PROJECT_ROOT / "build_materials_3p"
    if master_dir.exists():
        shutil.rmtree(master_dir)
    master_dir.mkdir(parents=True, exist_ok=True)

    tdir = cfg.ORIG_TEX_DIR
    vtf_specs: dict[str, tuple[int, int]] = {}
    calib_stats: dict[str, dict] = {}

    # 1. Lightwarps
    shutil.copy2(cfg.LIGHTWARP_ANIME_SRC, master_dir / "lightwarp_anime.vtf")
    im_lw_skin = build_warm_skin_lightwarp(256, 16)
    vtf_specs["xy0_lightwarp_skin"] = write_vtf_72_rgba8888(
        im_lw_skin, master_dir / "xy0_lightwarp_skin.vtf", clamp=True, keep_alpha=False
    )

    # 2. xy0_face.vtf (1024^2) + xy0_face_emissive.vtf (512^2)
    # 复用兔女郎暖蜜桃 Face.png (UV 100% 重合) 净洗黑边 + 融回校色原皮口腔牙齿 + 净化眼白 [7] 去紫
    orig_head = Image.open(tdir / "textures" / "head_006_d.png").convert("RGBA")
    bunny_face = Image.open(cfg.BUNNY_FACE_REF_PNG).convert("RGBA")
    if bunny_face.size != orig_head.size:
        bunny_face = bunny_face.resize(orig_head.size, Image.Resampling.LANCZOS)

    m_detail = _rasterize_uv_mask(uv_polys_by_pmx[1] + uv_polys_by_pmx[5] + uv_polys_by_pmx[6], bunny_face.size)
    bf_rgb = np.array(bunny_face, dtype=np.uint8)[:, :, :3]
    bf_lum = 0.299 * bf_rgb[:, :, 0] + 0.587 * bf_rgb[:, :, 1] + 0.114 * bf_rgb[:, :, 2]
    protect_face_dark = m_detail & (bf_rgb.max(axis=2) >= 12) & (bf_lum < 170.0)
    face_clean = clean_black_bg_fringe(bunny_face, protect_mask=protect_face_dark, black_thresh=12, ring_width=2)
    face_arr = np.array(face_clean, dtype=np.uint8)

    # 2a. 融回校色原皮口腔/舌/牙齿 [2, 3, 4]（确保白牙洁净不泛红）
    orig_head_arr = np.array(orig_head, dtype=np.uint8)
    orig_oral_cal = apply_soft_anime_gain_arr(orig_head_arr, gains=(1.18, 1.21, 1.19), shadow_protect=0.18, knee=0.92)
    m_oral = _rasterize_uv_mask(uv_polys_by_pmx[2] + uv_polys_by_pmx[3] + uv_polys_by_pmx[4], bunny_face.size)
    m_oral_soft = np.array(
        Image.fromarray((_dilate_mask_8(m_oral, 2).astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(radius=1.0)),
        dtype=np.float32,
    ) / 255.0
    face_arr[:, :, :3] = np.clip(
        np.round(face_arr[:, :, :3] * (1.0 - m_oral_soft[:, :, None]) + orig_oral_cal[:, :, :3] * m_oral_soft[:, :, None]),
        0, 255,
    ).astype(np.uint8)

    # 2b. 净化眼白 [7] 去紫发灰（原 [169,141,150] B-G=+9 -> 洁净柔白 [236,232,230], B-G<=0）
    m_sclera = _rasterize_uv_mask(uv_polys_by_pmx[7], bunny_face.size)
    g_scl = solve_soft_gains_for_median(face_arr, m_sclera, (236.0, 232.0, 230.0), shadow_protect=0.12, knee=0.95)
    scl_cal = apply_soft_anime_gain_arr(face_arr, gains=g_scl, shadow_protect=0.12, knee=0.95)
    m_scl_soft = np.array(
        Image.fromarray((_dilate_mask_8(m_sclera, 1).astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(radius=1.0)),
        dtype=np.float32,
    ) / 255.0
    face_arr[:, :, :3] = np.clip(
        np.round(face_arr[:, :, :3] * (1.0 - m_scl_soft[:, :, None]) + scl_cal[:, :, :3] * m_scl_soft[:, :, None]),
        0, 255,
    ).astype(np.uint8)

    all_head_polys = sum((uv_polys_by_pmx[i] for i in range(8)), [])
    im_face = pad_uv_islands(Image.fromarray(face_arr, mode="RGBA"), all_head_polys, pad_iters=220, keep_alpha=False)
    vtf_specs["xy0_face"] = write_vtf_72_rgba8888(im_face, master_dir / "xy0_face.vtf", keep_alpha=False)
    im_face_em = build_face_emissive_image(im_face, strength=0.030)
    vtf_specs["xy0_face_emissive"] = write_vtf_72_rgba8888(im_face_em, master_dir / "xy0_face_emissive.vtf", keep_alpha=False)

    m_face0 = _rasterize_uv_mask(uv_polys_by_pmx[0], im_face.size)
    im_face_arr = np.array(im_face)[:, :, :3]
    calib_stats["Face [0]"] = {
        "before_med": [round(float(x), 1) for x in np.median(orig_head_arr[m_face0, :3], axis=0)],
        "after_med": [round(float(x), 1) for x in np.median(im_face_arr[m_face0], axis=0)],
    }
    calib_stats["Eyewhite [7]"] = {
        "before_med": [round(float(x), 1) for x in np.median(orig_head_arr[m_sclera, :3], axis=0)],
        "after_med": [round(float(x), 1) for x in np.median(im_face_arr[m_sclera], axis=0)],
    }

    # 3. xy0_eyebrow.vtf (128^2)
    brow_orig = Image.open(tdir / "textures" / "eyebrow_d.png").convert("RGBA").resize((128, 128), Image.Resampling.LANCZOS)
    brow_cal = Image.fromarray(apply_soft_anime_gain_arr(np.array(brow_orig), gains=(1.18, 1.16, 1.12), shadow_protect=0.15, knee=0.92), mode="RGBA")
    im_brow = pad_uv_islands(brow_cal, uv_polys_by_pmx[8], pad_iters=24, keep_alpha=False)
    vtf_specs["xy0_eyebrow"] = write_vtf_72_rgba8888(im_brow, master_dir / "xy0_eyebrow.vtf", keep_alpha=False)

    # 4. xy0_eye.vtf (512^2) + xy0_eye_emissive.vtf (512^2)
    im_eye, im_eye_em = build_baked_eye_and_emissive(
        tdir / "textures" / "eye_006_d.png",
        tdir / "textures" / "eye_006_Hi01.png",
        tdir / "textures" / "eye_006_Hi02.png",
        uv_polys_by_pmx[9],
    )
    vtf_specs["xy0_eye"] = write_vtf_72_rgba8888(im_eye, master_dir / "xy0_eye.vtf", keep_alpha=False)
    vtf_specs["xy0_eye_emissive"] = write_vtf_72_rgba8888(im_eye_em, master_dir / "xy0_eye_emissive.vtf", keep_alpha=False)

    # 5. xy0_hair.vtf & xy0_hair01.vtf (2048^2, 源用 *_all.png，对齐兔女郎樱花粉 [213, 178, 193])
    for key, src_fn, pmx_i in (
        ("xy0_hair", "hair_005_all.png", 12),
        ("xy0_hair01", "hair01_005_all.png", 14),
    ):
        h_orig = Image.open(tdir / "textures" / src_fn).convert("RGBA")
        h_arr = np.array(h_orig, dtype=np.uint8)
        m_h = _rasterize_uv_mask(uv_polys_by_pmx[pmx_i], h_orig.size)
        g_h = solve_soft_gains_for_median(h_arr, m_h, (213.0, 178.0, 193.0), shadow_protect=0.22, knee=0.91)
        h_cal = apply_soft_anime_gain_arr(h_arr, gains=g_h, shadow_protect=0.22, knee=0.91)
        im_h = pad_uv_islands(Image.fromarray(h_cal, mode="RGBA"), uv_polys_by_pmx[pmx_i], pad_iters=40, keep_alpha=False)
        vtf_specs[key] = write_vtf_72_rgba8888(im_h, master_dir / f"{key}.vtf", keep_alpha=False)
        calib_stats[key] = {
            "gains": list(g_h),
            "before_med": [round(float(x), 1) for x in np.median(h_arr[m_h, :3], axis=0)],
            "after_med": [round(float(x), 1) for x in np.median(np.array(im_h)[m_h, :3], axis=0)],
        }

    # 6. xy0_clothtail.vtf + xy0_clothtail_n.vtf (2048^2, 狐耳 + 大狐尾)
    et_polys = uv_polys_by_pmx[16] + uv_polys_by_pmx[17]
    et_orig = Image.open(tdir / "textures" / "clothtail_006_d.png").convert("RGBA")
    et_cal = apply_soft_anime_gain_arr(np.array(et_orig, dtype=np.uint8), gains=(1.14, 1.16, 1.12), shadow_protect=0.24, knee=0.91)
    im_et = pad_uv_islands(Image.fromarray(et_cal, mode="RGBA"), et_polys, pad_iters=40, keep_alpha=False)
    vtf_specs["xy0_clothtail"] = write_vtf_72_rgba8888(im_et, master_dir / "xy0_clothtail.vtf", keep_alpha=False)
    im_et_n = build_directx_normal_reconstruct_z(
        tdir / "extra" / "clothtail_006_n.png",
        tdir / "extra" / "clothtail_006_ilm.png",
        et_polys, normal_strength=0.68, pad_iters=40,
    )
    vtf_specs["xy0_clothtail_n"] = write_vtf_72_rgba8888(im_et_n, master_dir / "xy0_clothtail_n.vtf", keep_alpha=True, is_normal=True)

    # 7. xy0_cloth.vtf + xy0_cloth_n.vtf (2048^2, Cloth_Skin [27] 分区对齐 [246, 218, 212] + 布料温和去灰)
    cloth_orig = Image.open(tdir / "textures" / "cloth_006_d.png").convert("RGBA")
    cloth_arr = np.array(cloth_orig, dtype=np.uint8)
    m_cskin = _rasterize_uv_mask(uv_polys_by_pmx[27], cloth_orig.size)
    g_cskin = solve_soft_gains_for_median(cloth_arr, m_cskin, (246.0, 218.0, 212.0), shadow_protect=0.20, knee=0.91)
    arr_cskin = apply_soft_anime_gain_arr(cloth_arr, gains=g_cskin, shadow_protect=0.20, knee=0.91)
    arr_cbase = apply_soft_anime_gain_arr(cloth_arr, gains=(1.15, 1.17, 1.13), shadow_protect=0.26, knee=0.91)
    m_cskin_soft = np.array(
        Image.fromarray((_dilate_mask_8(m_cskin, 2).astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(radius=2.0)),
        dtype=np.float32,
    ) / 255.0
    cloth_mix = np.clip(
        np.round(arr_cskin[:, :, :3] * m_cskin_soft[:, :, None] + arr_cbase[:, :, :3] * (1.0 - m_cskin_soft[:, :, None])),
        0, 255,
    ).astype(np.uint8)
    cloth_rgba = np.dstack([cloth_mix, np.full(cloth_mix.shape[:2], 255, dtype=np.uint8)])
    cloth_polys_all = sum((uv_polys_by_pmx[i] for i in range(18, 28)), [])
    im_cloth = pad_uv_islands(Image.fromarray(cloth_rgba, mode="RGBA"), cloth_polys_all, pad_iters=40, keep_alpha=False)
    vtf_specs["xy0_cloth"] = write_vtf_72_rgba8888(im_cloth, master_dir / "xy0_cloth.vtf", keep_alpha=False)
    calib_stats["Cloth_Skin [27]"] = {
        "gains": list(g_cskin),
        "before_med": [round(float(x), 1) for x in np.median(cloth_arr[m_cskin, :3], axis=0)],
        "after_med": [round(float(x), 1) for x in np.median(np.array(im_cloth)[m_cskin, :3], axis=0)],
    }
    im_cloth_n = build_directx_normal_reconstruct_z(
        tdir / "extra" / "cloth_006_n.png",
        tdir / "extra" / "cloth_006_ilm.png",
        sum((uv_polys_by_pmx[i] for i in range(18, 27)), []),
        normal_strength=0.72, pad_iters=40,
    )
    vtf_specs["xy0_cloth_n"] = write_vtf_72_rgba8888(im_cloth_n, master_dir / "xy0_cloth_n.vtf", keep_alpha=True, is_normal=True)

    # 8. xy0_clothtrans.vtf + xy0_clothtrans_n.vtf + xy0_clothtrans_alpha.vtf (2048^2)
    # 核心去紫区：Prop_Skin [35] (皮肤+透肉白丝) 精准对齐兔女郎 [246, 218, 212] (B-G=-6.0, Hue 10°~12°)
    ct_orig = Image.open(tdir / "textures" / "clothtrans_006_d.png").convert("RGBA")
    ct_arr = np.array(ct_orig, dtype=np.uint8)
    m_pskin = _rasterize_uv_mask(uv_polys_by_pmx[35], ct_orig.size)
    g_pskin = solve_soft_gains_for_median(ct_arr, m_pskin, (246.0, 218.0, 212.0), shadow_protect=0.20, knee=0.91)
    arr_pskin = apply_soft_anime_gain_arr(ct_arr, gains=g_pskin, shadow_protect=0.20, knee=0.91)
    arr_pbase = apply_soft_anime_gain_arr(ct_arr, gains=(1.15, 1.17, 1.13), shadow_protect=0.26, knee=0.91)
    m_pskin_soft = np.array(
        Image.fromarray((_dilate_mask_8(m_pskin, 2).astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(radius=2.0)),
        dtype=np.float32,
    ) / 255.0
    ct_mix_rgb = np.clip(
        np.round(arr_pskin[:, :, :3] * m_pskin_soft[:, :, None] + arr_pbase[:, :, :3] * (1.0 - m_pskin_soft[:, :, None])),
        0, 255,
    ).astype(np.uint8)
    ct_opaque_rgba = np.dstack([ct_mix_rgb, np.full(ct_mix_rgb.shape[:2], 255, dtype=np.uint8)])
    ct_opaque_polys = sum((uv_polys_by_pmx[i] for i in range(28, 37)), [])
    im_ct = pad_uv_islands(Image.fromarray(ct_opaque_rgba, mode="RGBA"), ct_opaque_polys, pad_iters=40, keep_alpha=False)
    vtf_specs["xy0_clothtrans"] = write_vtf_72_rgba8888(im_ct, master_dir / "xy0_clothtrans.vtf", keep_alpha=False)

    pskin_before = [round(float(x), 1) for x in np.median(ct_arr[m_pskin, :3], axis=0)]
    pskin_after = [round(float(x), 1) for x in np.median(np.array(im_ct)[m_pskin, :3], axis=0)]
    calib_stats["Prop_Skin [35]"] = {
        "gains": list(g_pskin),
        "before_med": pskin_before,
        "before_B_minus_G": round(pskin_before[2] - pskin_before[1], 1),
        "before_hue_deg": rgb_hue_deg(tuple(pskin_before)),
        "after_med": pskin_after,
        "after_B_minus_G": round(pskin_after[2] - pskin_after[1], 1),
        "after_hue_deg": rgb_hue_deg(tuple(pskin_after)),
    }
    assert abs(pskin_after[2] - pskin_after[1] - (-6.0)) <= 1.5, f"Prop_Skin B-G calibration drifted: {pskin_after}"

    im_ct_n = build_directx_normal_reconstruct_z(
        tdir / "extra" / "clothtrans_006_n.png",
        tdir / "extra" / "clothtrans_006_ilm.png",
        sum((uv_polys_by_pmx[i] for i in (28, 29, 30, 31, 32, 33, 34)), []),
        normal_strength=0.72, pad_iters=40,
    )
    vtf_specs["xy0_clothtrans_n"] = write_vtf_72_rgba8888(im_ct_n, master_dir / "xy0_clothtrans_n.vtf", keep_alpha=True, is_normal=True)

    # 真半透明薄纱专用 xy0_clothtrans_alpha.vtf（保留真实 Alpha + 12 轮透明 RGB 扩边）
    ct_alpha_rgba = np.dstack([arr_pbase[:, :, :3], ct_arr[:, :, 3]])
    im_ct_alpha = bleed_transparent_rgb(Image.fromarray(ct_alpha_rgba, mode="RGBA"), iters=12, alpha_thresh=8)
    vtf_specs["xy0_clothtrans_alpha"] = write_vtf_72_rgba8888(
        im_ct_alpha, master_dir / "xy0_clothtrans_alpha.vtf", keep_alpha=True
    )

    # 9. 写出全部 16 份纯 VertexLitGeneric 3P VMT（全带 $nodecal 1）
    r3 = cfg.MAT_ROOT_3P
    lw_skin = f"{r3}/xy0_lightwarp_skin"
    lw_anim = f"{r3}/lightwarp_anime"
    vmts: dict[str, str] = {
        "xy0_face": make_vmt_vlg(
            f"{r3}/xy0_face", lw_skin, nocull=0, nodecal=1,
            phongboost=0.05, phongexponent=6, rimlightboost=0.06,
            emissive_strength=1.000, emissive_base=f"{r3}/xy0_face_emissive",
        ),
        "xy0_face_detail": make_vmt_vlg(
            f"{r3}/xy0_face", lw_anim, nocull=1, nodecal=1,
            phongboost=0.06, phongexponent=6, rimlightboost=0.06,
            emissive_strength=0.025,
        ),
        "xy0_face_oral": make_vmt_vlg(
            f"{r3}/xy0_face", lw_skin, nocull=0, nodecal=1,
            phongboost=0.10, phongexponent=8, rimlightboost=0.04,
            emissive_strength=0.025,
        ),
        "xy0_eyewhite": make_vmt_vlg(
            f"{r3}/xy0_face", lw_anim, nocull=0, nodecal=1,
            phongboost=0.04, phongexponent=6, rimlightboost=0.04,
            emissive_strength=0.055,
        ),
        "xy0_eyebrow": make_vmt_vlg(
            f"{r3}/xy0_eyebrow", lw_anim, nocull=0, nodecal=1,
            phongboost=0.06, phongexponent=6, rimlightboost=0.08,
            emissive_strength=0.030,
        ),
        "xy0_eye": make_vmt_vlg(
            f"{r3}/xy0_eye", lw_anim, nocull=0, nodecal=1,
            phongboost=0.12, phongexponent=14, rimlightboost=0.05,
            emissive_strength=1.000, emissive_base=f"{r3}/xy0_eye_emissive",
        ),
        "xy0_hair": make_vmt_vlg(
            f"{r3}/xy0_hair", lw_anim, nocull=0, nodecal=1,
            phongboost=0.22, phongexponent=12, rimlightboost=0.22,
            emissive_strength=0.030,
        ),
        "xy0_hair01": make_vmt_vlg(
            f"{r3}/xy0_hair01", lw_anim, nocull=0, nodecal=1,
            phongboost=0.22, phongexponent=12, rimlightboost=0.22,
            emissive_strength=0.030,
        ),
        "xy0_ear_tail": make_vmt_vlg(
            f"{r3}/xy0_clothtail", lw_anim, nocull=0, nodecal=1,
            bumpmap=f"{r3}/xy0_clothtail_n",
            phongboost=0.14, phongexponent=6, rimlightboost=0.32, rimlightexponent=3,
            emissive_strength=0.030,
        ),
        "xy0_cloth": make_vmt_vlg(
            f"{r3}/xy0_cloth", lw_anim, nocull=0, nodecal=1,
            bumpmap=f"{r3}/xy0_cloth_n",
            phongboost=0.58, phongexponent=16, phongalbedotint=True,
            rimlightboost=0.22, emissive_strength=0.030,
        ),
        "xy0_cloth_metal": make_vmt_vlg(
            f"{r3}/xy0_cloth", lw_anim, nocull=0, nodecal=1,
            bumpmap=f"{r3}/xy0_cloth_n",
            phongboost=0.82, phongexponent=22, phongalbedotint=True,
            rimlightboost=0.28, emissive_strength=0.030,
        ),
        "xy0_neck_skin": make_vmt_vlg(
            f"{r3}/xy0_cloth", lw_skin, nocull=0, nodecal=1,
            phongboost=0.05, phongexponent=6, rimlightboost=0.06,
            emissive_strength=0.030,
        ),
        "xy0_body_skin": make_vmt_vlg(
            f"{r3}/xy0_clothtrans", lw_skin, nocull=0, nodecal=1,
            phongboost=0.05, phongexponent=6, rimlightboost=0.06,
            emissive_strength=0.030,
        ),
        "xy0_prop_opaque": make_vmt_vlg(
            f"{r3}/xy0_clothtrans", lw_anim, nocull=0, nodecal=1,
            bumpmap=f"{r3}/xy0_clothtrans_n",
            phongboost=0.62, phongexponent=16, phongalbedotint=True,
            rimlightboost=0.22, emissive_strength=0.030,
        ),
        "xy0_nail": make_vmt_vlg(
            f"{r3}/xy0_clothtrans", lw_anim, nocull=0, nodecal=1,
            phongboost=0.45, phongexponent=18, phongalbedotint=True,
            rimlightboost=0.18, emissive_strength=0.030,
        ),
        "xy0_translucent": make_vmt_vlg(
            f"{r3}/xy0_clothtrans_alpha", lw_anim, nocull=1, nodecal=1,
            phongboost=0.18, phongexponent=10, rimlightboost=0.20,
            emissive_strength=None, translucent=True,
        ),
    }
    assert set(vmts.keys()) == set(cfg.ALL_16_3P_MATS)

    for stem, txt in vmts.items():
        (master_dir / f"{stem}.vmt").write_text(txt, encoding="utf-8")

    # 严格审计 0 缺失、0 孤立 VTF、全带 $nodecal 1、半透明 0 EmissiveBlend
    all_vtfs = {p.name.lower() for p in master_dir.glob("*.vtf")}
    ref_vtfs = set()
    for stem, txt in vmts.items():
        assert '"$nodecal"' in txt, f"VMT {stem} missing $nodecal 1"
        if stem == "xy0_translucent":
            assert "$EmissiveBlendEnabled" not in txt, "Translucent VMT must NOT enable EmissiveBlend!"
        for m in TEX_REF_RE.finditer(txt):
            r = m.group(1).strip("/\\").replace("\\", "/").lower()
            if r in BUILTIN_TEXTURES:
                continue
            fn = r.split("/")[-1] + ".vtf"
            assert fn in all_vtfs, f"VMT {stem} references missing VTF: {r}"
            ref_vtfs.add(fn)
    orphans = sorted(all_vtfs - ref_vtfs)
    assert not orphans, f"Orphan VTFs in 3P materials: {orphans}"

    # 10. 输出贴图色差对照审图 qa/single/p1_color_calib_compare.png
    cmp_w, cmp_h, lbl_h = 512, 512, 28
    grid = Image.new("RGB", (cmp_w * 4, (cmp_h + lbl_h) * 2), (22, 24, 32))
    dr = ImageDraw.Draw(grid)
    eye_orig = Image.open(tdir / "textures" / "eye_006_d.png").convert("RGB")
    hair_orig = Image.open(tdir / "textures" / "hair_005_all.png").convert("RGB")
    im_hair_out = Image.fromarray(
        apply_soft_anime_gain_arr(np.array(hair_orig.convert("RGBA")), gains=tuple(calib_stats["xy0_hair"]["gains"]), shadow_protect=0.22, knee=0.91)
    ).convert("RGB")
    cols = [
        ("Orig Face (head_006_d)", orig_head.convert("RGB"), "Calib Face (Warm Peach + Clean Tooth/Sclera)", im_face.convert("RGB")),
        ("Orig Prop_Skin (Purple B-G=+7.0)", ct_orig.convert("RGB"), "Calib Prop_Skin (Warm Peach B-G=-6.0)", im_ct.convert("RGB")),
        ("Orig Hair_all (Gray-Purple)", hair_orig, "Calib Hair (Sakura Pink [213,178,193])", im_hair_out),
        ("Orig Eye (No Hi01/02) + Cloth", eye_orig, "Baked Eye (Hi01+Hi02) & Reconstructed Normal Z", im_eye.convert("RGB")),
    ]
    for ci, (l0, i0, l1, i1) in enumerate(cols):
        x0 = ci * cmp_w
        dr.rectangle([x0, 0, x0 + cmp_w, lbl_h], fill=(18, 20, 28))
        dr.text((x0 + 8, 7), l0, fill=(220, 224, 235))
        grid.paste(i0.resize((cmp_w, cmp_h), Image.Resampling.LANCZOS), (x0, lbl_h))
        y1 = cmp_h + lbl_h
        dr.rectangle([x0, y1, x0 + cmp_w, y1 + lbl_h], fill=(32, 22, 28))
        dr.text((x0 + 8, y1 + 7), l1, fill=(255, 228, 232))
        grid.paste(i1.resize((cmp_w, cmp_h), Image.Resampling.LANCZOS), (x0, y1 + lbl_h))
    cfg.QA_SINGLE_DIR.mkdir(parents=True, exist_ok=True)
    cmp_path = cfg.QA_SINGLE_DIR / "p1_color_calib_compare.png"
    grid.save(cmp_path)

    # 分发至目标 game 目录
    for gdir in target_game_dirs:
        dst = gdir / "materials" / cfg.MAT_ROOT_3P
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(master_dir, dst)

    tot_mb = sum(p.stat().st_size for p in master_dir.glob("*.vtf")) / 1048576.0
    rep = {
        "vmt_count": len(vmts),
        "vtf_count": len(all_vtfs),
        "total_vtf_mb": round(tot_mb, 2),
        "orphans": 0,
        "vtf_sizes": {k: list(v) for k, v in vtf_specs.items()},
        "vmts": sorted(vmts.keys()),
        "color_calibration": calib_stats,
        "compare_sheet": str(cmp_path),
    }
    (cfg.QA_SINGLE_DIR / "p1_materials_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  [Color Calib Summary]")
    for k, v in calib_stats.items():
        print(f"    {k:18s}: {v}")
    print(f"  [P1 Materials] Built {len(vmts)} VMTs + {len(all_vtfs)} VTFs ({tot_mb:.2f} MB), 0 orphans -> {len(target_game_dirs)} game dirs")
    return rep


def build_1p_materials(game_dir: Path, used_mats: set[str] | None = None) -> dict:
    """构建 0 冗余 VTF 的 1P 纯 VertexLitGeneric VMT（100% 复用同包 3P 无损 VTF）。"""
    dst_1p = game_dir / "materials" / cfg.MAT_ROOT_1P
    if dst_1p.exists():
        shutil.rmtree(dst_1p)
    dst_1p.mkdir(parents=True, exist_ok=True)

    r3 = cfg.MAT_ROOT_3P
    lw_skin = f"{r3}/xy0_lightwarp_skin"
    lw_anim = f"{r3}/lightwarp_anime"

    all_vmts_1p = {
        "xy0_body_skin": make_vmt_vlg(
            f"{r3}/xy0_clothtrans", lw_skin, nocull=0, nodecal=0,
            phongboost=0.05, phongexponent=6, rimlightboost=0.06, emissive_strength=0.030,
        ),
        "xy0_nail": make_vmt_vlg(
            f"{r3}/xy0_clothtrans", lw_anim, nocull=0, nodecal=0,
            phongboost=0.45, phongexponent=18, phongalbedotint=True, rimlightboost=0.18, emissive_strength=0.030,
        ),
        "xy0_cloth": make_vmt_vlg(
            f"{r3}/xy0_cloth", lw_anim, nocull=0, nodecal=0,
            bumpmap=f"{r3}/xy0_cloth_n",
            phongboost=0.58, phongexponent=16, phongalbedotint=True, rimlightboost=0.22, emissive_strength=0.030,
        ),
        "xy0_cloth_metal": make_vmt_vlg(
            f"{r3}/xy0_cloth", lw_anim, nocull=0, nodecal=0,
            bumpmap=f"{r3}/xy0_cloth_n",
            phongboost=0.82, phongexponent=22, phongalbedotint=True, rimlightboost=0.28, emissive_strength=0.030,
        ),
        "xy0_prop_opaque": make_vmt_vlg(
            f"{r3}/xy0_clothtrans", lw_anim, nocull=0, nodecal=0,
            bumpmap=f"{r3}/xy0_clothtrans_n",
            phongboost=0.62, phongexponent=16, phongalbedotint=True, rimlightboost=0.22, emissive_strength=0.030,
        ),
        "xy0_translucent": make_vmt_vlg(
            f"{r3}/xy0_clothtrans_alpha", lw_anim, nocull=1, nodecal=0,
            phongboost=0.18, phongexponent=10, rimlightboost=0.20, emissive_strength=None, translucent=True,
        ),
    }
    vmts_1p = {k: v for k, v in all_vmts_1p.items() if used_mats is None or k in used_mats}

    mat_root = game_dir / "materials"
    for stem, txt in vmts_1p.items():
        (dst_1p / f"{stem}.vmt").write_text(txt, encoding="utf-8")
        for m in TEX_REF_RE.finditer(txt):
            r = m.group(1).strip("/\\").replace("\\", "/").lower()
            if r in BUILTIN_TEXTURES:
                continue
            assert (mat_root / f"{r}.vtf").is_file(), f"1P VMT {stem} references missing 3P VTF: {r}"

    print(f"  [P5 1P Materials] Built {len(vmts_1p)} zero-duplicate VMTs (0 VTFs) -> {dst_1p}")
    return {"vmt_count": len(vmts_1p), "duplicate_vtfs": 0, "vmts": sorted(vmts_1p.keys())}


if __name__ == "__main__":
    build_all_3p_materials([cfg.GAME_BASE_DIR, cfg.GAME_VRD_DIR, cfg.GAME_REMAKE_DIR])
    p1_1p_dir = cfg.GAME_REMAKE_DIR / "materials" / cfg.MAT_ROOT_1P
    if p1_1p_dir.is_dir():
        existing_1p = {p.stem for p in p1_1p_dir.glob("*.vmt")}
        if existing_1p:
            build_1p_materials(cfg.GAME_REMAKE_DIR, used_mats=existing_1p)
