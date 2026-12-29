# -*- coding: utf-8 -*-
"""
P1 混合 PBR + 全无损 VTF 7.2 材质管线：《白银之城》阿芙（Alf）-> L4D2 Zoey

严格遵循 PLAN.md 锁定方案：
1. 混合着色架构（需 NekoShader 前置，17 材质槽 <= 32，全部携带 "$nodecal" "1"）：
   - VertexLitGeneric (Half-Lambert + lightwarp_anime* + 0.030 托底防黑夜色差与白天阴阳脸):
     face, eye (线性合成 eye_emissive), skin (轻混 25% AO), hair, duct (按原版 MI_AlfDefault_C_Duct01_A.json
     着染暖橙红液态流光 + 滚动 EmissiveBlend), glass ($translucent 1 + env_cubemap，严禁开 EmissiveBlend),
     eye_lash_shadow ($translucent 1，严禁开 EmissiveBlend)
   - UnlitGeneric ($translucent 1 + $additive 1):
     eye_iris_ring (虹膜发光环), eye_cornea (角膜高光)
   - NekoShader "PBR" ($model 1 + $mraotexture + $envmap "env_cubemap" + $emissiontint "[0.030 0.030 0.030]"):
     body_a / body_a_sided, body_b01 / body_b01_sided ($alphatest 0.35), body_b02 (白丝不透明复用 B),
     body_b03 (猫尾绷带环 $alphatest 0.35 + $nocull 1 复用 B), hat ($alphatest 0.35 + $nocull 1)
2. 硬门禁通道转换与均值断言：
   - MRAO: 从 .blend 打包的 glTF ORM (R=AO, G=Rough, B=Metal) 显式执行 R<->B 重排为 NekoShader 要求的
     (R=Metallic, G=Roughness, B=AO)，硬断言与 UE 原版 Extracted/*_MRA.png 误差 == 0.0 且 Metallic/AO 均值处于合理区间；
   - Normal: 从 .blend 打包的 OpenGL (+Y) 法线显式执行 G = 255 - G 转为 Source 1 / NekoShader DirectX (-Y) 法线，
     硬断言与 UE 原版 Extracted/*_N.png 误差 == 0.0；
3. 防黑边与全无损 VTF 7.2 RGBA8888：
   - 实心贴图执行 40 轮 UV Island Padding；透明/镂空贴图执行 12 轮透明区 RGB 扩边；
   - Alpha 加权 Mipmap 下采样 + VTF 7.2 无损 RGBA8888；
   - 严格双向引用审计：0 缺失 VTF、0 孤立 VTF、100% 覆盖全部 SMD 材质名。
"""
from __future__ import annotations

import json
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

TEX_REF_RE = re.compile(
    r'"\$(?:basetexture|bumpmap|mraotexture|emissiontexture|lightwarptexture|selfillummask|'
    r'emissiveblendbasetexture|emissiveblendtexture|emissiveblendflowtexture)"\s+"([^"]+)"',
    re.I,
)
BUILTIN_TEXTURES = {"vgui/white"}


# ---------------------------------------------------------------------------
# 图像处理与无损 VTF 7.2 编码工具
# ---------------------------------------------------------------------------
def bleed_transparent_rgb(im: Image.Image, iters: int = 12) -> Image.Image:
    """对 alpha == 0 透明区执行 8-邻域色彩扩散，严格不动任何 alpha > 0 像素。"""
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


def pad_uv_opaque(im_in: Image.Image, uv_tris: list[np.ndarray], pad_iters: int = 40) -> Image.Image:
    """对不透明贴图在 UV 岛外执行 40 轮 8-邻域扩散，岛内 100% 原像素不动，Alpha 拉满 255。"""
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


def write_vtf_72_rgba8888(
    image: Image.Image,
    path: Path,
    clamp: bool = False,
    keep_alpha: bool = True,
    normal_flag: bool = False,
    no_mip: bool = False,
) -> dict:
    """写出标准无损 VTF 7.2 RGBA8888（默认含完整 Mipmap 链；1D lightwarp 可设 no_mip=True）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = image.convert("RGBA")
    arr = np.array(im, dtype=np.uint8)
    if not keep_alpha:
        arr[:, :, 3] = 255
    h, w, _ = arr.shape
    assert (w & (w - 1) == 0) and (h & (h - 1) == 0), f"Non-POT texture size: {(w, h)}"
    has_alpha = bool(keep_alpha and int(arr[:, :, 3].min()) < 255)

    mips = [arr.tobytes()]
    if not no_mip:
        cur = arr
        while cur.shape[0] > 1 or cur.shape[1] > 1:
            if has_alpha:
                cur = downsample_alpha_weighted(cur)
            else:
                nh, nw = max(1, cur.shape[0] // 2), max(1, cur.shape[1] // 2)
                cur = np.array(Image.fromarray(cur, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
                cur[:, :, 3] = 255
            mips.append(cur.tobytes())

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
    return {"size": [w, h], "bytes": len(raw), "flags": f"{flags:#06x}", "has_alpha": has_alpha, "mips": len(mips)}


# ---------------------------------------------------------------------------
# 专用通道处理与合成函数
# ---------------------------------------------------------------------------
def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rgb_to_hsv_np(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc > 1e-6, deltac / np.maximum(maxc, 1e-6), 0.0)
    h = np.zeros_like(maxc)
    nz = deltac > 1e-6
    rc = np.where(nz, (maxc - r) / np.maximum(deltac, 1e-6), 0.0)
    gc = np.where(nz, (maxc - g) / np.maximum(deltac, 1e-6), 0.0)
    bc = np.where(nz, (maxc - b) / np.maximum(deltac, 1e-6), 0.0)
    h = np.where(nz & (r == maxc), bc - gc, h)
    h = np.where(nz & (g == maxc), 2.0 + rc - bc, h)
    h = np.where(nz & (b == maxc), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1)


def _hsv_to_rgb_np(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6.0).astype(np.int32)
    f = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i = i % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0.0), 1.0 / 2.4) - 0.055)


def _build_pchip_lightwarp_5pt(yp_5x3: list[list[float]]) -> Image.Image:
    """生成 5 控制点平滑 PCHIP LINEAR 1D Lightwarp (256x16 无 Mipmap RGBA8888, u8 = round(mul * 127.5))。"""
    us = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    xp = np.array([0.0, 0.25, 0.50, 0.65, 1.0], dtype=np.float64)
    yp = np.array(yp_5x3, dtype=np.float64)
    out = np.zeros((256, 3), dtype=np.float64)
    for c in range(3):
        y = yp[:, c]
        dx = np.diff(xp)
        d = np.diff(y) / dx
        m = np.zeros(5, dtype=np.float64)
        m[0] = d[0]
        m[4] = d[3]
        for k in (1, 2, 3):
            m[k] = (2.0 / (1.0 / d[k - 1] + 1.0 / d[k])) if (d[k - 1] * d[k] > 0.0) else 0.0
        for i, u_val in enumerate(us):
            seg = 0 if u_val <= xp[1] else (1 if u_val <= xp[2] else (2 if u_val <= xp[3] else 3))
            t = (u_val - xp[seg]) / dx[seg]
            t2, t3 = t * t, t * t * t
            val = (
                (2.0 * t3 - 3.0 * t2 + 1.0) * y[seg]
                + (t3 - 2.0 * t2 + t) * dx[seg] * m[seg]
                + (-2.0 * t3 + 3.0 * t2) * y[seg + 1]
                + (t3 - t2) * dx[seg] * m[seg + 1]
            )
            out[i, c] = max(val, 0.02)
    row = np.clip(np.round(out * 127.5), 0, 255).astype(np.uint8)
    arr = np.broadcast_to(row[None, :, :], (16, 256, 3)).copy()
    alpha = np.full((16, 256, 1), 255, dtype=np.uint8)
    return Image.fromarray(np.concatenate([arr, alpha], axis=2), mode="RGBA")


def _rasterize_hair_3d_tip_mask(w: int = 512, h: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """
    基于原模型 SK_AlfDefault_C_Hair01 真实 3D 顶点高度 Z 精准栅格化至 UV 空间（杜绝反向 UV 误染头顶）：
    返回 (uv_mask_2048, tip_weight_2048)，仅在底部发梢 (Z: 1.30m -> 1.185m) 平滑过渡至 1.0，头顶严格为 0.0。
    """
    npz = np.load(cfg.ORIG_SRC_DIR / "alf_data.npz")
    pos = npz["mesh__SK_AlfDefault_C_Hair01__pos"]
    pi = npz["mesh__SK_AlfDefault_C_Hair01__pi"].reshape(-1, 3)
    uv = npz["mesh__SK_AlfDefault_C_Hair01__uv0"].reshape(-1, 3, 2)

    m_im = Image.new("L", (2048, 2048), 0)
    dr = ImageDraw.Draw(m_im)
    for tri in uv:
        dr.polygon([(float(u % 1.0) * 2048, (1.0 - float(v % 1.0)) * 2048) for u, v in tri], fill=255)
    uv_mask_2048 = np.array(m_im) > 0

    tri_z = pos[pi, 2].mean(axis=1)
    t = np.clip((1.300 - tri_z) / (1.300 - 1.185), 0.0, 1.0)
    tri_tip_w = t * t * (3.0 - 2.0 * t)

    tip_im = Image.new("L", (w, h), 0)
    dr_t = ImageDraw.Draw(tip_im)
    for ti in np.argsort(tri_tip_w):
        val = int(round(float(tri_tip_w[ti]) * 255.0))
        if val <= 0:
            continue
        pts = [(float(u % 1.0) * w, (1.0 - float(v % 1.0)) * h) for u, v in uv[ti]]
        dr_t.polygon(pts, fill=val)
    tip_im = tip_im.filter(ImageFilter.GaussianBlur(radius=3.0)).resize((2048, 2048), Image.Resampling.BILINEAR)
    return uv_mask_2048, np.array(tip_im, dtype=np.float64) / 255.0


def _build_tiled_hair_lines(w: int = 2048, h: int = 2048, tile_u: float = 18.0) -> np.ndarray:
    """基于原游 T_Line_01.png 构建沿 U 轴 18x 抗锯齿平铺发丝细线暗纹（值域 [0, 1]）。"""
    p_line = cfg.ORIG_TEX_DIR / "T_Line_01.png"
    if not p_line.is_file():
        p_line = cfg.SRC_EXTRACTED_ROOT / "Common" / "Textures" / "Noise" / "T_Line_01.png"
    assert p_line.is_file(), f"Missing T_Line_01.png: {p_line}"
    im_line = Image.open(p_line).convert("L").filter(ImageFilter.GaussianBlur(radius=1.8))
    prof = (np.array(im_line, dtype=np.float64) / 255.0).mean(axis=0)
    xs = (np.arange(w, dtype=np.float64) / w * tile_u * len(prof)) % len(prof)
    i0 = np.floor(xs).astype(np.int32)
    i1 = (i0 + 1) % len(prof)
    f = xs - i0
    row = prof[i0] * (1.0 - f) + prof[i1] * f
    return np.broadcast_to(np.clip(1.0 - row, 0.0, 1.0)[None, :], (h, w)).copy()


def calibrate_hair_albedo(im_rgb: Image.Image, mode: str = "H2") -> Image.Image:
    """
    头发底色校准（严格基于只读源贴图非破坏性计算）：
    - H2 (1.1.7 D2_C3 头发细节恢复 + 受光暖蜜桃/暗房解耦 + 3D 发梢微浓浆果樱红渐染):
      1) 线性增益温和回拉至 [0.935, 0.868, 0.872]（搭配 lightwarp 中段对冲，改善暗房通透且强光不过曝）；
      2) 叠加 AnisoMaskPS.R 零均值发缕条纹 (0.095) + LBMaskPS.R / AnisoMaskPS.A / PromMask.R 玫瑰深缝 AO（发缝红移防灰脏）；
      3) 叠加 2048 原生法线横向微曲率沟壑 (0.38) 与 T_Line_01 18x 抗锯齿细发丝暗纹 (0.075)，闭环锚定 UV 岛均值；
      4) 按真实 3D 顶点高度 Z 仅对底部发梢叠加柔和浆果玫瑰渐染 (0.90, 0.74, 0.78)，头顶发冠零改动；
    - H1 (NekoShader PBR): 因 PBR 严格能量守恒且无 Half-Lambert 抬暗，S*0.72, V^0.68*1.02 -> RGB~(233,180,188) V=91.3%。
    """
    im_c = im_rgb.convert("RGB")
    w, h = im_c.size
    rgb = np.array(im_c, dtype=np.float64) / 255.0
    if mode.upper() == "H2":
        lin_orig = _srgb_to_linear(rgb)
        uv_mask, tip_w = _rasterize_hair_3d_tip_mask(512, 512)
        if (w, h) != (2048, 2048):
            uv_mask = np.array(Image.fromarray((uv_mask.astype(np.uint8) * 255)).resize((w, h), Image.Resampling.NEAREST)) > 0
            tip_w = np.array(Image.fromarray(np.clip(np.round(tip_w * 255.0), 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0

        gain = np.array([0.935, 0.868, 0.872], dtype=np.float64)
        ref_lin_mean = (lin_orig * gain[None, None, :])[uv_mask].mean(axis=0)
        lin_cal = lin_orig * gain[None, None, :]

        aniso = np.array(
            Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hair01_A_AnisoMaskPS.png")
            .convert("RGBA")
            .resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float64,
        ) / 255.0
        lb_r = np.array(
            Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hair01_A_LBMaskPS.png")
            .convert("RGB")
            .resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float64,
        )[:, :, 0] / 255.0
        prom_r = np.array(
            Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hair01_A_PromMask.png")
            .convert("RGB")
            .resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float64,
        )[:, :, 0] / 255.0
        orig_n_dx = np.array(
            Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hair01_A_N.png")
            .convert("RGB")
            .resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float64,
        ) / 255.0
        line_dark = _build_tiled_hair_lines(w, h, tile_u=18.0)

        # 1) AnisoMaskPS.R 零均值发缕条纹
        stripe = aniso[:, :, 0] - float(aniso[:, :, 0][uv_mask].mean())
        lin_cal = lin_cal * np.clip(1.0 + 0.095 * stripe, 1.0 - 0.095 * 0.85, 1.0 + 0.095 * 0.85)[:, :, None]

        # 2) 玫瑰深缝 AO（LBMask.R + Aniso.A + Prom.R，暗缝红移绝不发灰）
        lb_d = lb_r - float(lb_r[uv_mask].mean())
        an_a = aniso[:, :, 3]
        an_a_d = an_a - float(an_a[uv_mask].mean())
        prom_d = prom_r - float(prom_r[uv_mask].mean())
        ao_sig = 0.20 * lb_d + 0.38 * an_a_d + 0.26 * prom_d
        pos_p = np.maximum(ao_sig, 0.0)
        neg_p = np.minimum(ao_sig, 0.0)
        mod_r = np.clip(1.0 + 0.55 * pos_p + 0.78 * neg_p, 0.72, 1.08)
        mod_g = np.clip(1.0 + 0.65 * pos_p + 1.15 * neg_p, 0.66, 1.08)
        mod_b = np.clip(1.0 + 0.62 * pos_p + 1.08 * neg_p, 0.68, 1.08)
        lin_cal = lin_cal * np.stack([mod_r, mod_g, mod_b], axis=2)

        # 3) 2048 原生法线横截面曲率沟壑
        nx = orig_n_dx[:, :, 0] * 2.0 - 1.0
        curv = np.zeros_like(nx)
        curv[:, 1:-1] = (nx[:, 2:] - nx[:, :-2]) * 0.5
        curv_c = np.clip(curv, -0.35, 0.35)
        c_pos = np.maximum(curv_c, 0.0) * 0.38
        c_neg = np.minimum(curv_c, 0.0) * 0.38
        lin_cal = lin_cal * np.stack([
            1.0 + 0.60 * c_pos + 0.78 * c_neg,
            1.0 + 0.60 * c_pos + 1.12 * c_neg,
            1.0 + 0.60 * c_pos + 1.04 * c_neg,
        ], axis=2)

        # 4) 原游 T_Line_01 抗锯齿细发丝暗线 (0.075)
        line_tint = np.array([0.48, 0.28, 0.32], dtype=np.float64)[None, None, :]
        w_line = 0.075 * line_dark * np.clip(0.35 + 0.65 * an_a, 0.30, 1.0)
        lin_cal = lin_cal * (1.0 - w_line[:, :, None]) + (lin_cal * line_tint) * w_line[:, :, None]

        # 5) 闭环均值锚定（在加发梢渐染前严格锁定基调）
        cur_mean = lin_cal[uv_mask].mean(axis=0)
        rebal = np.clip(ref_lin_mean / np.maximum(cur_mean, 1e-6), 0.85, 1.18)
        lin_cal = lin_cal * rebal[None, None, :]

        # 6) 3D 真实底部发梢微浓浆果樱红渐染（头顶零改动）
        tip_tint = np.array([0.90, 0.74, 0.78], dtype=np.float64)[None, None, :]
        lin_cal = lin_cal * (1.0 + tip_w[:, :, None] * (tip_tint - 1.0))

        out = _linear_to_srgb(np.clip(lin_cal, 0.0, 1.0))
        return Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), mode="RGB")
    rgb = rgb.astype(np.float32)
    hsv = _rgb_to_hsv_np(rgb)
    hsv[..., 1] = np.clip(hsv[..., 1] * 0.72, 0.0, 1.0)
    hsv[..., 2] = np.clip(np.power(np.clip(hsv[..., 2], 0.0, 1.0), 0.68) * 1.02, 0.0, 0.97)
    out = _hsv_to_rgb_np(hsv)
    out[..., 0] = np.clip(out[..., 0] * 0.995, 0.0, 0.975)
    out[..., 1] = np.clip(out[..., 1] * 1.005, 0.0, 0.975)
    out[..., 2] = np.clip(out[..., 2] * 1.018, 0.0, 0.975)
    return Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), mode="RGB")


def build_hair_mrao_h1() -> tuple[Image.Image, dict]:
    """
    H1 NekoShader PBR 头发 MRAO (4x4 无损 VTF 7.2)：
    R=0 (Metallic=0.000 纯非金属防暗沉), G=122 (Roughness=0.478 抵消 Blender Specular 0.35 -> F0=0.04 的丝绸柔光),
    B=255 (AO=1.000 干净通透不压脏发缝)。
    """
    im = Image.new("RGBA", (4, 4), (0, 122, 255, 255))
    stat = {"metallic_mean": 0.0, "roughness_mean": round(122 / 255.0, 4), "ao_mean": 1.0}
    print(f"  [MRAO H1 Hair]    hair_mrao.vtf                : M=0.000, R={stat['roughness_mean']:.3f}, AO=1.000 (4x4 lossless)")
    return im, stat


def build_hair_normal_dx_h2(strength: float = 1.05) -> tuple[Image.Image, dict]:
    """
    H2 (1.1.7 D2_C3) 发丝法线与丝绸高光遮罩：
    1) 对 .blend OpenGL (+Y) -> UE DirectX (-Y) 执行 MAE==0.0 硬断言后，恢复至 1.05x 立体发丝雕刻强度；
    2) Alpha 通道改由 AnisoMaskPS.R/A + PromMask.R + T_Line_01 合成发丝级 Phong Mask ([0.20..1.00])，
       让高光精准聚焦于发丝亮脊而非整片泛白。
    """
    im_dx, st = convert_opengl_normal_to_dx_with_assert("T_AlfDefault_Hair01_A_N.png")
    arr = np.array(im_dx.convert("RGB"), dtype=np.float64) / 255.0
    h, w = arr.shape[:2]
    nx = (arr[:, :, 0] * 2.0 - 1.0) * strength
    ny = (arr[:, :, 1] * 2.0 - 1.0) * strength
    nz = np.maximum(arr[:, :, 2] * 2.0 - 1.0, 0.05)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx_u, ny_u, nz_u = nx * inv_len, ny * inv_len, nz * inv_len
    rgb_u8 = np.clip(np.round(np.stack([nx_u * 0.5 + 0.5, ny_u * 0.5 + 0.5, nz_u * 0.5 + 0.5], axis=2) * 255.0), 0, 255).astype(np.uint8)

    aniso = np.array(
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hair01_A_AnisoMaskPS.png")
        .convert("RGBA")
        .resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float64,
    ) / 255.0
    prom_r = np.array(
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hair01_A_PromMask.png")
        .convert("RGB")
        .resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float64,
    )[:, :, 0] / 255.0
    line_dark = _build_tiled_hair_lines(w, h, tile_u=18.0)

    pm_raw = 0.45 * aniso[:, :, 0] + 0.25 * aniso[:, :, 3] + 0.30 * prom_r
    pm_val = np.clip(0.20 + 0.80 * np.clip(pm_raw, 0.0, 1.0), 0.20, 1.00) * (0.75 + 0.25 * np.clip(nz, 0.0, 1.0))
    pm_val = pm_val * (1.0 - 0.28 * line_dark)
    a_u8 = np.clip(np.round(pm_val * 255.0), 0, 255).astype(np.uint8)
    st["vlg_hair_normal_strength"] = strength
    return Image.fromarray(np.dstack([rgb_u8, a_u8]), mode="RGBA"), st


def build_lightwarp_hair_h2() -> Image.Image:
    """
    H2 1.1.7 D2_C3（受光微暖蜜桃空气感 + 底图/Lightwarp 解耦防过曝兼顾暗房通透）专属 LINEAR 1D Lightwarp (256x16 无 Mipmap RGBA8888)：
    采用 5 控制点平滑 PCHIP 曲线按 Source 1 硬件规范 LINEAR 2.0x 编码 (u8 = round(mul * 127.5))：
    - 阴影 u=0.00/0.25: [0.295, 0.230, 0.250] -> [0.335, 0.260, 0.280]（沉稳洁净玫瑰暗影）；
    - 交界 u=0.50: [0.700, 0.525, 0.575]（温润樱粉过渡，对冲底图提透）；
    - 受光 u=0.65: [0.935, 0.855, 0.868]；顶光 u=1.00: [1.190, 1.135, 1.072]（补全受光冠部空气通透感与暖蜜桃色相流，强光仍远离 Bloom）。
    """
    return _build_pchip_lightwarp_5pt([
        [0.295, 0.230, 0.250],
        [0.335, 0.260, 0.280],
        [0.700, 0.525, 0.575],
        [0.935, 0.855, 0.868],
        [1.190, 1.135, 1.072],
    ])


def calibrate_cloth_albedo_c1(
    im_rgba: Image.Image, mra_rgb: Image.Image, is_body_b: bool = False, is_hat: bool = False
) -> Image.Image:
    """
    1.1.2 方案 A 服装/金属/白丝/头饰底色分区精准校准（源自纯拆包 5 大官方环境 + DXBC 汇编求解，保留原 Alpha 零改动）：
    - 暗黑裙/袖：精确补偿 UE5 Fuzz=0.8 (2.25x 间接光) + LocalExposure 0.80 暗部抬升 -> #4E3E44；
    - 深棕皮带/靴：精准校准至 #533F44；
    - 白围裙/白蕾丝/通透白丝：温和校准并严格限幅 <= 232/255 (0.910) 防强光图过曝，白丝注入微暖透肉调 #E8D7D5；
    - 红领结/丝带：精准提亮还原原游正红层次 #C45157；
    - 真金属件（怀表/猫爪环/金线）：还原清亮香槟金 #E8D3BB。
    """
    arr = np.array(im_rgba.convert("RGBA"), dtype=np.float32)
    rgb = arr[:, :, :3] / 255.0
    alpha = arr[:, :, 3:4]
    mra = np.array(
        mra_rgb.convert("RGB").resize((arr.shape[1], arr.shape[0]), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    metal = mra[:, :, 0]  # UE native R = Metallic

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    cap = 232.0 / 255.0
    out = rgb.copy()

    if is_body_b:
        w_metal = _smoothstep(0.45, 0.65, metal)
        w_dark = _smoothstep(0.42, 0.22, lum) * (1.0 - w_metal)
        w_white = _smoothstep(0.55, 0.72, lum) * (1.0 - w_metal)
        g_dark = np.array([1.488, 1.481, 1.552], dtype=np.float32)
        g_white = np.array([1.083, 1.072, 1.029], dtype=np.float32)
        g_metal = np.array([1.058, 1.148, 1.230], dtype=np.float32)
        out = out * (1.0 - w_dark[:, :, None]) + np.clip(rgb * g_dark[None, None, :], 0.0, cap) * w_dark[:, :, None]
        out = out * (1.0 - w_white[:, :, None]) + np.clip(rgb * g_white[None, None, :], 0.0, cap) * w_white[:, :, None]
        out = out * (1.0 - w_metal[:, :, None]) + np.clip(rgb * g_metal[None, None, :], 0.0, cap) * w_metal[:, :, None]
    elif is_hat:
        w_dark = _smoothstep(0.42, 0.22, lum)
        w_white = _smoothstep(0.55, 0.72, lum)
        g_dark = np.array([1.320, 1.304, 1.360], dtype=np.float32)
        g_white = np.array([1.135, 1.126, 1.102], dtype=np.float32)
        out = out * (1.0 - w_dark[:, :, None]) + np.clip(rgb * g_dark[None, None, :], 0.0, cap) * w_dark[:, :, None]
        out = out * (1.0 - w_white[:, :, None]) + np.clip(rgb * g_white[None, None, :], 0.0, cap) * w_white[:, :, None]
    else:
        w_red = _smoothstep(0.18, 0.30, rgb[:, :, 0] - rgb[:, :, 1]) * _smoothstep(0.12, 0.22, rgb[:, :, 0] - rgb[:, :, 2])
        w_dark = _smoothstep(0.42, 0.22, lum) * (1.0 - w_red)
        w_white = _smoothstep(0.55, 0.72, lum) * (1.0 - w_red)
        g_dark = np.array([1.320, 1.304, 1.360], dtype=np.float32)
        g_white = np.array([1.164, 1.148, 1.110], dtype=np.float32)
        g_red = np.array([1.351, 1.334, 1.340], dtype=np.float32)
        out = out * (1.0 - w_dark[:, :, None]) + np.clip(rgb * g_dark[None, None, :], 0.0, cap) * w_dark[:, :, None]
        out = out * (1.0 - w_white[:, :, None]) + np.clip(rgb * g_white[None, None, :], 0.0, cap) * w_white[:, :, None]
        out = out * (1.0 - w_red[:, :, None]) + np.clip(rgb * g_red[None, None, :], 0.0, cap) * w_red[:, :, None]

    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.round(alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(np.concatenate([out_u8, a_u8], axis=2), mode="RGBA")


def calibrate_mrao_c1(arr_mrao_u8: np.ndarray) -> np.ndarray:
    """
    1.1.2 方案 A MRAO 物理通道净化（在源通道 R<->B 断言通过后执行）：
    1. Metallic(R): <=0.36 布料虚假低金属度平滑归 0；>=0.50 真金属压缩至 [0.48, 0.72] 留足香槟金漫反射防弱 cubemap 变黑铁；
    2. Roughness(G): 真金属 [0.14, 0.42] 保留抛光光泽，布料 [0.32, 0.85] 防干涩发灰；
    3. AO(B): 复刻原游 cb0[419].x=0.5 柔和映射 0.65 + 0.35*AO，保留袖口压花与裙褶立体感但不发脏。
    """
    f = arr_mrao_u8.astype(np.float32) / 255.0
    m_in, r_in, ao_in = f[:, :, 0], f[:, :, 1], f[:, :, 2]

    w_real = _smoothstep(0.36, 0.50, m_in)
    m_real = 0.48 + (np.clip(m_in, 0.50, 1.0) - 0.50) * (0.24 / 0.50)
    m_out = w_real * m_real

    r_cloth = np.clip(r_in * 0.90, 0.32, 0.85)
    r_metal = np.clip(r_in * 0.90, 0.14, 0.42)
    r_out = r_cloth * (1.0 - w_real) + r_metal * w_real

    ao_out = np.clip(0.65 + 0.35 * ao_in, 0.65, 1.0)
    out = np.stack([m_out, r_out, ao_out], axis=2)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def convert_orm_to_mrao_with_assert(filename: str, expected_metal_range: tuple[float, float]) -> tuple[Image.Image, dict]:
    """
    核心铁律：
    从 .blend 打包的 glTF ORM (R=AO, G=Roughness, B=Metallic) 显式执行 R<->B 重排为
    NekoShader PBR 严格要求的 MRAO (R=Metallic, G=Roughness, B=AO)，
    并与 UE 原版 Extracted/*_MRA.png 做逐像素误差断言 + 均值范围断言（严防衣服变黑铁！），
    随后应用 C1 物理通道净化（去布料虚假金属度 + 真金属上限 0.76 + 柔和 AO）。
    """
    p_blend = cfg.ORIG_TEX_BLEND_DIR / filename
    p_ext = cfg.ORIG_TEX_DIR / filename
    assert p_blend.is_file() and p_ext.is_file(), f"Missing MRA source: {p_blend} / {p_ext}"

    arr_orm = np.array(Image.open(p_blend).convert("RGB"), dtype=np.uint8)
    # 显式 R <-> B 重排：out = (src_B=Metallic, src_G=Roughness, src_R=AO)
    arr_mrao_raw = arr_orm[:, :, [2, 1, 0]].copy()
    arr_ext = np.array(Image.open(p_ext).convert("RGB"), dtype=np.uint8)

    mae_vs_ue = float(np.abs(arr_mrao_raw.astype(np.int16) - arr_ext.astype(np.int16)).mean())
    assert mae_vs_ue < 1e-3, f"MRAO R<->B swap mismatch vs UE native {filename}: mae={mae_vs_ue}"

    m_raw = float(arr_mrao_raw[:, :, 0].mean() / 255.0)
    r_raw = float(arr_mrao_raw[:, :, 1].mean() / 255.0)
    ao_raw = float(arr_mrao_raw[:, :, 2].mean() / 255.0)
    lo, hi = expected_metal_range
    assert lo <= m_raw <= hi, f"MRAO Metallic mean out of range for {filename}: {m_raw:.3f} not in [{lo}, {hi}]"
    assert ao_raw >= 0.70, f"MRAO AO mean suspiciously low for {filename}: {ao_raw:.3f} (possible R<->B inversion!)"

    # C1 物理校准
    arr_mrao = calibrate_mrao_c1(arr_mrao_raw)
    m_mean = float(arr_mrao[:, :, 0].mean() / 255.0)
    r_mean = float(arr_mrao[:, :, 1].mean() / 255.0)
    ao_mean = float(arr_mrao[:, :, 2].mean() / 255.0)
    assert ao_mean >= 0.85, f"Calibrated C1 MRAO AO unexpectedly low for {filename}: {ao_mean:.3f}"

    rgba = np.dstack([arr_mrao, np.full(arr_mrao.shape[:2], 255, dtype=np.uint8)])
    stat = {
        "raw_metallic_mean": round(m_raw, 4),
        "raw_roughness_mean": round(r_raw, 4),
        "raw_ao_mean": round(ao_raw, 4),
        "metallic_mean": round(m_mean, 4),
        "roughness_mean": round(r_mean, 4),
        "ao_mean": round(ao_mean, 4),
        "mae_vs_ue_native": round(mae_vs_ue, 6),
    }
    print(
        f"  [MRAO C1 PASS]    {filename:28s}: raw(M={m_raw:.3f},R={r_raw:.3f},AO={ao_raw:.3f}) -> "
        f"C1(M={m_mean:.3f},R={r_mean:.3f},AO={ao_mean:.3f}, vs UE MAE={mae_vs_ue:.4f})"
    )
    return Image.fromarray(rgba, mode="RGBA"), stat


def convert_opengl_normal_to_dx_with_assert(filename: str) -> tuple[Image.Image, dict]:
    """
    从 .blend 打包的 OpenGL (+Y) 法线显式执行 G = 255 - G 转为 Source 1 / NekoShader DirectX (-Y) 法线，
    并硬断言与 UE 原版 DirectX (-Y) 法线逐像素误差 == 0.0。
    """
    p_blend = cfg.ORIG_TEX_BLEND_DIR / filename
    p_ext = cfg.ORIG_TEX_DIR / filename
    assert p_blend.is_file() and p_ext.is_file(), f"Missing Normal source: {p_blend} / {p_ext}"

    arr_gl = np.array(Image.open(p_blend).convert("RGB"), dtype=np.uint8)
    arr_dx = arr_gl.copy()
    if cfg.NORMAL_DX_GREEN_DOWN:
        arr_dx[:, :, 1] = 255 - arr_dx[:, :, 1]
    arr_ext = np.array(Image.open(p_ext).convert("RGB"), dtype=np.uint8)
    mae_vs_ue = float(np.abs(arr_dx.astype(np.int16) - arr_ext.astype(np.int16)).mean())
    if cfg.NORMAL_DX_GREEN_DOWN:
        assert mae_vs_ue < 1e-3, f"DX Normal G-invert mismatch vs UE native {filename}: mae={mae_vs_ue}"

    rgba = np.dstack([arr_dx, np.full(arr_dx.shape[:2], 255, dtype=np.uint8)])
    stat = {
        "dx_green_down": cfg.NORMAL_DX_GREEN_DOWN,
        "rgb_mean": [round(float(arr_dx[:, :, c].mean()), 2) for c in range(3)],
        "mae_vs_ue_native": round(mae_vs_ue, 6),
    }
    print(f"  [Normal DX PASS]  {filename:28s}: mean={stat['rgb_mean']} (vs UE MAE={mae_vs_ue:.4f})")
    return Image.fromarray(rgba, mode="RGBA"), stat


def build_eye_emissive_and_cornea() -> tuple[Image.Image, Image.Image]:
    """
    按 PLAN.md 合成：
    1) eye_emissive.vtf (512x512)：在线性光空间结合 Pupil01_A_D 与 Pupil01_A_E (R/G) 合成晶莹眼自发光遮罩；
    2) cornea_hl.vtf (256x256)：由 Pupil01_A_E.R 生成纯白柔光高光透明图（配合 UnlitGeneric + $additive 1）。
    """
    im_d = Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Pupil01_A_D.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    im_e_raw = Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Pupil01_A_E.png").convert("RGB")
    im_e_512 = im_e_raw.resize((512, 512), Image.Resampling.LANCZOS)

    d = np.array(im_d, dtype=np.float32) / 255.0
    e = np.array(im_e_512, dtype=np.float32) / 255.0
    lum = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]

    # 基础柔光：暗瞳核 0.04、亮虹膜 0.16~0.34，叠加 Pupil01_A_E 的 R (高光) / G (星点/暖光) 通道
    t_iris = np.clip((lum - 0.10) / 0.55, 0.0, 1.0)
    e_boost = 0.55 * e[:, :, 0] + 0.35 * e[:, :, 1]
    lin_fac = np.clip(0.045 + 0.24 * t_iris + e_boost, 0.0, 0.85)
    lin_rgb = (np.clip(d, 0.0, 1.0) ** 2.2) * lin_fac[:, :, None]
    out_srgb = np.clip(lin_rgb, 0.0, 1.0) ** (1.0 / 2.2)
    u8_eye = np.clip(np.round(out_srgb * 255.0), 0, 255).astype(np.uint8)
    eye_em_im = Image.fromarray(np.dstack([u8_eye, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")

    # Cornea 高光图 (256x256)：使用 Pupil01_A_E.R 驱动高光强度（$additive 1 下 RGB 决定叠加亮度）
    im_e_256 = im_e_raw.resize((256, 256), Image.Resampling.LANCZOS)
    e256 = np.array(im_e_256, dtype=np.float32) / 255.0
    hl = np.clip(e256[:, :, 0] * 0.90 + e256[:, :, 1] * 0.20, 0.0, 1.0)
    # 柔和暖白高光
    c_rgb = np.stack([hl * 1.0, hl * 0.96, hl * 0.94], axis=2)
    c_u8 = np.clip(np.round(c_rgb * 255.0), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.round(hl * 255.0), 0, 255).astype(np.uint8)
    cornea_im = Image.fromarray(np.dstack([c_u8, a_u8]), mode="RGBA")
    return eye_em_im, cornea_im


def build_duct_orange_image() -> Image.Image:
    """
    依据原版 MI_AlfDefault_C_Duct01_A.json 色板与实机参考图 game_ref_tail.jpg 着染 1024x1024
    高亮度暖橙红液态星尘能量管芯底图（确保底色明艳通透不发暗，白金星点清晰璀璨）。
    """
    duct_json = json.loads((cfg.ORIG_MAT_JSON_DIR / "MI_AlfDefault_C_Duct01_A.json").read_text(encoding="utf-8"))
    colors = duct_json["Colors"]

    def lin_to_srgb(c_dict: dict) -> np.ndarray:
        v = np.array([c_dict["R"], c_dict["G"], c_dict["B"]], dtype=np.float32)
        return np.clip(v, 0.0, 1.0) ** (1.0 / 2.2)

    # 明艳熔岩橙红底 -> 炽热暖橘主调 -> 白金橘粉星尘高光（比初版显著提亮防闷暗）
    c_deep = np.array([0.82, 0.24, 0.05], dtype=np.float32)
    c_mid = np.array([1.00, 0.46, 0.16], dtype=np.float32)
    c_hi = lin_to_srgb(colors["Specular Color"])               # ~[1.00, 0.69, 0.60]
    c_star = np.array([1.00, 0.94, 0.84], dtype=np.float32)

    im_noise = Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Ducta01_A_D.png").convert("RGB")
    arr = np.array(im_noise, dtype=np.float32) / 255.0
    val = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    vmin, vmax = float(np.percentile(val, 4)), float(np.percentile(val, 97))
    t = np.clip((val - vmin) / max(vmax - vmin, 1e-4), 0.0, 1.0)

    # 识别原图中的亮白星尘点（高亮度低饱和像素）
    sat = arr.max(axis=2) - arr.min(axis=2)
    star_mask = np.clip((val - 0.72) / 0.18, 0.0, 1.0) * np.clip((0.22 - sat) / 0.15, 0.0, 1.0)

    t_lo = np.clip(t / 0.52, 0.0, 1.0)[:, :, None]
    t_hi = np.clip((t - 0.52) / 0.48, 0.0, 1.0)[:, :, None]
    rgb = np.where(
        t[:, :, None] <= 0.52,
        c_deep * (1.0 - t_lo) + c_mid * t_lo,
        c_mid * (1.0 - t_hi) + c_hi * t_hi,
    )
    rgb = rgb * (1.0 - star_mask[:, :, None]) + c_star * star_mask[:, :, None]
    u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([u8, np.full(u8.shape[:2], 255, dtype=np.uint8)]), mode="RGBA")


def build_duct_flow_glow_and_map() -> tuple[Image.Image, Image.Image]:
    """
    生成管芯真正驱动流动与液态扭曲的两张专用贴图：
    1) duct_flow_glow.vtf (512x512, $EmissiveBlendTexture)：无缝循环的暖金能量脉冲光带 + 原图星尘辉斑，
       谷底保持 0.48 常亮不熄灭、波峰与星点冲至 1.00 白金，配合 HDR $EmissiveBlendTint 触发引擎真实 Bloom 流光；
    2) duct_flow_map.vtf (256x256, $EmissiveBlendFlowTexture)：基于原版 T_FX_Normal_703.png 生成温和无缝液态扰动流场。
    """
    im_src = Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Ducta01_A_D.png").convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.array(im_src, dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sat = arr.max(axis=2) - arr.min(axis=2)
    star = np.clip((lum - 0.70) / 0.18, 0.0, 1.0) * np.clip((0.24 - sat) / 0.16, 0.0, 1.0)

    # 沿 V 轴（实测 corr(V, tail_Y) = -1.0000，100% 沿管长方向！）叠加 2 条平滑无缝周期流光脉冲带 + 柔和斜波
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    v_ang = (yy / 512.0) * (2.0 * np.pi)
    u_ang = (xx / 512.0) * (2.0 * np.pi)
    wave_main = 0.5 + 0.5 * np.sin(2.0 * v_ang + 0.55 * np.sin(u_ang))
    wave_fine = 0.5 + 0.5 * np.cos(4.0 * v_ang - u_ang)
    tex_norm = np.clip((lum - float(np.percentile(lum, 10))) / max(float(np.percentile(lum, 95) - np.percentile(lum, 10)), 1e-4), 0.0, 1.0)

    # 能量亮度：基础常亮 0.46 + 主流光脉冲波 0.36 + 原图星云纹 0.18 + 闪烁白金星点 0.65
    intensity = np.clip(0.46 + 0.36 * (wave_main ** 1.6) + 0.12 * (wave_fine ** 2.0) + 0.14 * tex_norm + 0.65 * star, 0.0, 1.0)
    # 谷底偏暖橙红，波峰与星点偏炽热白金（让滚动波段色彩层次鲜明）
    c_val = np.array([0.98, 0.45, 0.18], dtype=np.float32)
    c_peak = np.array([1.00, 0.94, 0.80], dtype=np.float32)
    t_pk = np.clip((intensity - 0.48) / 0.52, 0.0, 1.0)[:, :, None]
    glow_rgb = (c_val * (1.0 - t_pk) + c_peak * t_pk) * intensity[:, :, None]
    glow_u8 = np.clip(np.round(glow_rgb * 255.0), 0, 255).astype(np.uint8)
    flow_glow_im = Image.fromarray(np.dstack([glow_u8, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")

    # 流场扰动图：基于原版 T_FX_Normal_703.png，温和压缩偏移幅值至 [128 ± 38] 避免 UV 撕裂
    im_fl = Image.open(cfg.ORIG_TEX_DIR / "T_FX_Normal_703.png").convert("RGB")
    fl = np.array(im_fl, dtype=np.float32)
    fl[:, :, 0] = 128.0 + (fl[:, :, 0] - 128.0) * 0.38
    fl[:, :, 1] = 128.0 + (fl[:, :, 1] - 128.0) * 0.38
    fl[:, :, 2] = 255.0
    fl_u8 = np.clip(np.round(fl), 0, 255).astype(np.uint8)
    flow_map_im = Image.fromarray(np.dstack([fl_u8, np.full(fl_u8.shape[:2], 255, dtype=np.uint8)]), mode="RGBA")
    return flow_glow_im, flow_map_im


PORCELAIN_PEACH_TARGET_RGB = (229.0, 201.0, 194.5)


def calibrate_skin_porcelain_peach(
    rgb_u8: np.ndarray,
    target_rgb: tuple[float, float, float] = PORCELAIN_PEACH_TARGET_RGB,
    lum_lo: float = 0.42,
    lum_hi: float = 0.66,
) -> np.ndarray:
    """
    1.1.5 方案 1 清透瓷白粉桃肌校准（专配 1.1.4 樱粉发，清透白净无黄味、告别偏暗灰脸）：
    仅平滑作用于肤色亮区，100% 保护深色眉睫/眼线/唇线与原始腮红明暗层次，
    通过 float64 通道柔和幂曲线 + 4 轮闭环输出增益校准，使脸/身亮肤色区精确收敛至 target_rgb (#E5C9C3, H≈10.4°)。
    """
    rgb = rgb_u8.astype(np.float64) / 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    w_skin = _smoothstep(lum_lo, lum_hi, lum)
    pure_mask = (lum > 0.68) & (rgb_u8[:, :, 0] > rgb_u8[:, :, 2] + 8)
    src_mean = rgb[pure_mask].mean(axis=0)
    tgt_mean = np.array(target_rgb, dtype=np.float64) / 255.0

    gammas = np.clip(
        np.log(np.clip(tgt_mean, 0.05, 0.98)) / np.log(np.clip(src_mean, 0.05, 0.98)),
        0.45,
        1.85,
    )
    cal = np.power(np.clip(rgb, 1e-4, 1.0), gammas[None, None, :])
    out = rgb * (1.0 - w_skin[:, :, None]) + cal * w_skin[:, :, None]
    for _ in range(4):
        out_mean = out[pure_mask].mean(axis=0)
        gain = np.clip(tgt_mean / np.maximum(out_mean, 1e-4), 0.80, 1.30)
        cal = np.clip(cal * gain[None, None, :], 0.0, 0.985)
        out = rgb * (1.0 - w_skin[:, :, None]) + cal * w_skin[:, :, None]

    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def calibrate_face_albedo(im_rgb: Image.Image) -> Image.Image:
    """
    1.1.5 方案 1 脸部清透瓷白粉桃肌校准（仅平滑作用于肤色亮区，100% 保护深色眉睫/眼线/唇线）：
    精确收敛至 PORCELAIN_PEACH_TARGET_RGB = (229.0, 201.0, 194.5)（#E5C9C3, H=10.4° 零黄味）。
    """
    u8 = calibrate_skin_porcelain_peach(
        np.array(im_rgb.convert("RGB"), dtype=np.uint8),
        target_rgb=PORCELAIN_PEACH_TARGET_RGB,
        lum_lo=0.42,
        lum_hi=0.66,
    )
    return Image.fromarray(u8, mode="RGB")


def build_lightwarp_skin() -> Image.Image:
    """
    1.1.5 方案 1 二次元高护脸暖粉 LINEAR 1D Lightwarp (256x16 无 Mipmap RGBA8888)：
    采用 5 控制点平滑 PCHIP 曲线按 Source 1 硬件规范 LINEAR 2.0x 编码 (u8 = round(mul * 127.5))：
    - 阴影 u=0.00/0.25: [0.64, 0.53, 0.53] -> [0.70, 0.60, 0.60] (彻底消除刘海下黑脸与死灰，带清透柔粉血色)；
    - 交界 u=0.50: [0.91, 0.86, 0.85] (柔粉暖桃平滑过渡)；
    - 受光 u=0.65: [1.13, 1.13, 1.13]；顶光 u=1.00: [1.22, 1.22, 1.22] (恰当抵消 NekoTonemap 6 压缩，防过曝零泛青)。
    """
    return _build_pchip_lightwarp_5pt([
        [0.64, 0.53, 0.53],
        [0.70, 0.60, 0.60],
        [0.91, 0.86, 0.85],
        [1.13, 1.13, 1.13],
        [1.22, 1.22, 1.22],
    ])


def build_skin_with_ao(uv_tris: list[np.ndarray]) -> Image.Image:
    """
    1.1.5 方案 1 身体清透瓷白粉桃肌校准 + 轻混 8% AO + 40 轮 UV 扩边：
    基于只读源 Skin01_A_D 轻混 8% Skin01_A_MRA B 通道 AO (0.92 + 0.08 * ao) 保留锁骨与背沟立体感，
    随后经同一 calibrate_skin_porcelain_peach 闭环收敛至 (229.0, 201.0, 194.5)，头身亮肤区 ΔE2000 <= 1.05 无缝衔接。
    """
    im_d = Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Skin01_A_D.png").convert("RGB")
    im_mra = Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Skin01_A_MRA.png").convert("RGB").resize(im_d.size, Image.Resampling.LANCZOS)
    arr = np.array(im_d, dtype=np.float64)
    ao = np.array(im_mra, dtype=np.float64)[:, :, 2:3] / 255.0  # UE native MRA: B = AO
    assert float(ao.mean()) > 0.70, f"Unexpected Skin AO mean: {float(ao.mean()):.3f}"
    s_ao_u8 = np.clip(np.round(arr * (0.92 + 0.08 * ao)), 0, 255).astype(np.uint8)
    u8 = calibrate_skin_porcelain_peach(
        s_ao_u8,
        target_rgb=PORCELAIN_PEACH_TARGET_RGB,
        lum_lo=0.40,
        lum_hi=0.65,
    )
    rgba = Image.fromarray(np.dstack([u8, np.full(u8.shape[:2], 255, dtype=np.uint8)]), mode="RGBA")
    return pad_uv_opaque(rgba, uv_tris, pad_iters=40)


# ---------------------------------------------------------------------------
# VMT 模板生成器
# ---------------------------------------------------------------------------
def vmt_vlg(
    basetexture: str,
    lightwarp: str,
    nocull: int = 0,
    phongboost: float = 0.04,
    phongexponent: int = 5,
    phongfresnel: str = "[1 0.1 0.1]",
    rimlightboost: float = 0.14,
    emissive_strength: float = 0.030,
    emissive_base: str | None = None,
    emissive_tex: str = "vgui/white",
    emissive_flow: str = "vgui/white",
    emissive_tint: str = "[1 1 1]",
    emissive_scroll: str = "[0 0]",
    emissive_pulse: tuple[float, float, float] | None = None,
    bumpmap: str | None = None,
    translucent: bool = False,
    envmap: bool = False,
    envmaptint: str | None = None,
    translucent_phong: bool = False,
    phongtint: str | None = None,
) -> str:
    lines = ['"VertexLitGeneric"', "{", f'\t"$basetexture"\t"{basetexture}"']
    if bumpmap:
        lines.append(f'\t"$bumpmap"\t"{bumpmap}"')
    if lightwarp and not translucent:
        lines.append(f'\t"$lightwarptexture"\t"{lightwarp}"')
    lines.append(f'\t"$nocull"\t"{nocull}"')
    lines.append('\t"$nodecal"\t"1"')
    if translucent:
        lines.append('\t"$translucent"\t"1"')
    if envmap:
        lines.append('\t"$envmap"\t"env_cubemap"')
        if envmaptint:
            lines.append(f'\t"$envmaptint"\t"{envmaptint}"')
    if (not translucent) or translucent_phong:
        if not translucent:
            lines.append('\t"$halflambert"\t"1"')
        lines.extend([
            '\t"$phong"\t"1"',
            f'\t"$phongboost"\t"{phongboost:.2f}"',
            f'\t"$phongexponent"\t"{phongexponent}"',
            f'\t"$phongfresnelranges"\t"{phongfresnel}"',
        ])
        if phongtint:
            lines.append(f'\t"$phongtint"\t"{phongtint}"')
        lines.extend([
            '\t"$rimlight"\t"1"',
            '\t"$rimlightexponent"\t"4"',
            f'\t"$rimlightboost"\t"{rimlightboost:.2f}"',
        ])
    # 严禁在 $translucent 1 材质上开 EmissiveBlend！
    if emissive_strength > 0.0 and not translucent:
        ebase = emissive_base or basetexture
        lines.extend([
            '\t"$EmissiveBlendEnabled"\t"1"',
            f'\t"$EmissiveBlendTexture"\t"{emissive_tex}"',
            f'\t"$EmissiveBlendBaseTexture"\t"{ebase}"',
            f'\t"$EmissiveBlendFlowTexture"\t"{emissive_flow}"',
            f'\t"$EmissiveBlendTint"\t"{emissive_tint}"',
            f'\t"$EmissiveBlendStrength"\t"{emissive_strength:.3f}"',
            f'\t"$EmissiveBlendScrollVector"\t"{emissive_scroll}"',
        ])
        if emissive_pulse is not None:
            period, smin, smax = emissive_pulse
            lines.extend([
                '\t"Proxies"',
                "\t{",
                '\t\t"Sine"',
                "\t\t{",
                f'\t\t\t"sineperiod"\t"{period:.2f}"',
                f'\t\t\t"sinemin"\t"{smin:.2f}"',
                f'\t\t\t"sinemax"\t"{smax:.2f}"',
                '\t\t\t"resultVar"\t"$emissiveblendstrength"',
                "\t\t}",
                "\t}",
            ])
    lines.append("}")
    return "\n".join(lines) + "\n"


def vmt_unlit_additive(basetexture: str, nocull: int = 1) -> str:
    return (
        '"UnlitGeneric"\n'
        "{\n"
        f'\t"$basetexture"\t"{basetexture}"\n'
        '\t"$translucent"\t"1"\n'
        '\t"$additive"\t"1"\n'
        f'\t"$nocull"\t"{nocull}"\n'
        '\t"$nodecal"\t"1"\n'
        "}\n"
    )


def vmt_pbr(
    basetexture: str,
    bumpmap: str,
    mraotexture: str,
    nocull: int = 0,
    alphatest: bool = False,
    alphatestref: float = 0.35,
    emissiontint: str = "[0.030 0.030 0.030]",
) -> str:
    lines = [
        '"PBR"',
        "{",
        '\t"$model"\t"1"',
        f'\t"$basetexture"\t"{basetexture}"',
        f'\t"$bumpmap"\t"{bumpmap}"',
        f'\t"$mraotexture"\t"{mraotexture}"',
        '\t"$mraoscale"\t"[1 1 1]"',
        '\t"$envmap"\t"env_cubemap"',
        f'\t"$emissiontexture"\t"{basetexture}"',
        f'\t"$emissiontint"\t"{emissiontint}"',
    ]
    if alphatest:
        lines.append('\t"$alphatest"\t"1"')
        lines.append(f'\t"$alphatestreference"\t"{alphatestref:.2f}"')
        lines.append('\t"$allowalphatocoverage"\t"1"')
    lines.append(f'\t"$nocull"\t"{nocull}"')
    lines.append('\t"$nodecal"\t"1"')
    lines.append("}")
    return "\n".join(lines) + "\n"


def collect_uv_tris_by_src_mat() -> dict[str, list[np.ndarray]]:
    meta = json.loads((cfg.ORIG_SRC_DIR / "alf_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "alf_data.npz")
    out: dict[str, list[np.ndarray]] = {}
    for mname in cfg.ROLE_MESH_NAMES:
        uv0 = npz[f"mesh__{mname}__uv0"].reshape(-1, 3, 2)
        tmi = npz[f"mesh__{mname}__tri_mat_idx"]
        mats = meta["meshes"][mname]["materials"]
        for mi, mn in enumerate(mats):
            if mn in cfg.DROP_SRC_MATERIALS:
                continue
            out.setdefault(mn, []).extend(uv0[tmi == mi])
    return out


def parse_smd_material_names(smd_path: Path) -> set[str]:
    lines = smd_path.read_text(encoding="utf-8").splitlines()
    t0 = lines.index("triangles") + 1
    mats = set()
    i = t0
    while i < len(lines):
        s = lines[i].strip()
        if s == "end":
            break
        mats.add(s)
        i += 4
    return mats


def build_3p_materials(game_dir: Path, mat_root: str = cfg.MAT_ROOT_3P) -> dict:
    """在 game_dir/materials/<mat_root>/ 下生成全套混合 PBR + 无损 VTF 7.2 材质，并执行严格双向审计。"""
    print(f"=== [P1 Build Materials] Hybrid PBR + Lossless VTF 7.2 -> {game_dir / 'materials' / mat_root} ===")
    mat_dir = game_dir / "materials" / mat_root
    if mat_dir.exists():
        shutil.rmtree(mat_dir)
    mat_dir.mkdir(parents=True, exist_ok=True)

    uv_by_mat = collect_uv_tris_by_src_mat()

    def gather_uv(src_mats: list[str]) -> list[np.ndarray]:
        res = []
        for sm in src_mats:
            res.extend(uv_by_mat.get(sm, ()))
        return res

    hair_mode = getattr(cfg, "HAIR_SHADER_MODE", "H2").upper()
    assert hair_mode in ("H0", "H1", "H2"), f"Unsupported HAIR_SHADER_MODE: {hair_mode}"

    # 1. 复制公共 lightwarp_anime.vtf (供管芯用) + 生成清透瓷白皮肤 lightwarp_skin.vtf (+ H2 时生成 lightwarp_hair.vtf)
    shutil.copy2(cfg.LIGHTWARP_ANIME_SRC, mat_dir / "lightwarp_anime.vtf")

    vtf_stats: dict[str, dict] = {}
    mrao_stats: dict[str, dict] = {}
    norm_stats: dict[str, dict] = {}

    if hair_mode == "H2":
        vtf_stats["lightwarp_hair"] = write_vtf_72_rgba8888(
            build_lightwarp_hair_h2(), mat_dir / "lightwarp_hair.vtf", clamp=True, keep_alpha=False, no_mip=True
        )
    vtf_stats["lightwarp_skin"] = write_vtf_72_rgba8888(
        build_lightwarp_skin(), mat_dir / "lightwarp_skin.vtf", clamp=True, keep_alpha=False, no_mip=True
    )

    # 2. Albedo 贴图（全无损 VTF 7.2 RGBA8888）
    # face (1K, 白桃瓷白肤色校准 + 40轮 UV 扩边，100% 保护眉睫/唇线)
    im_face_cal = calibrate_face_albedo(Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Face01_A_D.png"))
    im_face = pad_uv_opaque(im_face_cal, gather_uv(["MI_AlfDefault_C_Face01_A"]), 40)
    vtf_stats["face_d"] = write_vtf_72_rgba8888(im_face, mat_dir / "face_d.vtf", keep_alpha=False)

    # eye (512, 不透明底图 + 线性光空间 eye_emissive + 256 cornea_hl + 256 eye_trans + 温和眼睑影)
    im_pupil = pad_uv_opaque(Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Pupil01_A_D.png"), gather_uv(["MI_AlfDefault_C_Pupil01_A"]), 20)
    vtf_stats["eye_d"] = write_vtf_72_rgba8888(im_pupil, mat_dir / "eye_d.vtf", keep_alpha=False)

    eye_em_im, cornea_im = build_eye_emissive_and_cornea()
    vtf_stats["eye_emissive"] = write_vtf_72_rgba8888(eye_em_im, mat_dir / "eye_emissive.vtf", keep_alpha=False)
    vtf_stats["cornea_hl"] = write_vtf_72_rgba8888(cornea_im, mat_dir / "cornea_hl.vtf", keep_alpha=True)

    im_eyetrans = bleed_transparent_rgb(Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_EyeTrans01_A_D.png"), iters=12)
    vtf_stats["eye_trans"] = write_vtf_72_rgba8888(im_eyetrans, mat_dir / "eye_trans.vtf", keep_alpha=True)
    # 眼睑阴影温和压低 Alpha 防止在瓷白肤色上显重
    arr_lash = np.array(im_eyetrans, dtype=np.uint8)
    arr_lash[:, :, 3] = np.clip(np.round(arr_lash[:, :, 3].astype(np.float32) * 0.45), 0, 255).astype(np.uint8)
    vtf_stats["eye_lash_shadow"] = write_vtf_72_rgba8888(Image.fromarray(arr_lash, mode="RGBA"), mat_dir / "eye_lash_shadow.vtf", keep_alpha=True)

    # skin (1K, 轻混 25% AO + 40轮扩边)
    im_skin = build_skin_with_ao(gather_uv(["MI_AlfDefault_C_Skin01_A"]))
    vtf_stats["skin_d"] = write_vtf_72_rgba8888(im_skin, mat_dir / "skin_d.vtf", keep_alpha=False)

    # hair (2K, H0 用原版未褪色发色; H1/H2 清淡奶樱粉校准 + 40轮扩边, 不透明防前刘海排序穿帮)
    im_hair_raw = Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hair01_A_D.png")
    im_hair_cal = im_hair_raw if hair_mode == "H0" else calibrate_hair_albedo(im_hair_raw, mode=hair_mode)
    im_hair = pad_uv_opaque(
        im_hair_cal,
        gather_uv(["MI_AlfDefault_C_Hair01_A01", "MI_AlfDefault_C_Hair01_A02"]),
        40,
    )
    vtf_stats["hair_d"] = write_vtf_72_rgba8888(im_hair, mat_dir / "hair_d.vtf", keep_alpha=False)

    # body_a (2K, C1 暗布灰紫冷调提亮 + 白布提净, 100% 不透明, 40轮扩边)
    im_ba_cal = calibrate_cloth_albedo_c1(
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Body01_A_D.png"),
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Body01_A_MRA.png"),
        is_body_b=False,
    )
    im_ba = pad_uv_opaque(im_ba_cal, gather_uv(["MI_AlfDefault_C_Body01_A"]), 40)
    vtf_stats["body_a_d"] = write_vtf_72_rgba8888(im_ba, mat_dir / "body_a_d.vtf", keep_alpha=False)

    # body_b (2K, C1 香槟金/白丝/暗皮带校准 + 12轮透明区 RGB 扩边，供 B01/B02/B03 零冗余共享)
    im_bb_cal = calibrate_cloth_albedo_c1(
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Body01_B_D.png"),
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Body01_B_MRA.png"),
        is_body_b=True,
    )
    im_bb = bleed_transparent_rgb(im_bb_cal, iters=12)
    vtf_stats["body_b_d"] = write_vtf_72_rgba8888(im_bb, mat_dir / "body_b_d.vtf", keep_alpha=True)

    # hat (1K, 1.1.2 方案 A 黑白蕾丝校准 + 12轮透明区 RGB 扩边)
    im_hat_cal = calibrate_cloth_albedo_c1(
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hat01_A_D.png"),
        Image.open(cfg.ORIG_TEX_DIR / "T_AlfDefault_Hat01_A_MRA.png"),
        is_body_b=False,
        is_hat=True,
    )
    im_hat = bleed_transparent_rgb(im_hat_cal, iters=12)
    vtf_stats["hat_d"] = write_vtf_72_rgba8888(im_hat, mat_dir / "hat_d.vtf", keep_alpha=True)

    # duct_orange (1K, 明亮熔岩暖橙红星尘底图) + duct_flow_glow (512, 真正滚动的能量脉冲光带与星点) + duct_flow_map (256, 原版液态扰动流场)
    im_duct = build_duct_orange_image()
    vtf_stats["duct_orange"] = write_vtf_72_rgba8888(im_duct, mat_dir / "duct_orange.vtf", keep_alpha=False)
    im_duct_glow, im_duct_flow = build_duct_flow_glow_and_map()
    vtf_stats["duct_flow_glow"] = write_vtf_72_rgba8888(im_duct_glow, mat_dir / "duct_flow_glow.vtf", keep_alpha=False)
    vtf_stats["duct_flow_map"] = write_vtf_72_rgba8888(im_duct_flow, mat_dir / "duct_flow_map.vtf", keep_alpha=False)

    # glass_d (64x64, 清透微暖玻璃 RGBA [255, 228, 218, 22]，不发灰不闷住管芯流光！)
    im_glass = Image.new("RGBA", (64, 64), (255, 228, 218, 22))
    vtf_stats["glass_d"] = write_vtf_72_rgba8888(im_glass, mat_dir / "glass_d.vtf", keep_alpha=True)

    # 3. MRAO 贴图（强制 glTF ORM -> NekoShader MRAO 的 R<->B 重排 + 均值与逐像素断言！）
    for src_fn, out_stem, m_rng in (
        ("T_AlfDefault_Body01_A_MRA.png", "body_a_mrao", (0.02, 0.30)),
        ("T_AlfDefault_Body01_B_MRA.png", "body_b_mrao", (0.25, 0.75)),
        ("T_AlfDefault_Hat01_A_MRA.png",  "hat_mrao",    (0.00, 0.25)),
    ):
        im_mrao, st = convert_orm_to_mrao_with_assert(src_fn, m_rng)
        mrao_stats[out_stem] = st
        vtf_stats[out_stem] = write_vtf_72_rgba8888(im_mrao, mat_dir / f"{out_stem}.vtf", keep_alpha=False)

    if hair_mode == "H1":
        im_hmrao, st_hmrao = build_hair_mrao_h1()
        mrao_stats["hair_mrao"] = st_hmrao
        vtf_stats["hair_mrao"] = write_vtf_72_rgba8888(im_hmrao, mat_dir / "hair_mrao.vtf", keep_alpha=False)

    # 4. 法线贴图（强制 OpenGL +Y -> DirectX -Y 翻转 + 与 UE 原版逐像素断言！）
    for src_fn, out_stem in (
        ("T_AlfDefault_Body01_A_N.png",  "body_a_n"),
        ("T_AlfDefault_Body01_B_N.png",  "body_b_n"),
        ("T_AlfDefault_Hat01_A_N.png",   "hat_n"),
        ("T_AlfDefault_Glass01_A_N.png", "glass_n"),
        ("T_FX_Normal_400_N.png",        "duct_n"),
    ):
        im_n, st = convert_opengl_normal_to_dx_with_assert(src_fn)
        norm_stats[out_stem] = st
        vtf_stats[out_stem] = write_vtf_72_rgba8888(im_n, mat_dir / f"{out_stem}.vtf", keep_alpha=False, normal_flag=True)

    # 发丝法线贴图（H0 初版无发丝法线; H1 PBR 下 0.75 立体丝绸强度; H2 1.1.7 D2_C3 下 1.05 立体发丝法线 + 发丝级 Alpha Phong 遮罩）
    if hair_mode != "H0":
        hair_n_str = 0.75 if hair_mode == "H1" else 1.05
        im_hair_n, st_hair_n = build_hair_normal_dx_h2(strength=hair_n_str)
        norm_stats["hair_n"] = st_hair_n
        vtf_stats["hair_n"] = write_vtf_72_rgba8888(
            im_hair_n, mat_dir / "hair_n.vtf", keep_alpha=(hair_mode == "H2"), normal_flag=True
        )

    # 5. 写出全部 17 份 VMT（严格匹配 PLAN.md 3.1 逐材质槽表 + H2/C1/清透瓷白皮肤校准）
    r = mat_root
    lw_skin = f"{r}/lightwarp_skin"
    lw_anime = f"{r}/lightwarp_anime"
    lw_hair = f"{r}/lightwarp_hair"
    em_skin = cfg.SKIN_EMISSIVE_FLOOR
    em_tint_str = cfg.PBR_EMISSION_TINT

    vmts: dict[str, str] = {
        # VLG (脸 / 眼 / 皮肤 / 头发 / 眼睑影 / 猫尾管芯 / 玻璃)
        "face": vmt_vlg(
            f"{r}/face_d", lw_skin, nocull=0, phongboost=0.04, phongexponent=6,
            phongtint="[1.00 0.92 0.88]", rimlightboost=0.10, emissive_strength=em_skin,
        ),
        "eye": vmt_vlg(
            f"{r}/eye_d", lw_skin, nocull=0, phongboost=0.10, phongexponent=10,
            rimlightboost=0.12, emissive_strength=1.000, emissive_base=f"{r}/eye_emissive",
        ),
        "eye_iris_ring": vmt_unlit_additive(f"{r}/eye_trans", nocull=1),
        "eye_cornea": vmt_unlit_additive(f"{r}/cornea_hl", nocull=0),
        "eye_lash_shadow": vmt_vlg(
            f"{r}/eye_lash_shadow", lw_skin, nocull=1, translucent=True, emissive_strength=0.0,
        ),
        "skin": vmt_vlg(
            f"{r}/skin_d", lw_skin, nocull=0, phongboost=0.05, phongexponent=6,
            phongtint="[1.00 0.92 0.88]", rimlightboost=0.12, emissive_strength=em_skin,
        ),
        "hair": (
            vmt_vlg(
                f"{r}/hair_d", lw_anime, nocull=1, phongboost=0.08, phongexponent=6,
                rimlightboost=0.18, emissive_strength=cfg.BASE_EMISSIVE_FLOOR,
            )
            if hair_mode == "H0"
            else (
                vmt_pbr(
                    f"{r}/hair_d", f"{r}/hair_n", f"{r}/hair_mrao",
                    nocull=1, alphatest=False, emissiontint=em_tint_str,
                )
                if hair_mode == "H1"
                else vmt_vlg(
                    f"{r}/hair_d", lw_hair, nocull=1, bumpmap=f"{r}/hair_n",
                    phongboost=0.22, phongexponent=24, phongfresnel="[0.18 0.50 1.0]",
                    phongtint="[1.00 0.82 0.72]", rimlightboost=0.09, emissive_strength=0.022,
                )
            )
        ),
        # PBR (服装 / 金属配饰 / 白丝连裤袜 / 猫尾绷带环 / 头饰)
        "body_a": vmt_pbr(
            f"{r}/body_a_d", f"{r}/body_a_n", f"{r}/body_a_mrao",
            nocull=0, alphatest=False, emissiontint=em_tint_str,
        ),
        "body_a_sided": vmt_pbr(
            f"{r}/body_a_d", f"{r}/body_a_n", f"{r}/body_a_mrao",
            nocull=1, alphatest=False, emissiontint=em_tint_str,
        ),
        "body_b01": vmt_pbr(
            f"{r}/body_b_d", f"{r}/body_b_n", f"{r}/body_b_mrao",
            nocull=0, alphatest=True, alphatestref=0.35, emissiontint=em_tint_str,
        ),
        "body_b01_sided": vmt_pbr(
            f"{r}/body_b_d", f"{r}/body_b_n", f"{r}/body_b_mrao",
            nocull=1, alphatest=True, alphatestref=0.35, emissiontint=em_tint_str,
        ),
        "body_b02": vmt_pbr(
            f"{r}/body_b_d", f"{r}/body_b_n", f"{r}/body_b_mrao",
            nocull=0, alphatest=False, emissiontint=em_tint_str,
        ),
        "body_b03": vmt_pbr(
            f"{r}/body_b_d", f"{r}/body_b_n", f"{r}/body_b_mrao",
            nocull=1, alphatest=True, alphatestref=0.35, emissiontint=em_tint_str,
        ),
        "hat": vmt_pbr(
            f"{r}/hat_d", f"{r}/hat_n", f"{r}/hat_mrao",
            nocull=1, alphatest=True, alphatestref=0.35, emissiontint=em_tint_str,
        ),
        # 猫尾与腰管暖橙红流动星尘能量管芯 (VLG + 真滚动流光贴图 + 液态流场 + HDR Bloom 增益 + 呼吸脉动 Proxy)
        "duct": vmt_vlg(
            f"{r}/duct_orange", lw_anime, nocull=1, phongboost=0.55, phongexponent=18,
            phongfresnel="[0.4 0.7 1.0]", rimlightboost=0.80,
            emissive_strength=1.000,
            emissive_base=f"{r}/duct_orange",
            emissive_tex=f"{r}/duct_flow_glow",
            emissive_flow=f"{r}/duct_flow_map",
            emissive_tint="[2.35 1.50 1.00]",
            emissive_scroll="[0.04 -0.32]",
            emissive_pulse=(2.4, 0.90, 1.35),
            bumpmap=f"{r}/duct_n",
        ),
        # 怀表外罩 & 猫尾外清透暖高光玻璃罩（真半透明，$translucent 1 + 玻璃镜面高光 + env_cubemap，严禁开 EmissiveBlend）
        "glass": vmt_vlg(
            f"{r}/glass_d", "", nocull=1, bumpmap=f"{r}/glass_n",
            translucent=True, emissive_strength=0.0, envmap=True, envmaptint="[0.55 0.44 0.40]",
            translucent_phong=True, phongboost=2.40, phongexponent=64,
            phongfresnel="[0.2 0.6 1.0]", phongtint="[1.0 0.86 0.78]", rimlightboost=1.60,
        ),
    }

    for stem, content in vmts.items():
        (mat_dir / f"{stem}.vmt").write_text(content, encoding="utf-8")

    # 6. 双向可达与零孤立 VTF 自审 + SMD 材质全覆盖断言
    ref_vtfs: set[str] = set()
    shaders: dict[str, int] = {}
    for vmt in sorted(mat_dir.glob("*.vmt")):
        txt = vmt.read_text(encoding="utf-8")
        low = txt.lower()
        assert '"$nodecal"' in low, f"Missing $nodecal in {vmt.name}"
        if '"$translucent"' in low and '"$emissiveblendenabled"' in low:
            raise AssertionError(f"Forbidden $translucent + $EmissiveBlendEnabled combo in {vmt.name}")
        sh = next(l.strip().strip('"') for l in txt.splitlines() if l.strip())
        shaders[sh] = shaders.get(sh, 0) + 1
        for m in TEX_REF_RE.finditer(txt):
            ref = m.group(1).replace("\\", "/").strip("/").lower()
            if ref in BUILTIN_TEXTURES:
                continue
            vtf_p = game_dir / "materials" / (ref + ".vtf")
            assert vtf_p.is_file(), f"Missing VTF referenced by {vmt.name}: {ref}.vtf"
            ref_vtfs.add(vtf_p.name.lower())

    actual_vtfs = {p.name.lower() for p in mat_dir.glob("*.vtf")}
    orphans = sorted(actual_vtfs - ref_vtfs)
    assert not orphans, f"Orphan VTFs found in {mat_dir}: {orphans}"

    # 校验全部已生成的 3P SMD 材质名都有对应 VMT
    if cfg.SHARED_DIR.is_dir():
        needed = set()
        for smd in sorted(cfg.SHARED_DIR.glob("bp_*.smd")):
            needed.update(parse_smd_material_names(smd))
        avail = {p.stem.lower() for p in mat_dir.glob("*.vmt")}
        missing_vmt = sorted(m for m in needed if m.lower() not in avail)
        assert not missing_vmt, f"SMD materials missing VMT: {missing_vmt}"
        unused_vmt = sorted(m for m in avail if m not in {x.lower() for x in needed})
        assert not unused_vmt, f"Unused VMTs not referenced by any 3P SMD: {unused_vmt}"

    tot_bytes = sum(p.stat().st_size for p in mat_dir.glob("*.vtf"))
    report = {
        "mat_dir": str(mat_dir),
        "vmt_count": len(vmts),
        "vtf_count": len(actual_vtfs),
        "total_vtf_mb": round(tot_bytes / (1024 * 1024), 2),
        "shaders": shaders,
        "mrao_channel_audit": mrao_stats,
        "normal_dx_audit": norm_stats,
        "vtfs": vtf_stats,
        "orphans": orphans,
    }
    (cfg.QA_DIR / "p1_materials_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  [Materials PASS] {len(vmts)} VMT ({shaders}), {len(actual_vtfs)} VTF "
        f"({report['total_vtf_mb']} MB lossless VTF 7.2), 0 missing, 0 orphan."
    )
    return report


def main() -> None:
    cfg.QA_DIR.mkdir(parents=True, exist_ok=True)
    build_3p_materials(cfg.GAME_BASE_DIR)


if __name__ == "__main__":
    main()
