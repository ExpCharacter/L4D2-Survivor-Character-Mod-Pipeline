# -*- coding: utf-8 -*-
"""
《极昼星蝶 · 洛天依》纯 VertexLitGeneric 全无损 RGBA8888 材质与贴图管线（零 PBR / 零 NekoShader 前置）：
1. 全套贴图均输出无损 VTF 7.2 RGBA8888 + Alpha 加权 Mipmap 链（复用实机 lightwarp_anime*.vtf）；
2. 4 张纯色贴图 (1/2/3/z.png) 合并为 256x256 2x2 调色板 (lty_palette.vtf)，零画质损失归并 22 个原材质至 2 基础槽；
3. 5 张全不透明小饰品贴图 (PD00072/S0055ANE/PAHE00008/PANE00026_01/02) 合并为 1024x512 图集 (lty_acc_atlas.vtf, 10px 边缘复制防渗色)；
4. 5 组 100% 共面 AL 自发光叠壳无损吸收：
   - 束腰 [16]+[17] (opaque) -> 合成 lty_corset.vtf + 独立 lty_corset_emissive.vtf 驱动 $EmissiveBlendEnabled；
   - 4 处真半透明薄纱 (外裙1/外裙2/手袖/翅膀) -> 离线无损 Alpha-Over 烘焙 AL 金纹/金脉并适度增亮至 $basetexture，
     VMT 严守纯 $translucent 1（不混开 $EmissiveBlendEnabled，彻底杜绝 Source 1 multi-pass 深度排序冲突）；
5. Skin1 等实心贴图执行 40 轮 8-邻域 UV Island Padding（根治黑底接缝渗黑线），透明/镂空贴图执行 12 轮 Alpha Bleeding；
6. 线性光空间合成 lty_eye_emissive.vtf 与 lty_face_emissive.vtf，防暗房灰眼白与手电直射过曝；
7. 全部 3P 材质共 25 槽（21 基础 + 4 薄壁 *_sided 关 $nocull <= 32）100% 携带 "$nodecal" "1"。
"""
from __future__ import annotations

import json
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg

TEX_REF_RE = re.compile(
    r'"\$(?:basetexture|bumpmap|lightwarptexture|selfillummask|emissiveblendbasetexture|emissiveblendtexture|emissiveblendflowtexture)"\s+"([^"]+)"',
    re.I,
)
BUILTIN_TEXTURES = {"vgui/white"}


def transform_uv_gl(pmx_mat_idx: int, pmx_tex_path: str | None, uv_gl: np.ndarray) -> np.ndarray:
    """
    将 PMX 材质的 OpenGL Bottom-Up UV 精确映射到 2x2 纯色调色板或 5-in-1 饰品图集坐标系。
    build_3p.py / build_materials.py / p5_build_1p_arms.py 严格共用此单一函数！
    """
    out = uv_gl.copy()
    tp_low = (pmx_tex_path or "").replace("\\", "/").lower()

    # 1) 4 张纯色贴图 -> 256x256 2x2 调色板象限中心安全区
    if tp_low in cfg.PALETTE_TEX_QUADS:
        qx, qy = cfg.PALETTE_TEX_QUADS[tp_low]
        # 每象限 0.5x0.5，映射到中心 [0.20, 0.30] + q*0.5，永不跨格渗色
        u_mod = np.mod(out[:, 0], 1.0)
        v_top_mod = np.mod(1.0 - out[:, 1], 1.0)
        u_new = qx * 0.5 + 0.20 + u_mod * 0.10
        v_top_new = qy * 0.5 + 0.20 + v_top_mod * 0.10
        out[:, 0] = u_new
        out[:, 1] = 1.0 - v_top_new
        return out

    # 2) 5 合 1 饰品图集 (1024x512 = 4列 x 2行，每格 256x256 内含 236x236 内容 + 10px 边缘复制)
    if pmx_mat_idx in cfg.ACC_ATLAS_SLOTS:
        _, col, row = cfg.ACC_ATLAS_SLOTS[pmx_mat_idx]
        u_mod = np.clip(out[:, 0], 0.0, 1.0)
        v_top_mod = np.clip(1.0 - out[:, 1], 0.0, 1.0)
        px_u = col * 256.0 + 10.0 + u_mod * 236.0
        px_v = row * 256.0 + 10.0 + v_top_mod * 236.0
        out[:, 0] = px_u / 1024.0
        out[:, 1] = 1.0 - (px_v / 512.0)
        return out

    return out


def bleed_transparent_rgb(im: Image.Image, iters: int = 12) -> Image.Image:
    """对 alpha == 0 透明区执行 8-邻域色彩扩散，严格不动任何 alpha > 0 像素，根治镂空/半透边缘黑圈。"""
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


def pad_uv_opaque(im_in: Image.Image, uv_polys_gl: list[np.ndarray], pad_iters: int = 40) -> Image.Image:
    """对不透明贴图在 UV 岛外做 40 轮 8-邻域扩散 Padding，保留 UV 岛内 100% 原始像素，并将 Alpha 拉满 255。"""
    arr = np.array(im_in.convert("RGBA"), dtype=np.uint8)
    h, w, _ = arr.shape
    arr[:, :, 3] = 255
    if not uv_polys_gl:
        return Image.fromarray(arr, mode="RGBA")
    mask_im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(mask_im)
    for tri_uv in uv_polys_gl:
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
    """Alpha 加权 2x2 下采样，防止透明区 RGB 污染 Mipmap 边缘。"""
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


def write_vtf_72_rgba8888(image: Image.Image, path: Path, clamp: bool = False, keep_alpha: bool = True) -> tuple[int, int]:
    """写出标准 VTF 7.2 RGBA8888（含完整 Alpha 加权 Mipmap 链，严格要求 POT 尺寸）。"""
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
        if has_alpha:
            cur = downsample_alpha_weighted(cur)
        else:
            nh, nw = max(1, cur.shape[0] // 2), max(1, cur.shape[1] // 2)
            cur = np.array(Image.fromarray(cur, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
            cur[:, :, 3] = 255
        mips.append(cur.tobytes())
    flags = (0x2000 if has_alpha else 0) | (0x000C if clamp else 0)
    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\0", 7, 2, 80, w, h, flags, 1, 0)
    struct.pack_into("<3f", header, 32, 0.5, 0.5, 0.5)
    struct.pack_into("<fIBiBBH", header, 48, 1.0, 0, len(mips), -1, 0, 0, 1)
    path.write_bytes(header + b"".join(reversed(mips)))
    return (w, h)


def bake_sheer_with_al(base_im: Image.Image, al_im: Image.Image, target_size: tuple[int, int], al_boost: float = 1.18) -> Image.Image:
    """
    将 AL 叠壳金纹/金脉无损 Alpha-Over 烘焙进半透明基础层：
    - 保留基础薄纱原始透度，在 AL 有图案处平滑叠亮金纹并按 Porter-Duff Over 提升 Alpha 令金纹清晰晶莹；
    - 执行 12 轮 Alpha Bleeding 消除半透明边缘暗边。
    """
    b_rgba = np.array(base_im.convert("RGBA").resize(target_size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    a_rgba = np.array(al_im.convert("RGBA").resize(target_size, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ba = b_rgba[:, :, 3:4]
    aa = a_rgba[:, :, 3:4]
    al_rgb = np.clip(a_rgba[:, :, :3] * al_boost, 0.0, 1.0)

    out_a = aa + ba * (1.0 - aa)
    out_rgb_pre = al_rgb * aa + b_rgba[:, :, :3] * ba * (1.0 - aa)
    out_rgb = np.where(out_a > 1e-4, out_rgb_pre / np.maximum(out_a, 1e-4), b_rgba[:, :, :3])
    out = np.concatenate([np.clip(out_rgb, 0.0, 1.0), np.clip(out_a, 0.0, 1.0)], axis=2)
    im_out = Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), mode="RGBA")
    return bleed_transparent_rgb(im_out, iters=12)


def build_palette_2x2(tex_dir: Path) -> Image.Image:
    """将 4 张纯色贴图 (1/2/3/z.png) 打包为 256x256 2x2 无损调色板。"""
    pal = Image.new("RGBA", (256, 256), (255, 255, 255, 255))
    mapping = [
        ("Tex/1.png", 0, 0),
        ("Tex/2.png", 1, 0),
        ("Tex/3.png", 0, 1),
        ("Tex/z.png", 1, 1),
    ]
    for rel, qx, qy in mapping:
        src = Image.open(tex_dir / rel).convert("RGBA")
        px = np.array(src, dtype=np.uint8)[0, 0]
        tile = Image.new("RGBA", (128, 128), (int(px[0]), int(px[1]), int(px[2]), 255))
        pal.paste(tile, (qx * 128, qy * 128))
    return pal


def build_acc_atlas_5in1(tex_dir: Path) -> Image.Image:
    """将 5 张不透明小饰品贴图打包为 1024x512 (4x2 槽位, 每格 236x236 + 10px 边缘复制防渗色)。"""
    atlas = Image.new("RGBA", (1024, 512), (49, 74, 110, 255))
    seen = set()
    for _, (rel, col, row) in cfg.ACC_ATLAS_SLOTS.items():
        if (col, row) in seen:
            continue
        seen.add((col, row))
        src = Image.open(tex_dir / rel).convert("RGBA").resize((236, 236), Image.Resampling.LANCZOS)
        arr = np.array(src, dtype=np.uint8)
        arr[:, :, 3] = 255
        padded = np.pad(arr, ((10, 10), (10, 10), (0, 0)), mode="edge")
        atlas.paste(Image.fromarray(padded, mode="RGBA"), (col * 256, row * 256))
    return atlas


def build_eye_emissive_image(face_im: Image.Image) -> Image.Image:
    """线性光空间合成 512x512 洛天依翡翠眼部自发光遮罩（瞳核 0.04 / 虹膜 0.16~0.28 / 高光 0.56）。"""
    im = face_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    t_mid = np.clip((lum - 0.12) / 0.55, 0.0, 1.0)
    t_hi = np.clip((lum - 0.72) / 0.22, 0.0, 1.0)
    lin_fac = 0.04 + 0.20 * t_mid + 0.32 * (t_hi ** 1.5)
    lin_rgb = (np.clip(arr, 0.0, 1.0) ** 2.2) * lin_fac[:, :, None]
    out_srgb = np.clip(lin_rgb, 0.0, 1.0) ** (1.0 / 2.2)
    u8 = np.clip(np.round(out_srgb * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([u8, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")


def build_face_emissive_image(face_im: Image.Image, sclera_uv_tris_gl: list[np.ndarray]) -> Image.Image:
    """线性光空间合成 512x512 脸部自发光遮罩：眼白 [04] 0.068 消夜图灰眼白 + 脸肤 0.030 与身体一致。"""
    im = face_im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32) / 255.0
    mask = Image.new("L", (512, 512), 0)
    dr = ImageDraw.Draw(mask)
    for tri_uv in sclera_uv_tris_gl:
        pts = [(float(u % 1.0) * 512.0, (1.0 - float(v % 1.0)) * 512.0) for u, v in tri_uv]
        dr.polygon(pts, fill=255)
    sm = np.array(mask) > 0
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sm |= np.roll(np.roll(sm, dy, axis=0), dx, axis=1)
    lin_fac = np.where(sm, 0.068, 0.030).astype(np.float32)
    lin_rgb = (np.clip(arr, 0.0, 1.0) ** 2.2) * lin_fac[:, :, None]
    out_srgb = np.clip(lin_rgb, 0.0, 1.0) ** (1.0 / 2.2)
    u8 = np.clip(np.round(out_srgb * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([u8, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")


def build_corset_and_emissive(base_im: Image.Image, al_im: Image.Image) -> tuple[Image.Image, Image.Image]:
    """束腰不透明基础层 + 独立金色刺绣自发光贴图（线性空间合并 0.030 托底 + 0.35 AL 发光）。"""
    b = np.array(base_im.convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    a = np.array(al_im.convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    aa = a[:, :, 3:4]
    diff_rgb = np.clip(b[:, :, :3] * (1.0 - aa) + np.clip(a[:, :, :3] * 1.08, 0.0, 1.0) * aa, 0.0, 1.0)
    diff_u8 = np.clip(np.round(diff_rgb * 255.0), 0, 255).astype(np.uint8)
    im_diff = Image.fromarray(np.dstack([diff_u8, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")

    # Emissive map (linear -> sRGB): base 0.030 + AL golden glow 0.35
    lin_em = (diff_rgb ** 2.2) * 0.030 + ((a[:, :, :3] ** 2.2) * aa * 0.35)
    em_srgb = np.clip(lin_em, 0.0, 1.0) ** (1.0 / 2.2)
    em_u8 = np.clip(np.round(em_srgb * 255.0), 0, 255).astype(np.uint8)
    im_em = Image.fromarray(np.dstack([em_u8, np.full((512, 512), 255, dtype=np.uint8)]), mode="RGBA")
    return im_diff, im_em


def make_vmt_vlg(
    basetexture: str,
    lightwarp: str,
    nocull: int = 0,
    nodecal: int = 1,
    phongboost: float = 0.16,
    phongexponent: int = 6,
    phongfresnel: str = "[0.2 0.6 1.0]",
    rimlightboost: float = 0.18,
    rimlightexponent: int = 4,
    emissive_strength: float = 0.030,
    emissive_base: str | None = None,
    alphatest: bool = False,
    alphatestref: float = 0.45,
    translucent: bool = False,
) -> str:
    ebase = emissive_base or basetexture
    lines = [
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture"\t"{basetexture}"',
        f'\t"$lightwarptexture"\t"{lightwarp}"',
        f'\t"$nocull"\t"{nocull}"',
    ]
    if nodecal:
        lines.append('\t"$nodecal"\t"1"')
    if alphatest:
        lines.append('\t"$alphatest"\t"1"')
        lines.append(f'\t"$alphatestreference"\t"{alphatestref:.2f}"')
        lines.append('\t"$allowalphatocoverage"\t"1"')
    if translucent:
        lines.append('\t"$translucent"\t"1"')
    lines.extend([
        '\t"$halflambert"\t"1"',
        '\t"$phong"\t"1"',
        f'\t"$phongboost"\t"{phongboost:.2f}"',
        f'\t"$phongexponent"\t"{phongexponent}"',
        f'\t"$phongfresnelranges"\t"{phongfresnel}"',
        '\t"$rimlight"\t"1"',
        f'\t"$rimlightexponent"\t"{rimlightexponent}"',
        f'\t"$rimlightboost"\t"{rimlightboost:.2f}"',
    ])
    # 严禁在 $translucent 1 材质上叠加 $EmissiveBlendEnabled（杜绝 Source 1 multi-pass 深度排序冲突）
    if emissive_strength > 0.0 and not translucent:
        lines.extend([
            '\t"$EmissiveBlendEnabled"\t"1"',
            '\t"$EmissiveBlendTexture"\t"vgui/white"',
            f'\t"$EmissiveBlendBaseTexture"\t"{ebase}"',
            '\t"$EmissiveBlendFlowTexture"\t"vgui/white"',
            '\t"$EmissiveBlendTint"\t"[1 1 1]"',
            f'\t"$EmissiveBlendStrength"\t"{emissive_strength:.3f}"',
            '\t"$EmissiveBlendScrollVector"\t"[0 0]"',
        ])
    lines.append("}")
    return "\n".join(lines) + "\n"


def make_vmt_unlit_solid(basetexture: str = "vgui/white", nocull: int = 0, nodecal: int = 1) -> str:
    lines = [
        '"UnlitGeneric"',
        "{",
        f'\t"$basetexture"\t"{basetexture}"',
        f'\t"$nocull"\t"{nocull}"',
    ]
    if nodecal:
        lines.append('\t"$nodecal"\t"1"')
    lines.append("}")
    return "\n".join(lines) + "\n"


def collect_uv_tris_by_pmx_mat(meta: dict, npz) -> dict[int, list[np.ndarray]]:
    uv = npz["uv_gl"]
    tris = npz["tris"]
    tmi = npz["tri_mat_idx"]
    mats = meta["materials"]
    out: dict[int, list[np.ndarray]] = {}
    for mi in np.unique(tmi):
        mi_int = int(mi)
        if mi_int in cfg.DROP_PMX_MATS:
            continue
        ts = tris[tmi == mi_int]
        tp = mats[mi_int]["tex_path"]
        uv_t = transform_uv_gl(mi_int, tp, uv[ts.reshape(-1)]).reshape(-1, 3, 2)
        out[mi_int] = [uv_t[i] for i in range(len(uv_t))]
    return out


def build_3p_materials(game_dir: Path, mat_root_3p: str | None = None) -> dict:
    """生成全部全无损纯 VertexLitGeneric RGBA8888 3P VTF + VMT 到 game_dir/materials/<mat_root_3p>/。"""
    mroot = (mat_root_3p or cfg.MAT_ROOT_3P).strip("/")
    out_dir = game_dir / "materials" / mroot
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = cfg.ORIG_TEX_DIR

    meta = json.loads((cfg.ORIG_SRC_DIR / "luotianyi_pmx_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "luotianyi_pmx_data.npz")
    uv_by_mat = collect_uv_tris_by_pmx_mat(meta, npz)

    # 1. 复制无损 lightwarp
    shutil.copy2(cfg.LIGHTWARP_ANIME_SRC, out_dir / "lightwarp_anime.vtf")
    shutil.copy2(cfg.LIGHTWARP_SKIN_SRC, out_dir / "lightwarp_anime_skin.vtf")

    vtf_stats = {}

    def save_vtf(stem: str, im: Image.Image, keep_alpha: bool = True, clamp: bool = False) -> None:
        p = out_dir / f"{stem}.vtf"
        sz = write_vtf_72_rgba8888(im, p, clamp=clamp, keep_alpha=keep_alpha)
        vtf_stats[f"{stem}.vtf"] = {"size": list(sz), "bytes": p.stat().st_size, "alpha": keep_alpha}
        print(f"  VTF {stem:22s}: {sz[0]:4d}x{sz[1]:4d} alpha={int(keep_alpha)} -> {p.stat().st_size / 1048576:5.2f} MB")

    # 2. 脸部 + 眼部自发光
    face_raw = Image.open(tex_dir / "Tex/face_MikuAp02.png").convert("RGBA")
    face_bleed = bleed_transparent_rgb(face_raw, iters=12)
    save_vtf("lty_face", face_bleed, keep_alpha=True)
    save_vtf("lty_face_emissive", build_face_emissive_image(face_raw, uv_by_mat.get(4, [])), keep_alpha=False)
    save_vtf("lty_eye_emissive", build_eye_emissive_image(face_raw), keep_alpha=False)

    # 3. 身体皮肤 + 蓝美甲 (40 轮 UV Island Padding 彻底根治黑底接缝黑线！)
    skin_raw = Image.open(tex_dir / "Tex/Skin1.png").convert("RGBA")
    skin_pad = pad_uv_opaque(skin_raw, uv_by_mat.get(10, []) + uv_by_mat.get(11, []), pad_iters=40)
    save_vtf("lty_body", skin_pad, keep_alpha=False)

    # 4. 前发 & 后发 (NPOT 691x610 -> POT 1024^2 + 40 轮 UV Padding)
    hf_raw = Image.open(tex_dir / "Tex/tianyi.png").convert("RGBA")
    hf_pad = pad_uv_opaque(hf_raw, uv_by_mat.get(40, []) + uv_by_mat.get(41, []) + uv_by_mat.get(42, []), pad_iters=40)
    save_vtf("lty_hair_front", hf_pad, keep_alpha=False)

    hb_raw = Image.open(tex_dir / "Tex/tianyi2.png").convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
    hb_uv = []
    for mi in (43, 44, 46, 47, 48):
        hb_uv.extend(uv_by_mat.get(mi, []))
    hb_pad = pad_uv_opaque(hb_raw, hb_uv, pad_iters=40)
    save_vtf("lty_hair_back", hb_pad, keep_alpha=False)

    # 5. 2x2 纯色调色板 & 5-in-1 饰品图集
    save_vtf("lty_palette", build_palette_2x2(tex_dir), keep_alpha=False, clamp=True)
    save_vtf("lty_acc_atlas", build_acc_atlas_5in1(tex_dir), keep_alpha=False, clamp=True)

    # 6. 束腰 (吸收 [17] AL -> 独立自发光，不 clamp 以支持平铺 wrap UV)
    c_diff, c_em = build_corset_and_emissive(
        Image.open(tex_dir / "Tex1/S0178D_06_01_D.png"),
        Image.open(tex_dir / "Tex1/S0178D_06_02_D.png"),
    )
    save_vtf("lty_corset", c_diff, keep_alpha=False, clamp=False)
    save_vtf("lty_corset_emissive", c_em, keep_alpha=False, clamp=False)

    # 7. 水晶 (鞋/王冠/手镯/胸宝石 -> opaque glossy)
    crys_raw = Image.open(tex_dir / "Tex1/Jade1_D.png").convert("RGBA")
    crys_uv = []
    for mi in (22, 27, 29, 57):
        crys_uv.extend(uv_by_mat.get(mi, []))
    save_vtf("lty_crystal", pad_uv_opaque(crys_raw, crys_uv, pad_iters=40), keep_alpha=False)

    # 8. 腿荷叶边 ($alphatest + A2C)、飘带 (opaque)、头花/花蕊 ($alphatest + A2C)、蝴蝶 (opaque 去 204 Alpha)
    lfr_raw = Image.open(tex_dir / "Tex1/S0012S_2_01_01_D.png").convert("RGBA")
    save_vtf("lty_leg_frill", bleed_transparent_rgb(lfr_raw, iters=12), keep_alpha=True)

    rib_raw = Image.open(tex_dir / "Tex1/S0066_2ANE_01_01_D.png").convert("RGBA")
    save_vtf("lty_ribbon", pad_uv_opaque(rib_raw, uv_by_mat.get(59, []), pad_iters=40), keep_alpha=False)

    flw_raw = Image.open(tex_dir / "Tex1/S0057_2_11_01_D.png").convert("RGBA")
    save_vtf("lty_flower", bleed_transparent_rgb(flw_raw, iters=12), keep_alpha=True)

    bfly_raw = Image.open(tex_dir / "Tex/Morpho.bmp").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    save_vtf("lty_butterfly", pad_uv_opaque(bfly_raw, uv_by_mat.get(66, []), pad_iters=40), keep_alpha=False)

    # 9. 4 处真半透明薄纱 (离线 Alpha-Over 无损烘焙 AL 金纹/金线/金翅脉)
    save_vtf(
        "lty_skirt_outer1",
        bake_sheer_with_al(
            Image.open(tex_dir / "Tex1/S0094_2D_01_01_D.png"),
            Image.open(tex_dir / "Tex1/S0094_2D_01_02_D.png"),
            (1024, 1024),
            al_boost=1.18,
        ),
        keep_alpha=True,
    )
    save_vtf(
        "lty_skirt_outer2",
        bake_sheer_with_al(
            Image.open(tex_dir / "Tex1/S0043D_02_02_D.png"),
            Image.open(tex_dir / "Tex1/S0043D_02_04_D.png"),
            (1024, 1024),
            al_boost=1.20,
        ),
        keep_alpha=True,
    )
    save_vtf(
        "lty_sleeve",
        bake_sheer_with_al(
            Image.open(tex_dir / "Tex1/S0050_2D_01_01_D.png"),
            Image.open(tex_dir / "Tex1/S0050_2D_01_02_D.png"),
            (1024, 1024),
            al_boost=1.18,
        ),
        keep_alpha=True,
    )
    save_vtf(
        "lty_wings",
        bake_sheer_with_al(
            Image.open(tex_dir / "Tex1/03.png"),
            Image.open(tex_dir / "Tex1/03-1.png"),
            (1024, 1024),
            al_boost=1.22,
        ),
        keep_alpha=True,
    )

    # 10. 写出 25 个 3P VMT (21 基础 + 4 *_sided 单面防闪烁，全带 $nodecal 1)
    lw_skin = f"{mroot}/lightwarp_anime_skin"
    lw_anim = f"{mroot}/lightwarp_anime"

    vmt_specs: dict[str, str] = {
        "lty_face": make_vmt_vlg(
            f"{mroot}/lty_face", lw_skin, nocull=0, phongboost=0.06, phongexponent=8,
            rimlightboost=0.08, emissive_strength=1.0, emissive_base=f"{mroot}/lty_face_emissive",
        ),
        "lty_eyelash": make_vmt_vlg(
            f"{mroot}/lty_face", lw_anim, nocull=0, phongboost=0.08, phongexponent=8,
            rimlightboost=0.05, emissive_strength=0.020,
        ),
        "lty_eye": make_vmt_vlg(
            f"{mroot}/lty_face", lw_anim, nocull=0, phongboost=0.22, phongexponent=20,
            rimlightboost=0.06, emissive_strength=1.0, emissive_base=f"{mroot}/lty_eye_emissive",
        ),
        "lty_eye_hl": make_vmt_unlit_solid("vgui/white", nocull=0, nodecal=1),
        "lty_body": make_vmt_vlg(
            f"{mroot}/lty_body", lw_skin, nocull=0, phongboost=0.10, phongexponent=8,
            rimlightboost=0.12, emissive_strength=0.030,
        ),
        "lty_hair_front": make_vmt_vlg(
            f"{mroot}/lty_hair_front", lw_anim, nocull=1, phongboost=0.28, phongexponent=14,
            rimlightboost=0.24, emissive_strength=0.030,
        ),
        "lty_hair_back": make_vmt_vlg(
            f"{mroot}/lty_hair_back", lw_anim, nocull=1, phongboost=0.28, phongexponent=14,
            rimlightboost=0.24, emissive_strength=0.030,
        ),
        "lty_hair_back_sided": make_vmt_vlg(
            f"{mroot}/lty_hair_back", lw_anim, nocull=0, phongboost=0.28, phongexponent=14,
            rimlightboost=0.24, emissive_strength=0.030,
        ),
        "lty_palette_cloth": make_vmt_vlg(
            f"{mroot}/lty_palette", lw_anim, nocull=1, phongboost=0.14, phongexponent=6,
            rimlightboost=0.18, emissive_strength=0.030,
        ),
        "lty_palette_cloth_sided": make_vmt_vlg(
            f"{mroot}/lty_palette", lw_anim, nocull=0, phongboost=0.14, phongexponent=6,
            rimlightboost=0.18, emissive_strength=0.030,
        ),
        "lty_palette_gold": make_vmt_vlg(
            f"{mroot}/lty_palette", lw_anim, nocull=1, phongboost=0.85, phongexponent=28,
            phongfresnel="[0.4 0.8 1.0]", rimlightboost=0.42, rimlightexponent=3, emissive_strength=0.055,
        ),
        "lty_palette_gold_sided": make_vmt_vlg(
            f"{mroot}/lty_palette", lw_anim, nocull=0, phongboost=0.85, phongexponent=28,
            phongfresnel="[0.4 0.8 1.0]", rimlightboost=0.42, rimlightexponent=3, emissive_strength=0.055,
        ),
        "lty_corset": make_vmt_vlg(
            f"{mroot}/lty_corset", lw_anim, nocull=1, phongboost=0.35, phongexponent=16,
            rimlightboost=0.22, emissive_strength=1.0, emissive_base=f"{mroot}/lty_corset_emissive",
        ),
        "lty_acc_atlas": make_vmt_vlg(
            f"{mroot}/lty_acc_atlas", lw_anim, nocull=1, phongboost=0.42, phongexponent=18,
            rimlightboost=0.26, emissive_strength=0.035,
        ),
        "lty_acc_atlas_sided": make_vmt_vlg(
            f"{mroot}/lty_acc_atlas", lw_anim, nocull=0, phongboost=0.42, phongexponent=18,
            rimlightboost=0.26, emissive_strength=0.035,
        ),
        "lty_crystal": make_vmt_vlg(
            f"{mroot}/lty_crystal", lw_anim, nocull=1, phongboost=1.10, phongexponent=42,
            phongfresnel="[0.5 0.85 1.0]", rimlightboost=0.55, rimlightexponent=3, emissive_strength=0.060,
        ),
        "lty_leg_frill": make_vmt_vlg(
            f"{mroot}/lty_leg_frill", lw_anim, nocull=1, phongboost=0.14, phongexponent=6,
            rimlightboost=0.16, emissive_strength=0.030, alphatest=True, alphatestref=0.35,
        ),
        "lty_ribbon": make_vmt_vlg(
            f"{mroot}/lty_ribbon", lw_anim, nocull=1, phongboost=0.22, phongexponent=10,
            rimlightboost=0.22, emissive_strength=0.035,
        ),
        "lty_flower": make_vmt_vlg(
            f"{mroot}/lty_flower", lw_anim, nocull=1, phongboost=0.18, phongexponent=8,
            rimlightboost=0.22, emissive_strength=0.040, alphatest=True, alphatestref=0.30,
        ),
        "lty_stamen": make_vmt_vlg(
            f"{mroot}/lty_flower", lw_anim, nocull=1, phongboost=0.30, phongexponent=12,
            rimlightboost=0.30, emissive_strength=0.280, alphatest=True, alphatestref=0.25,
        ),
        "lty_butterfly": make_vmt_vlg(
            f"{mroot}/lty_butterfly", lw_anim, nocull=0, phongboost=0.65, phongexponent=24,
            phongfresnel="[0.35 0.75 1.0]", rimlightboost=0.45, rimlightexponent=3, emissive_strength=0.140,
        ),
        # 4 真半透明薄纱（纯净 $translucent 1，绝不叠加 $EmissiveBlendEnabled！）
        "lty_skirt_outer1": make_vmt_vlg(
            f"{mroot}/lty_skirt_outer1", lw_anim, nocull=1, phongboost=0.25, phongexponent=12,
            rimlightboost=0.28, emissive_strength=0.0, translucent=True,
        ),
        "lty_skirt_outer2": make_vmt_vlg(
            f"{mroot}/lty_skirt_outer2", lw_anim, nocull=1, phongboost=0.28, phongexponent=14,
            rimlightboost=0.30, emissive_strength=0.0, translucent=True,
        ),
        "lty_sleeve": make_vmt_vlg(
            f"{mroot}/lty_sleeve", lw_anim, nocull=1, phongboost=0.24, phongexponent=12,
            rimlightboost=0.26, emissive_strength=0.0, translucent=True,
        ),
        "lty_wings": make_vmt_vlg(
            f"{mroot}/lty_wings", lw_anim, nocull=1, phongboost=0.40, phongexponent=18,
            rimlightboost=0.40, emissive_strength=0.0, translucent=True,
        ),
    }

    for stem, txt in vmt_specs.items():
        (out_dir / f"{stem}.vmt").write_text(txt, encoding="utf-8")

    # 校验全部 VMT 引用与 0 孤立 VTF
    used_vtfs = set()
    for stem, txt in vmt_specs.items():
        assert '"$nodecal"\t"1"' in txt, f"3P VMT {stem} missing $nodecal 1!"
        for m in TEX_REF_RE.finditer(txt):
            ref = m.group(1).strip("/\\").replace("\\", "/").lower()
            if ref in BUILTIN_TEXTURES:
                continue
            p_vtf = game_dir / "materials" / f"{ref}.vtf"
            assert p_vtf.is_file(), f"VMT {stem} references missing VTF: {p_vtf}"
            used_vtfs.add(p_vtf.name.lower())

    disk_vtfs = {p.name.lower() for p in out_dir.glob("*.vtf")}
    orphan = sorted(disk_vtfs - used_vtfs)
    assert not orphan, f"Orphan VTFs in {out_dir}: {orphan}"

    print(
        f"=== [Materials] Generated {len(vmt_specs)} VMTs & {len(disk_vtfs)} lossless VTFs "
        f"(0 missing, 0 orphan, 0 PBR) -> {out_dir} ==="
    )
    return {
        "vmt_count": len(vmt_specs),
        "vtf_count": len(disk_vtfs),
        "vtf_stats": vtf_stats,
        "vmt_names": sorted(vmt_specs.keys()),
    }


def build_1p_materials(game_dir: Path, used_mats: set[str] | None = None) -> dict:
    """
    构建零重复 VTF 的 1P 手模纯 VertexLitGeneric VMT（100% 复用同包 3P 无损 VTF，无 PBR / 无 NekoShader）：
    - lty_body (完整手臂皮肤 + 10 片蓝美甲)
    - lty_palette_cloth (缠绕丝带 + 手腕蝴蝶结 + 物理飘动垂丝带)
    - lty_palette_gold (薄纱泡泡袖上下及袖口金边)
    - lty_crystal (左右不对称水晶手镯)
    - lty_sleeve (半透明薄纱泡泡袖含烘焙金线，纯净 $translucent 1 无 multi-pass 冲突)
    """
    dst_1p = game_dir / "materials" / cfg.MAT_ROOT_1P
    if dst_1p.exists():
        shutil.rmtree(dst_1p)
    dst_1p.mkdir(parents=True, exist_ok=True)

    r3 = cfg.MAT_ROOT_3P
    lw_skin = f"{r3}/lightwarp_anime_skin"
    lw_anim = f"{r3}/lightwarp_anime"

    all_vmts_1p = {
        "lty_body": make_vmt_vlg(
            f"{r3}/lty_body", lw_skin, nocull=0, nodecal=0,
            phongboost=0.10, phongexponent=8, rimlightboost=0.12, emissive_strength=0.030,
        ),
        "lty_palette_cloth": make_vmt_vlg(
            f"{r3}/lty_palette", lw_anim, nocull=1, nodecal=0,
            phongboost=0.14, phongexponent=6, rimlightboost=0.18, emissive_strength=0.030,
        ),
        "lty_palette_gold": make_vmt_vlg(
            f"{r3}/lty_palette", lw_anim, nocull=1, nodecal=0,
            phongboost=0.85, phongexponent=28, phongfresnel="[0.4 0.8 1.0]",
            rimlightboost=0.42, rimlightexponent=3, emissive_strength=0.055,
        ),
        "lty_crystal": make_vmt_vlg(
            f"{r3}/lty_crystal", lw_anim, nocull=1, nodecal=0,
            phongboost=1.10, phongexponent=42, phongfresnel="[0.5 0.85 1.0]",
            rimlightboost=0.55, rimlightexponent=3, emissive_strength=0.060,
        ),
        "lty_sleeve": make_vmt_vlg(
            f"{r3}/lty_sleeve", lw_anim, nocull=1, nodecal=0,
            phongboost=0.24, phongexponent=12, rimlightboost=0.26,
            emissive_strength=0.0, translucent=True,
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

    rep = {"vmt_count": len(vmts_1p), "duplicate_vtfs": 0, "vmts": sorted(vmts_1p.keys())}
    print(f"  [P5 1P Materials] Built {len(vmts_1p)} zero-duplicate pure VLG VMTs -> {dst_1p}")
    return rep


if __name__ == "__main__":
    build_3p_materials(cfg.GAME_BASE_DIR)
