# -*- coding: utf-8 -*-
"""
P6 宿主机后处理、256x256 Baseline RGB addonimage.jpg 生成与全量材质基线总审：
1. 合成 512 规格 Louis (manager) 专属 VGUI：
   - s_panel_manager (512x512, VTF 7.2 RGBA8888, Clamp 0x000C)
   - select_louis (512x512, VTF 7.2 RGBA8888, Clamp 0x000C)
   - s_panel_manager_incap (512x256 透明 Alpha, Clamp+Alpha 0x200C, 经 12 轮 RGB 扩边根治黑圈)
2. 生成 256x256 标准非渐进 Baseline RGB JPEG (progressive=False, SOF0=True, SOF2=False) 到 game_remake/addonimage.jpg；
3. 生成 qa/p6_vgui_preview.png 供亲眼审图，并同步保存透明/合成 PNG 备份至 delivery/vgui_png/；
4. 对 game_remake 下 3P (survivor_manager) + 1P (v_arms_louis) + VGUI 全部材质做双向完整性、0 PBR、3P 全带 $nodecal 1、
   全无损 RGBA8888 VTF 7.2、单行 $cdmaterials 严格复核，输出 qa/material_baseline.json。
"""
from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg
import build_materials as bmat

sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def make_starry_radial_gradient(
    w: int,
    h: int,
    c_inner: tuple[int, int, int],
    c_mid: tuple[int, int, int],
    c_outer: tuple[int, int, int],
    seed: int = 2026,
) -> Image.Image:
    """生成《极昼星蝶》冰蓝极昼光晕 + 深星空靛蓝径向渐变与柔和微星点氛围底图。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1) - 0.50) * 2.0
    ny = (yy / max(1, h - 1) - 0.40) * 2.0
    r = np.clip(np.hypot(nx, ny) / 1.38, 0.0, 1.0)
    ci = np.array(c_inner, dtype=np.float32)[None, None, :]
    cm = np.array(c_mid, dtype=np.float32)[None, None, :]
    co = np.array(c_outer, dtype=np.float32)[None, None, :]

    t1 = np.clip(r / 0.55, 0.0, 1.0)
    t1 = t1 * t1 * (3.0 - 2.0 * t1)
    t2 = np.clip((r - 0.45) / 0.55, 0.0, 1.0)
    t2 = t2 * t2 * (3.0 - 2.0 * t2)
    rgb = ci * (1.0 - t1[:, :, None]) + cm * t1[:, :, None]
    rgb = rgb * (1.0 - t2[:, :, None]) + co * t2[:, :, None]

    # 点缀柔和星辉光斑（外圈星空区，绝不抢人物主视觉）
    rng = np.random.default_rng(seed)
    for _ in range(36):
        sx = float(rng.uniform(0.06, 0.94)) * w
        sy = float(rng.uniform(0.05, 0.92)) * h
        rad = float(rng.uniform(1.4, 3.6))
        br = float(rng.uniform(0.28, 0.72))
        col = np.array([255.0, 246.0, 210.0], dtype=np.float32) if rng.random() < 0.45 else np.array([210.0, 236.0, 255.0], dtype=np.float32)
        d2 = (xx - sx) ** 2 + (yy - sy) ** 2
        glow = np.exp(-d2 / (2.0 * rad * rad)) * br
        rgb = rgb * (1.0 - glow[:, :, None]) + col[None, None, :] * glow[:, :, None]

    rgb_u8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    return Image.fromarray(np.concatenate([rgb_u8, alpha], axis=2), mode="RGBA")


def check_baseline_jpeg(jpg_path: Path) -> dict:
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
    assert im.size == (256, 256) and im.mode == "RGB", f"Unexpected addonimage: {im.size}, {im.mode}"
    assert has_sof0 and not has_sof2, f"JPEG must be non-progressive Baseline RGB (SOF0={has_sof0}, SOF2={has_sof2})"
    return {"size": list(im.size), "mode": im.mode, "baseline_sof0": has_sof0, "progressive_sof2": has_sof2, "bytes": len(raw)}


def build_vgui_and_cover() -> tuple[dict, dict]:
    raw_dir = cfg.QA_DIR / "vgui_raw"
    vgui_dir = cfg.GAME_REMAKE_DIR / "materials" / "vgui"
    vgui_dir.mkdir(parents=True, exist_ok=True)
    png_backup = cfg.DELIVERY_DIR / "vgui_png"
    png_backup.mkdir(parents=True, exist_ok=True)

    # 1) s_panel_manager (512x512：极昼冰蓝 -> 星蝶深靛蓝径向光晕)
    fg_hud = Image.open(raw_dir / "s_panel_manager_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    bg_hud = make_starry_radial_gradient(512, 512, (236, 246, 255), (104, 134, 198), (26, 36, 78), seed=712)
    im_hud = Image.alpha_composite(bg_hud, fg_hud).convert("RGBA")

    # 2) select_louis (512x512：夜蝶回响圆舞曲璀璨星空半身肖像)
    fg_lob = Image.open(raw_dir / "select_louis_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    bg_lob = make_starry_radial_gradient(512, 512, (240, 248, 255), (92, 122, 188), (20, 28, 64), seed=2026)
    im_lob = Image.alpha_composite(bg_lob, fg_lob).convert("RGBA")

    # 3) s_panel_manager_incap (512x256：透明 Alpha + 12 轮 RGB 扩边消黑圈)
    im_inc_raw = Image.open(raw_dir / "s_panel_manager_incap.png").convert("RGBA").resize((512, 256), Image.Resampling.LANCZOS)
    assert im_inc_raw.getchannel("A").getextrema()[0] < 10, "Incap VGUI must have transparent background!"
    im_inc = bmat.bleed_transparent_rgb(im_inc_raw, iters=12)

    im_hud.save(png_backup / "s_panel_manager.png")
    im_lob.save(png_backup / "select_louis.png")
    im_inc_raw.save(png_backup / "s_panel_manager_incap.png")

    specs = [
        ("s_panel_manager", im_hud, (512, 512), False),
        ("select_louis", im_lob, (512, 512), False),
        ("s_panel_manager_incap", im_inc, (512, 256), True),
    ]
    vgui_rep = {}
    for stem, im, exp_sz, has_alpha in specs:
        vtf_p = vgui_dir / f"{stem}.vtf"
        vmt_p = vgui_dir / f"{stem}.vmt"
        sz = bmat.write_vtf_72_rgba8888(im, vtf_p, clamp=True, keep_alpha=has_alpha)
        assert sz == exp_sz
        raw_vtf = vtf_p.read_bytes()
        ver_maj, ver_min, _, w, h, flags = struct.unpack_from("<IIIHHI", raw_vtf, 4)
        assert (ver_maj, ver_min) == (7, 2) and (w, h) == exp_sz
        assert (flags & 0x000C) == 0x000C
        if has_alpha:
            assert (flags & 0x2000) == 0x2000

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
        vgui_rep[stem] = {"size": list(exp_sz), "vtf_version": "7.2", "flags_hex": f"0x{flags:04x}", "has_alpha": has_alpha}
        print(f"  VGUI [{stem:22s}]: {w}x{h} VTF 7.2 RGBA8888 flags=0x{flags:04x}")

    # 4) 256x256 标准非渐进 Baseline RGB addonimage.jpg
    cover_p = cfg.GAME_REMAKE_DIR / "addonimage.jpg"
    im_cov = im_lob.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    im_cov.save(cover_p, format="JPEG", quality=93, progressive=False, optimize=False, subsampling=0)
    cover_rep = check_baseline_jpeg(cover_p)
    print(f"  Cover [addonimage.jpg]: {cover_rep}")

    # 5) 拼合预览图 qa/p6_vgui_preview.png
    canvas = Image.new("RGB", (512 * 3, 512 + 36), (18, 22, 34))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(im_hud.convert("RGB"), (0, 36))
    canvas.paste(im_lob.convert("RGB"), (512, 36))

    chk = Image.new("RGBA", (512, 256), (44, 52, 74, 255))
    cd = ImageDraw.Draw(chk)
    for y in range(0, 256, 16):
        for x in range(0, 512, 16):
            if ((x // 16) + (y // 16)) % 2 == 0:
                cd.rectangle([x, y, x + 15, y + 15], fill=(66, 78, 108, 255))
    inc_vis = Image.alpha_composite(chk, im_inc_raw).convert("RGB")
    canvas.paste(inc_vis, (1024, 36))
    canvas.paste(im_cov, (1024 + 128, 36 + 256))

    labels = [
        (0, "1. s_panel_manager (512x512 HUD)"),
        (512, "2. select_louis (512x512 Lobby)"),
        (1024, "3. Incap (512x256 Alpha) + addonimage.jpg (256x256)"),
    ]
    for x0, txt in labels:
        draw.rectangle([x0, 0, x0 + 512, 36], fill=(14, 18, 30))
        draw.text((x0 + 12, 10), txt, fill=(230, 242, 255))

    prev_p = cfg.QA_DIR / "p6_vgui_preview.png"
    canvas.save(prev_p)
    print(f"  Saved VGUI preview -> {prev_p}")
    return vgui_rep, cover_rep


def audit_material_baseline() -> dict:
    mat_root = cfg.GAME_REMAKE_DIR / "materials"
    mdl3 = MdlV49(ByteIO((cfg.GAME_REMAKE_DIR / cfg.LOUIS_3P_MDL_REL).read_bytes())); mdl3.read()
    mdl1 = MdlV49(ByteIO((cfg.GAME_REMAKE_DIR / cfg.LOUIS_1P_MDL_REL).read_bytes())); mdl1.read()

    cd3 = [p.replace("\\", "/") for p in mdl3.materials_paths]
    cd1 = [p.replace("\\", "/") for p in mdl1.materials_paths]
    assert cd3 == cfg.CDMATERIALS_3P, f"3P $cdmaterials mismatch: {cd3}"
    assert cd1 == cfg.CDMATERIALS_1P, f"1P $cdmaterials mismatch: {cd1}"

    for tag, mdl, cd in (("3P", mdl3, cd3[0]), ("1P", mdl1, cd1[0])):
        for m in mdl.materials:
            vmt_p = mat_root / cd / f"{m.name}.vmt"
            assert vmt_p.is_file(), f"{tag} MDL references missing VMT: {vmt_p}"

    shader_counts = Counter()
    all_vmts = sorted(mat_root.rglob("*.vmt"))
    all_vtfs = {p.resolve() for p in mat_root.rglob("*.vtf")}
    ref_vtfs = set()
    vmt_records = {}

    for vp in all_vmts:
        rel = vp.relative_to(mat_root).as_posix()
        txt = vp.read_text(encoding="utf-8")
        first = next((l.strip().strip('"') for l in txt.splitlines() if l.strip() and not l.strip().startswith("//")), "unknown")
        shader_counts[first] += 1

        assert '"PBR"' not in txt and '"NekoToon"' not in txt and '"NekoShader"' not in txt, f"Forbidden PBR/NekoToon in {rel}"
        assert '"$no_draw"' not in txt.lower() and "/hidden/" not in rel.lower(), f"Forbidden hidden/$no_draw in {rel}"

        # 严查 $translucent 1 绝不与 $EmissiveBlendEnabled 共存
        if '"$translucent"\t"1"' in txt and rel.startswith("models/"):
            assert '"$EmissiveBlendEnabled"' not in txt, f"Translucent + EmissiveBlend conflict in {rel}"

        if rel.startswith("models/survivors/"):
            if vp.stem == "lty_eye_hl":
                assert first == "UnlitGeneric", f"Eye highlight must be UnlitGeneric: {rel}"
            else:
                assert first == "VertexLitGeneric", f"3P shader mismatch in {rel}: {first}"
            assert '"$nodecal"\t"1"' in txt, f"3P VMT missing $nodecal 1: {rel}"
        elif rel.startswith("models/weapons/"):
            assert first == "VertexLitGeneric", f"1P must be VertexLitGeneric: {rel}"
        elif rel.startswith("vgui/"):
            assert first == "UnlitGeneric", f"VGUI must be UnlitGeneric: {rel}"

        refs = []
        for m in bmat.TEX_REF_RE.finditer(txt):
            r = m.group(1).strip("/\\").replace("\\", "/").lower()
            if r in bmat.BUILTIN_TEXTURES:
                continue
            tp = mat_root / f"{r}.vtf"
            assert tp.is_file(), f"Missing VTF {tp} referenced by {rel}"
            ref_vtfs.add(tp.resolve())
            refs.append(r)
        vmt_records[rel] = {"shader": first, "textures": refs}

    vtf_formats = Counter()
    for vp in sorted(all_vtfs):
        raw = vp.read_bytes()
        vmaj, vmin, _, w, h, _ = struct.unpack_from("<IIIHHI", raw, 4)
        _, img_fmt, _ = struct.unpack_from("<fIB", raw, 48)
        assert vmaj == 7 and vmin in (1, 2, 3, 4), f"Unexpected VTF version in {vp.name}: {vmaj}.{vmin}"
        if vp.name.startswith("lightwarp_"):
            vtf_formats[f"lightwarp_fmt{img_fmt}"] += 1
        else:
            assert (vmaj, vmin) == (7, 2) and img_fmt == 0, f"Non-lossless RGBA8888 VTF 7.2 in {vp.name}: v{vmaj}.{vmin} fmt={img_fmt}"
            vtf_formats["RGBA8888"] += 1

    orphans = sorted(p.relative_to(mat_root).as_posix() for p in (all_vtfs - ref_vtfs))
    assert not orphans, f"Orphan VTFs in game_remake/materials: {orphans}"

    rep = {
        "cdmaterials_3p": cd3,
        "cdmaterials_1p": cd1,
        "mdl3_materials_count": len(mdl3.materials),
        "mdl1_materials_count": len(mdl1.materials),
        "total_vmts": len(all_vmts),
        "total_vtfs": len(all_vtfs),
        "vtf_formats_lossless": dict(vtf_formats),
        "shader_counts": dict(shader_counts),
        "pbr_count": 0,
        "hidden_nodraw_count": 0,
        "orphan_vtfs": orphans,
        "vmts": vmt_records,
    }
    print(f"  Baseline Audit PASS: {len(all_vmts)} VMTs ({dict(shader_counts)}), {len(all_vtfs)} lossless VTFs ({dict(vtf_formats)}), 0 PBR, 0 orphan, 0 missing.")
    return rep


def main() -> None:
    print("=== [P6] Step 1: Packaging 512-Spec Louis VGUI Assets & 256x256 Baseline addonimage.jpg ===")
    vgui_rep, cover_rep = build_vgui_and_cover()
    print("\n=== [P6] Step 2: Auditing Full 3P + 1P + VGUI Lossless Material Baseline ===")
    mat_rep = audit_material_baseline()
    out = {"vgui": vgui_rep, "addonimage": cover_rep, "material_baseline": mat_rep}
    (cfg.QA_DIR / "material_baseline.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== [P6] ALL PASS ===")


if __name__ == "__main__":
    main()
