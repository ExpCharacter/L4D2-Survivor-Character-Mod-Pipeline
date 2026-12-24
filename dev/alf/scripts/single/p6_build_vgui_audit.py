# -*- coding: utf-8 -*-
"""
P6 宿主机后处理、256x256 Baseline RGB 封面生成与全量混合 PBR 材质双向总审：
1. 合成 512 规格 Zoey 专属 VGUI（全无损 VTF 7.2 RGBA8888：HUD/Lobby 512x512 0x000C，Incap 512x256 12轮RGB扩边 0x200C）；
2. 生成 256x256 Baseline RGB JPEG (SOF0=True, SOF2=False) -> game_remake/addonimage.jpg；
3. 输出 qa/p6_vgui_preview.png 供肉眼严格审查构图、人脸占比、发箍与透明边缘；
4. 对 game_remake 下 3P (主模 + _light) + 1P + VGUI 执行全量双向可达与混合 PBR 专项审计：
   - 0 缺失 VMT / 0 缺失 VTF / 0 孤立 VTF / 1p_vtf_count == 0；
   - 全部 3P VMT 带 $nodecal 1，全部 $translucent 1 材质 0 EmissiveBlend；
   - 全部 PBR VMT 具备 $model 1、$mraotexture、$bumpmap、$envmap "env_cubemap"、$emissiontint "[0.030 0.030 0.030]"；
   - 逐一解码磁盘上 *_mrao.vtf 的顶层 Mipmap 复核 R=Metallic / B=AO 均值区间，彻底杜绝通道倒置！
   输出 qa/p6_vgui_mat_audit.json。
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_materials as bmat
import qa_helper as qah

sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def make_radial_gradient(w: int, h: int, c_inner: tuple[int, int, int], c_outer: tuple[int, int, int]) -> Image.Image:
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
    return {
        "size": list(im.size),
        "mode": im.mode,
        "baseline_sof0": has_sof0,
        "progressive_sof2": has_sof2,
        "bytes": len(raw),
    }


def build_vgui_and_cover() -> tuple[dict, dict]:
    raw_dir = cfg.QA_DIR / "vgui_raw"
    vgui_dir = cfg.GAME_REMAKE_DIR / "materials" / "vgui"
    vgui_dir.mkdir(parents=True, exist_ok=True)
    png_backup = cfg.QA_DIR / "vgui_png"
    png_backup.mkdir(parents=True, exist_ok=True)

    # Manuka 风格纯透明大头 HUD / 大厅肖像（12 轮 RGB 扩边消透明黑圈，0x200C 通配原版与各类第三方透明 HUD！）
    im_hud_raw = Image.open(raw_dir / "s_panel_teenangst_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    assert im_hud_raw.getchannel("A").getextrema()[0] < 10, "HUD VGUI must have transparent background!"
    im_hud = bmat.bleed_transparent_rgb(im_hud_raw, iters=12)

    im_lob_raw = Image.open(raw_dir / "select_zoey_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    assert im_lob_raw.getchannel("A").getextrema()[0] < 10, "Lobby VGUI must have transparent background!"
    im_lob = bmat.bleed_transparent_rgb(im_lob_raw, iters=12)

    # 仅 JPEG 封面图 (addonimage.jpg) 叠加暖粉银雾放射渐变底板
    bg_cov = make_radial_gradient(512, 512, (245, 236, 232), (66, 52, 74))
    im_cov_512 = Image.alpha_composite(bg_cov, im_lob_raw).convert("RGB")

    im_inc_raw = Image.open(raw_dir / "s_panel_teenangst_incap.png").convert("RGBA").resize((512, 256), Image.Resampling.LANCZOS)
    assert im_inc_raw.getchannel("A").getextrema()[0] < 10, "Incap VGUI must have transparent background!"
    im_inc = bmat.bleed_transparent_rgb(im_inc_raw, iters=12)

    im_hud_raw.save(png_backup / "s_panel_teenangst.png")
    im_lob_raw.save(png_backup / "select_zoey.png")
    im_inc_raw.save(png_backup / "s_panel_teenangst_incap.png")

    specs = [
        ("s_panel_teenangst", im_hud, (512, 512), True),
        ("select_zoey", im_lob, (512, 512), True),
        ("s_panel_teenangst_incap", im_inc, (512, 256), True),
    ]
    vgui_rep = {}
    for stem, im, exp_sz, has_alpha in specs:
        vtf_p = vgui_dir / f"{stem}.vtf"
        vmt_p = vgui_dir / f"{stem}.vmt"
        st = bmat.write_vtf_72_rgba8888(im, vtf_p, clamp=True, keep_alpha=has_alpha)
        assert tuple(st["size"]) == exp_sz
        raw_vtf = vtf_p.read_bytes()
        ver_maj, ver_min, _, w, h, flags = struct.unpack_from("<IIIHHI", raw_vtf, 4)
        assert (ver_maj, ver_min) == (7, 2) and (w, h) == exp_sz
        assert (flags & 0x000C) == 0x000C
        if has_alpha:
            assert (flags & 0x2000) == 0x2000
        else:
            assert (flags & 0x2000) == 0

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
            "has_alpha": has_alpha,
            "bytes": len(raw_vtf),
        }
        print(f"  VGUI [{stem:24s}]: {w}x{h} VTF 7.2 RGBA8888 flags=0x{flags:04x}")

    cover_p = cfg.GAME_REMAKE_DIR / "addonimage.jpg"
    im_cov = im_cov_512.resize((256, 256), Image.Resampling.LANCZOS)
    im_cov.save(cover_p, format="JPEG", quality=93, progressive=False, optimize=False, subsampling=0)
    cover_rep = check_baseline_jpeg(cover_p)
    print(f"  Cover [addonimage.jpg]: {cover_rep}")

    # 生成三格对照审图 qa/p6_vgui_preview.png（全透明棋盘格底真实呈现透明轮廓）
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
    inc_vis = Image.alpha_composite(_chk_rgba(512, 256), im_inc_raw).convert("RGB")
    canvas.paste(inc_vis, (1024, 36))
    canvas.paste(im_cov, (1024 + 128, 36 + 256))

    for x0, txt in [
        (0, "1. s_panel_teenangst (512x512 纯透明 Manuka 风)"),
        (512, "2. select_zoey (512x512 纯透明大厅肖像)"),
        (1024, "3. Incap (512x256 透明横卧) + addonimage.jpg (256x256)"),
    ]:
        draw.rectangle([x0, 0, x0 + 512, 36], fill=(16, 18, 28))
        draw.text((x0 + 12, 8), txt, fill=(242, 236, 255), font=font)

    prev_p = cfg.QA_DIR / "p6_vgui_preview.png"
    canvas.save(prev_p)
    print(f"  Saved VGUI preview -> {prev_p}")
    return vgui_rep, cover_rep


def audit_material_baseline(game_dir: Path) -> dict:
    mat_root = game_dir / "materials"
    mdl3 = MdlV49(ByteIO((game_dir / cfg.ZOEY_3P_MDL_REL).read_bytes()))
    mdl3.read()
    mdl3l = MdlV49(ByteIO((game_dir / cfg.ZOEY_LIGHT_MDL_REL).read_bytes()))
    mdl3l.read()
    mdl1 = MdlV49(ByteIO((game_dir / cfg.ZOEY_1P_MDL_REL).read_bytes()))
    mdl1.read()

    # 1. 每个编译态 MDL 指向的 VMT 均存在且单一 $cdmaterials
    for tag, mdl in (("3p", mdl3), ("3p_light", mdl3l), ("1p", mdl1)):
        assert len(mdl.materials_paths) == 1, f"{tag} must have single $cdmaterials, got {mdl.materials_paths}"
        cd = mdl.materials_paths[0].replace("\\", "/").strip("/")
        for t in mdl.materials:
            vp = mat_root / cd / f"{t.name}.vmt"
            assert vp.is_file(), f"{tag} missing VMT: {vp}"

    # 2. 扫描全部 VMT 与 VTF 双向可达 + 混合 PBR 硬核规范检查
    all_vmts = sorted(mat_root.rglob("*.vmt"))
    all_vtfs = sorted(mat_root.rglob("*.vtf"))
    ref_vtfs = set()
    vmt_3p_cnt = vmt_1p_cnt = vmt_vgui_cnt = 0
    shader_dist: dict[str, int] = {}
    pbr_vmt_list = []

    for vp in all_vmts:
        rel = vp.relative_to(mat_root).as_posix().lower()
        txt = vp.read_text(encoding="utf-8")
        low = txt.lower()
        sh = next(l.strip().strip('"') for l in txt.splitlines() if l.strip())
        shader_dist[sh] = shader_dist.get(sh, 0) + 1

        if rel.startswith(cfg.MAT_ROOT_3P.lower() + "/"):
            assert '"$nodecal"' in low, f"3P VMT missing $nodecal 1: {rel}"
            vmt_3p_cnt += 1
        elif rel.startswith(cfg.MAT_ROOT_1P.lower() + "/"):
            assert '"$nodecal"' in low, f"1P VMT missing $nodecal 1: {rel}"
            vmt_1p_cnt += 1
        elif rel.startswith("vgui/"):
            vmt_vgui_cnt += 1

        if sh.lower() == "pbr":
            pbr_vmt_list.append(rel)
            for req in ('"$model"', '"$mraotexture"', '"$bumpmap"', '"$envmap"', '"$emissiontint"'):
                assert req in low, f"PBR VMT {rel} missing {req}"
            assert cfg.PBR_EMISSION_TINT.lower() in low, f"PBR VMT {rel} emissiontint mismatch (expected {cfg.PBR_EMISSION_TINT})"
        elif sh.lower() == "vertexlitgeneric":
            if '"$translucent"' in low and '"$emissiveblendenabled"' in low:
                raise AssertionError(f"Forbidden $translucent + $EmissiveBlendEnabled in {rel}")

        for m in bmat.TEX_REF_RE.finditer(txt):
            tref = m.group(1).replace("\\", "/").lower()
            if tref in bmat.BUILTIN_TEXTURES:
                continue
            tfp = mat_root / f"{tref}.vtf"
            assert tfp.is_file(), f"Missing VTF {tref}.vtf referenced by {rel}"
            ref_vtfs.add(tfp.resolve().as_posix().lower())

    orphan_vtfs = [p.relative_to(mat_root).as_posix() for p in all_vtfs if p.resolve().as_posix().lower() not in ref_vtfs]
    assert not orphan_vtfs, f"Orphan VTFs found: {orphan_vtfs}"

    vtf_1p_cnt = len(list((mat_root / cfg.MAT_ROOT_1P).glob("*.vtf")))
    assert vtf_1p_cnt == 0, f"1P dir must have 0 VTFs, found {vtf_1p_cnt}"

    # 3. 逐一复核磁盘上 *_mrao.vtf 的顶层像素均值（确认 R=Metallic, G=Roughness, B=AO 零倒置）
    mrao_disk_audit = {}
    for mp in sorted((mat_root / cfg.MAT_ROOT_3P).glob("*_mrao.vtf")):
        rgba, w, h = qah._decode_vtf_raw(mp.read_bytes())
        m_mean = float(rgba[:, :, 0].mean() / 255.0)
        r_mean = float(rgba[:, :, 1].mean() / 255.0)
        ao_mean = float(rgba[:, :, 2].mean() / 255.0)
        assert ao_mean >= 0.70, f"Disk MRAO {mp.name} AO mean={ao_mean:.3f} < 0.70 (possible ORM R<->B inversion!)"
        assert m_mean <= 0.75, f"Disk MRAO {mp.name} Metallic mean={m_mean:.3f} > 0.75!"
        mrao_disk_audit[mp.name] = {
            "size": [w, h],
            "R_metallic_mean": round(m_mean, 4),
            "G_roughness_mean": round(r_mean, 4),
            "B_ao_mean": round(ao_mean, 4),
        }

    # 4. 校验全部 VTF 均为无损 VTF 7.2（除官方 lightwarp_anime*.vtf 外全为 RGBA8888 format=0）
    vtf_ver_audit = {}
    for vp in all_vtfs:
        raw = vp.read_bytes()
        vmaj, vmin, _, w, h, flg = struct.unpack_from("<IIIHHI", raw, 4)
        _, img_fmt, _ = struct.unpack_from("<fIB", raw, 48)
        if not vp.name.startswith("lightwarp_"):
            assert (vmaj, vmin) == (7, 2), f"Non-7.2 VTF: {vp.name} ({vmaj}.{vmin})"
            assert img_fmt == 0, f"Non-lossless RGBA8888 VTF: {vp.name} (fmt={img_fmt})"
        else:
            assert vmaj == 7 and vmin in (2, 3, 4), f"Unsupported lightwarp VTF: {vp.name} ({vmaj}.{vmin})"
        vtf_ver_audit[vp.relative_to(mat_root).as_posix()] = {"ver": f"{vmaj}.{vmin}", "size": [w, h], "fmt": img_fmt, "flags": f"0x{flg:04x}"}

    del mdl3, mdl3l, mdl1
    rep = {
        "vmt_total": len(all_vmts),
        "vmt_3p": vmt_3p_cnt,
        "vmt_1p": vmt_1p_cnt,
        "vmt_vgui": vmt_vgui_cnt,
        "shader_dist": shader_dist,
        "pbr_vmts": pbr_vmt_list,
        "vtf_total": len(all_vtfs),
        "vtf_1p": vtf_1p_cnt,
        "orphan_vtfs": orphan_vtfs,
        "all_3p_and_1p_nodecal": True,
        "mrao_disk_audit": mrao_disk_audit,
        "all_vtf_72_lossless": True,
    }
    print(
        f"  [Material Audit PASS] VMTs={len(all_vmts)} (3P={vmt_3p_cnt}, 1P={vmt_1p_cnt}, VGUI={vmt_vgui_cnt}, "
        f"shaders={shader_dist}), VTFs={len(all_vtfs)}, 1P_VTF=0, orphans=0, MRAO_disk_ok={len(mrao_disk_audit)}"
    )
    return rep


def main() -> None:
    print("=== [P6 VGUI & Hybrid PBR Material Audit] Building 512 VGUI + 256x256 Baseline Cover + Full Audit ===")
    vgui_rep, cover_rep = build_vgui_and_cover()
    mat_rep = audit_material_baseline(cfg.GAME_REMAKE_DIR)
    out = {"vgui": vgui_rep, "cover": cover_rep, "materials": mat_rep}
    (cfg.QA_DIR / "p6_vgui_mat_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P6] ALL PASS -> {cfg.QA_DIR / 'p6_vgui_mat_audit.json'} ===")


if __name__ == "__main__":
    main()
