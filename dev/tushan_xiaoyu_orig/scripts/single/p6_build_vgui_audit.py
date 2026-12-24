# -*- coding: utf-8 -*-
"""
P6 512 规格 VGUI 后处理、256x256 Baseline RGB addonimage.jpg、addoninfo.txt 与全量材质双向可达审计：
1. 合成 512x512 s_panel_teenangst / select_zoey (VTF 7.2 RGBA8888, 0x000C) 与
   512x256 透明扩边 (12 轮) s_panel_teenangst_incap (VTF 7.2 RGBA8888, 0x200C) 及标准 UnlitGeneric VMT；
2. 生成 256x256 Baseline RGB addonimage.jpg (progressive=False, SOF0=True, SOF2=False) 与 UTF-8 无 BOM addoninfo.txt；
3. 调用公共库 verify_8in1.verify_addon_metadata / verify_vgui_entries / verify_materials_reachable
   及编译态 3P/_light/1P MDL 逐 VMT 校验，硬断言 0 缺失、0 孤立、0 缺 $nodecal 1、0 PBR、1p_vtf_count == 0；
4. 输出 qa/single/p6_vgui_sheet.png（供 read_file 亲眼核验）与 qa/single/p6_audit.json。
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_materials as bmat

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import verify_8in1 as v8  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def make_radial_gradient(w: int, h: int, c_inner: tuple[int, int, int], c_outer: tuple[int, int, int]) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w - 1) - 0.5) * 2.0
    ny = (yy / max(1, h - 1) - 0.42) * 2.0
    r = np.clip(np.hypot(nx, ny) / 1.35, 0.0, 1.0)
    t = r * r * (3.0 - 2.0 * r)
    ci = np.array(c_inner, dtype=np.float32)[None, None, :]
    co = np.array(c_outer, dtype=np.float32)[None, None, :]
    rgb = np.clip(np.round(ci * (1.0 - t[:, :, None]) + co * t[:, :, None]), 0, 255).astype(np.uint8)
    alpha = np.full((h, w, 1), 255, dtype=np.uint8)
    return Image.fromarray(np.concatenate([rgb, alpha], axis=2), mode="RGBA")


def build_addoninfo_text() -> str:
    return "\n".join([
        '"AddonInfo"',
        "{",
        "\taddonSteamAppID\t\t550",
        f'\taddontitle\t\t"{cfg.ADDON_TITLE}"',
        f'\taddonversion\t\t"{cfg.RELEASE_VERSION}"',
        f'\taddontagline\t\t"{cfg.ADDON_TAGLINE}"',
        f'\taddonauthor\t\t"{cfg.ADDON_AUTHOR}"',
        "\taddonContent_Survivor\t1",
        '\taddonDescription\t"【仅限本地个人自用，严禁公开发布与二次配布】《蓝色星原：旅谣》原皮·涂山小玉（Credits: 蓝色星原：旅谣/白泽）替换佐伊 (Zoey 3P 949序列方案A2 + _light 11序列 + 方案1P-A Z-up 59骨手模 + 512规格VGUI)。128骨满配（64核心官骨 + 2足部IK + 5护裙VRD + 57物理骨含R3双层乳摇与前后双飘带[8+4]）、41->16槽无损VTF 7.2暖蜜桃色调零前置纯VertexLitGeneric材质。"',
        "}",
    ]) + "\n"


def build_vgui_and_metadata() -> tuple[dict, dict]:
    raw_dir = cfg.QA_SINGLE_DIR / "vgui_raw"
    vgui_dir = cfg.GAME_REMAKE_DIR / "materials" / "vgui"
    vgui_dir.mkdir(parents=True, exist_ok=True)
    png_backup = cfg.QA_SINGLE_DIR / "vgui_png"
    png_backup.mkdir(parents=True, exist_ok=True)

    # 樱花粉金和风渐变背景，衬托原皮涂山小玉白粉狐耳与暖蜜桃妆容
    fg_hud = Image.open(raw_dir / "s_panel_teenangst_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    bg_hud = make_radial_gradient(512, 512, (255, 238, 243), (112, 46, 74))
    im_hud = Image.alpha_composite(bg_hud, fg_hud).convert("RGBA")

    fg_lob = Image.open(raw_dir / "select_zoey_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    bg_lob = make_radial_gradient(512, 512, (255, 242, 235), (96, 42, 72))
    im_lob = Image.alpha_composite(bg_lob, fg_lob).convert("RGBA")

    im_inc_raw = Image.open(raw_dir / "s_panel_teenangst_incap.png").convert("RGBA").resize((512, 256), Image.Resampling.LANCZOS)
    assert im_inc_raw.getchannel("A").getextrema()[0] < 10, "Incap VGUI must have transparent background!"
    im_inc = bmat.bleed_transparent_rgb(im_inc_raw, iters=12)

    im_hud.save(png_backup / "HUD头像_512.png")
    im_lob.save(png_backup / "大厅头像_512.png")
    im_inc_raw.save(png_backup / "倒地立绘_512x256.png")

    specs = [
        (cfg.ZOEY_VGUI_NAMES["panel"], im_hud, (512, 512), False),
        (cfg.ZOEY_VGUI_NAMES["lobby"], im_lob, (512, 512), False),
        (cfg.ZOEY_VGUI_NAMES["incap"], im_inc, (512, 256), True),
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
        print(f"  VGUI [{stem:24s}]: {w}x{h} VTF 7.2 RGBA8888 flags=0x{flags:04x}")

    # 256x256 Baseline RGB addonimage.jpg (progressive=False)
    cover_p = cfg.GAME_REMAKE_DIR / "addonimage.jpg"
    im_cov = im_lob.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    im_cov.save(cover_p, format="JPEG", quality=93, progressive=False, optimize=False, subsampling=0)
    jpg_info = v8.inspect_jpeg_sof(cover_p.read_bytes())
    assert jpg_info["is_baseline_rgb_256"], f"Invalid addonimage.jpg: {jpg_info}"
    print(f"  Cover [addonimage.jpg]: {jpg_info}")

    # UTF-8 无 BOM addoninfo.txt
    ai_p = cfg.GAME_REMAKE_DIR / "addoninfo.txt"
    ai_bytes = build_addoninfo_text().encode("utf-8")
    assert not ai_bytes.startswith(b"\xef\xbb\xbf")
    ai_p.write_bytes(ai_bytes)

    # 合成 P6 VGUI + 封面总览审图 qa/single/p6_vgui_sheet.png
    canvas = Image.new("RGB", (512 * 3, 512 + 36), (22, 24, 34))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(im_hud.convert("RGB"), (0, 36))
    canvas.paste(im_lob.convert("RGB"), (512, 36))

    chk = Image.new("RGBA", (512, 256), (48, 52, 66, 255))
    cd = ImageDraw.Draw(chk)
    for y in range(0, 256, 16):
        for x in range(0, 512, 16):
            if ((x // 16) + (y // 16)) % 2 == 0:
                cd.rectangle([x, y, x + 15, y + 15], fill=(74, 78, 96, 255))
    inc_vis = Image.alpha_composite(chk, im_inc_raw).convert("RGB")
    canvas.paste(inc_vis, (1024, 36))
    canvas.paste(im_cov, (1024 + 128, 36 + 256))

    for x0, txt in [
        (0, "1. s_panel_teenangst (512x512 HUD, 0x000C)"),
        (512, "2. select_zoey (512x512 Lobby, 0x000C)"),
        (1024, "3. Incap (512x256 Alpha 0x200C) + addonimage.jpg (256x256 SOF0)"),
    ]:
        draw.rectangle([x0, 0, x0 + 512, 36], fill=(16, 18, 28))
        draw.text((x0 + 12, 10), txt, fill=(255, 232, 240))

    sheet_p = cfg.QA_SINGLE_DIR / "p6_vgui_sheet.png"
    canvas.save(sheet_p)
    print(f"  Saved VGUI preview sheet -> {sheet_p}")
    return vgui_rep, jpg_info


def audit_materials_and_vgui() -> dict:
    # 构造 game_remake 虚拟载荷，直接复用公共库 verify_8in1 原子门禁
    payloads: dict[str, bytes] = {}
    for p in cfg.GAME_REMAKE_DIR.rglob("*"):
        if p.is_file():
            rel = p.relative_to(cfg.GAME_REMAKE_DIR).as_posix().lower()
            payloads[rel] = p.read_bytes()

    meta_chk = v8.verify_addon_metadata(payloads)
    vgui_chk = v8.verify_vgui_entries(payloads, ["zoey"], expect_square_size=512)
    mat_3p_chk = v8.verify_materials_reachable(
        payloads, f"materials/{cfg.MAT_ROOT_3P}", require_nodecal_3p=True, allow_pbr=False
    )
    mat_1p_chk = v8.verify_materials_reachable(
        payloads, f"materials/{cfg.MAT_ROOT_1P}", require_nodecal_3p=False, allow_pbr=False
    )
    assert mat_1p_chk["vtfs"] == 0, f"1P directory must have 0 VTFs, got {mat_1p_chk['vtfs']}"

    # 校验编译态 3P / _light / 1P MDL 全部引用的 VMT 均存在
    mat_root = cfg.GAME_REMAKE_DIR / "materials"
    mdl_checks = {}
    for tag, rel_mdl in (
        ("3p", cfg.ZOEY_3P_MDL_REL),
        ("3p_light", cfg.ZOEY_LIGHT_MDL_REL),
        ("1p", cfg.ZOEY_1P_MDL_REL),
    ):
        mdl = MdlV49(ByteIO((cfg.GAME_REMAKE_DIR / rel_mdl).read_bytes()))
        mdl.read()
        assert len(mdl.materials_paths) == 1, f"{tag} must have single $cdmaterials, got {mdl.materials_paths}"
        cd = mdl.materials_paths[0].replace("\\", "/").strip("/")
        names = []
        for t in mdl.materials:
            vp = mat_root / cd / f"{t.name}.vmt"
            assert vp.is_file(), f"{tag} missing VMT: {vp}"
            names.append(t.name)
        mdl_checks[tag] = {"cdmaterials": cd, "materials": names, "count": len(names)}

    print(
        f"  [P6 Audit PASS] 3P={mat_3p_chk}, 1P={mat_1p_chk} (1p_vtf=0), "
        f"VGUI={vgui_chk}, Cover=SOF0(256x256)"
    )
    return {
        "addon_metadata": meta_chk,
        "vgui_verify": vgui_chk,
        "materials_3p": mat_3p_chk,
        "materials_1p": mat_1p_chk,
        "mdl_vmt_links": mdl_checks,
    }


def main() -> None:
    print("=== [P6 VGUI, Cover & Material Reachability Audit] ===")
    vgui_rep, cover_rep = build_vgui_and_metadata()
    audit_rep = audit_materials_and_vgui()
    out = {"vgui": vgui_rep, "cover": cover_rep, "audit": audit_rep}
    out_p = cfg.QA_SINGLE_DIR / "p6_audit.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P6] ALL PASS -> {out_p} ===")


if __name__ == "__main__":
    main()
