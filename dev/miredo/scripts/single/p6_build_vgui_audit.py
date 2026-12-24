# -*- coding: utf-8 -*-
"""
P6 512 规格 VGUI（全三张 0x200C + 12 轮 RGB 扩边 + 完整 10 级 Alpha 加权 Mipmap + $nolod 1）
+ 256×256 Baseline RGB addonimage.jpg + 全包级双向材质总审 — 米蕾朵（Miredo）
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

if str(cfg.DEV_SHARED_LIB) not in sys.path:
    sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import material_vtf_kit as mvk  # noqa: E402


def tight_crop_and_fit(src_png: Path, dst_png: Path, target_wh: tuple[int, int], fill_frac: float = 0.90) -> dict:
    """将透明渲染图紧凑裁切（硬断言原图 4 边 0 像素裁切）并居中缩放至目标比例画布。"""
    im = Image.open(src_png).convert("RGBA")
    arr = np.array(im)
    a = arr[:, :, 3]
    ys, xs = np.where(a > 12)
    assert len(xs) > 100, f"Empty alpha render: {src_png}"
    h0, w0 = a.shape
    touches = {
        "left": int(xs.min()) == 0,
        "right": int(xs.max()) >= w0 - 1,
        "top": int(ys.min()) == 0,
        "bottom": int(ys.max()) >= h0 - 1,
    }
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    tw, th = target_wh
    sc = min((tw * fill_frac) / max(1, cw), (th * fill_frac) / max(1, ch))
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas.paste(resized, (ox, oy))
    canvas.save(dst_png)
    return {
        "orig_bbox": [x0, y0, x1, y1],
        "edge_touches": touches,
        "fitted_wh": [nw, nh],
        "fill_w_pct": round(nw / tw * 100, 1),
        "fill_h_pct": round(nh / th * 100, 1),
    }


def main() -> None:
    print("=== [P6 VGUI & Material Audit] 米蕾朵 512 VGUI (10-mip 0x200C) + Baseline RGB 封面 ===")
    raw_dir = cfg.QA_DIR / "p6_vgui_raw"
    render_p6 = cfg.SINGLE_SCRIPTS_DIR / "p6_render_vgui.py"
    res = subprocess.run(
        [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(render_p6)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
    )
    print(res.stdout[-1500:])
    if res.returncode != 0:
        print(res.stderr[-2000:])
        raise RuntimeError(f"P6 Blender VGUI render failed rc={res.returncode}")

    # 倒地立绘严格断言 4 边 0 裁切并居中紧凑拟合至 512×256（占宽 80%~92%、占高 <= 94%）
    fit_incap = tight_crop_and_fit(raw_dir / "raw_incap.png", raw_dir / "fit_incap.png", (512, 256), fill_frac=0.90)
    print(f"  [Incap Fit] {fit_incap}")
    assert not any(fit_incap["edge_touches"].values()), f"Incap render clipped edges: {fit_incap['edge_touches']}"

    vgui_dir = cfg.GAME_REMAKE_DIR / "materials" / "vgui"
    cover_p = cfg.GAME_REMAKE_DIR / "addonimage.jpg"
    png_bk = cfg.QA_DIR / "p6_vgui_pngs"
    preview_p = cfg.QA_DIR / "p6_vgui_preview.png"

    # 封面渐变背景采用柔和薰衣草粉紫 -> 深蓝紫哥特夜色（完美呼应米蕾朵 Original 原色）
    vgui_rep, cover_rep = mvk.build_vgui_set_and_cover(
        raw_hud_png=raw_dir / "raw_hud.png",
        raw_lobby_png=raw_dir / "raw_lobby.png",
        raw_incap_png=raw_dir / "fit_incap.png",
        vgui_dir=vgui_dir,
        cover_path=cover_p,
        vgui_names=cfg.ZOEY_VGUI_NAMES,
        cover_grad_inner=(240, 232, 252),
        cover_grad_outer=(74, 66, 108),
        bleed_iters=12,
        png_backup_dir=png_bk,
        preview_path=preview_p,
        preview_titles=(
            "1. s_panel_teenangst (512x512 透明大头)",
            "2. select_zoey (512x512 透明大厅)",
            "3. s_panel_teenangst_incap (512x256 倒地) + 封面",
        ),
    )
    print(f"  [VGUI] {vgui_rep}")
    print(f"  [COVER] {cover_rep}")

    # 全包级双向材质总审（含 3P + _light + 1P + VGUI）
    mdl_rels = {
        "3p": cfg.ZOEY_3P_MDL_REL,
        "light": cfg.ZOEY_LIGHT_MDL_REL,
        "1p": cfg.ZOEY_1P_MDL_REL,
    }
    mat_audit = mvk.audit_game_materials_baseline(
        cfg.GAME_REMAKE_DIR,
        mdl_rels=mdl_rels,
        mat_root_3p=cfg.MAT_ROOT_3P,
        mat_root_1p=cfg.MAT_ROOT_1P,
        allowed_1p_vtfs=(),
        allow_pbr=False,
        require_lossless_72=True,
    )
    print(f"  [MAT AUDIT] {mat_audit}")

    out_rep = {
        "incap_fit": fit_incap,
        "vgui": vgui_rep,
        "cover": cover_rep,
        "materials_audit": mat_audit,
    }
    (cfg.QA_DIR / "p6_vgui_mat_audit.json").write_text(json.dumps(out_rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Preview saved -> {preview_p}")
    print("=== [P6 VGUI & Material Audit] DONE ===")


if __name__ == "__main__":
    main()
