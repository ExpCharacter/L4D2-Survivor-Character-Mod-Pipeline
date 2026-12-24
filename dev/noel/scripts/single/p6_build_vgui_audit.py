# -*- coding: utf-8 -*-
"""
P6 宿主机 VGUI 合成、256x256 Baseline RGB 封面与纯 VertexLitGeneric 全包双向材质总审
（NoelLapislazuli — 直连公共库 dev/shared/lib/material_vtf_kit.py）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import material_vtf_kit as mvk  # noqa: E402


def build_vgui_and_cover() -> tuple[dict, dict]:
    raw_dir = cfg.QA_DIR / "vgui_raw"
    # 青金石（Lapis Lazuli）柔亮浅蓝白 -> 深邃星空蓝径向渐变底板，契合 Noel 星空蓝瞳与蓝白长袍
    vgui_rep, cover_rep = mvk.build_vgui_set_and_cover(
        raw_hud_png=raw_dir / "s_panel_teenangst_fg.png",
        raw_lobby_png=raw_dir / "select_zoey_fg.png",
        raw_incap_png=raw_dir / "s_panel_teenangst_incap.png",
        vgui_dir=cfg.GAME_REMAKE_DIR / "materials" / "vgui",
        cover_path=cfg.GAME_REMAKE_DIR / "addonimage.jpg",
        vgui_names=cfg.ZOEY_VGUI_NAMES,
        cover_grad_inner=(236, 244, 255),
        cover_grad_outer=(34, 54, 96),
        bleed_iters=12,
        png_backup_dir=cfg.QA_DIR / "vgui_png",
        preview_path=cfg.QA_DIR / "p6_vgui_preview.png",
        preview_titles=(
            "1. s_panel_teenangst (512x512 透明大头)",
            "2. select_zoey (512x512 透明大厅肖像)",
            "3. Incap (512x256 实机倒地背影) + 封面 (256x256)",
        ),
    )
    for stem, info in vgui_rep.items():
        w, h = info["size"]
        print(f"  VGUI [{stem:24s}]: {w}x{h} VTF 7.2 RGBA8888 flags={info['flags_hex']} mips={info['mips']}")
    print(f"  Cover [addonimage.jpg]: {cover_rep}")
    return vgui_rep, cover_rep


def audit_material_baseline(game_dir: Path) -> dict:
    rep = mvk.audit_game_materials_baseline(
        game_dir=game_dir,
        mdl_rels={"3p": cfg.ZOEY_3P_MDL_REL, "3p_light": cfg.ZOEY_LIGHT_MDL_REL, "1p": cfg.ZOEY_1P_MDL_REL},
        mat_root_3p=cfg.MAT_ROOT_3P,
        mat_root_1p=cfg.MAT_ROOT_1P,
        allowed_1p_vtfs=(),  # Noel 1P 零新增 VTF，100% 复用 3P 无损 VTF！
        allow_pbr=cfg.HYBRID_PBR,
        require_lossless_72=cfg.VTF_LOSSLESS,
    )
    print(
        f"  [Material Audit PASS] VMTs={rep['vmt_total']} (3P={rep['vmt_3p']}, 1P={rep['vmt_1p']}, VGUI={rep['vmt_vgui']}, "
        f"shaders={rep['shader_dist']}), VTFs={rep['vtf_total']} ({rep['vtf_total_mb']} MB), "
        f"1P_atlas={rep['vtf_1p_exclusive_atlas']}, orphans=0, PBR={rep['pbr_count']}"
    )
    return rep


def main() -> None:
    print("=== [P6 VGUI & Pure VertexLitGeneric Material Audit — NoelLapislazuli] ===")
    vgui_rep, cover_rep = build_vgui_and_cover()
    mat_rep = audit_material_baseline(cfg.GAME_REMAKE_DIR)
    out = {"vgui": vgui_rep, "cover": cover_rep, "materials": mat_rep}
    (cfg.QA_DIR / "p6_vgui_mat_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P6] ALL PASS -> {cfg.QA_DIR / 'p6_vgui_mat_audit.json'} ===")


if __name__ == "__main__":
    main()
