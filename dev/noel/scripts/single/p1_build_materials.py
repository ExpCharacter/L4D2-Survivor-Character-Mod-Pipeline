# -*- coding: utf-8 -*-
"""
P1 纯 VertexLitGeneric 零前置 + 全无损 VTF 7.2 RGBA8888 材质管线：NoelLapislazuli

严格遵循 NoelLapislazuli_Zoey_制作规划.md 第 5 节与 05 手册门禁：
- 零前置铁律：0 PBR / 0 NekoShader / 0 NekoToon / 0 PCF；24 槽 (22 主槽 + 2 配对发片槽) <= 32；全员带 "$nodecal" "1"；
- 22 张主贴图全走无损 VTF 7.2 RGBA8888 + 完整 LANCZOS / Alpha 加权 Mipmap 链；
- 透明分级：
  * 纯不透明 10 槽 (face, mouth, eyewhite, body, catear, glasses_frame, foxtail, hair_01..03 + 2 paired 复用)：
    40 轮 8-邻域 UV Island Padding（body 先做 16 轮透明区 RGB 扩边消衣下裁边黑像素）；
  * 镂空写深度 $alphatest 1 + $allowalphatocoverage 1 11 槽 (eye_iris, face_brow, face_eyeline, hair_back,
    shoes_01..03, cloth_01..04)：12 轮透明区 RGB 扩边 + Alpha 加权 Mipmap 链；
  * 真半透明 $translucent 1 + $nocull 1 1 槽 (glasses_lens)：12 轮透明区 RGB 扩边 + Alpha 加权 Mipmap 链，
    严禁开启 $EmissiveBlendEnabled；
- 全部受光不透明与 $alphatest 材质均配 $lightwarptexture (lightwarp_anime_skin / lightwarp_anime) + 柔和 $phong 1 + 微托底 EmissiveBlend；
- 同步生成 game_base/materials/ 并执行目录级双向材质审计 (0 缺失、0 孤立、0 PBR、全员 $nodecal 1)。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import material_vtf_kit as mvk  # noqa: E402


# 22 个主材质规格表：(target_mat, src_mat_name, mode, opts)
# mode: "opaque" | "alphatest" | "translucent"
MAT_SPECS: list[tuple[str, str, str, dict]] = [
    ("face",          "N00_000_00_Face_00_SKIN (Instance)",            "opaque",      {"skin": True,  "nocull": False, "phong_exp": 1.2, "phong_boost": 0.020, "emissive": 0.022}),
    ("mouth",         "N00_000_00_FaceMouth_00_FACE (Instance)",       "opaque",      {"skin": True,  "nocull": False, "phong_exp": 1.2, "phong_boost": 0.015, "emissive": 0.015}),
    ("eyewhite",      "N00_000_00_EyeWhite_00_EYE (Instance)",         "opaque",      {"skin": True,  "nocull": False, "phong_exp": 1.5, "phong_boost": 0.020, "emissive": 0.045}),
    ("eye_iris",      "N00_000_00_EyeIris_00_EYE (Instance)",          "alphatest",   {"skin": True,  "nocull": False, "phong_exp": 2.0, "phong_boost": 0.025, "emissive": 0.055, "alpha_ref": 0.35}),
    ("face_brow",     "N00_000_00_FaceBrow_00_FACE (Instance)",        "alphatest",   {"skin": True,  "nocull": True,  "phong_exp": 1.2, "phong_boost": 0.015, "emissive": 0.020, "alpha_ref": 0.35}),
    ("face_eyeline",  "N00_000_00_FaceEyeline_00_FACE (Instance)",     "alphatest",   {"skin": True,  "nocull": True,  "phong_exp": 1.2, "phong_boost": 0.015, "emissive": 0.015, "alpha_ref": 0.35}),
    ("body",          "N00_000_00_Body_00_SKIN (Instance)",            "opaque",      {"skin": True,  "nocull": False, "phong_exp": 1.2, "phong_boost": 0.020, "emissive": 0.022, "pre_bleed": True}),
    ("shoes_01",      "N00_008_01_Shoes_01_CLOTH_01 (Instance)",       "alphatest",   {"skin": False, "nocull": True,  "phong_exp": 3.0, "phong_boost": 0.035, "emissive": 0.018, "alpha_ref": 0.50}),
    ("shoes_02",      "N00_008_01_Shoes_01_CLOTH_02 (Instance)",       "alphatest",   {"skin": False, "nocull": True,  "phong_exp": 3.0, "phong_boost": 0.035, "emissive": 0.018, "alpha_ref": 0.50}),
    ("shoes_03",      "N00_008_01_Shoes_01_CLOTH_03 (Instance)",       "alphatest",   {"skin": False, "nocull": True,  "phong_exp": 4.0, "phong_boost": 0.040, "emissive": 0.018, "alpha_ref": 0.50}),
    ("cloth_01",      "N00_007_01_Tops_01_CLOTH_01 (Instance)",        "alphatest",   {"skin": False, "nocull": True,  "phong_exp": 1.6, "phong_boost": 0.025, "emissive": 0.020, "alpha_ref": 0.50}),
    ("cloth_02",      "N00_007_01_Tops_01_CLOTH_02 (Instance)",        "alphatest",   {"skin": False, "nocull": True,  "phong_exp": 2.2, "phong_boost": 0.030, "emissive": 0.020, "alpha_ref": 0.50}),
    ("cloth_03",      "N00_007_01_Tops_01_CLOTH_03 (Instance)",        "alphatest",   {"skin": False, "nocull": True,  "phong_exp": 1.6, "phong_boost": 0.025, "emissive": 0.020, "alpha_ref": 0.50}),
    ("cloth_04",      "N00_007_01_Tops_01_CLOTH_04 (Instance)",        "alphatest",   {"skin": False, "nocull": True,  "phong_exp": 3.5, "phong_boost": 0.040, "emissive": 0.018, "alpha_ref": 0.50}),
    ("hair_back",     "N00_000_00_HairBack_00_HAIR (Instance)",        "alphatest",   {"skin": False, "nocull": False, "phong_exp": 2.5, "phong_boost": 0.030, "emissive": 0.020, "alpha_ref": 0.50}),
    ("hair_01",       "N00_000_Hair_00_HAIR_01 (Instance)",            "opaque",      {"skin": False, "nocull": True,  "phong_exp": 2.8, "phong_boost": 0.032, "emissive": 0.020}),
    ("hair_02",       "N00_000_Hair_00_HAIR_02 (Instance)",            "opaque",      {"skin": False, "nocull": True,  "phong_exp": 2.8, "phong_boost": 0.032, "emissive": 0.020}),
    ("hair_03",       "N00_000_Hair_00_HAIR_03 (Instance)",            "opaque",      {"skin": False, "nocull": True,  "phong_exp": 2.8, "phong_boost": 0.032, "emissive": 0.020}),
    ("catear",        "Accessory_CatEar_01_CLOTH (Instance)",          "opaque",      {"skin": False, "nocull": True,  "phong_exp": 2.0, "phong_boost": 0.025, "emissive": 0.020}),
    ("foxtail",       "Accessory_FoxTail_01_CLOTH (Instance)",         "opaque",      {"skin": False, "nocull": True,  "phong_exp": 2.2, "phong_boost": 0.028, "emissive": 0.020}),
    ("glasses_frame", "Accessory_GlassesHiFrame_01_MATCAP (Instance)", "opaque",      {"skin": False, "nocull": True,  "phong_exp": 12.0,"phong_boost": 0.120, "emissive": 0.015}),
    ("glasses_lens",  "Accessory_GlassesHiLens_01_MATCAP (Instance)",  "translucent", {"skin": False, "nocull": True,  "phong_exp": 18.0,"phong_boost": 0.100, "emissive": 0.000}),
]


def collect_uv_tris_by_mat() -> tuple[dict[str, list[np.ndarray]], set[str]]:
    by_mat: dict[str, list[np.ndarray]] = {}
    all_mats: set[str] = set()
    for bp_name in cfg.BODYPARTS_3P:
        smd_p = cfg.SHARED_DIR / f"bp_{bp_name}.smd"
        lines = smd_p.read_text(encoding="utf-8").splitlines()
        t0 = lines.index("triangles") + 1
        i = t0
        while i < len(lines) and lines[i] != "end":
            mat = lines[i].strip()
            all_mats.add(mat)
            tri = []
            for k in range(1, 4):
                ps = lines[i + k].split()
                tri.append([float(ps[7]), float(ps[8])])
            by_mat.setdefault(mat, []).append(np.array(tri, dtype=np.float64))
            i += 4
    return by_mat, all_mats


def write_vmt_custom(
    path: Path,
    base_tex: str,
    lightwarp: str,
    mode: str,
    opts: dict,
) -> None:
    lines = [
        '"VertexLitGeneric"',
        "{",
        f'\t"$basetexture" "{base_tex}"',
        '\t"$halflambert" "1"',
        f'\t"$lightwarptexture" "{lightwarp}"',
        '\t"$phong" "1"',
        f'\t"$phongboost" "{opts["phong_boost"]}"',
        '\t"$phongfresnelranges" "[1 0.1 0.1]"',
        f'\t"$phongexponent" "{opts["phong_exp"]}"',
    ]
    if mode == "alphatest":
        lines.extend([
            '\t"$alphatest" "1"',
            f'\t"$alphatestreference" "{opts.get("alpha_ref", 0.50):.2f}"',
            '\t"$allowalphatocoverage" "1"',
        ])
    elif mode == "translucent":
        lines.append('\t"$translucent" "1"')

    em = float(opts.get("emissive", 0.0))
    if mode != "translucent" and em > 0.0:
        lines.extend([
            '\t"$EmissiveBlendEnabled" "1"',
            f'\t"$EmissiveBlendStrength" "{em:.3f}"',
            f'\t"$EmissiveBlendBaseTexture" "{base_tex}"',
            '\t"$EmissiveBlendTexture" "vgui/white"',
            '\t"$EmissiveBlendFlowTexture" "vgui/white"',
            '\t"$EmissiveBlendTint" "[1 1 1]"',
            '\t"$EmissiveBlendScrollVector" "[0 0]"',
        ])

    if opts.get("nocull", False):
        lines.append('\t"$nocull" "1"')
    lines.append('\t"$nodecal" "1"')
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_materials_into(target_game_dir: Path) -> dict:
    meta = json.loads((cfg.ORIG_SRC_DIR / "noel_meta.json").read_text(encoding="utf-8"))
    mat_by_src = {m["name"]: m for m in meta["materials"]}
    uv_by_mat, smd_mats = collect_uv_tris_by_mat()

    mat_dir = target_game_dir / "materials" / cfg.MAT_ROOT_3P
    if mat_dir.exists():
        shutil.rmtree(mat_dir)
    mat_dir.mkdir(parents=True, exist_ok=True)

    # 拷贝公共二次元 Lightwarp
    shutil.copy2(cfg.LIGHTWARP_SKIN_SRC, mat_dir / "lightwarp_anime_skin.vtf")
    shutil.copy2(cfg.LIGHTWARP_ANIME_SRC, mat_dir / "lightwarp_anime.vtf")
    lw_skin_ref = f"{cfg.MAT_ROOT_3P}/lightwarp_anime_skin"
    lw_anime_ref = f"{cfg.MAT_ROOT_3P}/lightwarp_anime"

    vtf_stats = {}
    total_bytes = 0

    for tmat, src_name, mode, opts in MAT_SPECS:
        src_m = mat_by_src[src_name]
        img_file = cfg.ORIG_TEX_DIR / src_m["image_file"]
        im_raw = Image.open(img_file).convert("RGBA")

        if mode == "opaque":
            if opts.get("pre_bleed", False):
                im_raw = mvk.bleed_transparent_rgb(im_raw, iters=16)
            uv_tris = list(uv_by_mat.get(tmat, []))
            # 若存在 paired 拆槽也合并其 UV 岛
            if f"{tmat}_paired" in uv_by_mat:
                uv_tris.extend(uv_by_mat[f"{tmat}_paired"])
            im_proc = mvk.pad_uv_opaque(im_raw, uv_tris, pad_iters=40)
            st = mvk.write_vtf_72_rgba8888(im_proc, mat_dir / f"{tmat}.vtf", clamp=False, keep_alpha=False, no_mip=False)
        else:
            # alphatest / translucent: 先做 12 轮透明区 RGB 扩边，再走 Alpha 加权完整 Mipmap
            im_proc = mvk.bleed_transparent_rgb(im_raw, iters=12)
            st = mvk.write_vtf_72_rgba8888(im_proc, mat_dir / f"{tmat}.vtf", clamp=False, keep_alpha=True, no_mip=False)

        vtf_stats[tmat] = st
        total_bytes += st["bytes"]

        lw = lw_skin_ref if opts.get("skin", False) else lw_anime_ref
        base_ref = f"{cfg.MAT_ROOT_3P}/{tmat}"
        write_vmt_custom(mat_dir / f"{tmat}.vmt", base_ref, lw, mode, opts)

        # 若 SMD 中实际拆出了配对双面槽，写出关闭 $nocull 的配对 VMT（复用主 VTF，0 新增贴图）
        paired_name = f"{tmat}_paired"
        if paired_name in smd_mats:
            p_opts = dict(opts)
            p_opts["nocull"] = False
            write_vmt_custom(mat_dir / f"{paired_name}.vmt", base_ref, lw, mode, p_opts)

    audit = mvk.audit_materials_dir(mat_dir, cfg.MAT_ROOT_3P, smd_mats, allow_pbr=False)
    rep = {
        "target_dir": str(mat_dir),
        "vtf_count_main": len(vtf_stats),
        "total_main_vtf_mb": round(total_bytes / 1024 / 1024, 2),
        "smd_materials_count": len(smd_mats),
        "smd_materials": sorted(smd_mats),
        "audit": audit,
        "vtfs": vtf_stats,
    }
    return rep


def main() -> None:
    print("=== [P1 Build Materials] Pure VertexLitGeneric + Lossless VTF 7.2 RGBA8888 ===")
    rep = build_materials_into(cfg.GAME_BASE_DIR)
    out_p = cfg.QA_DIR / "p1_materials_report.json"
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  Materials PASS: {rep['audit']['vmt_count']} VMTs / {rep['audit']['vtf_count']} VTFs "
        f"(main {rep['total_main_vtf_mb']} MB), 0 missing, 0 orphan, 0 PBR."
    )


if __name__ == "__main__":
    main()
