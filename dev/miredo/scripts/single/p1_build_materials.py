# -*- coding: utf-8 -*-
"""
P1 材质管线：纯 VertexLitGeneric 零前置 + 全无损 2K VTF 7.2 RGBA8888（含完整 Mipmap 链）。

严格对齐规划文档 §5.2：
- 10 个材质槽（远低于 32 上限），全带 $nodecal 1；
- 8 张磁盘 VTF（总净重约 117 MB）：
    face.vtf         (2048², Original/Body.png, 40轮 UV Padding)        -> face.vmt, eye.vmt
    eye_emissive.vtf (1024², Original/Body_Emission.png, 仅 Eye 区域)    -> eye.vmt
    body2.vtf        (2048², Original/Body2.png, 40轮 UV Padding)       -> body2.vmt
    cloth1.vtf       (2048², Original/Cloth1.png, 40轮 UV Padding)      -> cloth1.vmt
    cloth1_trans.vtf (2048², Cloth1 RGB + Cloth1AlphaMask 灰度 Alpha)   -> cloth1_trans.vmt ($translucent 1, 无 EmissiveBlend)
    cloth2.vtf       (2048², Original/Cloth2.png, 40轮 UV Padding)      -> cloth2.vmt, cloth2_trans.vmt ($translucent 1, $alpha 0.89)
    hair.vtf         (2048², Original/Hair.png, 40轮 UV Padding)        -> hair.vmt ($nocull 1), hair_front.vmt ($nocull 1)
    bag.vtf          (1024², Original/bag.png, 40轮 UV Padding)         -> bag.vmt
- 复用 dev/shared/materials/lightwarp_anime_skin.vtf & lightwarp_anime.vtf。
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
import config as cfg  # noqa: E402

if str(cfg.DEV_SHARED_LIB) not in sys.path:
    sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import material_vtf_kit as mvk  # noqa: E402


def load_resized_rgba(path: Path, size: int) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im


def collect_uv_tris_by_mat(meta: dict, tri_mat: np.ndarray, tri_uv: np.ndarray, tri_mesh: np.ndarray) -> dict[str, list[np.ndarray]]:
    mat_names = meta["material_names"]
    mesh_names = [m["name"] for m in meta["meshes"]]
    excl_meshes = set(cfg.EXCLUDED_MESH_NAMES)
    excl_pairs = set(cfg.EXCLUDED_MAT_PAIRS)
    out: dict[str, list[np.ndarray]] = {mn: [] for mn in mat_names}
    for ti in range(len(tri_mat)):
        mesh_nm = mesh_names[int(tri_mesh[ti])]
        mat_nm = mat_names[int(tri_mat[ti])]
        if mesh_nm in excl_meshes or (mesh_nm, mat_nm) in excl_pairs:
            continue
        out[mat_nm].append(tri_uv[ti])
    return out


def main() -> None:
    print("=== [P1] Miredo 材质与全无损 2K VTF 7.2 管线 ===")
    meta = json.loads((cfg.ORIG_SRC_DIR / "meta.json").read_text(encoding="utf-8"))
    d = np.load(cfg.ORIG_SRC_DIR / "data.npz", allow_pickle=True)
    uv_by_mat = collect_uv_tris_by_mat(meta, d["tri_mat"], d["tri_uv"], d["tri_mesh"])

    tex_orig = cfg.ORIG_TEX_DIR / "Original"
    tex_comm = cfg.ORIG_TEX_DIR / "Common"

    mat_dir = cfg.GAME_BASE_DIR / "materials" / cfg.MAT_ROOT_3P
    mat_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧文件确保干净
    for old_f in mat_dir.glob("*"):
        if old_f.is_file():
            old_f.unlink()

    # 拷贝公共 Lightwarp（VTF 7.3）
    shutil.copy2(cfg.LIGHTWARP_SKIN_SRC, mat_dir / "lightwarp_anime_skin.vtf")
    shutil.copy2(cfg.LIGHTWARP_ANIME_SRC, mat_dir / "lightwarp_anime.vtf")

    lw_skin = f"{cfg.MAT_ROOT_3P}/lightwarp_anime_skin"
    lw_anime = f"{cfg.MAT_ROOT_3P}/lightwarp_anime"

    vtf_stats: dict[str, dict] = {}

    def emit_opaque_vtf(stem: str, src_png: Path, size: int, uv_keys: tuple[str, ...]) -> None:
        im = load_resized_rgba(src_png, size)
        tris_uv = []
        for k in uv_keys:
            tris_uv.extend(uv_by_mat.get(k, []))
        im_pad = mvk.pad_uv_opaque(im, tris_uv, pad_iters=40)
        st = mvk.write_vtf_72_rgba8888(im_pad, mat_dir / f"{stem}.vtf", clamp=False, keep_alpha=False, no_mip=False)
        vtf_stats[stem] = st
        print(f"  [VTF] {stem:16s} {st['size'][0]:4d}x{st['size'][1]:<4d} mips={st['mips']:2d} flags={st['flags']} {st['bytes']/1024/1024:6.2f} MB")

    # 1. 不透明主贴图
    emit_opaque_vtf("face", tex_orig / "Body.png", 2048, ("Body", "Eye"))
    emit_opaque_vtf("body2", tex_orig / "Body2.png", 2048, ("Body2",))
    emit_opaque_vtf("cloth1", tex_orig / "Cloth1.png", 2048, ("Cloth",))
    emit_opaque_vtf("cloth2", tex_orig / "Cloth2.png", 2048, ("Cloth2", "Cloth2Transparent"))
    emit_opaque_vtf("hair", tex_orig / "Hair.png", 2048, ("Hair", "HairFront"))
    emit_opaque_vtf("bag", tex_orig / "bag.png", 1024, ("bag",))

    # 2. Eye 自发光贴图（1024²：在线性光空间融合温和发光，防暗房灰瞳且手电不过曝）
    em_raw = np.array(load_resized_rgba(tex_orig / "Body_Emission.png", 1024), dtype=np.float32) / 255.0
    base_1k = np.array(load_resized_rgba(tex_orig / "Body.png", 1024), dtype=np.float32) / 255.0
    # Body_Emission RGB 在瞳孔区为彩色发光，其余黑底；线性空间合成温和瞳光，黑底微抬 0.025 保暗房有神
    em_lin = mvk.srgb_to_linear(em_raw[:, :, :3]) * em_raw[:, :, 3:4]
    em_mask = np.clip(em_lin.max(axis=2, keepdims=True), 0.0, 1.0)
    # 眼部微发光图直接用作 EmissiveBlendBaseTexture，EmissiveBlendTexture 用 white
    # 虹膜/高光按源 Body_Emission 柔光提亮，非发光眼白/睫毛保持低调
    eye_glow_lin = np.clip(mvk.srgb_to_linear(base_1k[:, :, :3]) * 0.14 + em_lin * 0.85, 0.0, 1.0)
    eye_glow_srgb = np.clip(np.round(mvk.linear_to_srgb(eye_glow_lin) * 255.0), 0, 255).astype(np.uint8)
    eye_glow_rgba = np.concatenate([eye_glow_srgb, np.full((1024, 1024, 1), 255, dtype=np.uint8)], axis=2)
    im_eye_em = mvk.pad_uv_opaque(Image.fromarray(eye_glow_rgba, mode="RGBA"), uv_by_mat.get("Eye", []), pad_iters=24)
    st_em = mvk.write_vtf_72_rgba8888(im_eye_em, mat_dir / "eye_emissive.vtf", clamp=False, keep_alpha=False, no_mip=False)
    vtf_stats["eye_emissive"] = st_em
    print(f"  [VTF] {'eye_emissive':16s} {st_em['size'][0]:4d}x{st_em['size'][1]:<4d} mips={st_em['mips']:2d} flags={st_em['flags']} {st_em['bytes']/1024/1024:6.2f} MB (em_mask_nonzero={(em_mask>0.05).mean()*100:.2f}%)")

    # 3. cloth1_trans.vtf（2048²：Cloth1 RGB + Cloth1AlphaMask 灰度通道写入 Alpha，12 轮 RGB 扩边 + Alpha 加权 Mipmap）
    c1_arr = np.array(load_resized_rgba(tex_orig / "Cloth1.png", 2048), dtype=np.uint8)
    m_arr = np.array(load_resized_rgba(tex_comm / "Cloth1AlphaMask.png", 2048), dtype=np.uint8)
    # 灰度遮罩取 luminance；贴近原厂 Cloth1AlphaMask 柔和轻纱透感（不再过度压低至 0.86）
    mask_l = (0.299 * m_arr[:, :, 0] + 0.587 * m_arr[:, :, 1] + 0.114 * m_arr[:, :, 2])
    c1_arr[:, :, 3] = np.clip(np.round(mask_l * 0.94), 0, 255).astype(np.uint8)
    im_c1t = mvk.bleed_transparent_rgb(Image.fromarray(c1_arr, mode="RGBA"), iters=12)
    st_c1t = mvk.write_vtf_72_rgba8888(im_c1t, mat_dir / "cloth1_trans.vtf", clamp=False, keep_alpha=True, no_mip=False)
    vtf_stats["cloth1_trans"] = st_c1t
    print(f"  [VTF] {'cloth1_trans':16s} {st_c1t['size'][0]:4d}x{st_c1t['size'][1]:<4d} mips={st_c1t['mips']:2d} flags={st_c1t['flags']} {st_c1t['bytes']/1024/1024:6.2f} MB")

    # 4. 写出 10 个纯 VertexLitGeneric VMT（全带 $nodecal 1，半透明槽严禁开 EmissiveBlendEnabled）
    mr = cfg.MAT_ROOT_3P
    mvk.write_vmt_vlg(mat_dir / "face.vmt", f"{mr}/face", lw_skin, phong_exp=1.5, phong_boost=0.020, emissive_strength=0.020, nocull=False, nodecal=True)
    mvk.write_vmt_vlg(
        mat_dir / "eye.vmt", f"{mr}/face", lw_skin,
        phong_exp=2.0, phong_boost=0.025,
        emissive_strength=0.350, emissive_base_tex=f"{mr}/eye_emissive",
        nocull=False, nodecal=True,
    )
    mvk.write_vmt_vlg(mat_dir / "body2.vmt", f"{mr}/body2", lw_skin, phong_exp=1.5, phong_boost=0.020, emissive_strength=0.018, nocull=False, nodecal=True)
    mvk.write_vmt_vlg(mat_dir / "cloth1.vmt", f"{mr}/cloth1", lw_anime, phong_exp=3.5, phong_boost=0.032, emissive_strength=0.018, nocull=True, nodecal=True)
    mvk.write_vmt_vlg(mat_dir / "cloth2.vmt", f"{mr}/cloth2", lw_anime, phong_exp=4.0, phong_boost=0.036, emissive_strength=0.018, nocull=True, nodecal=True)
    mvk.write_vmt_vlg(mat_dir / "hair.vmt", f"{mr}/hair", lw_anime, phong_exp=4.5, phong_boost=0.035, emissive_strength=0.022, nocull=True, nodecal=True)
    mvk.write_vmt_vlg(mat_dir / "hair_front.vmt", f"{mr}/hair", lw_anime, phong_exp=4.5, phong_boost=0.035, emissive_strength=0.022, nocull=True, nodecal=True)
    mvk.write_vmt_vlg(mat_dir / "bag.vmt", f"{mr}/bag", lw_anime, phong_exp=3.5, phong_boost=0.030, emissive_strength=0.018, nocull=False, nodecal=True)

    # 真半透明 2 槽（零 EmissiveBlendEnabled，还原原厂单面背面剔除：去掉 $nocull 1 彻底消除无 ZWrite 内外层叠影！）
    def write_vmt_translucent(path: Path, base_tex: str, alpha: float | None = None) -> None:
        lines = [
            '"VertexLitGeneric"',
            "{",
            f'\t"$basetexture" "{base_tex}"',
            '\t"$translucent" "1"',
        ]
        if alpha is not None:
            lines.append(f'\t"$alpha" "{alpha:.2f}"')
        lines.extend([
            '\t"$halflambert" "1"',
            f'\t"$lightwarptexture" "{lw_anime}"',
            '\t"$phong" "1"',
            '\t"$phongboost" "0.022"',
            '\t"$phongexponent" "2.5"',
            '\t"$phongfresnelranges" "[1 0.1 0.1]"',
            '\t"$nodecal" "1"',
            "}",
        ])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_vmt_translucent(mat_dir / "cloth1_trans.vmt", f"{mr}/cloth1_trans", alpha=None)
    write_vmt_translucent(mat_dir / "cloth2_trans.vmt", f"{mr}/cloth2", alpha=0.89)

    smd_mats = {"face", "eye", "body2", "cloth1", "cloth2", "hair", "hair_front", "bag", "cloth1_trans", "cloth2_trans"}
    audit = mvk.audit_materials_dir(mat_dir, cfg.MAT_ROOT_3P, smd_mats, allow_pbr=False)
    total_mb = sum(v["bytes"] for v in vtf_stats.values()) / 1024 / 1024
    lw_mb = sum((mat_dir / n).stat().st_size for n in ("lightwarp_anime.vtf", "lightwarp_anime_skin.vtf")) / 1024 / 1024
    print(f"  [AUDIT] {audit}")
    print(f"  [TOTAL] 3P VTF = {len(vtf_stats)} + 2 lightwarp | {total_mb + lw_mb:.2f} MB (lossless 2K RGBA8888)")
    (cfg.QA_DIR / "p1_materials_report.json").write_text(
        json.dumps({"vtf_stats": vtf_stats, "audit": audit, "total_mb": round(total_mb + lw_mb, 2)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
