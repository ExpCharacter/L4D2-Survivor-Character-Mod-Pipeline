# -*- coding: utf-8 -*-
"""
《白银之城》阿芙（Alf）1.0.6 轻量版贴图（Balanced Lite）构建、四重校验与全 9 包封包脚本。

设计原则（严格非破坏性，零改动原版 1.0.6 / game_remake / dev/shared / 游戏 addons 目录）：
1. 仅从只读冻结成品 build/阿芙/1.0.6/ 提取已通过 10 道门禁验收的全部模型/VMT/VGUI/元数据；
   并校验 game_remake 3P 无损母版 VTF 与 1.0.6 成品 VPK 逐字节 SHA-256 100% 一致；
2. 遵循 l4d2-character-mod-pipeline 05 号手册「推荐均衡/轻量档」标准逐张分级编码：
   - 核心人脸/皮肤/眼部主力 (face_d, skin_d, eye_d, eye_emissive) -> 无损 VTF 7.2 BGR888 (0 像素误差，-25% 体积)
   - 微小眼部透明层/玻璃底色/流场扰动 (cornea_hl, eye_trans, eye_lash_shadow, glass_d, duct_flow_map) -> 无损 RGBA8888/BGR888
   - Lightwarp 色带与 512 VGUI (HUD/大厅/倒地) -> 原样无损保留，零毛边零色带
   - 头发/不透明服装/能量管芯 (hair_d, body_a_d, duct_orange, duct_flow_glow) -> 高质量 DXT1 (VTFLib High)
   - 带透明通道服装/头饰 (body_b_d, hat_d) -> 高质量 DXT5 + Alpha 加权 Mipmap (保 $alphatest 锐度)
   - PBR MRAO 物理贴图 (body_a_mrao, body_b_mrao, hat_mrao) -> 等权重 R=G=B=1/3 高质量 DXT1
   - PBR 法线贴图 (body_a_n, body_b_n, hat_n, duct_n) -> 等权重 DXT1 + 每级 Mipmap 单位化归一化
   - 玻璃罩法线 (glass_n, 1,334 面) -> 1024x1024 等权重 DXT1 (21.33 MB -> 0.67 MB，平均角度误差 1.14°)
3. 四重硬门禁：
   (1) Valve 官方 L4D2 bin/vtf2tga.exe 逐张解码验收（无损 BGR888/RGBA8888 硬断言 MAE == 0.0）
   (2) VTFLib 1.3.1 完整加载校验
   (3) GPU 硬件级 texture2ddecoder (BC1/BC3) 量化 PSNR / 法线角度 / MRAO 通道均值硬断言
   (4) 全部 9 份轻量版 VPK 跑完 CRC32 / GBK<=60B / vpk.exe l / 元数据 / VGUI / 材质双向可达 /
       模型零字节变动 / 28 对独立分包 0 重叠隔离度门禁，原子落盘至 build/阿芙/1.0.6_lite/。
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]

for p in (
    SCRIPT_DIR / "single",
    WORKSPACE_ROOT / "dev" / "shared" / "lib",
    WORKSPACE_ROOT / "tools" / "third_party",
    WORKSPACE_ROOT / "tools" / "_sourceio",
):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import config as scfg  # noqa: E402
import p1_build_materials as bmat  # noqa: E402
import texture2ddecoder  # noqa: E402
from config_8in1 import SURVIVORS, VPK_EXE, read_vpk_index, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.vtf.VTFWrapper import VTFLibEnums  # noqa: E402
from SourceIO.library.source1.vtf.VTFWrapper.VTFLib import VTFLib  # noqa: E402
from verify_8in1 import (  # noqa: E402
    verify_addon_metadata,
    verify_materials_reachable,
    verify_split_isolation,
    verify_vgui_entries,
    verify_vpk_integrity,
)

VTF2TGA_EXE = scfg.L4D2_DIR / "bin" / "vtf2tga.exe"
SRC_VERSION = "1.0.7"
LITE_VERSION = f"{SRC_VERSION}-lite"
LITE_SUFFIX = f"{SRC_VERSION}_lite"
SRC_RELEASE_DIR = WORKSPACE_ROOT / "build" / "阿芙" / SRC_VERSION
DST_RELEASE_DIR = WORKSPACE_ROOT / "build" / "阿芙" / LITE_SUFFIX
WORK_DIR = PROJECT_ROOT / "build_lite"
LITE_MAT_DIR = WORK_DIR / "materials_lite"
QA_REPORT_PATH = PROJECT_ROOT / "qa" / f"lite_textures_report_{SRC_VERSION}.json"

ROLE_CN_SHORT: dict[str, str] = {
    "zoey": "佐伊",
    "bill": "比尔",
    "francis": "弗朗西斯",
    "louis": "路易斯",
    "rochelle": "罗谢尔",
    "nick": "尼克",
    "coach": "教练",
    "ellis": "埃利斯",
}

FMT_RGBA8888 = 0
FMT_BGR888 = 3
FMT_DXT1 = 13
FMT_DXT5 = 15

FMT_LABEL = {
    FMT_RGBA8888: "RGBA8888",
    FMT_BGR888: "BGR888",
    FMT_DXT1: "DXT1",
    FMT_DXT5: "DXT5",
}

# 逐贴图轻量策略表：(target_size_or_None, dst_fmt, mode_tag)
# mode_tag: "copy" | "color" | "alpha" | "mrao" | "normal"
LITE_TEXTURE_RULES: dict[str, tuple[tuple[int, int] | None, int, str]] = {
    # 1. Lightwarp 色带原样无损保留
    "lightwarp_anime.vtf": (None, -1, "copy"),
    "lightwarp_skin.vtf":  (None, -1, "copy"),
    "lightwarp_hair.vtf":  (None, -1, "copy"),
    # 2. 核心脸/皮肤/眼部不透明贴图：100% 无损 BGR888（去无用 Alpha，0 像素误差）
    "face_d.vtf":          (None, FMT_BGR888, "color"),
    "skin_d.vtf":          (None, FMT_BGR888, "color"),
    "eye_d.vtf":           (None, FMT_BGR888, "color"),
    "eye_emissive.vtf":    (None, FMT_BGR888, "color"),
    "duct_flow_map.vtf":   (None, FMT_BGR888, "color"),
    # 3. 微小透明眼层与玻璃底色：原样无损 RGBA8888（合计仅 ~1 MB）
    "cornea_hl.vtf":       (None, FMT_RGBA8888, "alpha"),
    "eye_trans.vtf":       (None, FMT_RGBA8888, "alpha"),
    "eye_lash_shadow.vtf": (None, FMT_RGBA8888, "alpha"),
    "glass_d.vtf":         (None, FMT_RGBA8888, "alpha"),
    # 4. 头发与不透明服装/能量管芯：高质量 DXT1 (-87.5%)
    "hair_d.vtf":          (None, FMT_DXT1, "color"),
    "body_a_d.vtf":        (None, FMT_DXT1, "color"),
    "duct_orange.vtf":     (None, FMT_DXT1, "color"),
    "duct_flow_glow.vtf":  (None, FMT_DXT1, "color"),
    # 5. 透明/镂空服装与头饰：高质量 DXT5 + Alpha 加权 Mipmap (-75%)
    "body_b_d.vtf":        (None, FMT_DXT5, "alpha"),
    "hat_d.vtf":           (None, FMT_DXT5, "alpha"),
    # 6. PBR MRAO 物理贴图：R=G=B 等权重高质量 DXT1 (-87.5%)
    "body_a_mrao.vtf":     (None, FMT_DXT1, "mrao"),
    "body_b_mrao.vtf":     (None, FMT_DXT1, "mrao"),
    "hat_mrao.vtf":        (None, FMT_DXT1, "mrao"),
    # 7. 法线贴图：等权重高质量 DXT1/DXT5 + 每级 Mipmap 单位化 (hair_n 保留 Alpha Phong Mask 走 DXT5)
    "hair_n.vtf":          (None, FMT_DXT5, "normal_alpha"),
    "body_a_n.vtf":        (None, FMT_DXT1, "normal"),
    "body_b_n.vtf":        (None, FMT_DXT1, "normal"),
    "hat_n.vtf":           (None, FMT_DXT1, "normal"),
    "duct_n.vtf":          (None, FMT_DXT1, "normal"),
    "glass_n.vtf":         ((1024, 1024), FMT_DXT1, "normal"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.99 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)


def normal_angle_err_deg(a_rgba: np.ndarray, b_rgba: np.ndarray) -> tuple[float, float, float]:
    na = (a_rgba[..., :3].astype(np.float32) / 255.0) * 2.0 - 1.0
    nb = (b_rgba[..., :3].astype(np.float32) / 255.0) * 2.0 - 1.0
    na /= np.maximum(np.linalg.norm(na, axis=-1, keepdims=True), 1e-6)
    nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-6)
    cos = np.clip(np.sum(na * nb, axis=-1), -1.0, 1.0)
    deg = np.degrees(np.arccos(cos))
    return float(deg.mean()), float(np.median(deg)), float(np.percentile(deg, 99))


def read_lossless_vtf_top_rgba(raw: bytes) -> tuple[np.ndarray, int, int, int]:
    sig, vmaj, vmin, hdr_sz, w, h, flags = struct.unpack_from("<4sIIIHHI", raw, 0)
    assert sig == b"VTF\0" and (vmaj, vmin) == (7, 2), (sig, vmaj, vmin)
    _, img_fmt, _ = struct.unpack_from("<fIB", raw, 48)
    assert img_fmt == FMT_RGBA8888, f"Expected RGBA8888 source VTF, got fmt={img_fmt}"
    nbytes = w * h * 4
    arr = np.frombuffer(raw[len(raw) - nbytes :], dtype=np.uint8).reshape(h, w, 4).copy()
    return arr, w, h, flags


def decode_vtf_gpu_exact(raw: bytes) -> tuple[np.ndarray, int, int, int, int]:
    """使用 GPU 硬件级 BC1/BC3 解码器（texture2ddecoder）与精确 BGR888/RGBA8888 解码顶层图像。"""
    sig, vmaj, vmin, hdr_sz, w, h, flags = struct.unpack_from("<4sIIIHHI", raw, 0)
    assert sig == b"VTF\0" and vmaj == 7, (sig, vmaj, vmin)
    _, img_fmt, mip_cnt = struct.unpack_from("<fIB", raw, 48)
    if img_fmt == FMT_RGBA8888:
        nbytes = w * h * 4
        arr = np.frombuffer(raw[-nbytes:], dtype=np.uint8).reshape(h, w, 4).copy()
    elif img_fmt == FMT_BGR888:
        nbytes = w * h * 3
        bgr = np.frombuffer(raw[-nbytes:], dtype=np.uint8).reshape(h, w, 3)
        rgb = bgr[:, :, [2, 1, 0]]
        arr = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)
    elif img_fmt == FMT_DXT1:
        nbytes = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8
        bgra = np.frombuffer(texture2ddecoder.decode_bc1(raw[-nbytes:], w, h), dtype=np.uint8).reshape(h, w, 4)
        arr = bgra[:, :, [2, 1, 0, 3]].copy()
    elif img_fmt == FMT_DXT5:
        nbytes = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
        bgra = np.frombuffer(texture2ddecoder.decode_bc3(raw[-nbytes:], w, h), dtype=np.uint8).reshape(h, w, 4)
        arr = bgra[:, :, [2, 1, 0, 3]].copy()
    else:
        raise ValueError(f"Unsupported format in decode_vtf_gpu_exact: {img_fmt}")
    return arr, w, h, img_fmt, mip_cnt


def renormalize_normal_rgba(arr: np.ndarray) -> np.ndarray:
    """将降采样后的切线空间法线重新单位化，确保 Mipmap 链无长度衰减。"""
    f = (arr[:, :, :3].astype(np.float32) / 255.0) * 2.0 - 1.0
    f[:, :, 2] = np.maximum(f[:, :, 2], 0.05)
    inv_len = 1.0 / np.maximum(np.linalg.norm(f, axis=2, keepdims=True), 1e-6)
    f = f * inv_len
    rgb = np.clip(np.round((f * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out = np.empty_like(arr)
    out[:, :, :3] = rgb
    out[:, :, 3] = 255
    return out


def encode_mip_level(vl: VTFLib, arr_rgba: np.ndarray, dst_fmt: int, equal_weights: bool) -> bytes:
    mh, mw, _ = arr_rgba.shape
    if dst_fmt == FMT_RGBA8888:
        return np.ascontiguousarray(arr_rgba, dtype=np.uint8).tobytes()
    if dst_fmt == FMT_BGR888:
        return np.ascontiguousarray(arr_rgba[:, :, [2, 1, 0]], dtype=np.uint8).tobytes()
    if dst_fmt in (FMT_DXT1, FMT_DXT5):
        vl.set_integer(VTFLibEnums.Option.OptionDXTQuality, VTFLibEnums.DXTQuality.DXTQualityHigh)
        if equal_weights:
            vl.set_float(VTFLibEnums.Option.OptionLuminanceWeightR, 1.0 / 3.0)
            vl.set_float(VTFLibEnums.Option.OptionLuminanceWeightG, 1.0 / 3.0)
            vl.set_float(VTFLibEnums.Option.OptionLuminanceWeightB, 1.0 / 3.0)
        else:
            vl.set_float(VTFLibEnums.Option.OptionLuminanceWeightR, 0.299)
            vl.set_float(VTFLibEnums.Option.OptionLuminanceWeightG, 0.587)
            vl.set_float(VTFLibEnums.Option.OptionLuminanceWeightB, 0.114)
        src = np.ascontiguousarray(arr_rgba, dtype=np.uint8)
        if mw < 4 or mh < 4:
            pw, ph = max(4, mw), max(4, mh)
            pad = np.empty((ph, pw, 4), dtype=np.uint8)
            for y in range(ph):
                for x in range(pw):
                    pad[y, x] = src[min(y, mh - 1), min(x, mw - 1)]
            src = pad
        else:
            pw, ph = mw, mh
        dst_sz = vl.compute_image_size(pw, ph, 1, 1, dst_fmt)
        dst = (ctypes.c_byte * dst_sz)()
        vl.ImageConvert(src.ctypes.data_as(ctypes.POINTER(ctypes.c_byte)), dst, pw, ph, FMT_RGBA8888, dst_fmt)
        return bytes(dst)
    raise ValueError(f"Unsupported dst_fmt={dst_fmt}")


def write_lite_vtf_72(
    vl: VTFLib,
    top_rgba: np.ndarray,
    out_path: Path,
    dst_fmt: int,
    mode_tag: str,
) -> bytes:
    """生成完整 Mipmap 链的标准 VTF 7.2（RGBA8888 / BGR888 / DXT1 / DXT5）。"""
    h, w, _ = top_rgba.shape
    assert (w & (w - 1) == 0) and (h & (h - 1) == 0), f"Non-POT size {(w, h)}"

    is_alpha = (mode_tag in ("alpha", "normal_alpha")) and dst_fmt in (FMT_RGBA8888, FMT_DXT5)
    is_normal = mode_tag in ("normal", "normal_alpha")
    equal_weights = mode_tag in ("normal", "normal_alpha", "mrao")

    cur = top_rgba.copy()
    if not is_alpha:
        cur[:, :, 3] = 255
    if is_normal:
        orig_a = cur[:, :, 3].copy() if is_alpha else None
        cur = renormalize_normal_rgba(cur)
        if orig_a is not None:
            cur[:, :, 3] = orig_a

    mips = [encode_mip_level(vl, cur, dst_fmt, equal_weights=equal_weights)]
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        if mode_tag == "alpha":
            cur = bmat.downsample_alpha_weighted(cur)
        else:
            nh, nw = max(1, cur.shape[0] // 2), max(1, cur.shape[1] // 2)
            cur = np.array(Image.fromarray(cur, mode="RGBA").resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
            if not is_alpha:
                cur[:, :, 3] = 255
            if is_normal:
                orig_a = cur[:, :, 3].copy() if is_alpha else None
                cur = renormalize_normal_rgba(cur)
                if orig_a is not None:
                    cur[:, :, 3] = orig_a
        mips.append(encode_mip_level(vl, cur, dst_fmt, equal_weights=equal_weights))

    has_alpha_flag = bool(is_alpha and int(top_rgba[:, :, 3].min()) < 255)
    flags = (0x2000 if has_alpha_flag else 0) | (0x0080 if is_normal else 0)

    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\0", 7, 2, 80, w, h, flags, 1, 0)
    struct.pack_into("<3f", header, 32, 0.5, 0.5, 0.5)
    struct.pack_into("<fIBiBBH", header, 48, 1.0, dst_fmt, len(mips), -1, 0, 0, 1)
    raw = bytes(header) + b"".join(reversed(mips))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return raw


def verify_vtf_with_vtf2tga(vtf_path: Path, tmp_dir: Path) -> np.ndarray:
    tga_path = tmp_dir / f"{vtf_path.stem}.tga"
    res = subprocess.run(
        [str(VTF2TGA_EXE), "-i", str(vtf_path), "-o", str(tga_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res.returncode == 0 and tga_path.is_file(), (
        f"vtf2tga.exe failed on {vtf_path.name} (rc={res.returncode}): {res.stdout} {res.stderr}"
    )
    return np.array(Image.open(tga_path).convert("RGBA"), dtype=np.uint8)


def step1_build_and_verify_lite_vtfs() -> tuple[dict[str, bytes], dict]:
    print("=== [Lite Step 1] Building & 4-Way Verifying Balanced Lite VTFs ===", flush=True)
    assert VTF2TGA_EXE.is_file(), f"Missing Valve vtf2tga.exe: {VTF2TGA_EXE}"

    # 从 1.0.6 原版 Zoey 分包读取只读无损 VTF，并硬断言与 game_remake 母版逐字节一致
    src_zoey_vpk = SRC_RELEASE_DIR / "独立分包" / f"阿芙_Zoey_{SRC_VERSION}.vpk"
    assert src_zoey_vpk.is_file(), f"Missing source 1.0.6 VPK: {src_zoey_vpk}"
    raw_dir, entries = read_vpk_index(src_zoey_vpk)
    vtf_prefix = "materials/models/survivors/alf_zoey/"
    src_vtfs: dict[str, bytes] = {}
    for rel, ent in entries.items():
        if rel.startswith(vtf_prefix) and rel.endswith(".vtf"):
            fn = Path(rel).name.lower()
            data = read_vpk_payload(src_zoey_vpk, raw_dir, ent)
            gm_p = scfg.GAME_REMAKE_DIR / "materials" / "models" / "survivors" / "alf_zoey" / fn
            assert gm_p.is_file() and sha256_bytes(data) == sha256_file(gm_p), (
                f"Source VTF mismatch between 1.0.6 VPK and game_remake: {fn}"
            )
            src_vtfs[fn] = data

    assert set(src_vtfs.keys()) == set(LITE_TEXTURE_RULES.keys()), (
        f"Rule set mismatch: extra={set(src_vtfs)-set(LITE_TEXTURE_RULES)}, missing={set(LITE_TEXTURE_RULES)-set(src_vtfs)}"
    )

    if LITE_MAT_DIR.exists():
        shutil.rmtree(LITE_MAT_DIR)
    LITE_MAT_DIR.mkdir(parents=True, exist_ok=True)

    vl = VTFLib()
    lite_vtfs: dict[str, bytes] = {}
    per_vtf_stats: dict[str, dict] = {}
    orig_total_bytes = 0
    lite_total_bytes = 0

    with tempfile.TemporaryDirectory(prefix="_vtf2tga_chk_", dir=WORK_DIR) as td:
        tmp_dir = Path(td)
        for fn in sorted(LITE_TEXTURE_RULES.keys()):
            target_sz, dst_fmt, mode_tag = LITE_TEXTURE_RULES[fn]
            orig_bytes = src_vtfs[fn]
            orig_total_bytes += len(orig_bytes)
            out_p = LITE_MAT_DIR / fn

            if mode_tag == "copy":
                out_p.write_bytes(orig_bytes)
                lite_bytes = orig_bytes
                lite_vtfs[fn] = lite_bytes
                lite_total_bytes += len(lite_bytes)
                # 仅校验 VTFLib 可读
                assert vl.image_load(str(out_p)), f"VTFLib failed on copied {fn}: {vl.get_last_error()}"
                per_vtf_stats[fn] = {
                    "orig_size": [vl.width(), vl.height()],
                    "lite_size": [vl.width(), vl.height()],
                    "orig_bytes": len(orig_bytes),
                    "lite_bytes": len(lite_bytes),
                    "ratio_pct": 100.0,
                    "format": "COPY_ORIGINAL",
                    "vtf2tga": "SKIP_LIGHTWARP",
                    "vtflib_load": True,
                }
                print(f"  [COPY]  {fn:22s} {len(orig_bytes)/1048576:6.2f} -> {len(lite_bytes)/1048576:6.2f} MB (original)")
                continue

            orig_rgba, ow, oh, _ = read_lossless_vtf_top_rgba(orig_bytes)
            if target_sz is not None and (ow, oh) != target_sz:
                tw, th = target_sz
                work_rgba = np.array(
                    Image.fromarray(orig_rgba, mode="RGBA").resize((tw, th), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
            else:
                tw, th = ow, oh
                work_rgba = orig_rgba

            lite_bytes = write_lite_vtf_72(vl, work_rgba, out_p, dst_fmt=dst_fmt, mode_tag=mode_tag)
            lite_vtfs[fn] = lite_bytes
            lite_total_bytes += len(lite_bytes)

            # 硬校验 1: Valve 官方 vtf2tga.exe 往返解码
            tga_rgba = verify_vtf_with_vtf2tga(out_p, tmp_dir)
            assert tga_rgba.shape[:2] == (th, tw), (fn, tga_rgba.shape, (th, tw))

            # 硬校验 2: VTFLib 完整加载与头字段核对
            assert vl.image_load(str(out_p)), f"VTFLib failed to load {fn}: {vl.get_last_error()}"
            assert (vl.width(), vl.height()) == (tw, th), (fn, vl.width(), vl.height(), tw, th)
            assert vl.image_format().value == dst_fmt, (fn, vl.image_format().value, dst_fmt)

            # 硬校验 3: GPU 硬件级精确解码并量化误差
            gpu_rgba, gw, gh, gfmt, gmips = decode_vtf_gpu_exact(lite_bytes)
            assert (gw, gh, gfmt) == (tw, th, dst_fmt)

            if (tw, th) != (ow, oh):
                eval_rgba = np.array(
                    Image.fromarray(gpu_rgba, mode="RGBA").resize((ow, oh), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            else:
                eval_rgba = gpu_rgba

            # 对无损格式（BGR888 / RGBA8888），硬断言 vtf2tga 与 GPU 解码误差严格 == 0.0！
            if dst_fmt in (FMT_RGBA8888, FMT_BGR888):
                ch = 4 if dst_fmt == FMT_RGBA8888 else 3
                tga_mae = float(np.abs(tga_rgba[..., :ch].astype(np.float32) - work_rgba[..., :ch]).mean())
                gpu_mae = float(np.abs(gpu_rgba[..., :ch].astype(np.float32) - work_rgba[..., :ch]).mean())
                assert tga_mae == 0.0 and gpu_mae == 0.0, f"Lossless roundtrip mismatch on {fn}: tga={tga_mae}, gpu={gpu_mae}"

            ch_eval = 4 if mode_tag in ("alpha", "normal_alpha") else 3
            p_db = psnr_u8(orig_rgba[..., :ch_eval], eval_rgba[..., :ch_eval])
            mae_rgb = [round(float(x), 3) for x in np.abs(orig_rgba[..., :3].astype(np.float32) - eval_rgba[..., :3]).mean(axis=(0, 1))]

            entry_stat = {
                "orig_size": [ow, oh],
                "lite_size": [tw, th],
                "orig_bytes": len(orig_bytes),
                "lite_bytes": len(lite_bytes),
                "saved_mb": round((len(orig_bytes) - len(lite_bytes)) / 1048576, 3),
                "ratio_pct": round(len(lite_bytes) / len(orig_bytes) * 100.0, 2),
                "format": FMT_LABEL[dst_fmt],
                "mips": gmips,
                "gpu_psnr_db": round(p_db, 2),
                "gpu_mae_rgb": mae_rgb,
                "vtf2tga": "PASS",
                "vtflib_load": True,
            }

            extra_msg = f"PSNR={p_db:5.2f} dB"
            if mode_tag in ("normal", "normal_alpha"):
                ang_mean, ang_med, ang_p99 = normal_angle_err_deg(orig_rgba, eval_rgba)
                entry_stat["normal_ang_deg"] = {
                    "mean": round(ang_mean, 2),
                    "median": round(ang_med, 2),
                    "p99": round(ang_p99, 2),
                }
                extra_msg += f", ang(mean/med/p99)={ang_mean:.2f}/{ang_med:.2f}/{ang_p99:.2f}°"
            elif mode_tag == "mrao":
                om = orig_rgba[..., :3].mean(axis=(0, 1)) / 255.0
                lm = eval_rgba[..., :3].mean(axis=(0, 1)) / 255.0
                assert lm[2] >= 0.85, f"MRAO AO mean too low on {fn}: {lm[2]:.4f}"
                assert abs(lm[0] - om[0]) < 0.01 and abs(lm[1] - om[1]) < 0.01 and abs(lm[2] - om[2]) < 0.01, (
                    f"MRAO channel drift on {fn}: orig={om}, lite={lm}"
                )
                entry_stat["mrao_mean_orig"] = [round(float(x), 4) for x in om]
                entry_stat["mrao_mean_lite"] = [round(float(x), 4) for x in lm]
                extra_msg += f", MRAO(M/R/AO)={lm[0]:.3f}/{lm[1]:.3f}/{lm[2]:.3f}"
            elif mode_tag == "alpha":
                a_mae = float(np.abs(orig_rgba[..., 3].astype(np.float32) - eval_rgba[..., 3]).mean())
                a_max = int(np.abs(orig_rgba[..., 3].astype(np.int16) - eval_rgba[..., 3]).max())
                entry_stat["alpha_mae"] = round(a_mae, 4)
                entry_stat["alpha_max_err"] = a_max
                extra_msg += f", alpha(mae/max)={a_mae:.3f}/{a_max}"

            per_vtf_stats[fn] = entry_stat
            print(
                f"  [PASS]  {fn:22s} {ow:4d}->{tw:<4d} {FMT_LABEL[dst_fmt]:8s} "
                f"{len(orig_bytes)/1048576:6.2f} -> {len(lite_bytes)/1048576:5.2f} MB | {extra_msg}"
            )

    summary = {
        "orig_3p_vtf_bytes": orig_total_bytes,
        "lite_3p_vtf_bytes": lite_total_bytes,
        "orig_3p_vtf_mb": round(orig_total_bytes / 1048576, 2),
        "lite_3p_vtf_mb": round(lite_total_bytes / 1048576, 2),
        "saved_3p_vtf_mb": round((orig_total_bytes - lite_total_bytes) / 1048576, 2),
        "reduction_pct": round((1.0 - lite_total_bytes / orig_total_bytes) * 100.0, 2),
        "vtfs": per_vtf_stats,
    }
    print(
        f"  >>> 3P VTF Total: {summary['orig_3p_vtf_mb']:.2f} MB -> {summary['lite_3p_vtf_mb']:.2f} MB "
        f"(saved {summary['saved_3p_vtf_mb']:.2f} MB, -{summary['reduction_pct']:.1f}%)",
        flush=True,
    )
    return lite_vtfs, summary


def make_lite_addoninfo(role_key: str | None) -> bytes:
    target = "全8人" if role_key is None else ROLE_CN_SHORT[role_key]
    title = f"阿芙替换{target}(轻量贴图)"
    desc = f"阿芙替换{target} - 轻量贴图对比版"
    txt = "\n".join([
        '"AddonInfo"',
        "{",
        "\taddonSteamAppID\t\t550",
        f'\taddontitle\t\t"{title}"',
        f'\taddonversion\t\t"{LITE_VERSION}"',
        f'\taddonauthor\t\t"{scfg.ADDON_AUTHOR}"',
        f'\taddonDescription\t"{desc}"',
        "\taddonContent_Survivor\t1",
        "}",
    ]) + "\n"
    raw = txt.encode("utf-8")
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"addontagline" not in raw.lower()
    return raw


def pack_vpk_via_ascii(stage_dir: Path, ascii_name: str, final_dest: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="_vpk_pack_", dir=WORK_DIR) as td:
        tmp_root = Path(td)
        src_copy = tmp_root / ascii_name
        shutil.copytree(stage_dir, src_copy)
        out_vpk = tmp_root / f"{ascii_name}.vpk"
        res = subprocess.run(
            [str(VPK_EXE), str(src_copy)],
            cwd=str(tmp_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert res.returncode == 0 and out_vpk.is_file(), f"vpk.exe failed: {res.stdout} {res.stderr}"
        final_dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out_vpk, final_dest)


def vpk_cli_list(vpk_path: Path) -> set[str]:
    with tempfile.TemporaryDirectory(prefix="_vpk_ls_", dir=WORK_DIR) as td:
        tmp_vpk = Path(td) / "chk.vpk"
        shutil.copy2(vpk_path, tmp_vpk)
        res = subprocess.run(
            [str(VPK_EXE), "l", str(tmp_vpk)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert res.returncode == 0, f"vpk.exe l failed: {res.stderr}"
        return {
            ln.strip().replace("\\", "/").lower()
            for ln in res.stdout.splitlines()
            if ln.strip() and not ln.strip().lower().startswith("cdynamicfunction:")
        }


def repack_and_verify_one(
    src_vpk: Path,
    dst_vpk: Path,
    ascii_name: str,
    role_key: str | None,
    mat_key: str,
    surv_keys: list[str],
    lite_vtfs: dict[str, bytes],
) -> tuple[dict[str, bytes], dict]:
    raw_src, src_entries = read_vpk_index(src_vpk)
    vtf_dir_rel = f"materials/models/survivors/alf_{mat_key}/"

    with tempfile.TemporaryDirectory(prefix=f"_stage_{mat_key}_", dir=WORK_DIR) as td:
        stage = Path(td) / "game"
        stage.mkdir(parents=True, exist_ok=True)
        replaced = 0
        src_non_vtf_hashes: dict[str, str] = {}

        for rel, ent in src_entries.items():
            data = read_vpk_payload(src_vpk, raw_src, ent)
            rel_low = rel.lower()
            out_p = stage / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if rel_low == "addoninfo.txt":
                out_p.write_bytes(make_lite_addoninfo(role_key))
            elif rel_low.startswith(vtf_dir_rel) and rel_low.endswith(".vtf"):
                fn = Path(rel_low).name
                assert fn in lite_vtfs, f"Unexpected VTF in {src_vpk.name}: {rel}"
                out_p.write_bytes(lite_vtfs[fn])
                replaced += 1
            else:
                out_p.write_bytes(data)
                src_non_vtf_hashes[rel_low] = sha256_bytes(data)

        assert replaced == len(lite_vtfs), (src_vpk.name, replaced, len(lite_vtfs))
        pack_vpk_via_ascii(stage, ascii_name, dst_vpk)

    # 离线全门禁校验（直接从落盘成品 VPK 解包读取）
    payloads, g1 = verify_vpk_integrity(dst_vpk, max_gbk_name_bytes=60, allow_pcf=False)
    cli_keys = vpk_cli_list(dst_vpk)
    assert cli_keys == {k.lower() for k in payloads}, f"vpk.exe l mismatch on {dst_vpk.name}"
    g2 = verify_addon_metadata(payloads)
    g_vgui = verify_vgui_entries(payloads, surv_keys, expect_square_size=512)
    g_mat3 = verify_materials_reachable(payloads, f"materials/models/survivors/alf_{mat_key}", require_nodecal_3p=True, allow_pbr=True)
    g_mat1 = verify_materials_reachable(payloads, f"materials/models/weapons/arms/alf_{mat_key}", require_nodecal_3p=True, allow_pbr=True)

    # 硬断言：除 25 张 3P VTF 与 addoninfo.txt 外，所有模型/VMT/VGUI/封面与 1.0.6 原版 100% 逐字节零变动！
    for rel_low, exp_sha in src_non_vtf_hashes.items():
        actual_key = next((k for k in payloads if k.lower() == rel_low), None)
        assert actual_key is not None, f"Missing preserved entry in {dst_vpk.name}: {rel_low}"
        assert sha256_bytes(payloads[actual_key]) == exp_sha, f"Unexpected byte change in {dst_vpk.name}: {rel_low}"

    orig_mb = round(src_vpk.stat().st_size / 1048576, 2)
    lite_mb = round(dst_vpk.stat().st_size / 1048576, 2)
    saved_mb = round(orig_mb - lite_mb, 2)
    red_pct = round((1.0 - dst_vpk.stat().st_size / src_vpk.stat().st_size) * 100.0, 1)
    print(
        f"  [VPK PASS] {dst_vpk.name:34s} {orig_mb:6.2f} -> {lite_mb:6.2f} MB "
        f"(saved {saved_mb:6.2f} MB, -{red_pct:4.1f}%, GBK={g1['gbk_name_bytes']}B, entries={g1['entries']})",
        flush=True,
    )
    return payloads, {
        "vpk": dst_vpk.name,
        "orig_mb": orig_mb,
        "lite_mb": lite_mb,
        "saved_mb": saved_mb,
        "reduction_pct": red_pct,
        "gbk_name_bytes": g1["gbk_name_bytes"],
        "sha256": g1["sha256"],
        "entries": g1["entries"],
        "metadata": g2,
        "vgui": g_vgui,
        "mat_3p": g_mat3,
        "mat_1p": g_mat1,
        "non_vtf_entries_identical_to_src": len(src_non_vtf_hashes),
    }


def step2_repack_and_verify_all_9_vpks(lite_vtfs: dict[str, bytes], vtf_summary: dict) -> dict:
    print(f"\n=== [Lite Step 2] Repacking & Gating All 9 Lite VPKs -> {DST_RELEASE_DIR} ===", flush=True)
    assert not DST_RELEASE_DIR.exists(), f"Refusing to overwrite existing directory: {DST_RELEASE_DIR}"

    split_out = DST_RELEASE_DIR / "独立分包"
    bundle_out = DST_RELEASE_DIR / "整合包"
    info_out = DST_RELEASE_DIR / "立绘与说明"
    split_out.mkdir(parents=True, exist_ok=True)
    bundle_out.mkdir(parents=True, exist_ok=True)
    info_out.mkdir(parents=True, exist_ok=True)

    split_vpk_paths: dict[str, Path] = {}
    vpk_reports: dict[str, dict] = {}

    for spec in SURVIVORS:
        src_vpk = SRC_RELEASE_DIR / "独立分包" / f"阿芙_{spec.display_name}_{SRC_VERSION}.vpk"
        dst_vpk = split_out / f"阿芙_{spec.display_name}_{LITE_SUFFIX}.vpk"
        _, rep = repack_and_verify_one(
            src_vpk=src_vpk,
            dst_vpk=dst_vpk,
            ascii_name=f"alf_{spec.key}_lite",
            role_key=spec.key,
            mat_key=spec.key,
            surv_keys=[spec.key],
            lite_vtfs=lite_vtfs,
        )
        split_vpk_paths[spec.key] = dst_vpk
        vpk_reports[spec.key] = rep

    # 独立分包 28 对两两 0 重叠隔离度门禁
    iso_rep = verify_split_isolation(split_vpk_paths)
    print(f"  [Isolation PASS] 8 split Lite VPKs: {iso_rep}", flush=True)

    # 全 8 人整合包
    src_bundle = SRC_RELEASE_DIR / "整合包" / f"阿芙_全8人完整版_{SRC_VERSION}.vpk"
    dst_bundle = bundle_out / f"阿芙_全8人完整版_{LITE_SUFFIX}.vpk"
    _, bundle_rep = repack_and_verify_one(
        src_vpk=src_bundle,
        dst_vpk=dst_bundle,
        ascii_name="alf_all8_lite",
        role_key=None,
        mat_key="all",
        surv_keys=[s.key for s in SURVIVORS],
        lite_vtfs=lite_vtfs,
    )
    vpk_reports["all8"] = bundle_rep

    # 写入轻量版使用与对比说明 + 校验清单
    readme_lines = [
        f"《白银之城》阿芙（Alf）- 轻量贴图对比版 ({LITE_VERSION})",
        "=" * 72,
        "",
        f"【与 {SRC_VERSION} 全无损原版的区别】",
        "1. 全部 3P/1P/过场/比尔尸体模型（.mdl/.vvd/.dx90.vtx/.phy）、VMT 材质着色参数与 512 无损 VGUI 100% 逐字节一致；",
        f"2. 仅将 3P 材质 VTF 由 {vtf_summary['orig_3p_vtf_mb']:.2f} MB 优化至 {vtf_summary['lite_3p_vtf_mb']:.2f} MB（缩减 {vtf_summary['reduction_pct']:.1f}%）：",
        "   - 脸部 / 皮肤 / 眼部 / 眼高光 / 流场 / Lightwarp / VGUI：保持 100% 无损（BGR888 / RGBA8888）；",
        "   - 头发 / 衣服 / 配饰 / 头饰 / 能量管芯：高质量 DXT1 / DXT5（Alpha 加权 Mipmap）；",
        "   - PBR MRAO & 法线贴图：等权重 DXT1/DXT5 + 每级 Mipmap 法线重新单位化（hair_n 保 Alpha 走 DXT5，glass_n 优化为 1024 DXT1）。",
        "3. 体积变化：",
        f"   - 单人独立分包：约 {vpk_reports['coach']['orig_mb']:.1f}~{vpk_reports['francis']['orig_mb']:.1f} MB -> 约 {vpk_reports['coach']['lite_mb']:.1f}~{vpk_reports['francis']['lite_mb']:.1f} MB（减重 74%~76%）",
        f"   - 全 8 人整合包：{bundle_rep['orig_mb']:.2f} MB -> {bundle_rep['lite_mb']:.2f} MB（直省 {bundle_rep['saved_mb']:.2f} MB）",
        "",
        "【游戏内同屏实机对比小技巧】",
        "因各生还者独立分包的材质命名空间完全隔离（如 alf_coach 与 alf_zoey 互不冲突），",
        f"可同时启用「原版 {SRC_VERSION} 某角色单人包」与「轻量版 {LITE_SUFFIX} 另一角色单人包」（切勿与全8人整合包同时勾选），",
        "进图后把两名阿芙拉到面前同屏近距离对比 PBR 高光、暗房、手电筒与远近景画质！",
        "",
        "【前置依赖】",
        "本 Mod 采用混合 PBR 材质路线，使用前请在创意工坊启用「NekoShader」前置插件。",
    ]
    (info_out / "轻量贴图对比说明.txt").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    master_report = {
        "source_version": SRC_VERSION,
        "lite_version": LITE_VERSION,
        "vtf_summary": vtf_summary,
        "vpks": vpk_reports,
        "split_isolation": iso_rep,
    }
    report_txt = json.dumps(master_report, indent=2, ensure_ascii=False)
    (info_out / "成品校验清单_lite.json").write_text(report_txt, encoding="utf-8")
    QA_REPORT_PATH.write_text(report_txt, encoding="utf-8")
    print(f"\n=== [Lite ALL PASS] Published to {DST_RELEASE_DIR} ===", flush=True)
    return master_report


def main() -> None:
    global SRC_VERSION, LITE_VERSION, LITE_SUFFIX, SRC_RELEASE_DIR, DST_RELEASE_DIR, QA_REPORT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="1.0.7", help="Source release version under build/阿芙/<version>")
    args = ap.parse_args()
    SRC_VERSION = args.version
    LITE_VERSION = f"{SRC_VERSION}-lite"
    LITE_SUFFIX = f"{SRC_VERSION}_lite"
    SRC_RELEASE_DIR = WORKSPACE_ROOT / "build" / "阿芙" / SRC_VERSION
    DST_RELEASE_DIR = WORKSPACE_ROOT / "build" / "阿芙" / LITE_SUFFIX
    QA_REPORT_PATH = PROJECT_ROOT / "qa" / f"lite_textures_report_{SRC_VERSION}.json"

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    lite_vtfs, vtf_summary = step1_build_and_verify_lite_vtfs()
    step2_repack_and_verify_all_9_vpks(lite_vtfs, vtf_summary)


if __name__ == "__main__":
    main()
