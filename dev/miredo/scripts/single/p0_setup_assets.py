# -*- coding: utf-8 -*-
"""
P0: 工具链校验 + 只读提取 Miredo.fbx / Original & Common 贴图 / Miredo.prefab + SHA-256 基线。
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_prefab_blendshapes(prefab_path: Path) -> dict[str, dict[int, float]]:
    """解析 Unity YAML prefab 中各 SkinnedMeshRenderer 的 m_BlendShapeWeights 非零项。"""
    txt = prefab_path.read_text(encoding="utf-8", errors="replace")
    docs = re.split(r"(?m)^--- !u!(\d+) &(-?\d+)\s*$", txt)
    go_names: dict[str, str] = {}
    smrs: list[tuple[str, list[float]]] = []
    # docs = [preamble, class_id, file_id, body, ...]
    for i in range(1, len(docs) - 2, 3):
        cid, fid, body = docs[i], docs[i + 1], docs[i + 2]
        if cid == "1":  # GameObject
            m = re.search(r"m_Name:\s*(.+)", body)
            if m:
                go_names[fid] = m.group(1).strip()
        elif cid == "137":  # SkinnedMeshRenderer
            mg = re.search(r"m_GameObject:\s*\{fileID:\s*(-?\d+)\}", body)
            mb = re.search(r"m_BlendShapeWeights:\s*(\[.*?\n?\]|\n(?:\s*-\s*[-+0-9.eE]+\s*\n)+)", body)
            if mg and mb:
                raw_w = mb.group(1).strip()
                if raw_w.startswith("["):
                    vals = [float(x) for x in raw_w.strip("[]").split(",") if x.strip()]
                else:
                    vals = [float(x) for x in re.findall(r"-\s*([-+0-9.eE]+)", raw_w)]
                smrs.append((mg.group(1), vals))
    out: dict[str, dict[int, float]] = {}
    for go_id, vals in smrs:
        nm = go_names.get(go_id, go_id)
        nz = {idx: round(v, 4) for idx, v in enumerate(vals) if abs(v) > 1e-4}
        if nz:
            out[nm] = nz
    return out


def main() -> None:
    print("=== [P0] Miredo 源资产校验与解包 ===")
    for p, desc in (
        (cfg.HOST_PYTHON, "便携 Python"),
        (cfg.NEKOMDL_EXE, "NekoMDL 2.3.0"),
        (cfg.BLENDER_EXE, "Blender 5.x"),
        (cfg.VPK_EXE, "L4D2 vpk.exe"),
        (cfg.SRC_ZIP_FILE, "只读源包 zip"),
        (cfg.OFFICIAL_ZOEY_68_REF_SMD, "官方 Zoey 68 骨基线"),
        (cfg.LIGHTWARP_ANIME_SRC, "lightwarp_anime.vtf"),
        (cfg.LIGHTWARP_SKIN_SRC, "lightwarp_anime_skin.vtf"),
    ):
        assert p.is_file(), f"Missing {desc}: {p}"
        print(f"  [OK] {desc}: {p}")

    cfg.REFERENCES_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ORIG_SRC_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ORIG_TEX_DIR.mkdir(parents=True, exist_ok=True)
    cfg.QA_DIR.mkdir(parents=True, exist_ok=True)

    zip_sha = sha256_file(cfg.SRC_ZIP_FILE)
    print(f"  源包 SHA-256: {zip_sha} ({cfg.SRC_ZIP_FILE.stat().st_size:,} bytes)")

    extracted: dict[str, Path] = {}
    prefab_hits: list[str] = []
    unity_entries_sample: list[str] = []
    all_tex_paths: list[str] = []
    all_fbx_paths: list[str] = []
    all_prefab_paths: list[str] = []

    with zipfile.ZipFile(cfg.SRC_ZIP_FILE, "r") as zf:
        raw_upkg = zf.read(cfg.SRC_UNITYPACKAGE_MEMBER)
    print(f"  读取 MiredoVRC.unitypackage: {len(raw_upkg):,} bytes")

    with tarfile.open(fileobj=io.BytesIO(raw_upkg), mode="r:gz") as tf:
        members_by_guid: dict[str, dict[str, tarfile.TarInfo]] = defaultdict(dict)
        for ti in tf.getmembers():
            parts = ti.name.split("/")
            if len(parts) >= 2 and ti.isfile():
                guid = parts[-2] if len(parts) == 2 else parts[0]
                key = parts[-1]
                members_by_guid[guid][key] = ti

        for guid, info_map in sorted(members_by_guid.items()):
            if "pathname" not in info_map or "asset" not in info_map:
                continue
            pname = tf.extractfile(info_map["pathname"]).read().decode("utf-8", errors="ignore").strip().splitlines()[0].replace("\\", "/")
            low = pname.lower()
            if low.endswith(".fbx"):
                all_fbx_paths.append(pname)
            elif low.endswith(".prefab"):
                all_prefab_paths.append(pname)
            elif low.endswith((".png", ".tga", ".psd")):
                all_tex_paths.append(pname)

            # 只提取主 FBX、Original & Common 贴图、以及主 prefab（不改源）
            dst: Path | None = None
            if pname == "Assets/Voidcat/Miredo/FBX/Miredo.fbx":
                dst = cfg.LOCAL_FBX_COPY
            elif pname.startswith("Assets/Voidcat/Miredo/Textures/Original/") and low.endswith(".png"):
                rel = pname[len("Assets/Voidcat/Miredo/Textures/"):]
                dst = cfg.ORIG_TEX_DIR / rel
            elif pname.startswith("Assets/Voidcat/Miredo/Textures/Common/") and low.endswith(".png"):
                rel = pname[len("Assets/Voidcat/Miredo/Textures/"):]
                dst = cfg.ORIG_TEX_DIR / rel
            elif low.endswith("/miredo.prefab") and "voidcat/miredo" in low:
                dst = cfg.LOCAL_PREFAB_COPY
                prefab_hits.append(pname)
            elif low.endswith(".prefab") and "miredo" in low and "variant" not in low and "phys" not in low:
                unity_entries_sample.append(pname)

            if dst is not None:
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = tf.extractfile(info_map["asset"]).read()
                dst.write_bytes(data)
                extracted[pname] = dst

    print(f"  FBX 列表: {all_fbx_paths}")
    print(f"  Prefab 列表 ({len(all_prefab_paths)}): {all_prefab_paths[:10]}")
    print(f"  已提取 {len(extracted)} 个文件:")
    for k, v in sorted(extracted.items()):
        print(f"    {k} -> {v.relative_to(cfg.PROJECT_ROOT)} ({v.stat().st_size:,} B)")

    assert cfg.LOCAL_FBX_COPY.is_file(), "Miredo.fbx not extracted!"
    if cfg.LOCAL_PREFAB_COPY.is_file():
        bs = parse_prefab_blendshapes(cfg.LOCAL_PREFAB_COPY)
        print("  [Miredo.prefab] 非零 BlendShapeWeights 实测:")
        for nm, nz in sorted(bs.items()):
            print(f"    {nm}: {nz}")
        (cfg.ORIG_SRC_DIR / "prefab_blendshapes.json").write_text(json.dumps(bs, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        print("  [WARN] 未找到主 Miredo.prefab，候选:", unity_entries_sample)

    # 记录 SHA-256 指纹（仅记录只读源 zip + 解包到 references 的原副本）
    sha_map = {str(cfg.SRC_ZIP_FILE): zip_sha}
    for dst in sorted(extracted.values()):
        sha_map[str(dst)] = sha256_file(dst)
    cfg.SOURCE_SHA256_JSON.write_text(json.dumps(sha_map, indent=2, ensure_ascii=False), encoding="utf-8")

    # 记录 tex 尺寸与格式
    from PIL import Image
    tex_info = {}
    for p in sorted(cfg.ORIG_TEX_DIR.rglob("*.png")):
        im = Image.open(p)
        rel = p.relative_to(cfg.ORIG_TEX_DIR).as_posix()
        tex_info[rel] = {"size": list(im.size), "mode": im.mode, "bytes": p.stat().st_size}
        print(f"  [TEX] {rel}: {im.size[0]}x{im.size[1]} {im.mode} ({p.stat().st_size/1024/1024:.2f} MB)")
    (cfg.ORIG_SRC_DIR / "tex_inventory.json").write_text(json.dumps(tex_info, indent=2, ensure_ascii=False), encoding="utf-8")

    # 调用 Blender 5.3.1 提取 FBX 数据
    extractor = cfg.SINGLE_SCRIPTS_DIR / "p0_extract_fbx_blender.py"
    if extractor.is_file():
        print("\n--- 调用 Blender 5.3.1 烘焙形态键并提取 FBX ---")
        res = subprocess.run(
            [str(cfg.BLENDER_EXE), "--background", "--python", str(extractor)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        print(res.stdout[-4000:])
        if res.returncode != 0:
            print(res.stderr[-2000:])
            raise RuntimeError(f"Blender extraction failed rc={res.returncode}")
    else:
        print("\n  [INFO] p0_extract_fbx_blender.py 尚未创建，仅完成资产解包与 prefab 核验。")


if __name__ == "__main__":
    main()
