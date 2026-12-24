# -*- coding: utf-8 -*-
"""
P0：工具链校验、只读源包锁定、纯 Python 直读 VRM 0.x (GLB) 提取与全面资产体检。

严格遵守 NoelLapislazuli_Zoey_制作规划.md P0 要求：
1. 校验 Host Python / NekoMDL 2.3.0 / Blender 5.3.1 / vpk.exe / SourceIO / 公共只读底座；
2. 绝对只读读取 cfg.SRC_ZIP_FILE（通过环境变量 NOEL_SRC_ZIP 指定），拷贝 NoelLapislazuli.vrm 至 references/ 并锁定 SHA-256；
3. 纯 Python 二进制直读 GLB（零插件污染），导出全部网格（POSITION / NORMAL / TEXCOORD_0 / JOINTS_0 / WEIGHTS_0 / indices / 全部 Morph Targets）、
   全部骨架（局部/世界矩阵、父子关系、Humanoid 映射、SecondaryAnimation 弹簧组）与全部内嵌贴图至 references/orig_src/ 与 references/orig_tex/；
4. 量化复核全部 9 大实测暗雷，输出 qa/p0_asset_audit.json 供 P1 精确消费。
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_toolchain() -> dict:
    checks = {
        "host_python": cfg.HOST_PYTHON.is_file(),
        "nekomdl_2_3_0": cfg.NEKOMDL_EXE.is_file(),
        "blender_exe": cfg.BLENDER_EXE.is_file(),
        "vpk_exe": cfg.VPK_EXE.is_file(),
        "sourceio_dir": cfg.SOURCEIO_PARENT.is_dir(),
        "official_zoey_68_ref": cfg.OFFICIAL_ZOEY_68_REF_SMD.is_file(),
        "lightwarp_anime": cfg.LIGHTWARP_ANIME_SRC.is_file(),
        "lightwarp_skin": cfg.LIGHTWARP_SKIN_SRC.is_file(),
        "src_zip_file": cfg.SRC_ZIP_FILE.is_file(),
    }
    missing = [k for k, ok in checks.items() if not ok]
    assert not missing, f"P0 Toolchain/Source missing: {missing}"

    # 验证 NekoMDL 2.3.0 可正常启动（无 0xC0000142 完整性标签故障）
    r = subprocess.run([str(cfg.NEKOMDL_EXE)], capture_output=True, text=True, timeout=15)
    assert r.returncode != 0xC0000142 and (r.stdout or r.stderr), f"nekomdl anomaly rc={r.returncode}"

    # 验证 Blender 版本
    rb = subprocess.run([str(cfg.BLENDER_EXE), "--version"], capture_output=True, text=True, timeout=15)
    assert rb.returncode == 0, f"blender --version failed: {rb.returncode}"
    checks["blender_version"] = rb.stdout.splitlines()[0].strip() if rb.stdout else "unknown"
    return checks


def extract_readonly_vrm() -> dict:
    for d in (
        cfg.REFERENCES_DIR,
        cfg.ORIG_SRC_DIR,
        cfg.ORIG_TEX_DIR,
        cfg.QA_DIR,
        cfg.SHARED_DIR,
        cfg.QC_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    zip_sha = sha256_file(cfg.SRC_ZIP_FILE)
    with zipfile.ZipFile(cfg.SRC_ZIP_FILE, "r") as zf:
        names = zf.namelist()
        assert cfg.SRC_VRM_MEMBER in names, f"Missing {cfg.SRC_VRM_MEMBER} in zip: {names}"
        vrm_bytes = zf.read(cfg.SRC_VRM_MEMBER)

    cfg.LOCAL_VRM_COPY.write_bytes(vrm_bytes)
    vrm_sha = sha256_file(cfg.LOCAL_VRM_COPY)

    sha_records = {
        str(cfg.SRC_ZIP_FILE): zip_sha,
        cfg.SRC_VRM_MEMBER: vrm_sha,
        str(cfg.LOCAL_VRM_COPY): vrm_sha,
        "vrm_bytes": len(vrm_bytes),
    }
    (cfg.REFERENCES_DIR / "source_sha256.json").write_text(
        json.dumps(sha_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return sha_records


# ---------------------------------------------------------------------------
# 纯 Python GLB / glTF 2.0 解析器
# ---------------------------------------------------------------------------
_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_NUM = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def parse_glb(vrm_path: Path) -> tuple[dict, bytes]:
    raw = vrm_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2, f"Invalid GLB header: {magic}, v={version}"
    off = 12
    gltf = None
    bin_chunk = b""
    while off < total_len:
        clen, ctype = struct.unpack_from("<I4s", raw, off)
        off += 8
        cdata = raw[off : off + clen]
        off += clen
        if ctype == b"JSON":
            gltf = json.loads(cdata.decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_chunk = cdata
    assert gltf is not None and len(bin_chunk) > 0, "Missing JSON or BIN chunk in GLB"
    return gltf, bin_chunk


def read_accessor(gltf: dict, bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    comp_dt = np.dtype(_COMP_DTYPE[acc["componentType"]]).newbyteorder("<")
    ncomp = _TYPE_NUM[acc["type"]]
    count = int(acc["count"])
    comp_size = comp_dt.itemsize

    if "bufferView" in acc:
        bv = gltf["bufferViews"][acc["bufferView"]]
        base_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride", 0))
        elem_bytes = comp_size * ncomp
        if stride == 0 or stride == elem_bytes:
            arr = np.frombuffer(bin_chunk, dtype=comp_dt, count=count * ncomp, offset=base_off).copy()
            arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr
        else:
            out = np.empty((count, ncomp), dtype=comp_dt)
            for i in range(count):
                row_off = base_off + i * stride
                out[i] = np.frombuffer(bin_chunk, dtype=comp_dt, count=ncomp, offset=row_off)
            arr = out if ncomp > 1 else out[:, 0]
    else:
        arr = np.zeros((count, ncomp) if ncomp > 1 else (count,), dtype=comp_dt)

    if "sparse" in acc:
        sp = acc["sparse"]
        sp_cnt = int(sp["count"])
        sp_idx_info = sp["indices"]
        sp_idx_bv = gltf["bufferViews"][sp_idx_info["bufferView"]]
        sp_idx_dt = np.dtype(_COMP_DTYPE[sp_idx_info["componentType"]]).newbyteorder("<")
        sp_idx_off = int(sp_idx_bv.get("byteOffset", 0)) + int(sp_idx_info.get("byteOffset", 0))
        sp_indices = np.frombuffer(bin_chunk, dtype=sp_idx_dt, count=sp_cnt, offset=sp_idx_off)

        sp_val_info = sp["values"]
        sp_val_bv = gltf["bufferViews"][sp_val_info["bufferView"]]
        sp_val_off = int(sp_val_bv.get("byteOffset", 0)) + int(sp_val_info.get("byteOffset", 0))
        sp_vals = np.frombuffer(bin_chunk, dtype=comp_dt, count=sp_cnt * ncomp, offset=sp_val_off)
        if ncomp > 1:
            sp_vals = sp_vals.reshape((sp_cnt, ncomp))
        arr[sp_indices] = sp_vals

    if acc.get("normalized", False) and np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif arr.dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
        elif arr.dtype == np.int8:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif arr.dtype == np.int16:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)

    if acc["type"] == "MAT4":
        # glTF column-major -> row-major 4x4
        arr = arr.reshape((count, 4, 4)).transpose(0, 2, 1)
    return arr


def node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4)).T
    t = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)  # glTF xyzw
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    x, y, z, w = q / max(float(np.linalg.norm(q)), 1e-12)
    R = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R * s[None, :]
    M[:3, 3] = t
    return M


def vrm_to_s1_vec(v: np.ndarray) -> np.ndarray:
    """VRM 0.x (glTF +Z forward, -X left, +Y up, meters) -> Source 1 (-Y forward, +X left, +Z up, inches).
    Matrix: S1 = (-VRM_x, +VRM_z, +VRM_y) * 39.37007874, det = +1.
    """
    m2in = cfg.METERS_TO_INCHES * cfg.MODEL_SCALE_3P
    out = np.empty_like(v, dtype=np.float64)
    out[..., 0] = -v[..., 0] * m2in
    out[..., 1] = v[..., 2] * m2in
    out[..., 2] = v[..., 1] * m2in
    return out


def vrm_to_s1_dir(n: np.ndarray) -> np.ndarray:
    out = np.empty_like(n, dtype=np.float64)
    out[..., 0] = -n[..., 0]
    out[..., 1] = n[..., 2]
    out[..., 2] = n[..., 1]
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-12)


# ---------------------------------------------------------------------------
# 导出源资产并做全面体检
# ---------------------------------------------------------------------------
def extract_and_audit_vrm(gltf: dict, bin_chunk: bytes) -> dict:
    nodes = gltf.get("nodes", [])
    n_nodes = len(nodes)
    parent_of = [-1] * n_nodes
    for pi, nd in enumerate(nodes):
        for ci in nd.get("children", []):
            parent_of[ci] = pi

    # 计算每个节点的世界矩阵（glTF 坐标系）
    world_gltf = [None] * n_nodes

    def get_world(ni: int) -> np.ndarray:
        if world_gltf[ni] is not None:
            return world_gltf[ni]
        M = node_local_matrix(nodes[ni])
        if parent_of[ni] >= 0:
            M = get_world(parent_of[ni]) @ M
        world_gltf[ni] = M
        return M

    for i in range(n_nodes):
        get_world(i)

    # 1. 提取全部内嵌贴图至 references/orig_tex/
    images = gltf.get("images", [])
    textures = gltf.get("textures", [])
    materials = gltf.get("materials", [])
    extracted_images = []
    img_arrays: dict[int, np.ndarray] = {}

    for ii, img in enumerate(images):
        bv = gltf["bufferViews"][img["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        raw_img = bin_chunk[off : off + length]
        mime = img.get("mimeType", "image/png")
        ext = ".png" if "png" in mime else ".jpg"
        raw_name = img.get("name", f"image_{ii:02d}")
        safe_name = f"img_{ii:02d}_{raw_name.replace('/', '_').replace(' ', '_')}{ext}"
        out_p = cfg.ORIG_TEX_DIR / safe_name
        out_p.write_bytes(raw_img)

        im = Image.open(io.BytesIO(raw_img))
        arr = np.array(im.convert("RGBA"), dtype=np.uint8)
        img_arrays[ii] = arr
        a = arr[:, :, 3]
        extracted_images.append({
            "index": ii,
            "name": raw_name,
            "file": safe_name,
            "mime": mime,
            "size": [im.width, im.height],
            "mode": im.mode,
            "bytes": len(raw_img),
            "alpha_min": int(a.min()),
            "alpha_max": int(a.max()),
            "alpha_zero_pct": round(float(np.mean(a == 0) * 100.0), 2),
            "alpha_semi_pct": round(float(np.mean((a > 0) & (a < 255)) * 100.0), 2),
            "alpha_full_pct": round(float(np.mean(a == 255) * 100.0), 2),
        })

    # VRM materialProperties & glTF materials 对应关系
    vrm_ext = gltf.get("extensions", {}).get("VRM", {})
    vrm_mat_props = {mp.get("name", ""): mp for mp in vrm_ext.get("materialProperties", [])}

    mat_summary = []
    for mi, m in enumerate(materials):
        mname = m.get("name", f"mat_{mi}")
        pbr = m.get("pbrMetallicRoughness", {})
        bct = pbr.get("baseColorTexture", {})
        tex_idx = bct.get("index", None)
        img_idx = textures[tex_idx]["source"] if tex_idx is not None else None
        vmp = vrm_mat_props.get(mname, {})
        mat_summary.append({
            "index": mi,
            "name": mname,
            "alphaMode": m.get("alphaMode", "OPAQUE"),
            "alphaCutoff": m.get("alphaCutoff", 0.5),
            "doubleSided": bool(m.get("doubleSided", False)),
            "baseColorFactor": pbr.get("baseColorFactor", [1, 1, 1, 1]),
            "texture_index": tex_idx,
            "image_index": img_idx,
            "image_file": extracted_images[img_idx]["file"] if img_idx is not None else None,
            "vrm_shader": vmp.get("shader", ""),
            "vrm_renderQueue": vmp.get("renderQueue", None),
            "vrm_floatProps": vmp.get("floatProperties", {}),
            "vrm_vectorProps": {k: v for k, v in vmp.get("vectorProperties", {}).items() if k in ("_Color", "_ShadeColor", "_RimColor", "_EmissionColor")},
        })

    # 2. 解析全部带 Mesh 的节点（合并各自 primitives，按原始结构保真）
    skins = gltf.get("skins", [])
    npz_payload: dict[str, np.ndarray] = {}
    meshes_meta = {}
    bone_vert_counts: Counter = Counter()
    bone_max_w: dict[str, float] = defaultdict(float)
    bone_by_mat: dict[str, Counter] = defaultdict(Counter)
    four_weight_verts_by_mesh: dict[str, int] = {}
    all_s1_pos = []

    for ni, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        mesh_idx = int(nd["mesh"])
        mesh = gltf["meshes"][mesh_idx]
        mname = nd.get("name") or mesh.get("name") or f"mesh_{mesh_idx}"
        skin_idx = nd.get("skin", None)
        skin_joints = skins[skin_idx]["joints"] if skin_idx is not None else []
        jnames = [nodes[ji].get("name", f"node_{ji}") for ji in skin_joints]
        node_M = world_gltf[ni]

        # 获取 target names
        target_names = list(mesh.get("extras", {}).get("targetNames", []))

        # 检查是否所有 primitive 共享同一套 vertex buffer（VRoid VRM 通常是共享或逐 primitive）
        prims = mesh["primitives"]
        # 逐 primitive 读取并按唯一 (pos_acc, nrm_acc, uv_acc, j_acc, w_acc) 决定是否合并或拼接
        pos_list = []
        nrm_list = []
        uv_list = []
        ji_list = []
        jw_list = []
        tri_indices_list = []
        tri_mat_list = []
        prim_mat_names = []
        morph_acc_map: dict[int, list[np.ndarray]] = defaultdict(list)

        # 检查是否共用同一顶点池
        first_attrs = prims[0]["attributes"]
        shared_vpool = all(
            p["attributes"].get("POSITION") == first_attrs.get("POSITION")
            and p["attributes"].get("NORMAL") == first_attrs.get("NORMAL")
            and p["attributes"].get("TEXCOORD_0") == first_attrs.get("TEXCOORD_0")
            and p["attributes"].get("JOINTS_0") == first_attrs.get("JOINTS_0")
            and p["attributes"].get("WEIGHTS_0") == first_attrs.get("WEIGHTS_0")
            for p in prims
        )

        if shared_vpool:
            pos = read_accessor(gltf, bin_chunk, first_attrs["POSITION"]).astype(np.float64)
            nrm = read_accessor(gltf, bin_chunk, first_attrs["NORMAL"]).astype(np.float64)
            uv = read_accessor(gltf, bin_chunk, first_attrs["TEXCOORD_0"]).astype(np.float64)
            # glTF UV origin is top-left -> Source 1 / SMD is bottom-left (1 - v)
            uv[:, 1] = 1.0 - uv[:, 1]
            jidx = read_accessor(gltf, bin_chunk, first_attrs["JOINTS_0"]).astype(np.int32)
            jwgt = read_accessor(gltf, bin_chunk, first_attrs["WEIGHTS_0"]).astype(np.float64)

            # 应用节点世界矩阵（通常单位阵，以防万一）
            if not np.allclose(node_M, np.eye(4)):
                pos = (pos @ node_M[:3, :3].T) + node_M[:3, 3]
                nrm = nrm @ np.linalg.inv(node_M[:3, :3])

            pos_s1 = vrm_to_s1_vec(pos)
            nrm_s1 = vrm_to_s1_dir(nrm)

            all_tris = []
            all_tmat = []
            for p in prims:
                mi = int(p["material"])
                mn = materials[mi].get("name", f"mat_{mi}")
                if mn not in prim_mat_names:
                    prim_mat_names.append(mn)
                local_mi = prim_mat_names.index(mn)
                idx = read_accessor(gltf, bin_chunk, p["indices"]).astype(np.int32).reshape(-1, 3)
                all_tris.append(idx)
                all_tmat.append(np.full(len(idx), local_mi, dtype=np.int32))
            tris = np.vstack(all_tris)
            tmat = np.concatenate(all_tmat)

            targets = prims[0].get("targets", [])
            if not target_names and targets:
                target_names = [f"morph_{ti:02d}" for ti in range(len(targets))]
            morph_deltas = []
            for ti, tgt in enumerate(targets):
                dp = read_accessor(gltf, bin_chunk, tgt["POSITION"]).astype(np.float64)
                if not np.allclose(node_M, np.eye(4)):
                    dp = dp @ node_M[:3, :3].T
                morph_deltas.append(vrm_to_s1_vec(dp).astype(np.float32))
        else:
            v_off = 0
            n_tgts = max((len(p.get("targets", [])) for p in prims), default=0)
            if not target_names and n_tgts:
                target_names = [f"morph_{ti:02d}" for ti in range(n_tgts)]
            for p in prims:
                attrs = p["attributes"]
                p_pos = read_accessor(gltf, bin_chunk, attrs["POSITION"]).astype(np.float64)
                p_nrm = read_accessor(gltf, bin_chunk, attrs["NORMAL"]).astype(np.float64)
                p_uv = read_accessor(gltf, bin_chunk, attrs["TEXCOORD_0"]).astype(np.float64)
                p_uv[:, 1] = 1.0 - p_uv[:, 1]
                p_ji = read_accessor(gltf, bin_chunk, attrs["JOINTS_0"]).astype(np.int32)
                p_jw = read_accessor(gltf, bin_chunk, attrs["WEIGHTS_0"]).astype(np.float64)
                if not np.allclose(node_M, np.eye(4)):
                    p_pos = (p_pos @ node_M[:3, :3].T) + node_M[:3, 3]
                    p_nrm = p_nrm @ np.linalg.inv(node_M[:3, :3])
                pos_list.append(vrm_to_s1_vec(p_pos))
                nrm_list.append(vrm_to_s1_dir(p_nrm))
                uv_list.append(p_uv)
                ji_list.append(p_ji)
                jw_list.append(p_jw)

                mi = int(p["material"])
                mn = materials[mi].get("name", f"mat_{mi}")
                if mn not in prim_mat_names:
                    prim_mat_names.append(mn)
                local_mi = prim_mat_names.index(mn)
                idx = read_accessor(gltf, bin_chunk, p["indices"]).astype(np.int32).reshape(-1, 3) + v_off
                tri_indices_list.append(idx)
                tri_mat_list.append(np.full(len(idx), local_mi, dtype=np.int32))

                ptgts = p.get("targets", [])
                for ti in range(n_tgts):
                    if ti < len(ptgts) and "POSITION" in ptgts[ti]:
                        dp = read_accessor(gltf, bin_chunk, ptgts[ti]["POSITION"]).astype(np.float64)
                        if not np.allclose(node_M, np.eye(4)):
                            dp = dp @ node_M[:3, :3].T
                        morph_acc_map[ti].append(vrm_to_s1_vec(dp).astype(np.float32))
                    else:
                        morph_acc_map[ti].append(np.zeros((len(p_pos), 3), dtype=np.float32))
                v_off += len(p_pos)

            pos_s1 = np.vstack(pos_list)
            nrm_s1 = np.vstack(nrm_list)
            uv = np.vstack(uv_list)
            jidx = np.vstack(ji_list)
            jwgt = np.vstack(jw_list)
            tris = np.vstack(tri_indices_list)
            tmat = np.concatenate(tri_mat_list)
            morph_deltas = [np.vstack(morph_acc_map[ti]) for ti in range(n_tgts)]

        # 统计 4 权重顶点
        n_active_w = np.sum(jwgt > 1e-6, axis=1)
        four_w_cnt = int(np.sum(n_active_w > 3))
        four_weight_verts_by_mesh[mname] = four_w_cnt

        # 统计骨骼权重
        for vi in range(len(pos_s1)):
            for k in range(jwgt.shape[1]):
                w = float(jwgt[vi, k])
                if w > 1e-6:
                    bn = jnames[int(jidx[vi, k])]
                    bone_vert_counts[bn] += 1
                    if w > bone_max_w[bn]:
                        bone_max_w[bn] = w

        # 按材质统计面数与骨骼
        mat_tri_counts = {}
        for lmi, mn in enumerate(prim_mat_names):
            mmask = tmat == lmi
            mat_tri_counts[mn] = int(np.sum(mmask))
            mverts = np.unique(tris[mmask].ravel())
            for vi in mverts:
                for k in range(jwgt.shape[1]):
                    if jwgt[vi, k] > 1e-6:
                        bone_by_mat[mn][jnames[int(jidx[vi, k])]] += 1

        # 检查退化面与共面重面（以 1e-4 英寸量化顶点）
        p0, p1, p2 = pos_s1[tris[:, 0]], pos_s1[tris[:, 1]], pos_s1[tris[:, 2]]
        cross = np.cross(p1 - p0, p2 - p0)
        area2 = np.linalg.norm(cross, axis=1)
        degen_cnt = int(np.sum(area2 < 1e-8))

        qpos = np.round(pos_s1 * 1e4).astype(np.int64)
        face_sig_dir: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
        same_dup = 0
        opp_dup = 0
        same_dup_by_mat: Counter = Counter()
        opp_dup_by_mat: Counter = Counter()
        for ti_idx in range(len(tris)):
            if area2[ti_idx] < 1e-8:
                continue
            a, b, c = int(tris[ti_idx, 0]), int(tris[ti_idx, 1]), int(tris[ti_idx, 2])
            qa, qb, qc = tuple(qpos[a]), tuple(qpos[b]), tuple(qpos[c])
            pts_sorted = sorted((qa, qb, qc))
            key = (pts_sorted[0], pts_sorted[1], pts_sorted[2])
            # 确定绕向符号
            if (qa, qb, qc) in ((pts_sorted[0], pts_sorted[1], pts_sorted[2]),
                                (pts_sorted[1], pts_sorted[2], pts_sorted[0]),
                                (pts_sorted[2], pts_sorted[0], pts_sorted[1])):
                winding = 1
            else:
                winding = -1
            prev = face_sig_dir[key]
            for _, pw in prev:
                if pw == winding:
                    same_dup += 1
                    same_dup_by_mat[prim_mat_names[int(tmat[ti_idx])]] += 1
                else:
                    opp_dup += 1
                    opp_dup_by_mat[prim_mat_names[int(tmat[ti_idx])]] += 1
            prev.append((ti_idx, winding))

        # Morph 体检
        morph_stats = []
        if morph_deltas:
            morph_stack = np.stack(morph_deltas, axis=0)  # (M, V, 3)
            npz_payload[f"{mname}__morph_dp"] = morph_stack
            for ti_m, tnm in enumerate(target_names):
                dn = np.linalg.norm(morph_stack[ti_m], axis=1)
                moved = int(np.sum(dn > 1e-5))
                max_d = float(dn.max()) if len(dn) else 0.0
                morph_stats.append({
                    "index": ti_m,
                    "name": tnm,
                    "moved_verts": moved,
                    "max_disp_in": round(max_d, 4),
                })

        npz_payload[f"{mname}__pos"] = pos_s1.astype(np.float32)
        npz_payload[f"{mname}__nrm"] = nrm_s1.astype(np.float32)
        npz_payload[f"{mname}__uv"] = uv.astype(np.float32)
        npz_payload[f"{mname}__jidx"] = jidx.astype(np.int32)
        npz_payload[f"{mname}__jwgt"] = jwgt.astype(np.float32)
        npz_payload[f"{mname}__tris"] = tris.astype(np.int32)
        npz_payload[f"{mname}__tmat"] = tmat.astype(np.int32)

        all_s1_pos.append(pos_s1)
        meshes_meta[mname] = {
            "node_index": ni,
            "mesh_index": mesh_idx,
            "shared_vpool": shared_vpool,
            "verts": int(len(pos_s1)),
            "tris": int(len(tris)),
            "materials": prim_mat_names,
            "mat_tri_counts": mat_tri_counts,
            "jnames": jnames,
            "four_weight_verts": four_w_cnt,
            "degenerate_tris": degen_cnt,
            "same_winding_dups": same_dup,
            "opp_winding_dups": opp_dup,
            "same_dup_by_mat": dict(same_dup_by_mat),
            "opp_dup_by_mat": dict(opp_dup_by_mat),
            "morph_names": target_names,
            "morph_stats": morph_stats,
        }

    # 3. 骨架全览（S1 英寸坐标，含 z_shift 对齐鞋底 z_min=0.02"）
    all_p = np.vstack(all_s1_pos)
    z_min_raw = float(all_p[:, 2].min())
    z_max_raw = float(all_p[:, 2].max())
    z_shift_in = cfg.SHOES_TARGET_Z_MIN - z_min_raw

    bones_meta = []
    bone_pos_s1: dict[str, list[float]] = {}
    for ni, nd in enumerate(nodes):
        bn = nd.get("name", f"node_{ni}")
        p_gltf = world_gltf[ni][:3, 3]
        p_s1 = vrm_to_s1_vec(p_gltf)
        p_s1_z = [round(float(p_s1[0]), 4), round(float(p_s1[1]), 4), round(float(p_s1[2] + z_shift_in), 4)]
        pnm = nodes[parent_of[ni]].get("name", f"node_{parent_of[ni]}") if parent_of[ni] >= 0 else None
        bones_meta.append({
            "node_index": ni,
            "name": bn,
            "parent": pnm,
            "parent_index": parent_of[ni],
            "pos_s1_in": p_s1_z,
            "verts": int(bone_vert_counts.get(bn, 0)),
            "max_w": round(float(bone_max_w.get(bn, 0.0)), 4),
        })
        bone_pos_s1[bn] = p_s1_z

    # 检查 Body_00_SKIN 透明裁边顶
    body_skin_alpha_report = {}
    if "Body" in meshes_meta:
        b_meta = meshes_meta["Body"]
        b_pos = npz_payload["Body__pos"].astype(np.float64).copy()
        b_pos[:, 2] += z_shift_in
        b_uv = npz_payload["Body__uv"].astype(np.float64)
        b_tris = npz_payload["Body__tris"]
        b_tmat = npz_payload["Body__tmat"]
        for lmi, mn in enumerate(b_meta["materials"]):
            if "SKIN" in mn.upper():
                m_entry = next((m for m in mat_summary if m["name"] == mn), None)
                if m_entry and m_entry["image_index"] is not None:
                    arr = img_arrays[m_entry["image_index"]]
                    H, W, _ = arr.shape
                    mmask = b_tmat == lmi
                    mtris = b_tris[mmask]
                    mverts = np.unique(mtris.ravel())
                    u = np.mod(b_uv[mverts, 0], 1.0)
                    v = np.mod(b_uv[mverts, 1], 1.0)
                    px = np.clip(np.round(u * (W - 1)).astype(int), 0, W - 1)
                    py = np.clip(np.round((1.0 - v) * (H - 1)).astype(int), 0, H - 1)
                    va = arr[py, px, 3]
                    trans_v = mverts[va < 128]
                    # 统计三顶全透明三角面
                    u_all = np.mod(b_uv[:, 0], 1.0)
                    v_all = np.mod(b_uv[:, 1], 1.0)
                    px_all = np.clip(np.round(u_all * (W - 1)).astype(int), 0, W - 1)
                    py_all = np.clip(np.round((1.0 - v_all) * (H - 1)).astype(int), 0, H - 1)
                    a_all = arr[py_all, px_all, 3]
                    tri_a = a_all[mtris]
                    tri_all_trans = int(np.sum(np.all(tri_a < 128, axis=1)))
                    tri_any_trans = int(np.sum(np.any(tri_a < 128, axis=1)))
                    body_skin_alpha_report[mn] = {
                        "total_verts": int(len(mverts)),
                        "total_tris": int(len(mtris)),
                        "verts_alpha_lt_128": int(len(trans_v)),
                        "tris_all3_alpha_lt_128": tri_all_trans,
                        "tris_any_alpha_lt_128": tri_any_trans,
                        "trans_z_range": [round(float(b_pos[trans_v, 2].min()), 3), round(float(b_pos[trans_v, 2].max()), 3)] if len(trans_v) else None,
                        "trans_x_range": [round(float(b_pos[trans_v, 0].min()), 3), round(float(b_pos[trans_v, 0].max()), 3)] if len(trans_v) else None,
                    }

    # 统计全部 0 权重骨 & CoatSkirt 骨 & Hair 链
    zero_w_bones = [b["name"] for b in bones_meta if b["verts"] == 0 and b["name"].startswith("J_")]
    active_j_bones = [b["name"] for b in bones_meta if b["verts"] > 0 and b["name"].startswith("J_")]
    hair_chains = defaultdict(list)
    for b in bones_meta:
        if "Hair" in b["name"] and b["name"].startswith("J_Sec_"):
            # e.g. J_Sec_Hair1_01 -> chain_id = "01"
            parts = b["name"].split("_")
            cid = parts[-1]
            hair_chains[cid].append(b)

    # 关键解剖统计
    def _p(bn: str):
        return np.array(bone_pos_s1[bn], dtype=np.float64) if bn in bone_pos_s1 else None

    anatomy = {
        "z_min_raw_in": round(z_min_raw, 4),
        "z_max_raw_in": round(z_max_raw, 4),
        "z_shift_in": round(z_shift_in, 4),
        "total_height_in": round(z_max_raw - z_min_raw, 4),
    }
    if _p("J_Bip_L_UpperLeg") is not None and _p("J_Bip_R_UpperLeg") is not None:
        th_mid = 0.5 * (_p("J_Bip_L_UpperLeg") + _p("J_Bip_R_UpperLeg"))
        anatomy["thigh_mid_s1_in"] = np.round(th_mid, 4).tolist()
    if _p("J_Bip_C_Hips") is not None:
        anatomy["hips_s1_in"] = np.round(_p("J_Bip_C_Hips"), 4).tolist()
    if _p("J_Bip_C_Chest") is not None:
        anatomy["chest_s1_in"] = np.round(_p("J_Bip_C_Chest"), 4).tolist()
    if _p("J_Bip_C_Neck") is not None:
        anatomy["neck_s1_in"] = np.round(_p("J_Bip_C_Neck"), 4).tolist()
    if _p("J_Bip_C_Head") is not None:
        anatomy["head_s1_in"] = np.round(_p("J_Bip_C_Head"), 4).tolist()
    if _p("J_Adj_L_FaceEye") is not None and _p("J_Adj_R_FaceEye") is not None:
        el, er = _p("J_Adj_L_FaceEye"), _p("J_Adj_R_FaceEye")
        anatomy["eye_z_in"] = round(float(0.5 * (el[2] + er[2])), 4)
        anatomy["eye_y_in"] = round(float(0.5 * (el[1] + er[1])), 4)
    if _p("J_Bip_L_UpperArm") is not None and _p("J_Bip_L_LowerArm") is not None:
        ua, la = _p("J_Bip_L_UpperArm"), _p("J_Bip_L_LowerArm")
        v = la - ua
        anatomy["arm_drop_deg_l"] = round(math.degrees(math.atan2(-v[2], abs(v[0]))), 3)
        anatomy["upperarm_len_in"] = round(float(np.linalg.norm(v)), 4)
    if _p("J_Bip_L_LowerArm") is not None and _p("J_Bip_L_Hand") is not None:
        anatomy["forearm_len_in"] = round(float(np.linalg.norm(_p("J_Bip_L_Hand") - _p("J_Bip_L_LowerArm"))), 4)
    if _p("J_Bip_L_Shoulder") is not None and _p("J_Bip_L_UpperArm") is not None:
        sh, ua = _p("J_Bip_L_Shoulder"), _p("J_Bip_L_UpperArm")
        anatomy["clav_x_in"] = round(float(sh[0]), 4)
        anatomy["ua_x_in"] = round(float(ua[0]), 4)
        anatomy["clav_lever_in"] = round(float(np.linalg.norm(ua - sh)), 4)
        anatomy["clav_dz_in"] = round(float(ua[2] - sh[2]), 4)
    if _p("J_Bip_L_UpperLeg") is not None and _p("J_Bip_L_LowerLeg") is not None and _p("J_Bip_L_Foot") is not None:
        th, ca, ft = _p("J_Bip_L_UpperLeg"), _p("J_Bip_L_LowerLeg"), _p("J_Bip_L_Foot")
        anatomy["thigh_len_in"] = round(float(np.linalg.norm(ca - th)), 4)
        anatomy["calf_len_in"] = round(float(np.linalg.norm(ft - ca)), 4)
        anatomy["foot_z_in"] = round(float(ft[2]), 4)

    # 保存 NPZ 和 Meta JSON
    out_npz = cfg.ORIG_SRC_DIR / "noel_data.npz"
    out_meta = cfg.ORIG_SRC_DIR / "noel_meta.json"
    np.savez_compressed(out_npz, **npz_payload)

    meta_obj = {
        "z_shift_in": z_shift_in,
        "anatomy": anatomy,
        "images": extracted_images,
        "materials": mat_summary,
        "meshes": meshes_meta,
        "bones": bones_meta,
        "vrm_humanoid": vrm_ext.get("humanoid", {}),
        "vrm_blendShapeMaster": vrm_ext.get("blendShapeMaster", {}),
        "vrm_secondaryAnimation": vrm_ext.get("secondaryAnimation", {}),
        "body_skin_alpha_report": body_skin_alpha_report,
        "zero_w_j_bones_count": len(zero_w_bones),
        "active_j_bones_count": len(active_j_bones),
        "zero_w_j_bones": zero_w_bones,
        "bone_by_mat": {k: dict(v.most_common()) for k, v in bone_by_mat.items()},
        "hair_chains_summary": {
            cid: {
                "count": len(blist),
                "names": [b["name"] for b in blist],
                "verts": [b["verts"] for b in blist],
                "total_len_in": round(
                    sum(
                        float(np.linalg.norm(np.array(blist[k]["pos_s1_in"]) - np.array(blist[k - 1]["pos_s1_in"])))
                        for k in range(1, len(blist))
                    ),
                    3,
                ) if len(blist) > 1 else 0.0,
            }
            for cid, blist in sorted(hair_chains.items())
        },
    }
    out_meta.write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_obj


def main() -> None:
    print("=== [P0] NoelLapislazuli VRM Setup & Read-Only Asset Audit ===")
    tc = verify_toolchain()
    print(f"  Toolchain checks: ALL PASSED ({tc['blender_version']})")

    sha = extract_readonly_vrm()
    print(f"  Read-only VRM extracted: {sha['vrm_bytes']:,} B, sha256={sha[cfg.SRC_VRM_MEMBER][:16]}...")

    gltf, bin_chunk = parse_glb(cfg.LOCAL_VRM_COPY)
    meta = extract_and_audit_vrm(gltf, bin_chunk)

    audit_summary = {
        "toolchain": tc,
        "sha256": sha,
        "anatomy": meta["anatomy"],
        "images_count": len(meta["images"]),
        "materials_count": len(meta["materials"]),
        "materials": [
            {
                "index": m["index"],
                "name": m["name"],
                "alphaMode": m["alphaMode"],
                "doubleSided": m["doubleSided"],
                "image_file": m["image_file"],
            }
            for m in meta["materials"]
        ],
        "meshes": {
            mn: {
                "verts": mi["verts"],
                "tris": mi["tris"],
                "materials": mi["materials"],
                "mat_tri_counts": mi["mat_tri_counts"],
                "four_weight_verts": mi["four_weight_verts"],
                "degenerate_tris": mi["degenerate_tris"],
                "same_winding_dups": mi["same_winding_dups"],
                "opp_winding_dups": mi["opp_winding_dups"],
                "same_dup_by_mat": mi["same_dup_by_mat"],
                "opp_dup_by_mat": mi["opp_dup_by_mat"],
                "morphs_count": len(mi["morph_names"]),
            }
            for mn, mi in meta["meshes"].items()
        },
        "body_skin_alpha_report": meta["body_skin_alpha_report"],
        "zero_w_j_bones_count": meta["zero_w_j_bones_count"],
        "active_j_bones_count": meta["active_j_bones_count"],
        "hair_chains_summary": meta["hair_chains_summary"],
    }
    out_audit = cfg.QA_DIR / "p0_asset_audit.json"
    out_audit.write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    an = meta["anatomy"]
    tot_v = sum(m["verts"] for m in meta["meshes"].values())
    tot_t = sum(m["tris"] for m in meta["meshes"].values())
    print(f"  Meshes: {list(meta['meshes'].keys())} | Total verts={tot_v:,}, tris={tot_t:,}")
    print(f"  Materials={len(meta['materials'])}, Images={len(meta['images'])}")
    print(f"  J_ bones: active={meta['active_j_bones_count']}, zero_w={meta['zero_w_j_bones_count']}")
    print(
        f"  Anatomy @ 1.00x: height={an['total_height_in']}\", eye_z={an.get('eye_z_in')}\", "
        f"arm_drop_l={an.get('arm_drop_deg_l')}°, clav_lever={an.get('clav_lever_in')}\", "
        f"clav_dz={an.get('clav_dz_in')}\", foot_z={an.get('foot_z_in')}\""
    )
    for mn, mi in meta["meshes"].items():
        print(
            f"    [{mn}] v={mi['verts']:,}, t={mi['tris']:,}, 4w={mi['four_weight_verts']:,}, "
            f"degen={mi['degenerate_tris']}, same_dup={mi['same_winding_dups']}, opp_dup={mi['opp_winding_dups']}, "
            f"morphs={len(mi['morph_names'])}"
        )
    print(f"  Body skin alpha report: {meta['body_skin_alpha_report']}")
    print(f"  P0 audit written -> {out_audit}")


if __name__ == "__main__":
    main()
