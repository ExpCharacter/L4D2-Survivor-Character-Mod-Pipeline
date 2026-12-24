# -*- coding: utf-8 -*-
"""
P0 工程建基、工具链校验、只读源 ZIP 解压、纯 Python PMX 二进制直读与暗雷深度审计：
1. 校验全部固定工具链与只读源资产；
2. 正确按 GBK 编码从只读源 ZIP 解压至 references/orig_raw/（绝不修改源 ZIP）；
3. 纯 Python 二进制直读 涂山小玉.pmx（MODEL_SCALE_3P=1.00，自动验证 S1 外向绕序），
   保存 references/orig_src/orig_xiaoyu_meta.json + orig_xiaoyu_data.npz；
4. 只读拷贝源 textures/、extra/、spa/ 至 references/orig_tex/；
5. 从 dev/shared/ 同步公共 QC 模板（含 arms_bonemerge_59.qci）、Zoey 方案 A2 animation_zoey.qci
   与 animation_teenangst_light.qci、anims/、teenangst_light_anims/（严禁改动 dev/shared/）；
6. 记录源 ZIP SHA-256 与游戏目录只读基线 references/p0_baseline.json；
7. 深度审计 41 材质（含 [30] 不透明/半透精确切分）、骨骼命名与 Morph 清单 -> qa/single/p0_asset_audit.json。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _Buf:
    def __init__(self, data: bytes):
        self.d = data
        self.o = 0

    def read(self, fmt: str):
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, self.d, self.o)
        self.o += sz
        return val

    def text(self, enc: str) -> str:
        (n,) = self.read("<i")
        raw = self.d[self.o : self.o + n]
        self.o += n
        return raw.decode(enc, errors="replace")

    def idx(self, sz: int, unsigned: bool = False) -> int:
        if sz == 1:
            return self.read("<B" if unsigned else "<b")[0]
        if sz == 2:
            return self.read("<H" if unsigned else "<h")[0]
        if sz == 4:
            return self.read("<I" if unsigned else "<i")[0]
        raise ValueError(f"Unsupported PMX index size: {sz}")


def mmd_pos_to_s1(p_mmd: np.ndarray, scale: float) -> np.ndarray:
    """MMD (X=left+, Y=up+, Z=back+) -> Source 1 (X=left+, Y=back+, Z=up+)."""
    out = np.empty_like(p_mmd, dtype=np.float64)
    out[..., 0] = p_mmd[..., 0] * scale
    out[..., 1] = p_mmd[..., 2] * scale
    out[..., 2] = p_mmd[..., 1] * scale
    return out


def mmd_vec_to_s1(v_mmd: np.ndarray) -> np.ndarray:
    out = np.empty_like(v_mmd, dtype=np.float64)
    out[..., 0] = v_mmd[..., 0]
    out[..., 1] = v_mmd[..., 2]
    out[..., 2] = v_mmd[..., 1]
    return out


def extract_zip_gbk_safe(zip_path: Path, dst_root: Path) -> list[str]:
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if not (info.flag_bits & 0x800):
                try:
                    name = info.filename.encode("cp437").decode("gbk")
                except Exception:
                    pass
            rel = Path(name)
            # 安全检查防路径穿越
            assert not rel.is_absolute() and ".." not in rel.parts, f"Unsafe zip entry: {name!r}"
            target = dst_root / rel
            if info.is_dir() or name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            extracted.append(rel.as_posix())
    return extracted


def parse_pmx_binary(pmx_path: Path, scale: float) -> tuple[dict, dict[str, np.ndarray]]:
    data = pmx_path.read_bytes()
    b = _Buf(data)
    sig = b.d[:4]
    b.o = 4
    assert sig == b"PMX ", f"Invalid PMX signature: {sig!r}"
    (ver,) = b.read("<f")
    (gcnt,) = b.read("<B")
    gl = b.read(f"<{gcnt}B")
    enc = "utf-16-le" if gl[0] == 0 else "utf-8"
    add_uv, v_sz, t_sz, m_sz, b_sz, mo_sz, r_sz = gl[1:8]

    name_jp = b.text(enc)
    name_en = b.text(enc)
    comment_jp = b.text(enc)
    comment_en = b.text(enc)

    # 1. Vertices
    (nv,) = b.read("<i")
    pos_mmd = np.empty((nv, 3), dtype=np.float64)
    nrm_mmd = np.empty((nv, 3), dtype=np.float64)
    uv_gl = np.empty((nv, 2), dtype=np.float64)
    bi = np.full((nv, 4), -1, dtype=np.int32)
    bw = np.zeros((nv, 4), dtype=np.float64)
    wtypes = np.empty(nv, dtype=np.uint8)

    for i in range(nv):
        px, py, pz, nx, ny, nz, u, v = b.read("<8f")
        pos_mmd[i] = (px, py, pz)
        nrm_mmd[i] = (nx, ny, nz)
        uv_gl[i] = (u, 1.0 - v)  # PMX top-down V -> SMD/OpenGL bottom-up V
        if add_uv > 0:
            b.o += 16 * add_uv
        (wt,) = b.read("<B")
        wtypes[i] = wt
        if wt == 0:  # BDEF1
            bi[i, 0] = b.idx(b_sz)
            bw[i, 0] = 1.0
        elif wt == 1:  # BDEF2
            b0, b1 = b.idx(b_sz), b.idx(b_sz)
            (w0,) = b.read("<f")
            bi[i, :2] = (b0, b1)
            bw[i, :2] = (w0, 1.0 - w0)
        elif wt in (2, 4):  # BDEF4 / QDEF
            b0, b1, b2, b3 = b.idx(b_sz), b.idx(b_sz), b.idx(b_sz), b.idx(b_sz)
            w0, w1, w2, w3 = b.read("<4f")
            bi[i] = (b0, b1, b2, b3)
            bw[i] = (w0, w1, w2, w3)
        elif wt == 3:  # SDEF
            b0, b1 = b.idx(b_sz), b.idx(b_sz)
            (w0,) = b.read("<f")
            b.o += 36  # SDEF C, R0, R1
            bi[i, :2] = (b0, b1)
            bw[i, :2] = (w0, 1.0 - w0)
        else:
            raise ValueError(f"Unknown PMX weight type {wt} at v={i}")
        b.o += 4  # edge scale

    pos_s1 = mmd_pos_to_s1(pos_mmd, scale)
    nrm_s1 = mmd_vec_to_s1(nrm_mmd)
    nlen = np.linalg.norm(nrm_s1, axis=1, keepdims=True)
    nrm_s1 = np.where(nlen > 1e-8, nrm_s1 / np.maximum(nlen, 1e-8), np.array([0.0, -1.0, 0.0]))

    # 2. Faces & automatic winding check
    (ni,) = b.read("<i")
    assert ni % 3 == 0
    nf = ni // 3
    fmt_v = {1: "B", 2: "H", 4: "I"}[v_sz]
    tris = np.frombuffer(b.d, dtype="<" + fmt_v, count=ni, offset=b.o).astype(np.int32).reshape(nf, 3).copy()
    b.o += ni * v_sz

    e1 = pos_s1[tris[:, 1]] - pos_s1[tris[:, 0]]
    e2 = pos_s1[tris[:, 2]] - pos_s1[tris[:, 0]]
    fn = np.cross(e1, e2)
    vn = nrm_s1[tris[:, 0]] + nrm_s1[tris[:, 1]] + nrm_s1[tris[:, 2]]
    dot_mean = float(np.mean(np.sum(fn * vn, axis=1)))
    flipped_winding = False
    if dot_mean < 0.0:
        tris = tris[:, [0, 2, 1]].copy()
        flipped_winding = True
        e1 = pos_s1[tris[:, 1]] - pos_s1[tris[:, 0]]
        e2 = pos_s1[tris[:, 2]] - pos_s1[tris[:, 0]]
        dot_after = float(np.mean(np.sum(np.cross(e1, e2) * vn, axis=1)))
        assert dot_after > 0.0, f"Winding still negative after flip: {dot_after}"
    else:
        dot_after = dot_mean

    # 3. Textures
    (nt,) = b.read("<i")
    textures = [b.text(enc) for _ in range(nt)]

    # 4. Materials
    (nm,) = b.read("<i")
    materials = []
    tri_mat_idx = np.empty(nf, dtype=np.int32)
    t_off = 0
    for mi in range(nm):
        m_jp = b.text(enc)
        m_en = b.text(enc)
        diff = b.read("<4f")
        spec = b.read("<3f")
        (spec_p,) = b.read("<f")
        amb = b.read("<3f")
        (draw_flags,) = b.read("<B")
        _edge_col = b.read("<4f")
        (_edge_sz,) = b.read("<f")
        tex_i = b.idx(t_sz)
        sph_i = b.idx(t_sz)
        (sph_mode,) = b.read("<B")
        (toon_flag,) = b.read("<B")
        if toon_flag == 0:
            _toon_i = b.idx(t_sz)
        else:
            b.read("<B")
        memo = b.text(enc)
        (m_nidx,) = b.read("<i")
        assert m_nidx % 3 == 0
        m_nf = m_nidx // 3
        tri_mat_idx[t_off : t_off + m_nf] = mi
        t_off += m_nf
        materials.append({
            "index": mi,
            "name_jp": m_jp,
            "name_en": m_en,
            "diffuse": [round(float(x), 4) for x in diff],
            "specular": [round(float(x), 4) for x in spec],
            "spec_power": round(float(spec_p), 4),
            "ambient": [round(float(x), 4) for x in amb],
            "double_sided": bool(draw_flags & 0x01),
            "tex_idx": int(tex_i),
            "tex_path": textures[tex_i].replace("\\", "/") if 0 <= tex_i < len(textures) else None,
            "sph_idx": int(sph_i),
            "sph_mode": int(sph_mode),
            "tri_count": int(m_nf),
            "memo": memo,
        })
    assert t_off == nf

    # 5. Bones
    (nb,) = b.read("<i")
    bones = []
    for i in range(nb):
        bn_jp = b.text(enc)
        bn_en = b.text(enc)
        bx, by, bz = b.read("<3f")
        par = b.idx(b_sz)
        (layer,) = b.read("<i")
        (flags,) = b.read("<H")
        tail_bone = -1
        tail_off = None
        if flags & 0x0001:
            tail_bone = b.idx(b_sz)
        else:
            tail_off = list(b.read("<3f"))
        inh_par = -1
        inh_rate = 0.0
        if flags & (0x0100 | 0x0200):
            inh_par = b.idx(b_sz)
            inh_rate = float(b.read("<f")[0])
        if flags & 0x0400:
            b.read("<3f")
        if flags & 0x0800:
            b.read("<6f")
        if flags & 0x2000:
            b.read("<i")
        if flags & 0x0020:
            _ik_tgt = b.idx(b_sz)
            _ik_loop, _ik_ang = b.read("<if")
            (_ik_cnt,) = b.read("<i")
            for _ in range(_ik_cnt):
                _lk_b = b.idx(b_sz)
                (lk_lim,) = b.read("<B")
                if lk_lim:
                    b.read("<6f")
        p_s1 = [float(bx) * scale, float(bz) * scale, float(by) * scale]
        bones.append({
            "index": i,
            "name_jp": bn_jp,
            "name_en": bn_en,
            "pos_mmd": [float(bx), float(by), float(bz)],
            "pos_s1": p_s1,
            "parent": int(par),
            "layer": int(layer),
            "flags": int(flags),
            "tail_bone": int(tail_bone),
            "tail_off": tail_off,
            "inh_par": int(inh_par),
            "inh_rate": round(inh_rate, 6),
        })

    # 6. Morphs (Vertex + Group + Bone)
    (nmo,) = b.read("<i")
    morphs = []
    morph_vids_list = []
    morph_deltas_list = []
    morph_offsets = [0]
    for i in range(nmo):
        mo_jp = b.text(enc)
        mo_en = b.text(enc)
        (panel, mtype, cnt) = b.read("<BBi")
        vids = []
        dels = []
        group_items = None
        bone_items = None
        if mtype == 0:  # Group
            group_items = []
            for _ in range(cnt):
                sub_mi = b.idx(mo_sz)
                (fac,) = b.read("<f")
                group_items.append({"morph_idx": int(sub_mi), "factor": round(float(fac), 6)})
        elif mtype == 1:  # Vertex
            for _ in range(cnt):
                vi = b.idx(v_sz, True)
                dx, dy, dz = b.read("<3f")
                vids.append(vi)
                dels.append((dx * scale, dz * scale, dy * scale))
        elif mtype == 2:  # Bone
            bone_items = []
            for _ in range(cnt):
                b_idx = b.idx(b_sz)
                tx, ty, tz, qx, qy, qz, qw = b.read("<7f")
                bone_items.append({
                    "bone_idx": int(b_idx),
                    "bone_name": bones[b_idx]["name_jp"] if 0 <= b_idx < len(bones) else "",
                    "trans_mmd": [float(tx), float(ty), float(tz)],
                    "trans_s1": [float(tx) * scale, float(tz) * scale, float(ty) * scale],
                    "quat_mmd": [float(qx), float(qy), float(qz), float(qw)],
                })
        elif mtype in (3, 4, 5, 6, 7):  # UV
            for _ in range(cnt):
                b.idx(v_sz, True)
                b.read("<4f")
        elif mtype == 8:  # Material
            for _ in range(cnt):
                b.idx(m_sz)
                b.read("<B4f3ff3f4ff4f4f4f")
        else:
            raise ValueError(f"Unsupported morph type {mtype} at morph {i}")

        if mtype == 1 and vids:
            morph_vids_list.append(np.array(vids, dtype=np.int32))
            morph_deltas_list.append(np.array(dels, dtype=np.float32))
            morph_offsets.append(morph_offsets[-1] + len(vids))
        else:
            morph_offsets.append(morph_offsets[-1])

        mo_entry = {
            "index": i,
            "name_jp": mo_jp,
            "name_en": mo_en,
            "panel": int(panel),
            "type": int(mtype),
            "count": int(cnt),
        }
        if group_items is not None:
            mo_entry["group_items"] = group_items
        if bone_items is not None:
            mo_entry["bone_items"] = bone_items
        morphs.append(mo_entry)

    m_vids_cat = np.concatenate(morph_vids_list) if morph_vids_list else np.zeros((0,), dtype=np.int32)
    m_dels_cat = np.concatenate(morph_deltas_list) if morph_deltas_list else np.zeros((0, 3), dtype=np.float32)

    meta = {
        "pmx_version": float(ver),
        "name_jp": name_jp,
        "name_en": name_en,
        "comment_jp": comment_jp,
        "scale_in_per_mmd": float(scale),
        "verts": int(nv),
        "tris": int(nf),
        "winding_flipped_for_s1": flipped_winding,
        "winding_dot_before": round(dot_mean, 6),
        "winding_dot_after": round(dot_after, 6),
        "weight_type_counts": {int(k): int(v) for k, v in Counter(wtypes.tolist()).items()},
        "textures": textures,
        "materials": materials,
        "bones": bones,
        "morphs": morphs,
    }
    npz_data = {
        "pos_s1": pos_s1,
        "nrm_s1": nrm_s1,
        "uv_gl": uv_gl,
        "bi": bi,
        "bw": bw,
        "tris": tris,
        "tri_mat_idx": tri_mat_idx,
        "morph_offsets": np.array(morph_offsets, dtype=np.int32),
        "morph_vids": m_vids_cat,
        "morph_deltas_s1": m_dels_cat,
    }
    return meta, npz_data


def run_asset_audit(meta: dict, npz_data: dict[str, np.ndarray]) -> dict:
    pos = npz_data["pos_s1"]
    uv_gl = npz_data["uv_gl"]
    bi = npz_data["bi"]
    bw = npz_data["bw"]
    tris = npz_data["tris"]
    tmat = npz_data["tri_mat_idx"]
    bones = meta["bones"]
    mats = meta["materials"]

    used_verts = np.zeros(len(pos), dtype=bool)
    used_verts[tris.reshape(-1)] = True
    ref_v = np.where(used_verts)[0]

    nz_counts: dict[int, int] = defaultdict(int)
    for k in range(4):
        mask = (bi[ref_v, k] >= 0) & (bw[ref_v, k] > 1e-6)
        for b_id in bi[ref_v[mask], k].tolist():
            nz_counts[b_id] += 1

    eff_w = np.where(bi >= 0, bw, -1.0)
    top_k = np.argmax(eff_w, axis=1)
    v_main_b = bi[np.arange(len(pos)), top_k]

    tex_alpha_cache: dict[str, np.ndarray] = {}
    mat_audit = []
    mat30_split_detail = {}

    for m in mats:
        mi = m["index"]
        f_idx = np.where(tmat == mi)[0]
        vu = np.unique(tris[f_idx]) if len(f_idx) > 0 else np.array([], dtype=np.int32)
        p = pos[vu] if len(vu) > 0 else np.zeros((1, 3))
        bc = Counter(v_main_b[vu].tolist()) if len(vu) > 0 else Counter()
        top_bones = [
            {"idx": int(b_id), "name": bones[b_id]["name_jp"] if 0 <= b_id < len(bones) else "NONE", "verts": int(c)}
            for b_id, c in bc.most_common(4)
        ]

        tp = m["tex_path"]
        a_stat = {"mode": "opaque", "tri_opaque": len(f_idx), "tri_semi": 0}
        if tp and (cfg.ORIG_TEX_DIR / tp).is_file():
            if tp not in tex_alpha_cache:
                im = Image.open(cfg.ORIG_TEX_DIR / tp).convert("RGBA")
                tex_alpha_cache[tp] = np.array(im)[:, :, 3]
            aa = tex_alpha_cache[tp]
            H, W = aa.shape
            # 采样每个三角形的 3 个顶点与重心 UV 的 Alpha
            ft = tris[f_idx]
            uv_t = uv_gl[ft]  # (nf_m, 3, 2)
            uv_c = uv_t.mean(axis=1, keepdims=True)
            uv_all = np.concatenate([uv_t, uv_c], axis=1)  # (nf_m, 4, 2)
            u = np.mod(uv_all[..., 0], 1.0)
            v_top = np.mod(1.0 - uv_all[..., 1], 1.0)
            ix = np.clip((u * (W - 1) + 0.5).astype(int), 0, W - 1)
            iy = np.clip((v_top * (H - 1) + 0.5).astype(int), 0, H - 1)
            tri_a = aa[iy, ix]  # (nf_m, 4)
            tri_a_min = tri_a.min(axis=1)
            tri_a_mean = tri_a.mean(axis=1)
            semi_mask = tri_a_mean < 250.0
            a_stat = {
                "tex": tp,
                "tex_size": [int(W), int(H)],
                "alpha_min": int(tri_a.min()),
                "alpha_max": int(tri_a.max()),
                "tri_opaque": int(np.sum(~semi_mask)),
                "tri_semi": int(np.sum(semi_mask)),
                "tri_semi_by_min250": int(np.sum(tri_a_min < 250)),
            }
            if mi == cfg.MAT30_INDEX:
                # 细查 [30] 连通块与 Alpha 分布
                mat30_split_detail = {
                    "total_tris": int(len(f_idx)),
                    "by_mean_lt_250": {"opaque": int(np.sum(~semi_mask)), "semi": int(np.sum(semi_mask))},
                    "by_min_lt_250": {"opaque": int(np.sum(tri_a_min >= 250)), "semi": int(np.sum(tri_a_min < 250))},
                    "by_centroid_lt_250": {"opaque": int(np.sum(tri_a[:, 3] >= 250)), "semi": int(np.sum(tri_a[:, 3] < 250))},
                    "mean_alpha_hist": {
                        "==255": int(np.sum(tri_a_mean >= 254.9)),
                        "200..254": int(np.sum((tri_a_mean >= 200) & (tri_a_mean < 254.9))),
                        "50..199": int(np.sum((tri_a_mean >= 50) & (tri_a_mean < 200))),
                        "<50": int(np.sum(tri_a_mean < 50)),
                    },
                }

        mat_audit.append({
            "index": mi,
            "name_jp": m["name_jp"],
            "tris": int(len(f_idx)),
            "verts": int(len(vu)),
            "double_sided": m["double_sided"],
            "tex_path": tp,
            "bbox_min": [round(float(x), 3) for x in p.min(axis=0)],
            "bbox_max": [round(float(x), 3) for x in p.max(axis=0)],
            "alpha": a_stat,
            "top_bones": top_bones,
        })

    # 骨骼汇总（含权重顶点统计）
    bone_summary = []
    for b in bones:
        bi_idx = b["index"]
        bone_summary.append({
            "index": bi_idx,
            "name_jp": b["name_jp"],
            "parent": b["parent"],
            "pos_s1": [round(x, 4) for x in b["pos_s1"]],
            "weighted_verts": int(nz_counts.get(bi_idx, 0)),
        })

    return {
        "verts": int(len(pos)),
        "orphan_verts": int(np.sum(~used_verts)),
        "raw_tris": int(len(tris)),
        "kept_tris": int(np.sum(~np.isin(tmat, sorted(cfg.DROP_PMX_MATS)))),
        "bbox_min_s1": [round(float(x), 4) for x in pos[ref_v].min(axis=0)],
        "bbox_max_s1": [round(float(x), 4) for x in pos[ref_v].max(axis=0)],
        "mat30_split_detail": mat30_split_detail,
        "materials": mat_audit,
        "weighted_bone_count": int(sum(1 for x in bone_summary if x["weighted_verts"] > 0)),
        "total_bone_count": len(bones),
        "morph_count": len(meta["morphs"]),
        "morphs_brief": [
            {"index": m["index"], "name_jp": m["name_jp"], "type": m["type"], "count": m["count"]}
            for m in meta["morphs"]
        ],
    }


def main() -> None:
    print("=== [P0] Verifying Fixed Toolchain & Readonly Source ===")
    for label, p in (
        ("HOST_PYTHON", cfg.HOST_PYTHON),
        ("NEKOMDL_EXE", cfg.NEKOMDL_EXE),
        ("BLENDER_EXE", cfg.BLENDER_EXE),
        ("VPK_EXE", cfg.VPK_EXE),
        ("SRC_ZIP_PATH", cfg.SRC_ZIP_PATH),
        ("ZOEY_OFFICIAL_68_REF_SMD", cfg.ZOEY_OFFICIAL_68_REF_SMD),
        ("ZOEY_OFFICIAL_PHYSICS_SMD", cfg.ZOEY_OFFICIAL_PHYSICS_SMD),
        ("ARMS_BONEMERGE_59_QCI_SRC", cfg.ARMS_BONEMERGE_59_QCI_SRC),
        ("LIGHTWARP_ANIME_SRC", cfg.LIGHTWARP_ANIME_SRC),
        ("BUNNY_FACE_REF_PNG", cfg.BUNNY_FACE_REF_PNG),
    ):
        assert p.is_file(), f"Missing {label}: {p}"
        print(f"  OK {label}: {p}")

    for d in (
        cfg.ORIG_RAW_DIR,
        cfg.ORIG_SRC_DIR,
        cfg.ORIG_TEX_DIR,
        cfg.SHARED_DIR,
        cfg.QC_DIR,
        cfg.QA_SINGLE_DIR,
        cfg.ROLLBACK_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extract readonly source ZIP into references/orig_raw/
    print(f"\n=== [P0] Extracting Readonly Source ZIP -> {cfg.ORIG_RAW_DIR} ===")
    extracted = extract_zip_gbk_safe(cfg.SRC_ZIP_PATH, cfg.ORIG_RAW_DIR)
    assert cfg.ORIG_PMX_PATH.is_file(), f"PMX not found after extract: {cfg.ORIG_PMX_PATH}"
    print(f"  Extracted {len(extracted)} files; PMX={cfg.ORIG_PMX_PATH.name}")

    # 2. Copy textures/, extra/, spa/ into references/orig_tex/
    print(f"\n=== [P0] Copying Readonly Textures -> {cfg.ORIG_TEX_DIR} ===")
    pmx_dir = cfg.ORIG_PMX_PATH.parent
    tex_copied = 0
    for sub in ("textures", "extra", "spa"):
        src_sub = pmx_dir / sub
        if src_sub.is_dir():
            dst_sub = cfg.ORIG_TEX_DIR / sub
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub)
            tex_copied += sum(1 for f in dst_sub.rglob("*") if f.is_file())
    print(f"  Copied {tex_copied} texture/extra/spa files -> {cfg.ORIG_TEX_DIR}")

    # 3. Parse PMX binary (pure Python, scale=1.00)
    print(f"\n=== [P0] Parsing PMX Binary: {cfg.ORIG_PMX_PATH.name} (MODEL_SCALE_3P={cfg.MODEL_SCALE_3P:.2f}) ===")
    meta, npz_data = parse_pmx_binary(cfg.ORIG_PMX_PATH, cfg.MMD_TO_INCHES)
    assert len(meta["materials"]) == 41, f"Expected 41 PMX materials, got {len(meta['materials'])}"
    kept_tris = int(np.sum(~np.isin(npz_data["tri_mat_idx"], sorted(cfg.DROP_PMX_MATS))))
    dropped_tris = int(meta["tris"] - kept_tris)
    print(
        f"  PMX verts={meta['verts']:,}, raw_tris={meta['tris']:,}, dropped_tris={dropped_tris:,}, "
        f"kept_tris={kept_tris:,}, bones={len(meta['bones'])}, morphs={len(meta['morphs'])}, "
        f"winding_flipped={meta['winding_flipped_for_s1']}, dot_after={meta['winding_dot_after']}"
    )
    assert dropped_tris == cfg.EXPECTED_DROPPED_TRIS, f"Expected {cfg.EXPECTED_DROPPED_TRIS} dropped tris, got {dropped_tris}"
    assert kept_tris == cfg.EXPECTED_3P_TRIS, f"Expected {cfg.EXPECTED_3P_TRIS} kept tris, got {kept_tris}"

    (cfg.ORIG_SRC_DIR / "orig_xiaoyu_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(cfg.ORIG_SRC_DIR / "orig_xiaoyu_data.npz", **npz_data)

    # 4. Sync dev/shared/ readonly templates & Plan A2 sequences (local copies only!)
    print("\n=== [P0] Syncing dev/shared/ QC Templates & Plan A2 Zoey Sequences ===")
    for fn in (
        "attachment.qci",
        "hbox.qci",
        "bonemerge.qci",
        "ikchain.qci",
        "ikautoplaylock.qci",
        "poseparameter.qci",
        "arms_bonemerge_59.qci",
    ):
        src = cfg.DEV_SHARED_QC_TEMPLATES / fn
        assert src.is_file(), f"Missing shared QCI: {src}"
        shutil.copy2(src, cfg.SHARED_DIR / fn)

    # 同步 Zoey 方案 A2 序列 QCI 与 _light QCI 到本地 source/qc/
    for fn in ("animation_zoey.qci", "animation_teenangst_light.qci"):
        src = cfg.DEV_SHARED_SEQUENCES / fn
        assert src.is_file(), f"Missing shared sequence QCI: {src}"
        shutil.copy2(src, cfg.QC_DIR / fn)

    # 同步 anims/ 与 teenangst_light_anims/ 到本地 source/shared/
    for dirname in ("anims", "teenangst_light_anims"):
        src_d = cfg.DEV_SHARED_SEQUENCES / dirname
        dst_d = cfg.SHARED_DIR / dirname
        assert src_d.is_dir(), f"Missing shared anim dir: {src_d}"
        if dst_d.exists():
            shutil.rmtree(dst_d)
        shutil.copytree(src_d, dst_d)

    # 5. Asset audit
    print("\n=== [P0] Running Deep Asset Audit ===")
    audit = run_asset_audit(meta, npz_data)
    audit_path = cfg.QA_SINGLE_DIR / "p0_asset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  BBox S1: min={audit['bbox_min_s1']} max={audit['bbox_max_s1']}")
    print(f"  Total bones={audit['total_bone_count']} (weighted={audit['weighted_bone_count']}), morphs={audit['morph_count']}")
    print(f"  Mat[30] alpha split detail: {audit['mat30_split_detail']}")

    # 6. Record readonly safety baseline
    base_p = cfg.REFERENCES_DIR / "p0_baseline.json"
    zip_sha = sha256_file(cfg.SRC_ZIP_PATH)
    pmx_sha = sha256_file(cfg.ORIG_PMX_PATH)
    if base_p.is_file():
        old_b = json.loads(base_p.read_text(encoding="utf-8"))
        assert zip_sha == old_b["src_zip_sha256"], "Source ZIP SHA-256 changed!"
        print(f"  Verified existing readonly baseline: {base_p}")
    else:
        addons_dir = cfg.L4D2_DIR / "left4dead2" / "addons"
        addonlist_p = cfg.L4D2_DIR / "left4dead2" / "addonlist.txt"
        baseline = {
            "src_zip_path": str(cfg.SRC_ZIP_PATH),
            "src_zip_sha256": zip_sha,
            "src_zip_bytes": cfg.SRC_ZIP_PATH.stat().st_size,
            "orig_pmx_sha256": pmx_sha,
            "addonlist_sha256": sha256_file(addonlist_p) if addonlist_p.is_file() else None,
            "addons_vpk_count": len(list(addons_dir.glob("*.vpk"))) if addons_dir.is_dir() else 0,
            "zoey_official_68_ref_sha256": sha256_file(cfg.ZOEY_OFFICIAL_68_REF_SMD),
            "animation_zoey_orig_sha256": sha256_file(cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci"),
        }
        base_p.write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved readonly baseline -> {base_p}")

    print("\n=== [P0] COMPLETE! ===")


if __name__ == "__main__":
    main()
