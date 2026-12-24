# -*- coding: utf-8 -*-
"""
P0 工程建基与工具链校验：
1. 校验全部只读工具链（NekoMDL 2.3.0 / Blender 5.3 / vpk.exe / 便携 Python）与源 PMX 文件；
2. 纯 Python 二进制解析《极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依》PMX（不经 mmd_tools，零脏数据），
   按 MODEL_SCALE_3P=1.00 转换至 Source 1 右手 Z-up 坐标系，持久化保存至 references/orig_src/；
3. 只读拷贝全部 28 张源贴图至 references/orig_tex/；
4. 同步官方共享 QCI（含 2026-12-06 ikautoplaylock.qci）、Louis 方案 A2 animation_louis.qci (1164 seqs, 149 pad)、
   anims/，并提取官方 left4dead2_dlc2 原生 59 骨 v_arms_louis.mdl 供 P5 使用；
5. 记录只读红线基线（原 PMX SHA-256 与游戏 addons/addonlist.txt 初始指纹，严禁改动游戏目录）。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg

sys.path.insert(0, str(cfg.SUGAR_8IN1_DIR / "scripts"))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
from config_8in1 import OfficialVpkLoader, read_vpk_payload  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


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
    """
    MMD (X=left+, Y=up+, Z=back+, front=-Z) -> Source 1 (X=left+, Y=back+, front=-Y, Z=up+).
      S1.x = +MMD.x * S
      S1.y = +MMD.z * S
      S1.z = +MMD.y * S
    随后自动依据顶点法线校验并修正三角面绕序为 Source 1 外向 CCW。
    """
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

    for i in range(nv):
        px, py, pz, nx, ny, nz, u, v = b.read("<8f")
        pos_mmd[i] = (px, py, pz)
        nrm_mmd[i] = (nx, ny, nz)
        uv_gl[i] = (u, 1.0 - v)  # PMX top-down V -> SMD/OpenGL bottom-up V
        if add_uv > 0:
            b.o += 16 * add_uv
        (wt,) = b.read("<B")
        if wt == 0:
            bi[i, 0] = b.idx(b_sz)
            bw[i, 0] = 1.0
        elif wt == 1:
            b0, b1 = b.idx(b_sz), b.idx(b_sz)
            (w0,) = b.read("<f")
            bi[i, :2] = (b0, b1)
            bw[i, :2] = (w0, 1.0 - w0)
        elif wt in (2, 4):
            b0, b1, b2, b3 = b.idx(b_sz), b.idx(b_sz), b.idx(b_sz), b.idx(b_sz)
            w0, w1, w2, w3 = b.read("<4f")
            bi[i] = (b0, b1, b2, b3)
            bw[i] = (w0, w1, w2, w3)
        elif wt == 3:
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
    tris = np.empty((nf, 3), dtype=np.int32)
    for fi in range(nf):
        tris[fi] = (b.idx(v_sz, True), b.idx(v_sz, True), b.idx(v_sz, True))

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
        if flags & (0x0100 | 0x0200):
            _inh_par = b.idx(b_sz)
            _inh_rate = b.read("<f")[0]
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
        })

    # 6. Morphs (save vertex morphs for VTA)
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
        if mtype == 0:  # Group
            for _ in range(cnt):
                b.idx(mo_sz)
                b.read("<f")
        elif mtype == 1:  # Vertex
            for _ in range(cnt):
                vi = b.idx(v_sz, True)
                dx, dy, dz = b.read("<3f")
                vids.append(vi)
                dels.append((dx * scale, dz * scale, dy * scale))
        elif mtype == 2:  # Bone
            for _ in range(cnt):
                b.idx(b_sz)
                b.read("<7f")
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

        morphs.append({
            "index": i,
            "name_jp": mo_jp,
            "name_en": mo_en,
            "panel": int(panel),
            "type": int(mtype),
            "count": int(cnt),
        })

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


def main() -> None:
    print("=== [P0] Verifying Fixed Toolchain & Readonly Source ===")
    for label, p in (
        ("HOST_PYTHON", cfg.HOST_PYTHON),
        ("NEKOMDL_EXE", cfg.NEKOMDL_EXE),
        ("BLENDER_EXE", cfg.BLENDER_EXE),
        ("VPK_EXE", cfg.VPK_EXE),
        ("SRC_PMX_FILE", cfg.SRC_PMX_FILE),
        ("LIGHTWARP_ANIME_SRC", cfg.LIGHTWARP_ANIME_SRC),
        ("LIGHTWARP_SKIN_SRC", cfg.LIGHTWARP_SKIN_SRC),
    ):
        assert p.is_file(), f"Missing {label}: {p}"
        print(f"  OK {label}: {p}")

    for d in (
        cfg.ORIG_SRC_DIR,
        cfg.ORIG_TEX_DIR,
        cfg.SHARED_DIR,
        cfg.QC_DIR,
        cfg.QA_DIR,
        cfg.ROLLBACK_DIR,
        cfg.DELIVERY_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Parse PMX binary
    print(f"\n=== [P0] Parsing PMX Binary: {cfg.SRC_PMX_FILE.name} (scale={cfg.MODEL_SCALE_3P:.2f}x) ===")
    meta, npz_data = parse_pmx_binary(cfg.SRC_PMX_FILE, cfg.MMD_TO_INCHES)
    assert meta["tris"] == 129759, f"Unexpected raw tri count: {meta['tris']}"
    assert len(meta["materials"]) == 69, f"Unexpected mat count: {len(meta['materials'])}"
    assert len(meta["bones"]) == 725, f"Unexpected bone count: {len(meta['bones'])}"
    assert len(meta["morphs"]) == 56, f"Unexpected morph count: {len(meta['morphs'])}"

    kept_tris = int(np.sum(~np.isin(npz_data["tri_mat_idx"], sorted(cfg.DROP_PMX_MATS))))
    assert kept_tris == cfg.EXPECTED_3P_TRIS, f"Expected {cfg.EXPECTED_3P_TRIS} kept tris, got {kept_tris}"

    (cfg.ORIG_SRC_DIR / "luotianyi_pmx_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(cfg.ORIG_SRC_DIR / "luotianyi_pmx_data.npz", **npz_data)
    print(
        f"  Saved PMX data: verts={meta['verts']:,}, raw_tris={meta['tris']:,}, kept_tris={kept_tris:,}, "
        f"bones={len(meta['bones'])}, morphs={len(meta['morphs'])}, winding_flipped={meta['winding_flipped_for_s1']}, "
        f"dot={meta['winding_dot_after']}"
    )

    # 2. Copy all 28 required source textures (readonly isolation)
    print("\n=== [P0] Copying 28 Source Textures (Readonly Isolation) ===")
    for rel in cfg.SOURCE_TEX_FILES:
        src = cfg.SRC_PMX_DIR / rel
        assert src.is_file(), f"Missing source texture: {src}"
        dst = cfg.ORIG_TEX_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(f"  Copied {len(cfg.SOURCE_TEX_FILES)} textures -> {cfg.ORIG_TEX_DIR}")

    # 3. Sync official shared QCIs (including 2026-12-06 ikautoplaylock.qci), Louis Plan A2 animation_louis.qci & anims
    print("\n=== [P0] Syncing Louis Plan A2 QCI (1164 seqs) & Shared ValveBiped QCIs ===")
    noct_shared = cfg.NOCTURNE_ZOEY_DIR / "source" / "shared"
    for fn in (
        "attachment.qci",
        "hbox.qci",
        "bonemerge.qci",
        "ikchain.qci",
        "ikautoplaylock.qci",
        "poseparameter.qci",
        "arms_bonemerge.qci",
    ):
        src = noct_shared / fn
        assert src.is_file(), f"Missing shared QCI: {src}"
        shutil.copy2(src, cfg.SHARED_DIR / fn)

    sugar_qc = cfg.SUGAR_8IN1_DIR / "source" / "qc"
    src_anim_louis = sugar_qc / "animation_louis.qci"
    assert src_anim_louis.is_file(), f"Missing Louis Plan A2 QCI: {src_anim_louis}"
    shutil.copy2(src_anim_louis, cfg.QC_DIR / "animation_louis.qci")

    sugar_shared = cfg.SUGAR_8IN1_DIR / "source" / "shared"
    dst_anims = cfg.SHARED_DIR / "anims"
    if dst_anims.exists():
        shutil.rmtree(dst_anims)
    shutil.copytree(sugar_shared / "anims", dst_anims)
    shutil.copy2(sugar_shared / "ref.smd", cfg.REFERENCES_DIR / "zoey_ref.smd")
    shutil.copy2(sugar_shared / "survivor_teenangst_physics.smd", cfg.REFERENCES_DIR / "zoey_physics.smd")

    # 4. Extract official left4dead2_dlc2 native 59-bone v_arms_louis.mdl for P5
    print("\n=== [P0] Extracting Official left4dead2_dlc2 Native 59-Bone v_arms_louis.mdl ===")
    vpk = OfficialVpkLoader()
    found_arms = None
    for sub, pak, rb, entries in vpk.layers:
        if sub == "left4dead2_dlc2" and cfg.LOUIS_1P_MDL_REL in entries:
            found_arms = read_vpk_payload(pak, rb, entries[cfg.LOUIS_1P_MDL_REL])
            break
    assert found_arms is not None, "Could not find left4dead2_dlc2 v_arms_louis.mdl!"
    m1 = MdlV49(ByteIO(found_arms))
    m1.read()
    assert len(m1.bones) == cfg.EXPECTED_1P_BASE_BONES, f"Expected 59 bones, got {len(m1.bones)}"
    assert m1.sequences[0].flags == 0, f"Expected idle flags 0x0, got {m1.sequences[0].flags:#x}"
    arms_ref_path = cfg.REFERENCES_DIR / "official_v_arms_louis_dlc2.mdl"
    arms_ref_path.write_bytes(found_arms)
    print(f"  Extracted official 1P arms: {arms_ref_path.name} ({len(m1.bones)} bones, idle_flags=0x{m1.sequences[0].flags:x})")

    # 5. Record readonly safety fingerprint (若已存在则仅校对源 PMX 未改，保留原始只读基线)
    base_p = cfg.REFERENCES_DIR / "p0_baseline.json"
    if base_p.is_file():
        old_b = json.loads(base_p.read_text(encoding="utf-8"))
        assert sha256_file(cfg.SRC_PMX_FILE) == old_b["src_pmx_sha256"], "Source PMX changed!"
        print(f"\n=== [P0] Re-parsed PMX @ {cfg.MODEL_SCALE_3P:.2f}x (preserved existing baseline {base_p}) ===")
    else:
        addons_dir = cfg.L4D2_DIR / "left4dead2" / "addons"
        addonlist_p = cfg.L4D2_DIR / "left4dead2" / "addonlist.txt"
        baseline = {
            "src_pmx_sha256": sha256_file(cfg.SRC_PMX_FILE),
            "src_pmx_bytes": cfg.SRC_PMX_FILE.stat().st_size,
            "addonlist_sha256": sha256_file(addonlist_p) if addonlist_p.is_file() else None,
            "addons_vpk_count": len(list(addons_dir.glob("*.vpk"))) if addons_dir.is_dir() else 0,
            "animation_louis_sha256": sha256_file(cfg.QC_DIR / "animation_louis.qci"),
            "ikautoplaylock_sha256": sha256_file(cfg.SHARED_DIR / "ikautoplaylock.qci"),
        }
        base_p.write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== [P0] COMPLETE! Baseline -> {base_p} ===")


if __name__ == "__main__":
    main()
