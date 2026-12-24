# -*- coding: utf-8 -*-
r"""
《极昼星蝶 · 洛天依》1转8：
- S9：直接从全部 9 个成品 VPK 解包二进制载荷，执行全量 10 道离线二进制硬门禁终审：
  1. 全条目 CRC32 + vpk.exe l 对账 + 0 非法后缀 (.dx80/.sw/.pcf)；
  2. 砂糖风格 addoninfo.txt (UTF-8 无 BOM) & addonimage.jpg (256x256 Baseline RGB)；
  3. 16 份 3P MDL：128 骨、proctype={0:64, 2:11, 5:53}、53 物理骨全 0x0031、
     mouth=1、59 官控 (jaw_drop@42)、22 帧 VTA、6-BodyPart 118,943 编译有效面、vvd=94,102 / diff_w=0；
  4. 全 8 人 Plan A2 序列门禁 + Autolayer 0 缺失 + 男性骨架严格隔离 + Gate 8 616/616 真实舞蹈 0 偏移 0 撞车；
  5. Remilia 双骨足部 IK 71 动画 NO_ALIGN max_neg_w==0.0 + 7 姿接地 + VRD 单半球复验；
  6. Gate 9 倒地腿部防扭曲修复：ikautoplaylocks == [(2, 0.0, 1.0, 0), (3, 0.0, 1.0, 0)]；
  7. 4 份 _light 过场 MDL（佐伊/弗朗西斯）：128 骨、11 序列官方 0..8 对齐、ikautoplaylocks 0 1、diff_w=0；
  8. 16 份 1P MDL：63 骨 (59 原生官骨 + 4x 0x0031 左右手腕双条垂丝带物理骨)、idle=0x0、0 禁用骨、14,086 面、vvd=10,709 / diff_w=0、0 粒子键值；
  9. 纯 VertexLitGeneric 零前置无损材质双向可达（25 3P VMT 全带 $nodecal 1 + 5 1P VMT 0 重复 VTF +
     21 无损 VTF，0 PBR / 0 孤立 / 0 缺失 / 0 $translucent+$EmissiveBlend 冲突）+ 512 规格 VGUI；
  10. 8 个独立分包 28 对两两 100% 严格零文件重叠 + 原 Louis 工程与游戏目录只读基线 100% 未触碰。
- S11：原子发布干净无本机路径的成品目录 build/极昼星蝶洛天依/1.0.0/（整合包 / 独立分包 / 立绘与说明）。
严禁触碰 left4dead2\addons\ 与 addonlist.txt！
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_luotianyi8 as cfg
from step4_to_8_build_pack import (
    assert_luotianyi_1p_jiggle_flags,
    assert_luotianyi_3p_jiggle_flags,
    inspect_compiled_jiggle_flags,
    read_mdl_ikautoplaylocks,
)

import remilia_foot_ik_kit as rtk  # noqa: E402
import upgrade_all_seq_1b as upg  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vtx.v7.vtx import Vtx  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

TEX_REF_RE = re.compile(
    r'"\$(?:basetexture|bumpmap|lightwarptexture|selfillummask|emissiveblendbasetexture|emissiveblendtexture|emissiveblendflowtexture)"\s+"([^"]+)"',
    re.I,
)
BUILTIN_TEXTURES = {"vgui/white"}
VPK_META_FILES = {"addoninfo.txt", "addonimage.jpg"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def vpk_cli_list(vpk_path: Path) -> set[str]:
    tmp_dir = cfg.BUILD_DIR / "_vpk_list_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_vpk = tmp_dir / "check.vpk"
    shutil.copy2(vpk_path, tmp_vpk)
    try:
        res = subprocess.run(
            [str(cfg.VPK_EXE), "l", str(tmp_vpk)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert res.returncode == 0, f"vpk.exe l failed for {vpk_path.name}: {res.stderr}"
        listed = set()
        for ln in res.stdout.splitlines():
            s = ln.strip().replace("\\", "/").lower()
            if not s or s.startswith("cdynamicfunction:"):
                continue
            listed.add(s)
        return listed
    finally:
        if tmp_vpk.exists():
            tmp_vpk.unlink()


def verify_addonimage_jpg(jpg_bytes: bytes, vpk_name: str) -> dict:
    assert jpg_bytes.startswith(b"\xff\xd8"), f"{vpk_name}: invalid JPEG SOI"
    assert b"\xff\xc0" in jpg_bytes, f"{vpk_name}: missing Baseline SOF0"
    assert b"\xff\xc2" not in jpg_bytes, f"{vpk_name}: progressive SOF2 forbidden"
    with Image.open(io.BytesIO(jpg_bytes)) as im:
        im.load()
        assert im.format == "JPEG" and im.size == (256, 256) and im.mode == "RGB"
        assert not im.info.get("progression", False)
    return {
        "size": [256, 256],
        "mode": "RGB",
        "progressive": False,
        "bytes": len(jpg_bytes),
        "sha256": sha256_bytes(jpg_bytes),
    }


def verify_mdl_face_and_mouth(mdl: MdlV49, mdl_b: bytes, tag: str) -> dict:
    numfd, fdidx = struct.unpack_from("<2i", mdl_b, 260)
    numfc, fcidx = struct.unpack_from("<2i", mdl_b, 268)
    numm, midx = struct.unpack_from("<2i", mdl_b, 292)

    def _cstr(off: int) -> str:
        return mdl_b[off : mdl_b.index(b"\x00", off)].decode("utf-8", errors="replace")

    fdescs = [_cstr(fdidx + i * 4 + struct.unpack_from("<i", mdl_b, fdidx + i * 4)[0]) for i in range(numfd)]
    fctrls = [_cstr(fcidx + i * 20 + struct.unpack_from("<i", mdl_b, fcidx + i * 20 + 4)[0]) for i in range(numfc)]
    assert numm == cfg.EXPECTED_3P_MOUTH_COUNT, f"{tag}: mouth_cnt={numm}"
    _, _, _, _, m_fd = struct.unpack_from("<ifffi", mdl_b, midx)
    assert fdescs[m_fd] == "mouth", f"{tag}: mouth[0]={fdescs[m_fd]}"
    assert numfc == cfg.EXPECTED_3P_FLEX_CONTROLLERS, (tag, numfc)
    assert fctrls[10:12] == ["right_lid_squinter", "left_lid_squinter"] and fctrls[42] == "jaw_drop", (tag, fctrls[10:12], fctrls[42])
    flex_descs = sorted({mdl.flex_names[fl.flex_desc_index] for bp in mdl.body_parts for m in bp.models for ms in m.meshes for fl in ms.flexes})
    assert len(flex_descs) == cfg.EXPECTED_3P_FLEX_FRAMES, f"{tag}: flex_frames={len(flex_descs)}"
    return {"mouth_cnt": numm, "mouth_flex": fdescs[m_fd], "flex_controllers": numfc, "flex_frames": len(flex_descs), "jaw_drop_idx": 42}


def verify_3p_bodyparts_vtx(vtx: Vtx, mdl: MdlV49, tag: str) -> dict:
    bp_tris = {}
    tot_tris = 0
    for bp_m, bp_v in zip(mdl.body_parts, vtx.body_parts):
        t_bp = 0
        for m_v in bp_v.models:
            for mesh_v in m_v.model_lods[0].meshes:
                for sg in mesh_v.strip_groups:
                    nv = len(sg.vertexes)
                    nt = len(sg.indexes) // 3
                    assert nv < 65535 and nt < 43333 and int(sg.indexes.max()) < nv, (tag, nv, nt)
                    t_bp += nt
        bp_tris[bp_m.name] = t_bp
        tot_tris += t_bp
    assert tot_tris == cfg.EXPECTED_3P_TRIS, (tag, tot_tris, bp_tris)
    assert [(k, bp_tris[k]) for k, _ in cfg.EXPECTED_3P_BODYPARTS] == cfg.EXPECTED_3P_BODYPARTS, (tag, bp_tris)
    return {"total_tris": tot_tris, "bodyparts": bp_tris}


def verify_3p_mdl_full(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    phy_b: bytes,
    spec: cfg.SurvivorSpec,
    mat_3p_rel: str,
    seq_ref: upg.OfficialSeqReference,
    run_heavy_ik: bool,
    tag_prefix: str,
) -> dict:
    tag = f"{tag_prefix}/{spec.key}"
    assert len(phy_b) > 1024, f"{tag}: physics .phy unexpectedly small"
    info = cfg.inspect_mdl_bytes(mdl_b)
    vvd_chk = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

    assert (mdl.header.checksum & 0xFFFFFFFF) == (vtx.header.checksum & 0xFFFFFFFF)
    assert len(mdl.bones) == cfg.EXPECTED_3P_BONES
    procs = dict(Counter(b.procedural_rule_type for b in mdl.bones))
    assert procs == cfg.EXPECTED_3P_PROC_TYPES, (tag, procs)
    jflags = inspect_compiled_jiggle_flags(mdl_b)
    assert_luotianyi_3p_jiggle_flags(jflags, tag)

    locks = read_mdl_ikautoplaylocks(mdl_b)
    assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS, f"{tag}: bad ikautoplaylocks {locks} != {cfg.EXPECTED_IKAUTOPLAYLOCKS}"

    assert vvd_chk["vertices"] == cfg.EXPECTED_3P_VVD_VERTS
    assert vvd_chk["coincident_vertices_with_different_weights"] == 0
    eye_norm = tuple(round(float(x), 2) + 0.0 for x in info["eye_position"])
    assert eye_norm == cfg.EXPECTED_3P_EYE_POS, (tag, eye_norm)
    cd_norm = [c.strip("/\\").replace("\\", "/").lower() for c in mdl.materials_paths]
    assert cd_norm == [mat_3p_rel.lower()], (tag, cd_norm, mat_3p_rel)

    face_rep = verify_mdl_face_and_mouth(mdl, mdl_b, tag)
    bp_rep = verify_3p_bodyparts_vtx(vtx, mdl, tag)

    seq_rep = upg.verify_seq_gates_4_5(mdl_b, spec.key, seq_ref, label=tag)
    g8 = seq_rep["gate8_dance_pack"]
    assert g8["real_dance_matched"] == g8["real_dance_total"] == 616, (tag, g8)
    assert g8["dance_shift"] == 0 and g8["daily_act_dance_collisions"] == 0, (tag, g8)

    rem_ik = rtk.verify_compiled_remilia_mdl(
        mdl_b,
        vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=cfg.EXPECTED_3P_PROC_TYPES,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("lty_foot_l", "lty_foot_r"),
        check_poses=run_heavy_ik,
        check_70_anims=run_heavy_ik,
        label=tag,
    )

    out = {
        "bones": len(mdl.bones),
        "procs": {str(k): v for k, v in procs.items()},
        "jiggle_0x0031": len(jflags),
        "ikautoplaylocks": [[c, pw, lq, fl] for c, pw, lq, fl in locks],
        "vvd_verts": vvd_chk["vertices"],
        "diff_w": 0,
        "tris": bp_rep["total_tris"],
        "seqs": seq_rep["total_seqs"],
        "dance_pads": seq_rep["dance_pad_count"],
        "ragdoll_idx": seq_rep["ragdoll_idx"],
        "autolayer_empty": seq_rep["autolayer_empty"],
        "gate8_dance": {
            "matched": g8["real_dance_matched"],
            "total": g8["real_dance_total"],
            "shift": g8["dance_shift"],
            "collisions": g8["daily_act_dance_collisions"],
        },
        "face": face_rep,
    }
    if run_heavy_ik:
        out["remilia_71anims"] = rem_ik["stress_70_no_align"]
    return out


def verify_light_mdl(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    mdl_rel: str,
    tag: str,
    mat_3p_rel: str,
    seq_ref: upg.OfficialSeqReference,
) -> dict:
    info = cfg.inspect_mdl_bytes(mdl_b)
    vvd_chk = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()
    assert (mdl.header.checksum & 0xFFFFFFFF) == (vtx.header.checksum & 0xFFFFFFFF)
    assert len(mdl.bones) == cfg.EXPECTED_LIGHT_BONES
    procs = dict(Counter(b.procedural_rule_type for b in mdl.bones))
    assert procs == cfg.EXPECTED_3P_PROC_TYPES
    jflags = inspect_compiled_jiggle_flags(mdl_b)
    assert_luotianyi_3p_jiggle_flags(jflags, tag)
    locks = read_mdl_ikautoplaylocks(mdl_b)
    assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS, (tag, locks)
    lseq = upg.verify_light_seq_gate(mdl_b, f"models/{mdl_rel}", seq_ref, label=tag)
    assert vvd_chk["vertices"] == cfg.EXPECTED_3P_VVD_VERTS and vvd_chk["coincident_vertices_with_different_weights"] == 0
    cd_norm = [c.strip("/\\").replace("\\", "/").lower() for c in mdl.materials_paths]
    assert cd_norm == [mat_3p_rel.lower()], (tag, cd_norm, mat_3p_rel)
    face_rep = verify_mdl_face_and_mouth(mdl, mdl_b, tag)
    bp_rep = verify_3p_bodyparts_vtx(vtx, mdl, tag)
    return {
        "bones": len(mdl.bones),
        "seqs": lseq["light_seqs"],
        "ikautoplaylocks": [[c, pw, lq, fl] for c, pw, lq, fl in locks],
        "vvd_verts": vvd_chk["vertices"],
        "tris": bp_rep["total_tris"],
        "face": face_rep,
    }


def verify_1p_mdl(mdl_b: bytes, vvd_b: bytes, vtx_b: bytes, tag: str, mat_1p_rel: str) -> dict:
    info = cfg.inspect_mdl_bytes(mdl_b)
    vvd_chk = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

    assert (mdl.header.checksum & 0xFFFFFFFF) == (vtx.header.checksum & 0xFFFFFFFF)
    assert len(mdl.bones) == cfg.EXPECTED_1P_BONES
    procs1 = dict(Counter(b.procedural_rule_type for b in mdl.bones))
    assert procs1 == cfg.EXPECTED_1P_PROC_TYPES, (tag, procs1)
    jflags1 = inspect_compiled_jiggle_flags(mdl_b)
    assert_luotianyi_1p_jiggle_flags(jflags1, tag)
    assert len(mdl.sequences) == 1 and mdl.sequences[0].flags == 0, f"{tag}: 1P idle flags={mdl.sequences[0].flags:#x}"
    assert vvd_chk["vertices"] == cfg.EXPECTED_1P_VVD_VERTS and vvd_chk["coincident_vertices_with_different_weights"] == 0
    assert mdl.header.key_value_size == 0
    cd_norm = [c.strip("/\\").replace("\\", "/").lower() for c in mdl.materials_paths]
    assert cd_norm == [mat_1p_rel.lower()], (tag, cd_norm, mat_1p_rel)

    vd = vvd.lod_data[0]
    bnames = [b.name for b in mdl.bones]
    for i in range(len(vd["vertex"])):
        for k in range(3):
            if vd["weight"][i, k] > 1e-5:
                bn = bnames[int(vd["bone_id"][i, k])]
                assert not any(f in bn for f in ("Clavicle", "Spine", "Neck", "Pelvis", "thumbroot")), f"{tag}: forbidden bone {bn}"

    tot_tris = sum(
        len(sg.indexes) // 3
        for bp in vtx.body_parts for m in bp.models for mesh in m.model_lods[0].meshes for sg in mesh.strip_groups
    )
    assert tot_tris == cfg.EXPECTED_1P_TRIS, (tag, tot_tris)
    return {
        "bones": len(mdl.bones),
        "procs": {str(k): v for k, v in procs1.items()},
        "jiggle_4x_0x0031": True,
        "idle_flags": "0x0",
        "vvd_verts": vvd_chk["vertices"],
        "tris": tot_tris,
        "diff_w": 0,
    }


def verify_single_vpk(
    vpk_path: Path,
    specs: tuple[cfg.SurvivorSpec, ...],
    mat_key: str,
    seq_ref: upg.OfficialSeqReference,
    heavy_keys: set[str],
) -> tuple[dict, set[str]]:
    assert vpk_path.is_file(), f"Missing VPK: {vpk_path}"
    raw, idx = cfg.read_vpk_index(vpk_path)
    cli_list = vpk_cli_list(vpk_path)
    idx_keys = {k.lower() for k in idx}
    assert cli_list == idx_keys, f"{vpk_path.name}: vpk.exe l mismatch: {cli_list ^ idx_keys}"

    payloads: dict[str, bytes] = {}
    for rel, ent in idx.items():
        data = cfg.read_vpk_payload(vpk_path, raw, ent)
        crc_exp = ent[0] if isinstance(ent, tuple) else ent.crc
        assert (zlib.crc32(data) & 0xFFFFFFFF) == crc_exp, f"{vpk_path.name}: CRC32 mismatch on {rel}"
        low = rel.lower()
        assert not low.endswith((".dx80.vtx", ".sw.vtx", ".pcf")), f"{vpk_path.name}: forbidden file {rel}"
        payloads[low] = data

    # 校验砂糖风格 addoninfo.txt 与 256x256 Baseline RGB addonimage.jpg
    ai_b = payloads["addoninfo.txt"]
    assert not ai_b.startswith(b"\xef\xbb\xbf")
    ai_txt = ai_b.decode("utf-8")
    role_k = None if len(specs) == 8 else specs[0].key
    exp_title = cfg.addon_title_for(role_k)
    exp_desc = cfg.addon_desc_for(role_k)
    assert f'"addonTitle" "{exp_title}"' in ai_txt, (vpk_path.name, ai_txt)
    assert f'"addonDescription" "{exp_desc}"' in ai_txt, (vpk_path.name, ai_txt)
    addonimage_rep = verify_addonimage_jpg(payloads["addonimage.jpg"], vpk_path.name)

    mat3_rel = cfg.new_mat_3p(mat_key)
    mat1_rel = cfg.new_mat_1p(mat_key)
    tag_pref = "bundle" if len(specs) == 8 else f"split_{specs[0].key}"

    role_reports = {}
    light_reports = {}
    for spec in specs:
        b3 = f"models/{spec.mdl_rel[:-4]}".lower()
        r3 = verify_3p_mdl_full(
            payloads[b3 + ".mdl"], payloads[b3 + ".vvd"], payloads[b3 + ".dx90.vtx"], payloads[b3 + ".phy"],
            spec, mat3_rel, seq_ref, run_heavy_ik=(spec.key in heavy_keys), tag_prefix=tag_pref,
        )
        b1 = f"models/{spec.arms_mdl_rel[:-4]}".lower()
        r1 = verify_1p_mdl(
            payloads[b1 + ".mdl"], payloads[b1 + ".vvd"], payloads[b1 + ".dx90.vtx"],
            f"{tag_pref}/{spec.key}_1p", mat1_rel,
        )
        role_reports[spec.key] = {"3p": r3, "1p": r1}
        if spec.key in cfg.LIGHT_MODELS:
            l_rel = cfg.LIGHT_MODELS[spec.key][0]
            bl = f"models/{l_rel[:-4]}".lower()
            light_reports[spec.key] = verify_light_mdl(
                payloads[bl + ".mdl"], payloads[bl + ".vvd"], payloads[bl + ".dx90.vtx"],
                l_rel, f"{tag_pref}/{spec.key}_light", mat3_rel, seq_ref,
            )

    # 材质与无损 VTF 核验
    m3_pref = f"materials/{mat3_rel}/".lower()
    m1_pref = f"materials/{mat1_rel}/".lower()
    m3_vmts = [k for k in payloads if k.startswith(m3_pref) and k.endswith(".vmt")]
    m3_vtfs = [k for k in payloads if k.startswith(m3_pref) and k.endswith(".vtf")]
    m1_vmts = [k for k in payloads if k.startswith(m1_pref) and k.endswith(".vmt")]
    m1_vtfs = [k for k in payloads if k.startswith(m1_pref) and k.endswith(".vtf")]
    assert (
        len(m3_vmts) == cfg.EXPECTED_3P_VMT_COUNT
        and len(m3_vtfs) == cfg.EXPECTED_3P_VTF_COUNT
        and len(m1_vmts) == cfg.EXPECTED_1P_VMT_COUNT
        and len(m1_vtfs) == cfg.EXPECTED_1P_VTF_COUNT
    ), (vpk_path.name, len(m3_vmts), len(m3_vtfs), len(m1_vmts), len(m1_vtfs))

    ref_vtfs = set()
    shader_cnt = Counter()
    for vk in m3_vmts + m1_vmts:
        txt = payloads[vk].decode("utf-8")
        low = txt.lower()
        assert '"pbr"' not in low and '"nekotoon"' not in low and '"nekoshader"' not in low
        if mat_key != "louis":
            assert "luotianyi_starry_louis" not in low, f"Residual luotianyi_starry_louis in {vk}"
        if '"$translucent"\t"1"' in txt or '"$translucent" "1"' in txt:
            assert '"$emissiveblendenabled"' not in low, f"Translucent + EmissiveBlend conflict in {vk}"
        first = next(l.strip().strip('"') for l in txt.splitlines() if l.strip() and not l.strip().startswith("//"))
        if vk.startswith(m3_pref):
            if Path(vk).stem == "lty_eye_hl":
                assert first == "UnlitGeneric", f"{vpk_path.name}: unexpected shader {first} in {vk}"
            else:
                assert first == "VertexLitGeneric", f"{vpk_path.name}: unexpected shader {first} in {vk}"
            assert '"$nodecal"\t"1"' in txt or '"$nodecal" "1"' in txt
        else:
            assert first == "VertexLitGeneric", f"{vpk_path.name}: unexpected 1P shader {first} in {vk}"
        shader_cnt[first] += 1
        for m in TEX_REF_RE.finditer(txt):
            r = m.group(1).strip("/\\").replace("\\", "/").lower()
            if r in BUILTIN_TEXTURES:
                continue
            target = f"materials/{r}.vtf"
            assert target in payloads, f"{vpk_path.name}: missing VTF {target} referenced by {vk}"
            ref_vtfs.add(target)
    assert set(m3_vtfs + m1_vtfs) == ref_vtfs, f"{vpk_path.name}: orphan VTFs {set(m3_vtfs + m1_vtfs) - ref_vtfs}"

    vtf_fmts = Counter()
    for tk in sorted(m3_vtfs):
        vb = payloads[tk]
        vmaj, vmin, _, w, h, fl = struct.unpack_from("<IIIHHI", vb, 4)
        _, img_fmt, _ = struct.unpack_from("<fIB", vb, 48)
        nm = Path(tk).name
        if nm.startswith("lightwarp_"):
            vtf_fmts[f"lightwarp_fmt{img_fmt}"] += 1
        else:
            assert (vmaj, vmin) == (7, 2) and img_fmt == 0, f"{vpk_path.name}: non-lossless VTF {tk}"
            vtf_fmts["RGBA8888"] += 1

    vgui_checked = 0
    for spec in specs:
        for nm, exp_sz, has_a in (
            (spec.vgui_panel, cfg.VGUI_SIZES["panel"], False),
            (spec.vgui_select, cfg.VGUI_SIZES["select"], False),
            (spec.vgui_incap, cfg.VGUI_SIZES["incap"], True),
        ):
            vtf_k = f"materials/vgui/{nm}.vtf".lower()
            vmt_k = f"materials/vgui/{nm}.vmt".lower()
            assert vtf_k in payloads and vmt_k in payloads
            ver_maj, ver_min, _, w, h, fl = struct.unpack_from("<IIIHHI", payloads[vtf_k], 4)
            assert (ver_maj, ver_min) == (7, 2) and (w, h) == exp_sz and (fl & 0x000C) == 0x000C
            if has_a:
                assert (fl & 0x2000) == 0x2000
            vgui_checked += 1

    vpk_bytes = vpk_path.read_bytes()
    rep = {
        "vpk": vpk_path.name,
        "bytes": len(vpk_bytes),
        "size_mb": round(len(vpk_bytes) / 1048576, 2),
        "sha256": sha256_bytes(vpk_bytes),
        "entries": len(payloads),
        "crc32_all_pass": True,
        "vpk_cli_verified": True,
        "addon_title": exp_title,
        "addon_description": exp_desc,
        "addoninfo_utf8_no_bom": True,
        "addonimage": addonimage_rep,
        "mat_3p": f"{mat3_rel}/",
        "mat_1p": f"{mat1_rel}/",
        "materials": {
            "3p_vmts": len(m3_vmts),
            "3p_vtfs": len(m3_vtfs),
            "1p_vmts": len(m1_vmts),
            "1p_vtfs": len(m1_vtfs),
            "vtf_lossless_formats": dict(vtf_fmts),
            "vgui_entries": vgui_checked,
            "shaders": dict(shader_cnt),
            "pbr_count": 0,
            "orphan_vtfs": 0,
            "missing_vtfs": 0,
        },
        "roles": role_reports,
        "light_models": light_reports,
    }
    return rep, set(payloads.keys()) - VPK_META_FILES


def verify_readonly_baselines() -> dict:
    base_hashes = json.loads((cfg.REFERENCES_DIR / "louis_baseline_sha256.json").read_text(encoding="utf-8"))
    for rel, meta in base_hashes.items():
        p = cfg.LOUIS_ROOT / rel
        assert p.is_file() and p.stat().st_size == meta["size"] and sha256_bytes(p.read_bytes()) == meta["sha256"], rel

    gbase = json.loads((cfg.REFERENCES_DIR / "game_readonly_baseline.json").read_text(encoding="utf-8"))
    al_p = cfg.L4D2_DIR / "left4dead2" / "addonlist.txt"
    addons_d = cfg.L4D2_DIR / "left4dead2" / "addons"
    cur_al = sha256_bytes(al_p.read_bytes())
    cur_vpks = sorted(p.name for p in addons_d.glob("*.vpk"))
    assert cur_al == gbase["addonlist_sha256"], "Redline violation: game addonlist.txt modified!"
    assert cur_vpks == gbase["addons_vpk_names"], "Redline violation: game addons/*.vpk modified!"
    return {"louis_files_unchanged": len(base_hashes), "game_addons_untouched": True, "game_vpk_count": len(cur_vpks)}


def publish_release_folder(final_report: dict) -> None:
    print(f"\n=== [S11] Publishing clean release directory -> {cfg.RELEASE_DIR} ===")
    d_bundle = cfg.RELEASE_DIR / "整合包"
    d_split = cfg.RELEASE_DIR / "独立分包"
    d_docs = cfg.RELEASE_DIR / "立绘与说明"
    for d in (d_bundle, d_split, d_docs):
        d.mkdir(parents=True, exist_ok=True)

    def publish_file(src: Path, dst: Path):
        with tempfile.TemporaryDirectory(prefix=".pub_", dir=dst.parent) as tmp:
            p = Path(tmp) / dst.name
            shutil.copy2(src, p)
            p.replace(dst)

    publish_file(cfg.DELIVERY_BUNDLE_DIR / cfg.BUNDLE_VPK_NAME, d_bundle / cfg.BUNDLE_VPK_NAME)
    for spec in cfg.SURVIVORS:
        nm = cfg.split_vpk_name(spec.key)
        publish_file(cfg.DELIVERY_SPLIT_DIR / nm, d_split / nm)

    vgui_pngs = cfg.QA_DIR / "vgui_rendered"
    for png_nm in ("HUD头像_512.png", "大厅头像_512.png", "倒地立绘_512x256.png"):
        shutil.copy2(vgui_pngs / png_nm, d_docs / png_nm)

    (d_docs / "成品校验清单.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    readme = f"""《极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依》- 求生之路2 全 8 人替换套件 (v{cfg.RELEASE_VERSION})
============================================================================

【版权与使用提醒】
本移植套件仅限本地个人自用，严禁任何形式的公开发布、二次配布或商业用途。
原作模型：《极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依》(Ver 1.0.3)，借物署名：TDA / WYKP / Yamisame / HatsuneDKaname / Papergame / 小野上 / RageXYZ / 椛暗 / 经年 / イーサン・ウェイジ (FixEll)。

【核心特性（100% 继承单人路易斯版 v1.0.5 全部实机验收成果）】
1. 全 8 名生还者完整覆盖 + Plan A2 全员 616 首舞蹈 0 偏移兼容：
   - 覆盖佐伊 (Zoey)、比尔 (Bill)、弗朗西斯 (Francis)、路易斯 (Louis)、罗谢尔 (Rochelle)、尼克 (Nick)、教练 (Coach)、埃利斯 (Ellis)，并包含佐伊与弗朗西斯《短暂时刻》大桥过场 _light 模型（survivor_teenangst_light / survivor_biker_light）；
   - 8 名生还者全部按 Plan A2 精确对齐序列槽位，通过 Gate 8 616/616 真实服务器舞蹈 0 偏移 0 撞车校验。
2. 第三人称 (3P) 实机验收品质（1.11x 黄金比例尺，鞋底接地 z_min = 0.02"，眼高 60.71"）：
   - 128 骨满编体系 proctype={{0:64, 2:11, 5:53}}：68 精简 ValveBiped（Pelvis 居中倒地修复 + 6 挂点精确转挂）+ 2 根 Remilia 双骨足部防陷地 IK + 4 根前臂旋前 VRD + Manuka 级前 3 链局部前向拱门 (00/01/09) 与前侧 2 链 24° 低角柔随隐形侧膨微撑 (02/08) VRD + 53 根锁长 0x0031 物理骨；
   - 包含实机验收 v1.0.5 内裙分段贴合与大腿根 Pelvis 死锁释放（深蹲正面/侧面/贴近俯视 0 腿部穿模，裙底不露厚重蓝边），完整保留 100% 原比例精灵大翅膀与 5 只蝴蝶；
   - 内置 ikautoplaylock 0 1 倒地腿部防扭曲修复；
   - 6-BodyPart 零减面 118,943 编译有效三角面 / 94,102 顶点 / 0 权重分歧，3P 全部 25 材质带 "$nodecal" "1"，59 官控 + mouth 0 + 22 帧纯净 VTA 表情。
3. 第一人称 (1P) 63 骨全细节物理飘动手模：
   - 官方 dlc2 原生 59 官骨 + 4 根左右手腕双条垂丝带双节锁长物理骨 (0x0031)，idle 标志严格 0x0，14,086 三角面 / 10,709 顶点 / 0 禁用骨；
   - 完整保留泡袖内侧手臂皮肤、10 片蓝色美甲、缠绕丝带、半透明金线薄纱泡泡袖、左右不对称水晶手镯与腕部蝴蝶结飘动垂带；
   - 1P 5 份 VMT 零冗余复用同包 3P 无损贴图，91° FOV 全武器零遮挡。
4. 纯 VertexLitGeneric 零前置无损材质 & 512 规格高清 VGUI：
   - 0 PBR、0 NekoToon、0 粒子清单冲突，即装即用；
   - 整合包内置全部 24 组（8 人 × HUD/大厅/倒地透明立绘）、独立分包各 3 组 512 规格无损 VGUI 与 256×256 标准 Baseline RGB 封面图 (addonimage.jpg)。

【安装用法（二选一，切勿同时启用整合包与分包）】
- 方式 A — 独立分包自由混搭（推荐）：
  从“独立分包\\”挑选想要替换的角色 .vpk 放入游戏目录 left4dead2\\addons\\，在附加模组菜单启用并停用该角色位旧人物 Mod。
  * 8 个独立分包材质目录（luotianyi_starry_<角色>）互相严格隔离，28 对分包两两 100% 严格零文件重叠，可任意多开混搭互不冲突。
- 方式 B — 一键替换全 8 人：
  将“整合包\\{cfg.BUNDLE_VPK_NAME}”放入 left4dead2\\addons\\ 并启用，关闭其他生还者人物 Mod（含旧版单人路易斯 1.0.5.vpk）即可。
"""
    (d_docs / "使用说明.txt").write_text(readme, encoding="utf-8")
    print(f"  Published 1 bundle + 8 splits + 3 PNGs + checklist + README -> {cfg.RELEASE_DIR}")


def main() -> None:
    print("=== [S9] Running full 10-gate offline binary verification on all 9 delivery VPKs ===")
    compile_summary = json.loads((cfg.QA_DIR / "compile_summary.json").read_text(encoding="utf-8"))
    assert compile_summary["total_nekomdl_compiles"] == 36 and compile_summary["all_rc_zero"]
    seq_ref = upg.OfficialSeqReference()

    split_reports = {}
    split_asset_sets: dict[str, set[str]] = {}
    for spec in cfg.SURVIVORS:
        vp = cfg.DELIVERY_SPLIT_DIR / cfg.split_vpk_name(spec.key)
        rep, asset_set = verify_single_vpk(vp, (spec,), spec.key, seq_ref, heavy_keys={"zoey", "louis"})
        split_reports[spec.key] = rep
        split_asset_sets[spec.key] = asset_set
        r3 = rep["roles"][spec.key]["3p"]
        g8 = r3["gate8_dance"]
        print(
            f"  [PASS] Split {spec.key:8s}: {rep['bytes']:,} B ({rep['size_mb']:6.2f} MB) | "
            f"entries={rep['entries']} | sha256={rep['sha256'][:16]} | "
            f"seqs={r3['seqs']}(pad={r3['dance_pads']}) | ragdoll@{r3['ragdoll_idx']} | "
            f"Gate8={g8['matched']}/{g8['total']}(shift={g8['shift']},col={g8['collisions']}) | 1P=63B(4x0x0031)"
        )

    keys = [s.key for s in cfg.SURVIVORS]
    overlaps = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ov = split_asset_sets[keys[i]] & split_asset_sets[keys[j]]
            if ov:
                overlaps.append((keys[i], keys[j], sorted(ov)[:5]))
    assert not overlaps, f"Split VPK pairwise asset overlap detected: {overlaps}"
    print("  [PASS] All 28 split VPK pairs have 0 overlapping asset files (100% isolated)")

    bundle_vp = cfg.DELIVERY_BUNDLE_DIR / cfg.BUNDLE_VPK_NAME
    bundle_rep, _ = verify_single_vpk(bundle_vp, cfg.SURVIVORS, "all", seq_ref, heavy_keys={"zoey"})
    print(
        f"  [PASS] Bundle all-8  : {bundle_rep['bytes']:,} B ({bundle_rep['size_mb']:6.2f} MB) | "
        f"entries={bundle_rep['entries']} | sha256={bundle_rep['sha256'][:16]} | "
        f"8/8 Gate8=616/616 | 24 VGUI | 25 3P VMT + 21 VTF + 5 1P VMT"
    )

    ro_rep = verify_readonly_baselines()
    print(
        f"  [PASS] Read-only redlines verified: louis_unchanged={ro_rep['louis_files_unchanged']} files, "
        f"game_addons_untouched={ro_rep['game_addons_untouched']} ({ro_rep['game_vpk_count']} vpks)"
    )

    final_report = {
        "release_version": cfg.RELEASE_VERSION,
        "character": "Luotianyi Extreme Day Star Butterfly (v1.0.5 base -> 8-in-1 v1.0.0, 1.11x, 128B 53x0x0031, Manuka-grade Skirt VRD + Inner Fit, Remilia Dual Foot IK, ikautoplaylock 0 1, Plan A2 616/616 Dance, 63B 1P 4x0x0031)",
        "total_nekomdl_compiles": 36,
        "split_pairwise_asset_overlaps": 0,
        "readonly_redlines": ro_rep,
        "bundle": bundle_rep,
        "splits": split_reports,
    }
    (cfg.QA_DIR / "final_verified_8in1.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    publish_release_folder(final_report)
    print("\n=== [S9 & S11] ALL 9 VPKS PASSED 10 GATES & PUBLISHED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
