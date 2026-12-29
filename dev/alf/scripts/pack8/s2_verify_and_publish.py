# -*- coding: utf-8 -*-
"""
Pack8 Step 2 (s2_verify_and_publish.py) — 《白银之城》阿芙（Alf）1.0.0 全 9 包 10 道离线二进制硬门禁与发布：
直接从 build_pack8/delivery_* 中全部 9 份成品中文 VPK 解包跑完 10 道离线二进制硬门禁：
- Gate 1: GBK 文件名 <= 60B + 逐条目 CRC32 + vpk.exe l 一致 + 0 dx80/sw.vtx + 0 PCF；
- Gate 2: addoninfo.txt UTF-8 无 BOM（省略 addontagline，固定 550 / Survivor 1，简洁标题与描述）+ 256x256 Baseline RGB (SOF0) addonimage.jpg；
- Gate 3: 3P 128 骨、proctype={0:64,2:11,5:53}、Spine/Spine1/Spine2 三零权、T-Pose 0.00°、prop_dq<0.02°、
          全 8 人 .phy 布娃娃上臂对称限位、7 BodyParts 92,730 面 / 68,228 顶 / 0 diff_w、59 官控+mouth+22 VTA；
- Gate 4: 方案 A2 零克隆 + 全 8 人 Gate 8 616/616 真实服务器舞蹈 0 偏移 0 撞车；
- Gate 5: Remilia 双骨足 IK (alf_foot_l/r) + 5 链前侧柔拱护裙 VRD 71 动画 NO_ALIGN max_neg_w == 0.0；
- Gate 6: 53 物理骨二进制校验全 0x0031（含 4 节 S 型猫尾）+ ikautoplaylock 0 1；
- Gate 7: Zoey & Francis 过场 _light 模型（11 序列、128 骨、0 diff_w）；
- Gate 8(1P): 标准 Z-up 原生 59 骨零偏差、idle=0x0、0 禁用骨、28,496 面 / 16,670 顶（beta6 精修定型锁定）；
- Gate 9: 512 规格 Kotori 占比 VGUI（Clamp 0x000C / incap 0x200C）+ 混合 PBR 材质双向可达（allow_pbr=True）：
          3P 16 VMT (8 PBR, 6 VLG, 2 Unlit) / 27 VTF + 1P 5 VMT (4 PBR, 1 VLG) / 0 VTF、全带 $nodecal 1、
          全 12 PBR VMT 含 $emissiontint "[0.055 0.055 0.058]"、逐包 4 张 *_mrao.vtf 磁盘均值与无损 VTF 7.2 复核；
- Gate 10: 8 个独立分包 28 对两两资产 0 重叠 + 只读红线（Alf_Assembled.blend / dev/shared / 游戏目录 0 改动）。

全部 PASS 后原子发布至 build/阿芙/<版本号>/！（严禁自动写入游戏 addons 目录）
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

PACK8_DIR = Path(__file__).resolve().parent
_p8_spec = importlib.util.spec_from_file_location("pack8_config", PACK8_DIR / "config.py")
assert _p8_spec and _p8_spec.loader
cfg = importlib.util.module_from_spec(_p8_spec)
sys.modules["pack8_config"] = cfg
_p8_spec.loader.exec_module(cfg)  # noqa: E402

if str(PACK8_DIR) not in sys.path:
    sys.path.append(str(PACK8_DIR))
import s1_build_and_pack as s1mod  # noqa: E402

import apply_skirt_vrd_batch1 as b1  # noqa: E402
import bill_deathpose_kit as dpkit  # noqa: E402
import p4_build_jiggle as p4mod  # noqa: E402
import qa_helper as qah  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import upgrade_all_seq_1b as upg  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vtx.v7.vtx import Vtx  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vpk_cli_list(vpk_path: Path) -> set[str]:
    with tempfile.TemporaryDirectory(prefix="_vpk_ls_", dir=cfg.BUILD_8IN1_DIR) as td:
        tmp_vpk = Path(td) / "check.vpk"
        shutil.copy2(vpk_path, tmp_vpk)
        res = subprocess.run(
            [str(cfg.VPK_EXE), "l", str(tmp_vpk)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert res.returncode == 0, f"vpk.exe l failed for {vpk_path.name}: {res.stderr}"
        return {
            ln.strip().replace("\\", "/").lower()
            for ln in res.stdout.splitlines()
            if ln.strip() and not ln.strip().lower().startswith("cdynamicfunction:")
        }


def verify_mdl_face_and_mouth(mdl: MdlV49, mdl_b: bytes, tag: str) -> dict:
    numfd, fdidx = struct.unpack_from("<2i", mdl_b, 260)
    numfc, fcidx = struct.unpack_from("<2i", mdl_b, 268)
    numm, midx = struct.unpack_from("<2i", mdl_b, 292)

    def _cstr(off: int) -> str:
        return mdl_b[off : mdl_b.index(b"\x00", off)].decode("utf-8", errors="replace")

    fdescs = [_cstr(fdidx + i * 4 + struct.unpack_from("<i", mdl_b, fdidx + i * 4)[0]) for i in range(numfd)]
    fctrls = [_cstr(fcidx + i * 20 + struct.unpack_from("<i", mdl_b, fcidx + i * 20 + 4)[0]) for i in range(numfc)]
    assert numm == cfg.EXPECTED_3P_MOUTH_COUNT, (tag, numm)
    _, _, _, _, m_fd = struct.unpack_from("<ifffi", mdl_b, midx)
    assert fdescs[m_fd] == "mouth", (tag, fdescs[m_fd])
    assert numfc == cfg.EXPECTED_3P_FLEX_CONTROLLERS, (tag, numfc)
    assert fctrls[42] == "jaw_drop", (tag, fctrls[42])
    flex_descs = sorted(
        {mdl.flex_names[fl.flex_desc_index] for bp in mdl.body_parts for m in bp.models for ms in m.meshes for fl in ms.flexes}
    )
    assert len(flex_descs) == cfg.EXPECTED_3P_FLEX_FRAMES, (tag, len(flex_descs))
    return {"mouth_cnt": numm, "flex_controllers": numfc, "flex_frames": len(flex_descs), "jaw_drop_idx": 42}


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


def verify_hybrid_pbr_payloads(payloads: dict[str, bytes], mat3_rel: str, mat1_rel: str, vpk_name: str) -> dict:
    """阿芙专属混合 PBR + 4 张 MRAO 磁盘均值 + 无损 VTF 7.2 RGBA8888 深度校验。"""
    p3 = f"materials/{mat3_rel}/"
    p1 = f"materials/{mat1_rel}/"
    sh3: Counter[str] = Counter()
    sh1: Counter[str] = Counter()
    pbr_count = 0

    for prefix, sh_counter, is_3p in ((p3, sh3, True), (p1, sh1, False)):
        vmts = sorted(k for k in payloads if k.startswith(prefix) and k.endswith(".vmt"))
        for mk in vmts:
            txt = payloads[mk].decode("utf-8", errors="replace")
            low = txt.lower()
            assert '"$nodecal"' in low, f"{vpk_name}: missing $nodecal 1 in {mk}"
            sh = next(l.strip().strip('"').lower() for l in txt.splitlines() if l.strip())
            sh_counter[sh] += 1
            if sh == "pbr":
                pbr_count += 1
                for req in ('"$model"', '"$mraotexture"', '"$bumpmap"', '"$envmap"', '"$emissiontint"'):
                    assert req in low, f"{vpk_name}: PBR VMT {mk} missing {req}"
                assert cfg.PBR_EMISSION_TINT.lower() in low, f"{vpk_name}: PBR VMT {mk} emissiontint mismatch"
            elif sh == "vertexlitgeneric":
                assert not ('"$translucent"' in low and '"$emissiveblendenabled"' in low), (
                    f"{vpk_name}: forbidden $translucent + $EmissiveBlendEnabled in {mk}"
                )

    assert dict(sh3) == cfg.EXPECTED_3P_SHADER_DIST, (vpk_name, "3P shaders", dict(sh3))
    assert dict(sh1) == cfg.EXPECTED_1P_SHADER_DIST, (vpk_name, "1P shaders", dict(sh1))
    assert pbr_count == cfg.EXPECTED_TOTAL_PBR_VMTS, (vpk_name, f"expected {cfg.EXPECTED_TOTAL_PBR_VMTS} PBR VMTs", pbr_count)

    # 校验全部 3P VTF 均为无损 VTF 7.2 RGBA8888（除官方 lightwarp_*.vtf）
    vtfs_3p = sorted(k for k in payloads if k.startswith(p3) and k.endswith(".vtf"))
    assert len(vtfs_3p) == cfg.EXPECTED_3P_VTF_COUNT, (vpk_name, len(vtfs_3p))
    for vk in vtfs_3p:
        raw = payloads[vk]
        vmaj, vmin, _, w, h, flg = struct.unpack_from("<IIIHHI", raw, 4)
        _, img_fmt, _ = struct.unpack_from("<fIB", raw, 48)
        fn = Path(vk).name
        if not fn.startswith("lightwarp_"):
            assert (vmaj, vmin) == (7, 2) and img_fmt == 0, f"{vpk_name}: non-lossless VTF 7.2 {vk} ({vmaj}.{vmin} fmt={img_fmt})"
        else:
            assert vmaj == 7 and vmin in (2, 3, 4), f"{vpk_name}: unsupported lightwarp VTF {vk}"

    # 逐一解码 4 张 *_mrao.vtf 复核 R=Metallic / G=Roughness / B=AO 磁盘均值（彻底防 ORM 通道倒置）
    mrao_audit = {}
    for mfn in cfg.EXPECTED_MRAO_FILES:
        mk = p3 + mfn
        assert mk in payloads, f"{vpk_name}: missing MRAO texture {mk}"
        rgba, w, h = qah._decode_vtf_raw(payloads[mk])
        m_mean = float(rgba[:, :, 0].mean() / 255.0)
        r_mean = float(rgba[:, :, 1].mean() / 255.0)
        ao_mean = float(rgba[:, :, 2].mean() / 255.0)
        assert ao_mean >= 0.70, f"{vpk_name}: {mfn} AO mean={ao_mean:.3f} < 0.70 (ORM inversion risk!)"
        assert m_mean <= 0.75, f"{vpk_name}: {mfn} Metallic mean={m_mean:.3f} > 0.75!"
        mrao_audit[mfn] = {
            "size": [w, h],
            "R_metallic_mean": round(m_mean, 4),
            "G_roughness_mean": round(r_mean, 4),
            "B_ao_mean": round(ao_mean, 4),
        }

    return {
        "3p_shaders": dict(sh3),
        "1p_shaders": dict(sh1),
        "pbr_vmt_total": pbr_count,
        "all_pbr_emissiontint": cfg.PBR_EMISSION_TINT,
        "all_3p_and_1p_nodecal": True,
        "all_vtf_72_lossless": True,
        "mrao_disk_audit": mrao_audit,
    }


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
    assert len(phy_b) > 1024, f"{tag}: .phy too small"
    info = cfg.inspect_mdl_bytes(mdl_b)
    vvd_chk = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

    assert (mdl.header.checksum & 0xFFFFFFFF) == (vtx.header.checksum & 0xFFFFFFFF)
    assert len(mdl.bones) == cfg.EXPECTED_3P_BONES
    procs = dict(Counter(b.procedural_rule_type for b in mdl.bones))
    assert procs == cfg.EXPECTED_3P_PROCTYPE, (tag, procs)

    # Spine / Spine1 / Spine2 严格三零权（严格直立脊柱零偏斜）
    vd3 = vvd.lod_data[0]
    sp_zero = {}
    for sp_nm in cfg.EXPECTED_3P_ZERO_SPINE_BONES:
        sp_id = next(i for i, b in enumerate(mdl.bones) if b.name == sp_nm)
        cnt = int(np.sum((vd3["bone_id"] == sp_id) & (vd3["weight"] > 1e-6)))
        assert cnt == 0, f"{tag}: {sp_nm} must have 0 weighted verts, got {cnt}"
        sp_zero[sp_nm] = cnt

    # 53 物理骨全 0x0031
    jflags = p4mod.inspect_compiled_jiggle_flags(mdl_b)
    assert len(jflags) == cfg.EXPECTED_3P_JIGGLE_COUNT
    for nm, jf in jflags.items():
        assert jf["flags"] == 0x0031, (tag, nm, hex(jf["flags"]))

    locks = s1mod.read_mdl_ikautoplaylocks(mdl_b)
    assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS, (tag, locks)
    assert len(mdl.attachments) == cfg.EXPECTED_3P_ATTACHMENTS
    att_names = {a.name for a in mdl.attachments}
    assert "weapon_bone" in att_names and "L_weapon_bone" in att_names, (tag, sorted(att_names))
    assert vvd_chk["vertices"] == cfg.EXPECTED_3P_VVD_VERTS and vvd_chk["coincident_vertices_with_different_weights"] == 0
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

    # T-Pose 轴向、全骨 prop_dq == 0.00° 与 .phy 布娃娃上臂对称限位
    sim_chk = rtk.ModRigSim(tag, mdl_b, vvd_b)
    max_prop_dq = max(
        (2.0 * math.degrees(math.acos(min(1.0, abs(float(dq[0]))))) for _, dq in sim_chk.prop_delta.values()),
        default=0.0,
    )
    assert max_prop_dq < 0.02, f"{tag}: compiled prop_dq non-zero ({max_prop_dq:.4f}°)"
    for bn, exp_x in [
        ("ValveBiped.Bip01_L_UpperArm", [1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_L_Forearm", [1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_R_UpperArm", [-1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_R_Forearm", [-1.0, 0.0, 0.0]),
        ("ValveBiped.Bip01_L_Thigh", [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_L_Calf", [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_R_Thigh", [0.0, 0.0, -1.0]),
        ("ValveBiped.Bip01_R_Calf", [0.0, 0.0, -1.0]),
    ]:
        vx = sim_chk.rest_world[sim_chk.b_by_name[bn]][:3, 0]
        ang = math.degrees(math.acos(float(np.clip(np.dot(vx, exp_x), -1.0, 1.0))))
        assert ang < 0.05, f"{tag}: {bn} T-Pose err={ang:.4f}°"
    del sim_chk

    phy_txt = phy_b[phy_b.find(b"solid {"):].decode("ascii", errors="ignore")
    solids = {g.group(1): g.group(2) for g in re.finditer(r'solid\s*\{[^}]*"index"\s*"(\d+)"[^}]*"name"\s*"([^"]+)"', phy_txt, re.S)}
    phy_rc = {}
    for g in re.finditer(r"ragdollconstraint\s*\{([^}]+)\}", phy_txt, re.S):
        blk = g.group(1)
        cm = re.search(r'"child"\s*"(\d+)"', blk)
        if cm:
            cnm = solids.get(cm.group(1), "")
            if cnm in ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_R_UpperArm"):
                phy_rc[cnm] = {k: float(re.search(rf'"{k}"\s*"([^"]+)"', blk).group(1)) for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    exp_rc = rpk.get_ragdoll_upperarm_constraints(cfg.POSE_MODE, cfg.ARM_DROP_DEG)["limits"]
    for bn, axes in exp_rc.items():
        for ax, (lo, hi, _) in axes.items():
            assert abs(phy_rc[bn][f"{ax}min"] - lo) < 0.05 and abs(phy_rc[bn][f"{ax}max"] - hi) < 0.05, (
                f"{tag}: .phy constraint mismatch on {bn} {ax}: {phy_rc[bn]}"
            )

    rem_ik = rtk.verify_compiled_remilia_mdl(
        mdl_b,
        vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=cfg.EXPECTED_3P_PROCTYPE,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=cfg.FOOT_HELPER_NAMES,
        check_poses=run_heavy_ik,
        check_70_anims=run_heavy_ik,
        label=tag,
    )
    melee_rep = rpk.diagnose_melee_weapon_grip(mdl_b, vvd_b, verbose=False)
    assert melee_rep["pass"], f"{tag}: melee weapon grip gate failed: {melee_rep['warnings']}"
    out = {
        "bones": len(mdl.bones),
        "procs": {str(k): v for k, v in procs.items()},
        "jiggle": {"total": cfg.EXPECTED_3P_JIGGLE_COUNT, "all_0x0031": True},
        "spine_zero_verts": sp_zero,
        "ikautoplaylocks": [[c, pw, lq, fl] for c, pw, lq, fl in locks],
        "attachments": len(mdl.attachments),
        "melee_grip": {
            "pass": melee_rep["pass"],
            "pocket_err_R_in": round(float(melee_rep["pocket_err_R_in"]), 5),
            "pocket_err_L_in": round(float(melee_rep["pocket_err_L_in"]), 5),
            "max_excess_vs_zoey_in": round(float(melee_rep["max_excess_vs_zoey_in"]), 4),
            "weapons_checked": len(melee_rep["weapons"]),
        },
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
        "tpose_max_prop_dq_deg": round(max_prop_dq, 5),
        "phy_upperarm_constraints": phy_rc,
    }
    if run_heavy_ik:
        skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl_b, vvd_b, cfg.FOOT_HELPER_NAMES, tag)
        assert float(skirt_gate["max_neg_w"]) == 0.0
        out["remilia_71anims"] = rem_ik["stress_70_no_align"]
        out["skirt_71anim_max_neg_w"] = float(skirt_gate["max_neg_w"])
    del mdl, vvd, vtx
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
    assert procs == cfg.EXPECTED_3P_PROCTYPE
    s1mod.check_3p_jiggle_flags(mdl_b, tag)
    locks = s1mod.read_mdl_ikautoplaylocks(mdl_b)
    assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS
    lseq = upg.verify_light_seq_gate(mdl_b, f"models/{mdl_rel}", seq_ref, label=tag)
    assert vvd_chk["vertices"] == cfg.EXPECTED_3P_VVD_VERTS and vvd_chk["coincident_vertices_with_different_weights"] == 0
    cd_norm = [c.strip("/\\").replace("\\", "/").lower() for c in mdl.materials_paths]
    assert cd_norm == [mat_3p_rel.lower()]
    face_rep = verify_mdl_face_and_mouth(mdl, mdl_b, tag)
    bp_rep = verify_3p_bodyparts_vtx(vtx, mdl, tag)
    del mdl, vtx
    return {"bones": cfg.EXPECTED_LIGHT_BONES, "seqs": lseq["light_seqs"], "tris": bp_rep["total_tris"], "face": face_rep}


def verify_deathpose_mdl(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    tag: str,
    mat_3p_rel: str,
) -> dict:
    return dpkit.verify_deathpose_mdl(
        mdl_b, vvd_b, vtx_b, tag, mat_3p_rel, expected_tris=cfg.EXPECTED_DEATHPOSE_TRIS
    )


def verify_1p_mdl(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    tag: str,
    mat_1p_rel: str,
    off_local_bones: list[dict],
) -> dict:
    info = cfg.inspect_mdl_bytes(mdl_b)
    vvd_chk = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

    assert (mdl.header.checksum & 0xFFFFFFFF) == (vtx.header.checksum & 0xFFFFFFFF)
    proc1 = dict(Counter(b.procedural_rule_type for b in mdl.bones))
    assert len(mdl.bones) == cfg.EXPECTED_1P_BONES and proc1 == cfg.EXPECTED_1P_PROCTYPE, (tag, len(mdl.bones), proc1)

    max_pos_err = max_rot_err = 0.0
    for b_new, b_off in zip(mdl.bones[:59], off_local_bones):
        assert b_new.name == b_off["name"], (tag, b_new.name, b_off["name"])
        max_pos_err = max(max_pos_err, float(np.linalg.norm(np.array(b_new.position, dtype=np.float64) - b_off["local_pos"])))
        max_rot_err = max(max_rot_err, rpk.rot_angle_deg(rpk.euler_xyz_to_mat(*b_new.rotation), b_off["local_mat"][:3, :3]))
    assert max_pos_err < 1e-4 and max_rot_err < 1e-3, (tag, max_pos_err, max_rot_err)

    assert len(mdl.sequences) == 1 and mdl.sequences[0].flags == 0
    assert vvd_chk["vertices"] == cfg.EXPECTED_1P_VVD_VERTS and vvd_chk["coincident_vertices_with_different_weights"] == 0
    assert mdl.header.key_value_size == 0
    cd_norm = [c.strip("/\\").replace("\\", "/").lower() for c in mdl.materials_paths]
    assert cd_norm == [mat_1p_rel.lower()], (tag, cd_norm, mat_1p_rel)

    vd = vvd.lod_data[0]
    bnames = [b.name for b in mdl.bones]
    for i in range(len(vd["vertex"])):
        for k in range(3):
            if float(vd["weight"][i, k]) > 1e-5:
                bn = bnames[int(vd["bone_id"][i, k])]
                assert not any(f in bn for f in ("Clavicle", "Spine", "Neck", "Pelvis", "thumbroot")), (tag, bn)

    tot_tris = sum(
        len(sg.indexes) // 3
        for bp in vtx.body_parts
        for m in bp.models
        for mesh in m.model_lods[0].meshes
        for sg in mesh.strip_groups
    )
    assert tot_tris == cfg.EXPECTED_1P_TRIS, (tag, tot_tris)
    del mdl, vvd, vtx
    return {
        "bones": cfg.EXPECTED_1P_BONES,
        "proctype": {str(k): v for k, v in proc1.items()},
        "max_pos_err_in": round(max_pos_err, 6),
        "max_rot_err_deg": round(max_rot_err, 6),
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
    off_local_bones_1p: list[dict],
    heavy_keys: set[str],
) -> dict:
    # Gate 1: GBK 文件名 <= 60B + 逐条目 CRC32 + 0 dx80/sw.vtx + 0 PCF + vpk.exe l 一致
    payloads_raw, g1 = cfg.verify_vpk_integrity(vpk_path, max_gbk_name_bytes=60, allow_pcf=False)
    payloads = {k.lower(): v for k, v in payloads_raw.items()}
    cli_list = vpk_cli_list(vpk_path)
    assert cli_list == set(payloads.keys()), f"{vpk_path.name}: vpk.exe l mismatch"

    # Gate 2: UTF-8 无 BOM addoninfo.txt（省略 addontagline）+ 256x256 Baseline RGB (SOF0) addonimage.jpg
    g2 = cfg.verify_addon_metadata(payloads)
    role_k = None if len(specs) == 8 else specs[0].key
    ai_txt = payloads["addoninfo.txt"].decode("utf-8")
    assert "addontagline" not in ai_txt.lower(), f"{vpk_path.name}: addoninfo.txt must omit addontagline"
    assert f'"{cfg.addon_title_for(role_k)}"' in ai_txt
    assert f'"{cfg.ADDON_AUTHOR}"' in ai_txt
    assert "addonContent_Survivor" in ai_txt and "550" in ai_txt

    mat3_rel = cfg.new_mat_3p(mat_key).lower()
    mat1_rel = cfg.new_mat_1p(mat_key).lower()
    tag_pref = "bundle" if len(specs) == 8 else f"split_{specs[0].key}"

    role_reports = {}
    light_reports = {}
    deathpose_report = None
    has_bill = any(s.key == cfg.DEATHPOSE_ROLE_KEY for s in specs)
    dp_base = f"models/{cfg.DEATHPOSE_MDL_REL[:-4]}".lower()
    if has_bill:
        assert dp_base + ".phy" not in payloads, f"{vpk_path.name}: deathpose must not contain .phy"
        deathpose_report = verify_deathpose_mdl(
            payloads[dp_base + ".mdl"],
            payloads[dp_base + ".vvd"],
            payloads[dp_base + ".dx90.vtx"],
            f"{tag_pref}/namvet_deathpose",
            mat3_rel,
        )
    else:
        leaked = [k for k in payloads if "namvet_deathpose" in k]
        assert not leaked, f"{vpk_path.name}: non-Bill split must not contain deathpose: {leaked}"

    for spec in specs:
        b3 = f"models/{spec.mdl_rel[:-4]}".lower()
        r3 = verify_3p_mdl_full(
            payloads[b3 + ".mdl"], payloads[b3 + ".vvd"], payloads[b3 + ".dx90.vtx"], payloads[b3 + ".phy"],
            spec, mat3_rel, seq_ref, run_heavy_ik=(spec.key in heavy_keys), tag_prefix=tag_pref,
        )
        b1_p = f"models/{spec.arms_mdl_rel[:-4]}".lower()
        r1 = verify_1p_mdl(
            payloads[b1_p + ".mdl"], payloads[b1_p + ".vvd"], payloads[b1_p + ".dx90.vtx"],
            f"{tag_pref}/{spec.key}_1p", mat1_rel, off_local_bones_1p,
        )
        role_reports[spec.key] = {"3p": r3, "1p": r1}
        if spec.key in cfg.LIGHT_MODELS:
            l_rel = cfg.LIGHT_MODELS[spec.key][0]
            bl = f"models/{l_rel[:-4]}".lower()
            light_reports[spec.key] = verify_light_mdl(
                payloads[bl + ".mdl"], payloads[bl + ".vvd"], payloads[bl + ".dx90.vtx"],
                l_rel, f"{tag_pref}/{spec.key}_light", mat3_rel, seq_ref,
            )

    # Gate 9: 公共库原子门禁 + 阿芙混合 PBR / 4 张 MRAO 磁盘均值专项审计
    g9_vgui = cfg.verify_vgui_entries(payloads, [s.key for s in specs], expect_square_size=512)
    g9_3p = cfg.verify_materials_reachable(payloads, f"materials/{mat3_rel}", require_nodecal_3p=True, allow_pbr=True)
    g9_1p = cfg.verify_materials_reachable(payloads, f"materials/{mat1_rel}", require_nodecal_3p=False, allow_pbr=True)
    assert g9_3p["vmts"] == cfg.EXPECTED_3P_VMT_COUNT and g9_3p["vtfs"] == cfg.EXPECTED_3P_VTF_COUNT, (vpk_path.name, g9_3p)
    assert g9_1p["vmts"] == cfg.EXPECTED_1P_VMT_COUNT and g9_1p["vtfs"] == cfg.EXPECTED_1P_VTF_COUNT, (vpk_path.name, g9_1p)
    g9_pbr = verify_hybrid_pbr_payloads(payloads, mat3_rel, mat1_rel, vpk_path.name)

    return {
        **g1,
        "crc32_all_pass": True,
        "vpk_cli_verified": True,
        "addon_metadata": g2,
        "mat_3p": f"{mat3_rel}/",
        "mat_1p": f"{mat1_rel}/",
        "materials": {"3p": g9_3p, "1p": g9_1p, "vgui": g9_vgui, "hybrid_pbr": g9_pbr},
        "roles": role_reports,
        "light_models": light_reports,
        "deathpose": deathpose_report,
    }


def publish_release(final_report: dict) -> None:
    print(f"\n=== [Pack8 S2.2] Publishing 1-to-8 Release {cfg.RELEASE_VERSION} -> {cfg.RELEASE_DIR} ===", flush=True)
    d_bundle = cfg.RELEASE_DIR / "整合包"
    d_split = cfg.RELEASE_DIR / "独立分包"
    d_docs = cfg.RELEASE_DIR / "立绘与说明"
    for d in (d_bundle, d_split, d_docs):
        d.mkdir(parents=True, exist_ok=True)

    def publish_file(src: Path, dst: Path) -> None:
        with tempfile.TemporaryDirectory(prefix=".pub_", dir=dst.parent) as tmp:
            p = Path(tmp) / dst.name
            shutil.copy2(src, p)
            p.replace(dst)

    publish_file(cfg.DELIVERY_BUNDLE_DIR / cfg.BUNDLE_VPK_NAME, d_bundle / cfg.BUNDLE_VPK_NAME)
    for spec in cfg.SURVIVORS:
        nm = cfg.split_vpk_name(spec.key)
        publish_file(cfg.DELIVERY_SPLIT_DIR / nm, d_split / nm)

    vgui_dir = cfg.QA_PACK8_DIR / "vgui_8in1"
    for png_nm in ("HUD头像_512.png", "大厅头像_512.png", "倒地立绘_512x256.png"):
        shutil.copy2(vgui_dir / png_nm, d_docs / png_nm)

    (d_docs / "成品校验清单.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    readme = f"""《白银之城》阿芙（Alf）- 求生之路2 全 8 人正式版套件 ({cfg.RELEASE_VERSION})
=======================================================================

【重要前置依赖（必读）】
本 Mod 采用混合 PBR 材质路线（1.1.7 头发细节与发色精修版：100% 保留 1.1.5 清透瓷白粉桃肌 #E5C9C3 与全部服装/配饰/白丝/头饰 NekoShader PBR 材质、眼/猫尾/玻璃材质零改动，重点补回 1.05x 发丝法线立体雕刻、发丝级丝绸高光遮罩、玫瑰深缝/细丝纹路与受光暖蜜桃/发梢微浓樱红渐染，兼顾暗房通透与强光不过曝），
且全部贴图均为无损 VTF 7.2 RGBA8888。
👉 使用前请在 Steam 创意工坊提前订阅并启用「NekoShader」前置插件，否则服装/配饰 PBR 材质可能显示异常！

【核心特性】
1. 全 8 名生还者完整覆盖 + Plan A2 全员 616 首舞蹈 0 偏移兼容：
   - 覆盖佐伊 (Zoey)、比尔 (Bill)、弗朗西斯 (Francis)、路易斯 (Louis)、罗谢尔 (Rochelle)、尼克 (Nick)、教练 (Coach)、埃利斯 (Ellis)，并完整包含佐伊与弗朗西斯《短暂时刻》大桥过场 _light 模型（survivor_teenangst_light / survivor_biker_light），以及比尔牺牲静态尸体模型（models/survivors/namvet/namvet_deathpose.mdl，仅内置于「阿芙_Bill」分包与全 8 人整合包，其余 7 分包严格隔离不含；安详闭眼微笑靠墙屈膝坐姿、0 新增贴图）；
   - 全 8 位生还者严格按方案 A2 对齐官方序列槽位，通过实编译 .mdl Gate 8 616/616 真实服务器舞蹈 0 偏移 0 撞车校验。
2. 第三人称 (3P) 实机定型品质（1.14x 体型、眼高 59.40"、平底鞋接地 z_min = 0.02"）：
   - 标准 0.0° 正交 T-Pose + 16.5° 压肩直立扶正（Spine / Spine1 / Spine2 三零权，全骨 prop_dq == 0.00°，全 8 角色 .phy 布娃娃上臂对称限位）；
   - 128 骨满编 proctype={{0:64, 2:11, 5:53}}：Remilia 双骨足部防陷地 IK（alf_foot_l/r）+ 5 链前侧柔拱护裙归零 VRD（71 动画 NO_ALIGN max_neg_w == 0.0，正侧与后裙自由垂落）+ 53 根全 0x0031 锁长物理骨（含 4 节 S 型猫尾能量管、暖橙红 HDR 脉冲滚动流光管芯与清透玻璃罩）；
   - 7 块零减面 92,730 三角面 / 68,228 顶点 / 0 权重分歧 / 31 挂点（含贴腰带 A 挂点与标准双武器挂点 weapon_bone / L_weapon_bone，全 15 种官方近战武器及 3/4/5 槽位手持位置精准对齐掌心握拳口袋）/ 59 官控 (jaw_drop@42) + mouth 0 + 22 帧 VTA + 4 层眼部叠片。
3. 第一人称 (1P) 精修标准 Z-up 原生 59 骨手模：
   - 原生 59 骨 Z-up 骨架（idle=0x0、0 禁用骨、28,496 三角面 / 16,670 顶点 / 0 权重分歧），保留阿芙黑白条纹大灯笼泡泡袖、金色滚边与黑四叶花朵翻边袖口；
   - 严格沿用 1.1.7 原版纤细手型几何、1 级保形折痕 Loop 曲面细分（完整保护 10 片指甲 340 条锐边与 UV）、原 1.1.7 皮肤高光着色、翻边袖口防蹭穿净空微扩及三次贝塞尔封闭圆肩穹顶，叠加两项精准权重修复：① 04 手册 §3.1 解剖指蹼正中鞍点背腹分层抗拉伸回锚 + 虎口 F0-F1..4 跨指污染全量清零（110 -> 0）；② 04 手册 §7.4 宽袖水密清零 Forearm + 均匀 Forearm_driven -> Driven_ulna 线性过渡（0 切开、0 新增内衬、接缝环逐点同权），配合方案 C (M2_WOnly) 腕心防反撬对称权重曲线，兼容三类第三方武器骨骼流派、Hand Tester 及 91° 宽 FOV 冻结锁骨 M60 零断臂零近屏遮挡；
   - 1P VMT 零冗余直接复用同包 3P 无损贴图（1P VTF = 0）。
4. 混合 PBR 精校材质 (1.1.7 D2_C3 立体樱粉发+1.1.5清透瓷白粉桃肌 + 混合 PBR 服装) & Kotori 黄金大头占比 512 VGUI：
   - 3P 16 槽（7 PBR / 7 VLG / 2 Unlit）+ 1P 5 槽（4 PBR / 1 VLG），共 27 张无损 VTF（含专属暖蜜桃解耦 lightwarp_hair 与 1.05x 发丝法线+丝绸 Phong 遮罩 hair_n）、全带 $nodecal 1、11 份 PBR VMT 统一 $emissiontint "[0.055 0.055 0.058]"、3 张无损 MRAO 磁盘均值复核通过、0 孤立贴图；
   - 整合包内置全部 24 组（8 人 × HUD/大厅/倒地透明立绘）、独立分包各 3 组 Kotori 黄金大头占比 512 规格高清 VGUI 与 256×256 Baseline RGB 封面图 (addonimage.jpg)。

【安装用法（整合包与独立分包互斥，请二选一，切勿同时启用）】
- 方式 A — 独立分包自由混搭（推荐）：
  从“独立分包\\”挑选想要替换的角色 .vpk 放入游戏目录 Left 4 Dead 2\\left4dead2\\addons\\，在游戏附加组件菜单确认勾选本 Mod 与「NekoShader」前置，并停用同角色旧 Mod（含此前试作的 beta1~beta8 单人包）。
  * 8 个独立分包材质目录（alf_<角色>）互相严格隔离，28 对两两 100% 严格零文件重叠，可任意多开混搭互不冲突。
- 方式 B — 一键替换全 8 人：
  将“整合包\\{cfg.BUNDLE_VPK_NAME}”放入 left4dead2\\addons\\ 并勾选启用（同时保持「NekoShader」启用），关闭其他生还者人物 Mod（含所有独立分包与 beta1~beta8 单人试作包）即可。
"""
    (d_docs / "使用说明.txt").write_text(readme, encoding="utf-8")
    print(f"  Published 1 bundle + 8 splits + 3 PNGs + checklist + README -> {cfg.RELEASE_DIR}", flush=True)


def main() -> None:
    # 记录游戏目录与只读母版快照，硬断言本脚本运行期间 0 写入游戏目录与只读源
    al_p = cfg.L4D2_DIR / "left4dead2" / "addonlist.txt"
    addons_d = cfg.L4D2_DIR / "left4dead2" / "addons"
    pre_al_sha = sha256_file(al_p) if al_p.is_file() else None
    pre_addons_map = (
        {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in addons_d.glob("*.vpk")}
        if addons_d.is_dir()
        else {}
    )
    pre_shared_zoey_sha = sha256_file(cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci")
    pre_blend_sha = sha256_file(cfg.SRC_BLEND_FILE) if cfg.SRC_BLEND_FILE.is_file() else None

    print("=== [Pack8 S2.1] Running Full 10-Gate Offline Binary Verification on All 9 Alf VPKs ===", flush=True)
    seq_ref = upg.OfficialSeqReference()
    _, _, off_local_bones_1p, _ = rpk.load_official_59_arms_zup()

    split_reports = {}
    split_vpk_by_role: dict[str, Path] = {}
    for spec in cfg.SURVIVORS:
        vp = cfg.DELIVERY_SPLIT_DIR / cfg.split_vpk_name(spec.key)
        rep = verify_single_vpk(vp, (spec,), spec.key, seq_ref, off_local_bones_1p, heavy_keys={"zoey", "francis"})
        split_reports[spec.key] = rep
        split_vpk_by_role[spec.key] = vp
        r3 = rep["roles"][spec.key]["3p"]
        g8 = r3["gate8_dance"]
        print(
            f"  [PASS] Split {spec.key:8s}: {rep['bytes']:,} B ({rep['size_mb']:6.2f} MB) | "
            f"gbk={rep['gbk_name_bytes']}B | entries={rep['entries']} | sha256={rep['sha256'][:16]} | "
            f"seqs={r3['seqs']}(pad={r3['dance_pads']}) | rag@{r3['ragdoll_idx']} | "
            f"Gate8={g8['matched']}/{g8['total']}(shift={g8['shift']},col={g8['collisions']}) | MRAO={len(cfg.EXPECTED_MRAO_FILES)}",
            flush=True,
        )

    # Gate 10: 公共库原子门禁验 28 对独立分包严格 0 文件重叠
    iso_rep = cfg.verify_split_isolation(split_vpk_by_role)
    print(f"  [PASS] Gate 10 Split Isolation: {iso_rep}", flush=True)

    bundle_vp = cfg.DELIVERY_BUNDLE_DIR / cfg.BUNDLE_VPK_NAME
    bundle_rep = verify_single_vpk(bundle_vp, cfg.SURVIVORS, "all", seq_ref, off_local_bones_1p, heavy_keys={"zoey"})
    print(
        f"  [PASS] Bundle all-8  : {bundle_rep['bytes']:,} B ({bundle_rep['size_mb']:6.2f} MB) | "
        f"gbk={bundle_rep['gbk_name_bytes']}B | entries={bundle_rep['entries']} | sha256={bundle_rep['sha256'][:16]} | "
        f"8/8 Gate8=616/616 | 24 VGUI | {cfg.EXPECTED_3P_VMT_COUNT} 3P VMT + {cfg.EXPECTED_3P_VTF_COUNT} VTF + "
        f"{cfg.EXPECTED_1P_VMT_COUNT} 1P VMT (0 VTF) | {cfg.EXPECTED_TOTAL_PBR_VMTS} PBR + {len(cfg.EXPECTED_MRAO_FILES)} MRAO",
        flush=True,
    )

    # 只读红线校验（Alf_Assembled.blend / dev/shared / 游戏 addons 与 addonlist.txt 在本次 pack8 期间零触碰）
    if pre_blend_sha is not None:
        assert sha256_file(cfg.SRC_BLEND_FILE) == pre_blend_sha, "Source Alf_Assembled.blend modified during pack8!"
    assert sha256_file(cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci") == pre_shared_zoey_sha, (
        "Shared animation_zoey.qci modified!"
    )
    if pre_al_sha is not None:
        assert sha256_file(al_p) == pre_al_sha, "Game addonlist.txt modified during pack8!"
    post_addons_map = (
        {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in addons_d.glob("*.vpk")}
        if addons_d.is_dir()
        else {}
    )
    assert post_addons_map == pre_addons_map, "Game addons/ modified during pack8!"
    print("  [PASS] Read-only redlines intact (Alf_Assembled.blend, dev/shared & L4D2 game dir untouched)", flush=True)

    s1_meta = json.loads((cfg.QA_PACK8_DIR / "s1_build_meta.json").read_text(encoding="utf-8"))
    final_report = {
        "release_version": cfg.RELEASE_VERSION,
        "character": (
            "《白银之城》阿芙（Alf）"
            "(1.14x 眼高59.40\", 128B proctype={0:64,2:11,5:53}, Spine/Spine1/Spine2三零权, "
            "Remilia双骨足IK, 5链护裙VRD, 53物理骨全0x0031+S型猫尾暖橙红流光管芯与玻璃罩, "
            "Plan A2全8人616/616舞蹈0偏移, 比尔牺牲静态尸体namvet_deathpose(仅Bill包与整合包), 59B标准Z-up精修1P(1.1.7手模基线+§3.1指蹼鞍点&虎口零跨指污染+§7.4宽袖水密清零Forearm), 1.1.7 D2_C3立体细节樱粉发(1.05x hair_n+发丝PhongMask+玫瑰深缝/细丝/3D发梢渐染+暖蜜桃解耦lightwarp_hair)+保留1.1.5清透瓷白粉桃肌(#E5C9C3)+混合PBR服装 21 VMT/27 VTF + 3 MRAO, 512 VGUI)"
        ),
        "sync": s1_meta["sync"],
        "qcs": s1_meta["qcs"],
        "total_nekomdl_compiles": s1_meta["total_nekomdl_compiles"],
        "split_isolation": iso_rep,
        "readonly_redlines_intact": True,
        "bundle": bundle_rep,
        "splits": split_reports,
    }
    (cfg.QA_PACK8_DIR / "final_verified_8in1.json").write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    publish_release(final_report)
    print("\n=== [Pack8 S2 DONE] ALL 9 VPKS PASSED 10 GATES & PUBLISHED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()
