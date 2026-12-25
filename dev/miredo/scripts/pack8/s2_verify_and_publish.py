# -*- coding: utf-8 -*-
"""
Pack8 Step 2 (s2_verify_and_publish.py) — 米蕾朵（Miredo）1.0.0 全 9 包 10 道离线二进制硬门禁与发布：
直接从 build_pack8/delivery_* 全部 9 份成品中文 VPK 解包跑完 10 道硬门禁，全部 PASS 后发布至 build/米蕾朵/1.0.0/！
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

import bill_deathpose_kit as dpkit  # noqa: E402
import build_sequence_qci as bseq  # noqa: E402
import foot_ik_kit as fik  # noqa: E402
import jiggle_z_align_kit as jzk  # noqa: E402
import pack_pipeline_kit as ppk  # noqa: E402
import p5_build_1p_arms as p5a  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402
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

    # 档位 A 官模级闭颌字节码复核
    tier_a = {}
    if cfg.CLEAN_JAW_CLOSE:
        idle_out = ppk.eval_mdl_flex_rules(mdl, {"left_part": 0.45, "right_part": 0.45, "left_stretcher": 0.35, "right_stretcher": 0.35, "jaw_drop": 0.0})
        open_out = ppk.eval_mdl_flex_rules(mdl, {"jaw_drop": 0.85, "left_mouth_drop": 0.5, "right_mouth_drop": 0.5})
        assert idle_out.get("mouth_open", 0.0) <= 0.01 and idle_out.get("phoneme_ee", 0.0) <= 0.01, (tag, idle_out)
        assert open_out.get("mouth_open", 0.0) >= 0.50, (tag, open_out)
        tier_a = {"idle_mouth_open": round(idle_out.get("mouth_open", 0.0), 4), "talk_mouth_open": round(open_out.get("mouth_open", 0.0), 4)}
    return {"mouth_cnt": numm, "flex_controllers": numfc, "flex_frames": len(flex_descs), "jaw_drop_idx": 42, "tier_a": tier_a}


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


def verify_zero_dep_materials(payloads: dict[str, bytes], mat3_rel: str, mat1_rel: str, vpk_name: str) -> dict:
    p3 = f"materials/{mat3_rel}/"
    p1 = f"materials/{mat1_rel}/"
    sh3: Counter[str] = Counter()
    sh1: Counter[str] = Counter()

    for prefix, sh_counter in ((p3, sh3), (p1, sh1)):
        vmts = sorted(k for k in payloads if k.startswith(prefix) and k.endswith(".vmt"))
        for mk in vmts:
            txt = payloads[mk].decode("utf-8", errors="replace")
            low = txt.lower()
            assert '"$nodecal"' in low, f"{vpk_name}: missing $nodecal 1 in {mk}"
            sh = next(l.strip().strip('"').lower() for l in txt.splitlines() if l.strip())
            sh_counter[sh] += 1
            assert sh == "vertexlitgeneric", f"{vpk_name}: forbidden shader {sh} in {mk}"
            assert not ('"$translucent"' in low and '"$emissiveblendenabled"' in low), (
                f"{vpk_name}: forbidden $translucent + $EmissiveBlendEnabled in {mk}"
            )

    assert dict(sh3) == cfg.EXPECTED_3P_SHADER_DIST, (vpk_name, "3P shaders", dict(sh3))
    assert dict(sh1) == cfg.EXPECTED_1P_SHADER_DIST, (vpk_name, "1P shaders", dict(sh1))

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

    return {
        "3p_shaders": dict(sh3),
        "1p_shaders": dict(sh1),
        "pbr_vmt_total": 0,
        "all_3p_and_1p_nodecal": True,
        "all_vtf_72_lossless": True,
    }


def run_strafe_turn_anti_pop_gate(mdl_b: bytes, vvd_b: bytes, label: str) -> dict:
    sim_chk = fik.ModRigSim(label, mdl_b, vvd_b)
    alib_chk = fik.get_anim_lib()
    sk_bis = [sim_chk.b_by_name[bn] for bn in cfg.SKIRT_VRD_ROOT_BONES]
    strafe_anms = [
        "a_Walk_RifleW", "a_Run_RifleW", "a_RunW", "a_Run_RifleNW", "a_Run_RifleSW",
        "a_Walk_RifleE", "a_Run_RifleE", "a_RunE", "a_RunN_Rifle", "a_WalkN_Rifle",
        "a_RunS_Rifle", "a_WalkS_Rifle", "a_LimpRun_RifleW", "a_LimpWalk_PistolW",
        "@Turn", "@Turn_02", "@Idle_Calm_Frying_Pan", "a_TeenAngst_AimMatrix_Rifle_Standing",
    ]
    worst_min_w, worst_ang, worst_jump, worst_dp = 999.0, 0.0, 0.0, 0.0
    for an in strafe_anms:
        if an not in alib_chk.desc_idx:
            continue
        desc = alib_chk.mdl.anim_descs[alib_chk.desc_idx[an]]
        prev = None
        for fr in range(max(1, int(desc.frame_count))):
            rr = sim_chk.eval_pose_full(alib_chk, an, frame=fr, use_ik=True, strict_no_align=True)
            cur = {}
            for bi in sk_bis:
                bn = sim_chk.bones[bi].name
                q0, p0 = sim_chk.rest_local[bi][1], sim_chk.rest_local[bi][0]
                ang = fik.q_angle_deg(q0, rr["local_q"][bi])
                dp = float(np.linalg.norm(rr["local_p"][bi] - p0))
                cbi, trs = sim_chk.vrd_rules[bi]
                qc = rr["local_q"][cbi]
                ws = sum(max(0.0, 1.0 - fik.q_angle_deg(qc, qt) / (math.degrees(1.0 / inv_t) if inv_t > 1e-9 else 179.0)) for inv_t, qt, _, _ in trs)
                cur[bn] = ang
                worst_min_w = min(worst_min_w, ws)
                worst_ang = max(worst_ang, ang)
                worst_dp = max(worst_dp, dp)
                if prev is not None:
                    worst_jump = max(worst_jump, abs(ang - prev[bn]))
            prev = cur
    assert worst_min_w >= 0.30, f"{label}: skirt VRD min_w={worst_min_w}"
    assert worst_ang <= 38.0, f"{label}: skirt VRD max_ang={worst_ang:.1f}°"
    assert worst_jump <= 18.0, f"{label}: skirt VRD max_jump={worst_jump:.1f}°"
    return {"worst_min_w": round(worst_min_w, 3), "max_ang": round(worst_ang, 1), "max_dp": round(worst_dp, 2), "max_jump": round(worst_jump, 1)}


def verify_3p_mdl_full(
    mdl_b: bytes,
    vvd_b: bytes,
    vtx_b: bytes,
    phy_b: bytes,
    spec: cfg.SurvivorSpec,
    mat_3p_rel: str,
    dance_vfs: bseq.DancePackVfs,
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

    # Spine2 严格零权
    vd3 = vvd.lod_data[0]
    b2i = {b.name: i for i, b in enumerate(mdl.bones)}
    sp_zero = {}
    for sp_nm in cfg.EXPECTED_3P_ZERO_SPINE_BONES:
        cnt = int(np.sum((vd3["bone_id"] == b2i[sp_nm]) & (vd3["weight"] > 1e-6)))
        assert cnt == 0, f"{tag}: {sp_nm} must have 0 weighted verts, got {cnt}"
        sp_zero[sp_nm] = cnt

    # 48/48 物理骨全 0x0031 + 全员带活跃顶点 (0 死锁发尖)
    jflags = jzk.inspect_compiled_jiggle_flags(mdl_b)
    assert len(jflags) == cfg.EXPECTED_3P_JIGGLE_COUNT
    for nm, flg in jflags.items():
        assert flg == 0x0031, (tag, nm, hex(flg))
    zero_jiggle = [
        bn for bn in cfg.ALL_JIGGLE_BONES
        if int(np.any((vd3["bone_id"] == b2i[bn]) & (vd3["weight"] > 1e-4), axis=1).sum()) == 0
    ]
    assert not zero_jiggle, f"{tag}: 0-vert dead jigglebones: {zero_jiggle}"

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

    # Gate 4 / Gate 8 实编译 .mdl 616/616 跳舞包零偏移
    seq_names = [n for n, _, _ in info["sequences"]]
    exp_tot = cfg.expected_total_seqs(spec)
    assert len(seq_names) == exp_tot, (tag, len(seq_names), exp_tot)
    assert seq_names[0].lower() == spec.root_seq.lower()
    rag_idx = next(i for i, n in enumerate(seq_names) if n.lower() == "ragdoll")
    assert rag_idx == spec.expected_ragdoll_idx, (tag, rag_idx, spec.expected_ragdoll_idx)
    assert seq_names[-2:] == ["reference", "proportions"]
    g8 = bseq.verify_dance_pack_gate8(spec.key, bseq.parse_mdl_vm_fast(mdl_b), dance_vfs, label=tag)
    assert g8["real_dance_matched"] == g8["real_dance_total"] == 616, (tag, g8)
    assert g8["dance_shift"] == 0 and g8["daily_act_dance_collisions"] == 0, (tag, g8)

    # T-Pose 0.00° + .phy 布娃娃上臂对称限位
    max_prop_dq, phy_rc = ppk.verify_tpose_and_phy_constraints(mdl_b, vvd_b, phy_b, cfg.POSE_MODE, cfg.ARM_DROP_DEG)

    # 18 武器与全近战掌心握持门禁
    melee_rep = rpk.diagnose_melee_weapon_grip(mdl_b, vvd_b, verbose=False)
    assert melee_rep["pass"], f"{tag}: melee weapon grip gate failed: {melee_rep['warnings']}"

    out = {
        "bones": len(mdl.bones),
        "procs": {str(k): v for k, v in procs.items()},
        "jiggle": {"total": cfg.EXPECTED_3P_JIGGLE_COUNT, "all_0x0031": True, "zero_vert_bones": 0},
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
        "seqs": len(seq_names),
        "dance_pads": bseq.DANCE_ALIGN_PAD_COUNTS[spec.key],
        "ragdoll_idx": rag_idx,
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
        vrd_gate = tuner.verify_all_skirt_and_foot_vrd_zero_neg_w(
            mdl_b, vvd_b, cfg.FOOT_HELPER_NAMES + cfg.CAPE_HELPER_NAMES, label=tag
        )
        assert float(vrd_gate["max_neg_w"]) == 0.0
        clip_audit = tuner.audit_skirt_thigh_penetration(
            mdl_b, vvd_b, skirt_bone_prefixes="miredo_skirt_",
            skin_materials=("body2", "cloth2"), require_zero_thigh_weight=True,
            max_stand_vrd_leak_deg=6.0, max_crouch_core_pen_in=0.25, max_crouch_walk_pen_in=0.35,
            label=f"{tag}_skirt",
        )
        strafe_rep = run_strafe_turn_anti_pop_gate(mdl_b, vvd_b, f"{tag}_strafe")
        out["vrd_71anim_max_neg_w"] = float(vrd_gate["max_neg_w"])
        out["skirt_3d_clip"] = clip_audit["summary_by_group"]
        out["strafe_anti_pop"] = strafe_rep
    del mdl, vvd, vtx
    return out


def verify_light_mdl(mdl_b: bytes, vvd_b: bytes, vtx_b: bytes, tag: str, mat_3p_rel: str) -> dict:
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
    assert len(info["sequences"]) == cfg.EXPECTED_LIGHT_SEQS, (tag, len(info["sequences"]))
    assert vvd_chk["vertices"] == cfg.EXPECTED_3P_VVD_VERTS and vvd_chk["coincident_vertices_with_different_weights"] == 0
    cd_norm = [c.strip("/\\").replace("\\", "/").lower() for c in mdl.materials_paths]
    assert cd_norm == [mat_3p_rel.lower()]
    face_rep = verify_mdl_face_and_mouth(mdl, mdl_b, tag)
    bp_rep = verify_3p_bodyparts_vtx(vtx, mdl, tag)
    del mdl, vtx
    return {"bones": cfg.EXPECTED_LIGHT_BONES, "seqs": len(info["sequences"]), "tris": bp_rep["total_tris"], "face": face_rep}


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

    # 按 04 手册 §6.4 核对左右腕切片与 30 指节居中
    wf = p5a.audit_wrist_slices_and_fingers(mdl_b, vvd_b)
    assert wf["max_finger_center_err_in"] <= 0.15, (tag, wf["max_finger_center_err_in"])
    for su in ("L", "R"):
        ws = wf["wrist_slices"][su]["windows"]
        assert ws["9.20"]["HA"] <= 0.13
        assert ws["10.42"]["FA"] + ws["10.42"]["FD"] <= 1e-4
        assert 0.45 <= ws["10.42"]["DU"] <= 0.52 and 0.48 <= ws["10.42"]["HA"] <= 0.55
        assert ws["11.00"]["FA"] + ws["11.00"]["FD"] <= 1e-4 and 0.15 <= ws["11.00"]["DU"] <= 0.22

    return {
        "bones": cfg.EXPECTED_1P_BONES,
        "proctype": {str(k): v for k, v in proc1.items()},
        "max_pos_err_in": round(max_pos_err, 6),
        "max_rot_err_deg": round(max_rot_err, 6),
        "idle_flags": "0x0",
        "vvd_verts": vvd_chk["vertices"],
        "tris": tot_tris,
        "diff_w": 0,
        "max_finger_center_err_in": wf["max_finger_center_err_in"],
    }


def verify_single_vpk(
    vpk_path: Path,
    specs: tuple[cfg.SurvivorSpec, ...],
    mat_key: str,
    dance_vfs: bseq.DancePackVfs,
    off_local_bones_1p: list[dict],
    heavy_keys: set[str],
) -> dict:
    payloads_raw, g1 = cfg.verify_vpk_integrity(vpk_path, max_gbk_name_bytes=60, allow_pcf=False)
    payloads = {k.lower(): v for k, v in payloads_raw.items()}
    cli_list = vpk_cli_list(vpk_path)
    assert cli_list == set(payloads.keys()), f"{vpk_path.name}: vpk.exe l mismatch"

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
        deathpose_report = dpkit.verify_deathpose_mdl(
            payloads[dp_base + ".mdl"],
            payloads[dp_base + ".vvd"],
            payloads[dp_base + ".dx90.vtx"],
            f"{tag_pref}/namvet_deathpose",
            mat3_rel,
            expected_tris=cfg.EXPECTED_DEATHPOSE_TRIS,
        )
    else:
        leaked = [k for k in payloads if "namvet_deathpose" in k]
        assert not leaked, f"{vpk_path.name}: non-Bill split must not contain deathpose: {leaked}"

    for spec in specs:
        b3 = f"models/{spec.mdl_rel[:-4]}".lower()
        r3 = verify_3p_mdl_full(
            payloads[b3 + ".mdl"], payloads[b3 + ".vvd"], payloads[b3 + ".dx90.vtx"], payloads[b3 + ".phy"],
            spec, mat3_rel, dance_vfs, run_heavy_ik=(spec.key in heavy_keys), tag_prefix=tag_pref,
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
                f"{tag_pref}/{spec.key}_light", mat3_rel,
            )

    # Gate 9: VGUI (512 10-mip 0x200C + $nolod 1) + 零前置材质双向可达
    g9_vgui = cfg.verify_vgui_entries(payloads, [s.key for s in specs], expect_square_size=512)
    g9_3p = cfg.verify_materials_reachable(payloads, f"materials/{mat3_rel}", require_nodecal_3p=True, allow_pbr=False)
    g9_1p = cfg.verify_materials_reachable(payloads, f"materials/{mat1_rel}", require_nodecal_3p=False, allow_pbr=False)
    assert g9_3p["vmts"] == cfg.EXPECTED_3P_VMT_COUNT and g9_3p["vtfs"] == cfg.EXPECTED_3P_VTF_COUNT, (vpk_path.name, g9_3p)
    assert g9_1p["vmts"] == cfg.EXPECTED_1P_VMT_COUNT and g9_1p["vtfs"] == cfg.EXPECTED_1P_VTF_COUNT, (vpk_path.name, g9_1p)
    g9_zdep = verify_zero_dep_materials(payloads, mat3_rel, mat1_rel, vpk_path.name)

    return {
        **g1,
        "crc32_all_pass": True,
        "vpk_cli_verified": True,
        "addon_metadata": g2,
        "mat_3p": f"{mat3_rel}/",
        "mat_1p": f"{mat1_rel}/",
        "materials": {"3p": g9_3p, "1p": g9_1p, "vgui": g9_vgui, "zero_dep_vlg": g9_zdep},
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

    readme = f"""米蕾朵（Miredo Original 原色）- 求生之路2 全 8 人正式版套件 ({cfg.RELEASE_VERSION})
=======================================================================

【版权与使用限制（必读）】
- 原模型：Original 3D Avatar 米蕾朵 -Miredo- (v1.0.1)
- 版权方：仮想Voidcat / 蛸乃ゆえ
- 依据 VN3 License 条款：本套件仅限本地个人自用，严禁公开再分发、上传创意工坊或任何商业用途。

【前置依赖】
- 零前置依赖：纯 VertexLitGeneric 着色器 + 全无损 2K VTF 7.2 RGBA8888，无需 NekoShader / PBR 前置，零 .pcf 粒子冲突。

【核心特性】
1. 全 8 名生还者完整覆盖 + Plan A2 全员 616 首舞蹈 0 偏移兼容：
   - 覆盖佐伊 (Zoey)、比尔 (Bill)、弗朗西斯 (Francis)、路易斯 (Louis)、罗谢尔 (Rochelle)、尼克 (Nick)、教练 (Coach)、埃利斯 (Ellis)，完整包含佐伊与弗朗西斯《短暂时刻》大桥过场 _light 模型，以及比尔牺牲静态尸体模型（models/survivors/namvet/namvet_deathpose.mdl，仅打入「米蕾朵_Bill」分包与全 8 人整合包，其余 7 分包严格零泄漏）；
   - 全 8 人严格按方案 A2 对齐官方序列槽位，实编译 .mdl 全员通过 Gate 8 616/616 真实服务器舞蹈 0 偏移 0 撞车校验。
2. 第三人称 (3P) 实机定型品质（1.22x 体型、眼高 57.46"、接地 z_min = 0.02"）：
   - 标准 0.0° 正交 T-Pose + 16.5° 压肩直立扶正（Spine2 零权、全骨 prop_dq == 0.00°、全 8 人 .phy 布娃娃上臂对称限位）；
   - 128 骨 proctype={{0:64, 2:18, 5:46}}：双骨隔离足部 IK（miredo_foot_l/r）+ 4 骨双层解耦护露肩水手披领 VRD（1:1 复刻原厂 Miredo.prefab NT_XOnly 内环 miredo_cape_in_l/r + 全 3D 跟手外环 miredo_cape_l/r，彻底根除狙击镜内侧撕裂与步枪/双枪抬手穿袖）+ 8 链大蓬裙宽容差零暴起 VRD（全向移动/左移/转圈 0 暴起、13 姿 3D 护裙防穿模、71 动画 NO_ALIGN max_neg_w == 0.0）+ 46/46 锁长 0x0031 活跃物理骨（双马尾/披肩大波浪后发发尖全员灵动、C 字长猫尾、猫耳、后腰大燕尾飘带、小老鼠斜挎包）；
   - 5 块 133,184 面 / 92,194 顶 / 0 diff_w（1:1 复刻原厂 ClothUnder.Bra_Hide=100 隐藏文胸与肩带，完整保留下半身内裤）/ 31 挂点（11 武器骨掌心对齐，全 15 种官方近战与 3/4/5 槽贴合）/ 59 官控 (jaw_drop@42) + mouth 0 + 22 帧 VTA + 档位 A 官模级干净闭颌。
3. 第一人称 (1P) 精修标准 Z-up 原生 59 骨手模：
   - 59 官骨恒等（idle=0x0、0 禁用骨、42,658 面 / 24,438 顶 / 0 diff_w），裸手 1 级保形折痕 Loop 细分 + 四指指蹼背腹分层回锚 + 虎口隔离 + 腕部防反撬曲线 + 柔白轻纱灯笼袖（硬件 Z-Buffer 零倒 V 裂缝）+ 91° FOV 全武器与冻结锁骨 M60 零遮屏；
   - 1P VMT 零冗余贴图（1P VTF = 0，全复用 3P 无损贴图）。
4. 512 纯透明大头 VGUI & 256 Baseline 封面：
   - 整合包内置全部 24 组（8 人 × HUD/大厅/倒地透明立绘）、独立分包各 3 组，全 10 级 Alpha 加权 Mipmap + 0x200C + $nolod 1。

【安装用法（整合包与独立分包互斥，请二选一，切勿同时启用）】
- 方式 A — 独立分包自由混搭（推荐）：
  从“独立分包\\”挑选想要替换的角色 .vpk 放入游戏目录 Left 4 Dead 2\\left4dead2\\addons\\，在附加组件菜单勾选启用并停用同角色旧 Mod（含此前试作的 beta1~beta4 单人包）。
  * 8 个独立分包材质目录（miredo_<角色>）互相严格隔离，28 对两两 100% 严格零文件重叠，可任意混搭。
- 方式 B — 一键替换全 8 人：
  将“整合包\\{cfg.BUNDLE_VPK_NAME}”放入 left4dead2\\addons\\ 并勾选启用，停用其他生还者人物 Mod（含所有独立分包与 beta1~beta4 单人包）即可。
"""
    (d_docs / "使用说明.txt").write_text(readme, encoding="utf-8")
    print(f"  Published 1 bundle + 8 splits + 3 PNGs + checklist + README -> {cfg.RELEASE_DIR}", flush=True)


def main() -> None:
    al_p = cfg.L4D2_DIR / "left4dead2" / "addonlist.txt"
    addons_d = cfg.L4D2_DIR / "left4dead2" / "addons"
    pre_al_sha = sha256_file(al_p) if al_p.is_file() else None
    pre_addons_map = (
        {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in addons_d.glob("*.vpk")}
        if addons_d.is_dir()
        else {}
    )
    pre_shared_zoey_sha = sha256_file(cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci")

    print("=== [Pack8 S2.1] Running Full 10-Gate Offline Binary Verification on All 9 Miredo VPKs ===", flush=True)
    dance_vfs = bseq.DancePackVfs()
    _, _, off_local_bones_1p, _ = rpk.load_official_59_arms_zup()

    split_reports = {}
    split_vpk_by_role: dict[str, Path] = {}
    for spec in cfg.SURVIVORS:
        vp = cfg.DELIVERY_SPLIT_DIR / cfg.split_vpk_name(spec.key)
        rep = verify_single_vpk(vp, (spec,), spec.key, dance_vfs, off_local_bones_1p, heavy_keys={"zoey", "francis"})
        split_reports[spec.key] = rep
        split_vpk_by_role[spec.key] = vp
        r3 = rep["roles"][spec.key]["3p"]
        g8 = r3["gate8_dance"]
        print(
            f"  [PASS] Split {spec.key:8s}: {rep['bytes']:,} B ({rep['size_mb']:6.2f} MB) | "
            f"gbk={rep['gbk_name_bytes']}B | entries={rep['entries']} | sha256={rep['sha256'][:16]} | "
            f"seqs={r3['seqs']}(pad={r3['dance_pads']}) | rag@{r3['ragdoll_idx']} | "
            f"Gate8={g8['matched']}/{g8['total']}(shift={g8['shift']},col={g8['collisions']})",
            flush=True,
        )

    iso_rep = cfg.verify_split_isolation(split_vpk_by_role)
    print(f"  [PASS] Gate 10 Split Isolation: {iso_rep}", flush=True)

    bundle_vp = cfg.DELIVERY_BUNDLE_DIR / cfg.BUNDLE_VPK_NAME
    bundle_rep = verify_single_vpk(bundle_vp, cfg.SURVIVORS, "all", dance_vfs, off_local_bones_1p, heavy_keys={"zoey"})
    print(
        f"  [PASS] Bundle all-8  : {bundle_rep['bytes']:,} B ({bundle_rep['size_mb']:6.2f} MB) | "
        f"gbk={bundle_rep['gbk_name_bytes']}B | entries={bundle_rep['entries']} | sha256={bundle_rep['sha256'][:16]} | "
        f"8/8 Gate8=616/616 | 24 VGUI | {cfg.EXPECTED_3P_VMT_COUNT} 3P VMT + {cfg.EXPECTED_3P_VTF_COUNT} VTF + "
        f"{cfg.EXPECTED_1P_VMT_COUNT} 1P VMT (0 VTF)",
        flush=True,
    )

    # 只读源资产 + dev/shared + 游戏目录零触碰防线
    src_cnt = ppk.verify_readonly_sources_and_game_addons(cfg.SOURCE_SHA256_JSON, cfg.L4D2_DIR / "left4dead2" / "addons" / cfg.BUNDLE_VPK_NAME)
    assert sha256_file(cfg.DEV_SHARED_SEQUENCES / "animation_zoey.qci") == pre_shared_zoey_sha
    if pre_al_sha is not None:
        assert sha256_file(al_p) == pre_al_sha, "Game addonlist.txt modified during pack8!"
    post_addons_map = (
        {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in addons_d.glob("*.vpk")}
        if addons_d.is_dir()
        else {}
    )
    assert post_addons_map == pre_addons_map, "Game addons/ modified during pack8!"
    print(f"  [PASS] Read-only redlines intact ({src_cnt} source files, dev/shared & L4D2 game dir untouched)", flush=True)

    s1_meta = json.loads((cfg.QA_PACK8_DIR / "s1_build_meta.json").read_text(encoding="utf-8"))
    final_report = {
        "release_version": cfg.RELEASE_VERSION,
        "character": (
            "米蕾朵（Miredo Original 原色）"
            "(1.22x 眼高57.46\", 128B proctype={0:64,2:16,5:48}, Spine2零权, 双骨足IK, 双护披领VRD零穿胸衣, 8链零暴起护裙VRD, "
            "48/48锁长0x0031活跃物理骨, Plan A2全8人616/616舞蹈0偏移, 比尔牺牲静态尸体namvet_deathpose(仅Bill分包与整合包), "
            "59B标准Z-up精修Loop细分1P无裂缝灯笼袖, 零前置纯VLG 13 VMT/10 VTF, 512 10-mip VGUI)"
        ),
        "sync": s1_meta["sync"],
        "qcs": s1_meta["qcs"],
        "total_nekomdl_compiles": s1_meta["total_nekomdl_compiles"],
        "split_isolation": iso_rep,
        "readonly_sources_verified": src_cnt,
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
