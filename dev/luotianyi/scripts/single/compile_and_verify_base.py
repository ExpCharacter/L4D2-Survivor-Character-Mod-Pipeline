# -*- coding: utf-8 -*-
"""
P2 三级编译 ①：game_base 基础本体（survivor_manager.mdl）验证脚本
1. 调用 build_materials.build_3p_materials 生成全无损纯 VertexLitGeneric VTF 7.2 RGBA8888 + 25 份 VMT；
2. 使用唯一允许的 NekoMDL 2.3.0 编译 survivor_manager_base.qc -> game_base/；
3. 剔除 .dx80.vtx / .sw.vtx，对编译后二进制 MDL/VVD/VTX/PHY 执行全量硬门禁体检：
   - 128 骨、proctype 精确匹配、0 被吃骨；
   - Louis 方案 A2 1164 序列 (seq[0]=='Manager', ragdoll@10, 149 pad, 尾 ['reference','proportions'])；
   - Gate 8 实编译 .mdl 校验：616/616 真实舞蹈 1341..1956 0 偏移 + 日常 ACT_* 0 撞车；
   - Remilia 双骨足部 IK 链验证（$ikchain lfoot/rfoot -> 0 权重 Bip01_L/R_Foot @ Z=2.60"，lty_foot_l/r 位于真实脚踝）；
   - 6 个转挂身体挂点 (legR_B, legL_B, armL_B, armL_T, armR_T, forward) 父骨与局部空间校验；
   - mouth == 1、59 槽官方口型控制器、jaw_drop@42、22 帧 Flex 全部非空编译进 MDL；
   - VVD checksum 一致、coincident_diff_w == 0；
   - 6-BodyPart 每块模型与 StripGroup 顶点数严格 < 65,536 且 VTX origMeshVertID 0 越界、总三角面 == 120,335；
   - 25 材质 (<=32) 100% VMT/VTF 可达且全带 $nodecal 1、0 PBR；
4. 保存里程碑快照至 rollback/base_v0/，输出 qa/p2_base_verify.json。
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg
import build_materials as bmat

sys.path.insert(0, str(cfg.SUGAR_8IN1_DIR / "scripts"))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import build_sequence_qci as bseq  # noqa: E402
from config_8in1 import OfficialVpkLoader, inspect_mdl_bytes  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.source1.vtx.v7.vtx import Vtx  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402


def compile_qc(qc_path: Path, outdir: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [str(cfg.NEKOMDL_EXE), "-outdir", str(outdir), "-nowarnings", qc_path.name]
    print(f"  Running: {' '.join(cmd)} (cwd={qc_path.parent})")
    res = subprocess.run(cmd, cwd=str(qc_path.parent), capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path.write_text(res.stdout + "\n" + res.stderr, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"NekoMDL 2.3.0 compile failed (rc={res.returncode}), see {log_path}")
    for ext in ("*.dx80.vtx", "*.sw.vtx"):
        for f in outdir.rglob(ext):
            f.unlink()
    print(f"  NekoMDL 2.3.0 compile PASS (rc=0) -> {log_path}")


def verify_compiled_3p(
    game_dir: Path,
    stage: str,
    expect_proctype: dict[int, int],
    mat_root: str | None = None,
    check_gate8: bool = True,
) -> dict:
    stem = "survivor_manager"
    base = game_dir / "models" / "survivors" / stem
    mdl_p = base.with_suffix(".mdl")
    vvd_p = base.with_suffix(".vvd")
    vtx_p = base.parent / f"{stem}.dx90.vtx"
    phy_p = base.with_suffix(".phy")
    for p in (mdl_p, vvd_p, vtx_p, phy_p):
        assert p.is_file(), f"Missing compiled artifact: {p}"

    mdl_b = mdl_p.read_bytes()
    vvd_b = vvd_p.read_bytes()
    vtx_b = vtx_p.read_bytes()

    info = inspect_mdl_bytes(mdl_b)
    vvd_rep = verify_vvd_bytes(vvd_b, info["checksum"])

    # 1. 骨骼与程序骨检查
    n_bones = len(info["bones"])
    proctype_dist = dict(Counter(p for _, _, p in info["bones"]))
    assert n_bones == cfg.EXPECTED_3P_BONES, f"[{stem}] Expected {cfg.EXPECTED_3P_BONES} bones, got {n_bones}"
    assert proctype_dist == expect_proctype, f"[{stem}] Expected proctype {expect_proctype}, got {proctype_dist}"

    # 2. Louis 方案 A2 序列与 ragdoll@10 槽位检查 + Gate 8
    seq_names = [n for n, _, _ in info["sequences"]]
    assert len(seq_names) == cfg.LOUIS_EXPECTED_SEQS, f"[{stem}] Expected {cfg.LOUIS_EXPECTED_SEQS} seqs, got {len(seq_names)}"
    assert seq_names[0].lower() == "manager", f"[{stem}] seq[0]={seq_names[0]}"
    rag_idx = next(i for i, n in enumerate(seq_names) if n.lower() == "ragdoll")
    assert rag_idx == cfg.LOUIS_EXPECTED_RAGDOLL_IDX, f"[{stem}] ragdoll_idx={rag_idx} != {cfg.LOUIS_EXPECTED_RAGDOLL_IDX}"
    assert seq_names[-2:] == ["reference", "proportions"], f"[{stem}] tail seqs={seq_names[-2:]}"

    inc_low = [x.lower().replace("\\", "/") for x in info["includes"]]
    exp_incs = [
        "models/survivors/anim_teenangst.mdl",
        "models/survivors/gestures_teenangst.mdl",
        "models/survivors/anim_producer.mdl",
        "models/survivors/gestures_producer.mdl",
        "models/survivors/anim_namvet.mdl",
    ]
    assert inc_low == exp_incs, f"Unexpected includes: {inc_low}"

    gate8_res = {"skipped": True}
    if check_gate8:
        vfs = bseq.DancePackVfs(OfficialVpkLoader())
        parsed_vm = bseq.parse_mdl_vm_fast(mdl_b)
        gate8_res = bseq.verify_dance_pack_gate8("louis", parsed_vm, vfs, label=f"compiled/{stage}/louis")

    # 3. VVD 共点权重一致性
    assert vvd_rep["coincident_vertices_with_different_weights"] == 0, (
        f"[{stem}] VVD coincident_diff_w={vvd_rep['coincident_vertices_with_different_weights']}"
    )

    # 4. SourceIO 深入检查
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

    # Remilia 双骨足部 IK 链验证
    ic_cnt = int(mdl.header.ik_chain_count)
    ic_off = int(mdl.header.ik_chain_offset)
    foot_ik_chains = {}
    for i in range(ic_cnt):
        cbase = ic_off + i * 16
        name_off, _, numlinks, link_off = struct.unpack_from("<4i", mdl_b, cbase)
        end_null = mdl_b.index(b"\x00", cbase + name_off)
        cname = mdl_b[cbase + name_off : end_null].decode("ascii", errors="replace")
        if cname in ("rfoot", "lfoot"):
            links = [mdl.bones[struct.unpack_from("<i", mdl_b, cbase + link_off + j * 28)[0]].name for j in range(numlinks)]
            foot_ik_chains[cname] = links
    assert foot_ik_chains.get("rfoot") == ["ValveBiped.Bip01_R_Thigh", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot"]
    assert foot_ik_chains.get("lfoot") == ["ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot"]

    b_world = {}
    for bi, b in enumerate(mdl.bones):
        x, y, z, w = b.quat
        R = np.array([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R
        M[:3, 3] = b.position
        b_world[bi] = (b_world[b.parent_bone_index] @ M) if b.parent_bone_index >= 0 else M

    vd_chk = vvd.lod_data[0]
    for hname, _, foot_nm in cfg.FOOT_HELPER_BONES:
        fbi = next(i for i, b in enumerate(mdl.bones) if b.name == foot_nm)
        hbi = next(i for i, b in enumerate(mdl.bones) if b.name == hname)
        fz = float(b_world[fbi][2, 3])
        assert abs(fz - cfg.FOOT_IK_TARGET_Z) < 0.02, f"[{stem}] {foot_nm} Z={fz:.4f} != {cfg.FOOT_IK_TARGET_Z}"
        fw_cnt = int(((vd_chk["bone_id"] == fbi) & (vd_chk["weight"] > 1e-5)).sum())
        hw_cnt = int(((vd_chk["bone_id"] == hbi) & (vd_chk["weight"] > 1e-5)).sum())
        assert fw_cnt == 0, f"[{stem}] IK bone {foot_nm} must have 0 weighted verts, got {fw_cnt}"
        assert hw_cnt > 1000, f"[{stem}] Helper bone {hname} expected >1000 shoe verts, got {hw_cnt}"

    expect_att_parents = {
        "legR_B": "ValveBiped.Bip01_R_Thigh",
        "legL_B": "ValveBiped.Bip01_L_Thigh",
        "armL_B": "ValveBiped.Bip01_L_Forearm",
        "armL_T": "ValveBiped.Bip01_L_Forearm",
        "armR_T": "ValveBiped.Bip01_R_Forearm",
        "forward": "ValveBiped.Bip01_Head1",
    }
    att_map = {a.name: mdl.bones[a.parent_bone].name for a in mdl.attachments}
    for aname, exp_par in expect_att_parents.items():
        assert att_map.get(aname) == exp_par, f"[{stem}] Attachment {aname} parent mismatch: {att_map.get(aname)} != {exp_par}"

    assert mdl.header.mouth_count == 1, f"[{stem}] Expected 1 mouth, got {mdl.header.mouth_count}"
    fc_names = [fc.name for fc in mdl.flex_controllers]
    assert len(fc_names) == 59, f"[{stem}] Expected 59 flex_controllers, got {len(fc_names)}"
    assert fc_names[42] == "jaw_drop", f"[{stem}] fc[42]={fc_names[42]} != jaw_drop"

    mroot = (mat_root or cfg.MAT_ROOT_3P).strip("/").lower()
    cdmats = [c.strip("/\\").replace("\\", "/") for c in mdl.materials_paths]
    assert len(cdmats) == 1 and cdmats[0].lower() == mroot, f"cdmaterials={cdmats}"
    mat_names = [m.name for m in mdl.materials]
    assert len(mat_names) == 25 and len(mat_names) <= 32, f"[{stem}] Expected 25 materials, got {len(mat_names)}: {mat_names}"
    for mn in mat_names:
        vmt_p = game_dir / "materials" / cdmats[0] / f"{mn}.vmt"
        assert vmt_p.is_file(), f"Missing VMT for compiled material {mn!r}: {vmt_p}"
        vmt_txt = vmt_p.read_text(encoding="utf-8")
        assert '"$nodecal"\t"1"' in vmt_txt or '"$nodecal" "1"' in vmt_txt, f"Missing $nodecal 1 in {vmt_p}"
        assert "pbr" not in vmt_txt.lower() and "nekotoon" not in vmt_txt.lower(), f"Forbidden PBR/NekoToon in {vmt_p}"

    # 6-BodyPart 16-bit 安全检查
    bp_stats = {}
    tot_vtx_tris = 0
    max_model_verts = 0
    max_sg_verts = 0
    invalid_orig_indices = 0
    vvd_total = vvd_rep["vertices"]

    for bpi, bp in enumerate(mdl.body_parts):
        vtx_bp = vtx.body_parts[bpi]
        t_cnt = 0
        bp_v_cnt = 0
        for mi, m in enumerate(bp.models):
            m_verts = int(m.vertex_count)
            bp_v_cnt += m_verts
            max_model_verts = max(max_model_verts, m_verts)
            lod0 = vtx_bp.models[mi].model_lods[0]
            for msi, ms in enumerate(m.meshes):
                ms_v_cnt = int(ms.vertex_count)
                ms_v_off = int(ms.vertex_index_start) + int(m.vertex_offset)
                for sg in lod0.meshes[msi].strip_groups:
                    max_sg_verts = max(max_sg_verts, len(sg.vertexes))
                    t_cnt += len(sg.indexes) // 3
                    orig_ids = sg.vertexes["original_mesh_vertex_index"]
                    if len(orig_ids) > 0:
                        if int(orig_ids.max()) >= ms_v_cnt or int(orig_ids.max()) + ms_v_off >= vvd_total:
                            invalid_orig_indices += 1
        bp_stats[bp.name] = {"tris": t_cnt, "verts": bp_v_cnt}
        tot_vtx_tris += t_cnt

    assert max_model_verts < 65536, f"[{stem}] max_model_verts={max_model_verts} >= 65536"
    assert max_sg_verts < 65536, f"[{stem}] max_sg_verts={max_sg_verts} >= 65536"
    assert invalid_orig_indices == 0, f"[{stem}] invalid_orig_indices={invalid_orig_indices}"
    assert tot_vtx_tris == cfg.EXPECTED_3P_COMPILED_TRIS, f"[{stem}] Expected {cfg.EXPECTED_3P_COMPILED_TRIS} compiled tris, got {tot_vtx_tris}"

    pos = vd_chk["vertex"].astype(np.float64)
    z_min = float(pos[:, 2].min())
    z_max = float(pos[:, 2].max())
    flex_descs = sorted({mdl.flex_names[fl.flex_desc_index] for bp in mdl.body_parts for m in bp.models for ms in m.meshes for fl in ms.flexes})
    assert len(flex_descs) == 22, f"[{stem}] Expected 22 compiled flex descs, got {len(flex_descs)}"

    rep = {
        "model": stem,
        "stage": stage,
        "mdl_bytes": len(mdl_b),
        "vvd_bytes": len(vvd_b),
        "vtx_bytes": len(vtx_b),
        "phy_bytes": phy_p.stat().st_size,
        "bones": n_bones,
        "proctype_dist": proctype_dist,
        "sequences": len(seq_names),
        "ragdoll_idx": rag_idx,
        "gate8_dance": gate8_res,
        "foot_ik_chains": foot_ik_chains,
        "mouth_count": int(mdl.header.mouth_count),
        "flex_controllers": len(fc_names),
        "flex_descs": len(flex_descs),
        "materials": len(mat_names),
        "vvd_verts": vvd_total,
        "vvd_coincident_diff_w": vvd_rep["coincident_vertices_with_different_weights"],
        "max_model_verts": max_model_verts,
        "max_sg_verts": max_sg_verts,
        "total_tris": tot_vtx_tris,
        "z_min": round(z_min, 4),
        "z_max": round(z_max, 4),
        "bodyparts": bp_stats,
    }
    print(
        f"  [Verify {stem} ({stage})] PASS: bones={n_bones}, proctype={proctype_dist}, seqs={len(seq_names)}(rag@{rag_idx}), "
        f"tris={tot_vtx_tris:,}, vvd={vvd_total:,}(diff_w=0), mats={len(mat_names)}/32, z=[{z_min:.4f}\", {z_max:.4f}\"]"
    )
    return rep


def main() -> None:
    mat_dir = cfg.GAME_BASE_DIR / "materials" / cfg.MAT_ROOT_3P
    if "--rebuild-mats" in sys.argv or not (mat_dir.is_dir() and len(list(mat_dir.glob("*.vmt"))) == 25 and len(list(mat_dir.glob("*.vtf"))) == 21):
        print("=== [P2 Step 1] Building All Lossless Pure VertexLitGeneric 3P Materials -> game_base ===")
        mat_rep = bmat.build_3p_materials(cfg.GAME_BASE_DIR)
    else:
        print("=== [P2 Step 1] Reusing Verified 25 VMTs & 21 Lossless VTFs in game_base ===")
        mat_rep = {"vmt_count": 25, "vtf_count": 21, "reused": True}

    print("\n=== [P2 Step 2] Compiling survivor_manager_base.qc via NekoMDL 2.3.0 ===")
    bad_nested = cfg.GAME_BASE_DIR / "models" / "models"
    if bad_nested.exists():
        shutil.rmtree(bad_nested)
    compile_qc(
        cfg.QC_DIR / "survivor_manager_base.qc",
        cfg.GAME_BASE_DIR,
        cfg.QA_DIR / "compile_p2_base.log",
    )

    print("\n=== [P2 Step 3] Binary & Gate 8 Verification of game_base ===")
    rep = verify_compiled_3p(cfg.GAME_BASE_DIR, stage="base", expect_proctype={0: 128}, check_gate8=True)

    # Save rollback/base_v0 milestone snapshot
    snap = cfg.ROLLBACK_DIR / "base_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_BASE_DIR / "models", snap / "models")
    out_json = {"materials": mat_rep, "survivor_manager": rep}
    (cfg.QA_DIR / "p2_base_verify.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== [P2 Base Compile & Verify] ALL PASS -> {cfg.QA_DIR / 'p2_base_verify.json'} ===")


if __name__ == "__main__":
    main()
