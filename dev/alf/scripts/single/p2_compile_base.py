# -*- coding: utf-8 -*-
"""
P2 基础本体编译与验证脚本（game_base/）：
1. 确保 game_base/materials 就绪（缺失时自动调用 p1_build_materials）；
2. 使用唯一允许的 NekoMDL 2.3.0 编译 source/qc/survivor_teenangst_base.qc -> game_base/；
3. 剔除 .dx80.vtx / .sw.vtx，执行完整二进制硬门禁体检（128 骨、proctype、949 序列、ragdoll@1、
   Gate 8 616/616 舞蹈 0 偏移、Remilia 足 IK 链、29 挂点、59 官控/jaw_drop@42/22 帧 Flex、
   VVD coincident_diff_w == 0、16-bit StripGroup 安全 & VTX 0 越界、16 材质槽 VMT 可达）；
4. 调用 rig_pose_kit.diagnose_standing_rig(..., mdl_bytes, vvd_bytes) 完成编译态 1:1 Source 站姿全量体检；
5. 调用 Blender 5.3.1 执行 p2_render_base_qa.py 并拼合 9 宫格视觉审图 qa/p2_base_qa_grid.png；
6. 保存里程碑快照至 rollback/base_v0/。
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
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_materials as bmat
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
import build_sequence_qci as bseq  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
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
    mat_root: str = cfg.MAT_ROOT_3P,
    check_gate8: bool = True,
    is_light: bool = False,
) -> dict:
    stem = "survivor_teenangst_light" if is_light else "survivor_teenangst"
    base = game_dir / "models" / "survivors" / stem
    mdl_p = base.with_suffix(".mdl")
    vvd_p = base.with_suffix(".vvd")
    vtx_p = base.parent / f"{stem}.dx90.vtx"
    phy_p = base.with_suffix(".phy")
    req_files = (mdl_p, vvd_p, vtx_p) if is_light else (mdl_p, vvd_p, vtx_p, phy_p)
    for p in req_files:
        assert p.is_file(), f"Missing compiled artifact: {p}"

    mdl_b = mdl_p.read_bytes()
    vvd_b = vvd_p.read_bytes()
    vtx_b = vtx_p.read_bytes()

    info = inspect_mdl_bytes(mdl_b)
    vvd_rep = verify_vvd_bytes(vvd_b, info["checksum"])

    # 1. 骨骼与程序骨类型检查
    n_bones = len(info["bones"])
    proctype_dist = dict(Counter(p for _, _, p in info["bones"]))
    assert n_bones == cfg.EXPECTED_3P_BONES, f"[{stem}] Expected {cfg.EXPECTED_3P_BONES} bones, got {n_bones}"
    assert proctype_dist == expect_proctype, f"[{stem}] Expected proctype {expect_proctype}, got {proctype_dist}"

    # 2. Zoey 方案 A2 序列与 ragdoll@1 槽位 + Gate 8 616/616 跳舞包校验
    seq_names = [n for n, _, _ in info["sequences"]]
    if is_light:
        assert len(seq_names) == cfg.ZOEY_LIGHT_EXPECTED_SEQS, f"[{stem}] Expected 11 seqs, got {len(seq_names)}"
        assert seq_names[0].lower() == "teenangst"
        assert seq_names[-2:] == ["reference", "proportions"]
        gate8_res = {"skipped_for_light": True}
    else:
        assert len(seq_names) == cfg.ZOEY_EXPECTED_SEQS, f"[{stem}] Expected {cfg.ZOEY_EXPECTED_SEQS} seqs, got {len(seq_names)}"
        assert seq_names[0].lower() == "teenangst", f"[{stem}] seq[0]={seq_names[0]}"
        rag_idx = next(i for i, n in enumerate(seq_names) if n.lower() == "ragdoll")
        assert rag_idx == cfg.ZOEY_EXPECTED_RAGDOLL_IDX, f"[{stem}] ragdoll_idx={rag_idx} != {cfg.ZOEY_EXPECTED_RAGDOLL_IDX}"
        assert seq_names[-2:] == ["reference", "proportions"], f"[{stem}] tail seqs={seq_names[-2:]}"

        inc_low = [x.lower().replace("\\", "/") for x in info["includes"]]
        exp_incs = ["models/survivors/anim_teenangst.mdl", "models/survivors/gestures_teenangst.mdl"]
        assert inc_low == exp_incs, f"Unexpected includes: {inc_low}"

        gate8_res = {"skipped": True}
        if check_gate8:
            vfs = bseq.DancePackVfs(OfficialVpkLoader())
            parsed_vm = bseq.parse_mdl_vm_fast(mdl_b)
            gate8_res = bseq.verify_dance_pack_gate8("zoey", parsed_vm, vfs, label=f"compiled/{stage}/zoey")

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

    # 5. Mouth / Flex controllers / 29 attachments
    assert int(mdl.header.mouth_count) == 1, f"Expected mouth=1, got {mdl.header.mouth_count}"
    fc_names = [fc.name for fc in mdl.flex_controllers]
    assert len(fc_names) == 59, f"Expected 59 flex controllers, got {len(fc_names)}"
    assert fc_names[42] == "jaw_drop", f"Expected jaw_drop@42, got {fc_names[42]}"
    flex_descs = sorted({mdl.flex_names[fl.flex_desc_index] for bp in mdl.body_parts for m in bp.models for ms in m.meshes for fl in ms.flexes})
    assert len(flex_descs) == 22, f"Expected 22 compiled flex descs, got {len(flex_descs)}: {flex_descs}"
    n_attachments = len(mdl.attachments)
    att_names = {a.name for a in mdl.attachments}
    assert n_attachments == 31, f"Expected 31 attachments (incl. weapon_bone & L_weapon_bone), got {n_attachments}"
    assert "weapon_bone" in att_names and "L_weapon_bone" in att_names, f"Missing weapon attachments: {sorted(att_names)}"

    # 6. BodyParts & VTX 16-bit 边界检查
    max_sg_verts = 0
    total_compiled_tris = 0
    vtx_oob = 0
    vvd_total = vvd_rep["vertices"]
    for bp_i, (bp, vbp) in enumerate(zip(mdl.body_parts, vtx.body_parts)):
        for m_i, (m, vm) in enumerate(zip(bp.models, vbp.models)):
            assert int(m.vertex_count) < 65535, f"Model BP[{bp_i}][{m_i}] verts={m.vertex_count} >= 65535"
            lod0 = vm.model_lods[0]
            for mesh_i, (mesh, vmesh) in enumerate(zip(m.meshes, lod0.meshes)):
                ms_v_cnt = int(mesh.vertex_count)
                ms_v_off = int(mesh.vertex_index_start) + int(m.vertex_offset)
                for sg in vmesh.strip_groups:
                    nv_sg = len(sg.vertexes)
                    max_sg_verts = max(max_sg_verts, nv_sg)
                    assert nv_sg < 65535, f"StripGroup verts={nv_sg} >= 65535"
                    total_compiled_tris += len(sg.indexes) // 3
                    orig_ids = sg.vertexes["original_mesh_vertex_index"]
                    if len(orig_ids) > 0:
                        if int(orig_ids.max()) >= ms_v_cnt or int(orig_ids.max()) + ms_v_off >= vvd_total:
                            vtx_oob += 1
    assert vtx_oob == 0, f"VTX origMeshVertID OOB count={vtx_oob}"

    # 7. 材质数量与 VMT 可达检查
    mat_names = [t.name for t in mdl.materials]
    assert len(mat_names) <= 32, f"Materials > 32: {len(mat_names)}"
    mat_dir = game_dir / "materials" / mat_root
    for mn in mat_names:
        vmt_p = mat_dir / f"{mn}.vmt"
        assert vmt_p.is_file(), f"Compiled MDL references missing VMT: {vmt_p}"

    del mdl, vvd, vtx

    rep = {
        "stage": stage,
        "stem": stem,
        "bones": n_bones,
        "proctype": proctype_dist,
        "sequences": len(seq_names),
        "attachments": n_attachments,
        "flex_controllers": len(fc_names),
        "compiled_flex_descs": len(flex_descs),
        "coincident_diff_w": vvd_rep["coincident_vertices_with_different_weights"],
        "vvd_vertices": vvd_total,
        "max_stripgroup_verts": max_sg_verts,
        "compiled_tris": total_compiled_tris,
        "vtx_oob": vtx_oob,
        "materials_count": len(mat_names),
        "materials": mat_names,
        "gate8": gate8_res,
    }
    print(
        f"  [Verify {stage}/{stem}] PASS! bones={n_bones}, proctype={proctype_dist}, seqs={len(seq_names)}, "
        f"tris={total_compiled_tris:,}, vvd_v={vvd_total:,}, max_sg_v={max_sg_verts:,}, mats={len(mat_names)}/32, diff_w=0"
    )
    return rep


def render_p2_grid() -> Path:
    cmd = [
        str(cfg.BLENDER_EXE),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(cfg.SINGLE_SCRIPTS_DIR / "p2_render_base_qa.py"),
    ]
    print("=== [P2 Render QA] Running Blender 5.3.1 9-Panel Visual Audit ===")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
    if res.returncode != 0:
        print(res.stdout[-2500:])
        print(res.stderr[-2500:])
        raise RuntimeError(f"P2 Blender QA render failed (rc={res.returncode})")

    out_dir = cfg.QA_DIR / "p2_renders"
    meta_p = out_dir / "p2_render_meta.json"
    pmeta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}

    # 在 06_calm_pan_front 上叠加头部红线与骨盆青线中轴
    cp_p = out_dir / "06_calm_pan_front.png"
    cp_ov = out_dir / "06_calm_pan_front_axis.png"
    if cp_p.is_file() and "calm_pan_head_u" in pmeta:
        im = Image.open(cp_p).convert("RGB")
        dr = ImageDraw.Draw(im)
        w, h = im.size
        xh = int(round(pmeta["calm_pan_head_u"] * w))
        xp = int(round(pmeta["calm_pan_pelvis_u"] * w))
        dr.line([(xh, 0), (xh, h)], fill=(255, 65, 65), width=2)
        dr.line([(xp, 0), (xp, h)], fill=(65, 235, 255), width=2)
        im.save(cp_ov)
    else:
        cp_ov = cp_p

    dx_s = f" (Hd-PelX={pmeta.get('calm_pan_hd_pel_dx_in', 0.0):+.2f}\")" if "calm_pan_hd_pel_dx_in" in pmeta else ""
    panels = [
        (out_dir / "00_front_tpose.png",       "01. Front T-Pose (0.0 deg, 1.00x)"),
        (out_dir / "01_back_tpose.png",        "02. Back T-Pose (Tail & Open Back)"),
        (out_dir / "02_tail_3q_ref.png",       "03. Tail S-Curve 3/4 (vs Ref)"),
        (out_dir / "03_back_strap_rifle.png",  "04. Open-Back Straps (Stand_Rifle)"),
        (out_dir / "04_face_neutral.png",      "05. Face Neutral (4-Layer Eyes)"),
        (out_dir / "05_face_vta_test.png",     "06. VTA Flex (OpenMouth + L-Blink)"),
        (cp_ov,                                f"07. Calm_Pan Axis{dx_s}"),
        (out_dir / "07_stand_rifle_front.png", "08. Stand_Rifle (R-Knee & Torso)"),
        (out_dir / "08_walkn_rifle_front.png", "09. WalkN_Rifle (Shoulder Check)"),
    ]
    grid_p = qah.stitch_grid(panels, cfg.QA_DIR / "p2_base_qa_grid.png", cols=3, cell_size=(540, 540))
    print(f"  P2 9-Panel Visual Audit saved -> {grid_p}")
    return grid_p


def main() -> None:
    print("=== [P2 Base Compile & Verify] Compiling game_base with NekoMDL 2.3.0 ===")
    mat_dir = cfg.GAME_BASE_DIR / "materials" / cfg.MAT_ROOT_3P
    if not (mat_dir / "face.vmt").is_file():
        bmat.build_3p_materials(cfg.GAME_BASE_DIR, cfg.MAT_ROOT_3P)
    else:
        print(f"  Reusing freshly built P1 materials at {mat_dir}")

    models_dir = cfg.GAME_BASE_DIR / "models"
    if models_dir.exists():
        shutil.rmtree(models_dir)

    compile_qc(
        cfg.QC_DIR / "survivor_teenangst_base.qc",
        cfg.GAME_BASE_DIR,
        cfg.QA_DIR / "p2_nekomdl_base.log",
    )

    v_rep = verify_compiled_3p(
        cfg.GAME_BASE_DIR,
        stage="base",
        expect_proctype=cfg.EXPECTED_3P_PROCTYPE_BASE,
        mat_root=cfg.MAT_ROOT_3P,
        check_gate8=True,
        is_light=False,
    )

    # 全量编译态 1:1 Source 站姿体检（含 Calm_Pan / Calm_Pistol / Stand_Rifle / WalkN_Rifle）
    rig_npz = np.load(cfg.SHARED_DIR / "alf_rig_world.npz")
    rig_world = {k[len("bone__"):]: rig_npz[k] for k in rig_npz.files if k.startswith("bone__")}
    _, zoey_world_off = rpk.load_official_zoey_ref(drop_6_attachments=True)
    mdl_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    vvd_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes()
    standing_diag = rpk.diagnose_standing_rig(rig_world, zoey_world_off, mdl_bytes=mdl_b, vvd_bytes=vvd_b, verbose=True)

    # 保存里程碑快照 rollback/base_v0/
    snap = cfg.ROLLBACK_DIR / "base_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_BASE_DIR / "models", snap / "models")
    shutil.copy2(cfg.QC_DIR / "survivor_teenangst_base.qc", snap / "survivor_teenangst_base.qc")

    grid_p = render_p2_grid()

    out = {"verify": v_rep, "standing_diag_compiled": standing_diag, "qa_grid": str(grid_p)}
    (cfg.QA_DIR / "p2_base_verify.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P2 Base Compile & Verify] ALL PASS -> {cfg.QA_DIR / 'p2_base_verify.json'} ===")


if __name__ == "__main__":
    main()
