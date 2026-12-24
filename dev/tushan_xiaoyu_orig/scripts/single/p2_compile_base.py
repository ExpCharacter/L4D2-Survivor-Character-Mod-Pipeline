# -*- coding: utf-8 -*-
"""
P2 三级编译 ①：game_base 基础本体（survivor_teenangst.mdl）编译、二进制门禁、站姿体检与 9 宫格审图：
1. 调用唯一允许的 NekoMDL 2.3.0 编译 source/qc/survivor_teenangst_base.qc -> game_base/；
2. 清理 .dx80.vtx / .sw.vtx，执行完整二进制硬门禁校验（128 骨 / proctype={0:128} / 949 序列 / ragdoll@1 /
   Gate 8 Zoey 616/616 0 偏移 / Remilia 足 IK 链 / mouth=1 + 59 官控 + jaw_drop@42 + 22 Flex + 29 挂点 /
   VVD coincident_diff_w==0 / 16-bit StripGroup 安全 / 16 材质槽 VMT 可达）；
3. 运行 rig_pose_kit.diagnose_standing_rig(..., mdl_bytes, vvd_bytes) 校验编译态站姿零 [HIGH] 告警；
4. 调用 Blender 5.x 渲染 9 宫格并拼合为 qa/single/p2_base_qa_grid.png（随后由代理 read_file 亲眼核验）；
5. 保存里程碑快照至 rollback/base_v0/，写出 qa/single/p2_base_verify.json。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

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

    # 1. 骨骼与程序骨类型分布
    n_bones = len(info["bones"])
    proctype_dist = dict(Counter(p for _, _, p in info["bones"]))
    assert n_bones == cfg.EXPECTED_3P_BONES, f"[{stem}] Expected {cfg.EXPECTED_3P_BONES} bones, got {n_bones}"
    assert proctype_dist == expect_proctype, f"[{stem}] Expected proctype {expect_proctype}, got {proctype_dist}"

    # 2. Zoey 方案 A2 序列与 ragdoll@1 + Gate 8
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
        assert inc_low == ["models/survivors/anim_teenangst.mdl", "models/survivors/gestures_teenangst.mdl"], (
            f"Unexpected includes: {inc_low}"
        )
        gate8_res = {"skipped": True}
        if check_gate8:
            vfs = bseq.DancePackVfs(OfficialVpkLoader())
            parsed_vm = bseq.parse_mdl_vm_fast(mdl_b)
            gate8_res = bseq.verify_dance_pack_gate8("zoey", parsed_vm, vfs, label=f"compiled/{stage}/zoey")

    # 3. VVD 共点权重一致
    assert vvd_rep["coincident_vertices_with_different_weights"] == 0, (
        f"[{stem}] VVD coincident_diff_w={vvd_rep['coincident_vertices_with_different_weights']}"
    )

    # 4. SourceIO 深入二进制校验
    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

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

    assert int(mdl.header.mouth_count) == 1, f"Expected mouth=1, got {mdl.header.mouth_count}"
    fc_names = [fc.name for fc in mdl.flex_controllers]
    assert len(fc_names) == 59, f"Expected 59 flex controllers, got {len(fc_names)}"
    assert fc_names[42] == "jaw_drop", f"Expected jaw_drop@42, got {fc_names[42]}"
    flex_descs = sorted({mdl.flex_names[fl.flex_desc_index] for bp in mdl.body_parts for m in bp.models for ms in m.meshes for fl in ms.flexes})
    assert len(flex_descs) == 22, f"Expected 22 compiled flex descs, got {len(flex_descs)}"
    assert len(mdl.attachments) == 29, f"Expected 29 attachments, got {len(mdl.attachments)}"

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
        "attachments": 29,
        "flex_controllers": len(fc_names),
        "compiled_flex_descs": len(flex_descs),
        "coincident_diff_w": vvd_rep["coincident_vertices_with_different_weights"],
        "max_stripgroup_verts": max_sg_verts,
        "compiled_tris": total_compiled_tris,
        "vtx_oob": vtx_oob,
        "materials_count": len(mat_names),
        "materials": mat_names,
        "gate8": gate8_res,
    }
    print(
        f"  [Verify {stage}/{stem}] PASS! bones={n_bones}, proctype={proctype_dist}, seqs={len(seq_names)}, "
        f"tris={total_compiled_tris:,}, max_sg_v={max_sg_verts:,}, mats={len(mat_names)}/16, diff_w=0"
    )
    return rep


def stitch_grid_3x3(items: list[tuple[str, Path]], out_path: Path, cell: int = 560, lbl_h: int = 28) -> None:
    canvas = Image.new("RGB", (cell * 3, (cell + lbl_h) * 3), (20, 22, 30))
    dr = ImageDraw.Draw(canvas)
    for idx, (label, p) in enumerate(items):
        r, c = divmod(idx, 3)
        x0, y0 = c * cell, r * (cell + lbl_h)
        dr.rectangle([x0, y0, x0 + cell, y0 + lbl_h], fill=(28, 32, 44))
        dr.text((x0 + 10, y0 + 7), label, fill=(235, 240, 250))
        im = Image.open(p).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + lbl_h))
    canvas.save(out_path)
    print(f"  Stitched 3x3 QA grid -> {out_path}")


def main() -> None:
    print("=== [P2 Base Compile & Verify] Compiling game_base with NekoMDL 2.3.0 ===")
    # 确认 P1 材质已就绪于 game_base/materials/
    mat_dir = cfg.GAME_BASE_DIR / "materials" / cfg.MAT_ROOT_3P
    assert mat_dir.is_dir() and len(list(mat_dir.glob("*.vmt"))) >= 16, f"Missing P1 materials in {mat_dir}"

    compile_qc(
        cfg.QC_DIR / "survivor_teenangst_base.qc",
        cfg.GAME_BASE_DIR,
        cfg.QA_SINGLE_DIR / "p2_nekomdl_base.log",
    )
    v_rep = verify_compiled_3p(
        cfg.GAME_BASE_DIR,
        stage="base",
        expect_proctype=cfg.EXPECTED_3P_PROCTYPE_BASE,
        mat_root=cfg.MAT_ROOT_3P,
        check_gate8=True,
        is_light=False,
    )

    # 运行编译态站姿体检 diagnose_standing_rig()
    print("\n=== [P2 Standing Rig Diagnostics (Compiled 1:1 Source Sim)] ===")
    rw_npz = np.load(cfg.SHARED_DIR / "xy0_rig_world.npz")
    rig_world = {k[len("bone__") :]: rw_npz[k] for k in rw_npz.files if k.startswith("bone__")}
    _, zoey_world_off = rpk.load_zoey_ref_smd(cfg.ZOEY_OFFICIAL_68_REF_SMD, drop_6_attachments=True, valvebiped_only=True)
    mdl_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    vvd_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes()
    diag = rpk.diagnose_standing_rig(rig_world, zoey_world_off, mdl_bytes=mdl_b, vvd_bytes=vvd_b, verbose=True)
    high_warns = [w for w in diag["warnings"] if "[HIGH]" in w]
    assert not high_warns, f"Standing rig diagnostic reported [HIGH] warnings: {high_warns}"

    # 渲染 9 宫格编译态审图
    print("\n=== [P2 Visual QA] Rendering 9-Panel Compiled Base Grid in Blender 5.x ===")
    render_script = cfg.SINGLE_SCRIPTS_DIR / "p2_render_base_qa.py"
    cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python", str(render_script)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (cfg.QA_SINGLE_DIR / "p2_blender_render.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"Blender P2 render failed rc={res.returncode}")

    rdir = cfg.QA_SINGLE_DIR / "p2_renders"
    grid_items = [
        ("1. T-Pose Front (Full)", rdir / "01_tpose_front.png"),
        ("2. T-Pose Back (Tail & Ribbons)", rdir / "02_tpose_back.png"),
        ("3. Axilla / Shoulder / Sleeve CU", rdir / "03_axilla_sleeve.png"),
        ("4. Calm_Pan (Red=Head, Cyan=Pelvis)", rdir / "04_calm_pan_front.png"),
        ("5. Twist 12deg Waist & Ribbon CU", rdir / "05_twist12_waist.png"),
        ("6. Stand_Rifle (R_Valg & Sleeves)", rdir / "06_stand_rifle.png"),
        ("7. WalkN_Rifle Shoulder Peak CU", rdir / "07_walk_rifle_peak.png"),
        ("8. Face Close-Up (jaw_drop=0.5)", rdir / "08_face_jaw05.png"),
        ("9. Face Close-Up (jaw_drop=1.0)", rdir / "09_face_jaw10.png"),
    ]
    grid_out = cfg.QA_SINGLE_DIR / "p2_base_qa_grid.png"
    stitch_grid_3x3(grid_items, grid_out)

    # 保存里程碑快照 rollback/base_v0/
    snap = cfg.ROLLBACK_DIR / "base_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_BASE_DIR / "models", snap / "models")
    shutil.copy2(cfg.QC_DIR / "survivor_teenangst_base.qc", snap / "survivor_teenangst_base.qc")

    out = {"verify": v_rep, "standing_diag": diag, "qa_grid": str(grid_out)}
    (cfg.QA_SINGLE_DIR / "p2_base_verify.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [P2 Base Compile & Verify] ALL PASS -> {cfg.QA_SINGLE_DIR / 'p2_base_verify.json'} ===")


if __name__ == "__main__":
    main()
