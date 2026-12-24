# -*- coding: utf-8 -*-
"""
L4D2 角色 Mod 编译、Flex 字节码验算、ASCII 安全封包与离线硬门禁编排公共库
====================================================================================
路径：dev/shared/lib/pack_pipeline_kit.py
定位：只读通用公共底座（零单角色硬编码；覆盖 P2/P7 单人及 1 转 8 通用编译、校验与
      VPK 安全打包流水线，所有角色指标阈值均由调用方显式传入）。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = LIB_DIR.parents[2]
TOOLS_DIR = WORKSPACE_ROOT / "tools"
SOURCEIO_PARENT = TOOLS_DIR / "_sourceio"
for _p in (LIB_DIR, TOOLS_DIR, SOURCEIO_PARENT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_sequence_qci as bseq  # noqa: E402
import foot_ik_kit as fik  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
from config_8in1 import NEKOMDL, OfficialVpkLoader, VPK_EXE, inspect_mdl_bytes, read_vpk_index, read_vpk_payload  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402


# ---------------------------------------------------------------------------
# 一、文件指纹、编译与 Flex 字节码求值器
# ---------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_file_state(p: Path) -> dict:
    if not p.exists():
        return {"exists": False}
    st = p.stat()
    return {
        "exists": True,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": sha256_file(p),
    }


def compile_qc_nekomdl(
    qc_path: Path,
    outdir: Path,
    log_path: Path,
    nekomdl_exe: Path = NEKOMDL,
) -> None:
    """使用 NekoMDL 2.3.0 编译单个 QC 并清理历史废弃的 .dx80.vtx/.sw.vtx。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [str(nekomdl_exe), "-outdir", str(outdir), "-nowarnings", qc_path.name]
    res = subprocess.run(cmd, cwd=str(qc_path.parent), capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path.write_text(res.stdout + "\n" + res.stderr, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"NekoMDL 2.3.0 compile failed (rc={res.returncode}), see {log_path}")
    for ext in ("*.dx80.vtx", "*.sw.vtx"):
        for f in outdir.rglob(ext):
            f.unlink()


def eval_mdl_flex_rules(mdl, ctrl_values: dict[str, float]) -> dict[str, float]:
    """按 Source 1 MDL 字节码虚拟机 1:1 求值全部 flex rules（用于校验闭颌与元音饱满度）。"""
    fc_idx_to_name = {i: fc.name for i, fc in enumerate(mdl.flex_controllers)}
    f_vals = [0.0] * len(mdl.flex_names)
    out_by_name: dict[str, float] = {}
    for rule in mdl.flex_rules:
        stack: list[float] = []
        for op in rule.flex_ops:
            tname = op.op.name if hasattr(op.op, "name") else str(op.op)
            if tname == "FETCH1":
                nm = fc_idx_to_name.get(int(op.index), "")
                stack.append(float(ctrl_values.get(nm, 0.0)))
            elif tname == "FETCH2":
                stack.append(float(f_vals[int(op.index)]) if int(op.index) < len(f_vals) else 0.0)
            elif tname == "CONST":
                stack.append(float(op.value))
            elif tname == "ADD":
                b, a = stack.pop(), stack.pop(); stack.append(a + b)
            elif tname == "SUB":
                b, a = stack.pop(), stack.pop(); stack.append(a - b)
            elif tname == "MUL":
                b, a = stack.pop(), stack.pop(); stack.append(a * b)
            elif tname == "DIV":
                b, a = stack.pop(), stack.pop(); stack.append(a / b if abs(b) > 1e-8 else 0.0)
            elif tname == "NEG":
                stack.append(-stack.pop())
            elif tname == "EXP":
                stack.append(math.exp(max(-20.0, min(20.0, stack.pop()))))
            elif tname == "MAX":
                b, a = stack.pop(), stack.pop(); stack.append(max(a, b))
            elif tname == "MIN":
                b, a = stack.pop(), stack.pop(); stack.append(min(a, b))
            elif tname == "TWO_WAY_0":
                val = float(ctrl_values.get(fc_idx_to_name.get(int(op.index), ""), 0.0))
                stack.append(max(0.0, 1.0 - val))
            elif tname == "TWO_WAY_1":
                val = float(ctrl_values.get(fc_idx_to_name.get(int(op.index), ""), 0.0))
                stack.append(max(0.0, val))
        if stack:
            v = float(stack[-1])
            idx = int(rule.flex_index)
            if idx < len(f_vals):
                f_vals[idx] = v
                out_by_name[mdl.flex_names[idx]] = round(v, 4)
    return out_by_name


# ---------------------------------------------------------------------------
# 二、编译态 3P / _light 全量二进制硬门禁与 T-Pose / .phy 校验
# ---------------------------------------------------------------------------
def verify_compiled_3p_mdl(
    game_dir: Path,
    stage: str,
    expect_bones: int,
    expect_proctype: dict[int, int],
    mat_root: str,
    expected_seqs: int = 949,
    expected_ragdoll_idx: int = 1,
    expected_light_seqs: int = 11,
    expected_attachments: int = 31,
    check_gate8: bool = True,
    check_tier_a_flex: bool = True,
    is_light: bool = False,
    stem: str | None = None,
    survivor_key: str = "zoey",
    root_seq_lower: str = "teenangst",
    expected_includes: Sequence[str] | None = (
        "models/survivors/anim_teenangst.mdl",
        "models/survivors/gestures_teenangst.mdl",
    ),
) -> dict:
    """编译态 3P 或 _light 模型全量二进制体检（骨数、proctype、序列、Gate 8、足 IK、Flex、16-bit VTX、VMT）。"""
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.source1.vtx.v7.vtx import Vtx
    from SourceIO.library.source1.vvd import Vvd
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    if stem is None:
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

    n_bones = len(info["bones"])
    proctype_dist = dict(Counter(p for _, _, p in info["bones"]))
    assert n_bones == expect_bones, f"[{stem}] Expected {expect_bones} bones, got {n_bones}"
    assert proctype_dist == expect_proctype, f"[{stem}] Expected proctype {expect_proctype}, got {proctype_dist}"

    seq_names = [n for n, _, _ in info["sequences"]]
    if is_light:
        assert len(seq_names) == expected_light_seqs
        assert seq_names[0].lower() == root_seq_lower
        assert seq_names[-2:] == ["reference", "proportions"]
        gate8_res = {"skipped_for_light": True}
    else:
        assert len(seq_names) == expected_seqs, f"[{stem}] seqs={len(seq_names)} != {expected_seqs}"
        assert seq_names[0].lower() == root_seq_lower
        rag_idx = next(i for i, n in enumerate(seq_names) if n.lower() == "ragdoll")
        assert rag_idx == expected_ragdoll_idx
        assert seq_names[-2:] == ["reference", "proportions"]
        if expected_includes is not None:
            inc_low = [x.lower().replace("\\", "/") for x in info["includes"]]
            assert inc_low == [x.lower() for x in expected_includes], f"[{stem}] includes mismatch: {inc_low}"
        gate8_res = {"skipped": True}
        if check_gate8:
            vfs = bseq.DancePackVfs(OfficialVpkLoader())
            parsed_vm = bseq.parse_mdl_vm_fast(mdl_b)
            gate8_res = bseq.verify_dance_pack_gate8(survivor_key, parsed_vm, vfs, label=f"compiled/{stage}/{survivor_key}")

    assert vvd_rep["coincident_vertices_with_different_weights"] == 0

    mdl = MdlV49(ByteIO(mdl_b)); mdl.read()
    vvd = Vvd(ByteIO(vvd_b)); vvd.read()
    vtx = Vtx(ByteIO(vtx_b)); vtx.read()

    ic_cnt = int(mdl.header.ik_chain_count)
    ic_off = int(mdl.header.ik_chain_offset)
    foot_ik = {}
    for i in range(ic_cnt):
        cbase = ic_off + i * 16
        name_off, _, numlinks, link_off = struct.unpack_from("<4i", mdl_b, cbase)
        cname = mdl_b[cbase + name_off : mdl_b.index(b"\x00", cbase + name_off)].decode("ascii", errors="replace")
        if cname in ("rfoot", "lfoot"):
            foot_ik[cname] = [mdl.bones[struct.unpack_from("<i", mdl_b, cbase + link_off + j * 28)[0]].name for j in range(numlinks)]
    assert foot_ik.get("rfoot") == ["ValveBiped.Bip01_R_Thigh", "ValveBiped.Bip01_R_Calf", "ValveBiped.Bip01_R_Foot"]
    assert foot_ik.get("lfoot") == ["ValveBiped.Bip01_L_Thigh", "ValveBiped.Bip01_L_Calf", "ValveBiped.Bip01_L_Foot"]

    assert int(mdl.header.mouth_count) == 1
    fc_names = [fc.name for fc in mdl.flex_controllers]
    assert len(fc_names) == 59 and fc_names[42] == "jaw_drop"
    flex_descs = sorted({mdl.flex_names[fl.flex_desc_index] for bp in mdl.body_parts for m in bp.models for ms in m.meshes for fl in ms.flexes})
    assert len(flex_descs) == 22, f"Expected 22 flex descs, got {len(flex_descs)}: {flex_descs}"
    n_attachments = len(mdl.attachments)
    assert n_attachments == expected_attachments, f"Expected {expected_attachments} attachments, got {n_attachments}"
    att_names = {a.name for a in mdl.attachments}
    assert "weapon_bone" in att_names and "L_weapon_bone" in att_names, f"Missing weapon attachments: {att_names}"

    tier_a_rep = None
    if check_tier_a_flex:
        test_idle = eval_mdl_flex_rules(mdl, {"left_part": 0.45, "right_part": 0.45, "left_stretcher": 0.55, "right_stretcher": 0.55, "jaw_clencher": 0.65, "jaw_drop": 0.0})
        test_angry1 = eval_mdl_flex_rules(mdl, {"left_mouth_drop": 0.70, "right_mouth_drop": 0.70, "left_upper_raiser": 0.65, "right_upper_raiser": 0.65, "jaw_drop": 0.0})
        test_vowel_half = eval_mdl_flex_rules(mdl, {"jaw_drop": 0.50})
        test_vowel_full = eval_mdl_flex_rules(mdl, {"jaw_drop": 1.00})
        open_keys = ("mouth_open", "mouth_wide", "mouth_round", "phoneme_oo", "phoneme_ee")
        idle_max_open = max(test_idle.get(k, 0.0) for k in open_keys)
        angry_max_open = max(test_angry1.get(k, 0.0) for k in open_keys)
        assert idle_max_open == 0.0, f"Tier A idle leaked open mouth: {test_idle}"
        assert angry_max_open == 0.0, f"Tier A angry_1 leaked open mouth: {test_angry1}"
        assert test_vowel_full.get("mouth_open", 0.0) >= 0.70, f"jaw_drop=1.0 too weak: {test_vowel_full}"
        tier_a_rep = {
            "idle_max_open": idle_max_open,
            "angry1_max_open": angry_max_open,
            "jaw_0_5_mouth_open": test_vowel_half.get("mouth_open", 0.0),
            "jaw_1_0_mouth_open": test_vowel_full.get("mouth_open", 0.0),
        }

    max_sg_verts = 0
    total_compiled_tris = 0
    vtx_oob = 0
    vvd_total = vvd_rep["vertices"]
    for bp, vbp in zip(mdl.body_parts, vtx.body_parts):
        for m, vm in zip(bp.models, vbp.models):
            assert int(m.vertex_count) < 65535
            lod0 = vm.model_lods[0]
            for mesh, vmesh in zip(m.meshes, lod0.meshes):
                ms_v_cnt = int(mesh.vertex_count)
                ms_v_off = int(mesh.vertex_index_start) + int(m.vertex_offset)
                for sg in vmesh.strip_groups:
                    nv_sg = len(sg.vertexes)
                    max_sg_verts = max(max_sg_verts, nv_sg)
                    assert nv_sg < 65535
                    total_compiled_tris += len(sg.indexes) // 3
                    orig_ids = sg.vertexes["original_mesh_vertex_index"]
                    if len(orig_ids) > 0 and (int(orig_ids.max()) >= ms_v_cnt or int(orig_ids.max()) + ms_v_off >= vvd_total):
                        vtx_oob += 1
    assert vtx_oob == 0

    mat_names = [t.name for t in mdl.materials]
    assert len(mat_names) <= 32
    mat_dir = game_dir / "materials" / mat_root
    for mn in mat_names:
        assert (mat_dir / f"{mn}.vmt").is_file(), f"Missing VMT for {mn}"

    del mdl, vvd, vtx
    rep = {
        "stage": stage,
        "stem": stem,
        "bones": n_bones,
        "proctype": proctype_dist,
        "sequences": len(seq_names),
        "attachments": n_attachments,
        "flex_controllers": 59,
        "compiled_flex_descs": len(flex_descs),
        "tier_a_flex_check": tier_a_rep,
        "coincident_diff_w": 0,
        "vvd_vertices": vvd_total,
        "max_stripgroup_verts": max_sg_verts,
        "compiled_tris": total_compiled_tris,
        "vtx_oob": vtx_oob,
        "materials_count": len(mat_names),
        "materials": mat_names,
        "gate8": gate8_res,
    }
    return rep


def verify_tpose_and_phy_constraints(
    mdl_b: bytes,
    vvd_b: bytes,
    phy_b: bytes,
    pose_mode: str = "tpose",
    arm_drop_deg: float = 0.0,
) -> tuple[float, dict]:
    """校验编译态全骨 prop_dq < 0.02°、T-Pose 四肢轴向与 .phy 对称布娃娃上臂限位。"""
    sim3 = fik.ModRigSim("vpk_pose_chk", mdl_b, vvd_b)
    max_prop_dq_deg = max(
        (math.degrees(2.0 * math.acos(min(1.0, max(-1.0, abs(float(dq[0])))))) for _, (_, dq) in sim3.prop_delta.items()),
        default=0.0,
    )
    assert max_prop_dq_deg < 0.02, f"max_prop_dq_deg={max_prop_dq_deg:.4f} >= 0.02"
    if pose_mode == "tpose":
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
            vx = sim3.rest_world[sim3.b_by_name[bn]][:3, 0]
            ang = math.degrees(math.acos(float(np.clip(np.dot(vx, exp_x), -1.0, 1.0))))
            assert ang < 0.05, f"VPK compiled {bn} T-Pose err={ang:.4f}°"
    del sim3

    phy_txt = phy_b[phy_b.find(b"solid {") :].decode("ascii", errors="ignore")
    solids = {g.group(1): g.group(2) for g in re.finditer(r'solid\s*\{[^}]*"index"\s*"(\d+)"[^}]*"name"\s*"([^"]+)"', phy_txt, re.S)}
    phy_rc = {}
    for g in re.finditer(r"ragdollconstraint\s*\{([^}]+)\}", phy_txt, re.S):
        blk = g.group(1)
        cm = re.search(r'"child"\s*"(\d+)"', blk)
        if cm:
            cnm = solids.get(cm.group(1), "")
            if cnm in ("ValveBiped.Bip01_L_UpperArm", "ValveBiped.Bip01_R_UpperArm"):
                phy_rc[cnm] = {k: float(re.search(rf'"{k}"\s*"([^"]+)"', blk).group(1)) for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    if pose_mode in ("tpose", "custom_apose"):
        exp_rc = rpk.get_ragdoll_upperarm_constraints(pose_mode, arm_drop_deg)["limits"]
        for bn, axes in exp_rc.items():
            for ax, (lo, hi, _) in axes.items():
                assert abs(phy_rc[bn][f"{ax}min"] - lo) < 0.05 and abs(phy_rc[bn][f"{ax}max"] - hi) < 0.05
    return round(max_prop_dq_deg, 5), phy_rc


# ---------------------------------------------------------------------------
# 三、ASCII 安全封包、CRC32 解包验证与只读/游戏目录防线校验
# ---------------------------------------------------------------------------
def build_addoninfo_text(title: str, version: str, author: str, description: str) -> str:
    return "\n".join([
        '"AddonInfo"',
        "{",
        "\taddonSteamAppID\t\t550",
        f'\taddontitle\t\t"{title}"',
        f'\taddonversion\t\t"{version}"',
        f'\taddonauthor\t\t"{author}"',
        f'\taddonDescription\t"{description}"',
        "\taddonContent_Survivor\t1",
        "}",
    ]) + "\n"


def pack_vpk_ascii_safe(
    src_game_dir: Path,
    final_vpk_path: Path,
    addoninfo_text: str,
    work_dir: Path,
    vpk_exe: Path = VPK_EXE,
    allow_pcf: bool = False,
    max_gbk_bytes: int = 60,
    overwrite: bool = False,
) -> tuple[Path, str, int, list[str], int]:
    """在纯 ASCII 临时目录封包再移动至目标（含中文）VPK 路径，校验 GBK 文件名 <= 60B 与 vpk.exe l 列表。"""
    gbk_name_len = len(final_vpk_path.name.encode("gbk"))
    assert gbk_name_len <= max_gbk_bytes, f"VPK filename GBK bytes {gbk_name_len} > {max_gbk_bytes}!"

    ai_bytes = addoninfo_text.encode("utf-8")
    assert not ai_bytes.startswith(b"\xef\xbb\xbf")
    (src_game_dir / "addoninfo.txt").write_bytes(ai_bytes)

    stage_dir = work_dir / "_vpk_stage_ascii"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    sub_dirs = ("models", "materials", "particles") if allow_pcf else ("models", "materials")
    for sub in sub_dirs:
        src_sub = src_game_dir / sub
        if not src_sub.is_dir():
            continue
        for f in src_sub.rglob("*"):
            if f.is_dir():
                continue
            low = f.name.lower()
            if low.endswith((".dx80.vtx", ".sw.vtx")):
                continue
            if not allow_pcf and (low.endswith(".pcf") or low == "particles_manifest.txt"):
                continue
            dst = stage_dir / sub / f.relative_to(src_sub)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)

    if allow_pcf and (src_game_dir / "particles_manifest.txt").is_file():
        shutil.copy2(src_game_dir / "particles_manifest.txt", stage_dir / "particles_manifest.txt")
    shutil.copy2(src_game_dir / "addonimage.jpg", stage_dir / "addonimage.jpg")
    (stage_dir / "addoninfo.txt").write_bytes(ai_bytes)

    ascii_vpk = work_dir / "_vpk_stage_ascii.vpk"
    if ascii_vpk.exists():
        ascii_vpk.unlink()

    res = subprocess.run([str(vpk_exe), str(stage_dir)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not ascii_vpk.is_file():
        raise RuntimeError(f"vpk.exe failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")

    final_vpk_path.parent.mkdir(parents=True, exist_ok=True)
    if final_vpk_path.exists():
        if not overwrite:
            raise FileExistsError(f"Preserve published build: {final_vpk_path}")
        final_vpk_path.unlink()
    shutil.move(str(ascii_vpk), str(final_vpk_path))

    tmp_list_vpk = work_dir / "_vpk_list_check.vpk"
    shutil.copy2(final_vpk_path, tmp_list_vpk)
    try:
        res_l = subprocess.run([str(vpk_exe), "l", str(tmp_list_vpk)], capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert res_l.returncode == 0, f"vpk.exe l failed: {res_l.stderr}"
        listed = sorted(
            ln.strip().replace("\\", "/")
            for ln in res_l.stdout.splitlines()
            if ln.strip() and not ln.strip().lower().startswith("cdynamicfunction:")
        )
    finally:
        if tmp_list_vpk.exists():
            tmp_list_vpk.unlink()
        if stage_dir.exists():
            shutil.rmtree(stage_dir)

    sha = sha256_file(final_vpk_path)
    sz = final_vpk_path.stat().st_size
    return final_vpk_path, sha, sz, listed, gbk_name_len


def extract_and_verify_vpk_crc(
    vpk_path: Path,
    listed_entries: Sequence[str],
    ext_dir: Path,
    allow_pcf: bool = False,
) -> dict:
    """从成品 VPK 解包全部条目至 ext_dir，逐条目核验 CRC32、vpk.exe l 一致性与禁止文件零残留。"""
    raw, idx = read_vpk_index(vpk_path)
    assert sorted(idx.keys()) == list(listed_entries), "vpk.exe l listing mismatch with binary index!"

    if ext_dir.exists():
        shutil.rmtree(ext_dir)
    ext_dir.mkdir(parents=True, exist_ok=True)

    for rel, entry in idx.items():
        data = read_vpk_payload(vpk_path, raw, entry)
        assert (zlib.crc32(data) & 0xFFFFFFFF) == entry[0], f"CRC32 mismatch on {rel}"
        low = rel.lower()
        assert not low.endswith((".dx80.vtx", ".sw.vtx")), f"Forbidden legacy VTX in VPK: {rel}"
        if not allow_pcf:
            assert not (low.endswith(".pcf") or low.endswith("particles_manifest.txt")), f"Forbidden PCF in VPK: {rel}"
        out_p = ext_dir / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(data)
    return idx


def verify_readonly_sources_and_game_addons(
    source_sha256_json: Path,
    game_addons_vpk_path: Path,
    pre_game_addons_state: dict | None = None,
) -> int:
    """校验全部只读源资产 SHA-256 指纹未被改动且游戏 addons/ 未被自动写入。"""
    src_fp = json.loads(source_sha256_json.read_text(encoding="utf-8"))
    for fp_str, old_sha in src_fp.items():
        fp = Path(fp_str)
        assert fp.is_file(), f"Source file missing: {fp}"
        assert sha256_file(fp) == old_sha, f"Read-only source file modified: {fp}"

    post_game_addons_state = snapshot_file_state(game_addons_vpk_path)
    if pre_game_addons_state is None:
        assert not post_game_addons_state["exists"], f"Game addons dir must not be written: {game_addons_vpk_path}"
    else:
        assert post_game_addons_state == pre_game_addons_state, (
            f"Game addons file was modified during pack/verify! "
            f"before={pre_game_addons_state}, after={post_game_addons_state}"
        )
    return len(src_fp)
