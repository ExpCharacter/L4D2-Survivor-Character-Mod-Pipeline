# -*- coding: utf-8 -*-
"""
Pack8 Step 1 (s1_build_and_pack.py) — 《白银之城》阿芙（Alf）1.0.0 全 9 包构建与封包：
1. 先备份现有 source/qc/ 至 rollback/before_pack8_1_0_0/；
2. 同步 dev/shared/sequences/ 全 10 份 Plan A2 序列 QCI（8 角色 + 2 过场 _light）；
   对本地 8 份角色 QCI 统一打 T-Pose (0.0°) 对称布娃娃上臂限位补丁（绝不改动 dev/shared/ 只读母版）；
3. 同步 biker_light_anims/ 并按 128 骨 DefineBones.qci 过滤 + 按 ref.smd 骨长归一化
   dlc1_intro_male_idle.smd，通过全 3 套动画目录 0 越界骨门禁；
4. 生成 36 份 QC（18 独立分包 + 18 全 8 人整合包）并逐份执行 QC 硬门禁（7 BodyParts、alf_correctives.vrd、alf_arms.smd）；
5. 并行调用 NekoMDL 2.3.0 完成 36 次编译（先编译验证 Zoey 首检，再 4 线程并行其余角色），
   清理 .dx80.vtx/.sw.vtx，执行混合 PBR 材质命名空间隔离重定向（校验 8/4 PBR + $emissiontint + $nodecal 1 + 0 旧路径残留）、
   Kotori 黄金大头占比 512 VGUI 与 256 Baseline 封面装填；
6. 经纯 ASCII 临时目录打包 9 份中文 VPK（8 独立分包 + 1 全 8 人整合包）落盘至 build_pack8/delivery_*。
严禁重跑 p1_build_3p / p5_build_1p_arms，严禁写入游戏目录！
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

PACK8_DIR = Path(__file__).resolve().parent
_p8_spec = importlib.util.spec_from_file_location("pack8_config", PACK8_DIR / "config.py")
assert _p8_spec and _p8_spec.loader
cfg = importlib.util.module_from_spec(_p8_spec)
sys.modules["pack8_config"] = cfg
_p8_spec.loader.exec_module(cfg)  # noqa: E402

import bill_deathpose_kit as dpkit  # noqa: E402
import p1_build_materials as bmat  # noqa: E402
import p3_build_vrd as p3mod  # noqa: E402
import p4_build_jiggle as p4mod  # noqa: E402
import p6_build_vgui_audit as p6mod  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402

_SOURCEIO_LOCK = threading.Lock()


def read_mdl_ikautoplaylocks(mdl_bytes: bytes) -> list[tuple[int, float, float, int]]:
    n, off = struct.unpack_from("<2i", mdl_bytes, 320)
    return [struct.unpack_from("<iffi", mdl_bytes, off + k * 32) for k in range(n)]


def parse_definebones_names(path: Path) -> set[str]:
    names = set()
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r'\s*\$definebone\s+"([^"]+)"', ln, re.I)
        if m:
            names.add(m.group(1))
    return names


def parse_smd_node_names(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    in_nodes = False
    names = []
    for ln in lines:
        s = ln.strip()
        if s == "nodes":
            in_nodes = True
            continue
        if in_nodes:
            if s == "end":
                break
            m = re.match(r'\d+\s+"([^"]+)"', s)
            if m:
                names.append(m.group(1))
    return names


def filter_and_normalize_smd(
    smd_p: Path,
    valid_bones: set[str],
    ref_local_pos: dict[str, np.ndarray],
    normalize_lengths: bool = False,
) -> None:
    lines = smd_p.read_text(encoding="utf-8", errors="ignore").splitlines()
    n0 = next(i for i, l in enumerate(lines) if l.strip() == "nodes") + 1
    n1 = next(i for i in range(n0, len(lines)) if lines[i].strip() == "end")
    old_nodes = []
    for ln in lines[n0:n1]:
        p = ln.strip().split('"')
        if len(p) >= 3:
            old_nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))

    kept = []
    old_to_new: dict[int, int] = {}
    new_id_to_name: dict[int, str] = {}
    new_id_to_par: dict[int, int] = {}
    for oid, nm, par in old_nodes:
        if nm in valid_bones and (par < 0 or par in old_to_new):
            nid = len(kept)
            old_to_new[oid] = nid
            npar = old_to_new[par] if par >= 0 else -1
            kept.append((nid, nm, npar))
            new_id_to_name[nid] = nm
            new_id_to_par[nid] = npar

    out = ["version 1", "nodes"]
    for nid, nm, npar in kept:
        out.append(f'  {nid} "{nm}" {npar}')
    out.append("end")
    sk0 = next(i for i in range(n1 + 1, len(lines)) if lines[i].strip() == "skeleton")
    out.append("skeleton")
    for ln in lines[sk0 + 1 :]:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("time ") or s == "end":
            out.append(f"  {s}" if s.startswith("time ") else "end")
            if s == "end":
                break
            continue
        ps = s.split()
        if len(ps) >= 7:
            oid = int(ps[0])
            if oid not in old_to_new:
                continue
            nid = old_to_new[oid]
            tx, ty, tz = float(ps[1]), float(ps[2]), float(ps[3])
            if normalize_lengths and new_id_to_par[nid] >= 0:
                nm = new_id_to_name[nid]
                if nm in ref_local_pos:
                    rp = ref_local_pos[nm]
                    tx, ty, tz = float(rp[0]), float(rp[1]), float(rp[2])
            out.append(f"    {nid} {tx:.6f} {ty:.6f} {tz:.6f} {ps[4]} {ps[5]} {ps[6]}")
    smd_p.write_text("\n".join(out) + "\n", encoding="utf-8")


def step1_sync_sequences_and_anims() -> dict:
    print("=== [Pack8 S1.1] Backing up source/qc, Syncing Plan A2 QCIs & Normalizing biker_light_anims ===", flush=True)
    bak_dir = cfg.ROLLBACK_DIR / "before_pack8_1_0_0"
    if not bak_dir.exists():
        bak_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cfg.QC_DIR, bak_dir / "qc")
        print(f"  Backed up source/qc/ -> {bak_dir / 'qc'}")

    ik_txt = (cfg.SHARED_DIR / "ikautoplaylock.qci").read_text(encoding="utf-8").strip()
    assert '$ikautoplaylock "rfoot" 0 1' in ik_txt and '$ikautoplaylock "lfoot" 0 1' in ik_txt, ik_txt

    qci_names = [f"animation_{s.key}.qci" for s in cfg.SURVIVORS] + [
        "animation_teenangst_light.qci",
        "animation_biker_light.qci",
    ]
    surv_qci_set = {f"animation_{s.key}.qci" for s in cfg.SURVIVORS}
    for qn in qci_names:
        src = cfg.DEV_SHARED_SEQUENCES / qn
        assert src.is_file(), f"Missing shared sequence QCI: {src}"
        dst_qci = cfg.QC_DIR / qn
        shutil.copy2(src, dst_qci)
        if qn in surv_qci_set and cfg.POSE_MODE != "zoey_apose":
            raw_qci = dst_qci.read_text(encoding="utf-8", errors="replace")
            patched = rpk.patch_ragdoll_upperarm_constraints(
                raw_qci, pose_mode=cfg.POSE_MODE, arm_drop_deg=cfg.ARM_DROP_DEG
            )
            dst_qci.write_text(patched, encoding="utf-8")
    if cfg.POSE_MODE != "zoey_apose":
        print(f"  [Ragdoll Constraints] Patched all 8 local animation_*.qci for {cfg.POSE_MODE} ({cfg.ARM_DROP_DEG:.1f}°)")

    qci_stats = {}
    for s in cfg.SURVIVORS:
        qn = f"animation_{s.key}.qci"
        txt = re.sub(r"//.*", "", (cfg.QC_DIR / qn).read_text(encoding="utf-8", errors="replace"))
        seq_names = [
            m.group(1).lower()
            for m in re.finditer(r'(?im)^\s*\$(?:sequence|declaresequence)\s+"?([^"\s{]+)"?', txt)
        ]
        dups = [k for k, c in Counter(seq_names).items() if c > 1]
        assert not dups, f"Duplicate sequence names in {qn}: {dups}"
        exp_tot = cfg.expected_total_seqs(s)
        exp_pad = cfg.bseq.DANCE_ALIGN_PAD_COUNTS[s.key]
        pad_cnt = sum(1 for n in seq_names if n.startswith("__dance_pad_"))
        assert len(seq_names) == exp_tot and pad_cnt == exp_pad, (qn, len(seq_names), exp_tot, pad_cnt, exp_pad)
        qci_stats[s.key] = {"total": len(seq_names), "dance_pads": pad_cnt}
    print(f"  Synced & verified {len(qci_names)} sequence QCIs (8 Plan A2 + 2 _light, 0 dup names)")

    # 同步 biker_light_anims 并按 128 骨子集过滤 + 按 ref.smd 骨长归一化 dlc1_intro_male_idle.smd
    src_biker_anims = cfg.DEV_SHARED_SEQUENCES / "biker_light_anims"
    dst_biker_anims = cfg.SHARED_DIR / "biker_light_anims"
    if dst_biker_anims.exists():
        shutil.rmtree(dst_biker_anims)
    shutil.copytree(src_biker_anims, dst_biker_anims)
    shutil.copy2(cfg.SHARED_DIR / "anims" / "TeenAngst.smd", dst_biker_anims / "Biker.smd")

    valid_bones = parse_definebones_names(cfg.SHARED_DIR / "DefineBones.qci")
    assert len(valid_bones) == cfg.EXPECTED_3P_BONES, (len(valid_bones), cfg.EXPECTED_3P_BONES)
    nodes_ref, world_ref = p3mod.load_proportions_world(cfg.SHARED_DIR / "ref.smd")
    id2nm = {i: n for i, n, _ in nodes_ref}
    ref_local_pos: dict[str, np.ndarray] = {}
    for _, nm, par in nodes_ref:
        if par >= 0:
            M = np.linalg.inv(world_ref[id2nm[par]]) @ world_ref[nm]
            ref_local_pos[nm] = M[:3, 3]

    for smd_p in sorted(dst_biker_anims.glob("*.smd")):
        filter_and_normalize_smd(
            smd_p,
            valid_bones=valid_bones,
            ref_local_pos=ref_local_pos,
            normalize_lengths=(smd_p.name == "dlc1_intro_male_idle.smd"),
        )

    checked = 0
    for ad in ("anims", "teenangst_light_anims", "biker_light_anims"):
        for smd_p in sorted((cfg.SHARED_DIR / ad).glob("*.smd")):
            checked += 1
            extra = [bn for bn in parse_smd_node_names(smd_p) if bn not in valid_bones]
            assert not extra, f"Unexpected bone(s) in {ad}/{smd_p.name}: {extra[:5]}"
    print(f"  Bone-subset gate PASS: checked {checked} anim SMDs across anims/teenangst_light/biker_light, 0 extra bones")
    return {"qci_stats": qci_stats, "anim_smds_checked": checked}


def make_3p_qc_text(tpl_3p: str, mdl_rel: str, mat_key: str, anim_qci: str) -> str:
    txt = tpl_3p
    assert '$modelname "survivors/survivor_teenangst.mdl"' in txt
    txt = txt.replace('$modelname "survivors/survivor_teenangst.mdl"', f'$modelname "{mdl_rel}"', 1)

    old_cd = f'$cdmaterials "{cfg.OLD_MAT_3P}/"'
    assert old_cd in txt, f"Expected {old_cd} in 3P QC template"
    txt = txt.replace(old_cd, f'$cdmaterials "{cfg.new_mat_3p(mat_key)}/"', 1)

    assert '$include "animation_zoey.qci"' in txt
    txt = txt.replace('$include "animation_zoey.qci"', f'$include "../qc/{anim_qci}"', 1)

    if mat_key != "zoey":
        assert f"{cfg.MAT_PREFIX}_zoey" not in txt.lower()
    return txt


def make_1p_qc_text(tpl_1p: str, arms_mdl_rel: str, mat_key: str) -> str:
    txt = tpl_1p
    assert '$modelname "weapons/arms/v_arms_zoey.mdl"' in txt
    txt = txt.replace('$modelname "weapons/arms/v_arms_zoey.mdl"', f'$modelname "{arms_mdl_rel}"', 1)

    old_cd = f'$cdmaterials "{cfg.OLD_MAT_1P}/"'
    assert old_cd in txt, f"Expected {old_cd} in 1P QC template"
    txt = txt.replace(old_cd, f'$cdmaterials "{cfg.new_mat_1p(mat_key)}/"', 1)

    if mat_key != "zoey":
        assert f"{cfg.MAT_PREFIX}_zoey" not in txt.lower()
    return txt


def assert_qc_gates(qc_path: Path, is_3p: bool, mat_key: str) -> None:
    txt = qc_path.read_text(encoding="utf-8")
    low = txt.lower()
    if mat_key != "zoey":
        assert f"{cfg.MAT_PREFIX}_zoey" not in low, f"zoey namespace leaked in {qc_path.name}"
    cd_lines = [l.strip() for l in txt.splitlines() if l.strip().lower().startswith("$cdmaterials")]
    exp_cd = cfg.new_mat_3p(mat_key) if is_3p else cfg.new_mat_1p(mat_key)
    assert cd_lines == [f'$cdmaterials "{exp_cd}/"'], (qc_path.name, cd_lines, exp_cd)
    for m in re.finditer(r'\$include\s+"([^"]+)"', txt, re.I):
        inc_p = (qc_path.parent / m.group(1)).resolve()
        assert inc_p.is_file(), f"Missing $include target in {qc_path.name}: {m.group(1)} -> {inc_p}"
    if is_3p:
        body_cnt = sum(1 for l in txt.splitlines() if l.strip().lower().startswith("$body "))
        assert body_cnt == 6, f"Expected 6 $body (+1 $model face = 7 BodyParts) in {qc_path.name}, got {body_cnt}"
        assert "$discardvertexanimationnormals" in low
        assert "$mostlyopaque" in low
        assert '$model "face" "../shared/bp_face.smd"' in txt
        assert 'mouth 0 "mouth" "ValveBiped.Bip01_Head1" 0 1 0' in txt
        assert 'flexfile "../shared/bp_face.vta"' in txt
        assert len(re.findall(r"^\s*flexcontroller ", txt, re.M)) == cfg.EXPECTED_3P_FLEX_CONTROLLERS
        assert '$proceduralbones "../shared/alf_correctives.vrd"' in txt
        assert '$include "../shared/jigglebone.qci"' in txt
    else:
        assert '$model "arms" "../shared/alf_arms.smd"' in txt
        assert '$include "../shared/arms_bonemerge_59.qci"' in txt
        assert '$sequence "idle" "../shared/alf_arms_idle.smd"' in txt
        assert "loop" not in low.split('$sequence "idle"')[1]
        assert "$keyvalues" not in low and "particles" not in low


def assert_deathpose_qc_gates(qc_path: Path, mat_key: str) -> None:
    bp_names = [bp for bp, _ in cfg.EXPECTED_3P_BODYPARTS]
    dpkit.assert_deathpose_qc_gates(
        qc_path,
        bodypart_names=bp_names,
        mat_3p_rel=cfg.new_mat_3p(mat_key),
        smd_prefix="../shared/deathpose",
        forbidden_substring=(f"{cfg.MAT_PREFIX}_zoey" if mat_key != "zoey" else None),
    )


def step2_generate_36_qcs() -> dict:
    print("\n=== [Pack8 S1.2] Generating 38 QCs (19 split + 19 bundle, incl. Bill deathpose) ===", flush=True)
    tpl_3p = (cfg.QC_DIR / "survivor_teenangst.qc").read_text(encoding="utf-8").replace("\r\n", "\n")
    tpl_1p = (cfg.QC_DIR / "v_arms_zoey.qc").read_text(encoding="utf-8").replace("\r\n", "\n")

    for d in (cfg.QC_SPLIT_DIR, cfg.QC_BUNDLE_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    counts = {"split": 0, "bundle": 0}
    for mode, out_dir in (("split", cfg.QC_SPLIT_DIR), ("bundle", cfg.QC_BUNDLE_DIR)):
        for spec in cfg.SURVIVORS:
            mat_key = spec.key if mode == "split" else "all"
            qc3 = out_dir / f"survivor_{spec.key}.qc"
            qc3.write_text(make_3p_qc_text(tpl_3p, spec.mdl_rel, mat_key, f"animation_{spec.key}.qci"), encoding="utf-8")
            assert_qc_gates(qc3, is_3p=True, mat_key=mat_key)
            counts[mode] += 1

            qc1 = out_dir / f"v_arms_{spec.key}.qc"
            qc1.write_text(make_1p_qc_text(tpl_1p, spec.arms_mdl_rel, mat_key), encoding="utf-8")
            assert_qc_gates(qc1, is_3p=False, mat_key=mat_key)
            counts[mode] += 1

            if spec.key in cfg.LIGHT_MODELS:
                l_mdl_rel, l_qci = cfg.LIGHT_MODELS[spec.key]
                qcl = out_dir / f"survivor_{spec.key}_light.qc"
                qcl.write_text(make_3p_qc_text(tpl_3p, l_mdl_rel, mat_key, l_qci), encoding="utf-8")
                assert_qc_gates(qcl, is_3p=True, mat_key=mat_key)
                counts[mode] += 1

            if spec.key == cfg.DEATHPOSE_ROLE_KEY:
                qcd = out_dir / "namvet_deathpose.qc"
                bp_names = [bp for bp, _ in cfg.EXPECTED_3P_BODYPARTS]
                qcd.write_text(
                    dpkit.make_deathpose_qc_text(bp_names, f"{cfg.new_mat_3p(mat_key)}/", smd_prefix="../shared/deathpose"),
                    encoding="utf-8",
                )
                assert_deathpose_qc_gates(qcd, mat_key=mat_key)
                counts[mode] += 1

    print(f"  Generated & gated QCs: split={counts['split']}, bundle={counts['bundle']} (total={sum(counts.values())})")
    return counts


def compile_qc_nekomdl(qc_path: Path, outdir: Path, log_path: Path, strip_legacy: bool = True) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [str(cfg.NEKOMDL_EXE), "-outdir", str(outdir), "-nowarnings", qc_path.name],
        cwd=str(qc_path.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_path.write_text(res.stdout + "\n" + res.stderr, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"nekomdl failed for {qc_path} (rc={res.returncode}), see {log_path}")
    if strip_legacy:
        for ext in ("*.dx80.vtx", "*.sw.vtx"):
            for f in outdir.rglob(ext):
                if f.exists():
                    f.unlink()


def check_3p_jiggle_flags(mdl_bytes: bytes, tag: str) -> None:
    jflags = p4mod.inspect_compiled_jiggle_flags(mdl_bytes)
    assert len(jflags) == cfg.EXPECTED_3P_JIGGLE_COUNT, (tag, len(jflags))
    for nm, jf in jflags.items():
        assert jf["flags"] == 0x0031, f"{tag}: {nm} flags={jf['flags']:#x} != 0x0031"


def quick_verify_deathpose(stage: Path, tag: str) -> None:
    base = stage / "models" / cfg.DEATHPOSE_MDL_REL[:-4]
    assert not base.with_suffix(".phy").exists(), f"{tag}: deathpose must not have .phy"
    mdl_b = base.with_suffix(".mdl").read_bytes()
    vvd_b = base.with_suffix(".vvd").read_bytes()
    info = cfg.inspect_mdl_bytes(mdl_b)
    vvd = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
    assert len(info["bones"]) == cfg.EXPECTED_DEATHPOSE_BONES and info["bones"][0][0] == "static_prop", (tag, info["bones"])
    assert [n for n, _, _ in info["sequences"]] == ["ref"], (tag, info["sequences"])
    assert vvd["coincident_vertices_with_different_weights"] == 0, (tag, vvd)


def quick_verify_role(stage: Path, spec: cfg.SurvivorSpec, is_light: bool = False) -> None:
    if is_light:
        l_mdl_rel, _ = cfg.LIGHT_MODELS[spec.key]
        base = stage / "models" / l_mdl_rel[:-4]
        mdl_b = base.with_suffix(".mdl").read_bytes()
        vvd_b = base.with_suffix(".vvd").read_bytes()
        info = cfg.inspect_mdl_bytes(mdl_b)
        vvd = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
        procs = dict(Counter(p for _, _, p in info["bones"]))
        locks = read_mdl_ikautoplaylocks(mdl_b)
        assert len(info["bones"]) == cfg.EXPECTED_LIGHT_BONES
        assert procs == cfg.EXPECTED_3P_PROCTYPE, (spec.key, "light", procs)
        check_3p_jiggle_flags(mdl_b, f"{spec.key}_light")
        assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS, (spec.key, "light", locks)
        assert len(info["sequences"]) == cfg.EXPECTED_LIGHT_SEQS, (spec.key, len(info["sequences"]))
        assert vvd["vertices"] == cfg.EXPECTED_3P_VVD_VERTS and vvd["coincident_vertices_with_different_weights"] == 0
        return

    base3 = stage / "models" / spec.mdl_rel[:-4]
    mdl3_b = base3.with_suffix(".mdl").read_bytes()
    vvd3_b = base3.with_suffix(".vvd").read_bytes()
    info3 = cfg.inspect_mdl_bytes(mdl3_b)
    vvd3 = cfg.verify_vvd_bytes(vvd3_b, info3["checksum"])
    assert len(info3["bones"]) == cfg.EXPECTED_3P_BONES
    procs = dict(Counter(p for _, _, p in info3["bones"]))
    assert procs == cfg.EXPECTED_3P_PROCTYPE, (spec.key, procs)
    check_3p_jiggle_flags(mdl3_b, spec.key)
    locks = read_mdl_ikautoplaylocks(mdl3_b)
    assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS, (spec.key, locks)
    assert vvd3["vertices"] == cfg.EXPECTED_3P_VVD_VERTS and vvd3["coincident_vertices_with_different_weights"] == 0
    eye_norm = tuple(round(float(x), 2) + 0.0 for x in info3["eye_position"])
    assert eye_norm == cfg.EXPECTED_3P_EYE_POS, (spec.key, eye_norm)
    seq_names = [n for n, _, _ in info3["sequences"]]
    assert len(seq_names) == cfg.expected_total_seqs(spec), (spec.key, len(seq_names))
    assert seq_names[0].lower() == spec.root_seq.lower()
    rag_idx = next(i for i, n in enumerate(seq_names) if n.lower() == "ragdoll")
    assert rag_idx == spec.expected_ragdoll_idx
    assert seq_names[-2:] == ["reference", "proportions"]

    base1 = stage / "models" / spec.arms_mdl_rel[:-4]
    mdl1_b = base1.with_suffix(".mdl").read_bytes()
    vvd1_b = base1.with_suffix(".vvd").read_bytes()
    info1 = cfg.inspect_mdl_bytes(mdl1_b)
    vvd1 = cfg.verify_vvd_bytes(vvd1_b, info1["checksum"])
    proc1 = dict(Counter(p for _, _, p in info1["bones"]))
    assert len(info1["bones"]) == cfg.EXPECTED_1P_BONES and proc1 == cfg.EXPECTED_1P_PROCTYPE, (spec.key, proc1)
    assert len(info1["sequences"]) == 1 and info1["sequences"][0][2] == 0
    assert vvd1["vertices"] == cfg.EXPECTED_1P_VVD_VERTS and vvd1["coincident_vertices_with_different_weights"] == 0


def prepare_vgui_master_images() -> tuple[Image.Image, Image.Image, Image.Image, bytes]:
    """复用 qa/vgui_raw/ 已验收的阿芙 Manuka 风格纯透明大头 HUD / 大厅肖像与 2:1 横向倒地全身立绘。"""
    raw_dir = cfg.QA_DIR / "vgui_raw"
    out_dir = cfg.QA_PACK8_DIR / "vgui_8in1"
    out_dir.mkdir(parents=True, exist_ok=True)

    im_hud_raw = Image.open(raw_dir / "s_panel_teenangst_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    assert im_hud_raw.getchannel("A").getextrema()[0] < 10
    im_hud = bmat.bleed_transparent_rgb(im_hud_raw, iters=12)

    im_lob_raw = Image.open(raw_dir / "select_zoey_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    assert im_lob_raw.getchannel("A").getextrema()[0] < 10
    im_lob = bmat.bleed_transparent_rgb(im_lob_raw, iters=12)

    im_inc_raw = Image.open(raw_dir / "s_panel_teenangst_incap.png").convert("RGBA").resize((512, 256), Image.Resampling.LANCZOS)
    assert im_inc_raw.getchannel("A").getextrema()[0] < 10
    im_inc = bmat.bleed_transparent_rgb(im_inc_raw, iters=12)

    im_hud_raw.save(out_dir / "HUD头像_512.png")
    im_lob_raw.save(out_dir / "大厅头像_512.png")
    im_inc_raw.save(out_dir / "倒地立绘_512x256.png")

    # 仅 JPEG 封面图 (addonimage.jpg) 叠加暖粉银雾放射渐变底板
    bg_cov = p6mod.make_radial_gradient(512, 512, (245, 236, 232), (66, 52, 74))
    im_cov_512 = Image.alpha_composite(bg_cov, im_lob_raw).convert("RGB")
    cover_p = out_dir / "addonimage.jpg"
    im_cov_512.resize((256, 256), Image.Resampling.LANCZOS).save(
        cover_p, format="JPEG", quality=93, progressive=False, optimize=False, subsampling=0
    )
    jpg_bytes = cover_p.read_bytes()
    jpg_info = cfg.inspect_jpeg_sof(jpg_bytes)
    assert jpg_info["is_baseline_rgb_256"], f"Invalid addonimage.jpg: {jpg_info}"
    print(f"  Prepared Alf Manuka-style transparent 512 VGUI PNGs + 256x256 Baseline addonimage.jpg ({len(jpg_bytes):,} B)")
    return im_hud, im_lob, im_inc, jpg_bytes


def stage_vgui_for_specs(
    stage: Path,
    specs: tuple[cfg.SurvivorSpec, ...],
    im_hud: Image.Image,
    im_lob: Image.Image,
    im_inc: Image.Image,
) -> None:
    vgui_dir = stage / "materials" / "vgui"
    vgui_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        for tex_name, im, exp_sz, has_alpha in (
            (spec.vgui_panel, im_hud, cfg.VGUI_SIZES["panel"], True),
            (spec.vgui_select, im_lob, cfg.VGUI_SIZES["select"], True),
            (spec.vgui_incap, im_inc, cfg.VGUI_SIZES["incap"], True),
        ):
            vtf_p = vgui_dir / f"{tex_name}.vtf"
            # 阿芙 single/p1_build_materials.write_vtf_72_rgba8888() 返回 dict，必须取 tuple(st["size"])！
            st = bmat.write_vtf_72_rgba8888(im, vtf_p, clamp=True, keep_alpha=has_alpha)
            assert tuple(st["size"]) == exp_sz, (tex_name, st, exp_sz)
            raw_vtf = vtf_p.read_bytes()
            ver_maj, ver_min, _, w, h, flags = struct.unpack_from("<IIIHHI", raw_vtf, 4)
            assert (ver_maj, ver_min) == (7, 2) and (w, h) == exp_sz
            assert (flags & 0x000C) == 0x000C
            if has_alpha:
                assert (flags & 0x2000) == 0x2000
            else:
                assert (flags & 0x2000) == 0

            vmt_txt = "\n".join([
                '"UnlitGeneric"',
                "{",
                f'\t"$basetexture"\t"vgui/{tex_name}"',
                '\t"$translucent"\t"1"',
                '\t"$vertexalpha"\t"1"',
                '\t"$vertexcolor"\t"1"',
                '\t"$ignorez"\t"1"',
                '\t"$no_fullbright"\t"1"',
                '\t"$nolod"\t"1"',
                "}",
            ]) + "\n"
            (vgui_dir / f"{tex_name}.vmt").write_text(vmt_txt, encoding="utf-8")


def stage_redirected_materials(stage: Path, mat_key: str) -> None:
    """隔离重定向混合 PBR 材质（3P: 16 VMT / 27 VTF；1P: 5 VMT / 0 VTF），硬断言 0 旧路径残留与 PBR 参数完整。"""
    new3 = cfg.new_mat_3p(mat_key)
    new1 = cfg.new_mat_1p(mat_key)
    for is_3p, (old_rel, new_rel) in ((True, (cfg.OLD_MAT_3P, new3)), (False, (cfg.OLD_MAT_1P, new1))):
        src_d = cfg.GAME_REMAKE_DIR / "materials" / old_rel
        dst_d = stage / "materials" / new_rel
        if dst_d.exists():
            shutil.rmtree(dst_d)
        dst_d.mkdir(parents=True, exist_ok=True)
        sh_cnt: Counter[str] = Counter()
        vtf_cnt = 0
        for p in sorted(src_d.iterdir()):
            if not p.is_file():
                continue
            dst_p = dst_d / p.name.lower()
            if p.suffix.lower() == ".vtf":
                shutil.copy2(p, dst_p)
                vtf_cnt += 1
            elif p.suffix.lower() == ".vmt":
                txt = p.read_text(encoding="utf-8")
                txt = txt.replace(cfg.OLD_MAT_3P, new3).replace(cfg.OLD_MAT_1P, new1)
                low = txt.lower()
                if mat_key != "zoey":
                    assert f"{cfg.MAT_PREFIX}_zoey" not in low, f"Residual zoey namespace in {dst_p}"
                assert '"$nodecal"' in low, f"Missing $nodecal in {dst_p}"
                sh = next(l.strip().strip('"').lower() for l in txt.splitlines() if l.strip())
                sh_cnt[sh] += 1
                if sh == "pbr":
                    for req in ('"$model"', '"$mraotexture"', '"$bumpmap"', '"$envmap"', '"$emissiontint"'):
                        assert req in low, f"PBR VMT {dst_p} missing {req}"
                    assert cfg.PBR_EMISSION_TINT.lower() in low, f"PBR VMT {dst_p} emissiontint mismatch"
                dst_p.write_text(txt, encoding="utf-8")
        if is_3p:
            assert dict(sh_cnt) == cfg.EXPECTED_3P_SHADER_DIST, (mat_key, "3p", dict(sh_cnt))
            assert vtf_cnt == cfg.EXPECTED_3P_VTF_COUNT, (mat_key, "3p vtf", vtf_cnt)
        else:
            assert dict(sh_cnt) == cfg.EXPECTED_1P_SHADER_DIST, (mat_key, "1p", dict(sh_cnt))
            assert vtf_cnt == cfg.EXPECTED_1P_VTF_COUNT, (mat_key, "1p vtf", vtf_cnt)


def write_addon_metadata(stage: Path, role_key: str | None, addonimage_bytes: bytes) -> None:
    """严格遵循 SKILL 06 最新规范：UTF-8 无 BOM、省略 addontagline、仅角色替换说明、无版本号与技术参数。"""
    content = "\n".join([
        '"AddonInfo"',
        "{",
        "\taddonSteamAppID\t\t550",
        f'\taddontitle\t\t"{cfg.addon_title_for(role_key)}"',
        f'\taddonversion\t\t"{cfg.RELEASE_VERSION}"',
        f'\taddonauthor\t\t"{cfg.ADDON_AUTHOR}"',
        f'\taddonDescription\t"{cfg.addon_desc_for(role_key)}"',
        "\taddonContent_Survivor\t1",
        "}",
    ]) + "\n"
    ai_bytes = content.encode("utf-8")
    assert not ai_bytes.startswith(b"\xef\xbb\xbf")
    assert b"addontagline" not in ai_bytes.lower()
    (stage / "addoninfo.txt").write_bytes(ai_bytes)
    (stage / "addonimage.jpg").write_bytes(addonimage_bytes)


def pack_vpk_via_ascii(stage_dir: Path, ascii_name: str, final_dest: Path) -> None:
    cfg.BUILD_8IN1_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="_vpk_ascii_", dir=cfg.BUILD_8IN1_DIR) as tmp:
        ascii_tmp = Path(tmp)
        src_copy = ascii_tmp / ascii_name
        shutil.copytree(stage_dir, src_copy)
        out_vpk = ascii_tmp / f"{ascii_name}.vpk"
        res = subprocess.run(
            [str(cfg.VPK_EXE), str(src_copy)],
            cwd=str(ascii_tmp),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0 or not out_vpk.exists():
            print(res.stdout)
            print(res.stderr)
            raise RuntimeError(f"vpk.exe failed for {ascii_name} (rc={res.returncode})")
        final_dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(out_vpk, final_dest)
    print(f"  Packed VPK: {final_dest.name} ({final_dest.stat().st_size / 1048576:.2f} MB)", flush=True)


def build_one_split(
    spec: cfg.SurvivorSpec,
    im_hud: Image.Image,
    im_lob: Image.Image,
    im_inc: Image.Image,
    addonimage_bytes: bytes,
) -> int:
    stage = cfg.SPLIT_WORK_DIR / spec.key / "game"
    stage.mkdir(parents=True, exist_ok=True)
    cnt = 0
    compile_qc_nekomdl(cfg.QC_SPLIT_DIR / f"survivor_{spec.key}.qc", stage, cfg.LOGS_8IN1_DIR / f"split_3p_{spec.key}.log")
    compile_qc_nekomdl(cfg.QC_SPLIT_DIR / f"v_arms_{spec.key}.qc", stage, cfg.LOGS_8IN1_DIR / f"split_1p_{spec.key}.log")
    cnt += 2
    with _SOURCEIO_LOCK:
        quick_verify_role(stage, spec, is_light=False)
    if spec.key in cfg.LIGHT_MODELS:
        compile_qc_nekomdl(
            cfg.QC_SPLIT_DIR / f"survivor_{spec.key}_light.qc", stage, cfg.LOGS_8IN1_DIR / f"split_light_{spec.key}.log"
        )
        cnt += 1
        with _SOURCEIO_LOCK:
            quick_verify_role(stage, spec, is_light=True)
    if spec.key == cfg.DEATHPOSE_ROLE_KEY:
        compile_qc_nekomdl(
            cfg.QC_SPLIT_DIR / "namvet_deathpose.qc", stage, cfg.LOGS_8IN1_DIR / "split_deathpose_bill.log"
        )
        cnt += 1
        with _SOURCEIO_LOCK:
            quick_verify_deathpose(stage, "split_bill_deathpose")

    stage_redirected_materials(stage, spec.key)
    stage_vgui_for_specs(stage, (spec,), im_hud, im_lob, im_inc)
    write_addon_metadata(stage, role_key=spec.key, addonimage_bytes=addonimage_bytes)
    pack_vpk_via_ascii(stage, f"alf_split_{spec.key}", cfg.DELIVERY_SPLIT_DIR / cfg.split_vpk_name(spec.key))
    return cnt


def step3_compile_and_pack_9_vpks() -> int:
    print("\n=== [Pack8 S1.3] Compiling 36 Models via NekoMDL 2.3.0 & Packing 9 Chinese VPKs ===", flush=True)
    im_hud, im_lob, im_inc, addonimage_bytes = prepare_vgui_master_images()

    for d in (cfg.LOGS_8IN1_DIR, cfg.SPLIT_WORK_DIR, cfg.BUNDLE_WORK_DIR, cfg.DELIVERY_SPLIT_DIR, cfg.DELIVERY_BUNDLE_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    compile_count = 0

    # A. 独立分包：先编 Zoey 首检，通过后 4 线程并行其余 7 位角色
    zoey_spec = cfg.SPEC_BY_KEY["zoey"]
    other_specs = [s for s in cfg.SURVIVORS if s.key != "zoey"]
    print("  [Split Pilot] Compiling & verifying Zoey split first...", flush=True)
    compile_count += build_one_split(zoey_spec, im_hud, im_lob, im_inc, addonimage_bytes)
    print("  >>> Zoey pilot PASSED! Building remaining 7 splits in parallel (4 workers)...", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(build_one_split, s, im_hud, im_lob, im_inc, addonimage_bytes): s for s in other_specs}
        for f in as_completed(futs):
            compile_count += f.result()

    # B. 全 8 人整合包：并行按角色编译 19 个模型至 bundle_work/game（含比尔尸体）
    print("\n  [Bundle All-8] Compiling 19 bundle models (4 workers)...", flush=True)
    b_stage = cfg.BUNDLE_WORK_DIR / "game"
    b_stage.mkdir(parents=True, exist_ok=True)

    def _compile_bundle_role(spec: cfg.SurvivorSpec) -> int:
        c = 0
        compile_qc_nekomdl(
            cfg.QC_BUNDLE_DIR / f"survivor_{spec.key}.qc",
            b_stage,
            cfg.LOGS_8IN1_DIR / f"bundle_3p_{spec.key}.log",
            strip_legacy=False,
        )
        compile_qc_nekomdl(
            cfg.QC_BUNDLE_DIR / f"v_arms_{spec.key}.qc",
            b_stage,
            cfg.LOGS_8IN1_DIR / f"bundle_1p_{spec.key}.log",
            strip_legacy=False,
        )
        c += 2
        if spec.key in cfg.LIGHT_MODELS:
            compile_qc_nekomdl(
                cfg.QC_BUNDLE_DIR / f"survivor_{spec.key}_light.qc",
                b_stage,
                cfg.LOGS_8IN1_DIR / f"bundle_light_{spec.key}.log",
                strip_legacy=False,
            )
            c += 1
        if spec.key == cfg.DEATHPOSE_ROLE_KEY:
            compile_qc_nekomdl(
                cfg.QC_BUNDLE_DIR / "namvet_deathpose.qc",
                b_stage,
                cfg.LOGS_8IN1_DIR / "bundle_deathpose_bill.log",
                strip_legacy=False,
            )
            c += 1
        return c

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_compile_bundle_role, s): s for s in cfg.SURVIVORS}
        for f in as_completed(futs):
            compile_count += f.result()

    for ext in ("*.dx80.vtx", "*.sw.vtx"):
        for fp in b_stage.rglob(ext):
            fp.unlink()

    for spec in cfg.SURVIVORS:
        quick_verify_role(b_stage, spec, is_light=False)
        if spec.key in cfg.LIGHT_MODELS:
            quick_verify_role(b_stage, spec, is_light=True)
    quick_verify_deathpose(b_stage, "bundle_bill_deathpose")

    stage_redirected_materials(b_stage, "all")
    stage_vgui_for_specs(b_stage, cfg.SURVIVORS, im_hud, im_lob, im_inc)
    write_addon_metadata(b_stage, role_key=None, addonimage_bytes=addonimage_bytes)
    pack_vpk_via_ascii(b_stage, "alf_bundle_all8", cfg.DELIVERY_BUNDLE_DIR / cfg.BUNDLE_VPK_NAME)

    assert compile_count == 38, f"Expected 38 NekoMDL compiles, got {compile_count}"
    print(f"  All {compile_count} NekoMDL compiles & 9 Chinese VPKs packed successfully!", flush=True)
    return compile_count


def main() -> None:
    cfg.QA_PACK8_DIR.mkdir(parents=True, exist_ok=True)
    sync_rep = step1_sync_sequences_and_anims()
    qc_rep = step2_generate_36_qcs()
    compile_count = step3_compile_and_pack_9_vpks()
    meta = {
        "release_version": cfg.RELEASE_VERSION,
        "sync": sync_rep,
        "qcs": qc_rep,
        "total_nekomdl_compiles": compile_count,
    }
    (cfg.QA_PACK8_DIR / "s1_build_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"=== [Pack8 S1 DONE] 36 compiles + 9 VPKs ready in {cfg.BUILD_8IN1_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
