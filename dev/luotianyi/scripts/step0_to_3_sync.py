# -*- coding: utf-8 -*-
"""
《极昼星蝶 · 洛天依》1转8：
- S0 & S1：环境预检、建立独立工程目录、记录 luotianyi_louis_remake 与游戏目录只读基线 SHA-256；
- S2：同步极昼星蝶单人路易斯版 v1.0.5 全部 3P/1P 共享源（含 ikautoplaylock 0 1、6-BodyPart、63 骨 1P 物理垂丝带手模）、
      同步全 8 人 Plan A2 舞蹈对齐序列 QCI 与 2 份 _light 序列 QCI、执行骨名子集门禁、校验 _light 动画归一化；
- S3：同步 v1.0.5 纯 VertexLitGeneric 零前置无损材质母版并全量审计（0 PBR / 0 孤立 / 3P 全 25 VMT 带 $nodecal 1 /
      0 $translucent+$EmissiveBlend 冲突 / 1P 5 VMT 0 冗余 VTF）。
严禁改动 luotianyi_louis_remake/、sugar_8in1_remake/ 与游戏目录！
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_luotianyi8 as cfg
from sync_and_build import _normalize_smd_to_ref_lengths  # noqa: E402

TEX_REF_RE = re.compile(
    r'"\$(?:basetexture|bumpmap|lightwarptexture|selfillummask|emissiveblendbasetexture|emissiveblendtexture|emissiveblendflowtexture)"\s+"([^"]+)"',
    re.I,
)
BUILTIN_TEXTURES = {"vgui/white"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_tree_hashes(root: Path, subdirs: tuple[str, ...]) -> dict[str, dict]:
    out = {}
    for sd in subdirs:
        base = root / sd
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                out[rel] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    return out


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


def parse_smd_material_names(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    mats = set()
    in_tris = False
    idx = 0
    while idx < len(lines):
        s = lines[idx].strip()
        if not in_tris:
            if s == "triangles":
                in_tris = True
            idx += 1
            continue
        if s == "end":
            break
        if s:
            mats.add(s)
            idx += 4
        else:
            idx += 1
    return mats


def step_s0_and_s1() -> dict:
    print("=== [S0 & S1] Pre-flight check, creating project skeleton & recording read-only baselines ===")
    for p in (
        cfg.LOUIS_ROOT,
        cfg.SUGAR_ROOT,
        cfg.HOST_PYTHON,
        cfg.MOD_BUILDER_LIB,
        cfg.NEKOMDL_EXE,
        cfg.BLENDER_EXE,
        cfg.VPK_EXE,
        cfg.SOURCEIO_PARENT,
    ):
        assert p.exists(), f"Missing required path: {p}"

    import numpy  # noqa: F401
    import PIL  # noqa: F401

    for d in (
        cfg.REFERENCES_DIR,
        cfg.SHARED_DIR,
        cfg.QC_DIR,
        cfg.QC_BUNDLE_DIR,
        cfg.QC_SPLIT_DIR,
        cfg.SCRIPTS_DIR,
        cfg.BUILD_DIR,
        cfg.MAT_MASTER_DIR,
        cfg.BUNDLE_WORK_DIR,
        cfg.SPLIT_WORK_DIR,
        cfg.DELIVERY_BUNDLE_DIR,
        cfg.DELIVERY_SPLIT_DIR,
        cfg.QA_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    louis_hashes = collect_tree_hashes(
        cfg.LOUIS_ROOT,
        ("source", "game_remake", "qa/vgui_raw", "delivery"),
    )
    (cfg.REFERENCES_DIR / "louis_baseline_sha256.json").write_text(
        json.dumps(louis_hashes, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    al_p = cfg.L4D2_DIR / "left4dead2" / "addonlist.txt"
    addons_d = cfg.L4D2_DIR / "left4dead2" / "addons"
    game_base = {
        "addonlist_sha256": sha256_file(al_p),
        "addons_vpk_count": len(list(addons_d.glob("*.vpk"))),
        "addons_vpk_names": sorted(p.name for p in addons_d.glob("*.vpk")),
    }
    (cfg.REFERENCES_DIR / "game_readonly_baseline.json").write_text(
        json.dumps(game_base, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"  Recorded read-only baselines: louis={len(louis_hashes)} files, "
        f"game addons={game_base['addons_vpk_count']} vpks, addonlist={game_base['addonlist_sha256'][:16]}..."
    )
    return {"louis_baseline_files": len(louis_hashes), "game_addons_vpk_count": game_base["addons_vpk_count"]}


def step_s2_sync_shared() -> dict:
    print("\n=== [S2] Syncing shared 3P/1P sources (v1.0.5), Plan A2 sequence QCIs, ikautoplaylock 0 1 & anim SMDs ===")
    lt_shared = cfg.LOUIS_ROOT / "source" / "shared"
    sugar_shared = cfg.SUGAR_ROOT / "source" / "shared"
    sugar_qc = cfg.SUGAR_ROOT / "source" / "qc"

    # 1. 从实机验收的 luotianyi_louis_remake v1.0.5 只读复制全部 3P/1P 共享源
    core_files = [
        "bp_face.smd",
        "bp_face.vta",
        "bp_hair_back.smd",
        "bp_head_acc.smd",
        "bp_body_upper.smd",
        "bp_skirt_inner.smd",
        "bp_sheer_wings.smd",
        "ref.smd",
        "proportions.smd",
        "DefineBones.qci",
        "jigglebone.qci",
        "luotianyi_correctives.vrd",
        "survivor_teenangst_physics.smd",
        "attachment.qci",
        "hbox.qci",
        "bonemerge.qci",
        "ikchain.qci",
        "ikautoplaylock.qci",
        "poseparameter.qci",
        "luotianyi_arms.smd",
        "luotianyi_arms_idle.smd",
        "arms_bonemerge_louis59.qci",
    ]
    copied_core = {}
    for fn in core_files:
        src = lt_shared / fn
        assert src.is_file(), f"Missing Luotianyi shared source: {src}"
        dst = cfg.SHARED_DIR / fn
        shutil.copy2(src, dst)
        copied_core[fn] = sha256_file(dst)
    print(f"  Copied {len(copied_core)} 3P/1P core shared files from luotianyi_louis_remake v1.0.5")

    # 1b. 确认 ikautoplaylock.qci 严格为 0 1 倒地腿部防扭曲修复
    ik_lock_txt = (cfg.SHARED_DIR / "ikautoplaylock.qci").read_text(encoding="utf-8").strip()
    assert '$ikautoplaylock "rfoot" 0 1' in ik_lock_txt and '$ikautoplaylock "lfoot" 0 1' in ik_lock_txt, ik_lock_txt
    print('  Verified shared/ikautoplaylock.qci == $ikautoplaylock "rfoot" 0 1 / "lfoot" 0 1 (Gate 9 incap leg fix)')

    # 2. 复制全 8 人 Plan A2 序列 QCI + 2 份 _light 序列 QCI
    qci_names = [f"animation_{s.key}.qci" for s in cfg.SURVIVORS] + [
        "animation_teenangst_light.qci",
        "animation_biker_light.qci",
    ]
    copied_qcis = {}
    for qn in qci_names:
        src = sugar_qc / qn
        assert src.is_file(), f"Missing sequence QCI: {src}"
        dst = cfg.QC_DIR / qn
        shutil.copy2(src, dst)
        copied_qcis[qn] = sha256_file(dst)

    # 校验 animation_louis.qci 与 luotianyi_louis_remake 逐字节一致
    assert sha256_file(cfg.QC_DIR / "animation_louis.qci") == sha256_file(
        cfg.LOUIS_ROOT / "source" / "qc" / "animation_louis.qci"
    ), "animation_louis.qci mismatch vs luotianyi_louis_remake!"

    # 校验 8 份 Plan A2 序列 QCI 零重复名且精确匹配官方 + dance_pad + 2
    qci_dup_check = {}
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
        qci_dup_check[s.key] = {"total": len(seq_names), "dance_pads": pad_cnt, "duplicates": 0}
    print(f"  Copied & verified {len(copied_qcis)} Plan A2 sequence QCIs (louis byte-identical, 0 dup names)")

    # 3. 同步 4 个动画目录（先同步 sugar_8in1，再对 luotianyi_louis_remake 已有动画目录以洛天依为准覆盖）
    anim_dirs = ("zoey_clones", "anims", "teenangst_light_anims", "biker_light_anims")
    same_cnt = 0
    diff_overrides = []
    for ad in anim_dirs:
        src_d = sugar_shared / ad
        dst_d = cfg.SHARED_DIR / ad
        assert src_d.is_dir(), f"Missing anim dir: {src_d}"
        if dst_d.exists():
            shutil.rmtree(dst_d)
        shutil.copytree(src_d, dst_d)

        lt_d = lt_shared / ad
        if lt_d.is_dir():
            for ltf in sorted(lt_d.rglob("*")):
                if not ltf.is_file():
                    continue
                rel = ltf.relative_to(lt_d)
                df = dst_d / rel
                if df.is_file():
                    h_lt, h_s = sha256_file(ltf), sha256_file(df)
                    if h_lt == h_s:
                        same_cnt += 1
                    else:
                        shutil.copy2(ltf, df)
                        diff_overrides.append({
                            "rel": f"{ad}/{rel.as_posix()}",
                            "luotianyi_sha256": h_lt,
                            "sugar_sha256": h_s,
                            "action": "overridden_with_luotianyi",
                        })
                else:
                    df.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ltf, df)
    print(f"  Synced anim dirs: identical overlap={same_cnt}, luotianyi overrides={len(diff_overrides)}")

    # 4. 骨名子集门禁：所有动画 SMD 节点均须属于洛天依 128 骨 ∪ 官方 ValveBiped 骨，0 第三方残留骨
    valid_bones = parse_definebones_names(cfg.SHARED_DIR / "DefineBones.qci")
    assert len(valid_bones) == cfg.EXPECTED_3P_BONES, f"Expected {cfg.EXPECTED_3P_BONES} bones, got {len(valid_bones)}"

    vpk_off = cfg.OfficialVpkLoader()
    official_vb_bones = set()
    for rel_off in (
        "models/survivors/anim_teenangst.mdl",
        "models/survivors/anim_biker.mdl",
        "models/survivors/survivor_teenangst.mdl",
        "models/survivors/survivor_biker.mdl",
        "models/survivors/survivor_teenangst_light.mdl",
        "models/survivors/survivor_biker_light.mdl",
    ):
        try:
            _, rb_off = vpk_off.read(rel_off)
            official_vb_bones.update(b[0] for b in cfg.inspect_mdl_bytes(rb_off)["bones"])
        except KeyError:
            continue

    checked_smds = 0
    unknown_bones = []
    official_ignored_vb = set()
    for ad in anim_dirs:
        for smd in sorted((cfg.SHARED_DIR / ad).rglob("*.smd")):
            checked_smds += 1
            for bn in parse_smd_node_names(smd):
                if bn not in valid_bones:
                    if bn in official_vb_bones and bn.startswith("ValveBiped."):
                        official_ignored_vb.add(bn)
                    else:
                        unknown_bones.append((smd.relative_to(cfg.SHARED_DIR).as_posix(), bn))
    assert not unknown_bones, f"Unknown/third-party bones in animation SMDs: {unknown_bones[:10]}"
    print(
        f"  Bone-subset gate PASSED: checked {checked_smds} animation SMDs, 0 unknown/third-party bones "
        f"({len(official_ignored_vb)} official ValveBiped helper bones safely ignored by compiler)"
    )

    # 5. _light 动画同步与归一化校验（biker_light & teenangst_light）
    shutil.copy2(cfg.SHARED_DIR / "anims" / "TeenAngst.smd", cfg.SHARED_DIR / "biker_light_anims" / "Biker.smd")
    shutil.copy2(cfg.SHARED_DIR / "anims" / "TeenAngst.smd", cfg.SHARED_DIR / "teenangst_light_anims" / "TeenAngst.smd")
    light_norm_status = {}
    for tag, smd_rel in (
        ("biker_light_idle", "biker_light_anims/dlc1_intro_male_idle.smd"),
        ("teenangst_light_idle", "teenangst_light_anims/dlc1_intro_zoey_idle.smd"),
    ):
        target_smd = cfg.SHARED_DIR / smd_rel
        with tempfile.TemporaryDirectory() as td:
            tmp_smd = Path(td) / target_smd.name
            shutil.copy2(target_smd, tmp_smd)
            _normalize_smd_to_ref_lengths(tmp_smd, cfg.SHARED_DIR / "ref.smd", pelvis_z_shift=0.0)
            if target_smd.read_bytes() == tmp_smd.read_bytes():
                light_norm_status[tag] = "byte_identical"
            else:
                shutil.copy2(tmp_smd, target_smd)
                light_norm_status[tag] = "normalized_to_luotianyi_ref"
        print(f"  _light normalization [{tag}]: {light_norm_status[tag]}")

    report = {
        "luotianyi_core_files": copied_core,
        "ikautoplaylock_verified_0_1": True,
        "sequence_qcis": copied_qcis,
        "qci_dup_check": qci_dup_check,
        "anim_overlap_identical": same_cnt,
        "anim_luotianyi_overrides": diff_overrides,
        "anim_smds_bone_checked": checked_smds,
        "unknown_bones": 0,
        "official_ignored_valvebiped_bones": sorted(official_ignored_vb),
        "light_norm_status": light_norm_status,
    }
    (cfg.REFERENCES_DIR / "shared_sync_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def step_s3_materials_master() -> dict:
    print("\n=== [S3] Assembling v1.0.5 pure VertexLitGeneric zero-dependency material master ===")
    if cfg.MAT_MASTER_DIR.exists():
        shutil.rmtree(cfg.MAT_MASTER_DIR)
    m3_dst = cfg.MAT_MASTER_DIR / cfg.OLD_MAT_3P
    m1_dst = cfg.MAT_MASTER_DIR / cfg.OLD_MAT_1P
    m3_dst.mkdir(parents=True, exist_ok=True)
    m1_dst.mkdir(parents=True, exist_ok=True)

    m3_src = cfg.LOUIS_ROOT / "game_remake" / "materials" / cfg.OLD_MAT_3P
    m1_src = cfg.LOUIS_ROOT / "game_remake" / "materials" / cfg.OLD_MAT_1P
    for p in sorted(m3_src.iterdir()):
        if p.is_file():
            shutil.copy2(p, m3_dst / p.name.lower())
    for p in sorted(m1_src.iterdir()):
        if p.is_file():
            shutil.copy2(p, m1_dst / p.name.lower())

    assert not any(p.is_dir() and p.name.lower() in ("hidden", "visible") for p in cfg.MAT_MASTER_DIR.rglob("*"))

    shaders_3p = Counter()
    shaders_1p = Counter()
    referenced_vtfs = set()
    all_vtfs = {p.resolve() for p in cfg.MAT_MASTER_DIR.rglob("*.vtf")}

    for vmt in sorted(cfg.MAT_MASTER_DIR.rglob("*.vmt")):
        txt = vmt.read_text(encoding="utf-8")
        low = txt.lower()
        rel = vmt.relative_to(cfg.MAT_MASTER_DIR).as_posix()
        first = next((l.strip().strip('"') for l in txt.splitlines() if l.strip() and not l.strip().startswith("//")), "?")

        assert '"pbr"' not in low and '"nekotoon"' not in low and '"nekoshader"' not in low, f"Forbidden shader in {rel}"
        assert "$no_draw" not in low, f"Forbidden $no_draw in {rel}"
        if '"$translucent"\t"1"' in txt or '"$translucent" "1"' in txt:
            assert '"$emissiveblendenabled"' not in low, f"Translucent + EmissiveBlend conflict in {rel}"

        if rel.startswith(cfg.OLD_MAT_3P + "/"):
            if vmt.stem == "lty_eye_hl":
                assert first == "UnlitGeneric", f"Expected UnlitGeneric for eye highlight {rel}, got {first}"
            else:
                assert first == "VertexLitGeneric", f"Expected VertexLitGeneric in {rel}, got {first}"
            assert '"$nodecal"\t"1"' in txt or '"$nodecal" "1"' in txt, f"3P VMT missing $nodecal 1: {rel}"
            shaders_3p[first] += 1
        elif rel.startswith(cfg.OLD_MAT_1P + "/"):
            assert first == "VertexLitGeneric", f"Expected VertexLitGeneric in 1P {rel}, got {first}"
            shaders_1p[first] += 1
        else:
            raise AssertionError(f"Unexpected VMT location in master: {rel}")

        for m in TEX_REF_RE.finditer(txt):
            ref_rel = m.group(1).strip("/\\").replace("\\", "/").lower()
            if ref_rel in BUILTIN_TEXTURES:
                continue
            vtf_p = cfg.MAT_MASTER_DIR / f"{ref_rel}.vtf"
            assert vtf_p.is_file(), f"Missing VTF referenced by {rel}: {ref_rel}.vtf"
            referenced_vtfs.add(vtf_p.resolve())

    orphans = sorted(p.relative_to(cfg.MAT_MASTER_DIR).as_posix() for p in (all_vtfs - referenced_vtfs))
    assert not orphans, f"Orphan VTFs in material master: {orphans}"

    vtf_fmts = Counter()
    for vp in sorted(all_vtfs):
        raw = vp.read_bytes()
        vmaj, vmin, _, w, h, fl = struct.unpack_from("<IIIHHI", raw, 4)
        _, img_fmt, _ = struct.unpack_from("<fIB", raw, 48)
        if vp.name.startswith("lightwarp_"):
            vtf_fmts[f"lightwarp_fmt{img_fmt}"] += 1
        else:
            assert (vmaj, vmin) == (7, 2) and img_fmt == 0, f"Non-lossless VTF in {vp.name}: v{vmaj}.{vmin} fmt={img_fmt}"
            vtf_fmts["RGBA8888"] += 1

    mats_3p_needed = set()
    for smd in sorted(cfg.SHARED_DIR.glob("bp_*.smd")):
        mats_3p_needed.update(parse_smd_material_names(smd))
    mats_3p_avail = {p.stem.lower() for p in m3_dst.glob("*.vmt")}
    missing_3p = {m for m in mats_3p_needed if m.lower() not in mats_3p_avail}
    assert not missing_3p, f"3P SMDs reference missing VMTs: {missing_3p}"

    mats_1p_needed = parse_smd_material_names(cfg.SHARED_DIR / "luotianyi_arms.smd")
    mats_1p_avail = {p.stem.lower() for p in m1_dst.glob("*.vmt")}
    missing_1p = {m for m in mats_1p_needed if m.lower() not in mats_1p_avail}
    assert not missing_1p, f"1P SMD references missing VMTs: {missing_1p}"

    baseline = {
        "material_mode": "Pure VertexLitGeneric Zero-Dependency Lossless (v1.0.5)",
        "3p_vmts": sorted(p.name for p in m3_dst.glob("*.vmt")),
        "3p_vtfs": sorted(p.name for p in m3_dst.glob("*.vtf")),
        "1p_vmts": sorted(p.name for p in m1_dst.glob("*.vmt")),
        "1p_vtfs": sorted(p.name for p in m1_dst.glob("*.vtf")),
        "3p_vmt_count": len(list(m3_dst.glob("*.vmt"))),
        "3p_vtf_count": len(list(m3_dst.glob("*.vtf"))),
        "1p_vmt_count": len(list(m1_dst.glob("*.vmt"))),
        "1p_vtf_count": len(list(m1_dst.glob("*.vtf"))),
        "3p_shaders": dict(shaders_3p),
        "1p_shaders": dict(shaders_1p),
        "vtf_lossless_formats": dict(vtf_fmts),
        "pbr_count": 0,
        "orphan_vtfs": 0,
        "smd_3p_materials_covered": sorted(mats_3p_needed),
        "smd_1p_materials_covered": sorted(mats_1p_needed),
    }
    assert baseline["3p_vmt_count"] == cfg.EXPECTED_3P_VMT_COUNT, baseline["3p_vmt_count"]
    assert baseline["3p_vtf_count"] == cfg.EXPECTED_3P_VTF_COUNT, baseline["3p_vtf_count"]
    assert baseline["1p_vmt_count"] == cfg.EXPECTED_1P_VMT_COUNT, baseline["1p_vmt_count"]
    assert baseline["1p_vtf_count"] == cfg.EXPECTED_1P_VTF_COUNT, baseline["1p_vtf_count"]

    (cfg.QA_DIR / "material_baseline.json").write_text(
        json.dumps(baseline, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"  Material master PASSED: 3P={baseline['3p_vmt_count']} VMTs ({dict(shaders_3p)}) / "
        f"{baseline['3p_vtf_count']} VTFs ({dict(vtf_fmts)}), "
        f"1P={baseline['1p_vmt_count']} VMTs / {baseline['1p_vtf_count']} VTFs (zero-duplicate), 0 PBR, 0 orphan, 0 missing"
    )
    return baseline


def main() -> None:
    step_s0_and_s1()
    step_s2_sync_shared()
    step_s3_materials_master()
    print("\n=== [S0-S3] ALL PRE-FLIGHT, SYNC & MATERIAL MASTER CHECKS PASSED ===")


if __name__ == "__main__":
    main()
