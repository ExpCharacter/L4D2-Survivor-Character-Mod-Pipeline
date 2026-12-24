# -*- coding: utf-8 -*-
"""
《极昼星蝶 · 洛天依》1转8：
- S4：基于实机验收的极昼星蝶 v1.0.5 3P/1P QC 模板生成 36 份 QC（18 独立分包 + 18 全8人整合包）并做门禁断言；
- S5：NekoMDL 2.3.0 编译全部 36 个模型（先编 Louis 分包首检，通过后批量编译其余 7 人与整合包），剔除 .dx80/.sw；
- S6：复用 v1.0.5 极昼星空 VGUI 母图合成 512 规格 3 张立绘 PNG、全 8 人 24 组无损 VGUI VTF/VMT 与 256x256 Baseline JPEG addonimage.jpg；
- S8：按角色严格隔离重定向材质（1P 零冗余共享同包 3P 无损贴图）+ 砂糖风格 UTF-8 无 BOM addoninfo.txt + ASCII 暂存封包 9 份中文 VPK。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_luotianyi8 as cfg

if str(cfg.LOUIS_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(cfg.LOUIS_ROOT / "scripts"))
import build_materials as bmat  # noqa: E402
import p6_vgui_and_mat_audit as p6mod  # noqa: E402


def inspect_compiled_jiggle_flags(mdl_bytes: bytes) -> dict[str, dict]:
    numbones, boneindex = struct.unpack_from("<ii", mdl_bytes, 156)
    res = {}
    for i in range(numbones):
        boff = boneindex + i * 216
        sznameindex = struct.unpack_from("<i", mdl_bytes, boff)[0]
        end = mdl_bytes.index(b"\x00", boff + sznameindex)
        bname = mdl_bytes[boff + sznameindex : end].decode("ascii", errors="replace")
        proctype, procindex = struct.unpack_from("<ii", mdl_bytes, boff + 164)
        if proctype == 5:
            joff = boff + procindex
            jflags, jlen, jmass = struct.unpack_from("<iff", mdl_bytes, joff)
            res[bname] = {
                "flags": jflags,
                "flags_hex": f"0x{jflags:04x}",
                "length": round(float(jlen), 3),
                "tip_mass": round(float(jmass), 3),
            }
    return res


def read_mdl_ikautoplaylocks(mdl_bytes: bytes) -> list[tuple[int, float, float, int]]:
    n, off = struct.unpack_from("<2i", mdl_bytes, 320)
    return [struct.unpack_from("<iffi", mdl_bytes, off + k * 32) for k in range(n)]


def make_3p_qc_text(tpl_3p: str, mdl_rel: str, mat_key: str, anim_qci: str) -> str:
    txt = tpl_3p
    assert '$modelname "survivors/survivor_manager.mdl"' in txt
    txt = txt.replace('$modelname "survivors/survivor_manager.mdl"', f'$modelname "{mdl_rel}"', 1)

    old_cd = f'$cdmaterials "{cfg.OLD_MAT_3P}/"'
    assert old_cd in txt, f"Expected {old_cd} in 3P QC template!"
    txt = txt.replace(old_cd, f'$cdmaterials "{cfg.new_mat_3p(mat_key)}/"', 1)

    assert '$include "../qc/animation_louis.qci"' in txt
    txt = txt.replace('$include "../qc/animation_louis.qci"', f'$include "../qc/{anim_qci}"', 1)

    if mat_key != "louis":
        assert "luotianyi_starry_louis" not in txt.lower()
    return txt


def make_1p_qc_text(tpl_1p: str, arms_mdl_rel: str, mat_key: str) -> str:
    txt = tpl_1p
    assert '$modelname "weapons/arms/v_arms_louis.mdl"' in txt
    txt = txt.replace('$modelname "weapons/arms/v_arms_louis.mdl"', f'$modelname "{arms_mdl_rel}"', 1)

    old_cd = f'$cdmaterials "{cfg.OLD_MAT_1P}/"'
    assert old_cd in txt, f"Expected {old_cd} in 1P QC template!"
    txt = txt.replace(old_cd, f'$cdmaterials "{cfg.new_mat_1p(mat_key)}/"', 1)

    if mat_key != "louis":
        assert "luotianyi_starry_louis" not in txt.lower()
    return txt


def assert_qc_gates(qc_path: Path, is_3p: bool, mat_key: str) -> None:
    txt = qc_path.read_text(encoding="utf-8")
    low = txt.lower()
    if mat_key != "louis":
        assert "luotianyi_starry_louis" not in low, f"luotianyi_starry_louis leaked in {qc_path.name}"
    cd_lines = [l.strip() for l in txt.splitlines() if l.strip().lower().startswith("$cdmaterials")]
    exp_cd = cfg.new_mat_3p(mat_key) if is_3p else cfg.new_mat_1p(mat_key)
    assert cd_lines == [f'$cdmaterials "{exp_cd}/"'], f"Unexpected $cdmaterials in {qc_path.name}: {cd_lines}"
    for m in re.finditer(r'\$include\s+"([^"]+)"', txt, re.I):
        inc_p = (qc_path.parent / m.group(1)).resolve()
        assert inc_p.is_file(), f"Missing $include target in {qc_path.name}: {m.group(1)} -> {inc_p}"
    if is_3p:
        body_cnt = sum(1 for l in txt.splitlines() if l.strip().lower().startswith("$body "))
        assert body_cnt == 5, f"Expected 5 $body (+1 $model face = 6 BodyParts) in {qc_path.name}, got {body_cnt}"
        assert '$model "face" "../shared/bp_face.smd"' in txt
        assert 'mouth 0 "mouth" "ValveBiped.Bip01_Head1" 0 1 0' in txt
        assert 'flexfile "../shared/bp_face.vta"' in txt
        assert len(re.findall(r"^\s*flexcontroller ", txt, re.M)) == cfg.EXPECTED_3P_FLEX_CONTROLLERS
        assert '$proceduralbones "../shared/luotianyi_correctives.vrd"' in txt
    else:
        assert '$model "arms" "../shared/luotianyi_arms.smd"' in txt
        assert '$sequence "idle" "../shared/luotianyi_arms_idle.smd"' in txt
        assert "$keyvalues" not in low and "particles" not in low
        for jb in cfg.EXPECTED_1P_JIGGLE_BONES:
            assert f'$jigglebone "{jb}"' in txt, f"Missing 1P jigglebone {jb} in {qc_path.name}"


def generate_all_qcs() -> dict:
    print("=== [S4] Generating 36 QCs from verified Luotianyi v1.0.5 Louis templates ===")
    tpl_3p = (cfg.LOUIS_ROOT / "source" / "qc" / "survivor_manager.qc").read_text(encoding="utf-8").replace("\r\n", "\n")
    tpl_1p = (cfg.LOUIS_ROOT / "source" / "qc" / "v_arms_louis.qc").read_text(encoding="utf-8").replace("\r\n", "\n")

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

    print(f"  Generated & gated QCs: split={counts['split']}, bundle={counts['bundle']} (total={sum(counts.values())})")
    return counts


def compile_qc_nekomdl(qc_path: Path, outdir: Path, log_path: Path) -> None:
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
    for ext in ("*.dx80.vtx", "*.sw.vtx"):
        for f in outdir.rglob(ext):
            f.unlink()


def assert_luotianyi_3p_jiggle_flags(jflags: dict[str, dict], tag: str) -> None:
    assert len(jflags) == cfg.EXPECTED_3P_JIGGLE_COUNT, (tag, len(jflags))
    for bn, v in jflags.items():
        assert v["flags"] == cfg.EXPECTED_3P_JIGGLE_FLAGS, (tag, bn, v)


def assert_luotianyi_1p_jiggle_flags(jflags: dict[str, dict], tag: str) -> None:
    assert set(jflags.keys()) == set(cfg.EXPECTED_1P_JIGGLE_BONES), (tag, jflags)
    for bn, v in jflags.items():
        assert v["flags"] == cfg.EXPECTED_1P_JIGGLE_FLAGS, (tag, bn, v)


def quick_verify_compiled_role(stage: Path, spec: cfg.SurvivorSpec, is_light: bool = False) -> None:
    if is_light:
        l_mdl_rel, _ = cfg.LIGHT_MODELS[spec.key]
        base = stage / "models" / l_mdl_rel[:-4]
        mdl_b = base.with_suffix(".mdl").read_bytes()
        vvd_b = base.with_suffix(".vvd").read_bytes()
        info = cfg.inspect_mdl_bytes(mdl_b)
        vvd = cfg.verify_vvd_bytes(vvd_b, info["checksum"])
        procs = dict(Counter(p for _, _, p in info["bones"]))
        jflags = inspect_compiled_jiggle_flags(mdl_b)
        locks = read_mdl_ikautoplaylocks(mdl_b)
        assert len(info["bones"]) == cfg.EXPECTED_LIGHT_BONES
        assert procs == cfg.EXPECTED_3P_PROC_TYPES, (spec.key, procs)
        assert_luotianyi_3p_jiggle_flags(jflags, f"{spec.key}_light")
        assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS, (spec.key, "light", locks)
        assert len(info["sequences"]) == cfg.EXPECTED_LIGHT_SEQS, (spec.key, len(info["sequences"]))
        assert vvd["vertices"] == cfg.EXPECTED_3P_VVD_VERTS
        assert vvd["coincident_vertices_with_different_weights"] == 0
        return

    # 3P 快检
    base3 = stage / "models" / spec.mdl_rel[:-4]
    mdl3_b = base3.with_suffix(".mdl").read_bytes()
    vvd3_b = base3.with_suffix(".vvd").read_bytes()
    info3 = cfg.inspect_mdl_bytes(mdl3_b)
    vvd3 = cfg.verify_vvd_bytes(vvd3_b, info3["checksum"])
    assert len(info3["bones"]) == cfg.EXPECTED_3P_BONES
    procs = dict(Counter(p for _, _, p in info3["bones"]))
    assert procs == cfg.EXPECTED_3P_PROC_TYPES, (spec.key, procs)
    jflags = inspect_compiled_jiggle_flags(mdl3_b)
    assert_luotianyi_3p_jiggle_flags(jflags, spec.key)
    locks = read_mdl_ikautoplaylocks(mdl3_b)
    assert locks == cfg.EXPECTED_IKAUTOPLAYLOCKS, (spec.key, locks)
    assert vvd3["vertices"] == cfg.EXPECTED_3P_VVD_VERTS, (spec.key, vvd3["vertices"])
    assert vvd3["coincident_vertices_with_different_weights"] == 0
    eye_norm = tuple(round(float(x), 2) + 0.0 for x in info3["eye_position"])
    assert eye_norm == cfg.EXPECTED_3P_EYE_POS, (spec.key, eye_norm)
    seq_names = [n for n, _, _ in info3["sequences"]]
    exp_tot = cfg.expected_total_seqs(spec)
    assert len(seq_names) == exp_tot, (spec.key, len(seq_names), exp_tot)
    assert seq_names[0].lower() == spec.root_seq.lower(), (spec.key, seq_names[0], spec.root_seq)
    rag_idx = next(i for i, n in enumerate(seq_names) if n.lower() == "ragdoll")
    assert rag_idx == spec.expected_ragdoll_idx, (spec.key, rag_idx, spec.expected_ragdoll_idx)
    assert seq_names[-2:] == ["reference", "proportions"], (spec.key, seq_names[-2:])
    inc_low = [x.lower().replace("\\", "/") for x in info3["includes"]]
    assert inc_low[0] == "models/survivors/anim_teenangst.mdl" and inc_low[1] == "models/survivors/gestures_teenangst.mdl"

    # 1P 快检（63 骨 = 59 原生官骨 + 4 根 0x0031 左右手腕双条垂丝带物理骨）
    base1 = stage / "models" / spec.arms_mdl_rel[:-4]
    mdl1_b = base1.with_suffix(".mdl").read_bytes()
    vvd1_b = base1.with_suffix(".vvd").read_bytes()
    info1 = cfg.inspect_mdl_bytes(mdl1_b)
    vvd1 = cfg.verify_vvd_bytes(vvd1_b, info1["checksum"])
    assert len(info1["bones"]) == cfg.EXPECTED_1P_BONES
    procs1 = dict(Counter(p for _, _, p in info1["bones"]))
    assert procs1 == cfg.EXPECTED_1P_PROC_TYPES, (spec.key, procs1)
    jflags1 = inspect_compiled_jiggle_flags(mdl1_b)
    assert_luotianyi_1p_jiggle_flags(jflags1, f"{spec.key}_1p")
    assert len(info1["sequences"]) == 1 and info1["sequences"][0][2] == 0, (spec.key, info1["sequences"])
    assert vvd1["vertices"] == cfg.EXPECTED_1P_VVD_VERTS
    assert vvd1["coincident_vertices_with_different_weights"] == 0


def prepare_vgui_master_images() -> tuple[Image.Image, Image.Image, Image.Image, bytes]:
    raw_dir = cfg.LOUIS_ROOT / "qa" / "vgui_raw"
    out_dir = cfg.QA_DIR / "vgui_rendered"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 512x512 极昼冰蓝 -> 星蝶深靛蓝径向光晕 HUD 头像
    fg_hud = Image.open(raw_dir / "s_panel_manager_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    bg_hud = p6mod.make_starry_radial_gradient(512, 512, (236, 246, 255), (104, 134, 198), (26, 36, 78), seed=712)
    im_hud = Image.alpha_composite(bg_hud, fg_hud).convert("RGBA")

    # 2) 512x512 夜蝶回响圆舞曲璀璨星空半身大厅肖像
    fg_lob = Image.open(raw_dir / "select_louis_fg.png").convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
    bg_lob = p6mod.make_starry_radial_gradient(512, 512, (240, 248, 255), (92, 122, 188), (20, 28, 64), seed=2026)
    im_lob = Image.alpha_composite(bg_lob, fg_lob).convert("RGBA")

    # 3) 512x256 透明通道倒地立绘（经 12 轮 RGB 扩边消黑圈）
    im_inc_raw = Image.open(raw_dir / "s_panel_manager_incap.png").convert("RGBA").resize((512, 256), Image.Resampling.LANCZOS)
    assert im_inc_raw.getchannel("A").getextrema()[0] < 10, "Incap VGUI must preserve transparent alpha!"
    im_inc = bmat.bleed_transparent_rgb(im_inc_raw, iters=12)

    im_hud.save(out_dir / "HUD头像_512.png")
    im_lob.save(out_dir / "大厅头像_512.png")
    im_inc_raw.save(out_dir / "倒地立绘_512x256.png")

    # 4) 256x256 Baseline RGB JPEG addonimage.jpg
    addon_img = im_lob.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    addon_jpg_path = out_dir / "addonimage.jpg"
    addon_img.save(addon_jpg_path, format="JPEG", quality=93, progressive=False, optimize=False, subsampling=0)
    p6mod.check_baseline_jpeg(addon_jpg_path)
    jpg_bytes = addon_jpg_path.read_bytes()
    print(f"  Prepared 512-spec v1.0.5 VGUI PNGs + 256x256 Baseline addonimage.jpg ({len(jpg_bytes):,} bytes) -> {out_dir}")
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
            (spec.vgui_panel, im_hud, cfg.VGUI_SIZES["panel"], False),
            (spec.vgui_select, im_lob, cfg.VGUI_SIZES["select"], False),
            (spec.vgui_incap, im_inc, cfg.VGUI_SIZES["incap"], True),
        ):
            vtf_p = vgui_dir / f"{tex_name}.vtf"
            sz = bmat.write_vtf_72_rgba8888(im, vtf_p, clamp=True, keep_alpha=has_alpha)
            assert sz == exp_sz
            raw_vtf = vtf_p.read_bytes()
            ver_maj, ver_min, _, w, h, flags = struct.unpack_from("<IIIHHI", raw_vtf, 4)
            assert (ver_maj, ver_min) == (7, 2) and (w, h) == exp_sz
            assert (flags & 0x000C) == 0x000C
            if has_alpha:
                assert (flags & 0x2000) == 0x2000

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
    new3 = cfg.new_mat_3p(mat_key)
    new1 = cfg.new_mat_1p(mat_key)
    for old_rel, new_rel in ((cfg.OLD_MAT_3P, new3), (cfg.OLD_MAT_1P, new1)):
        src_d = cfg.MAT_MASTER_DIR / old_rel
        dst_d = stage / "materials" / new_rel
        if dst_d.exists():
            shutil.rmtree(dst_d)
        dst_d.mkdir(parents=True, exist_ok=True)
        for p in sorted(src_d.iterdir()):
            if not p.is_file():
                continue
            dst_p = dst_d / p.name.lower()
            if p.suffix.lower() == ".vtf":
                shutil.copy2(p, dst_p)
            elif p.suffix.lower() == ".vmt":
                txt = p.read_text(encoding="utf-8")
                txt = txt.replace(cfg.OLD_MAT_3P, new3).replace(cfg.OLD_MAT_1P, new1)
                if mat_key != "louis":
                    assert "luotianyi_starry_louis" not in txt.lower(), f"Residual luotianyi_starry_louis in {dst_p}!"
                assert '"pbr"' not in txt.lower() and '"nekotoon"' not in txt.lower(), f"Forbidden shader in {dst_p}!"
                dst_p.write_text(txt, encoding="utf-8")


def write_addon_metadata(stage: Path, role_key: str | None, addonimage_bytes: bytes) -> None:
    """参考砂糖（彩虹砂糖Miku）极简清晰的 addonTitle / addonDescription 规范（UTF-8 无 BOM）。"""
    title = cfg.addon_title_for(role_key)
    desc = cfg.addon_desc_for(role_key)
    content = (
        '"AddonInfo"\n'
        "{\n"
        f' "addonTitle" "{title}"\n'
        f' "addonVersion" "{cfg.RELEASE_VERSION}"\n'
        f' "addonDescription" "{desc}"\n'
        ' "addonContent_Survivor" "1"\n'
        "}\n"
    )
    ai_bytes = content.encode("utf-8")
    assert not ai_bytes.startswith(b"\xef\xbb\xbf")
    (stage / "addoninfo.txt").write_bytes(ai_bytes)
    (stage / "addonimage.jpg").write_bytes(addonimage_bytes)


def pack_vpk_via_ascii(stage_dir: Path, ascii_name: str, final_dest: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="_vpk_ascii_", dir=cfg.BUILD_DIR) as tmp:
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
    print(f"  Packed VPK: {final_dest.name} ({final_dest.stat().st_size / 1048576:.2f} MB)")


def full_build() -> None:
    generate_all_qcs()
    im_hud, im_lob, im_inc, addonimage_bytes = prepare_vgui_master_images()

    log_dir = cfg.QA_DIR / "compile_logs"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    compile_count = 0

    # 阶段 A：8 个独立分包（先编 Louis 首检门禁，通过后再批量跑完其余 7 个角色）
    ordered_specs = [s for s in cfg.SURVIVORS if s.key == "louis"] + [s for s in cfg.SURVIVORS if s.key != "louis"]
    print("\n=== [S5-S8 Split] Building 8 zero-overlap single-survivor VPKs (Louis pilot first) ===")
    if cfg.SPLIT_WORK_DIR.exists():
        shutil.rmtree(cfg.SPLIT_WORK_DIR)
    for idx, spec in enumerate(ordered_specs):
        stage = cfg.SPLIT_WORK_DIR / spec.key / "game"
        stage.mkdir(parents=True, exist_ok=True)
        cn = cfg.SURVIVOR_CN_NAMES[spec.key]
        print(f"  [{idx + 1}/8] Compiling & staging split [{spec.key} / {cn}] ...")
        compile_qc_nekomdl(cfg.QC_SPLIT_DIR / f"survivor_{spec.key}.qc", stage, log_dir / f"split_3p_{spec.key}.log")
        compile_qc_nekomdl(cfg.QC_SPLIT_DIR / f"v_arms_{spec.key}.qc", stage, log_dir / f"split_1p_{spec.key}.log")
        compile_count += 2
        quick_verify_compiled_role(stage, spec, is_light=False)
        if spec.key in cfg.LIGHT_MODELS:
            compile_qc_nekomdl(
                cfg.QC_SPLIT_DIR / f"survivor_{spec.key}_light.qc", stage, log_dir / f"split_light_{spec.key}.log"
            )
            compile_count += 1
            quick_verify_compiled_role(stage, spec, is_light=True)

        stage_redirected_materials(stage, spec.key)
        stage_vgui_for_specs(stage, (spec,), im_hud, im_lob, im_inc)
        write_addon_metadata(stage, role_key=spec.key, addonimage_bytes=addonimage_bytes)
        pack_vpk_via_ascii(stage, f"lty_split_{spec.key}", cfg.DELIVERY_SPLIT_DIR / cfg.split_vpk_name(spec.key))
        if idx == 0:
            print("  >>> Louis pilot gate PASSED (3P 128B + 1P 63B 4x0x0031 + ikautoplaylock 0 1)! Proceeding with remaining 7 survivors...")

    # 阶段 B：1 个全 8 人整合包（共享 luotianyi_starry_all 材质，0 冗余贴图）
    print("\n=== [S5-S8 Bundle] Building all-8-in-1 shared-material VPK ===")
    if cfg.BUNDLE_WORK_DIR.exists():
        shutil.rmtree(cfg.BUNDLE_WORK_DIR)
    b_stage = cfg.BUNDLE_WORK_DIR / "game"
    b_stage.mkdir(parents=True, exist_ok=True)
    for spec in cfg.SURVIVORS:
        compile_qc_nekomdl(cfg.QC_BUNDLE_DIR / f"survivor_{spec.key}.qc", b_stage, log_dir / f"bundle_3p_{spec.key}.log")
        compile_qc_nekomdl(cfg.QC_BUNDLE_DIR / f"v_arms_{spec.key}.qc", b_stage, log_dir / f"bundle_1p_{spec.key}.log")
        compile_count += 2
        quick_verify_compiled_role(b_stage, spec, is_light=False)
        if spec.key in cfg.LIGHT_MODELS:
            compile_qc_nekomdl(
                cfg.QC_BUNDLE_DIR / f"survivor_{spec.key}_light.qc", b_stage, log_dir / f"bundle_light_{spec.key}.log"
            )
            compile_count += 1
            quick_verify_compiled_role(b_stage, spec, is_light=True)

    stage_redirected_materials(b_stage, "all")
    stage_vgui_for_specs(b_stage, cfg.SURVIVORS, im_hud, im_lob, im_inc)
    write_addon_metadata(b_stage, role_key=None, addonimage_bytes=addonimage_bytes)
    pack_vpk_via_ascii(b_stage, "lty_bundle_all8", cfg.DELIVERY_BUNDLE_DIR / cfg.BUNDLE_VPK_NAME)

    assert compile_count == 36, f"Expected 36 NekoMDL compilations, got {compile_count}"
    (cfg.QA_DIR / "compile_summary.json").write_text(
        json.dumps({"total_nekomdl_compiles": compile_count, "all_rc_zero": True}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== [S4-S8] ALL {compile_count} NEKOMDL COMPILES & 9 VPK PACKAGES BUILT SUCCESSFULLY ===")


if __name__ == "__main__":
    full_build()
