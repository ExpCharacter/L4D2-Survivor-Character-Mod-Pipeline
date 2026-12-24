# -*- coding: utf-8 -*-
"""
P0：工具链校验、只读源资产哈希锁定、Blender 5.x 无损解包与全面资产体检。

执行职责：
1. 校验 Python/NumPy/PIL、NekoMDL 2.3.0、Blender 5.x、官方 VPK.exe 与 dev/shared/ 只读基线；
2. 锁定只读源资产（Alf_Assembled.blend + Combat/*.json + 关键贴图）SHA-256 基线至 references/source_sha256.json；
3. 只读复制材质 JSON 与 Extracted 原始贴图到 references/orig_mat_json/ 与 references/orig_tex/；
4. 调用 Blender 5.x 执行 p0_extract_blend_blender.py 输出 references/orig_src/alf_data.npz & alf_meta.json；
5. 运行全面 P0 资产体检（网格、权重骨清单、Shape Keys、原生姿态/Pelvis_Y/眼高/腿长/臂角、15 节猫尾骨坐标、
   .blend 打包贴图 vs Extracted PNG 像素与 MRA/法线通道均值比对），落盘 qa/p0_asset_audit.json。
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_toolchain() -> dict:
    checks = {
        "host_python": cfg.HOST_PYTHON.is_file(),
        "nekomdl_2_3_0": cfg.NEKOMDL_EXE.is_file(),
        "blender_exe": cfg.BLENDER_EXE.is_file(),
        "vpk_exe": cfg.VPK_EXE.is_file(),
        "sourceio_dir": cfg.SOURCEIO_PARENT.is_dir(),
        "official_zoey_68_ref": cfg.OFFICIAL_ZOEY_68_REF_SMD.is_file(),
        "lightwarp_anime": cfg.LIGHTWARP_ANIME_SRC.is_file(),
        "lightwarp_skin": cfg.LIGHTWARP_SKIN_SRC.is_file(),
        "src_blend": cfg.SRC_BLEND_FILE.is_file(),
        "src_mat_json_dir": cfg.SRC_MAT_JSON_DIR.is_dir(),
        "src_role_tex_dir": cfg.SRC_ROLE_TEX_DIR.is_dir(),
        "src_duct_tex": cfg.SRC_DUCT_TEX_FILE.is_file(),
        "src_fx_normal_400": cfg.SRC_FX_NORMAL_400_FILE.is_file(),
        "game_ref_tail": cfg.GAME_REF_TAIL_IMG.is_file(),
    }
    missing = [k for k, ok in checks.items() if not ok]
    assert not missing, f"P0 Toolchain/Source missing: {missing}"
    # 验证 nekomdl.exe 可执行（防 Low Mandatory Level 0xC0000142）
    r = subprocess.run([str(cfg.NEKOMDL_EXE)], capture_output=True, text=True, timeout=15)
    assert r.returncode != 0xC0000142 and (r.stdout or r.stderr), f"nekomdl execution anomaly rc={r.returncode}"
    return checks


def copy_readonly_references() -> dict:
    cfg.ORIG_SRC_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ORIG_TEX_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ORIG_TEX_BLEND_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ORIG_MAT_JSON_DIR.mkdir(parents=True, exist_ok=True)
    cfg.QA_DIR.mkdir(parents=True, exist_ok=True)

    sha_records: dict[str, str] = {}
    sha_records[str(cfg.SRC_BLEND_FILE)] = sha256_file(cfg.SRC_BLEND_FILE)

    # 复制 Combat/*.json
    copied_jsons = []
    for jf in sorted(cfg.SRC_MAT_JSON_DIR.glob("*.json")):
        dst = cfg.ORIG_MAT_JSON_DIR / jf.name
        shutil.copy2(jf, dst)
        sha_records[str(jf)] = sha256_file(jf)
        copied_jsons.append(jf.name)

    # 复制 Role/Textures/*.png + Ducta01 + FX_Normal_400_N + FX_Normal_703
    copied_tex = []
    src_tex_files = list(sorted(cfg.SRC_ROLE_TEX_DIR.glob("*.png"))) + [
        cfg.SRC_DUCT_TEX_FILE,
        cfg.SRC_FX_NORMAL_400_FILE,
        cfg.SRC_FX_NORMAL_703_FILE,
    ]
    for tf in src_tex_files:
        if tf.is_file():
            dst = cfg.ORIG_TEX_DIR / tf.name
            shutil.copy2(tf, dst)
            sha_records[str(tf)] = sha256_file(tf)
            copied_tex.append(tf.name)

    (cfg.REFERENCES_DIR / "source_sha256.json").write_text(
        json.dumps(sha_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "blend_sha256": sha_records[str(cfg.SRC_BLEND_FILE)],
        "copied_jsons": len(copied_jsons),
        "copied_extracted_textures": len(copied_tex),
    }


def run_blender_extract() -> tuple[Path, Path]:
    out_npz = cfg.ORIG_SRC_DIR / "alf_data.npz"
    out_json = cfg.ORIG_SRC_DIR / "alf_meta.json"
    extractor = cfg.SINGLE_SCRIPTS_DIR / "p0_extract_blend_blender.py"
    cmd = [
        str(cfg.BLENDER_EXE),
        "-b",
        "--factory-startup",
        "-P",
        str(extractor),
        "--",
        str(cfg.SRC_BLEND_FILE),
        str(out_npz),
        str(out_json),
        str(cfg.ORIG_TEX_BLEND_DIR),
    ]
    print("[P0] Running Blender 5.x read-only extractor...")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"Blender extraction failed with rc={res.returncode}")
    for line in res.stdout.splitlines():
        if "EXTRACTED OK" in line:
            print(" ", line)
    assert out_npz.is_file() and out_json.is_file(), "Missing extracted NPZ/JSON!"
    return out_npz, out_json


def audit_extracted_assets(npz_path: Path, json_path: Path) -> dict:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    data = np.load(npz_path)

    bones = meta["armature"]["bones"]
    bone_by_name = {b["name"]: b for b in bones}
    m2in = cfg.METERS_TO_INCHES * cfg.MODEL_SCALE_3P

    # 1. 统计各网格与材质、过滤 Special01_A 后的面数及有权重骨列表
    weighted_bone_counts: dict[str, int] = {}
    weighted_bone_maxw: dict[str, float] = {}
    weighted_bone_by_mesh: dict[str, dict[str, int]] = {}
    total_verts_raw = 0
    total_tris_raw = 0
    total_tris_kept = 0
    all_kept_pos = []
    face_special_bbox = None

    for mname, minfo in meta["meshes"].items():
        pos = data[f"mesh__{mname}__pos"]
        pi = data[f"mesh__{mname}__pi"]
        bw = data[f"mesh__{mname}__bw"]
        bi = data[f"mesh__{mname}__bi"]
        tmi = data[f"mesh__{mname}__tri_mat_idx"]
        mats = minfo["materials"]
        jlist = minfo["jlist"]
        total_verts_raw += minfo["verts"]
        total_tris_raw += minfo["tris"]

        kept_tri_mask = np.ones(len(tmi), dtype=bool)
        for mi, mat_name in enumerate(mats):
            if mat_name in cfg.DROP_SRC_MATERIALS:
                sp_mask = tmi == mi
                kept_tri_mask &= ~sp_mask
                sp_vi = np.unique(pi.reshape(-1, 3)[sp_mask].ravel())
                sp_p = pos[sp_vi]
                face_special_bbox = {
                    "verts": int(len(sp_vi)),
                    "tris": int(np.sum(sp_mask)),
                    "min_m": np.round(sp_p.min(axis=0), 4).tolist(),
                    "max_m": np.round(sp_p.max(axis=0), 4).tolist(),
                }
        total_tris_kept += int(np.sum(kept_tri_mask))
        kept_vi = np.unique(pi.reshape(-1, 3)[kept_tri_mask].ravel())
        all_kept_pos.append(pos[kept_vi])

        m_bc: dict[str, int] = {}
        for vi in kept_vi:
            for k in range(bw.shape[1]):
                w = float(bw[vi, k])
                if w > 1e-5:
                    bn = jlist[int(bi[vi, k])]
                    weighted_bone_counts[bn] = weighted_bone_counts.get(bn, 0) + 1
                    weighted_bone_maxw[bn] = max(weighted_bone_maxw.get(bn, 0.0), w)
                    m_bc[bn] = m_bc.get(bn, 0) + 1
        weighted_bone_by_mesh[mname] = dict(sorted(m_bc.items(), key=lambda kv: -kv[1]))

    all_p = np.vstack(all_kept_pos)
    z_min_m = float(all_p[:, 2].min())
    z_max_m = float(all_p[:, 2].max())
    z_shift_in = cfg.SHOES_TARGET_Z_MIN - z_min_m * m2in

    def bpos_in(name: str) -> list[float] | None:
        b = bone_by_name.get(name)
        if not b:
            return None
        p = np.array(b["head_w"], dtype=np.float64) * m2in
        p[2] += z_shift_in
        return [round(float(x), 4) for x in p]

    # 2. 关键解剖坐标实测（英寸，接地至 z_min=0.02" 后）
    key_bone_names = [
        "root", "pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head",
        "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l",
        "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
        "thigh_l", "calf_l", "foot_l", "ball_l",
        "thigh_r", "calf_r", "foot_r", "ball_r",
        "eyeBall_l", "eyeBall_r", "jaw",
    ]
    key_bones_in = {bn: bpos_in(bn) for bn in key_bone_names if bn in bone_by_name}

    # 计算原生臂角、有效腿长、Pelvis_Y、锁骨杠杆
    anatomy = {
        "height_in": round((z_max_m - z_min_m) * m2in, 4),
        "z_min_m_raw": round(z_min_m, 6),
        "z_max_m_raw": round(z_max_m, 6),
        "z_shift_in": round(z_shift_in, 4),
        "model_facing_check": {},
    }
    if "upperarm_l" in key_bones_in and "lowerarm_l" in key_bones_in:
        ua = np.array(key_bones_in["upperarm_l"])
        fa = np.array(key_bones_in["lowerarm_l"])
        v = fa - ua
        arm_drop_l = math.degrees(math.atan2(-v[2], abs(v[0])))
        anatomy["arm_drop_deg_l"] = round(arm_drop_l, 3)
        anatomy["left_side_x_sign"] = "+X" if ua[0] > 0 else "-X"
    if "clavicle_l" in key_bones_in and "upperarm_l" in key_bones_in:
        cl = np.array(key_bones_in["clavicle_l"])
        ua = np.array(key_bones_in["upperarm_l"])
        anatomy["clavicle_l_x_in"] = round(float(cl[0]), 4)
        anatomy["clavicle_lever_in"] = round(float(np.linalg.norm(ua - cl)), 4)
        anatomy["clavicle_dz_in"] = round(float(ua[2] - cl[2]), 4)
    if "thigh_l" in key_bones_in and "calf_l" in key_bones_in and "foot_l" in key_bones_in:
        th = np.array(key_bones_in["thigh_l"])
        ca = np.array(key_bones_in["calf_l"])
        ft = np.array(key_bones_in["foot_l"])
        anatomy["thigh_len_in"] = round(float(np.linalg.norm(ca - th)), 4)
        anatomy["calf_len_in"] = round(float(np.linalg.norm(ft - ca)), 4)
        anatomy["total_leg_len_in"] = round(anatomy["thigh_len_in"] + anatomy["calf_len_in"], 4)
        anatomy["foot_ankle_z_in"] = round(float(ft[2]), 4)
    if "eyeBall_l" in key_bones_in and "eyeBall_r" in key_bones_in:
        el = np.array(key_bones_in["eyeBall_l"])
        er = np.array(key_bones_in["eyeBall_r"])
        anatomy["eye_z_in"] = round(float(0.5 * (el[2] + er[2])), 4)
        anatomy["eye_y_in"] = round(float(0.5 * (el[1] + er[1])), 4)
    if "pelvis" in key_bones_in:
        anatomy["pelvis_y_in"] = key_bones_in["pelvis"][1]
        anatomy["pelvis_z_in"] = key_bones_in["pelvis"][2]

    # 3. 收集全部 dyn_* 骨骼及猫尾 15 节管骨坐标
    tail_bones = []
    dyn_bones_summary = {}
    for b in bones:
        bn = b["name"]
        if bn.startswith("dyn_pipeback_"):
            tail_bones.append({
                "name": bn,
                "parent": b["parent"],
                "head_m": [round(float(x), 5) for x in b["head_w"]],
                "head_in": bpos_in(bn),
                "weighted_verts": weighted_bone_counts.get(bn, 0),
            })
        if bn.startswith("dyn_"):
            prefix = "_".join(bn.split("_")[:2])
            dyn_bones_summary.setdefault(prefix, []).append({
                "name": bn,
                "parent": b["parent"],
                "head_m": [round(float(x), 4) for x in b["head_w"]],
                "verts": weighted_bone_counts.get(bn, 0),
            })

    # 4. 逐贴图统计（尺寸、通道、Alpha 直方图、MRA 通道均值、.blend 打包 vs Extracted PNG 比对）
    tex_audit = {}
    all_tex_names = sorted(
        set(p.name for p in cfg.ORIG_TEX_DIR.glob("*.png"))
        | set(p.name for p in cfg.ORIG_TEX_BLEND_DIR.glob("*.png"))
    )
    for tname in all_tex_names:
        p_ext = cfg.ORIG_TEX_DIR / tname
        p_bld = cfg.ORIG_TEX_BLEND_DIR / tname
        entry: dict = {"in_extracted": p_ext.is_file(), "in_blend": p_bld.is_file()}
        for tag, p in (("extracted", p_ext), ("blend", p_bld)):
            if not p.is_file():
                continue
            im = Image.open(p)
            arr = np.array(im.convert("RGBA"), dtype=np.uint8)
            a = arr[:, :, 3]
            entry[tag] = {
                "size": list(im.size),
                "mode": im.mode,
                "rgb_mean": [round(float(arr[:, :, c].mean()), 2) for c in range(3)],
                "rgb_min": [int(arr[:, :, c].min()) for c in range(3)],
                "rgb_max": [int(arr[:, :, c].max()) for c in range(3)],
                "alpha_zero_pct": round(float(np.mean(a == 0) * 100.0), 2),
                "alpha_semi_pct": round(float(np.mean((a > 0) & (a < 255)) * 100.0), 2),
                "alpha_full_pct": round(float(np.mean(a == 255) * 100.0), 2),
            }
        if p_ext.is_file() and p_bld.is_file():
            a1 = np.array(Image.open(p_ext).convert("RGBA"), dtype=np.int16)
            a2 = np.array(Image.open(p_bld).convert("RGBA"), dtype=np.int16)
            if a1.shape == a2.shape:
                diff_rgba = np.abs(a1 - a2)
                entry["diff_ext_vs_blend_mae"] = [round(float(diff_rgba[:, :, c].mean()), 3) for c in range(4)]
                # 检测是否 R<->B 互换
                a2_rb = a2[:, :, [2, 1, 0, 3]]
                entry["diff_ext_vs_blend_rb_swap_mae"] = [
                    round(float(np.abs(a1[:, :, c] - a2_rb[:, :, c]).mean()), 3) for c in range(4)
                ]
            else:
                entry["size_mismatch"] = [list(a1.shape[:2]), list(a2.shape[:2])]
        tex_audit[tname] = entry

    audit = {
        "total_bones_raw": len(bones),
        "weighted_bones_count": len(weighted_bone_counts),
        "total_verts_raw": total_verts_raw,
        "total_tris_raw": total_tris_raw,
        "total_tris_kept": total_tris_kept,
        "dropped_special01_a": face_special_bbox,
        "meshes_summary": {
            m: {
                "verts": info["verts"],
                "tris": info["tris"],
                "mat_tri_counts": info["mat_tri_counts"],
                "shape_key_count": len(info["shape_keys"]),
                "shape_keys": info["shape_keys"],
            }
            for m, info in meta["meshes"].items()
        },
        "anatomy_at_scale_1_00": anatomy,
        "key_bones_in": key_bones_in,
        "tail_bones_raw": tail_bones,
        "dyn_bones_by_prefix": dyn_bones_summary,
        "weighted_bones_sorted": [
            {"name": k, "parent": bone_by_name[k]["parent"], "verts": v, "max_w": round(weighted_bone_maxw[k], 4)}
            for k, v in sorted(weighted_bone_counts.items(), key=lambda kv: -kv[1])
        ],
        "textures_audit": tex_audit,
    }
    return audit


def main() -> None:
    print("=== [P0] Alf Asset Setup & Read-Only Baseline Verification ===")
    tc = verify_toolchain()
    print(f"  Toolchain checks: ALL {len(tc)} PASSED")

    ref_res = copy_readonly_references()
    print(
        f"  Read-only baseline locked: blend_sha256={ref_res['blend_sha256'][:16]}..., "
        f"jsons={ref_res['copied_jsons']}, extracted_tex={ref_res['copied_extracted_textures']}"
    )

    npz_path, json_path = run_blender_extract()
    audit = audit_extracted_assets(npz_path, json_path)

    audit_path = cfg.QA_DIR / "p0_asset_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # 关键汇总打印
    an = audit["anatomy_at_scale_1_00"]
    print(f"  Raw bones={audit['total_bones_raw']}, weighted={audit['weighted_bones_count']}")
    print(f"  Raw tris={audit['total_tris_raw']}, kept(drop Special01_A)={audit['total_tris_kept']}")
    print(f"  Anatomy @ 1.00x: height={an['height_in']}\", eye_z={an.get('eye_z_in')}\", "
          f"pelvis_y={an.get('pelvis_y_in')}\", arm_drop_l={an.get('arm_drop_deg_l')}°, "
          f"leg_len={an.get('total_leg_len_in')}\" (ankle_z={an.get('foot_ankle_z_in')}\"), "
          f"clav_x={an.get('clavicle_l_x_in')}\", clav_lever={an.get('clavicle_lever_in')}\", clav_dz={an.get('clavicle_dz_in')}\"")
    print(f"  Tail raw bones: {len(audit['tail_bones_raw'])}")
    print("  MRA Textures comparison (Extracted vs Blend):")
    for tname, info in audit["textures_audit"].items():
        if "_MRA" in tname or "_N." in tname or "Pupil01_A_E" in tname:
            em = info.get("extracted", {}).get("rgb_mean")
            bm = info.get("blend", {}).get("rgb_mean")
            d1 = info.get("diff_ext_vs_blend_mae")
            d2 = info.get("diff_ext_vs_blend_rb_swap_mae")
            print(f"    {tname}: ext_mean={em}, blend_mean={bm}, diff_mae={d1}, rb_swap_mae={d2}")
    print(f"  P0 audit written -> {audit_path}")


if __name__ == "__main__":
    main()
