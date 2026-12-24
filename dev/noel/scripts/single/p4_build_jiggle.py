# -*- coding: utf-8 -*-
"""
P4 三级编译 ③：NoelLapislazuli 48 根物理骨 Source 1 局部 +Z 无损对齐 + 60/20 FPS 仿真 + game_remake & _light 编译验证
（接入公共库 dev/shared/lib/jiggle_z_align_kit.py + mesh_smd_kit.py）：
- 8 根大衣下摆 (noel_coat_h0..h7)
- 5 根大狐狸尾巴串联 (noel_tail_1..5)
- 2 根猫耳 (noel_ear_l/r)
- 33 根重采样长发/高马尾/鬓角/呆毛 (noel_hair_*)
全员局部 +Z 对齐 min(Z·dir) > 0.999999、锁长 flags == 0x0031、禁用 pitch_constraint、
60/20 FPS 仿真零炸骨、编译前后静姿 VVD 漂移 < 5e-4"。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_3p as b3p
import p2_compile_base as cbase

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import jiggle_z_align_kit as jzk  # noqa: E402
import mesh_smd_kit as msk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402

BP_FILES = [f"bp_{bp_name}.smd" for bp_name in cfg.BODYPARTS_3P]


def build_primary_child_map() -> dict[str, str]:
    """物理骨主链父 -> 子映射（其余叶骨严格按自身加权顶点几何质心方向对齐 +Z）。"""
    ch: dict[str, str] = {}
    for k in range(1, 5):
        ch[f"noel_tail_{k}"] = f"noel_tail_{k + 1}"
    for cname, n_segs, _ in cfg.HAIR_CHAIN_SPEC:
        for k in range(1, n_segs):
            ch[f"noel_{cname.lower()}_{k}"] = f"noel_{cname.lower()}_{k + 1}"
    return ch


PRIMARY_CHILD = build_primary_child_map()


def get_noel_jiggle_spec(bn: str, d_child: float, d_cent: float) -> tuple[float, float, float, float, float]:
    """NoelLapislazuli 专属 48 根物理骨参数规格：(length, tip_mass, stiffness, damping, angle_constraint_deg)。"""
    eff_leaf = max(3.0, min(12.0, d_cent * 1.35)) if d_cent > 0.1 else 5.0

    # 1) 大衣下摆 (8 骨)：长摆臂低通滤波（前侧略高刚防水平蹲垂穿腿，后侧柔顺舒展）
    if bn.startswith("noel_coat_h"):
        idx = int(bn.replace("noel_coat_h", ""))
        L = round(max(10.5, min(13.0, d_cent * 1.6 if d_cent > 0.5 else 12.0)), 2)
        if idx in (0, 7):  # 正前双链
            return (L, 12.0, 52.0, 8.0, 14.0)
        if idx in (1, 6):  # 前侧双链
            return (L, 14.0, 50.0, 7.8, 15.0)
        return (L, 18.0, 46.0, 7.4, 17.0)  # 侧后/正后 4 链

    # 2) 大狐狸尾巴 (5 节串联)：高蓬松沉稳摇曳，尾根高刚防下蹲穿地、尾尖自然舒展
    if bn.startswith("noel_tail_"):
        seg = int(bn.split("_")[-1])
        L_raw = d_child if seg < 5 else max(6.5, eff_leaf)
        L = round(max(4.5, min(8.0, L_raw * 1.05)), 2)
        table = {
            1: (L, 20.0, 58.0, 7.5, 14.0),
            2: (L, 18.0, 52.0, 7.0, 17.0),
            3: (L, 16.0, 45.0, 6.5, 20.0),
            4: (L, 14.0, 39.0, 6.0, 23.0),
            5: (L, 12.0, 34.0, 5.5, 26.0),
        }
        return table[seg]

    # 3) 猫耳 (2 骨)：短骨高阻尼微颤防共振
    if bn.startswith("noel_ear_"):
        L = round(max(3.0, min(4.2, eff_leaf)), 2)
        return (L, 1.0, 60.0, 8.5, 12.0)

    # 4) 头发 (33 骨)：按所属分组定制
    if bn.startswith("noel_hair_"):
        parts = bn.split("_")  # noel, hair, 06, 1
        cid = int(parts[2])
        seg = int(parts[3])
        # 呆毛 Hair_21 (2 骨)：轻质高回弹
        if cid == 21:
            L = round(max(2.8, min(4.0, (d_child if seg == 1 else eff_leaf) * 1.1)), 2)
            return (L, 0.5, 55.0, 6.5, 18.0) if seg == 1 else (L, 0.5, 48.0, 6.0, 24.0)
        # 胸前长鬓角 Hair_12..13 (2×2)：偏高刚度小限角防贴胸穿白袍
        if cid in (12, 13):
            L = round(max(5.5, min(8.5, (d_child if seg == 1 else eff_leaf) * 1.05)), 2)
            return (L, 12.0, 58.0, 8.2, 12.0) if seg == 1 else (L, 8.0, 48.0, 7.2, 16.0)
        # 披肩长发 Hair_06..11 (6×3) & 高马尾 Hair_18..20 (3×3)：中沉稳垂坠
        L = round(max(5.2, min(7.5, (d_child if seg < 3 else max(5.2, eff_leaf)) * 1.05)), 2)
        table = {
            1: (L, 24.0, 46.0, 6.8, 18.0),
            2: (L, 18.0, 36.0, 5.8, 26.0),
            3: (L, 14.0, 28.0, 5.0, 34.0),
        }
        return table[seg]

    raise KeyError(f"Unhandled jiggle bone: {bn}")


def main() -> None:
    n_jig = len(cfg.ALL_JIGGLE_BONES)
    print(f"=== [P4 Build Jiggle] {n_jig} Lock-Length Physics Bones (0x0031) + _light ===")
    bak_dir = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    sync_files = ["ref.smd", "proportions.smd", "DefineBones.qci"] + BP_FILES
    action = jzk.sync_pre_p4_backup(cfg.SHARED_DIR, bak_dir, sync_files)
    print(f"  [{action.title()}] pre_p4_jiggle -> {bak_dir}")

    nodes_list, world = tuner.load_proportions_world(cfg.SHARED_DIR / "proportions.smd")
    id2nm = {bid: nm for bid, nm, _ in nodes_list}
    _, dist_map, v_pts, v_wts = jzk.collect_bone_vertex_centroids(cfg.SHARED_DIR, BP_FILES, id2nm, world)
    jiggle_set = set(cfg.ALL_JIGGLE_BONES)

    new_world = {k: v.copy() for k, v in world.items()}
    min_align_dot = 1.0
    for _, nm, _ in nodes_list:
        if nm not in jiggle_set:
            continue
        p_cur = world[nm][:3, 3]
        R_old = world[nm][:3, :3]
        ch_nm = PRIMARY_CHILD.get(nm)
        if ch_nm is not None:
            ch_pos = world[ch_nm][:3, 3]
            R_new, _ = jzk.compute_jiggle_z_aligned_rot(R_old, p_cur, child_origin=ch_pos)
            tgt_dir = ch_pos - p_cur
            dot_z = float(np.dot(R_new[:, 2], tgt_dir / max(1e-12, float(np.linalg.norm(tgt_dir)))))
        elif nm in v_pts and len(v_pts[nm]) > 0:
            pts_arr = np.array(v_pts[nm], dtype=np.float64)
            wts_arr = np.array(v_wts[nm], dtype=np.float64)
            R_new, _ = jzk.compute_jiggle_z_aligned_rot(R_old, p_cur, weighted_vert_positions=pts_arr, vert_weights=wts_arr)
            c_dir = (pts_arr * wts_arr[:, None]).sum(axis=0) / max(1e-12, float(wts_arr.sum())) - p_cur
            dot_z = float(np.dot(R_new[:, 2], c_dir / max(1e-12, float(np.linalg.norm(c_dir)))))
        else:
            R_new = R_old.copy()
            dot_z = 1.0
        min_align_dot = min(min_align_dot, dot_z)
        assert dot_z > 0.999999, f"+Z align failed for {nm}: dot={dot_z}"
        new_world[nm] = msk.make_transform(R_new, p_cur)

    new_loc: dict[int, tuple[np.ndarray, tuple[float, float, float]]] = {}
    for bid, nm, par in nodes_list:
        M = new_world[nm] if par < 0 else (np.linalg.inv(new_world[id2nm[par]]) @ new_world[nm])
        new_loc[bid] = (M[:3, 3], msk.mat_to_euler(M[:3, :3]))

    jzk.rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "proportions.smd", new_loc)
    jzk.rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "ref.smd", {bid: v for bid, v in new_loc.items() if bid >= 68})
    for fn in BP_FILES:
        jzk.rewrite_smd_skeleton_hp(cfg.SHARED_DIR / fn, new_loc)
    msk.write_definebones_qci(cfg.SHARED_DIR / "DefineBones.qci", nodes_list, new_world, header_comment="// NoelLapislazuli 126-bone hierarchy (+Z jiggle aligned)")
    print(f"  [+Z Align] ALL {n_jig} jiggle bones aligned: min(Z·dir) = {min_align_dot:.7f} (> 0.999999 PASS)")

    specs = {}
    tuple_specs = {}
    for bn in cfg.ALL_JIGGLE_BONES:
        ch_nm = PRIMARY_CHILD.get(bn)
        d_ch = float(np.linalg.norm(new_world[ch_nm][:3, 3] - new_world[bn][:3, 3])) if ch_nm else 0.0
        d_ct = float(dist_map.get(bn, 0.0))
        L, tm, k, c, ang = get_noel_jiggle_spec(bn, d_ch, d_ct)
        specs[bn] = {"length": L, "tip_mass": tm, "stiffness": k, "damping": c, "angle_deg": ang}
        tuple_specs[bn] = (L, tm, k, c, ang)

    qci_txt = jzk.build_jigglebone_qci_text(
        cfg.ALL_JIGGLE_BONES,
        tuple_specs,
        header=[f"// NoelLapislazuli {n_jig} lock-length CJiggleBones (flags == 0x0031, no pitch_constraint)"],
        along_stiffness=0.0,
    )
    (cfg.SHARED_DIR / "jigglebone.qci").write_text(qci_txt, encoding="utf-8")

    jzk.verify_jiggle_single_bone_stability(specs, fps_list=(60.0, 20.0))
    print(f"  [60/20 FPS Sim] ALL {n_jig} bones finite & bounded, 0 exploded.")

    eye_z = json.loads((cfg.QA_DIR / "p1_3p_report.json").read_text(encoding="utf-8"))["eye_z_in"]
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_teenangst_remake.qc", stage="remake", eye_z=eye_z, is_light=False)
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_teenangst_light.qc", stage="remake", eye_z=eye_z, is_light=True)

    if (cfg.GAME_REMAKE_DIR / "materials").exists():
        shutil.rmtree(cfg.GAME_REMAKE_DIR / "materials")
    shutil.copytree(cfg.GAME_BASE_DIR / "materials", cfg.GAME_REMAKE_DIR / "materials")

    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_remake.qc", cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p4_compile_remake.log")
    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_light.qc", cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p4_compile_light.log")

    rep_3p = cbase.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=True, is_light=False)
    rep_lt = cbase.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=False, is_light=True)

    mdl_b = (cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    jflags = jzk.inspect_compiled_jiggle_flags(mdl_b)
    assert len(jflags) == n_jig, f"Expected {n_jig} jiggle flags, got {len(jflags)}"
    bad_flags = {k: hex(v) for k, v in jflags.items() if v != 0x0031}
    assert not bad_flags, f"Non-0x0031 jiggle flags: {bad_flags}"
    print(f"  [Jiggle Flags] ALL {n_jig}/{n_jig} == 0x0031 PASS!")

    max_drift = jzk.measure_static_vvd_drift(
        (cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes(),
        (cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes(),
        max_tol_in=5e-4,
    )
    print(f'  [VVD Drift] max={max_drift:.6e}" (< 5e-4" PASS)')

    out_rep = {
        "min_z_align_dot": min_align_dot,
        "jiggle_count": len(jflags),
        "all_flags_0x0031": True,
        "max_vvd_drift_in": max_drift,
        "specs": specs,
        "remake_3p": rep_3p,
        "remake_light": rep_lt,
    }
    (cfg.QA_DIR / "p4_jiggle_verify.json").write_text(json.dumps(out_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "remake_3p_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_REMAKE_DIR / "models", snap / "models")
    print("=== [P4 Build Jiggle] DONE ===")


if __name__ == "__main__":
    main()
