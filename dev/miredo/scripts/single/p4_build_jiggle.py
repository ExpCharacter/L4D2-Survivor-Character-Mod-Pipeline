# -*- coding: utf-8 -*-
"""
P4 三级编译 ③：米蕾朵 48 根物理骨 Source 1 局部 +Z 无损对齐 + 60/20 FPS 仿真 + game_remake & _light 编译验证。

48 根锁长物理骨 (flags == 0x0031, 禁用 pitch_constraint):
- 8 护裙下摆 (miredo_skirt_h0..h7)
- 4 后腰大燕尾飘带 (miredo_backrib_{l,r}_1..2)
- 5 C 字长猫尾 (miredo_tail_1..5)
- 4 双猫耳 (miredo_ear_{l,r}_1..2)
- 6 双马尾 (miredo_twintail_{l,r}_1..3)
- 15 披肩后长发 (miredo_hairback_{c,l1,r1,l2,r2}_1..3)
- 2 鬓角 + 1 呆毛 + 2 帽飘带 + 1 小老鼠包 (6 骨)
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
import p2_compile_base as cbase

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import jiggle_z_align_kit as jzk  # noqa: E402
import mesh_smd_kit as msk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402

BP_FILES = [f"bp_{bp_name}.smd" for bp_name in cfg.BODYPARTS_3P]


def build_primary_child_map() -> dict[str, str]:
    ch: dict[str, str] = {}
    for s in ("l", "r"):
        ch[f"miredo_backrib_{s}_1"] = f"miredo_backrib_{s}_2"
        ch[f"miredo_ear_{s}_1"] = f"miredo_ear_{s}_2"
        ch[f"miredo_twintail_{s}_1"] = f"miredo_twintail_{s}_2"
        ch[f"miredo_twintail_{s}_2"] = f"miredo_twintail_{s}_3"
    for k in range(1, 5):
        ch[f"miredo_tail_{k}"] = f"miredo_tail_{k + 1}"
    for ck in cfg.HAIRBACK_CHAIN_KEYS:
        ch[f"miredo_hairback_{ck}_1"] = f"miredo_hairback_{ck}_2"
        ch[f"miredo_hairback_{ck}_2"] = f"miredo_hairback_{ck}_3"
    return ch


PRIMARY_CHILD = build_primary_child_map()


def get_miredo_jiggle_spec(bn: str, d_child: float, d_cent: float) -> tuple[float, float, float, float, float]:
    """(length, tip_mass, stiffness, damping, angle_constraint_deg)"""
    eff_leaf = max(2.8, min(10.5, d_cent * 1.35)) if d_cent > 0.1 else 4.5

    # 1) 护裙下游 (8 骨)：参考阿芙——前/前侧降重高刚防重力下拽穿蹲腿，侧后/正后柔顺波浪垂坠
    if bn.startswith("miredo_skirt_h"):
        idx = int(bn.replace("miredo_skirt_h", ""))
        L = round(max(6.2, min(8.8, d_cent * 1.40 if d_cent > 0.5 else 7.2)), 2)
        if idx in (0, 1):      # 正前双链
            return (L, 1.5, 84.0, 10.6, 12.0)
        if idx in (2, 3):      # 前侧双链
            return (L, 2.0, 78.0, 10.0, 13.0)
        return (L, 3.0, 52.0, 7.6, 18.0)  # 侧后/正后 4 链

    # 2) 后腰大燕尾长飘带 (2×2 = 4 骨)
    if bn.startswith("miredo_backrib_"):
        seg = int(bn.split("_")[-1])
        L = round(max(6.8, min(10.0, (d_child if seg == 1 else max(6.8, eff_leaf)) * 1.05)), 2)
        return (L, 4.0, 54.0, 7.6, 18.0) if seg == 1 else (L, 3.0, 38.0, 6.0, 28.0)

    # 3) 标志性 C 字长猫尾 (5 节串联)：参考阿芙猫尾高刚保 C 形曲线、末梢灵动
    if bn.startswith("miredo_tail_"):
        seg = int(bn.split("_")[-1])
        L = round(max(4.5, min(7.5, (d_child if seg < 5 else max(5.2, eff_leaf)) * 1.05)), 2)
        table = {
            1: (L, 2.5, 86.0, 10.2, 12.0),
            2: (L, 2.2, 72.0,  8.8, 16.0),
            3: (L, 2.0, 58.0,  7.6, 20.0),
            4: (L, 1.8, 48.0,  6.8, 24.0),
            5: (L, 1.5, 38.0,  5.8, 28.0),
        }
        return table[seg]

    # 4) 双猫耳 (2×2 = 4 骨)：耳根高刚防穿贝雷帽、耳尖微颤
    if bn.startswith("miredo_ear_"):
        seg = int(bn.split("_")[-1])
        L = round(max(2.6, min(4.2, (d_child if seg == 1 else eff_leaf) * 1.05)), 2)
        return (L, 0.8, 72.0, 9.6, 9.0) if seg == 1 else (L, 0.6, 60.0, 8.4, 15.0)

    # 5) 双马尾 (2×3 = 6 骨) & 披肩后发 (5×3 = 15 骨)：参考阿芙轻盈柔韧方案，根稳尖灵不死垂不撞背！
    if bn.startswith(("miredo_twintail_", "miredo_hairback_")):
        seg = int(bn.split("_")[-1])
        L = round(max(4.8, min(7.6, (d_child if seg < 3 else max(4.8, eff_leaf)) * 1.05)), 2)
        table = {
            1: (L, 3.5, 58.0, 7.6, 20.0),
            2: (L, 2.8, 42.0, 6.2, 28.0),
            3: (L, 2.0, 30.0, 5.0, 38.0),
        }
        return table[seg]

    # 6) 颊侧长鬓角 (2)
    if bn.startswith("miredo_sidehair_"):
        L = round(max(4.0, min(6.2, eff_leaf)), 2)
        return (L, 2.0, 68.0, 9.0, 14.0)

    # 7) 呆毛 (1)
    if bn == "miredo_ahoge":
        L = round(max(2.4, min(3.6, eff_leaf)), 2)
        return (L, 0.5, 58.0, 7.6, 18.0)

    # 8) 贝雷帽飘带 (2)
    if bn.startswith("miredo_hatrib_"):
        L = round(max(4.2, min(6.4, eff_leaf)), 2)
        return (L, 4.0, 52.0, 7.2, 20.0)

    # 9) 小老鼠斜挎包本体 (1)：短骨高刚微幅晃动防穿裙
    if bn == "miredo_bag":
        L = round(max(3.5, min(5.2, eff_leaf)), 2)
        return (L, 8.0, 64.0, 8.8, 10.0)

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
    msk.write_definebones_qci(cfg.SHARED_DIR / "DefineBones.qci", nodes_list, new_world, header_comment="// Miredo 128-bone hierarchy (+Z jiggle aligned)")
    print(f"  [+Z Align] ALL {n_jig} jiggle bones aligned: min(Z·dir) = {min_align_dot:.7f} (> 0.999999 PASS)")

    specs = {}
    tuple_specs = {}
    for bn in cfg.ALL_JIGGLE_BONES:
        ch_nm = PRIMARY_CHILD.get(bn)
        d_ch = float(np.linalg.norm(new_world[ch_nm][:3, 3] - new_world[bn][:3, 3])) if ch_nm else 0.0
        d_ct = float(dist_map.get(bn, 0.0))
        L, tm, k, c, ang = get_miredo_jiggle_spec(bn, d_ch, d_ct)
        specs[bn] = {"length": L, "tip_mass": tm, "stiffness": k, "damping": c, "angle_deg": ang}
        tuple_specs[bn] = (L, tm, k, c, ang)

    qci_txt = jzk.build_jigglebone_qci_text(
        cfg.ALL_JIGGLE_BONES,
        tuple_specs,
        header=[f"// Miredo {n_jig} lock-length CJiggleBones (flags == 0x0031, no pitch_constraint)"],
        along_stiffness=0.0,
    )
    (cfg.SHARED_DIR / "jigglebone.qci").write_text(qci_txt, encoding="utf-8")

    jzk.verify_jiggle_single_bone_stability(specs, fps_list=(60.0, 20.0))
    # 1:1 Source 1 串联链仿真核验（覆盖双马尾/披肩后发/猫尾/燕尾/裙摆！）
    nodes_dict = {bid: (nm, par) for bid, nm, par in nodes_list}
    n2i = {nm: bid for bid, nm, _ in nodes_list}
    for slabel, chain in (
        ("左双马尾3节",   ["miredo_twintail_l_1", "miredo_twintail_l_2", "miredo_twintail_l_3"]),
        ("后中长发3节",   ["miredo_hairback_c_1", "miredo_hairback_c_2", "miredo_hairback_c_3"]),
        ("左外后发3节",   ["miredo_hairback_l2_1", "miredo_hairback_l2_2", "miredo_hairback_l2_3"]),
        ("长猫尾5节",     ["miredo_tail_1", "miredo_tail_2", "miredo_tail_3", "miredo_tail_4", "miredo_tail_5"]),
        ("后腰燕尾2节",   ["miredo_backrib_l_1", "miredo_backrib_l_2"]),
        ("正前裙摆",      ["miredo_skirt_h0"]),
        ("正后裙摆",      ["miredo_skirt_h6"]),
    ):
        jzk.sim_chain_verify(new_world, nodes_dict, n2i, tuple_specs, chain, slabel)
    print(f"  [60/20 FPS Sim] ALL {n_jig} bones & 7 representative chains finite & bounded, 0 exploded.")

    eye_z = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))["eye_z"]
    msk.write_3p_qc(
        cfg.QC_DIR / "survivor_teenangst_remake.qc",
        stage="remake", eye_z=eye_z, bodypart_names=cfg.BODYPARTS_3P,
        cdmaterials=cfg.CDMATERIALS_3P, vrd_rel="../shared/miredo_correctives.vrd",
        jiggle_rel="../shared/jigglebone.qci", clean_jaw_close=cfg.CLEAN_JAW_CLOSE,
        illumposition=(0.0, 0.5, 33.0),
    )
    msk.write_3p_qc(
        cfg.QC_DIR / "survivor_teenangst_light.qc",
        stage="remake", eye_z=eye_z, bodypart_names=cfg.BODYPARTS_3P,
        cdmaterials=cfg.CDMATERIALS_3P, vrd_rel="../shared/miredo_correctives.vrd",
        jiggle_rel="../shared/jigglebone.qci", is_light=True, clean_jaw_close=cfg.CLEAN_JAW_CLOSE,
        illumposition=(0.0, 0.5, 33.0),
    )

    if (cfg.GAME_REMAKE_DIR / "materials").exists():
        shutil.rmtree(cfg.GAME_REMAKE_DIR / "materials")
    shutil.copytree(cfg.GAME_BASE_DIR / "materials", cfg.GAME_REMAKE_DIR / "materials")

    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_remake.qc", cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p4_compile_remake.log")
    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_light.qc", cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p4_compile_light.log")

    rep_3p = cbase.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=True, is_light=False)
    rep_lt = cbase.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", cfg.EXPECTED_3P_PROCTYPE_REMAKE, check_gate8=False, is_light=True)

    mdl_b = (cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    vvd_b = (cfg.GAME_REMAKE_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes()
    jflags = jzk.inspect_compiled_jiggle_flags(mdl_b)
    assert len(jflags) == n_jig, f"Expected {n_jig} jiggle flags, got {len(jflags)}"
    bad_flags = {k: hex(v) for k, v in jflags.items() if v != 0x0031}
    assert not bad_flags, f"Non-0x0031 jiggle flags: {bad_flags}"

    # 编译态 VVD 物理骨活度硬门禁：48/48 物理骨有效顶点数全部 > 0（杜绝空壳死骨！）
    sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
    from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.source1.vvd import Vvd
    from SourceIO.library.utils.byte_io_mdl import ByteIO
    _m4 = MdlV49(ByteIO(mdl_b)); _m4.read()
    _v4 = Vvd(ByteIO(vvd_b)); _v4.read()
    _vd = _v4.lod_data[0]
    _dead_j = []
    for _bi, _b in enumerate(_m4.bones):
        if _b.name in jiggle_set:
            _vc = int(np.sum(np.any((_vd["bone_id"] == _bi) & (_vd["weight"] > 0.01), axis=1)))
            if _vc == 0:
                _dead_j.append(_b.name)
    del _m4, _v4
    assert not _dead_j, f"Compiled 3P has dead 0-vertex jigglebones: {_dead_j}"
    print(f"  [Jiggle Flags & Liveness] ALL {n_jig}/{n_jig} == 0x0031 & verts > 0 PASS!")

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
