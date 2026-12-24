# -*- coding: utf-8 -*-
"""
P4 三级编译 ③：全量 51 根物理骨 Source 1 局部 +Z 无损对齐 + 60/20 FPS 仿真 + game_remake 3P 与 _light 编译验证。

核心规格：
1. 首次运行自动备份纯净 P3 骨架与 7 块 bp_*.smd 至 rollback/pre_p4_jiggle/（100% 幂等重跑）；
2. 对全部 51 根物理骨（4 S型猫尾、26 头发&头饰、13 裙摆、4 猫爪垂带、4 领结&腰饰）执行局部 +Z 无损旋转对齐：
   - 严禁触碰 68 官骨 + 2 足 IK + 7 归零护裙 VRD 根骨；
   - 有主链子骨对齐子骨向量，叶骨按自身加权顶点质心方向对齐 +Z (min(Z·dir) > 0.999999，绝不使用 legacy Q_CYC)；
   - 同步更新 proportions.smd、ref.smd、全部 7 块 bp_*.smd 与 DefineBones.qci，严守 60 根非 Zoey 骨零 Delta (< 1e-6)；
3. 生成 source/shared/jigglebone.qci（51 根全锁长 is_flexible，二进制 flags == 0x0031，禁用 pitch_constraint）；
4. 运行 1:1 Source 1 CJiggleBones 60/20 FPS 动力学仿真；
5. 编译 game_remake/models/survivors/survivor_teenangst.mdl (949 seqs, Gate 8 616/616) 与
   survivor_teenangst_light.mdl (11 seqs)，复验 proctype={0:64, 2:13, 5:51}、51 骨 flags==0x0031、
   静姿 VVD 漂移 < 5e-4"、71 动画 NO_ALIGN max_neg_w == 0.0000，并保存快照 rollback/remake_3p_v0/。
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_3p as b3p
import p2_compile_base as cbase
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import fix_jiggle_z_and_params as fjz  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402
import apply_skirt_vrd_batch1 as b1  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

BP_FILES = [f"bp_{bp_name}.smd" for bp_name, _ in cfg.BODYPARTS_3P]

# 主链父->子映射（用于将局部 +Z 精确指向子骨；其余叶骨按加权顶点质心对齐 +Z）
PRIMARY_CHILD: dict[str, str] = {
    # 正侧 2 链 + 后 3 链纯物理裙根 -> hem
    "alf_skirt_03_root": "alf_skirt_03_hem",
    "alf_skirt_04_root": "alf_skirt_04_hem",
    "alf_skirt_05_root": "alf_skirt_05_hem",
    "alf_skirt_06_root": "alf_skirt_06_hem",
    "alf_skirt_07_root": "alf_skirt_07_hem",
    # 猫爪垂带 2×2
    "alf_ribbon_l_0": "alf_ribbon_l_1",
    "alf_ribbon_r_0": "alf_ribbon_r_1",
    # 头发 & 头饰 2 节链
    "alf_hback_m_0": "alf_hback_m_1",
    "alf_hback_l_0": "alf_hback_l_1",
    "alf_hback_r_0": "alf_hback_r_1",
    "alf_hbside_l_0": "alf_hbside_l_1",
    "alf_hbside_r_0": "alf_hbside_r_1",
    "alf_hside_l_0": "alf_hside_l_1",
    "alf_hside_r_0": "alf_hside_r_1",
    "alf_hsidedn_l_0": "alf_hsidedn_l_1",
    "alf_hsidedn_r_0": "alf_hsidedn_r_1",
    "alf_pigtail_l_0": "alf_pigtail_l_1",
    "alf_pigtail_r_0": "alf_pigtail_r_1",
    "alf_ahoge_0": "alf_ahoge_1",
    # 后腰 S 型猫尾 4 节链
    "alf_tail_01": "alf_tail_02",
    "alf_tail_02": "alf_tail_03",
    "alf_tail_03": "alf_tail_04",
}


def collect_bone_vertex_centroids(
    shared_dir: Path,
    nodes: dict[int, tuple[str, int]],
    world: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    id2nm = {bid: nm for bid, (nm, _) in nodes.items()}
    v_sum = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    v_wsum = defaultdict(float)

    for fn in BP_FILES:
        lines = (shared_dir / fn).read_text(encoding="utf-8").splitlines()
        ti = next(i for i, ln in enumerate(lines) if ln.strip() == "triangles") + 1
        for ln in lines[ti:]:
            s = ln.strip()
            if s == "end":
                break
            ps = s.split()
            if len(ps) < 10:
                continue
            pos = np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64)
            nl = int(ps[9])
            for k in range(nl):
                bid = int(ps[10 + 2 * k])
                w = float(ps[11 + 2 * k])
                if w > 0.05:
                    bn = id2nm[bid]
                    v_sum[bn] += w * pos
                    v_wsum[bn] += w

    dir_map: dict[str, np.ndarray] = {}
    dist_map: dict[str, float] = {}
    for bn, M in world.items():
        if v_wsum[bn] > 1e-6:
            c = v_sum[bn] / v_wsum[bn]
            dv = c - M[:3, 3]
            d = float(np.linalg.norm(dv))
            if d > 1e-4:
                dir_map[bn] = dv / d
                dist_map[bn] = d
    return dir_map, dist_map


def get_alf_jiggle_spec(bn: str, d_child: float, d_cent: float) -> tuple[float, float, float, float, float]:
    """返回 (length, tip_mass, stiffness, damping, angle_constraint_deg) — 全锁长 0x0031 防 2.0Hz 共振调校。"""
    eff_leaf = max(2.80, min(12.0, d_cent * 1.25)) if d_cent > 0.1 else 4.00

    # 1. 后腰 S 型猫尾能量管 4 节（根部高刚度稳守后裙净空，末梢弹性灵动）
    if bn.startswith("alf_tail_"):
        seg = int(bn.rsplit("_", 1)[1])  # 1..4
        L = round(max(4.5, min(8.5, (d_child if seg < 4 else max(4.8, eff_leaf)) * 1.15)), 2)
        table = {
            1: (0.50, 108.0, 11.5, 11.0),
            2: (0.60,  84.0,  9.4, 15.0),
            3: (0.70,  66.0,  7.8, 19.0),
            4: (0.80,  54.0,  6.8, 24.0),
        }
        tm, k, c, ang = table[seg]
        return (L, tm, k, c, ang)

    # 2. 护裙 13 根物理骨（后 3 链 root + 10 链 hem）
    if bn.startswith("alf_skirt_"):
        c_idx = int(bn.split("_")[2])
        if bn.endswith("_root"):
            L = round(max(5.0, min(10.0, d_child * 1.25 if d_child > 0.5 else 7.0)), 2)
            return (L, 0.80, 62.0, 8.6, 16.0)
        if bn.endswith("_hem"):
            L = round(max(4.5, min(9.5, d_cent * 1.35 if d_cent > 0.1 else 6.0)), 2)
            if c_idx in (0, 1, 2, 8, 9):
                # 前向/前侧护裙下摆降重提刚度，防止深蹲时重力把已抬起的短裙下缘压回大腿顶面导致穿模
                return (L, 0.28, 96.0, 11.2, 10.0)
            if c_idx in (3, 7):
                return (L, 0.50, 72.0, 9.2, 14.0)
            return (L, 0.80, 48.0, 7.4, 20.0)

    # 3. 猫爪金属环垂带 4 骨（略重金属环手感）
    if bn.startswith("alf_ribbon_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(4.5, min(9.5, (d_child if seg == 0 else max(4.5, eff_leaf)) * 1.20)), 2)
        if seg == 0:
            return (L, 1.40, 72.0, 8.6, 18.0)
        return (L, 1.80, 55.0, 7.2, 24.0)

    # 4. 头发 & 头饰 26 骨
    if bn.startswith(("alf_hback_", "alf_hbside_")):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(3.5, min(8.0, (d_child if seg == 0 else max(3.8, eff_leaf)) * 1.25)), 2)
        return (L, 0.80, 86.0, 9.6, 15.0) if seg == 0 else (L, 1.00, 64.0, 7.6, 22.0)

    if bn.startswith(("alf_hside_", "alf_hsidedn_")):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(3.2, min(7.5, (d_child if seg == 0 else max(3.5, eff_leaf)) * 1.25)), 2)
        return (L, 0.80, 96.0, 10.6, 14.0) if seg == 0 else (L, 0.90, 72.0, 8.4, 18.0)

    if bn.startswith("alf_pigtail_"):
        # 驱动白色蕾丝兔耳发饰 Hat01：适度虚拟摆长避开 2.0Hz 共振，轻走线性柔颤不撞墙
        seg = int(bn.rsplit("_", 1)[1])
        return (6.20, 0.70, 72.0, 11.5, 14.0) if seg == 0 else (5.80, 0.80, 58.0, 9.8, 18.0)

    if bn.startswith("alf_hfront_"):
        return (5.80, 0.60, 82.0, 12.8, 12.0)

    if bn.startswith("alf_ahoge_"):
        seg = int(bn.rsplit("_", 1)[1])
        return (5.60, 0.50, 76.0, 11.5, 16.0) if seg == 0 else (5.40, 0.50, 58.0, 9.6, 22.0)

    # 5. 领结 & 腰饰 4 骨
    if bn.startswith("alf_bow_"):
        return (5.80, 0.60, 80.0, 12.6, 12.0)
    if bn in ("alf_pendant_r", "alf_chain_r"):
        L = round(max(3.8, min(7.5, eff_leaf)), 2)
        return (L, 1.50, 88.0, 9.8, 16.0)

    raise KeyError(f"Unhandled jigglebone spec for {bn}")


def rewrite_smd_skeleton_hp(smd_path: Path, new_loc: dict[int, tuple[np.ndarray, tuple[float, float, float]]]) -> None:
    lines = smd_path.read_text(encoding="utf-8").splitlines()
    t0 = next(i for i, ln in enumerate(lines) if ln.strip() == "time 0") + 1
    t1 = next(i for i in range(t0, len(lines)) if lines[i].strip() == "end")
    out = list(lines[:t0])
    for ln in lines[t0:t1]:
        ps = ln.strip().split()
        if len(ps) == 7 and ps[0].isdigit():
            bid = int(ps[0])
            p, r = new_loc[bid]
            out.append(f"{bid} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f}")
        else:
            out.append(ln)
    out.extend(lines[t1:])
    smd_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_definebones_qci_hp(
    qci_path: Path,
    nodes: dict[int, tuple[str, int]],
    new_loc: dict[int, tuple[np.ndarray, tuple[float, float, float]]],
    header_comment: str,
) -> None:
    lines = [header_comment]
    for bid in sorted(nodes.keys()):
        nm, par = nodes[bid]
        pnm = nodes[par][0] if par >= 0 else ""
        p, r = new_loc[bid]
        rx_deg, ry_deg, rz_deg = (math.degrees(x) for x in r)
        lines.append(
            f'$definebone "{nm}" "{pnm}" '
            f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
            f"{ry_deg:.6f} {rz_deg:.6f} {rx_deg:.6f} 0 0 0 0 0 0"
        )
    qci_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_jigglebone_qci(jnames: list[str], specs: dict[str, tuple[float, float, float, float, float]]) -> str:
    lines = [
        f"// Silver Palace Alf (Zoey) — {len(jnames)} Locked-Length JiggleBones (all +Z aligned, flags == 0x0031)",
        "",
    ]
    for bn in jnames:
        L, tm, k, c, ang = specs[bn]
        lines.extend([
            f'$jigglebone "{bn}"',
            "{",
            "\tis_flexible",
            "\t{",
            f"\t\tlength {L:.2f}",
            f"\t\ttip_mass {tm:.2f}",
            f"\t\tpitch_stiffness {k:.1f}",
            f"\t\tpitch_damping {c:.1f}",
            f"\t\tyaw_stiffness {k:.1f}",
            f"\t\tyaw_damping {c:.1f}",
            "\t\talong_stiffness 0",
            "\t\talong_damping 0",
            f"\t\tangle_constraint {ang:.1f}",
            "\t}",
            "}",
            "",
        ])
    return "\n".join(lines)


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
            flags, length, tip_mass = struct.unpack_from("<iff", mdl_bytes, joff)
            res[bname] = {"flags": int(flags), "flags_hex": f"0x{flags:04x}", "length": round(length, 2), "tip_mass": round(tip_mass, 2)}
    return res


def extract_vvd_positions(vvd_path: Path) -> np.ndarray:
    vvd = Vvd(ByteIO(vvd_path.read_bytes()))
    vvd.read()
    pos = vvd.lod_data[0]["vertex"].astype(np.float64).copy()
    del vvd
    return pos


def main() -> None:
    pre_p4 = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    skel_files = ["proportions.smd", "ref.smd", "DefineBones.qci"] + BP_FILES
    if not pre_p4.exists():
        pre_p4.mkdir(parents=True, exist_ok=True)
        for fn in skel_files:
            shutil.copy2(cfg.SHARED_DIR / fn, pre_p4 / fn)
        print(f"=== [P4] Saved pristine P3 skeleton backup -> {pre_p4} ===")
    else:
        for fn in skel_files:
            shutil.copy2(pre_p4 / fn, cfg.SHARED_DIR / fn)
        print(f"=== [P4] Restored pristine P3 skeleton from {pre_p4} (idempotent) ===")

    print(f"\n=== [P4] Step 1: Lossless +Z Alignment for All {len(cfg.ALL_JIGGLE_BONES)} JiggleBones ===")
    _, nodes_p, loc_p, _, world_p, n2i_p = fjz.parse_smd_skeleton(cfg.SHARED_DIR / "proportions.smd")
    _, nodes_r, loc_r, _, world_r, n2i_r = fjz.parse_smd_skeleton(cfg.SHARED_DIR / "ref.smd")
    cent_dir, cent_dist = collect_bone_vertex_centroids(cfg.SHARED_DIR, nodes_p, world_p)

    jnames = list(cfg.ALL_JIGGLE_BONES)
    jset = set(jnames)
    world_p_new: dict[str, np.ndarray] = {}
    Q_by_name: dict[str, np.ndarray] = {}
    specs: dict[str, tuple[float, float, float, float, float]] = {}
    align_report = {}

    min_dot_all = 1.0
    for bid in sorted(nodes_p.keys()):
        nm, _ = nodes_p[bid]
        M_old = world_p[nm]
        if nm not in jset:
            world_p_new[nm] = M_old.copy()
            Q_by_name[nm] = np.eye(3, dtype=np.float64)
            continue

        R_old = M_old[:3, :3]
        if nm in PRIMARY_CHILD:
            c_nm = PRIMARY_CHILD[nm]
            dv = world_p[c_nm][:3, 3] - M_old[:3, 3]
            d_ch = float(np.linalg.norm(dv))
            du = dv / d_ch
            mode_align = f"child:{c_nm}"
        else:
            d_ch = 0.0
            if nm in cent_dir:
                du = cent_dir[nm]
                mode_align = "leaf:centroid"
            else:
                du = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                mode_align = "leaf:down_fallback"

        # 直接由 R_old 最小旋转对齐局部 +Z 轴至 du（严禁套用旧 legacy Q_CYC）
        R_align = fjz.min_rot_between(R_old[:, 2], du)
        R_new = R_align @ R_old

        dot_z = float(np.dot(R_new[:, 2], du))
        min_dot_all = min(min_dot_all, dot_z)
        assert dot_z > 0.999999, f"+Z alignment failed on {nm}: dot={dot_z}"
        assert float(np.linalg.norm(R_new.T @ R_new - np.eye(3))) < 1e-12
        assert abs(float(np.linalg.det(R_new)) - 1.0) < 1e-12

        M_new = np.eye(4, dtype=np.float64)
        M_new[:3, :3] = R_new
        M_new[:3, 3] = M_old[:3, 3]
        world_p_new[nm] = M_new
        Q_by_name[nm] = R_old.T @ R_new
        specs[nm] = get_alf_jiggle_spec(nm, d_ch, cent_dist.get(nm, 0.0))
        align_report[nm] = {
            "mode": mode_align,
            "dot_Z_target": round(dot_z, 8),
            "d_child": round(d_ch, 3),
            "d_centroid": round(cent_dist.get(nm, 0.0), 3),
            "spec": {
                "length": specs[nm][0],
                "tip_mass": specs[nm][1],
                "stiffness": specs[nm][2],
                "damping": specs[nm][3],
                "angle_constraint": specs[nm][4],
            },
        }

    new_loc_p: dict[int, tuple[np.ndarray, tuple[float, float, float]]] = {}
    new_loc_r: dict[int, tuple[np.ndarray, tuple[float, float, float]]] = {}
    for bid in sorted(nodes_p.keys()):
        nm, par = nodes_p[bid]
        Q_self = Q_by_name[nm]
        Q_par = Q_by_name[nodes_p[par][0]] if par >= 0 else np.eye(3, dtype=np.float64)

        p_old_p, r_old_p = loc_p[bid]
        new_loc_p[bid] = (Q_par.T @ p_old_p, fjz.mat_to_euler(Q_par.T @ fjz.euler_to_mat(*r_old_p) @ Q_self))

        p_old_r, r_old_r = loc_r[bid]
        new_loc_r[bid] = (Q_par.T @ p_old_r, fjz.mat_to_euler(Q_par.T @ fjz.euler_to_mat(*r_old_r) @ Q_self))

    rec_world_p: dict[str, np.ndarray] = {}
    rec_world_r: dict[str, np.ndarray] = {}
    max_pos_err_p = max_pos_err_r = max_rot_diff_rp = max_mat_err_p = 0.0
    max_sec_pos_diff_rp = max_sec_rot_diff_rp = 0.0
    for bid in sorted(nodes_p.keys()):
        nm, par = nodes_p[bid]
        pp, rp = new_loc_p[bid]
        pr, rr = new_loc_r[bid]
        rd = max(abs(a - b) for a, b in zip(rp, rr))
        max_rot_diff_rp = max(max_rot_diff_rp, rd)
        if not nm.startswith("ValveBiped."):
            max_sec_pos_diff_rp = max(max_sec_pos_diff_rp, float(np.linalg.norm(pp - pr)))
            max_sec_rot_diff_rp = max(max_sec_rot_diff_rp, rd)
        Mp = np.eye(4); Mp[:3, :3] = fjz.euler_to_mat(*rp); Mp[:3, 3] = pp
        Mr = np.eye(4); Mr[:3, :3] = fjz.euler_to_mat(*rr); Mr[:3, 3] = pr
        rec_world_p[nm] = Mp if par < 0 else rec_world_p[nodes_p[par][0]] @ Mp
        rec_world_r[nm] = Mr if par < 0 else rec_world_r[nodes_r[par][0]] @ Mr
        max_pos_err_p = max(max_pos_err_p, float(np.linalg.norm(rec_world_p[nm][:3, 3] - world_p[nm][:3, 3])))
        max_pos_err_r = max(max_pos_err_r, float(np.linalg.norm(rec_world_r[nm][:3, 3] - world_r[nm][:3, 3])))
        max_mat_err_p = max(max_mat_err_p, float(np.linalg.norm(rec_world_p[nm][:3, :3] - world_p_new[nm][:3, :3])))

    print(
        f"  min(Z·dir)={min_dot_all:.8f}, world_pos_err(prop)={max_pos_err_p:.2e}\", "
        f"rot_err={max_mat_err_p:.2e}, 60_non_zoey_delta=(pos:{max_sec_pos_diff_rp:.2e}\", rot:{max_sec_rot_diff_rp:.2e} rad)"
    )
    assert max_pos_err_p < 1e-6 and max_pos_err_r < 1e-6
    assert max_mat_err_p < 1e-6 and max_rot_diff_rp < 1e-6
    assert max_sec_pos_diff_rp < 1e-6 and max_sec_rot_diff_rp < 1e-6

    print("\n=== [P4] Step 2: 1:1 Source 1 CJiggleBones 60/20 FPS Simulation ===")
    sim_chains = [
        ("后腰S型猫尾4节 alf_tail_01..04",  ["alf_tail_01", "alf_tail_02", "alf_tail_03", "alf_tail_04"]),
        ("正前裙下摆 skirt_00_hem (VRD下)", ["alf_skirt_00_hem"]),
        ("正后纯物理裙2节 skirt_05",         ["alf_skirt_05_root", "alf_skirt_05_hem"]),
        ("左猫爪金属环垂带2节 ribbon_l",     ["alf_ribbon_l_0", "alf_ribbon_l_1"]),
        ("后发2节 hback_m",                 ["alf_hback_m_0", "alf_hback_m_1"]),
        ("兔耳蕾丝发饰2节 pigtail_l",        ["alf_pigtail_l_0", "alf_pigtail_l_1"]),
        ("头顶呆毛2节 ahoge",               ["alf_ahoge_0", "alf_ahoge_1"]),
        ("前侧发 hfront_l",                 ["alf_hfront_l"]),
        ("胸前大红领结 bow_l",              ["alf_bow_l"]),
        ("右腰猫耳怀表 pendant_r",           ["alf_pendant_r"]),
    ]
    sim_summary = {}
    for slabel, chain in sim_chains:
        fjz.sim_chain_verify(rec_world_p, nodes_p, n2i_p, specs, chain, slabel)
        sim_summary[slabel] = {"chain": chain, "status": "PASS_60FPS_AND_20FPS"}

    print("\n=== [P4] Step 3: Writing Aligned SMD Skeletons, DefineBones.qci, jigglebone.qci & Main/_light QCs ===")
    rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "proportions.smd", new_loc_p)
    rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "ref.smd", new_loc_r)
    for fn in BP_FILES:
        rewrite_smd_skeleton_hp(cfg.SHARED_DIR / fn, new_loc_p)
    write_definebones_qci_hp(
        cfg.SHARED_DIR / "DefineBones.qci",
        nodes_p,
        new_loc_p,
        f"// Silver Palace Alf (Zoey) 128-bone hierarchy ({len(jnames)} JiggleBones +Z aligned)",
    )
    (cfg.SHARED_DIR / "jigglebone.qci").write_text(build_jigglebone_qci(jnames, specs), encoding="utf-8")

    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_teenangst.qc", stage="remake", eye_z=eye_z, is_light=False)
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_teenangst_light.qc", stage="remake", eye_z=eye_z, is_light=True)

    print("\n=== [P4] Step 4: Syncing 3P Materials & Compiling game_remake 3P + _light via NekoMDL 2.3.0 ===")
    dst_mat = cfg.GAME_REMAKE_DIR / "materials" / cfg.MAT_ROOT_3P
    if dst_mat.exists():
        shutil.rmtree(dst_mat)
    shutil.copytree(cfg.GAME_BASE_DIR / "materials" / cfg.MAT_ROOT_3P, dst_mat)

    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst.qc", cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p4_nekomdl_remake3p.log")
    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_light.qc", cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p4_nekomdl_light3p.log")

    print(f"\n=== [P4] Step 5: Binary Audit (3P + _light, proctype={cfg.EXPECTED_3P_PROCTYPE_REMAKE}, 51x 0x0031, VVD 0-drift) ===")
    expect_proc = cfg.EXPECTED_3P_PROCTYPE_REMAKE
    rep_main = cbase.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", expect_proc, check_gate8=True, is_light=False)
    rep_light = cbase.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake_light", expect_proc, check_gate8=False, is_light=True)

    rem_mdl_p = cfg.GAME_REMAKE_DIR / cfg.ZOEY_3P_MDL_REL
    rem_mdl_b = rem_mdl_p.read_bytes()
    rem_vvd_b = rem_mdl_p.with_suffix(".vvd").read_bytes()
    jflags = inspect_compiled_jiggle_flags(rem_mdl_b)
    assert len(jflags) == len(cfg.ALL_JIGGLE_BONES), f"Expected {len(cfg.ALL_JIGGLE_BONES)} jigglebones, got {len(jflags)}"
    for bn, v in jflags.items():
        assert v["flags"] == 0x0031, f"Jiggle {bn} expected 0x0031, got {v}"
    print(f"  [Binary mstudiojigglebone_t PASS]: all {len(jflags)} JiggleBones == 0x0031")

    v_vrd = extract_vvd_positions((cfg.GAME_VRD_DIR / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd"))
    v_rem = extract_vvd_positions(rem_mdl_p.with_suffix(".vvd"))
    assert v_vrd.shape == v_rem.shape
    max_vvd_drift = float(np.max(np.linalg.norm(v_rem - v_vrd, axis=1)))
    print(f"  Rest VVD max vertex drift (game_vrd -> game_remake) = {max_vvd_drift:.6e}\" (limit < 5e-4\")")
    assert max_vvd_drift < 5e-4, f"Rest mesh drifted after +Z alignment: {max_vvd_drift}"

    rem_ik = rtk.verify_compiled_remilia_mdl(
        rem_mdl_b,
        rem_vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=expect_proc,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("alf_foot_l", "alf_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="alf_zoey/remake",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(rem_mdl_b, rem_vvd_b, ("alf_foot_l", "alf_foot_r"), "alf_zoey/remake")
    print(f"  [Post-P4 Remilia + 7-Skirt 71-Anim Gate PASS]: max_neg_w={skirt_gate['max_neg_w']}")

    out_json = {
        "stage": "remake_3p_and_light",
        "main": rep_main,
        "light": rep_light,
        "jigglebone_count": len(jflags),
        "all_flags": "0x0031",
        "min_Z_dot_target": round(min_dot_all, 8),
        "world_pos_err_prop": max_pos_err_p,
        "world_pos_err_ref": max_pos_err_r,
        "ref_vs_prop_rot_diff": max_rot_diff_rp,
        "non_zoey_60_pos_delta_max": max_sec_pos_diff_rp,
        "non_zoey_60_rot_delta_max": max_sec_rot_diff_rp,
        "rest_vvd_max_drift_vs_vrd": max_vvd_drift,
        "sim_chains": sim_summary,
        "remilia_sim_gate": rem_ik,
        "skirt_71anim_gate": skirt_gate,
        "jigglebones": align_report,
        "compiled_jiggle_flags": jflags,
    }
    # 快速渲染 P4 编译态 3P 与 _light 校验图（确认 +Z 对齐后静姿零扭曲）
    p4_render_dir = cfg.QA_DIR / "p4_renders"
    p4_render_dir.mkdir(parents=True, exist_ok=True)
    render_expr = "\n".join([
        f"import sys; sys.path.insert(0, r'{cfg.SINGLE_SCRIPTS_DIR}')",
        "import bpy, config as cfg, qa_helper as qah",
        "sbq = qah.patch_sbq()",
        "roots = [cfg.GAME_REMAKE_DIR]",
        "shots = [",
        "    ('00_remake_front', cfg.GAME_REMAKE_DIR / 'models/survivors/survivor_teenangst', (0.0, -122.0, 32.0), (0.0, -1.44, 30.0)),",
        "    ('01_remake_tail3q', cfg.GAME_REMAKE_DIR / 'models/survivors/survivor_teenangst', (-78.0, 70.5, 34.0), (0.0, 3.5, 29.0)),",
        "    ('02_light_front', cfg.GAME_REMAKE_DIR / 'models/survivors/survivor_teenangst_light', (0.0, -122.0, 32.0), (0.0, -1.44, 30.0)),",
        "]",
        "for tag, stem, loc, tgt in shots:",
        "    sc = sbq.reset_scene(540, 540, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=12)",
        "    sc.view_settings.view_transform = 'Standard'",
        "    sbq.add_ground_grid(80.0, 0.0)",
        "    sbq.CompiledModel(stem).spawn_to_blender(tag, roots)",
        "    sbq.aim_camera(loc, tgt, lens=50.0)",
        "    sc.render.filepath = str(cfg.QA_DIR / 'p4_renders' / (tag + '.png'))",
        "    bpy.ops.render.render(write_still=True)",
    ])
    rr = subprocess.run(
        [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", render_expr],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert rr.returncode == 0, f"P4 render failed:\n{rr.stdout[-1500:]}\n{rr.stderr[-1500:]}"
    grid_p = qah.stitch_grid(
        [
            (p4_render_dir / "00_remake_front.png",  "01. P4 Remake 3P Front (51 Jiggle +Z)"),
            (p4_render_dir / "01_remake_tail3q.png", "02. P4 Remake 3P Tail 3/4 (Zero Drift)"),
            (p4_render_dir / "02_light_front.png",   "03. P4 Cutscene _light Front (11 Seqs)"),
        ],
        cfg.QA_DIR / "p4_remake_qa_grid.png",
        cols=3,
        cell_size=(540, 540),
    )
    print(f"  P4 3-Panel Visual Audit saved -> {grid_p}")

    out_json["qa_grid"] = str(grid_p)
    (cfg.QA_DIR / "p4_jiggle_sim.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "remake_3p_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_REMAKE_DIR / "models", snap / "models")
    shutil.copy2(cfg.SHARED_DIR / "jigglebone.qci", snap / "jigglebone.qci")
    shutil.copy2(cfg.SHARED_DIR / "DefineBones.qci", snap / "DefineBones.qci")
    shutil.copy2(cfg.QC_DIR / "survivor_teenangst.qc", snap / "survivor_teenangst.qc")
    shutil.copy2(cfg.QC_DIR / "survivor_teenangst_light.qc", snap / "survivor_teenangst_light.qc")
    print(f"=== [P4 Remake 3P + _light] ALL PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
