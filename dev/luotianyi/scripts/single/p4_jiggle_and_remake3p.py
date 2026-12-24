# -*- coding: utf-8 -*-
"""
P4 三级编译 ③：全量 48 根物理骨 Source 1 局部 +Z 无损对齐 + 60/20 FPS 仿真 + game_remake 3P 编译验证。
核心规格：
1. 首次运行自动将纯净 P3 骨架与 6 块 bp_*.smd 备份至 rollback/pre_p4_jiggle/（支持 100% 幂等重跑）；
2. 对全部 48 根物理骨执行局部 +Z 轴无损旋转对齐：
   - 严格不动 68 根 ValveBiped + 2 根 Remilia 足部 IK Helper + 10 根归零护裙 VRD 根骨；
   - 有主链子骨对齐子骨向量，叶骨按自身加权顶点质心方向对齐 +Z (min(Z·dir) == 1.000000)；
   - 同步更新 proportions.smd、ref.smd、全部 6 块 bp_*.smd 与 DefineBones.qci，严守 60 根非 Zoey 骨零 delta (< 1e-6)；
3. 生成 source/shared/jigglebone.qci：
   - 全部 48 根物理骨均为锁长 is_flexible (二进制 flags == 0x0031，无 pitch_constraint)；
   - 20 根三层大蓬裙下游物理骨采用中等惯性渐变低通滤波 (mid: k=50/c=8.4/tm=10 -> hem: k=38/c=6.8/tm=12)，丝滑推开不硬板翻页；
   - 大翅膀 (原比例保留) 高刚度微幅扇动 (k=82/c=9.5/ang=16°)，3 只浮蝶轻盈悬浮微颤；
4. 运行 1:1 Source 1 CJiggleBones 60/20 FPS 动力学仿真；
5. 编译 game_remake/models/survivors/survivor_manager.mdl (1164 seqs, Gate 8 616/616)，
   复验 proctype={0:64, 2:16, 5:48}、48 骨 flags==0x0031、静姿 VVD 零漂移 (< 5e-4") 及 Remilia+10 护裙 71 动画 NO_ALIGN max_neg_w==0.0000。
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg
import build_3p as b3p
import compile_and_verify_base as cbase

sys.path.insert(0, str(cfg.SHINANO_8IN1_DIR / "scripts"))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import fix_jiggle_z_and_params as fjz  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402
import apply_skirt_vrd_batch1 as b1  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

BP_FILES = [f"bp_{bp_name}.smd" for bp_name, _ in cfg.BODYPARTS_3P]

PRIMARY_CHILD: dict[str, str] = {}
for _c in (3, 4, 5, 6, 7):
    PRIMARY_CHILD[f"lty_skirt_{_c:02d}_root"] = f"lty_skirt_{_c:02d}_mid"
for _c in range(10):
    PRIMARY_CHILD[f"lty_skirt_{_c:02d}_mid"] = f"lty_skirt_{_c:02d}_hem"
for _s in ("l", "r"):
    for _i in range(3):
        PRIMARY_CHILD[f"lty_twintail_{_s}_{_i}"] = f"lty_twintail_{_s}_{_i + 1}"
    PRIMARY_CHILD[f"lty_sidehair_{_s}_0"] = f"lty_sidehair_{_s}_1"
    PRIMARY_CHILD[f"lty_sidehair_{_s}_1"] = f"lty_sidehair_{_s}_2"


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
        ti = lines.index("triangles") + 1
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


def get_luotianyi_jiggle_spec(bn: str, d_child: float, d_cent: float) -> tuple[float, float, float, float, float]:
    """返回 (length, tip_mass, stiffness, damping, angle_constraint_deg) — 针对洛天依自身骨骼段长分区调校的轻纱软裙参数！"""
    eff_leaf = max(2.80, min(16.0, d_cent * 1.15)) if d_cent > 0.1 else 4.00

    # 1. 共享 10 链三层大蓬裙 25 根物理骨（严格匹配洛天依自身段长 ~12.1"~13.5"，绝不照搬外部硬编码长段！）：
    #    - 前 5 链 mid (00/01/02/08/09, 挂于 1D 光滑 VRD 下): 轻柔低通滤波 (zeta=0.57)，柔和吸收步伐微动且静态下垂 < 0.06° 绝不塌膝；
    #    - 后 5 链 root/mid (03..07, 全自由纯物理大后摆): 轻盈流畅舒展 (zeta=0.54~0.56)；
    #    - 全 10 链 hem (薄纱金边下摆末节): 极度轻柔优雅余波飘荡 (k=38, c=6.6, zeta=0.535, ang=24°)。
    if bn.startswith("lty_skirt_"):
        seg_l = round(max(10.0, min(14.5, d_child if d_child > 1.0 else 12.2)), 2)
        hem_l = round(max(9.5, min(13.5, d_cent * 1.35 if d_cent > 0.1 else 11.0)), 2)
        c_idx = int(bn.split("_")[2])
        if bn.endswith("_root"):
            return (seg_l, 0.7, 56.0, 8.4, 18.0)
        if bn.endswith("_mid"):
            if c_idx in (0, 1, 2, 8, 9):
                return (seg_l, 0.6, 52.0, 8.2, 16.0)
            return (seg_l, 0.8, 44.0, 7.2, 22.0)
        if bn.endswith("_hem"):
            return (hem_l, 0.8, 38.0, 6.6, 24.0)

    # 2. 双马尾长发 8 骨 (4x2，同步轻盈化防坠铅)
    if bn.startswith("lty_twintail_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(8.00, min(14.00, (d_child if seg < 3 else max(7.00, eff_leaf)) * 1.25)), 2)
        table = {
            0: (1.2, 74.0, 8.6, 16.0),
            1: (1.4, 64.0, 7.6, 20.0),
            2: (1.6, 54.0, 6.8, 24.0),
            3: (1.8, 46.0, 6.0, 28.0),
        }
        tm, k, c, ang = table[seg]
        return (L, tm, k, c, ang)

    # 3. 左右前侧长鬓发 6 骨 (3x2)
    if bn.startswith("lty_sidehair_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(6.00, min(11.00, (d_child if seg < 2 else max(5.50, eff_leaf)) * 1.15)), 2)
        table = {
            0: (1.0, 84.0, 9.2, 14.0),
            1: (1.2, 70.0, 8.0, 18.0),
            2: (1.4, 58.0, 7.0, 22.0),
        }
        tm, k, c, ang = table[seg]
        return (L, tm, k, c, ang)

    # 4. 前刘海 / 侧鬓 3 骨 (保守限角防穿脸)
    if bn.startswith("lty_bang_"):
        L = round(max(3.60, min(6.00, eff_leaf)), 2)
        return (L, 0.8, 160.0, 15.0, 11.0)

    # 5. 后背 & 脖颈对称主丝带 4 骨
    if bn.startswith("lty_backrib_"):
        L = round(max(8.00, min(15.00, eff_leaf * 1.2)), 2)
        return (L, 1.2, 64.0, 8.0, 24.0)
    if bn.startswith("lty_neckrib_"):
        L = round(max(6.50, min(12.00, eff_leaf * 1.15)), 2)
        return (L, 1.0, 76.0, 8.8, 20.0)

    # 6. 精灵大翅膀 2 骨 (原比例保留，轻盈优雅微幅扇动)
    if bn.startswith("lty_wing_"):
        L = round(max(14.00, min(20.00, eff_leaf)), 2)
        return (L, 1.2, 86.0, 9.8, 16.0)

    # 7. 3 只空中漂浮蝴蝶 3 骨
    if bn == "lty_bfly_c":
        return (4.50, 0.8, 95.0, 10.0, 12.0)
    if bn.startswith("lty_bfly_"):
        return (5.00, 0.8, 74.0, 8.0, 16.0)

    # 8. 左右手腕垂丝带 2 骨
    if bn.startswith("lty_wrib_"):
        L = round(max(4.50, min(7.00, eff_leaf)), 2)
        return (L, 1.0, 68.0, 7.8, 24.0)

    raise KeyError(f"Unhandled jigglebone spec for {bn}")


def rewrite_smd_skeleton_hp(smd_path: Path, new_loc: dict[int, tuple[np.ndarray, tuple[float, float, float]]]) -> None:
    lines = smd_path.read_text(encoding="utf-8").splitlines()
    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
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
        f"// Luotianyi Starry Butterfly (Louis) — {len(jnames)} Locked-Length JiggleBones (manuka-grade soft tulle skirt, all +Z aligned, flags == 0x0031)",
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
            "\t\talong_stiffness 100",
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
    return vvd.lod_data[0]["vertex"].astype(np.float64).copy()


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

        R_cyc = R_old @ fjz.Q_CYC
        R_align = fjz.min_rot_between(R_cyc[:, 2], du)
        R_new = R_align @ R_cyc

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
        specs[nm] = get_luotianyi_jiggle_spec(nm, d_ch, cent_dist.get(nm, 0.0))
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
        ("正前大蓬裙2节 skirt_00 (VRD下挂)", ["lty_skirt_00_mid", "lty_skirt_00_hem"]),
        ("左前侧大蓬裙2节 skirt_02 (侧膨VRD下挂)", ["lty_skirt_02_mid", "lty_skirt_02_hem"]),
        ("左侧大蓬裙3节纯物理 skirt_03",     ["lty_skirt_03_root", "lty_skirt_03_mid", "lty_skirt_03_hem"]),
        ("正后大蓬裙3节纯物理 skirt_05",     ["lty_skirt_05_root", "lty_skirt_05_mid", "lty_skirt_05_hem"]),
        ("左双马尾4节 twintail_l", [f"lty_twintail_l_{i}" for i in range(4)]),
        ("右双马尾4节 twintail_r", [f"lty_twintail_r_{i}" for i in range(4)]),
        ("左长鬓发3节 sidehair_l", [f"lty_sidehair_l_{i}" for i in range(3)]),
        ("前刘海 bang_m", ["lty_bang_m"]),
        ("后背长丝带 backrib_l", ["lty_backrib_l"]),
        ("脖颈丝带 neckrib_l", ["lty_neckrib_l"]),
        ("左精灵大翅膀 wing_l", ["lty_wing_l"]),
        ("右精灵大翅膀 wing_r", ["lty_wing_r"]),
        ("空中浮蝶 bfly_a", ["lty_bfly_a"]),
        ("左手腕垂丝带 wrib_l", ["lty_wrib_l"]),
    ]
    sim_summary = {}
    for slabel, chain in sim_chains:
        fjz.sim_chain_verify(rec_world_p, nodes_p, n2i_p, specs, chain, slabel)
        sim_summary[slabel] = {"chain": chain, "status": "PASS_60FPS_AND_20FPS"}

    print("\n=== [P4] Step 3: Writing Aligned SMD Skeletons, DefineBones.qci, jigglebone.qci & Remake QC ===")
    rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "proportions.smd", new_loc_p)
    rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "ref.smd", new_loc_r)
    for fn in BP_FILES:
        rewrite_smd_skeleton_hp(cfg.SHARED_DIR / fn, new_loc_p)
    write_definebones_qci_hp(
        cfg.SHARED_DIR / "DefineBones.qci",
        nodes_p,
        new_loc_p,
        f"// Luotianyi Starry Butterfly (Louis) 128-bone hierarchy ({len(jnames)} JiggleBones +Z aligned)",
    )
    (cfg.SHARED_DIR / "jigglebone.qci").write_text(build_jigglebone_qci(jnames, specs), encoding="utf-8")

    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_manager.qc", stage="remake", eye_z=float(p1_rep["eye_z"]))

    print("\n=== [P4] Step 4: Syncing Lossless 3P Materials & Compiling game_remake 3P via NekoMDL 2.3.0 ===")
    dst_mat = cfg.GAME_REMAKE_DIR / "materials" / cfg.MAT_ROOT_3P
    if dst_mat.exists():
        shutil.rmtree(dst_mat)
    shutil.copytree(cfg.GAME_BASE_DIR / "materials" / cfg.MAT_ROOT_3P, dst_mat)

    cbase.compile_qc(cfg.QC_DIR / "survivor_manager.qc", cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p4_nekomdl_remake3p.log")

    print(f"\n=== [P4] Step 5: Binary Audit (proctype={cfg.EXPECTED_3P_PROCTYPE}, {len(jnames)}x 0x0031, VVD 0-drift, Remilia+Skirt 71-Anim) ===")
    expect_proc = cfg.EXPECTED_3P_PROCTYPE
    rep_main = cbase.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", expect_proc, check_gate8=True)

    rem_mdl_p = cfg.GAME_REMAKE_DIR / cfg.LOUIS_3P_MDL_REL
    rem_mdl_b = rem_mdl_p.read_bytes()
    rem_vvd_b = rem_mdl_p.with_suffix(".vvd").read_bytes()
    jflags = inspect_compiled_jiggle_flags(rem_mdl_b)
    assert len(jflags) == len(cfg.ALL_JIGGLE_BONES), f"Expected {len(cfg.ALL_JIGGLE_BONES)} jigglebones, got {len(jflags)}"
    for bn, v in jflags.items():
        assert v["flags"] == 0x0031, f"Jiggle {bn} expected 0x0031, got {v}"
    print(f"  [Binary mstudiojigglebone_t PASS]: all {len(jflags)} JiggleBones == 0x0031")

    v_vrd = extract_vvd_positions((cfg.GAME_VRD_DIR / cfg.LOUIS_3P_MDL_REL).with_suffix(".vvd"))
    v_rem = extract_vvd_positions(rem_mdl_p.with_suffix(".vvd"))
    assert v_vrd.shape == v_rem.shape
    max_vvd_drift = float(np.max(np.linalg.norm(v_rem - v_vrd, axis=1)))
    print(f"  Rest VVD max vertex drift (game_vrd -> game_remake) = {max_vvd_drift:.6e}\" (limit < 5e-4\")")
    assert max_vvd_drift < 5e-4, f"Rest mesh drifted after +Z alignment: {max_vvd_drift}"

    rem_ik = rtk.verify_compiled_remilia_mdl(
        rem_mdl_b, rem_vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=expect_proc,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("lty_foot_l", "lty_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="luotianyi_louis/remake",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(rem_mdl_b, rem_vvd_b, ("lty_foot_l", "lty_foot_r"), "luotianyi_louis/remake")
    print(f"  [Post-P4 Remilia + 10-Skirt 71-Anim Gate PASS]: max_neg_w={skirt_gate['max_neg_w']}")

    out_json = {
        "stage": "remake_3p",
        "main": rep_main,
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
    (cfg.QA_DIR / "p4_jiggle_sim.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "remake_3p_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_REMAKE_DIR / "models", snap / "models")
    shutil.copy2(cfg.SHARED_DIR / "jigglebone.qci", snap / "jigglebone.qci")
    shutil.copy2(cfg.SHARED_DIR / "DefineBones.qci", snap / "DefineBones.qci")
    shutil.copy2(cfg.QC_DIR / "survivor_manager.qc", snap / "survivor_manager.qc")
    print(f"=== [P4 Remake 3P] ALL PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
