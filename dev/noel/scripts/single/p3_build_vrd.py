# -*- coding: utf-8 -*-
"""
P3 三级编译 ②：NoelLapislazuli 14 根 VRD 程序骨构建 + game_vrd 编译 + 71 动画零负 w & 13 姿 3D 穿模硬门禁
- 4 根官方前臂旋前 VRD (L/R_Ulna, L/R_Wrist)
- 2 根双骨隔离足部 IK Helper (noel_foot_l/r，中粗跟短靴 0.92" 跟差，29-trigger)
- 8 根左右严格对称归零大衣护裙根骨 VRD (noel_coat_r0..r7：±22.5°, ±67.5°, ±112.5°, ±157.5°，11 节点零泄漏 B-Spline，
  后链深蹲收敛 0°~2° 防翻盖撞 26.74" 大狐狸尾巴)
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import p1_build_3p as b3p
import p2_compile_base as cbase
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import foot_ik_kit as fik  # noqa: E402
import mesh_smd_kit as msk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402

PELVIS = "ValveBiped.Bip01_Pelvis"


def write_noel_vrd(path: Path, world: dict[str, np.ndarray], base_mdl_b: bytes, base_vvd_b: bytes) -> dict:
    lines = [
        "// NoelLapislazuli (Zoey) Corrective Bones (.vrd) — 14 VRD Bones",
        "// 4 Forearm Pronation + 2 Dual-Bone Foot IK (29-trig, mid-heel boots) + 8 Zeroed Symmetric Coat Skirt Roots",
        "",
    ]
    # 1. 前臂旋前 VRD (4)
    lines.extend(tuner.build_forearm_pronation_vrd_lines(world, ulna_frac=0.5, wrist_frac=1.0))

    # 2. 双骨隔离足 IK Helper (2) — 中粗跟短靴（跟差 0.92"），适度抑制斜坡侧翻
    foot_stats = {}
    for hname, calf_nm, foot_nm in cfg.FOOT_HELPER_BONES:
        M_f_loc = np.linalg.inv(world[calf_nm]) @ world[foot_nm]
        M_h_loc = np.linalg.inv(world[calf_nm]) @ world[hname]
        q0_ctrl = msk.mat_to_quat_wxyz(M_f_loc[:3, :3])
        blk, st = fik.build_pure_identity_vrd_block(
            helper_name=hname,
            parent_name=calf_nm,
            ctrl_name=foot_nm,
            q0_ctrl_bind=q0_ctrl,
            helper_pos_loc=M_h_loc[:3, 3],
            q_rest_rel=None,
            twist_damp=0.75,
            roll_damp=0.55,
        )
        lines.append(blk.strip())
        lines.append("")
        foot_stats[hname] = st

    # 3. 前置实测大衣静姿前倾角与大腿净空（注意大腿皮肤材质名为 "body"）
    geom_base = tuner.measure_skirt_rest_geometry(
        base_mdl_b, base_vvd_b, "noel_coat_", skin_materials=("body",), label="noel_base_geom"
    )
    print(
        f"  [Coat Rest Geometry] profile={geom_base['profile_hint']}, "
        f"mean_front_fwd_tilt={geom_base['mean_front_fwd_tilt_deg']}°, "
        f"min_front_clearance={geom_base['min_front_clearance_in']}\""
    )

    sim_base = fik.ModRigSim("noel_base_s", base_mdl_b, base_vvd_b)
    zlib_s = fik.get_anim_lib()
    itL = sim_base.b_by_name["ValveBiped.Bip01_L_Thigh"]
    itR = sim_base.b_by_name["ValveBiped.Bip01_R_Thigh"]

    def _sample_q(anm: str, fr: int, bone_idx: int, use_ik: bool = True) -> np.ndarray:
        return sim_base.eval_pose_full(zlib_s, anm, frame=fr, use_ik=use_ik, strict_no_align=True)["local_q"][bone_idx]

    # 采样代表站立/走跑/下蹲/全向蹲走真实四元数
    qL_calm    = _sample_q("@Idle_Calm_Frying_Pan", 0, itL, True)
    qR_calm    = _sample_q("@Idle_Calm_Frying_Pan", 0, itR, True)
    qL_st_clm  = _sample_q("a_TeenAngst_AimMatrix_Rifle_Standing_Calm", 4, itL, True)
    qR_st_clm  = _sample_q("a_TeenAngst_AimMatrix_Rifle_Standing_Calm", 4, itR, True)
    qL_st_rif  = _sample_q("a_TeenAngst_AimMatrix_Rifle_Standing", 4, itL, True)
    qR_st_rif  = _sample_q("a_TeenAngst_AimMatrix_Rifle_Standing", 4, itR, True)
    qL_st_shg  = _sample_q("a_TeenAngst_AimMatrix_Shotgun_Standing", 4, itL, True)
    qR_st_shg  = _sample_q("a_TeenAngst_AimMatrix_Shotgun_Standing", 4, itR, True)
    qL_st_pis  = _sample_q("a_TeenAngst_Shoot_Pistol_Standing", 0, itL, True)
    qR_st_pis  = _sample_q("a_TeenAngst_Shoot_Pistol_Standing", 0, itR, True)
    qL_wlk8    = _sample_q("a_WalkN_Rifle", 8, itL, True)
    qR_wlk8    = _sample_q("a_WalkN_Rifle", 8, itR, True)
    qR_wlk24   = _sample_q("a_WalkN_Rifle", 24, itR, True)
    qR_wlk48   = _sample_q("a_WalkN_Rifle", 48, itR, True)
    qL_run4    = _sample_q("a_RunN_Rifle", 4, itL, True)
    qL_run20   = _sample_q("a_RunN_Rifle", 20, itL, True)
    qR_run10   = _sample_q("a_RunN_Rifle", 10, itR, True)
    qR_run20   = _sample_q("a_RunN_Rifle", 20, itR, True)

    qL_crouch  = _sample_q("@Idle_Crouching_Frying_Pan", 0, itL, True)
    qL_rifle   = _sample_q("a_TeenAngst_AimMatrix_Rifle_Crouching", 4, itL, True)
    qL_sniper  = _sample_q("@Idle_Crouching_Sniper_Military", 0, itL, True)
    qL_shotgun = _sample_q("a_TeenAngst_AimMatrix_Shotgun_Crouching", 4, itL, True)
    qL_elites  = _sample_q("a_TeenAngst_AimMatrix_Elites_Crouching", 4, itL, True)
    qL_pist    = _sample_q("a_TeenAngst_AimMatrix_Pistol_Crouching", 4, itL, True)
    qL_cn0     = _sample_q("a_CrouchWalk_RifleN", 0, itL, True)
    qL_cn12    = _sample_q("a_CrouchWalk_RifleN", 12, itL, True)
    qL_w0      = _sample_q("a_CrouchWalk_RifleW", 0, itL, True)
    qL_w24     = _sample_q("a_CrouchWalk_RifleW", 24, itL, True)
    qL_w48     = _sample_q("a_CrouchWalk_RifleW", 48, itL, True)
    qL_s0      = _sample_q("a_CrouchWalk_RifleS", 0, itL, True)

    qR_crouch  = _sample_q("@Idle_Crouching_Frying_Pan", 0, itR, True)
    qR_rifle   = _sample_q("a_TeenAngst_AimMatrix_Rifle_Crouching", 4, itR, True)
    qR_shotgun = _sample_q("a_TeenAngst_AimMatrix_Shotgun_Crouching", 4, itR, True)
    qR_pist    = _sample_q("a_TeenAngst_AimMatrix_Pistol_Crouching", 4, itR, True)
    qR_cn0     = _sample_q("a_CrouchWalk_RifleN", 0, itR, True)
    qR_cn12    = _sample_q("a_CrouchWalk_RifleN", 12, itR, True)
    qR_w0      = _sample_q("a_CrouchWalk_RifleW", 0, itR, True)
    qR_w24     = _sample_q("a_CrouchWalk_RifleW", 24, itR, True)
    qR_nw23    = _sample_q("a_CrouchWalk_RifleNW", 23, itR, False)
    qR_s0      = _sample_q("a_CrouchWalk_RifleS", 0, itR, True)
    qR_se0     = _sample_q("a_CrouchWalk_RifleSE", 0, itR, True)

    flex_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    # 11 节点零泄漏 B-Spline：大衣净空充裕 (+2.94"~+4.86")，走路温和掀开、深蹲平滑前掀且 0° 严格零漏翘
    node_phis_front = [-40.0, -20.0, 0.0, 16.0, 32.0, 52.0, 74.0, 96.0, 116.0, 138.0, 160.0]
    node_tols_front = [ 36.0,  18.0, 42.0, 14.0, 28.0, 42.0, 48.0, 48.0,  56.0,  64.0,  68.0]

    # 侧后/正后链 9 节点 B-Spline：前屈深蹲全部严格 0° 防后摆翻盖撞大狐狸尾巴，仅在腿后摆/横蹲外展时小幅让位
    node_phis_back = [-50.0, -28.0, -14.0, 0.0, 24.0, 52.0, 84.0, 118.0, 152.0]
    node_tols_back = [ 40.0,  24.0,  12.0, 42.0, 44.0, 52.0, 60.0,  64.0,  68.0]

    # (idx, side, yaw_deg, node_phis, node_tols, cmds, (sh_fwd, sh_side, sh_up), ext_anchors)
    chain_specs = [
        # r0: 左正前 (+22.5°) -> L_Thigh
        (
            0, "L", +15.0,
            node_phis_front, node_tols_front,
            [18.0, 10.0, 0.0, 2.0, 18.0, 48.0, 84.0, 100.0, 108.0, 114.0, 116.0],
            (1.60, +0.95, 3.70),
            [
                (18.0, qL_wlk8,    28.0, (0.0, 0.0, 0.0), True),
                (18.0, qL_run4,    32.0, (0.0, 0.0, 0.0), True),
                (18.0, qL_run20,   42.0, (0.30, +0.10, 0.15), True),
                (40.0, qL_crouch,  98.0, (2.20, +0.85, 3.10), False),
                (40.0, qL_rifle,   98.0, (2.20, +0.85, 3.10), False),
                (42.0, qL_sniper,  106.0,(2.00, +1.00, 3.70), False),
                (44.0, qL_shotgun, 115.0,(1.65, +1.25, 6.00), False),
                (54.0, qL_elites,  116.0,(0.20, +1.40, 7.50), False),
                (54.0, qL_pist,    116.0,(0.20, +1.40, 7.70), False),
                (40.0, qL_cn0,     98.0, (2.20, +0.85, 3.10), False),
                (40.0, qL_cn12,    100.0,(2.25, +0.85, 3.20), False),
                (42.0, qL_w0,      100.0,(2.30, +0.90, 3.30), False),
                (42.0, qL_w24,     98.0, (2.20, +0.85, 3.10), False),
                (46.0, qL_w48,     104.0,(2.45, +1.10, 3.60), False),
                (42.0, qL_s0,      100.0,(2.30, +0.90, 3.30), False),
            ],
        ),
        # r1: 左前侧 (+67.5°) -> L_Thigh
        (
            1, "L", +58.0,
            node_phis_front, node_tols_front,
            [0.0, 0.0, 0.0, 0.0, 12.0, 34.0, 58.0, 72.0, 82.0, 88.0, 92.0],
            (1.40, +2.35, 2.85),
            [
                (20.0, qL_wlk8,    20.0, (0.0, 0.0, 0.0), True),
                (44.0, qL_crouch,  70.0, (1.80, +2.40, 2.30), False),
                (44.0, qL_rifle,   70.0, (1.80, +2.40, 2.30), False),
                (46.0, qL_sniper,  78.0, (1.70, +2.60, 2.80), False),
                (48.0, qL_shotgun, 86.0, (1.40, +2.90, 3.85), False),
                (54.0, qL_elites,  90.0, (0.30, +3.00, 4.80), False),
                (54.0, qL_pist,    92.0, (0.30, +3.10, 5.00), False),
                (44.0, qL_cn0,     70.0, (1.80, +2.40, 2.30), False),
                (46.0, qL_w0,      72.0, (1.85, +2.50, 2.40), False),
                (46.0, qL_w24,     76.0, (1.95, +2.65, 2.60), False),
                (50.0, qL_w48,     82.0, (2.10, +2.90, 2.90), False),
            ],
        ),
        # r2: 左后侧 (+112.5°) -> L_Thigh（深蹲收敛防撞尾）
        (
            2, "L", +115.0,
            node_phis_back, node_tols_back,
            [22.0, 14.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [
                (16.0, qL_run4,  14.0, (0.0, 0.0, 0.0), True),
                (44.0, qL_w24,   18.0, (0.0, +0.60, 0.0), False),
                (48.0, qL_w48,   24.0, (0.0, +0.90, 0.25), False),
            ],
        ),
        # r3: 左正后 (+157.5°) -> L_Thigh（深蹲严格 0° 保护狐尾）
        (
            3, "L", +158.0,
            node_phis_back, node_tols_back,
            [18.0, 10.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [
                (16.0, qL_run4, 10.0, (0.0, 0.0, 0.0), True),
            ],
        ),
        # r4: 右正后 (-157.5°) -> R_Thigh（深蹲严格 0° 保护狐尾）
        (
            4, "R", -158.0,
            node_phis_back, node_tols_back,
            [18.0, 10.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [
                (16.0, qR_run10, 10.0, (0.0, 0.0, 0.0), True),
            ],
        ),
        # r5: 右后侧 (-112.5°) -> R_Thigh（深蹲收敛防撞尾）
        (
            5, "R", -115.0,
            node_phis_back, node_tols_back,
            [22.0, 14.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [
                (16.0, qR_st_rif, 12.0, (0.0, 0.0, 0.0), True),
                (16.0, qR_wlk48,  14.0, (0.0, 0.0, 0.0), True),
                (16.0, qR_run10,  12.0, (0.0, 0.0, 0.0), True),
                (26.0, qR_rifle,  8.0,  (0.0, -0.25, 0.0), False),
            ],
        ),
        # r6: 右前侧 (-67.5°) -> R_Thigh
        (
            6, "R", -58.0,
            node_phis_front, node_tols_front,
            [0.0, 0.0, 0.0, 0.0, 12.0, 34.0, 58.0, 72.0, 82.0, 88.0, 92.0],
            (1.60, -2.35, 2.65),
            [
                (20.0, qR_wlk24,   22.0, (0.0, 0.0, 0.0), True),
                (26.0, qR_rifle,   20.0, (0.0, 0.0, 0.0), False),
                (38.0, qR_shotgun, 68.0, (1.60, -2.50, 2.50), False),
                (52.0, qR_pist,    88.0, (1.10, -3.00, 4.80), False),
                (60.0, qR_cn0,     76.0, (1.75, -2.55, 2.60), False),
                (60.0, qR_cn12,    72.0, (1.65, -2.45, 2.40), False),
                (60.0, qR_w0,      78.0, (1.80, -2.60, 2.75), False),
                (64.0, qR_w24,     80.0, (1.85, -2.65, 2.85), False),
                (64.0, qR_nw23,    74.0, (1.70, -2.50, 2.50), False),
                (60.0, qR_s0,      78.0, (1.85, -2.65, 2.85), False),
                (60.0, qR_se0,     84.0, (2.00, -2.85, 3.20), False),
            ],
        ),
        # r7: 右正前 (-22.5°) -> R_Thigh
        (
            7, "R", -15.0,
            node_phis_front, node_tols_front,
            [18.0, 10.0, 0.0, 2.0, 18.0, 48.0, 84.0, 100.0, 108.0, 114.0, 116.0],
            (2.20, -1.00, 3.60),
            [
                (22.0, qR_wlk8,    28.0, (0.0, 0.0, 0.0), True),
                (22.0, qR_wlk24,   34.0, (0.0, 0.0, 0.0), True),
                (24.0, qR_run20,   46.0, (0.40, -0.15, 0.20), True),
                (26.0, qR_crouch,  30.0, (0.0, 0.0, 0.0), False),
                (26.0, qR_rifle,   30.0, (0.0, 0.0, 0.0), False),
                (38.0, qR_shotgun, 98.0, (2.10, -1.00, 4.00), False),
                (52.0, qR_pist,    114.0,(0.60, -1.30, 6.80), False),
                (60.0, qR_cn0,     104.0,(2.40, -1.00, 3.60), False),
                (60.0, qR_cn12,    98.0, (2.20, -0.95, 3.20), False),
                (60.0, qR_w0,      106.0,(2.45, -1.05, 3.80), False),
                (64.0, qR_w24,     106.0,(2.45, -1.05, 3.80), False),
                (64.0, qR_nw23,    100.0,(2.25, -0.95, 3.30), False),
                (60.0, qR_s0,      108.0,(2.55, -1.10, 4.00), False),
                (60.0, qR_se0,     112.0,(2.80, -1.20, 4.40), False),
            ],
        ),
    ]

    R_pel = world[PELVIS][:3, :3]
    M_pel_inv = np.linalg.inv(world[PELVIS])
    skirt_stats = {}

    for idx, side, yaw_deg, n_phis, n_tols, cmds, (sh_fwd, sh_side, sh_up), ext_ancs in chain_specs:
        rname = cfg.COAT_ROOT_BONES[idx]
        hname = cfg.COAT_HEM_BONES[idx]
        ctrl_nm = f"ValveBiped.Bip01_{side}_Thigh"
        M_loc = M_pel_inv @ world[rname]
        assert float(np.linalg.norm(M_loc[:3, :3] - np.eye(3))) < 1e-5, f"{rname} not rotation-zeroed!"

        yr = math.radians(yaw_deg)
        ax_world = np.array([-math.cos(yr), -math.sin(yr), 0.0], dtype=np.float64)
        p_rel = world[hname][:3, 3] - world[rname][:3, 3]
        R_test = msk.axis_angle_mat(ax_world, math.radians(30.0))
        # 验证正角旋转是向外上方掀开
        assert (R_test @ p_rel)[2] > p_rel[2] - 1e-4, f"{rname} lift axis inverted!"

        ax_pel = R_pel.T @ ax_world
        sh_pel = R_pel.T @ np.array([sh_side, -sh_fwd, sh_up], dtype=np.float64)
        q_ctrl_rest = msk.mat_to_quat_wxyz((M_pel_inv @ world[ctrl_nm])[:3, :3])
        stand_guards = [q_ctrl_rest, qL_calm, qL_st_pis] if side == "L" else [q_ctrl_rest, qR_calm, qR_st_pis]

        safe_ext_ancs = []
        ext_shifts = []
        for tol_req, q_anc, cmd_a, opt_sh, is_st in ext_ancs:
            if is_st:
                d_rest = fik.q_angle_deg(q_ctrl_rest, q_anc)
                if d_rest < 5.0:
                    continue
                tol_safe = min(float(tol_req), max(3.5, d_rest - 1.5))
            else:
                d_guard = min(fik.q_angle_deg(qs, q_anc) for qs in stand_guards)
                tol_safe = min(float(tol_req), max(12.0, d_guard - 3.0))
            safe_ext_ancs.append((tol_safe, q_anc, float(cmd_a)))
            if opt_sh is not None:
                ext_shifts.append(R_pel.T @ np.array([opt_sh[1], -opt_sh[0], opt_sh[2]], dtype=np.float64))
            else:
                ext_shifts.append(None)

        blk, st = tuner.build_1d_bspline_skirt_vrd_block(
            rname, ctrl_nm, M_loc[:3, 3], q_ctrl_rest, ax_pel, flex_axis,
            n_phis, n_tols, cmds, sh_pel, safe_ext_ancs,
            min_pair_dot_thresh=0.45,
            max_stand_leak_deg=0.60,
            extra_anchor_shifts=ext_shifts,
        )
        lines.append(blk.strip())
        lines.append("")
        skirt_stats[rname] = st
        print(
            f"  [Coat VRD] {rname} ({side}, yaw={yaw_deg:+.0f}°): trig={st['triggers']:2d}, "
            f"rest={st['stand_rest_deg']:.1f}°, 55°->{st['curve_deg']['55']}°, 95°->{st['curve_deg']['95']}°, min_dot={st['min_pair_dot']:.3f}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rest_geometry": geom_base, "foot_vrd": foot_stats, "skirt_vrd": skirt_stats}


def main() -> None:
    # 03 手册致命防坑铁律：改动 P3 骨架/VRD 前必须先清旧 pre_p4_jiggle 防止 P4 静默回滚覆盖！
    pre_p4 = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4.exists():
        print(f"  [Safety] Removing stale {pre_p4} before P3 rebuild.")
        shutil.rmtree(pre_p4)

    print("=== [P3 Build VRD] Zero 8 Coat Roots + Symmetric Coat VRD + Dual-Bone Foot IK ===")
    z_res = tuner.zero_skirt_root_rotations_in_smds(
        cfg.SHARED_DIR, cfg.SKIRT_VRD_ROOT_BONES, definebones_header="// NoelLapislazuli 126-bone hierarchy"
    )
    print(f"  [Zero Coat Roots] modified={z_res}")

    _, world = tuner.load_proportions_world(cfg.SHARED_DIR / "proportions.smd")
    base_mdl_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    base_vvd_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes()
    vrd_path = cfg.SHARED_DIR / "noel_correctives.vrd"
    vrd_meta = write_noel_vrd(vrd_path, world, base_mdl_b, base_vvd_b)

    eye_z = json.loads((cfg.QA_DIR / "p1_3p_report.json").read_text(encoding="utf-8"))["eye_z_in"]
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_teenangst_vrd.qc", stage="vrd", eye_z=eye_z, is_light=False)
    if (cfg.GAME_VRD_DIR / "materials").exists():
        shutil.rmtree(cfg.GAME_VRD_DIR / "materials")
    shutil.copytree(cfg.GAME_BASE_DIR / "materials", cfg.GAME_VRD_DIR / "materials")

    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_vrd.qc", cfg.GAME_VRD_DIR, cfg.QA_DIR / "p3_compile_vrd.log")
    ver_rep = cbase.verify_compiled_3p(cfg.GAME_VRD_DIR, "vrd", cfg.EXPECTED_3P_PROCTYPE_VRD, check_gate8=True)

    # 71 动画 NO_ALIGN max_neg_w == 0.0000 硬门禁
    mdl_b = (cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    vvd_b = (cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes()
    vrd_gate = tuner.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl_b, vvd_b, ("noel_foot_l", "noel_foot_r"), label="noel_vrd")
    print(f"  [VRD 71-Anim Gate] NO_ALIGN max_neg_w == {vrd_gate['max_neg_w']:.4f} PASS")
    print(f"  [Coat VRD Angles] {json.dumps(vrd_gate['skirt_angles'], ensure_ascii=False)}")

    # 13 姿编译态 3D 大衣-大腿穿模硬门禁
    clip_audit = tuner.audit_skirt_thigh_penetration(
        mdl_b, vvd_b,
        skirt_bone_prefixes="noel_coat_",
        skin_materials=("body",),
        require_zero_thigh_weight=True,
        max_stand_vrd_leak_deg=6.0,
        max_crouch_core_pen_in=0.25,
        max_crouch_walk_pen_in=0.35,
        label="noel_vrd_coat",
    )
    print(f"  [3D Coat-Thigh Audit] thigh_leak={clip_audit['thigh_weight_leak_verts']}, stand_vrd_max={clip_audit['stand_calm_max_vrd_deg']}°")
    for grp, ginfo in clip_audit["summary_by_group"].items():
        print(f"    - {grp:15s}: max_pen={ginfo['max_pen_in']:.3f}\" (max_verts={ginfo['max_pen_verts']:3d}, worst={ginfo['worst_pose']})")

    ver_rep["vrd_meta"] = vrd_meta
    ver_rep["vrd_anim_gate"] = vrd_gate
    ver_rep["coat_3d_clip_audit"] = clip_audit
    (cfg.QA_DIR / "p3_vrd_verify.json").write_text(json.dumps(ver_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "vrd_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_VRD_DIR / "models", snap / "models")

    # 渲染高机位 42"~46" 红腿 9 宫格审图
    cmd = [
        str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", str(cfg.SINGLE_SCRIPTS_DIR / "p3_render_vrd_qa.py"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if res.returncode != 0:
        print(res.stdout[-2000:]); print(res.stderr[-2000:])
        raise RuntimeError(f"P3 render failed rc={res.returncode}")

    od = cfg.QA_DIR / "p3_renders"
    panels = [
        (od / "00_calm_pan.png",       "01. Calm_Pan Front (Stand + Boot Ground)"),
        (od / "01_calm_pan_r34.png",   "02. Calm_Pan Right-3/4 (Red-Leg + Tail)"),
        (od / "02_stand_rifle.png",    "03. Rifle_Standing (44\" Red-Leg)"),
        (od / "03_walkn_rifle.png",    "04. WalkN_Rifle@8 (44\" Red-Leg)"),
        (od / "04_crouch_rifle.png",   "05. Rifle_Crouching (44\" Red-Leg)"),
        (od / "05_crouch_shotgun.png", "06. Shotgun_Crouching (44\" Red-Leg)"),
        (od / "06_crouch_pistol.png",  "07. Pistol_Crouching (44\" Red-Leg)"),
        (od / "07_crouchwalk_n.png",   "08. CrouchWalk_RifleN (44\" Red-Leg)"),
        (od / "08_crouchwalk_w48.png", "09. CrouchWalk_RifleW@48 (44\" Red-Leg)"),
    ]
    grid_p = cfg.QA_DIR / "p3_vrd_qa_grid.png"
    qah.stitch_grid(panels, grid_p, cols=3, cell_size=(540, 540))
    print(f"  P3 9-panel grid saved -> {grid_p}")
    print("=== [P3 Build VRD] DONE ===")


if __name__ == "__main__":
    main()
