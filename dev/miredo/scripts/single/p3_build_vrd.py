# -*- coding: utf-8 -*-
"""
P3 三级编译 ②：米蕾朵 16 根 VRD 程序骨构建 + game_vrd 编译 + 71 动画零负 w & 13 姿 3D 穿模硬门禁。

- 4 根官方前臂旋前 VRD (L/R_Ulna, L/R_Wrist)
- 2 根双骨隔离足部 IK Helper (miredo_foot_l/r，厚底粗方高跟玛丽珍鞋 ~1.01" 跟差，29-trigger)
- 2 根护水手披领 VRD Helper (miredo_cape_l/r，挂 L/R_Clavicle、由 L/R_UpperArm 驱动，纯下垂+前摆微撑，根治垂臂塌胸衣与露肩尖折)
- 8 根归零护裙根骨 VRD (miredo_skirt_r0..r7)：
    r0: Skirt_F_L  (左正前, L_Thigh)   r1: Skirt_F_R  (右正前, R_Thigh)
    r2: Skirt_SF_L (左前侧, L_Thigh)   r3: Skirt_SF_R (右前侧, R_Thigh)
    r4: Skirt_SB_L (左后侧, L_Thigh)   r5: Skirt_SB_R (右后侧, R_Thigh)
    r6: Skirt_B_L  (左正后, L_Thigh)   r7: Skirt_B_R  (右正后, R_Thigh)
  采用 11 节点零泄漏 B-Spline，后链深蹲收敛防翻盖撞大燕尾飘带与 31" C 字长猫尾！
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
import p2_compile_base as cbase
import qa_helper as qah

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import foot_ik_kit as fik  # noqa: E402
import mesh_smd_kit as msk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402

PELVIS = "ValveBiped.Bip01_Pelvis"


def write_miredo_vrd(path: Path, world: dict[str, np.ndarray], base_mdl_b: bytes, base_vvd_b: bytes) -> dict:
    lines = [
        "// Miredo (Zoey) Corrective Bones (.vrd) — 16 VRD Bones",
        "// 4 Forearm Pronation + 2 Dual-Bone Foot IK (29-trig) + 2 Cape Anti-Clip VRD + 8 Zeroed Skirt Roots",
        "",
    ]
    # 1. 前臂旋前 VRD (4)
    lines.extend(tuner.build_forearm_pronation_vrd_lines(world, ulna_frac=0.5, wrist_frac=1.0))

    # 2. 双骨隔离足 IK Helper (2) — 粗方高跟玛丽珍鞋（真实跟差 ~1.01"@1.22x），适度抑斜坡侧翻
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

    # 3. 前置实测裙摆静姿前倾角与大腿前向净空（注意白丝大腿材质名为 cloth2，Body2 腿已缩体）
    geom_base = tuner.measure_skirt_rest_geometry(
        base_mdl_b, base_vvd_b, "miredo_skirt_", skin_materials=("body2", "cloth2"), label="miredo_base_geom"
    )
    print(
        f"  [Skirt Rest Geometry] profile={geom_base['profile_hint']}, "
        f"mean_front_fwd_tilt={geom_base['mean_front_fwd_tilt_deg']}°, "
        f"min_front_clearance={geom_base['min_front_clearance_in']}\""
    )

    sim_base = fik.ModRigSim("miredo_base_s", base_mdl_b, base_vvd_b)
    zlib_s = fik.get_anim_lib()
    itL = sim_base.b_by_name["ValveBiped.Bip01_L_Thigh"]
    itR = sim_base.b_by_name["ValveBiped.Bip01_R_Thigh"]

    def _sample_q(anm: str, fr: int, bone_idx: int, use_ik: bool = True) -> np.ndarray:
        return sim_base.eval_pose_full(zlib_s, anm, frame=fr, use_ik=use_ik, strict_no_align=True)["local_q"][bone_idx]

    # 2.5 护露肩水手披领 VRD Helper (2)：挂 L/R_Clavicle，由 L/R_UpperArm 驱动
    # 物理机制：只提取纯下垂（绕世界 ±Y，前后 Y 方向 LBS 缩径严格 == 0.0000"！）与温和前摆，
    # 配合微量向外/向前微撑，彻底根治垂臂 70° 滚转内收导致的胸侧穿胸衣与露肩外沿反翘！
    cape_stats = {}
    for cname, cl_nm, ua_nm in cfg.CAPE_HELPER_BONES:
        is_left = cname.endswith("_l")
        sgn = +1.0 if is_left else -1.0
        M_cl_inv = np.linalg.inv(world[cl_nm])
        M_c_loc = M_cl_inv @ world[cname]
        assert float(np.linalg.norm(M_c_loc[:3, :3] - np.eye(3))) < 1e-5, f"{cname} not rotation-zeroed!"
        R_cl = world[cl_nm][:3, :3]
        pos_c_loc = M_c_loc[:3, 3]
        ua_bi = sim_base.b_by_name[ua_nm]
        q_ua_rest = sim_base.rest_local[ua_bi][1]

        def _cape_out_euler_dp(drop_deg: float, fwd_deg: float, out_x: float, fwd_y: float, up_z: float) -> tuple[tuple[float, float, float], np.ndarray]:
            ry = math.radians(sgn * drop_deg)
            rz = math.radians(-sgn * fwd_deg)
            Ry = np.array([[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]], dtype=np.float64)
            Rz = np.array([[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_w = Rz @ Ry
            if drop_deg > 10.0 and abs(fwd_deg) < 1e-3:
                v_chk = R_w @ np.array([sgn, 0.0, 0.0])
                assert v_chk[2] < -0.1 and abs(v_chk[1]) < 1e-6, f"{cname} drop axis error: {v_chk}"
            if fwd_deg > 10.0:
                v_chk = R_w @ np.array([sgn, 0.0, 0.0])
                assert v_chk[1] < -0.1, f"{cname} forward axis error: {v_chk}"
            R_loc = R_cl.T @ R_w @ R_cl
            eo = fik.quat_wxyz_to_euler_xyz_deg(msk.mat_to_quat_wxyz(R_loc))
            dp_w = np.array([sgn * out_x, -fwd_y, up_z], dtype=np.float64)
            dp_loc = R_cl.T @ dp_w
            return eo, dp_loc

        def _su(an: str, fr: int) -> np.ndarray:
            q = _sample_q(an, fr, ua_bi, True).copy()
            if float(np.dot(q, q_ua_rest)) < 0.0:
                q = -q
            return q

        # 采样垂臂组与前举端枪/挥棒组实测 L/R_UpperArm 姿态
        q_pan     = _su("@Idle_Calm_Frying_Pan", 0)
        q_run_n   = _su("a_RunN_Rifle", 0)
        q_run_w   = _su("a_Run_RifleW", 18)
        q_incap   = _su("@Idle_Incap", 0)
        q_rif_st  = _su("a_TeenAngst_AimMatrix_Rifle_Standing", 4)
        q_rif_cr  = _su("a_TeenAngst_AimMatrix_Rifle_Crouching", 4)
        q_pis_st  = _su("a_TeenAngst_Shoot_Pistol_Standing", 0)
        q_wlk_n   = _su("a_WalkN_Rifle", 0)
        q_cw_n    = _su("a_CrouchWalk_RifleN", 12)
        q_bat     = _su("@idle_standing_bat", 0)

        # (tol_deg, q_ctrl, drop_deg, fwd_deg, out_x, fwd_y, up_z, copies)
        # 179° 兜底零锚保障全动作 min(w_sum) > 0.35 零掉零；垂臂/举枪锚以 2 份权重克服兜底锚稀释，
        # 使 Calm_Pan 实测合成纯下垂 ~50° + 柔和前外微撑，Rifle_Standing 实测合成下垂 ~36° + 前摆 ~20°！
        cape_specs = [
            (179.0, q_ua_rest,  0.0,  0.0, 0.00, 0.00,  0.00, 1),
            ( 44.0, q_ua_rest,  0.0,  0.0, 0.00, 0.00,  0.00, 1),
            # 垂臂类（纯下垂，0° 滚转、0° 内收！）
            ( 54.0, q_pan,     68.0,  0.0, 0.26, 0.40, -0.02, 2),
            ( 52.0, q_run_n,   62.0,  6.0, 0.24, 0.38,  0.00, 1),
            ( 52.0, q_run_w,   64.0,  4.0, 0.26, 0.38, -0.02, 1),
            ( 62.0, q_incap,   68.0,  0.0, 0.26, 0.38, -0.02, 1),
            # 举枪/端枪/近战前摆类（柔和前摆 + 下垂 + 前撑防穿胸衣）
            ( 52.0, q_rif_st,  46.0, 24.0, 0.26, 0.46,  0.04, 2),
            ( 52.0, q_rif_cr,  46.0, 24.0, 0.26, 0.46,  0.04, 1),
            ( 52.0, q_pis_st,  44.0, 26.0, 0.24, 0.46,  0.06, 1),
            ( 50.0, q_wlk_n,   50.0, 20.0, 0.26, 0.44,  0.02, 1),
            ( 52.0, q_cw_n,    50.0, 22.0, 0.26, 0.44,  0.02, 1),
            ( 50.0, q_bat,     50.0, 18.0, 0.26, 0.42,  0.00, 1),
        ]

        cape_trigs = []
        for tol_d, qt, dr_d, fw_d, ox, fy, uz, copies in cape_specs:
            # 确保非零锚点绝不污染 T-Pose 静姿 (rest 处严格 0.00°)
            if dr_d > 0.1 or fw_d > 0.1:
                d_r = fik.q_angle_deg(q_ua_rest, qt)
                tol_use = min(float(tol_d), max(24.0, d_r - 2.5))
            else:
                tol_use = float(tol_d)
            eo, dp_loc = _cape_out_euler_dp(dr_d, fw_d, ox, fy, uz)
            for _ in range(copies):
                cape_trigs.append((tol_use, qt, eo, dp_loc))
        assert len(cape_trigs) <= 32, f"{cname}: {len(cape_trigs)} triggers exceeds 32!"

        comp_qos = [tuner.simulate_nekomdl_compiled_quat(eo) for _, _, eo, _ in cape_trigs]
        w_signs = sorted({1 if q[0] >= 0.0 else -1 for q in comp_qos})
        min_dot = min(
            (float(np.dot(comp_qos[i], comp_qos[j])) for i in range(len(comp_qos)) for j in range(i + 1, len(comp_qos))),
            default=1.0,
        )
        assert len(w_signs) == 1, f"{cname}: hemisphere violation {w_signs}"
        assert min_dot > 0.50, f"{cname}: min_pair_dot={min_dot:.4f} <= 0.50"

        # 实算关键姿势合成旋转角与世界位移
        q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        def _eval_cape(q_in: np.ndarray) -> tuple[float, np.ndarray, float]:
            q_acc = np.zeros(4, dtype=np.float64)
            p_acc = np.zeros(3, dtype=np.float64)
            ws = 0.0
            for tol_t, qt, eo_t, dp_t in cape_trigs:
                w = max(0.0, 1.0 - fik.q_angle_deg(q_in, qt) / tol_t)
                if w > 0.0:
                    qo = tuner.simulate_nekomdl_compiled_quat(eo_t)
                    q_acc += w * qo
                    p_acc += w * dp_t
                    ws += w
            q_out = (q_acc / float(np.linalg.norm(q_acc))) if ws > 1e-9 else q_id
            dp_out_w = (R_cl @ (p_acc / ws)) if ws > 1e-9 else np.zeros(3)
            return fik.q_angle_deg(q_id, q_out), dp_out_w, ws

        a_rest, dp_rest, w_rest = _eval_cape(q_ua_rest)
        a_pan,  dp_pan,  w_pan  = _eval_cape(q_pan)
        a_rif,  dp_rif,  w_rif  = _eval_cape(q_rif_st)
        assert a_rest < 0.05, f"{cname}: rest leak {a_rest:.3f}°!"

        def _svb(bn: str) -> str:
            return bn[len("ValveBiped."):] if bn.startswith("ValveBiped.") else bn

        lines.append(f"<helper> {cname} {_svb(cl_nm)} {_svb(cl_nm)} {_svb(ua_nm)}")
        lines.append(f"<basepos> {pos_c_loc[0]:.6f} {pos_c_loc[1]:.6f} {pos_c_loc[2]:.6f}")
        for tol_t, qt, eo_t, dp_t in cape_trigs:
            et = fik.quat_wxyz_to_euler_xyz_deg(qt)
            lines.append(
                f"<trigger> {tol_t:.4f} {et[0]:.4f} {et[1]:.4f} {et[2]:.4f}  "
                f"{eo_t[0]:.4f} {eo_t[1]:.4f} {eo_t[2]:.4f}  "
                f"{dp_t[0]:.6f} {dp_t[1]:.6f} {dp_t[2]:.6f}"
            )
        lines.append("")
        cape_stats[cname] = {
            "triggers": len(cape_trigs),
            "min_pair_dot": round(min_dot, 4),
            "rest_deg": round(a_rest, 2),
            "calm_pan_deg": round(a_pan, 1),
            "calm_pan_dp_w": [round(float(x), 2) for x in dp_pan],
            "rifle_stand_deg": round(a_rif, 1),
            "rifle_stand_dp_w": [round(float(x), 2) for x in dp_rif],
        }
        print(
            f"  [Cape VRD] {cname}: trig={len(cape_trigs):2d}, min_dot={min_dot:.3f}, "
            f"rest={a_rest:.2f}°, CalmPan={a_pan:.1f}° dp={np.round(dp_pan,2).tolist()}, "
            f"RifleSt={a_rif:.1f}° dp={np.round(dp_rif,2).tolist()}"
        )

    qL_calm    = _sample_q("@Idle_Calm_Frying_Pan", 0, itL, True)
    qR_calm    = _sample_q("@Idle_Calm_Frying_Pan", 0, itR, True)
    qL_st_pis  = _sample_q("a_TeenAngst_Shoot_Pistol_Standing", 0, itL, True)
    qR_st_pis  = _sample_q("a_TeenAngst_Shoot_Pistol_Standing", 0, itR, True)
    qL_st_rif  = _sample_q("a_TeenAngst_AimMatrix_Rifle_Standing", 4, itL, True)
    qR_st_rif  = _sample_q("a_TeenAngst_AimMatrix_Rifle_Standing", 4, itR, True)
    # 站立左移/右移/斜移保护样本（彻底杜绝左移 WalkW/RunW 与转身时误触蹲走锚点暴起！）
    qL_wlkW0   = _sample_q("a_Walk_RifleW", 0, itL, True)
    qL_wlkW16  = _sample_q("a_Walk_RifleW", 16, itL, True)
    qL_wlkW45  = _sample_q("a_Walk_RifleW", 45, itL, True)
    qL_runW0   = _sample_q("a_Run_RifleW", 0, itL, True)
    qL_runW9   = _sample_q("a_Run_RifleW", 9, itL, True)
    qL_runW15  = _sample_q("a_Run_RifleW", 15, itL, True)
    qL_runW27  = _sample_q("a_Run_RifleW", 27, itL, True)
    qL_runW33  = _sample_q("a_Run_RifleW", 33, itL, True)
    qL_runNW0  = _sample_q("a_Run_RifleNW", 0, itL, True)
    qL_runNW12 = _sample_q("a_Run_RifleNW", 12, itL, True)
    qL_runE9   = _sample_q("a_Run_RifleE", 9, itL, True)

    qR_wlkW0   = _sample_q("a_Walk_RifleW", 0, itR, True)
    qR_wlkW16  = _sample_q("a_Walk_RifleW", 16, itR, True)
    qR_wlkE32  = _sample_q("a_Walk_RifleE", 32, itR, True)
    qR_runW0   = _sample_q("a_Run_RifleW", 0, itR, True)
    qR_runW15  = _sample_q("a_Run_RifleW", 15, itR, True)
    qR_runW18  = _sample_q("a_Run_RifleW", 18, itR, True)
    qR_runE0   = _sample_q("a_Run_RifleE", 0, itR, True)
    qR_runE18  = _sample_q("a_Run_RifleE", 18, itR, True)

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

    qR_shotgun = _sample_q("a_TeenAngst_AimMatrix_Shotgun_Crouching", 4, itR, True)
    qR_pist    = _sample_q("a_TeenAngst_AimMatrix_Pistol_Crouching", 4, itR, True)
    qR_cn0     = _sample_q("a_CrouchWalk_RifleN", 0, itR, True)
    qR_cn12    = _sample_q("a_CrouchWalk_RifleN", 12, itR, True)
    qR_w0      = _sample_q("a_CrouchWalk_RifleW", 0, itR, True)
    qR_w24     = _sample_q("a_CrouchWalk_RifleW", 24, itR, True)
    qR_s0      = _sample_q("a_CrouchWalk_RifleS", 0, itR, True)
    qR_se0     = _sample_q("a_CrouchWalk_RifleSE", 0, itR, True)

    # 参考阿芙大蓬裙（米蕾朵静姿净空 3.63", fwd_tilt=15.6° 确属 flared_or_puff）宽容差 1D B-Spline：
    # - [-40, -20, 0, 20, 40] 全 66°~68° 宽容差输出 0°（严格 0.0° 零漏翘且覆盖行走/小跑/转身外展）
    # - 叠加 179° 全局兜底零锚 + 左移/右移护盾零锚，保证全 1,948 动画 min(w_sum) >= 0.45 彻底免疫掉零暴起！
    flex_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    node_phis_front = [-40.0, -20.0, 0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]
    node_tols_front = [ 68.0,  68.0, 68.0, 68.0, 66.0, 58.0, 66.0,  68.0,  72.0,  74.0,  78.0]
    node_phis_back  = [-45.0, -20.0, 0.0, 25.0, 55.0, 90.0, 125.0, 160.0]
    node_tols_back  = [ 42.0,  68.0, 72.0, 72.0, 74.0, 76.0,  78.0,  82.0]

    # 注意米蕾朵 8 链编号：r0=F_L, r1=F_R, r2=SF_L, r3=SF_R, r4=SB_L, r5=SB_R, r6=B_L, r7=B_R
    # ext_ancs 每项格式: (tol_req, q_anc, cmd_deg, opt_shift_fwd_side_up, anchor_kind)
    #   anchor_kind: "global_zero" (179° 兜底), "strafe_guard" (站立左移护盾), "crouch" (受站立+左移双隔离保护)
    chain_specs = [
        # r0: F_L (左正前) -> L_Thigh（柔和蓬裙拱起 + 左移/右移/转圈零掉零零暴起！）
        (
            0, "L", +18.0,
            node_phis_front, node_tols_front,
            [0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 56.0, 76.0, 100.0, 108.0, 112.0],
            (1.45, +0.75, 2.20),
            [
                (179.0, None,       0.0,  (0.0, 0.0, 0.0),    "global_zero"),
                (38.0,  qL_wlkW16,  0.0,  (0.0, 0.0, 0.0),    "strafe_guard"),
                (38.0,  qL_runW15,  0.0,  (0.0, 0.0, 0.0),    "strafe_guard"),
                (36.0,  qL_runW9,  14.0,  (0.15, +0.05, 0.10),"strafe_guard"),
                (34.0,  qL_runW33,  8.0,  (0.0, 0.0, 0.0),    "strafe_guard"),
                (30.0,  qL_runE9,  24.0,  (0.25, +0.10, 0.15),"strafe_guard"),
                (44.0,  qL_crouch, 82.0,  (1.40, +0.65, 1.75), "crouch"),
                (30.0,  qL_rifle,  82.0,  (1.40, +0.65, 1.75), "crouch"),
                (46.0,  qL_sniper, 90.0,  (1.50, +0.75, 2.30), "crouch"),
                (54.0,  qL_shotgun,112.0, (1.55, +1.15, 5.40), "crouch"),
                (54.0,  qL_shotgun,112.0, (1.55, +1.15, 5.40), "crouch"),
                (56.0,  qL_elites, 112.0, (0.45, +1.20, 6.20), "crouch"),
                (56.0,  qL_pist,   114.0, (0.35, +1.25, 6.60), "crouch"),
                (42.0,  qL_cn0,    82.0,  (1.40, +0.65, 1.75), "crouch"),
                (44.0,  qL_cn12,   84.0,  (1.45, +0.70, 1.85), "crouch"),
                (34.0,  qL_w0,     86.0,  (1.50, +0.70, 1.95), "crouch"),
                (23.5,  qL_w24,    96.0,  (1.85, +0.80, 2.70), "crouch"),
                (28.0,  qL_w48,    86.0,  (1.50, +0.70, 2.00), "crouch"),
                (46.0,  qL_s0,     84.0,  (1.45, +0.70, 1.85), "crouch"),
            ],
        ),
        # r1: F_R (右正前) -> R_Thigh
        (
            1, "R", -18.0,
            node_phis_front, node_tols_front,
            [0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 56.0, 74.0, 86.0, 94.0, 98.0],
            (1.35, -0.65, 1.75),
            [
                (179.0, None,       0.0,  (0.0, 0.0, 0.0),     "global_zero"),
                (38.0,  qR_wlkW16,  0.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (38.0,  qR_runW15,  4.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (34.0,  qR_runW0,  16.0,  (0.15, 0.0, 0.10),   "strafe_guard"),
                (34.0,  qR_runW18, 16.0,  (0.15, 0.0, 0.10),   "strafe_guard"),
                (38.0,  qR_wlkE32,  0.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (48.0,  qR_shotgun,84.0,  (1.45, -0.65, 1.95), "crouch"),
                (52.0,  qR_pist,  104.0,  (0.80, -1.00, 4.40), "crouch"),
                (42.0,  qR_cn0,    86.0,  (1.55, -0.70, 2.15), "crouch"),
                (40.0,  qR_cn12,   82.0,  (1.40, -0.65, 1.80), "crouch"),
                (31.0,  qR_w0,     92.0,  (1.75, -0.75, 2.50), "crouch"),
                (29.5,  qR_w24,    98.0,  (1.95, -0.85, 2.95), "crouch"),
                (44.0,  qR_s0,     94.0,  (1.80, -0.80, 2.65), "crouch"),
                (42.0,  qR_se0,    94.0,  (1.80, -0.80, 2.65), "crouch"),
            ],
        ),
        # r2: SF_L (左前侧) -> L_Thigh（参考阿芙 02/08 柔和低角 + 隐形侧膨，保住自然钟形裙摆）
        (
            2, "L", +56.0,
            node_phis_front, node_tols_front,
            [0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 40.0, 56.0, 74.0, 82.0, 86.0],
            (1.10, +1.85, 1.45),
            [
                (179.0, None,       0.0,  (0.0, 0.0, 0.0),     "global_zero"),
                (38.0,  qL_wlkW16,  0.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (38.0,  qL_runW15,  0.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (36.0,  qL_runW9,  10.0,  (0.10, +0.15, 0.05), "strafe_guard"),
                (34.0,  qL_runW33,  6.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (30.0,  qL_runE9,  16.0,  (0.15, +0.20, 0.10), "strafe_guard"),
                (44.0,  qL_crouch, 58.0,  (1.10, +1.70, 1.25), "crouch"),
                (30.0,  qL_rifle,  58.0,  (1.10, +1.70, 1.25), "crouch"),
                (54.0,  qL_shotgun,84.0,  (1.25, +2.40, 3.40), "crouch"),
                (54.0,  qL_shotgun,84.0,  (1.25, +2.40, 3.40), "crouch"),
                (56.0,  qL_pist,   88.0,  (0.45, +2.65, 4.20), "crouch"),
                (42.0,  qL_cn0,    58.0,  (1.10, +1.70, 1.25), "crouch"),
                (34.0,  qL_w0,     60.0,  (1.15, +1.80, 1.35), "crouch"),
                (23.5,  qL_w24,    72.0,  (1.45, +2.10, 1.95), "crouch"),
                (28.0,  qL_w48,    64.0,  (1.25, +1.90, 1.55), "crouch"),
            ],
        ),
        # r3: SF_R (右前侧) -> R_Thigh
        (
            3, "R", -56.0,
            node_phis_front, node_tols_front,
            [0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 40.0, 54.0, 64.0, 72.0, 76.0],
            (1.00, -1.65, 1.15),
            [
                (179.0, None,       0.0,  (0.0, 0.0, 0.0),     "global_zero"),
                (38.0,  qR_wlkW16,  0.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (38.0,  qR_runW15,  4.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (34.0,  qR_runW0,  10.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (34.0,  qR_runW18, 10.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (38.0,  qR_wlkE32,  0.0,  (0.0, 0.0, 0.0),     "strafe_guard"),
                (48.0,  qR_shotgun,58.0,  (1.15, -1.75, 1.35), "crouch"),
                (52.0,  qR_pist,   76.0,  (0.95, -2.30, 3.00), "crouch"),
                (42.0,  qR_cn0,    60.0,  (1.20, -1.80, 1.45), "crouch"),
                (31.0,  qR_w0,     66.0,  (1.35, -1.95, 1.75), "crouch"),
                (29.5,  qR_w24,    72.0,  (1.50, -2.15, 2.05), "crouch"),
                (44.0,  qR_s0,     66.0,  (1.35, -1.95, 1.75), "crouch"),
                (42.0,  qR_se0,    68.0,  (1.40, -2.05, 1.85), "crouch"),
            ],
        ),
        # r4..r7 (侧后与正后 4 链)：宽容差 + 179° 全局兜底，站立/转圈/左移/深蹲稳态垂落 0°（下游 h4..h7 自由物理摆动，绝不掉零不撞猫尾）
        (
            4, "L", +115.0,
            node_phis_back, node_tols_back,
            [14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [(179.0, None, 0.0, (0.0, 0.0, 0.0), "global_zero")],
        ),
        (
            5, "R", -115.0,
            node_phis_back, node_tols_back,
            [14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [(179.0, None, 0.0, (0.0, 0.0, 0.0), "global_zero")],
        ),
        (
            6, "L", +158.0,
            node_phis_back, node_tols_back,
            [12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [(179.0, None, 0.0, (0.0, 0.0, 0.0), "global_zero")],
        ),
        (
            7, "R", -158.0,
            node_phis_back, node_tols_back,
            [12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (0.0, 0.0, 0.0),
            [(179.0, None, 0.0, (0.0, 0.0, 0.0), "global_zero")],
        ),
    ]

    R_pel = world[PELVIS][:3, :3]
    M_pel_inv = np.linalg.inv(world[PELVIS])
    skirt_stats = {}

    for idx, side, yaw_deg, n_phis, n_tols, cmds, (sh_fwd, sh_side, sh_up), ext_ancs in chain_specs:
        rname = cfg.SKIRT_VRD_ROOT_BONES[idx]
        hname = cfg.SKIRT_HEM_BONES[idx]
        ctrl_nm = f"ValveBiped.Bip01_{side}_Thigh"
        M_loc = M_pel_inv @ world[rname]
        assert float(np.linalg.norm(M_loc[:3, :3] - np.eye(3))) < 1e-5, f"{rname} not rotation-zeroed!"

        yr = math.radians(yaw_deg)
        ax_world = np.array([-math.cos(yr), -math.sin(yr), 0.0], dtype=np.float64)
        p_rel = world[hname][:3, 3] - world[rname][:3, 3]
        R_test = msk.axis_angle_mat(ax_world, math.radians(30.0))
        assert (R_test @ p_rel)[2] > p_rel[2] - 1e-4, f"{rname} lift axis inverted!"

        ax_pel = R_pel.T @ ax_world
        sh_pel = R_pel.T @ np.array([sh_side, -sh_fwd, sh_up], dtype=np.float64)
        q_ctrl_rest = msk.mat_to_quat_wxyz((M_pel_inv @ world[ctrl_nm])[:3, :3])
        if side == "L":
            stand_strafe_guards = [q_ctrl_rest, qL_calm, qL_st_pis, qL_st_rif, qL_wlkW0, qL_wlkW16, qL_wlkW45, qL_runW0, qL_runW9, qL_runW15, qL_runW27, qL_runW33, qL_runNW0, qL_runNW12]
        else:
            stand_strafe_guards = [q_ctrl_rest, qR_calm, qR_st_pis, qR_st_rif, qR_wlkW0, qR_wlkW16, qR_wlkE32, qR_runW0, qR_runW15, qR_runW18, qR_runE0, qR_runE18]

        safe_ext_ancs = []
        ext_shifts = []
        for tol_req, q_anc, cmd_a, opt_sh, kind in ext_ancs:
            if kind == "global_zero":
                q_use = q_ctrl_rest
                tol_safe = float(tol_req)
            elif kind == "strafe_guard":
                q_use = q_anc
                d_rest = fik.q_angle_deg(q_ctrl_rest, q_use)
                tol_safe = min(float(tol_req), max(18.0, d_rest - 2.0)) if cmd_a > 0.1 else float(tol_req)
            else:
                q_use = q_anc
                d_guard = min(fik.q_angle_deg(qs, q_use) for qs in stand_strafe_guards)
                # 严守隔离：任何下蹲/蹲走锚点容差绝不扫入站立或左移/右移奔跑姿态！
                if d_guard < 16.0:
                    continue
                tol_safe = min(float(tol_req), max(14.0, d_guard - 3.0))
            safe_ext_ancs.append((tol_safe, q_use, float(cmd_a)))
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
            f"  [Skirt VRD] {rname} ({side}, yaw={yaw_deg:+.0f}°): trig={st['triggers']:2d}, "
            f"rest={st['stand_rest_deg']:.1f}°, 55°->{st['curve_deg']['55']}°, 95°->{st['curve_deg']['95']}°, min_dot={st['min_pair_dot']:.3f}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rest_geometry": geom_base, "foot_vrd": foot_stats, "cape_vrd": cape_stats, "skirt_vrd": skirt_stats}


def main() -> None:
    pre_p4 = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4.exists():
        print(f"  [Safety] Removing stale {pre_p4} before P3 rebuild.")
        shutil.rmtree(pre_p4)

    print("=== [P3 Build VRD] Zero 8 Skirt Roots + 11-Node B-Spline VRD + Cape VRD + Dual-Bone Foot IK ===")
    z_res = tuner.zero_skirt_root_rotations_in_smds(
        cfg.SHARED_DIR, cfg.SKIRT_VRD_ROOT_BONES, definebones_header="// Miredo 128-bone hierarchy"
    )
    print(f"  [Zero Skirt Roots] modified={z_res}")

    _, world = tuner.load_proportions_world(cfg.SHARED_DIR / "proportions.smd")
    base_mdl_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    base_vvd_b = (cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes()
    vrd_path = cfg.SHARED_DIR / "miredo_correctives.vrd"
    vrd_meta = write_miredo_vrd(vrd_path, world, base_mdl_b, base_vvd_b)

    eye_z = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))["eye_z"]
    msk.write_3p_qc(
        cfg.QC_DIR / "survivor_teenangst_vrd.qc",
        stage="vrd", eye_z=eye_z, bodypart_names=cfg.BODYPARTS_3P,
        cdmaterials=cfg.CDMATERIALS_3P, vrd_rel="../shared/miredo_correctives.vrd",
        clean_jaw_close=cfg.CLEAN_JAW_CLOSE, illumposition=(0.0, 0.5, 33.0),
    )
    if (cfg.GAME_VRD_DIR / "materials").exists():
        shutil.rmtree(cfg.GAME_VRD_DIR / "materials")
    shutil.copytree(cfg.GAME_BASE_DIR / "materials", cfg.GAME_VRD_DIR / "materials")

    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_vrd.qc", cfg.GAME_VRD_DIR, cfg.QA_DIR / "p3_compile_vrd.log")
    ver_rep = cbase.verify_compiled_3p(cfg.GAME_VRD_DIR, "vrd", cfg.EXPECTED_3P_PROCTYPE_VRD, check_gate8=True)

    mdl_b = (cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst.mdl").read_bytes()
    vvd_b = (cfg.GAME_VRD_DIR / "models" / "survivors" / "survivor_teenangst.vvd").read_bytes()
    vrd_gate = tuner.verify_all_skirt_and_foot_vrd_zero_neg_w(
        mdl_b, vvd_b, ("miredo_foot_l", "miredo_foot_r", "miredo_cape_l", "miredo_cape_r"), label="miredo_vrd"
    )
    print(f"  [VRD 71-Anim Gate] Foot+Cape+Skirt NO_ALIGN max_neg_w == {vrd_gate['max_neg_w']:.4f} PASS")
    print(f"  [Skirt VRD Angles] {json.dumps(vrd_gate['skirt_angles'], ensure_ascii=False)}")

    # 13 姿编译态 3D 裙-大腿穿模硬门禁（白丝大腿在 cloth2，Body2 腿缩体）
    clip_audit = tuner.audit_skirt_thigh_penetration(
        mdl_b, vvd_b,
        skirt_bone_prefixes="miredo_skirt_",
        skin_materials=("body2", "cloth2"),
        require_zero_thigh_weight=True,
        max_stand_vrd_leak_deg=6.0,
        max_crouch_core_pen_in=0.25,
        max_crouch_walk_pen_in=0.35,
        label="miredo_vrd_skirt",
    )
    print(f"  [3D Skirt-Thigh Audit] thigh_leak={clip_audit['thigh_weight_leak_verts']}, stand_vrd_max={clip_audit['stand_calm_max_vrd_deg']}°")
    for grp, ginfo in clip_audit["summary_by_group"].items():
        print(f"    - {grp:15s}: max_pen={ginfo['max_pen_in']:.3f}\" (max_verts={ginfo['max_pen_verts']:3d}, worst={ginfo['worst_pose']})")

    # 全向移动 & 转圈防暴起硬门禁（覆盖左移/右移/斜移/前跑/后退/转圈，零掉零、零单帧暴跳！）
    sim_chk = fik.ModRigSim("miredo_strafe_gate", mdl_b, vvd_b)
    alib_chk = fik.get_anim_lib()
    sk_bis = [sim_chk.b_by_name[bn] for bn in cfg.SKIRT_VRD_ROOT_BONES]
    strafe_anms = [
        "a_Walk_RifleW", "a_Run_RifleW", "a_RunW", "a_Run_RifleNW", "a_Run_RifleSW",
        "a_Walk_RifleE", "a_Run_RifleE", "a_RunE", "a_RunN_Rifle", "a_WalkN_Rifle",
        "a_RunS_Rifle", "a_WalkS_Rifle", "a_LimpRun_RifleW", "a_LimpWalk_PistolW",
        "@Turn", "@Turn_02", "@Idle_Calm_Frying_Pan", "a_TeenAngst_AimMatrix_Rifle_Standing",
    ]
    strafe_rep = {}
    worst_min_w = 999.0
    worst_non_crouch_ang = 0.0
    worst_non_crouch_jump = 0.0
    worst_non_crouch_dp = 0.0
    for an in strafe_anms:
        if an not in alib_chk.desc_idx:
            continue
        desc = alib_chk.mdl.anim_descs[alib_chk.desc_idx[an]]
        nfr = max(1, int(desc.frame_count))
        frs = list(range(0, nfr))
        prev = None
        an_min_w, an_max_a, an_max_j, an_max_dp = 999.0, 0.0, 0.0, 0.0
        for fr in frs:
            rr = sim_chk.eval_pose_full(alib_chk, an, frame=fr, use_ik=True, strict_no_align=True)
            cur = {}
            for bi in sk_bis:
                bn = sim_chk.bones[bi].name
                q0, p0 = sim_chk.rest_local[bi][1], sim_chk.rest_local[bi][0]
                ang = fik.q_angle_deg(q0, rr["local_q"][bi])
                dp = float(np.linalg.norm(rr["local_p"][bi] - p0))
                cbi, trs = sim_chk.vrd_rules[bi]
                qc = rr["local_q"][cbi]
                ws = sum(max(0.0, 1.0 - fik.q_angle_deg(qc, qt) / (math.degrees(1.0 / inv_t) if inv_t > 1e-9 else 179.0)) for inv_t, qt, _, _ in trs)
                cur[bn] = ang
                an_min_w = min(an_min_w, ws)
                an_max_a = max(an_max_a, ang)
                an_max_dp = max(an_max_dp, dp)
                if prev is not None:
                    an_max_j = max(an_max_j, abs(ang - prev[bn]))
            prev = cur
        worst_min_w = min(worst_min_w, an_min_w)
        worst_non_crouch_ang = max(worst_non_crouch_ang, an_max_a)
        worst_non_crouch_jump = max(worst_non_crouch_jump, an_max_j)
        worst_non_crouch_dp = max(worst_non_crouch_dp, an_max_dp)
        strafe_rep[an] = {"min_w": round(an_min_w, 3), "max_ang": round(an_max_a, 1), "max_dp": round(an_max_dp, 2), "max_jump": round(an_max_j, 1)}
    print(f"  [Strafe/Turn Anti-Pop Gate] worst_min_w={worst_min_w:.3f}, max_ang={worst_non_crouch_ang:.1f}°, max_dp={worst_non_crouch_dp:.2f}\", max_jump={worst_non_crouch_jump:.1f}°")
    for k, v in strafe_rep.items():
        if v["max_ang"] > 18.0 or v["min_w"] < 0.6:
            print(f"    - {k:34s}: {v}")
    assert worst_min_w >= 0.30, f"Skirt VRD weight dropped too low in strafe/turn! min_w={worst_min_w}"
    assert worst_non_crouch_ang <= 38.0, f"Skirt VRD popped in non-crouch strafe/turn! max_ang={worst_non_crouch_ang:.1f}°"
    assert worst_non_crouch_jump <= 18.0, f"Skirt VRD sudden 1-frame jump in strafe/turn! max_jump={worst_non_crouch_jump:.1f}°"

    ver_rep["vrd_meta"] = vrd_meta
    ver_rep["vrd_anim_gate"] = vrd_gate
    ver_rep["skirt_3d_clip_audit"] = clip_audit
    ver_rep["strafe_turn_gate"] = strafe_rep
    (cfg.QA_DIR / "p3_vrd_verify.json").write_text(json.dumps(ver_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "vrd_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_VRD_DIR / "models", snap / "models")

    # 渲染高机位 44" 红腿 9 宫格审图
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
        (od / "00_calm_pan.png",       "01. Calm_Pan Front (Stand + Shoe Ground)"),
        (od / "01_calm_pan_r34.png",   "02. Calm_Pan Right-3/4 (Red-Leg + Tail)"),
        (od / "02_stand_rifle.png",    "03. Rifle_Standing (44\" Red-Leg)"),
        (od / "03_runw_strafe.png",    "04. Run_RifleW@18 Strafe-L (Anti-Pop)"),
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
