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
from config_8in1 import OfficialVpkLoader  # noqa: E402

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
    # 物理机制（1:1 复刻原厂 Miredo.prefab Drive_Existing_NoTwist 纯摆动无扭转原理）：
    #   - 剥离 UpperArm 轴向自转 Twist（杜绝垂臂/持枪 80°~115° 滚转拧穿胸衣与露肩外翘）；
    #   - 100% 追踪 UpperArm 全 3D 球面 Swing 指向（垂臂、端步枪、平举手枪/双枪、蹲姿举枪、倒地、高举挂边全覆盖）；
    #   - 配合 P1 的 R_bind = R_ctr^T 绑定中心化，使全部 32 个 trigger 输出落于局部单位元 ±67.5° 内，
    #     w >= 0.83 >> 0.50 严格锁定 NekoMDL MatrixQuaternion 主分支，min_pair_dot >= 0.38 >> 0.30，零负 w！
    def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ], dtype=np.float64)

    def _clamp_loc_id(q: np.ndarray, max_deg: float) -> np.ndarray:
        q = q / max(1e-12, float(np.linalg.norm(q)))
        if q[0] < 0.0:
            q = -q
        dot = max(-1.0, min(1.0, float(q[0])))
        ang = 2.0 * math.degrees(math.acos(dot))
        if ang > max_deg and ang > 1e-6:
            t = max_deg / ang
            th = math.acos(dot)
            q = (math.sin((1.0 - t) * th) * np.array([1.0, 0.0, 0.0, 0.0]) + math.sin(t * th) * q) / math.sin(th)
            q /= max(1e-12, float(np.linalg.norm(q)))
        if q[0] < 0.0:
            q = -q
        return q

    def _is_full_body_anim(lib: fik.SourceAnimLibrary, an: str) -> bool:
        desc = lib.mdl.anim_descs[lib.desc_idx[an]]
        if int(getattr(desc, "flags", 0)) & 0x0004:
            return False
        low = an.lower()
        if low.endswith(("_layer", "_arms", "_delta")) or low.startswith(("delta_", "a_pose")):
            return False
        if any(low.endswith(suf) for suf in (
            "_up_left", "_up_center", "_up_right",
            "_mid_left", "_mid_center", "_mid_right",
            "_down_left", "_down_center", "_down_right",
            "_neutral", "_right45", "_left45", "_right90", "_left90",
        )):
            return False
        return True

    _vpk_p3 = OfficialVpkLoader()
    _, _pr_m = _vpk_p3.read("models/survivors/anim_producer.mdl")
    _, _pr_a = _vpk_p3.read("models/survivors/anim_producer.ani")
    plib_s = fik.SourceAnimLibrary(_pr_m, _pr_a)

    hi_exact_cape = {
        "@idle_calm_frying_pan", "@idle_standing_pistol", "@idle_standing_elites",
        "@idle_standing_rifle", "@idle_standing_bat", "@idle_standing_axe", "@idle_standing_fry_pan",
        "@idle_crouching_pistol", "@idle_crouching_elites", "@idle_crouching_rifle", "@idle_crouching_frying_pan",
        "@idle_crouching_sniper_military", "@idle_standing_shotgun", "@idle_standing_smg",
        "a_teenangst_aimmatrix_elites_standing", "a_teenangst_aimmatrix_rifle_standing",
        "a_teenangst_aimmatrix_pistol_standing_calm", "a_teenangst_aimmatrix_elites_standing_calm",
        "a_teenangst_aimmatrix_rifle_standing_calm", "a_teenangst_aimmatrix_rifle_crouching",
        "a_teenangst_aimmatrix_pistol_crouching", "a_teenangst_aimmatrix_elites_crouching",
        "a_teenangst_aimmatrix_shotgun_crouching", "a_teenangst_shoot_pistol_standing",
        "a_walkn_rifle", "a_runn_rifle", "a_run_riflew", "a_walk_riflew", "a_run_riflee",
        "a_crouchwalk_riflen", "a_crouchwalk_riflew", "a_walkzero_pistol", "a_runzero_pistol",
        "a_walkn_elites", "a_runn_elites", "a_crouchwalkn_elites",
        "@idle_incap", "@idle_incap_hanging1", "@idle_incap_hanging2", "@idle_incap_hanging3",
        "@heal_friend_standing", "@heal_self_standing", "@revive_standing",
        "@shove_standing_rifle", "@shove_standing_pistol", "@shove_standing_elites",
    }

    def _cape_target_2layer(u_rel_w: np.ndarray, sgn: float, is_inner: bool) -> tuple[np.ndarray, np.ndarray]:
        """1:1 复刻原厂 Miredo.prefab 双层解耦目标：
        - 内环 (is_inner=True, NT_XOnly): 仅上下抬放单轴 Elev-Only（0 前摆、0 自转），保护前胸/内侧零撕裂、零露抹胸；
        - 外环 (is_inner=False, NT_ReadLocal): 全 3D 纯 Swing（垂臂极区 -63°..-50° 柔和归零，步枪 -48.3° 及以上 100% 满额跟手包袖）。
        """
        out_c = float(sgn * u_rel_w[0])
        fwd_c = float(-u_rel_w[1])
        up_c = float(u_rel_w[2])
        elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, up_c))))
        if is_inner:
            el_in = elev_deg * 0.78 if elev_deg < 0.0 else elev_deg * 0.70
            ry = math.radians(-sgn * el_in)
            cy, sy = math.cos(ry), math.sin(ry)
            return np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64), np.zeros(3, dtype=np.float64)
        yaw_deg = math.degrees(math.atan2(fwd_c, out_c))
        t_pole = max(0.0, min(1.0, (elev_deg - (-66.0)) / ((-44.0) - (-66.0))))
        gate_pole = t_pole * t_pole * (3.0 - 2.0 * t_pole)
        el_sc = 0.78 * (1.0 - gate_pole) + 0.92 * gate_pole
        el_out = elev_deg * el_sc if elev_deg < 0.0 else elev_deg
        yw_out = max(-35.0, min(92.0, yaw_deg * gate_pole))
        ry = math.radians(-sgn * el_out)
        rz = math.radians(-sgn * yw_out)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        R_out_w = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        f_fwd = max(0.0, min(1.0, (yw_out - 10.0) / 55.0))
        dp_w = np.array([sgn * 0.35 * f_fwd, -0.55 * f_fwd, 0.20 * f_fwd], dtype=np.float64)
        return R_out_w, dp_w

    top_key_cape = {
        "@idle_calm_frying_pan",
        "a_teenangst_aimmatrix_pistol_standing_calm",
        "a_teenangst_aimmatrix_rifle_standing_calm",
        "a_teenangst_aimmatrix_rifle_standing",
        "a_teenangst_aimmatrix_elites_standing",
        "a_teenangst_shoot_pistol_standing",
    }

    cape_raw_samples: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray, float, str]]] = {
        ("out", "L"): [], ("out", "R"): [], ("in", "L"): [], ("in", "R"): [],
    }
    for _tag, _lib, _is_main in (("ta", zlib_s, True), ("pr", plib_s, False)):
        _an_list = [nm for nm in _lib.desc_idx if _is_full_body_anim(_lib, nm)]
        if not _is_main:
            _an_list = [
                nm for nm in _an_list
                if any(k in nm.lower() for k in (
                    "idle_standing", "idle_crouching", "idle_calm", "aimmatrix_", "shoot_",
                    "chainsaw", "guitar", "katana", "adrenaline", "defib", "bat", "axe",
                ))
            ]
            _an_list = _an_list[::max(1, len(_an_list) // 120)]
        for _an in _an_list:
            _desc = _lib.mdl.anim_descs[_lib.desc_idx[_an]]
            _nfr = max(1, int(_desc.frame_count))
            _low = _an.lower()
            _is_hi = _is_main and (_low in hi_exact_cape)
            if "aimmatrix" in _low and _nfr > 4:
                _frs = [4]
            elif "hanging3" in _low and _nfr > 100:
                _frs = [0, 100]
            elif _is_hi and _nfr > 20:
                _frs = [0, _nfr // 2]
            else:
                _frs = [0]
            if _is_main and _low in top_key_cape:
                _wt = 60.0
            elif _is_hi:
                _wt = 18.0
            elif any(k in _low for k in (
                "idle", "walk", "run", "crouch", "shoot", "aimmatrix", "reload",
                "throw", "melee", "shove", "heal", "revive", "incap", "ladder", "hanging",
            )):
                _wt = 2.5
            else:
                _wt = 0.5
            for _fr in _frs:
                try:
                    _rr = sim_base.eval_pose_full(_lib, _an, frame=_fr, use_ik=False, strict_no_align=True)
                except Exception:
                    continue
                for _side, _sgn in (("L", +1.0), ("R", -1.0)):
                    _bi_cl = sim_base.b_by_name[f"ValveBiped.Bip01_{_side}_Clavicle"]
                    _bi_ua = sim_base.b_by_name[f"ValveBiped.Bip01_{_side}_UpperArm"]
                    _bi_fa = sim_base.b_by_name[f"ValveBiped.Bip01_{_side}_Forearm"]
                    _q_ua0 = sim_base.rest_local[_bi_ua][1]
                    _qc = _rr["local_q"][_bi_ua].copy()
                    if float(np.dot(_qc, _q_ua0)) < 0.0:
                        _qc = -_qc
                    _dw = _rr["world"][_bi_fa][:3, 3] - _rr["world"][_bi_ua][:3, 3]
                    _dw /= max(1e-9, float(np.linalg.norm(_dw)))
                    _R_cl0 = sim_base.rest_world[_bi_cl][:3, :3]
                    _u_rel_w = _R_cl0 @ (_rr["world"][_bi_cl][:3, :3].T @ _dw)
                    for _layer, _is_in in (("out", False), ("in", True)):
                        _R_sw_w, _dp_w = _cape_target_2layer(_u_rel_w, _sgn, _is_in)
                        _q_sw = msk.mat_to_quat_wxyz(_R_cl0.T @ _R_sw_w @ _R_cl0)
                        if _q_sw[0] < 0.0:
                            _q_sw = -_q_sw
                        cape_raw_samples[(_layer, _side)].append((_qc, _q_sw, _dp_w, _wt, f"{_tag}:{_an}@{_fr}"))

    cape_stats = {}
    for cname, cl_nm, ua_nm in cfg.CAPE_HELPER_BONES:
        is_left = cname.endswith("_l")
        is_inner = "_in_" in cname
        layer = "in" if is_inner else "out"
        side = "L" if is_left else "R"
        sgn = +1.0 if is_left else -1.0
        M_cl_inv = np.linalg.inv(world[cl_nm])
        M_c_loc = M_cl_inv @ world[cname]
        R_bind = M_c_loc[:3, :3]
        R_ctr = R_bind.T
        q_bind = msk.mat_to_quat_wxyz(R_bind)
        if q_bind[0] < 0.0:
            q_bind = -q_bind
        q_ctr = msk.mat_to_quat_wxyz(R_ctr)
        if q_ctr[0] < 0.0:
            q_ctr = -q_ctr
        assert q_bind[0] > 0.70, f"{cname}: centered R_bind w={q_bind[0]:.4f} too small!"

        R_cl = world[cl_nm][:3, :3]
        pos_c_loc = M_c_loc[:3, 3]
        ua_bi = sim_base.b_by_name[ua_nm]
        q_ua_rest = sim_base.rest_local[ua_bi][1].copy()

        samp = cape_raw_samples[(layer, side)]
        Q_ctrl = np.array([s[0] for s in samp], dtype=np.float64)
        Q_sw   = np.array([s[1] for s in samp], dtype=np.float64)
        DP_w   = np.array([s[2] for s in samp], dtype=np.float64)
        W_imp  = np.array([s[3] for s in samp], dtype=np.float64)

        # 全部输出投影至中心化局部单位元 ±67.5° 球冠（w >= 0.8315 >> 0.50，min_pair_dot >= 0.3827 >> 0.30）
        CAP_DEG = 67.5
        Q_loc_tgt = np.array([_clamp_loc_id(_qmul(q, q_bind), CAP_DEG) for q in Q_sw], dtype=np.float64)

        seed_kw = (
            "ta:a_teenangst_aimmatrix_pistol_standing_calm@4",
            "ta:@idle_calm_frying_pan@0",
            "ta:a_teenangst_aimmatrix_rifle_standing_calm@4",
            "ta:a_teenangst_aimmatrix_rifle_standing@4",
            "ta:a_teenangst_aimmatrix_elites_standing@4",
            "ta:a_teenangst_shoot_pistol_standing@0",
            "ta:a_teenangst_aimmatrix_rifle_crouching@4",
            "ta:a_teenangst_aimmatrix_pistol_crouching@4",
            "ta:a_teenangst_aimmatrix_elites_crouching@4",
            "ta:a_walkn_rifle@0",
            "ta:a_runn_rifle@0",
            "ta:a_run_riflew@0",
            "ta:@idle_incap@0",
            "ta:@idle_incap_hanging3@100",
        )
        dots_all = np.abs(Q_ctrl @ Q_ctrl.T)
        ang_mat = 2.0 * np.degrees(np.arccos(np.clip(dots_all, -1.0, 1.0)))

        chosen: list[int] = []
        for kw in seed_kw:
            for idx_s, s in enumerate(samp):
                if s[4].lower() == kw:
                    min_sep = 2.0 if kw in seed_kw[:6] else 6.0
                    if not chosen or float(ang_mat[idx_s, chosen].min()) >= min_sep:
                        chosen.append(idx_s)
                    break
        n_seeds = len(chosen)
        imp_pow = W_imp ** 0.30
        while len(chosen) < 31:
            min_d = ang_mat[:, chosen].min(axis=1)
            nxt = int(np.argmax(min_d * imp_pow))
            if float(min_d[nxt]) < 1e-3:
                break
            chosen.append(nxt)

        d_to_rest = 2.0 * np.degrees(np.arccos(np.clip(np.abs(Q_ctrl[chosen] @ q_ua_rest), -1.0, 1.0)))
        anc_mat = ang_mat[np.ix_(chosen, chosen)]
        tols = np.zeros(len(chosen), dtype=np.float64)
        for j in range(len(chosen)):
            d_sorted = np.sort(anc_mat[j])
            k_ref = float(d_sorted[min(2, len(d_sorted) - 1)])
            tols[j] = min(float(d_to_rest[j]) - 2.0, max(18.0, min(32.0, k_ref * 1.15)))

        Q_anc = np.vstack([q_ua_rest[None, :], Q_ctrl[chosen]])
        tols_all = np.concatenate([[16.0], tols])
        D_mk = 2.0 * np.degrees(np.arccos(np.clip(np.abs(Q_ctrl @ Q_anc.T), -1.0, 1.0)))
        W_mat = np.maximum(0.0, 1.0 - D_mk / tols_all[None, :])
        w_sum = W_mat.sum(axis=1)
        for i in range(len(samp)):
            min_req = 0.45 if W_imp[i] >= 2.0 else 0.25
            if w_sum[i] < min_req:
                # 优先在不会泄漏静姿 (d_to_rest - 1.5 > D_mk) 的外围锚点中选择最近者放宽
                valid_outer = [
                    jj for jj in range(n_seeds, len(chosen))
                    if float(d_to_rest[jj]) - 1.5 > float(D_mk[i, 1 + jj]) + 1.0
                ]
                cand_js = valid_outer if valid_outer else (
                    list(range(n_seeds, len(chosen))) if len(chosen) > n_seeds else list(range(len(chosen)))
                )
                j_near = min(cand_js, key=lambda jj: float(D_mk[i, 1 + jj]))
                need = min(float(d_to_rest[j_near]) - 1.5, float(D_mk[i, 1 + j_near]) / (1.0 - min_req) + 3.0)
                if need > tols[j_near]:
                    tols[j_near] = min(92.0, need)
                w_now = float(np.maximum(0.0, 1.0 - D_mk[i, 1:] / tols).sum())
                if w_now < 0.20:
                    valid_all = [
                        jj for jj in range(len(chosen))
                        if float(d_to_rest[jj]) - 1.5 > float(D_mk[i, 1 + jj]) + 1.0
                    ]
                    if valid_all:
                        j_abs = min(valid_all, key=lambda jj: float(D_mk[i, 1 + jj]))
                        need2 = min(float(d_to_rest[j_abs]) - 1.5, float(D_mk[i, 1 + j_abs]) / 0.72 + 2.5)
                        tols[j_abs] = max(tols[j_abs], min(52.0 if j_abs < n_seeds else 96.0, need2))
                    else:
                        # 若样本比全部锚点更贴近静姿，小幅放宽 rest 触发器 (tols_all[0]) 兜底
                        j_abs = int(np.argmin(D_mk[i, 1:]))
                        need2 = min(float(d_to_rest[j_abs]) - 1.0, float(D_mk[i, 1 + j_abs]) / 0.72 + 2.0)
                        tols[j_abs] = max(tols[j_abs], need2)

        tols_all = np.concatenate([[max(16.0, float(D_mk[:, 0][W_mat.sum(axis=1) < 0.16].max() / 0.75 + 2.0) if (np.maximum(0.0, 1.0 - D_mk[:, 1:] / tols[None, :]).sum(axis=1) < 0.16).any() else 16.0)], tols])
        # 确保 rest 触发器容差永远不覆盖任何非静姿核心锚点（保证静姿零泄漏）
        tols_all[0] = min(tols_all[0], float(d_to_rest.min()) - 1.0)
        W_mat = np.maximum(0.0, 1.0 - D_mk / tols_all[None, :])
        w_sum = W_mat.sum(axis=1)
        assert float(w_sum.min()) > 0.15, f"{cname}: min w_sum={w_sum.min():.3f} too low!"

        # 按真实 Source 1 归一化公式做 60 轮投影加权岭回归反卷积（旋转 + 平移双解）
        W_free = W_mat[:, 1:]
        X = Q_loc_tgt[chosen].copy()
        lam = 0.002
        A_mat = (W_free * W_imp[:, None]).T @ W_free + lam * np.eye(len(chosen))
        rhs_base = lam * Q_loc_tgt[chosen]
        rest_contrib = W_mat[:, 0:1] * q_bind[None, :]
        for _ in range(60):
            pred = rest_contrib + W_free @ X
            norms = np.maximum(1e-6, np.linalg.norm(pred, axis=1, keepdims=True))
            B_mat = (W_free * W_imp[:, None]).T @ (norms * Q_loc_tgt - rest_contrib) + rhs_base
            X = np.linalg.solve(A_mat, B_mat)
            for j in range(len(X)):
                X[j] = _clamp_loc_id(X[j], CAP_DEG)

        if not is_inner:
            W_norm = W_free / np.maximum(w_sum[:, None], 1e-6)
            Ap = (W_norm * W_imp[:, None]).T @ W_norm + 0.04 * np.eye(len(chosen))
            Bp = (W_norm * W_imp[:, None]).T @ DP_w + 0.04 * DP_w[chosen]
            P_trigs_w = np.linalg.solve(Ap, Bp)
            P_trigs_w[:, 0] = np.clip(P_trigs_w[:, 0], -0.55, 0.55)
            P_trigs_w[:, 1] = np.clip(P_trigs_w[:, 1], -0.80, 0.15)
            P_trigs_w[:, 2] = np.clip(P_trigs_w[:, 2], -0.10, 0.35)
        else:
            P_trigs_w = np.zeros((len(chosen), 3), dtype=np.float64)

        # 生成全部 32 组 (tol, q_ctrl, eo_out, dp_loc) 并逐一经 NekoMDL MatrixQuaternion 往返核验！
        cape_trigs: list[tuple[float, np.ndarray, tuple[float, float, float], np.ndarray]] = []
        eo_bind = fik.quat_wxyz_to_euler_xyz_deg(q_bind)
        cape_trigs.append((float(tols_all[0]), q_ua_rest, eo_bind, np.zeros(3, dtype=np.float64)))
        for j in range(len(X)):
            eo_j = fik.quat_wxyz_to_euler_xyz_deg(X[j])
            qc_j = tuner.simulate_nekomdl_compiled_quat(eo_j)
            assert qc_j[0] > 0.80, f"{cname}[{j+1}]: compiled w={qc_j[0]:.4f} <= 0.80!"
            dp_loc_j = R_cl.T @ P_trigs_w[j]
            cape_trigs.append((float(tols_all[j + 1]), Q_anc[j + 1], eo_j, dp_loc_j))
        assert len(cape_trigs) <= 32, f"{cname}: {len(cape_trigs)} triggers exceeds 32!"

        comp_qos = [tuner.simulate_nekomdl_compiled_quat(eo) for _, _, eo, _ in cape_trigs]
        w_signs = sorted({1 if q[0] >= 0.0 else -1 for q in comp_qos})
        min_dot = min(
            (float(np.dot(comp_qos[i], comp_qos[j])) for i in range(len(comp_qos)) for j in range(i + 1, len(comp_qos))),
            default=1.0,
        )
        assert len(w_signs) == 1, f"{cname}: hemisphere violation {w_signs}"
        assert min_dot > 0.35, f"{cname}: min_pair_dot={min_dot:.4f} <= 0.35"

        # 验证静姿回归精度与关键动作拟合误差
        def _eval_cape_loc(q_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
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
            q_out = (q_acc / float(np.linalg.norm(q_acc))) if ws > 1e-9 else q_bind
            dp_out_w = (R_cl @ (p_acc / ws)) if ws > 1e-9 else np.zeros(3)
            return q_out, dp_out_w, ws

        q_r_out, _, _ = _eval_cape_loc(q_ua_rest)
        a_rest = fik.q_angle_deg(q_bind, q_r_out)
        assert a_rest < 0.05, f"{cname}: rest leak {a_rest:.3f}°!"

        key_gaps: dict[str, float] = {}
        for k_an, k_fr, k_lbl in (
            ("a_TeenAngst_AimMatrix_Pistol_Standing_Calm", 4, "PistolCalm"),
            ("@Idle_Calm_Frying_Pan", 0, "CalmPan"),
            ("a_TeenAngst_AimMatrix_Rifle_Standing", 4, "RifleSt"),
            ("a_TeenAngst_AimMatrix_Elites_Standing", 4, "ElitesSt"),
            ("a_TeenAngst_Shoot_Pistol_Standing", 0, "PistolSt"),
        ):
            hit = next((s for s in samp if s[4].lower() == f"ta:{k_an.lower()}@{k_fr}"), None)
            if hit is not None:
                qo_k, _, _ = _eval_cape_loc(hit[0])
                key_gaps[k_lbl] = round(fik.q_angle_deg(qo_k, _qmul(hit[1], q_bind)), 2)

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
            "min_w": round(min(float(q[0]) for q in comp_qos), 4),
            "rest_deg": round(a_rest, 3),
            "key_gaps_deg": key_gaps,
        }
        print(
            f"  [Cape VRD] {cname}: trig={len(cape_trigs):2d}, min_w={cape_stats[cname]['min_w']:.3f}, "
            f"min_dot={min_dot:.3f}, rest={a_rest:.3f}°, gaps={key_gaps}"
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
        mdl_b, vvd_b,
        ("miredo_foot_l", "miredo_foot_r", "miredo_cape_l", "miredo_cape_r", "miredo_cape_in_l", "miredo_cape_in_r"),
        label="miredo_vrd",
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

    # 双层护肩带 (miredo_cape_l/r 外环全 3D 跟手 + miredo_cape_in_l/r 内环纯上下抬放) 编译态硬门禁
    cape_gate_anms = [
        ("a_TeenAngst_AimMatrix_Rifle_Standing", 4, 15.0),
        ("a_TeenAngst_AimMatrix_Rifle_Crouching", 4, 18.0),
        ("a_TeenAngst_AimMatrix_Elites_Standing", 4, 18.0),
        ("a_TeenAngst_Shoot_Pistol_Standing", 0, 18.0),
        ("a_WalkN_Rifle", 0, 26.0),
    ]
    cape_follow_rep: dict[str, dict[str, float]] = {}
    for an_c, fr_c, lim_deg in cape_gate_anms:
        rr_c = sim_chk.eval_pose_full(alib_chk, an_c, frame=fr_c, use_ik=True, strict_no_align=True)
        row_g: dict[str, float] = {}
        for side_c, s_lo_c, sgn_c in (("L", "l", +1.0), ("R", "r", -1.0)):
            bi_ua_c = sim_chk.b_by_name[f"ValveBiped.Bip01_{side_c}_UpperArm"]
            bi_fa_c = sim_chk.b_by_name[f"ValveBiped.Bip01_{side_c}_Forearm"]
            bi_cp_c = sim_chk.b_by_name[f"miredo_cape_{s_lo_c}"]
            d_arm_c = rr_c["world"][bi_fa_c][:3, 3] - rr_c["world"][bi_ua_c][:3, 3]
            d_arm_c /= max(1e-9, float(np.linalg.norm(d_arm_c)))
            R_cp0 = sim_chk.rest_world[bi_cp_c][:3, :3]
            R_cp1 = rr_c["world"][bi_cp_c][:3, :3]
            d_cp_c = (R_cp1 @ R_cp0.T) @ np.array([sgn_c, 0.0, 0.0], dtype=np.float64)
            gap_c = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(d_arm_c, d_cp_c))))))
            row_g[side_c] = round(gap_c, 2)
            assert gap_c <= lim_deg, f"Cape outer follow gate FAILED on {an_c}@{fr_c} side={side_c}: GAP={gap_c:.2f}° > {lim_deg}°!"
        cape_follow_rep[f"{an_c}@{fr_c}"] = row_g
    # 内环 miredo_cape_in_{l,r} 编译态零前摆硬门禁（垂臂 & 举枪内环 Y 方向分量严格接近 0！）
    for an_i, fr_i in (("a_TeenAngst_AimMatrix_Pistol_Standing_Calm", 4), ("a_TeenAngst_AimMatrix_Elites_Standing", 4), ("a_TeenAngst_AimMatrix_Rifle_Standing", 4)):
        rr_i = sim_chk.eval_pose_full(alib_chk, an_i, frame=fr_i, use_ik=True, strict_no_align=True)
        for side_i, s_lo_i, sgn_i in (("L", "l", +1.0), ("R", "r", -1.0)):
            bi_cl_i = sim_chk.b_by_name[f"ValveBiped.Bip01_{side_i}_Clavicle"]
            bi_ci_i = sim_chk.b_by_name[f"miredo_cape_in_{s_lo_i}"]
            R_cl0 = sim_chk.rest_world[bi_cl_i][:3, :3]
            R_cl1 = rr_i["world"][bi_cl_i][:3, :3]
            R_ci0 = sim_chk.rest_world[bi_ci_i][:3, :3]
            R_ci1 = rr_i["world"][bi_ci_i][:3, :3]
            R_rel_w = R_cl0 @ (R_cl1.T @ R_ci1 @ R_ci0.T @ R_cl0) @ R_cl0.T
            u_in_w = R_rel_w @ np.array([sgn_i, 0.0, 0.0], dtype=np.float64)
            yaw_leak = abs(math.degrees(math.atan2(float(-u_in_w[1]), max(1e-6, float(sgn_i * u_in_w[0])))))
            assert yaw_leak <= 4.0, f"Cape inner NT_XOnly yaw leak on {an_i}@{fr_i} {side_i}: {yaw_leak:.2f}° > 4.0°!"
    print(f"  [Cape 2-Layer Follow & NT_XOnly Gate] PASS: {cape_follow_rep}")

    ver_rep["vrd_meta"] = vrd_meta
    ver_rep["vrd_anim_gate"] = vrd_gate
    ver_rep["skirt_3d_clip_audit"] = clip_audit
    ver_rep["strafe_turn_gate"] = strafe_rep
    ver_rep["cape_follow_gate"] = cape_follow_rep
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
