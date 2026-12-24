# -*- coding: utf-8 -*-
"""
P3 三级编译 ②：全部 13 根 VRD 程序骨构建 + game_vrd 编译 + Remilia 71 动画/7 姿防陷地 + 护裙零负 w 硬门禁：
  1. 4 根前臂旋前辅助骨 (L/R_Ulna 0.5x, L/R_Wrist 1.0x)；
  2. 2 根 Remilia 双骨足部 IK Helper 骨 (alf_foot_l / alf_foot_r)：
     29-trigger 全同半球 1:1 透传 VRD（100% Pitch 接地平整 + 65% Twist / 45% Roll 防高跟鞋歪脚）；
  3. 7 根归零护裙根骨 (alf_skirt_{00,01,02,03,07,08,09}_root，静姿局部旋转已归零 R'_B = I, tr0 = +3.00)：
     - 前 3 链 (00/01/09) 丝滑 1D B-Spline 前向拱起 + T2 外展锚点消除横蹲走掉零；
     - 前侧 2 链 (02/08) 针对左右 3.5 cm 枢轴高差分别调校柔随外张与微推（含左挎包与猫爪垂带防穿大腿）；
     - 侧向 2 链 (03/07) 轻微外张柔随防侧蹲穿裙，后 3 链 (04/05/06) 释放给 P4 纯物理骨自然垂落不干扰猫尾；
  4. NekoMDL 2.3.0 编译 game_vrd/ -> 遍历 71 官方 Zoey 动画 NO_ALIGN max_neg_w == 0.0000 + 7 姿鞋底接地验收 ->
     Blender 5.3.1 6 宫格蹲姿/跑姿/鞋底对照渲染 -> 快照保存至 rollback/vrd_v0/。
"""
from __future__ import annotations

import json
import math
import shutil
import struct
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
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import remilia_foot_ik_kit as rtk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402
import apply_skirt_vrd_batch1 as b1  # noqa: E402

PELVIS = "ValveBiped.Bip01_Pelvis"


def load_proportions_world(prop_smd: Path) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray]]:
    lines = [ln.strip() for ln in prop_smd.read_text(encoding="utf-8").splitlines()]
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    nodes = []
    for ln in lines[n0:n1]:
        p = ln.split('"')
        nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    id2nm = {i: n for i, n, _ in nodes}
    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    world = {}
    for ln in lines[t0:t1]:
        ps = ln.split()
        bid = int(ps[0])
        nm = id2nm[bid]
        par = next(pa for i, _, pa in nodes if i == bid)
        M = b3p.make_transform(
            b3p.euler_to_mat(float(ps[4]), float(ps[5]), float(ps[6])),
            np.array([float(ps[1]), float(ps[2]), float(ps[3])], dtype=np.float64),
        )
        world[nm] = M if par < 0 else world[id2nm[par]] @ M
    return nodes, world


def inspect_compiled_vrd_triggers(mdl_bytes: bytes) -> dict[str, int]:
    numbones, boneindex = struct.unpack_from("<ii", mdl_bytes, 156)
    res = {}
    for i in range(numbones):
        boff = boneindex + i * 216
        sznameindex = struct.unpack_from("<i", mdl_bytes, boff)[0]
        end = mdl_bytes.index(b"\x00", boff + sznameindex)
        bname = mdl_bytes[boff + sznameindex : end].decode("ascii", errors="replace")
        proctype, procindex = struct.unpack_from("<ii", mdl_bytes, boff + 164)
        if proctype == 2:
            _, numtriggers, _ = struct.unpack_from("<3i", mdl_bytes, boff + procindex)
            res[bname] = int(numtriggers)
    return res


def _q_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def build_1d_bspline_skirt_vrd_block(
    bone_name: str,
    ctrl_name: str,
    pos_loc: np.ndarray,
    q_ctrl_rest: np.ndarray,
    lift_axis_pel: np.ndarray,
    flex_axis_local: np.ndarray,
    node_phis_deg: list[float],
    node_tols_deg: list[float],
    node_cmds_deg: list[float],
    max_shift_pel: np.ndarray | None = None,
    extra_anchors: list[tuple[float, np.ndarray, float]] | None = None,
) -> tuple[str, dict]:
    ax_lf = np.asarray(lift_axis_pel, dtype=np.float64)
    ax_lf /= max(1e-12, float(np.linalg.norm(ax_lf)))
    ax_fl = np.asarray(flex_axis_local, dtype=np.float64)
    ax_fl /= max(1e-12, float(np.linalg.norm(ax_fl)))
    sh_max = np.zeros(3, dtype=np.float64) if max_shift_pel is None else np.asarray(max_shift_pel, dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _strip_vb(bn: str) -> str:
        return bn[len("ValveBiped.") :] if bn.startswith("ValveBiped.") else bn

    def _ang_to_euler(deg: float) -> tuple[float, float, float]:
        return rtk.quat_wxyz_to_euler_xyz_deg(rtk.axis_angle_to_q(ax_lf, deg))

    assert len(node_phis_deg) == len(node_tols_deg) == len(node_cmds_deg)
    max_cmd = max(float(max(node_cmds_deg)), 1e-6)
    final_trigs: list[tuple[float, np.ndarray, tuple[float, float, float], np.ndarray]] = []
    for phi_d, tol_d, cmd_d in zip(node_phis_deg, node_tols_deg, node_cmds_deg):
        qn = _q_mul_wxyz(q_ctrl_rest, rtk.axis_angle_to_q(ax_fl, float(phi_d)))
        if float(np.dot(qn, q_ctrl_rest)) < 0.0:
            qn = -qn
        eo = _ang_to_euler(float(cmd_d))
        dp = sh_max * (float(cmd_d) / max_cmd)
        final_trigs.append((float(tol_d), qn, eo, dp))
    for tol_d, q_anc, cmd_d in (extra_anchors or []):
        qn = np.asarray(q_anc, dtype=np.float64).copy()
        qn /= max(1e-12, float(np.linalg.norm(qn)))
        if float(np.dot(qn, q_ctrl_rest)) < 0.0:
            qn = -qn
        eo = _ang_to_euler(float(cmd_d))
        dp = sh_max * (float(cmd_d) / max_cmd)
        final_trigs.append((float(tol_d), qn, eo, dp))
    assert len(final_trigs) <= 32

    comp_qos = [tuner.simulate_nekomdl_compiled_quat(eo) for _, _, eo, _ in final_trigs]
    w_signs = sorted({1 if q[0] >= 0.0 else -1 for q in comp_qos})
    min_dot = min(
        (float(np.dot(comp_qos[i], comp_qos[j])) for i in range(len(comp_qos)) for j in range(i + 1, len(comp_qos))),
        default=1.0,
    )
    assert len(w_signs) == 1, f"{bone_name}: PRE-COMPILE HEMISPHERE VIOLATION! w_signs={w_signs}"
    assert min_dot > 0.50, f"{bone_name}: PRE-COMPILE min_pair_dot={min_dot:.4f} <= 0.50"

    def eval_deg(q_test: np.ndarray) -> float:
        acc = np.zeros(4, dtype=np.float64)
        for tol_t, qt, eo_t, _ in final_trigs:
            w = max(0.0, 1.0 - rtk.q_angle_deg(q_test, qt) / tol_t)
            if w > 0.0:
                qo = rtk.euler_xyz_rad_to_quat_wxyz(*[math.radians(x) for x in eo_t])
                if float(np.dot(qo, q_id)) < 0.0:
                    qo = -qo
                acc += w * qo
        n = float(np.linalg.norm(acc))
        q_res = (acc / n) if n > 1e-9 else q_id
        return rtk.q_angle_deg(q_id, q_res)

    curve_chk = {}
    for phi_chk in (0, 25, 42, 55, 85, 95, 100, 110, 120, 142):
        qt = _q_mul_wxyz(q_ctrl_rest, rtk.axis_angle_to_q(ax_fl, float(phi_chk)))
        curve_chk[str(phi_chk)] = round(eval_deg(qt), 1)
    stand_deg = curve_chk["0"]
    assert stand_deg <= 0.60, f"{bone_name}: stand rest leak {stand_deg:.2f} deg!"

    lines = [
        f"<helper> {_strip_vb(bone_name)} Bip01_Pelvis Bip01_Pelvis {_strip_vb(ctrl_name)}",
        f"<basepos> {pos_loc[0]:.6f} {pos_loc[1]:.6f} {pos_loc[2]:.6f}",
    ]
    for tol_t, qt, eo_t, dp_t in final_trigs:
        et = rtk.quat_wxyz_to_euler_xyz_deg(qt)
        lines.append(
            f"<trigger> {tol_t:.4f} {et[0]:.4f} {et[1]:.4f} {et[2]:.4f}  "
            f"{eo_t[0]:.4f} {eo_t[1]:.4f} {eo_t[2]:.4f}  "
            f"{dp_t[0]:.6f} {dp_t[1]:.6f} {dp_t[2]:.6f}"
        )
    stats = {
        "ctrl": ctrl_name,
        "triggers": len(final_trigs),
        "stand_rest_deg": stand_deg,
        "max_shift_in": round(float(np.linalg.norm(sh_max)), 3),
        "curve_deg": curve_chk,
        "w_signs": w_signs,
        "min_pair_dot": round(min_dot, 4),
    }
    return "\n".join(lines) + "\n", stats


def write_alf_vrd(path: Path, world: dict[str, np.ndarray], base_mdl_b: bytes, base_vvd_b: bytes) -> tuple[list[str], dict]:
    def vrd_name(bn: str) -> str:
        return bn[len("ValveBiped.") :] if bn.startswith("ValveBiped.") else bn

    lines = [
        "// Silver Palace Alf (Zoey) Corrective Bones (.vrd) — 13 VRD Bones",
        "// 4 Forearm Pronation + 2 Remilia Dual-Bone Foot IK (29-trig) + 7 Zeroed Skirt Roots",
        "",
    ]
    vrd_bones: list[str] = []

    # 1. 4 根前臂旋前 VRD
    for side in ("L", "R"):
        fore = f"ValveBiped.Bip01_{side}_Forearm"
        hand = f"ValveBiped.Bip01_{side}_Hand"
        hr = [math.degrees(x) for x in b3p.mat_to_euler((np.linalg.inv(world[fore]) @ world[hand])[:3, :3])]
        for suf, frac in (("Ulna", 0.5), ("Wrist", 1.0)):
            bn = f"ValveBiped.Bip01_{side}_{suf}"
            vrd_bones.append(bn)
            M_loc = np.linalg.inv(world[fore]) @ world[bn]
            bp = M_loc[:3, 3]
            br = [math.degrees(x) for x in b3p.mat_to_euler(M_loc[:3, :3])]
            lines.append(f"<helper> {vrd_name(bn)} {vrd_name(fore)} {vrd_name(fore)} {vrd_name(hand)}")
            lines.append(f"<basepos> {bp[0]:.6f} {bp[1]:.6f} {bp[2]:.6f}")
            for ang in (-90.0, -45.0, 0.0, 45.0, 90.0):
                lines.append(
                    f"<trigger> 90 {hr[0] + ang:.4f} {hr[1]:.4f} {hr[2]:.4f}  "
                    f"{br[0] + ang * frac:.4f} {br[1]:.4f} {br[2]:.4f}  0 0 0"
                )
            lines.append("")

    # 2. 2 根 Remilia 双骨足部 IK Helper 骨
    foot_vrd_stats = {}
    for hname, calf_nm, foot_nm in cfg.FOOT_HELPER_BONES:
        vrd_bones.append(hname)
        M_f_loc = np.linalg.inv(world[calf_nm]) @ world[foot_nm]
        M_h_loc = np.linalg.inv(world[calf_nm]) @ world[hname]
        q0_ctrl = b3p.mat_to_quat_wxyz(M_f_loc[:3, :3])
        blk, st = rtk.build_pure_identity_vrd_block(
            helper_name=hname,
            parent_name=calf_nm,
            ctrl_name=foot_nm,
            q0_ctrl_bind=q0_ctrl,
            helper_pos_loc=M_h_loc[:3, 3],
            q_rest_rel=None,
            twist_damp=0.65,
            roll_damp=0.45,
        )
        lines.append(blk.strip())
        lines.append("")
        foot_vrd_stats[hname] = st
        print(f"  [Remilia Foot VRD] {hname}: {st}")

    # 3. 洛天依式 5 链局部柔拱护裙 VRD（仅正前/前腿局部柔和拉伸拱起，外侧 02/08 低角垂坠侧膨，正侧 03/07 与后 3 链全自由物理！）
    sim_base = rtk.ModRigSim("alf_base_sample", base_mdl_b, base_vvd_b)
    zlib_s = rtk.get_anim_lib()
    itL_s = sim_base.b_by_name["ValveBiped.Bip01_L_Thigh"]
    itR_s = sim_base.b_by_name["ValveBiped.Bip01_R_Thigh"]
    qL_crouch = sim_base.eval_pose_full(zlib_s, "@Idle_Crouching_Frying_Pan", frame=0, use_ik=True, strict_no_align=True)["local_q"][itL_s]
    qL_w47 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleW", frame=47, use_ik=False, strict_no_align=True)["local_q"][itL_s]
    qL_w0 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleW", frame=0, use_ik=True, strict_no_align=True)["local_q"][itL_s]
    qR_cn0 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleN", frame=0, use_ik=True, strict_no_align=True)["local_q"][itR_s]
    qR_nw23 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleNW", frame=23, use_ik=False, strict_no_align=True)["local_q"][itR_s]

    flex_axis_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    node_phis_deg = [-40.0, -20.0, 0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]
    node_tols_deg = [ 66.0,  64.0, 64.0, 64.0, 64.0, 58.0, 66.0,  68.0,  72.0,  74.0,  78.0]

    # (chain_id, ctrl_side, lift_yaw_deg, node_cmds_deg, (sh_fwd, sh_side, sh_up), extra_anchors)
    # 大裙子“只拉伸接触大腿那一部分”柔拱定式：
    # - 00 (正前白围裙): 柔和低拱 48°~54° + 极微上移 (0.35")，自然垂弯遮裆绝不翻平！
    # - 01 / 09 (正对左/右大腿顶面局部区): 仅这一小片顺着抬起的大腿柔和拉伸拱起 (60°~66° + 温和贴腿前推)，另一侧未抬腿自然垂落！
    # - 02 / 08 (外侧宽大黑花裙+左斜挎包+猫爪垂带): 严格压低至洛天依式 20°~24° 低掀角 + 温和隐形侧膨微推，彻底保住自然钟形裙摆绝不飞碟！
    # - 03 / 07 (正两侧) 与 04 / 05 / 06 (后三链): 全自由锁长物理骨自然垂坠！
    sc = float(cfg.MODEL_SCALE_3P)
    chain_specs = [
        (
            0, "L", 0.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 50.0, 56.0, 58.0, 58.0, 58.0],
            (1.10 * sc, 0.0, 0.45 * sc),
            [(76.0, qL_crouch, 56.0), (80.0, qL_w47, 54.0), (74.0, qL_w0, 54.0)],
        ),
        (
            1, "L", +28.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 60.0, 67.0, 70.0, 70.0, 70.0],
            (1.55 * sc, +1.05 * sc, 0.70 * sc),
            [(76.0, qL_crouch, 70.0), (80.0, qL_w47, 64.0), (74.0, qL_w0, 64.0)],
        ),
        (
            2, "L", +46.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 38.0, 44.0, 46.0, 46.0, 46.0],
            (1.10 * sc, +1.65 * sc, 0.55 * sc),
            [(76.0, qL_crouch, 46.0), (80.0, qL_w47, 42.0), (74.0, qL_w0, 42.0)],
        ),
        (
            8, "R", -46.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 6.5, 36.0, 42.0, 44.0, 44.0, 44.0],
            (1.05 * sc, -1.55 * sc, 0.50 * sc),
            [(76.0, qR_cn0, 42.0), (80.0, qR_nw23, 42.0)],
        ),
        (
            9, "R", -28.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 11.5, 58.0, 65.0, 68.0, 68.0, 68.0],
            (1.45 * sc, -1.00 * sc, 0.65 * sc),
            [(76.0, qR_cn0, 66.0), (80.0, qR_nw23, 66.0)],
        ),
    ]

    R_pel = world[PELVIS][:3, :3]
    M_pel_inv = np.linalg.inv(world[PELVIS])
    pel_xy = world[PELVIS][:2, 3]
    skirt_stats = {}

    for c, side, yaw_deg, node_cmds_deg, (sh_fwd, sh_side, sh_up), ext_ancs in chain_specs:
        rname = f"alf_skirt_{c:02d}_root"
        hname = f"alf_skirt_{c:02d}_hem"
        ctrl_nm = f"ValveBiped.Bip01_{side}_Thigh"
        vrd_bones.append(rname)

        M_loc = M_pel_inv @ world[rname]
        rot_err = float(np.linalg.norm(M_loc[:3, :3] - np.eye(3)))
        assert rot_err < 1e-5, f"{rname} is not rotation-zeroed! err={rot_err}"

        yr = math.radians(yaw_deg)
        # 绕 ax_world 正角旋转应把垂向下方的裙摆向 (sin(yr), -cos(yr), +Z) 径向抬起外张
        ax_world = np.array([-math.cos(yr), -math.sin(yr), 0.0], dtype=np.float64)
        ax_world /= max(1e-8, float(np.linalg.norm(ax_world)))
        p_r = world[rname][:3, 3]
        p_h = world[hname][:3, 3]
        v_ch = p_h - p_r
        v_rot = b3p.axis_angle_mat(ax_world, math.radians(30.0)) @ v_ch
        rad_dir = np.array([math.sin(yr), -math.cos(yr)], dtype=np.float64)
        rad_gain = float(np.dot((v_rot - v_ch)[:2], rad_dir))
        assert v_rot[2] > v_ch[2] + 0.5 and rad_gain > 1.0, (
            f"{rname}: arch lift axis failed! dz={v_rot[2]-v_ch[2]:.2f}, rad_gain={rad_gain:.2f}"
        )

        ax_pel = R_pel.T @ ax_world
        sh_pel = R_pel.T @ np.array([sh_side, -sh_fwd, sh_up], dtype=np.float64)
        q_ctrl_rest = b3p.mat_to_quat_wxyz((M_pel_inv @ world[ctrl_nm])[:3, :3])
        blk, st = build_1d_bspline_skirt_vrd_block(
            bone_name=rname,
            ctrl_name=ctrl_nm,
            pos_loc=M_loc[:3, 3],
            q_ctrl_rest=q_ctrl_rest,
            lift_axis_pel=ax_pel,
            flex_axis_local=flex_axis_local,
            node_phis_deg=node_phis_deg,
            node_tols_deg=node_tols_deg,
            node_cmds_deg=node_cmds_deg,
            max_shift_pel=sh_pel,
            extra_anchors=ext_ancs,
        )
        lines.append(blk.strip())
        lines.append("")
        skirt_stats[rname] = st
        print(
            f"  [Skirt VRD] {rname} ({side}, yaw={yaw_deg:+.0f}°): trig={st['triggers']:2d}, "
            f"rest={st['stand_rest_deg']:.2f}°, 42°->{st['curve_deg']['42']}°, 95°->{st['curve_deg']['95']}°, min_dot={st['min_pair_dot']:.3f}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return vrd_bones, {"foot_vrd": foot_vrd_stats, "skirt_vrd": skirt_stats}


def render_p3_grid() -> Path:
    cmd = [
        str(cfg.BLENDER_EXE),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "-P",
        str(cfg.SINGLE_SCRIPTS_DIR / "p3_render_vrd_qa.py"),
    ]
    print("=== [P3 Render QA] Running Blender 5.3.1 6-Panel VRD & Foot IK Audit ===")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
    if res.returncode != 0:
        print(res.stdout[-2500:])
        print(res.stderr[-2500:])
        raise RuntimeError(f"P3 Blender QA render failed (rc={res.returncode})")

    out_dir = cfg.QA_DIR / "p3_renders"
    panels = [
        (out_dir / "00_base_crouch_front.png", "01. Base Crouch Front (No VRD)"),
        (out_dir / "01_vrd_crouch_front.png",  "02. VRD Crouch Front (7-Skirt + Foot IK)"),
        (out_dir / "02_vrd_crouch_3q.png",     "03. VRD CrouchWalkN 3/4"),
        (out_dir / "03_vrd_run_3q.png",        "04. VRD RunN_Rifle 3/4"),
        (out_dir / "04_vrd_crouchwalk_w.png",  "05. VRD CrouchWalkW (T2 Strafe Anchor)"),
        (out_dir / "05_vrd_feet_closeup.png",  "06. Remilia Foot IK Grounding Closeup"),
    ]
    grid_p = qah.stitch_grid(panels, cfg.QA_DIR / "p3_vrd_qa_grid.png", cols=3, cell_size=(540, 540))
    print(f"  P3 6-Panel Visual Audit saved -> {grid_p}")
    return grid_p


def main() -> None:
    # 若曾跑过 P4，先从纯净 P3 骨架还原再重建 VRD（并提醒下游重跑 P4 前清理旧 pre_p4_jiggle）
    pre_p4 = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4.exists():
        for fn in ["proportions.smd", "ref.smd", "DefineBones.qci"] + [f"bp_{bp}.smd" for bp, _ in cfg.BODYPARTS_3P]:
            if (pre_p4 / fn).is_file():
                shutil.copy2(pre_p4 / fn, cfg.SHARED_DIR / fn)

    exp_vrd = 4 + len(cfg.FOOT_HELPER_BONES) + len(cfg.SKIRT_VRD_ROOT_BONES)
    print(f"=== [P3 VRD] Step 1: Generating {exp_vrd}-Bone alf_correctives.vrd ===")
    _, world = load_proportions_world(cfg.SHARED_DIR / "proportions.smd")
    base_mdl_p = cfg.GAME_BASE_DIR / cfg.ZOEY_3P_MDL_REL
    base_mdl_b = base_mdl_p.read_bytes()
    base_vvd_b = base_mdl_p.with_suffix(".vvd").read_bytes()

    vrd_bones, vrd_summary = write_alf_vrd(cfg.SHARED_DIR / "alf_correctives.vrd", world, base_mdl_b, base_vvd_b)
    assert len(vrd_bones) == exp_vrd

    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_teenangst_vrd.qc", stage="vrd", eye_z=eye_z, is_light=False)

    print("\n=== [P3 VRD] Step 2: Syncing Materials & Compiling game_vrd via NekoMDL 2.3.0 ===")
    dst_mat = cfg.GAME_VRD_DIR / "materials"
    if dst_mat.exists():
        shutil.rmtree(dst_mat)
    shutil.copytree(cfg.GAME_BASE_DIR / "materials", dst_mat)

    cbase.compile_qc(cfg.QC_DIR / "survivor_teenangst_vrd.qc", cfg.GAME_VRD_DIR, cfg.QA_DIR / "p3_nekomdl_vrd.log")

    print("\n=== [P3 VRD] Step 3: Binary Audit + Remilia 71-Anim NO_ALIGN & 7-Pose Foot Gate ===")
    rep_main = cbase.verify_compiled_3p(cfg.GAME_VRD_DIR, "vrd", cfg.EXPECTED_3P_PROCTYPE_VRD, check_gate8=True)

    mdl_b = (cfg.GAME_VRD_DIR / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd_b = (cfg.GAME_VRD_DIR / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    trig_counts = inspect_compiled_vrd_triggers(mdl_b)
    assert set(trig_counts.keys()) == set(vrd_bones), f"VRD bones mismatch: {set(trig_counts.keys()) ^ set(vrd_bones)}"
    assert trig_counts["alf_foot_l"] == 29 and trig_counts["alf_foot_r"] == 29

    rem_rep = rtk.verify_compiled_remilia_mdl(
        mdl_b,
        vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=cfg.EXPECTED_3P_PROCTYPE_VRD,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("alf_foot_l", "alf_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="alf_zoey/vrd",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl_b, vvd_b, ("alf_foot_l", "alf_foot_r"), "alf_zoey/vrd")
    print(f"  [Remilia + 7-Skirt 71-Anim NO_ALIGN Gate PASSED]: max_neg_w={skirt_gate['max_neg_w']}")

    grid_p = render_p3_grid()

    rep = {
        "main": rep_main,
        "vrd_bones": vrd_bones,
        "compiled_triggers": trig_counts,
        "vrd_design": vrd_summary,
        "remilia_sim_gate": rem_rep,
        "skirt_71anim_gate": skirt_gate,
        "qa_grid": str(grid_p),
    }
    (cfg.QA_DIR / "p3_vrd_verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "vrd_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_VRD_DIR / "models", snap / "models")
    shutil.copy2(cfg.SHARED_DIR / "alf_correctives.vrd", snap / "alf_correctives.vrd")
    print(f"=== [P3 VRD] ALL PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
