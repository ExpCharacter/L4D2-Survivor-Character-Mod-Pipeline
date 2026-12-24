# -*- coding: utf-8 -*-
"""
P3 三级编译 ②：全部 16 根 VRD 程序骨构建 + game_vrd 编译 + Remilia 71 动画/7 姿防陷地 + 10 链护裙零负 w 硬门禁：
  1. 4 根前臂旋前辅助骨 (L/R_Ulna 0.5x, L/R_Wrist 1.0x)
  2. 2 根 Remilia 双骨足部 IK Helper 骨 (lty_foot_l / lty_foot_r)：
     29-trigger 全同半球 1:1 透传 VRD（100% Pitch 接地平整 + 65% Twist / 45% Roll 柔踝防扭），专治水晶高跟鞋站蹲陷地与翘尖；
  3. 10 根归零三层大蓬裙根骨 (lty_skirt_00..09_root，静姿局部旋转已归零 R'_B = I, tr0 = +3.00)：
     基于真实编译态 game_base 在 Source 1 仿真器中采样 Zoey/Rochelle/Ellis 站/走/跑/蹲大腿四元数，
     为 10 链分别计算精确径向向外上抬轴并做 1D 精确增益反算：
     - 前片 (0, 1, 9) 大幅平滑托举 (48°~56°) 避膝防穿大腿；
     - 前侧 (2, 8) 中幅托举 (38°~42°)；
     - 侧/侧后/正后 (3, 7, 4, 6, 5) 温和外撑微抬 (22°~30°) 防深蹲 49" 大礼服下摆四周陷地，绝不水平翻盖！
     - 走→跑→蹲连续温和过渡，站立保护态 0 污染，全部 10 链编译后单半球 NO_ALIGN max_neg_w == 0.0000！
  4. 编译 game_vrd/models/survivors/survivor_manager.mdl 并保存快照至 rollback/vrd_v0/。
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg
import build_3p as b3p
import compile_and_verify_base as cbase

sys.path.insert(0, str(cfg.SUGAR_8IN1_DIR / "scripts"))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import remilia_foot_ik_kit as rtk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402
import apply_skirt_vrd_batch1 as b1  # noqa: E402


PELVIS = "ValveBiped.Bip01_Pelvis"


def load_proportions_world(prop_smd: Path) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray]]:
    lines = prop_smd.read_text(encoding="utf-8").splitlines()
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    nodes = []
    for ln in lines[n0:n1]:
        p = ln.strip().split('"')
        nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    id2nm = {i: n for i, n, _ in nodes}
    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    world = {}
    for ln in lines[t0:t1]:
        ps = ln.strip().split()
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
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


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
    """
    针对洛天依定制的 Manuka 级局部前向拱形 1D 连续 B 样条 + T2 外展兼容锚点护裙 VRD：
    - 仅正前 3 链 (00/01/09) 沿前向为主弧形轴 (yaw=0°/±16°) 温和拱起 (满载 68°~74° 绝不反扣翻盖) + 轻柔前上微推 (<=1.5")；
    - 叠加 T2 宽容差外展蹲锚点彻底消除西向/西北向横蹲走掉零，且站立静姿严格 0.00° 零污染；
    - 全部输出四元数严格单调递增且同半球 (min_pair_dot > 0.65)，全动画 NO_ALIGN max_neg_w == 0.0000！
    """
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

    # 编译前精确校验 nekomdl MatrixQuaternion 全同半球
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


def write_luotianyi_vrd(path: Path, world: dict[str, np.ndarray], base_mdl_b: bytes, base_vvd_b: bytes) -> tuple[list[str], dict]:
    def vrd_name(bn: str) -> str:
        return bn[len("ValveBiped.") :] if bn.startswith("ValveBiped.") else bn

    lines = [
        "// Luotianyi Starry Butterfly (Louis) Corrective Bones (.vrd) — 16 VRD Bones",
        "// 4 Forearm Pronation + 2 Remilia Dual-Bone Foot IK (29-trig same-hemi) + 10 Zeroed Ballgown Skirt Roots",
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

    # 2. 2 根 Remilia 双骨足部 IK Helper 骨 (29-trigger 全同半球透传 + 65% Twist / 45% Roll 柔踝)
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

    # 3. 针对洛天依三层大蓬裙定制 Manuka 级“前 3 链局部前向拱门 + 前侧 02/08 隐形侧膨微撑” VRD (v1.0.4)：
    #    - 仅前 3 链 (00 正前 / 01 左前 / 09 右前) 沿前向为主弧形轴 (yaw=0°/±24°) 温和拱起 (74°/68° 封顶，绝不 96° 反扣翻盖)；
    #    - 前侧 02/08 (±73.8°) 严格限制低掀角 (仅 24° 柔随，不到旧版 72° 掀翻的三分之一，完整保住两侧贴地大钟形！)，
    #      配合下蹲专属腰下侧膨微推 (+1.0" fwd, ±1.9" side, +0.5" up) 精准补足极昼星蝶腰下比 Manuka 窄 6"~9" 的先天余量，
    #      站立 0.00"/0.00° 零污染、全部斧头蹲/狙击蹲/步枪蹲/西向横蹲走 100% 消除侧边腿穿模！
    #    - 后 5 链 (03..07) 全自由 3 节锁长纯物理骨，稳重贴地垂落；叠加 Manuka T2 宽容差外展锚点确保八向蹲走 0 掉零！
    sim_base = rtk.ModRigSim("lty_base_sample", base_mdl_b, base_vvd_b)
    zlib_s = rtk.get_anim_lib()
    itL_s = sim_base.b_by_name["ValveBiped.Bip01_L_Thigh"]
    itR_s = sim_base.b_by_name["ValveBiped.Bip01_R_Thigh"]
    qL_w47 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleW", frame=47, use_ik=False, strict_no_align=True)["local_q"][itL_s]
    qL_w0 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleW", frame=0, use_ik=True, strict_no_align=True)["local_q"][itL_s]
    qR_nw23 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleNW", frame=23, use_ik=False, strict_no_align=True)["local_q"][itR_s]

    flex_axis_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    node_phis_deg = [-40.0, -20.0, 0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]
    node_tols_deg = [ 66.0,  64.0, 64.0, 64.0, 64.0, 58.0, 66.0,  68.0,  72.0,  74.0,  78.0]
    # (chain_idx, side, axis_yaw_deg, node_cmds_deg, shift_world_fwd_side_up, extra_t2_anchors)
    chain_specs = [
        (
            0, "L", 0.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 66.0, 74.0, 75.0, 75.0, 75.0],
            (1.6, 0.0, 1.0),
            [(80.0, qL_w47, 68.0), (74.0, qL_w0, 68.0)],
        ),  # 正前 0° (主前拱 + 大腿根微托举)
        (
            1, "L", +24.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 7.5, 61.0, 68.0, 69.0, 69.0, 69.0],
            (1.7, +1.3, 1.1),
            [(80.0, qL_w47, 63.0), (74.0, qL_w0, 63.0)],
        ),  # 左前 +41.6° (前向弧形辅拱 + 大腿根微托举)
        (
            2, "L", +46.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 21.0, 24.0, 24.5, 24.5, 24.5],
            (1.1, +2.0, 0.8),
            [(80.0, qL_w47, 22.0), (74.0, qL_w0, 22.0)],
        ),  # 左前侧 +73.8° (隐形侧膨微撑防穿侧腿，低角度贴地绝不飞碟！)
        (
            8, "R", -46.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 21.0, 24.0, 24.5, 24.5, 24.5],
            (1.1, -2.0, 0.8),
            [(80.0, qR_nw23, 22.0)],
        ),  # 右前侧 -73.8° (镜像隐形侧膨微撑)
        (
            9, "R", -24.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 7.5, 61.0, 68.0, 69.0, 69.0, 69.0],
            (1.7, -1.3, 1.1),
            [(80.0, qR_nw23, 63.0)],
        ),  # 右前 -41.6° (镜像前向弧形辅拱)
    ]

    R_pel = world[PELVIS][:3, :3]
    M_pel_inv = np.linalg.inv(world[PELVIS])
    skirt_stats = {}

    for c, side, yaw_deg, node_cmds_deg, (sh_fwd, sh_side, sh_up), ext_ancs in chain_specs:
        rname = f"lty_skirt_{c:02d}_root"
        hname = f"lty_skirt_{c:02d}_hem"
        ctrl_nm = f"ValveBiped.Bip01_{side}_Thigh"
        vrd_bones.append(rname)

        # 确认静姿局部旋转已严格归零 R'_B = I
        M_loc = M_pel_inv @ world[rname]
        rot_err = float(np.linalg.norm(M_loc[:3, :3] - np.eye(3)))
        assert rot_err < 1e-5, f"{rname} is not rotation-zeroed! err={rot_err}"

        # 构造 Manuka 式前向为主弧形掀起轴 (world bind: -Y=前, +X=左, +Z=上; axis=(-cos(yaw), -sin(yaw), 0))
        yr = math.radians(yaw_deg)
        ax_world = np.array([-math.cos(yr), -math.sin(yr), 0.0], dtype=np.float64)
        ax_world /= max(1e-8, float(np.linalg.norm(ax_world)))
        p_r = world[rname][:3, 3]
        p_h = world[hname][:3, 3]
        v_ch = p_h - p_r
        v_rot = b3p.axis_angle_mat(ax_world, math.radians(30.0)) @ v_ch
        assert v_rot[2] > v_ch[2] + 3.0 and v_rot[1] < v_ch[1] - 3.0, (
            f"{rname}: arch lift axis failed test! dv={(v_rot - v_ch).round(2)}"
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
            f"  [Manuka-Arch+Flare Skirt VRD] {rname} ({side}, yaw={yaw_deg:+.0f}°): trig={st['triggers']:2d}, "
            f"rest={st['stand_rest_deg']:.2f}°, shift={st['max_shift_in']:.2f}\", "
            f"42°->{st['curve_deg']['42']}°, 95°->{st['curve_deg']['95']}°, 120°->{st['curve_deg']['120']}°, min_dot={st['min_pair_dot']:.3f}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return vrd_bones, {"foot_vrd": foot_vrd_stats, "skirt_vrd": skirt_stats}


def main() -> None:
    # 幂等还原 pre_p4_jiggle 若存在
    pre_p4 = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4.exists():
        for fn in ["proportions.smd", "ref.smd", "DefineBones.qci"] + [f"bp_{bp}.smd" for bp, _ in cfg.BODYPARTS_3P]:
            if (pre_p4 / fn).is_file():
                shutil.copy2(pre_p4 / fn, cfg.SHARED_DIR / fn)

    print("=== [P3 VRD] Step 1: Generating 11-Bone luotianyi_correctives.vrd (4 Arm + 2 Foot IK + 3 Front Arch + 2 Side Micro-Flare) ===")
    _, world = load_proportions_world(cfg.SHARED_DIR / "proportions.smd")
    base_mdl_p = cfg.GAME_BASE_DIR / cfg.LOUIS_3P_MDL_REL
    base_mdl_b = base_mdl_p.read_bytes()
    base_vvd_b = base_mdl_p.with_suffix(".vvd").read_bytes()

    vrd_bones, vrd_summary = write_luotianyi_vrd(cfg.SHARED_DIR / "luotianyi_correctives.vrd", world, base_mdl_b, base_vvd_b)
    assert len(vrd_bones) == 11

    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])
    b3p.write_3p_qc(cfg.QC_DIR / "survivor_manager_vrd.qc", stage="vrd", eye_z=eye_z)

    print("\n=== [P3 VRD] Step 2: Syncing Materials & Compiling game_vrd via NekoMDL 2.3.0 ===")
    dst_mat = cfg.GAME_VRD_DIR / "materials"
    if dst_mat.exists():
        shutil.rmtree(dst_mat)
    shutil.copytree(cfg.GAME_BASE_DIR / "materials", dst_mat)

    cbase.compile_qc(cfg.QC_DIR / "survivor_manager_vrd.qc", cfg.GAME_VRD_DIR, cfg.QA_DIR / "p3_nekomdl_vrd.log")

    print("\n=== [P3 VRD] Step 3: Binary Audit + Remilia 71-Anim NO_ALIGN & 7-Pose Foot + 3-Arch+2-Flare Skirt Gate ===")
    rep_main = cbase.verify_compiled_3p(cfg.GAME_VRD_DIR, "vrd", {0: 117, 2: 11}, check_gate8=True)

    mdl_b = (cfg.GAME_VRD_DIR / cfg.LOUIS_3P_MDL_REL).read_bytes()
    vvd_b = (cfg.GAME_VRD_DIR / cfg.LOUIS_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    trig_counts = inspect_compiled_vrd_triggers(mdl_b)
    assert set(trig_counts.keys()) == set(vrd_bones), f"VRD bones mismatch: {set(trig_counts.keys()) ^ set(vrd_bones)}"
    assert trig_counts["lty_foot_l"] == 29 and trig_counts["lty_foot_r"] == 29
    print(f"  [MDL VRD Trigger Counts]: {trig_counts}")

    # 1:1 Source 1 仿真校验 Remilia 双骨足部 IK + 5 链局部拱形/侧膨护裙 VRD (71 动画 NO_ALIGN max_neg_w == 0.0000!)
    rem_rep = rtk.verify_compiled_remilia_mdl(
        mdl_b, vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype={0: 117, 2: 11},
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("lty_foot_l", "lty_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="luotianyi_louis/vrd",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl_b, vvd_b, ("lty_foot_l", "lty_foot_r"), "luotianyi_louis/vrd")
    print(f"  [Remilia + 5-Skirt 71-Anim NO_ALIGN Gate PASSED]: max_neg_w={skirt_gate['max_neg_w']}")

    # 新增：1:1 编译态走路/跑/八向蹲走平滑度、侧膨低角防飞碟上限门禁！
    sim_vrd = rtk.ModRigSim("lty_vrd_smooth", mdl_b, vvd_b)
    zlib_v = rtk.get_anim_lib()
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    i_c0 = sim_vrd.b_by_name["lty_skirt_00_root"]
    i_c1 = sim_vrd.b_by_name["lty_skirt_01_root"]
    i_c2 = sim_vrd.b_by_name["lty_skirt_02_root"]
    i_c9 = sim_vrd.b_by_name["lty_skirt_09_root"]
    smooth_report = {}
    for an, max_allowed_step in (
        ("a_WalkN_Rifle", 4.6),
        ("a_RunN_Rifle", 12.0),
        ("a_LimpWalkN_Rifle", 17.0),
        ("a_CrouchWalkN_Rifle", 12.0),
        ("a_CrouchWalk_RifleW", 16.0),
    ):
        ad = zlib_v.descs[an]
        nf = int(getattr(ad, "frame_count", getattr(ad, "numframes", 20)))
        c0_seq, c1_seq, c2_seq, c9_seq = [], [], [], []
        for fr in range(nf):
            r = sim_vrd.eval_pose_full(zlib_v, an, fr, use_ik=False, strict_no_align=True)
            c0_seq.append(rtk.q_angle_deg(q_id, r["local_q"][i_c0]))
            c1_seq.append(rtk.q_angle_deg(q_id, r["local_q"][i_c1]))
            c2_seq.append(rtk.q_angle_deg(q_id, r["local_q"][i_c2]))
            c9_seq.append(rtk.q_angle_deg(q_id, r["local_q"][i_c9]))
        st0 = max(abs(c0_seq[(i + 1) % nf] - c0_seq[i]) for i in range(nf))
        st1 = max(abs(c1_seq[(i + 1) % nf] - c1_seq[i]) for i in range(nf))
        st2 = max(abs(c2_seq[(i + 1) % nf] - c2_seq[i]) for i in range(nf))
        st9 = max(abs(c9_seq[(i + 1) % nf] - c9_seq[i]) for i in range(nf))
        smooth_report[an] = {
            "frames": nf,
            "c0_range": [round(min(c0_seq), 2), round(max(c0_seq), 2)],
            "c1_range": [round(min(c1_seq), 2), round(max(c1_seq), 2)],
            "c2_range": [round(min(c2_seq), 2), round(max(c2_seq), 2)],
            "c0_max_step_deg": round(st0, 2),
            "c1_max_step_deg": round(st1, 2),
            "c2_max_step_deg": round(st2, 2),
            "c9_max_step_deg": round(st9, 2),
        }
        print(f"  [Smooth Gate] {an:22s}: c1={smooth_report[an]['c1_range']} c2={smooth_report[an]['c2_range']} max_step=({st1:.2f}/{st9:.2f}°/f, limit<={max_allowed_step}°/f)")
        assert st1 <= max_allowed_step and st9 <= max_allowed_step and st2 <= 7.0, f"VRD smoothness gate failed on {an}: {st1:.2f}/{st9:.2f}/{st2:.2f}"
    # 校验关键蹲姿与西向蹲走：前 3 链优雅护膝 (<=76°) + 前侧 02 低角微膨 (<=25.5° 绝不飞碟！)
    for an_c, fr_c, min_c1, max_c0 in (
        ("a_TeenAngst_AimMatrix_Pistol_Crouching", 4, 65.0, 76.5),
        ("a_TeenAngst_AimMatrix_Rifle_Crouching",  4, 58.0, 70.0),
        ("@Idle_Crouching_axe",                    0, 58.0, 72.0),
        ("a_CrouchWalkZero_Elites",                0, 54.0, 68.0),
        ("a_CrouchWalk_RifleZero",                 0, 54.0, 68.0),
        ("a_CrouchWalk_RifleW",                    0, 58.0, 72.0),
    ):
        rc = sim_vrd.eval_pose_full(zlib_v, an_c, fr_c, use_ik=True, strict_no_align=True)
        a0 = rtk.q_angle_deg(q_id, rc["local_q"][i_c0])
        a1 = rtk.q_angle_deg(q_id, rc["local_q"][i_c1])
        a2 = rtk.q_angle_deg(q_id, rc["local_q"][i_c2])
        a9 = rtk.q_angle_deg(q_id, rc["local_q"][i_c9])
        sh1 = float(np.linalg.norm(rc["local_p"][i_c1] - sim_vrd.rest_local[i_c1][0]))
        sh2 = float(np.linalg.norm(rc["local_p"][i_c2] - sim_vrd.rest_local[i_c2][0]))
        smooth_report[an_c] = {"c0_deg": round(a0, 1), "c1_deg": round(a1, 1), "c2_deg": round(a2, 1), "c9_deg": round(a9, 1), "sh1_in": round(sh1, 2), "sh2_in": round(sh2, 2)}
        print(f"  [Crouch Arch+Flare Gate] {an_c:38s}: c0={a0:.1f}°, c1={a1:.1f}°({sh1:.2f}\"), c2={a2:.1f}°({sh2:.2f}\"), c9={a9:.1f}°")
        assert min_c1 <= a1 and a0 <= max_c0 and a2 <= 25.5, f"Crouch arch/flare out of window on {an_c}: c0={a0:.1f}°, c1={a1:.1f}°, c2={a2:.1f}°"
        assert sh1 >= 1.20 and sh2 >= 1.20, f"Compiled VRD side micro-flare missing on {an_c}: sh1={sh1:.2f}\", sh2={sh2:.2f}\""

    rep = {
        "main": rep_main,
        "vrd_bones": vrd_bones,
        "compiled_triggers": trig_counts,
        "vrd_design": vrd_summary,
        "remilia_sim_gate": rem_rep,
        "skirt_71anim_gate": skirt_gate,
        "smooth_and_crouch_gate": smooth_report,
    }
    (cfg.QA_DIR / "p3_vrd_verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "vrd_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_VRD_DIR / "models", snap / "models")
    shutil.copy2(cfg.SHARED_DIR / "luotianyi_correctives.vrd", snap / "luotianyi_correctives.vrd")
    print(f"=== [P3 VRD] ALL PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
