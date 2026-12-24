# -*- coding: utf-8 -*-
"""
P3 三级编译 ②：7 根 VRD 程序骨构建（0 前臂 VRD + 2 Remilia 29-trigger 双骨足 IK + 5 归零护裙根骨）
+ game_vrd 编译 + 71 动画 NO_ALIGN max_neg_w == 0.0000 & 7 姿防陷地门禁 + 蹲姿对比审图：
1. 跳过 4 根官方前臂 VRD（纯净 64 核心官骨体系）；
2. 构建 2 根 Remilia 双骨足部 IK Helper (xy0_foot_l, xy0_foot_r)，29-trigger 全同半球 1:1 透传；
3. 构建 5 根归零护裙根骨 VRD (xy0_skirt_{0,1,2,6,7}，均挂 Pelvis 且 R'_B == I, tr0 = +3.00)，
   前 3 链 (0/1/7) 前向弧形温和拱起 + 前侧 2 链 (2/6) 低角柔随，叠加 T2 外展防横蹲走掉零锚点，
   后 3 链 (3/4/5) 留给 P4 纯物理防翻盖；
4. NekoMDL 2.3.0 编译 game_vrd/models/survivors/survivor_teenangst.mdl (proctype == {0: 121, 2: 7})；
5. 校验 71 动画 NO_ALIGN max_neg_w == 0.0000、7 姿接地与站立误差 0.0000°；
6. 调用 Blender 5.x 渲染 6 宫格 Base vs VRD 蹲姿与脚底接地对比图 qa/single/p3_vrd_crouch_qa.png；
7. 保存里程碑快照至 rollback/vrd_v0/，写出 qa/single/p3_vrd_verify.json。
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
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import p1_build_3p as p1
import p2_compile_base as p2

sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
sys.path.insert(0, str(cfg.TOOLS_DIR))
import apply_skirt_vrd_batch1 as b1  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402
import rig_pose_kit as rpk  # noqa: E402
import skirt_vrd_tuner as tuner  # noqa: E402

PELVIS = "ValveBiped.Bip01_Pelvis"


def load_proportions_world(prop_smd: Path) -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray]]:
    lines = [ln.strip() for ln in prop_smd.read_text(encoding="utf-8").splitlines()]
    n0 = lines.index("nodes") + 1
    n1 = lines.index("end", n0)
    nodes = []
    for ln in lines[n0:n1]:
        if not ln:
            continue
        p = ln.split('"')
        nodes.append((int(p[0].strip()), p[1], int(p[2].strip())))
    id2nm = {i: n for i, n, _ in nodes}
    t0 = lines.index("time 0") + 1
    t1 = lines.index("end", t0)
    world = {}
    for ln in lines[t0:t1]:
        ps = ln.split()
        if len(ps) < 7:
            continue
        bid = int(ps[0])
        nm = id2nm[bid]
        par = next(pa for i, _, pa in nodes if i == bid)
        M = rpk.make_transform(
            rpk.euler_xyz_to_mat(float(ps[4]), float(ps[5]), float(ps[6])),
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
    assert stand_deg <= 0.05, f"{bone_name}: stand rest leak {stand_deg:.4f} deg!"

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


def write_xy0_vrd(path: Path, world: dict[str, np.ndarray], base_mdl_b: bytes, base_vvd_b: bytes) -> tuple[list[str], dict]:
    lines = [
        "// Tushan Xiaoyu (Orig) Zoey Corrective Bones (.vrd) — 7 VRD Bones (0 Forearm VRD)",
        "// 2 Remilia Dual-Bone Foot IK (29-trig same-hemi) + 5 Zeroed Front/Side Short-Skirt Roots",
        "",
    ]
    vrd_bones: list[str] = []

    # 1. 2 根 Remilia 双骨足部 IK Helper 骨 (xy0_foot_l, xy0_foot_r)
    foot_vrd_stats = {}
    for hname, calf_nm, foot_nm in cfg.FOOT_HELPER_BONES:
        vrd_bones.append(hname)
        M_f_loc = np.linalg.inv(world[calf_nm]) @ world[foot_nm]
        M_h_loc = np.linalg.inv(world[calf_nm]) @ world[hname]
        q0_ctrl = rpk.mat_to_quat_wxyz(M_f_loc[:3, :3])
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

    # 2. 5 根归零短蓬裙根骨 VRD (xy0_skirt_{0,1,2,6,7})
    sim_base = rtk.ModRigSim("xy0_base_sample", base_mdl_b, base_vvd_b)
    zlib_s = rtk.get_anim_lib()
    itL_s = sim_base.b_by_name["ValveBiped.Bip01_L_Thigh"]
    itR_s = sim_base.b_by_name["ValveBiped.Bip01_R_Thigh"]
    qL_w47 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleW", frame=47, use_ik=False, strict_no_align=True)["local_q"][itL_s]
    qL_w0 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleW", frame=0, use_ik=True, strict_no_align=True)["local_q"][itL_s]
    qR_nw23 = sim_base.eval_pose_full(zlib_s, "a_CrouchWalk_RifleNW", frame=23, use_ik=False, strict_no_align=True)["local_q"][itR_s]

    flex_axis_local = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    node_phis_deg = [-40.0, -20.0, 0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]
    node_tols_deg = [ 66.0,  64.0, 64.0, 64.0, 64.0, 58.0, 66.0,  68.0,  72.0,  74.0,  78.0]

    # v1.0.1 高腰三层短蓬裙加强防穿腿曲线：站立 0.0° 纹丝不动，蹲姿/蹲跑/弓步抬高 +14° 并加大前推/上提净空彻底杜绝前大腿穿裙
    chain_specs = [
        (
            0, "L", 0.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 14.0, 78.0, 88.0, 92.0, 92.0, 92.0],
            (2.6, 0.0, 1.8),
            [(80.0, qL_w47, 80.0), (74.0, qL_w0, 80.0)],
        ),
        (
            1, "L", +26.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 74.0, 84.0, 88.0, 88.0, 88.0],
            (2.5, +1.8, 1.7),
            [(80.0, qL_w47, 76.0), (74.0, qL_w0, 76.0)],
        ),
        (
            2, "L", +56.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 34.0, 42.0, 46.0, 46.0, 46.0],
            (1.4, +2.2, 1.0),
            [(80.0, qL_w47, 38.0), (74.0, qL_w0, 38.0)],
        ),
        (
            6, "R", -56.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 34.0, 42.0, 46.0, 46.0, 46.0],
            (1.4, -2.2, 1.0),
            [(80.0, qR_nw23, 38.0)],
        ),
        (
            7, "R", -26.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 74.0, 84.0, 88.0, 88.0, 88.0],
            (2.5, -1.8, 1.7),
            [(80.0, qR_nw23, 76.0)],
        ),
    ]

    R_pel = world[PELVIS][:3, :3]
    M_pel_inv = np.linalg.inv(world[PELVIS])
    skirt_stats = {}

    for c, side, yaw_deg, node_cmds_deg, (sh_fwd, sh_side, sh_up), ext_ancs in chain_specs:
        rname = f"xy0_skirt_{c}"
        ctrl_nm = f"ValveBiped.Bip01_{side}_Thigh"
        vrd_bones.append(rname)

        M_loc = M_pel_inv @ world[rname]
        rot_err = float(np.linalg.norm(M_loc[:3, :3] - np.eye(3)))
        assert rot_err < 1e-5, f"{rname} is not rotation-zeroed! err={rot_err}"

        yr = math.radians(yaw_deg)
        ax_world = np.array([-math.cos(yr), -math.sin(yr), 0.0], dtype=np.float64)
        ax_world /= max(1e-8, float(np.linalg.norm(ax_world)))
        # 用向下 -Z 向量验证旋转 30° 后必然向前 (-Y) 向上 (+Z) 外掀
        v_ch = np.array([0.0, 0.0, -6.0], dtype=np.float64)
        v_rot = p1.axis_angle_mat(ax_world, math.radians(30.0)) @ v_ch
        assert v_rot[2] > v_ch[2] + 0.5 and v_rot[1] < v_ch[1] - 1.5, (
            f"{rname}: arch lift axis failed test! dv={(v_rot - v_ch).round(2)}"
        )
        ax_pel = R_pel.T @ ax_world
        sh_pel = R_pel.T @ np.array([sh_side, -sh_fwd, sh_up], dtype=np.float64)

        q_ctrl_rest = rpk.mat_to_quat_wxyz((M_pel_inv @ world[ctrl_nm])[:3, :3])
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


def stitch_grid_3x2(items: list[tuple[str, Path]], out_path: Path, cell: int = 560, lbl_h: int = 28) -> None:
    canvas = Image.new("RGB", (cell * 3, (cell + lbl_h) * 2), (20, 22, 30))
    dr = ImageDraw.Draw(canvas)
    for idx, (label, p) in enumerate(items):
        r, c = divmod(idx, 3)
        x0, y0 = c * cell, r * (cell + lbl_h)
        dr.rectangle([x0, y0, x0 + cell, y0 + lbl_h], fill=(28, 32, 44))
        dr.text((x0 + 10, y0 + 7), label, fill=(235, 240, 250))
        im = Image.open(p).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + lbl_h))
    canvas.save(out_path)
    print(f"  Stitched 3x2 P3 VRD QA grid -> {out_path}")


def main() -> None:
    # 若曾跑过 P4，务必先清 rollback/pre_p4_jiggle 还原纯净 P3 骨架，防 P4 重跑用旧骨架覆盖
    pre_p4 = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    if pre_p4.exists():
        for fn in ["proportions.smd", "ref.smd", "DefineBones.qci"] + [bf for _, bf in cfg.BODYPART_FILES]:
            if (pre_p4 / fn).is_file():
                shutil.copy2(pre_p4 / fn, cfg.SHARED_DIR / fn)
        shutil.rmtree(pre_p4)

    print("=== [P3 VRD] Step 1: Generating 7-Bone xy0_correctives.vrd (0 Forearm VRD + 2 Foot IK + 5 Skirt) ===")
    _, world = load_proportions_world(cfg.SHARED_DIR / "proportions.smd")
    base_mdl_p = cfg.GAME_BASE_DIR / cfg.ZOEY_3P_MDL_REL
    base_mdl_b = base_mdl_p.read_bytes()
    base_vvd_b = base_mdl_p.with_suffix(".vvd").read_bytes()

    vrd_bones, vrd_summary = write_xy0_vrd(cfg.SHARED_DIR / "xy0_correctives.vrd", world, base_mdl_b, base_vvd_b)
    assert len(vrd_bones) == 7

    p1_rep = json.loads((cfg.QA_SINGLE_DIR / "p1_build_3p_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])
    p1.write_3p_qc(cfg.QC_DIR / "survivor_teenangst_vrd.qc", stage="vrd", eye_z=eye_z, is_light=False)

    print("\n=== [P3 VRD] Step 2: Syncing Materials & Compiling game_vrd via NekoMDL 2.3.0 ===")
    dst_mat = cfg.GAME_VRD_DIR / "materials"
    if dst_mat.exists():
        shutil.rmtree(dst_mat)
    shutil.copytree(cfg.GAME_BASE_DIR / "materials", dst_mat)

    p2.compile_qc(cfg.QC_DIR / "survivor_teenangst_vrd.qc", cfg.GAME_VRD_DIR, cfg.QA_SINGLE_DIR / "p3_nekomdl_vrd.log")

    print("\n=== [P3 VRD] Step 3: Binary Audit + 71-Anim NO_ALIGN & 7-Pose Foot IK Gate ===")
    rep_main = p2.verify_compiled_3p(cfg.GAME_VRD_DIR, "vrd", cfg.EXPECTED_3P_PROCTYPE_VRD, check_gate8=True)

    mdl_b = (cfg.GAME_VRD_DIR / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd_b = (cfg.GAME_VRD_DIR / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    trig_counts = inspect_compiled_vrd_triggers(mdl_b)
    assert set(trig_counts.keys()) == set(vrd_bones), f"VRD bones mismatch: {set(trig_counts.keys()) ^ set(vrd_bones)}"
    assert trig_counts["xy0_foot_l"] == 29 and trig_counts["xy0_foot_r"] == 29

    rem_rep = rtk.verify_compiled_remilia_mdl(
        mdl_b, vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=cfg.EXPECTED_3P_PROCTYPE_VRD,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("xy0_foot_l", "xy0_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="xy0_orig_zoey/vrd",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(mdl_b, vvd_b, ("xy0_foot_l", "xy0_foot_r"), "xy0_orig_zoey/vrd")
    print(f"  [71-Anim NO_ALIGN Gate PASSED]: max_neg_w={skirt_gate['max_neg_w']}, angles={skirt_gate['skirt_angles']}")

    # Step 4: Blender 5.x 蹲姿对比审图
    print("\n=== [P3 VRD] Step 4: Rendering 6-Panel Crouch & Foot Grounding Comparison in Blender 5.x ===")
    render_script = cfg.SINGLE_SCRIPTS_DIR / "p3_render_vrd_qa.py"
    cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python", str(render_script)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (cfg.QA_SINGLE_DIR / "p3_blender_render.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"Blender P3 render failed rc={res.returncode}")

    rdir = cfg.QA_SINGLE_DIR / "p3_renders"
    grid_out = cfg.QA_SINGLE_DIR / "p3_vrd_crouch_qa.png"
    stitch_grid_3x2([
        ("1. VRD High-Angle Top CrouchWalk_RifleN", rdir / "01_base_crouch_pan.png"),
        ("2. VRD High-Angle Top Crouch_Pan", rdir / "02_vrd_crouch_pan.png"),
        ("3. VRD Crouch_Rifle Front", rdir / "03_vrd_crouch_rif.png"),
        ("4. VRD CrouchWalk_RifleN", rdir / "04_vrd_cw_n.png"),
        ("5. VRD CrouchWalk_RifleW (Side)", rdir / "05_vrd_cw_w.png"),
        ("6. VRD Crouch_Pan Foot Grounding CU", rdir / "06_vrd_foot_cu.png"),
    ], grid_out)

    rep = {
        "main": rep_main,
        "vrd_bones": vrd_bones,
        "compiled_triggers": trig_counts,
        "vrd_design": vrd_summary,
        "remilia_sim_gate": rem_rep,
        "skirt_71anim_gate": skirt_gate,
        "qa_grid": str(grid_out),
    }
    (cfg.QA_SINGLE_DIR / "p3_vrd_verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "vrd_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_VRD_DIR / "models", snap / "models")
    shutil.copy2(cfg.SHARED_DIR / "xy0_correctives.vrd", snap / "xy0_correctives.vrd")
    print(f"=== [P3 VRD] ALL PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
