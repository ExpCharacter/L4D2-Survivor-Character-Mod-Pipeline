# -*- coding: utf-8 -*-
"""
P4 三级编译 ③：全量 57 物理骨 Source 1 局部 +Z 无损对齐（禁用 Q_CYC，叶骨按顶点质心对齐，
R3 双胸 base 严格正交基 0x0071）+ 60/20 FPS 动力学仿真 + game_remake 3P（949 序列）& _light（11 序列）编译验证：
1. 首次运行自动备份纯净 P3 骨架与 5 块 bp_*.smd 至 rollback/pre_p4_jiggle/（保证幂等重跑）；
2. 对 57 根物理骨无损对齐局部 +Z 轴（严不动 64 官骨 + 2 足 IK VRD + 5 护裙 VRD）：
   - 主链骨对齐指向子骨单位向量；叶骨调用 fix_jiggle_z_and_params.compute_jiggle_z_aligned_rot()
     严格按加权顶点质心对齐 +Z（严禁使用 legacy Q_CYC）；
   - R3 双胸 base (xy0_breast_{l,r}_base) 精确建正交基：+Z 指 tip、+Y 对齐世界 +Z_world、+X 水平左右；
3. 生成 source/shared/jigglebone.qci：2× R3 胸 base (0x0071) + 55× 锁长 (0x0031)，禁用 pitch_constraint；
4. 运行 1:1 Source 1 CJiggleBones 60/20 FPS 仿真（全部代表链 + R3 has_base_spring 仿真）；
5. 刷新归一化 teenangst_light_anims/dlc1_intro_zoey_idle.smd，用 NekoMDL 2.3.0 编译
   game_remake/models/survivors/survivor_teenangst.mdl & survivor_teenangst_light.mdl；
6. 硬断言 proctype == {0: 64, 2: 7, 5: 57}、R3 base 0x0071 & 父骨 Spine4、其余 55 骨 0x0031、
   静姿 VVD 漂移 < 5e-4"、Remilia 71 动画 NO_ALIGN max_neg_w == 0.0000、Gate 8 Zoey 616/616；
7. 调用 Blender 5.x 渲染 6 宫格审图 qa/single/p4_jiggle_qa.png 并保存里程碑快照 rollback/remake_3p_v0/。
"""
from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import sys
from collections import defaultdict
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
import fix_jiggle_z_and_params as fjz  # noqa: E402
import remilia_foot_ik_kit as rtk  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

BP_FILES = [bf for _, bf in cfg.BODYPART_FILES]

# 显式主链子骨表（串联物理骨 -> 主链子骨；未在此表中的均为叶骨，严格按加权顶点质心对齐 +Z）
PRIMARY_CHILD: dict[str, str] = {}
for _i in range(4):
    PRIMARY_CHILD[f"xy0_foxtail_{_i}"] = f"xy0_foxtail_{_i + 1}"
for _s in ("l", "r"):
    PRIMARY_CHILD[f"xy0_ear_{_s}_0"] = f"xy0_ear_{_s}_1"
    for _i in range(4):
        PRIMARY_CHILD[f"xy0_hairtail_{_s}_{_i}"] = f"xy0_hairtail_{_s}_{_i + 1}"
    PRIMARY_CHILD[f"xy0_sidebell_{_s}_0"] = f"xy0_sidebell_{_s}_1"
    PRIMARY_CHILD[f"xy0_sleeve_{_s}_0"] = f"xy0_sleeve_{_s}_1"
    PRIMARY_CHILD[f"xy0_sleeve_{_s}_1"] = f"xy0_sleeve_{_s}_2"
    for _i in range(3):
        PRIMARY_CHILD[f"xy0_waistrib_{_s}_{_i}"] = f"xy0_waistrib_{_s}_{_i + 1}"
    PRIMARY_CHILD[f"xy0_chestrib_{_s}_0"] = f"xy0_chestrib_{_s}_1"
    PRIMARY_CHILD[f"xy0_breast_{_s}_base"] = f"xy0_breast_{_s}_tip"


def collect_bone_weighted_verts(
    shared_dir: Path,
    nodes: dict[int, tuple[str, int]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """收集每根骨所有加权顶点坐标与权重，供 compute_jiggle_z_aligned_rot() 计算真实质心与等效叶骨长度。"""
    id2nm = {bid: nm for bid, (nm, _) in nodes.items()}
    pts_map: dict[str, list[list[float]]] = defaultdict(list)
    wts_map: dict[str, list[float]] = defaultdict(list)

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
            pos = [float(ps[1]), float(ps[2]), float(ps[3])]
            nl = int(ps[9])
            for k in range(nl):
                bid = int(ps[10 + 2 * k])
                w = float(ps[11 + 2 * k])
                if w > 0.05:
                    bn = id2nm[bid]
                    pts_map[bn].append(pos)
                    wts_map[bn].append(w)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bn, pts in pts_map.items():
        out[bn] = (np.array(pts, dtype=np.float64), np.array(wts_map[bn], dtype=np.float64))
    return out


# 100% 复刻兔女郎小玉 v1.1.0 R3 has_base_spring 三维弹跳参数
R3_BASE_SPRING_PARAMS = {
    "base_mass": 1.5,
    "stiffness": 145.0,
    "damping": 4.2,
    "left_constraint": (-0.32, 0.32),
    "up_constraint": (-0.45, 0.45),
    "forward_constraint": (-0.10, 0.28),
}


def get_xy0_jiggle_spec(bn: str, d_child: float, seg_len: float) -> tuple[float, float, float, float, float]:
    """
    严格按 PLAN_HANDOFF.md 第 4.2 节锁定的 57 根物理骨调参基准返回：
    (length, tip_mass, stiffness, damping, angle_constraint_deg)。
    """
    eff_leaf = max(2.60, min(8.50, seg_len * 1.15)) if seg_len > 0.1 else 3.20

    # 1. R3 双层串联 Q 弹乳摇 (4 骨，100% 复刻兔女郎小玉 v1.1.0)
    if bn in cfg.BREAST_BASE_BONES:
        return (round(max(3.20, min(4.80, d_child)), 2), 1.20, 76.00, 3.40, 15.00)
    if bn in cfg.BREAST_TIP_BONES:
        return (round(max(2.40, min(4.20, eff_leaf * 1.4)), 2), 1.20, 56.00, 2.90, 20.00)

    # 2. 长双马尾 (10 骨: 5x2)
    if bn.startswith("xy0_hairtail_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(4.20, min(8.80, d_child if seg < 4 else max(5.00, eff_leaf))), 2)
        table = {
            0: (6.0, 42.0, 6.8, 18.0),
            1: (6.4, 37.0, 6.1, 22.0),
            2: (6.8, 32.0, 5.4, 25.0),
            3: (7.2, 28.0, 4.8, 29.0),
            4: (7.5, 24.0, 4.2, 32.0),
        }
        tm, k, c, ang = table[seg]
        return (L, tm, k, c, ang)

    # 3. 28.5" 标志性大狐尾 (5 骨，粗蓬松高惯性防塌尾)
    if bn.startswith("xy0_foxtail_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(4.50, min(9.50, d_child if seg < 4 else max(5.00, eff_leaf))), 2)
        table = {
            0: (2.0, 68.0, 7.8, 16.0),
            1: (2.2, 58.0, 7.0, 19.0),
            2: (2.5, 50.0, 6.2, 22.0),
            3: (2.8, 42.0, 5.6, 25.0),
            4: (3.0, 36.0, 5.0, 28.0),
        }
        tm, k, c, ang = table[seg]
        return (L, tm, k, c, ang)

    # 4. 头顶狐耳 (4 骨: 2x2，高刚度防共振防塌耳)
    if bn.startswith("xy0_ear_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(2.60, min(5.50, d_child if seg == 0 else max(2.80, eff_leaf))), 2)
        return (L, 1.0, 135.0, 11.2, 14.0) if seg == 0 else (L, 1.0, 95.0, 8.5, 20.0)

    # 5. 耳侧垂发 & 红绳铃铛 (4 骨: 2x2)
    if bn.startswith("xy0_sidebell_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(3.20, min(6.20, d_child if seg == 0 else max(3.40, eff_leaf))), 2)
        return (L, 1.5, 72.0, 7.2, 18.0) if seg == 0 else (L, 1.5, 58.0, 6.2, 24.0)

    # 6. 前刘海 & 鬓角 (5 骨，高刚度保守限角防穿脸)
    if bn == "xy0_bang_m":
        return (round(max(3.40, min(5.80, eff_leaf)), 2), 1.0, 185.0, 16.0, 11.0)
    if bn.startswith("xy0_bang_f_"):
        return (round(max(3.60, min(6.20, eff_leaf)), 2), 1.0, 160.0, 14.5, 13.0)
    if bn.startswith("xy0_bang_s_"):
        return (round(max(3.80, min(6.60, eff_leaf)), 2), 1.0, 145.0, 13.0, 16.0)

    # 7. 超宽大振袖/广袖垂摆 (6 骨: 3x2，奔跑/持枪柔顺不乱甩穿胸)
    if bn.startswith("xy0_sleeve_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(4.20, min(9.00, d_child if seg < 2 else max(4.80, eff_leaf))), 2)
        table = {
            0: (2.0, 72.0, 7.5, 16.0),
            1: (2.8, 56.0, 6.5, 20.0),
            2: (3.5, 44.0, 5.5, 24.0),
        }
        tm, k, c, ang = table[seg]
        return (L, tm, k, c, ang)

    # 8. 后腰 40" 超长双飘带 (8 骨: 4x2)
    if bn.startswith("xy0_waistrib_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(6.00, min(14.50, d_child if seg < 3 else max(7.50, eff_leaf))), 2)
        table = {
            0: (3.5, 58.0, 6.8, 16.0),
            1: (4.2, 46.0, 5.8, 21.0),
            2: (4.8, 36.0, 5.0, 26.0),
            3: (5.5, 28.0, 4.4, 30.0),
        }
        tm, k, c, ang = table[seg]
        return (L, tm, k, c, ang)

    # 9. 胸前 12" 蝴蝶结双飘带 (4 骨: 2x2)
    if bn.startswith("xy0_chestrib_"):
        seg = int(bn.rsplit("_", 1)[1])
        L = round(max(4.00, min(8.00, d_child if seg == 0 else max(4.50, eff_leaf))), 2)
        return (L, 1.8, 72.0, 7.4, 16.0) if seg == 0 else (L, 2.2, 52.0, 5.8, 24.0)

    # 10. 后 3 链短蓬裙根骨 (xy0_skirt_{3,4,5}) + 前/侧 4 下摆骨 (xy0_skirt_hem_{0,1,2,7} 轻质高刚防重力回垂穿大腿)
    if bn in cfg.SKIRT_PHYS_ROOT_BONES:
        return (round(max(4.80, min(8.50, eff_leaf)), 2), 2.2, 66.0, 7.4, 16.0)
    if bn in cfg.SKIRT_HEM_BONES:
        return (round(max(4.20, min(7.50, eff_leaf)), 2), 0.6, 185.0, 15.0, 9.0)

    raise ValueError(f"Unexpected jigglebone: {bn}")


def build_jigglebone_qci(jnames: list[str], specs: dict[str, tuple[float, float, float, float, float]]) -> str:
    lines = [
        "// Tushan Xiaoyu (Orig) Zoey — 57 JiggleBones (Source 1 +Z aligned, zero pitch_constraint)",
        "// - R3 Dual-Layer Breast (4 bones): xy0_breast_l/r_base [0x0071] -> xy0_breast_l/r_tip [0x0031]",
        "// - Remaining 53 bones [0x0031 length-locked]: 7 Skirt + 5 FoxTail + 4 Ear + 10 HairTail + 4 SideBell + 5 Bangs + 6 Sleeve + 8 WaistRib + 4 ChestRib",
        "",
    ]
    bs = R3_BASE_SPRING_PARAMS
    for bn in jnames:
        length, tip_mass, stiff, damp, ang = specs[bn]
        lines.append(f'$jigglebone "{bn}" {{')
        lines.append("    is_flexible {")
        lines.append(f"        length {length:.2f}")
        lines.append(f"        tip_mass {tip_mass:.2f}")
        lines.append(f"        pitch_stiffness {stiff:.2f}")
        lines.append(f"        pitch_damping {damp:.2f}")
        lines.append(f"        yaw_stiffness {stiff:.2f}")
        lines.append(f"        yaw_damping {damp:.2f}")
        lines.append("        along_stiffness 100")
        lines.append("        along_damping 0")
        lines.append(f"        angle_constraint {ang:.2f}")
        lines.append("    }")
        if bn in cfg.BREAST_BASE_BONES:
            lines.append("    has_base_spring {")
            lines.append(f"        base_mass {bs['base_mass']:.2f}")
            lines.append(f"        stiffness {bs['stiffness']:.2f}")
            lines.append(f"        damping {bs['damping']:.2f}")
            lines.append(f"        left_constraint {bs['left_constraint'][0]:.2f} {bs['left_constraint'][1]:.2f}")
            lines.append("        left_friction 0")
            lines.append(f"        up_constraint {bs['up_constraint'][0]:.2f} {bs['up_constraint'][1]:.2f}")
            lines.append("        up_friction 0")
            lines.append(f"        forward_constraint {bs['forward_constraint'][0]:.2f} {bs['forward_constraint'][1]:.2f}")
            lines.append("        forward_friction 0")
            lines.append("    }")
        lines.append("}")
    return "\n".join(lines) + "\n"


def sim_r3_breast_base_spring_verify() -> dict:
    bs = R3_BASE_SPRING_PARAMS
    k, c, bm = bs["stiffness"], bs["damping"], bs["base_mass"]
    lo_x, hi_x = bs["left_constraint"]
    lo_y, hi_y = bs["up_constraint"]
    lo_z, hi_z = bs["forward_constraint"]

    def run_case(dt: float, steps: int, goal_fn):
        pos = goal_fn(0.0).copy()
        last_pos = pos.copy()
        vel = np.zeros(3, dtype=np.float64)
        accel = np.zeros(3, dtype=np.float64)
        max_abs = np.zeros(3, dtype=np.float64)
        min_fwd, max_fwd = 0.0, 0.0
        osc_peaks, prev_dy, prev_sgn = 0, 0.0, 0
        for s in range(1, steps + 1):
            t = s * dt
            goal = goal_fn(t)
            accel[2] -= bm
            accel += k * (goal - pos) - c * vel
            vel += accel * dt
            pos += vel * dt
            accel[:] = 0.0
            d = pos - goal
            lx = float(np.clip(d[0], lo_x, hi_x))
            ly = float(np.clip(d[2], lo_y, hi_y))
            lz = float(np.clip(-d[1], lo_z, hi_z))
            pos = goal + np.array([lx, -lz, ly], dtype=np.float64)
            vel = (pos - last_pos) / dt
            last_pos = pos.copy()
            assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)), "NaN/Inf explosion!"
            max_abs = np.maximum(max_abs, np.abs([lx, ly, lz]))
            min_fwd, max_fwd = min(min_fwd, lz), max(max_fwd, lz)
            dy = ly - prev_dy
            sgn = 1 if dy > 1e-4 else (-1 if dy < -1e-4 else prev_sgn)
            if prev_sgn != 0 and sgn != prev_sgn and abs(ly) > 0.05:
                osc_peaks += 1
            prev_sgn, prev_dy = sgn, ly
        return {
            "max_left_in": round(float(max_abs[0]), 4),
            "max_up_in": round(float(max_abs[1]), 4),
            "fwd_range_in": [round(float(min_fwd), 4), round(float(max_fwd), 4)],
            "bounce_reversals": osc_peaks,
            "final_err_z_in": round(float(pos[2] - goal_fn(steps * dt)[2]), 4),
        }

    r_rest = run_case(1.0 / 60.0, 120, lambda t: np.zeros(3))
    r_land = run_case(1.0 / 60.0, 120, lambda t: np.array([0.0, 0.0, max(0.0, (0.15 - t) * 180.0)]))
    r_run = run_case(1.0 / 60.0, 180, lambda t: np.array([1.2 * math.sin(2 * math.pi * 1.4 * t), -220.0 * t, 1.8 * math.sin(2 * math.pi * 2.8 * t)]))
    r_low20 = run_case(1.0 / 20.0, 80, lambda t: np.array([4.5 * math.sin(2 * math.pi * 3.0 * t), -240.0 * t, 3.2 * math.sin(2 * math.pi * 3.0 * t)]))

    assert abs(r_rest["final_err_z_in"]) < 0.03
    assert r_land["bounce_reversals"] >= 3
    assert r_land["fwd_range_in"][0] >= lo_z - 1e-4
    return {"rest_60fps": r_rest, "jump_land_60fps": r_land, "sprint_60fps": r_run, "violent_20fps": r_low20}


def rewrite_smd_skeleton_hp(path: Path, new_locals: dict[int, tuple[np.ndarray, tuple[float, float, float]]]) -> None:
    lines, _, _, skel_line_idx, _, _ = fjz.parse_smd_skeleton(path)
    out = list(lines)
    for bid, (p, r) in new_locals.items():
        li = skel_line_idx[bid]
        m_ind = re.match(r"^(\s*)", out[li])
        ind = m_ind.group(1) if m_ind else ""
        out[li] = f"{ind}{bid} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_definebones_qci_hp(
    path: Path,
    nodes: dict[int, tuple[str, int]],
    new_locals: dict[int, tuple[np.ndarray, tuple[float, float, float]]],
    header_comment: str,
) -> None:
    lines = [header_comment]
    for bid in sorted(nodes.keys()):
        nm, par = nodes[bid]
        pnm = nodes[par][0] if par >= 0 else ""
        p, (rx, ry, rz) = new_locals[bid]
        lines.append(
            f'$definebone "{nm}" "{pnm}" '
            f"{p[0]:.8f} {p[1]:.8f} {p[2]:.8f} "
            f"{math.degrees(ry):.8f} {math.degrees(rz):.8f} {math.degrees(rx):.8f} 0 0 0 0 0 0"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def inspect_compiled_jiggle_full(mdl_bytes: bytes) -> dict[str, dict]:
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
            jflags, jlen, jmass = struct.unpack_from("<iff", mdl_bytes, joff)
            bm, bst, bd, bminl, bmaxl, _, bminu, bmaxu, _, bminf, bmaxf, _ = struct.unpack_from("<12f", mdl_bytes, joff + 72)
            entry = {
                "flags": jflags,
                "flags_hex": f"0x{jflags:04x}",
                "length": round(float(jlen), 3),
                "tip_mass": round(float(jmass), 3),
            }
            if jflags & 0x40:
                entry["base_spring"] = {
                    "base_mass": round(float(bm), 3),
                    "base_stiffness": round(float(bst), 3),
                    "base_damping": round(float(bd), 3),
                    "left": [round(float(bminl), 3), round(float(bmaxl), 3)],
                    "up": [round(float(bminu), 3), round(float(bmaxu), 3)],
                    "forward": [round(float(bminf), 3), round(float(bmaxf), 3)],
                }
            res[bname] = entry
    return res


def extract_vvd_positions(vvd_path: Path) -> np.ndarray:
    vvd = Vvd(ByteIO(vvd_path.read_bytes()))
    vvd.read()
    arr = np.asarray(vvd.lod_data[0]["vertex"], dtype=np.float64)
    del vvd
    return arr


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
    print(f"  Stitched 3x2 P4 Jiggle QA grid -> {out_path}")


def main() -> None:
    backup_dir = cfg.ROLLBACK_DIR / "pre_p4_jiggle"
    src_files = ["proportions.smd", "ref.smd", "DefineBones.qci"] + BP_FILES
    if not backup_dir.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        for fn in src_files:
            shutil.copy2(cfg.SHARED_DIR / fn, backup_dir / fn)
        print(f"=== [P4] Created pristine pre-P4 backup at {backup_dir} ===")
    else:
        print(f"=== [P4] Restoring pristine pre-P4 skeleton from {backup_dir} for idempotent run ===")
        for fn in src_files:
            shutil.copy2(backup_dir / fn, cfg.SHARED_DIR / fn)

    print("\n=== [P4] Step 1: Lossless +Z Alignment for All 57 JiggleBones (Zero Legacy Q_CYC) ===")
    _, nodes_p, loc_p, _, world_p, n2i_p = fjz.parse_smd_skeleton(cfg.SHARED_DIR / "proportions.smd")
    _, nodes_r, loc_r, _, world_r, n2i_r = fjz.parse_smd_skeleton(cfg.SHARED_DIR / "ref.smd")

    jnames = list(cfg.ALL_57_JIGGLE_BONES)
    jset = set(jnames)
    assert len(jnames) == 57

    weighted_verts = collect_bone_weighted_verts(cfg.SHARED_DIR, nodes_p)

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
        orig = M_old[:3, 3]
        if nm in cfg.BREAST_BASE_BONES:
            c_nm = PRIMARY_CHILD[nm]
            dv = world_p[c_nm][:3, 3] - orig
            d_ch = float(np.linalg.norm(dv))
            z_ax = dv / d_ch
            w_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            y_ax = w_up - float(np.dot(w_up, z_ax)) * z_ax
            y_ax /= float(np.linalg.norm(y_ax))
            x_ax = np.cross(y_ax, z_ax)
            x_ax /= float(np.linalg.norm(x_ax))
            R_new = np.column_stack([x_ax, y_ax, z_ax])
            seg_len = d_ch
            target_dir = z_ax
            mode_align = f"child:{c_nm}+r3_up_ortho"
        elif nm in PRIMARY_CHILD:
            c_nm = PRIMARY_CHILD[nm]
            c_orig = world_p[c_nm][:3, 3]
            R_new, seg_len = fjz.compute_jiggle_z_aligned_rot(R_old, orig, child_origin=c_orig)
            d_ch = seg_len
            target_dir = (c_orig - orig) / max(d_ch, 1e-12)
            mode_align = f"child:{c_nm}"
        else:
            d_ch = 0.0
            pts, wts = weighted_verts.get(nm, (None, None))
            assert pts is not None and len(pts) > 0, f"Leaf jigglebone {nm} has 0 weighted verts!"
            R_new, seg_len = fjz.compute_jiggle_z_aligned_rot(
                R_old, orig, child_origin=None, weighted_vert_positions=pts, vert_weights=wts
            )
            cent = (pts * wts[:, None]).sum(axis=0) / float(wts.sum())
            target_dir = (cent - orig) / max(float(np.linalg.norm(cent - orig)), 1e-12)
            mode_align = "leaf:vertex_centroid"

        dot_z = float(np.dot(R_new[:, 2], target_dir))
        min_dot_all = min(min_dot_all, dot_z)
        assert dot_z > 0.999999, f"+Z alignment failed on {nm}: dot={dot_z}"
        assert float(np.linalg.norm(R_new.T @ R_new - np.eye(3))) < 1e-12
        assert abs(float(np.linalg.det(R_new)) - 1.0) < 1e-12

        M_new = np.eye(4, dtype=np.float64)
        M_new[:3, :3] = R_new
        M_new[:3, 3] = orig
        world_p_new[nm] = M_new
        Q_by_name[nm] = R_old.T @ R_new
        specs[nm] = get_xy0_jiggle_spec(nm, d_ch, seg_len)
        align_report[nm] = {
            "mode": mode_align,
            "dot_Z_target": round(dot_z, 8),
            "d_child": round(d_ch, 3),
            "seg_len": round(seg_len, 3),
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
        f"  min(Z·dir)={min_dot_all:.8f}, world_pos_err={max_pos_err_p:.2e}\", "
        f"rot_err={max_mat_err_p:.2e}, ref_vs_prop_rot_diff={max_rot_diff_rp:.2e} rad, "
        f"64_non_zoey_delta=(pos:{max_sec_pos_diff_rp:.2e}\", rot:{max_sec_rot_diff_rp:.2e} rad)"
    )
    assert max_pos_err_p < 1e-6 and max_pos_err_r < 1e-6
    assert max_mat_err_p < 1e-6 and max_rot_diff_rp < 1e-6
    assert max_sec_pos_diff_rp < 1e-6 and max_sec_rot_diff_rp < 1e-6

    print("\n=== [P4] Step 2: 1:1 Source 1 CJiggleBones 60/20 FPS Simulation (Incl. R3 Base Spring) ===")
    sim_chains = [
        ("大狐尾 5 节 foxtail_0..4", [f"xy0_foxtail_{i}" for i in range(5)]),
        ("左长双马尾 5 节 hairtail_l_0..4", [f"xy0_hairtail_l_{i}" for i in range(5)]),
        ("左狐耳 2 节 ear_l_0..1", ["xy0_ear_l_0", "xy0_ear_l_1"]),
        ("左耳侧铃铛 2 节 sidebell_l_0..1", ["xy0_sidebell_l_0", "xy0_sidebell_l_1"]),
        ("中前刘海 bang_m", ["xy0_bang_m"]),
        ("左大广袖 3 节 sleeve_l_0..2", [f"xy0_sleeve_l_{i}" for i in range(3)]),
        ("左后腰 40\" 飘带 4 节 waistrib_l_0..3", [f"xy0_waistrib_l_{i}" for i in range(4)]),
        ("左胸前 12\" 飘带 2 节 chestrib_l_0..1", ["xy0_chestrib_l_0", "xy0_chestrib_l_1"]),
        ("前裙下摆 skirt_hem_0", ["xy0_skirt_hem_0"]),
        ("后裙根 skirt_4", ["xy0_skirt_4"]),
        ("R3 左胸双层串联 breast_l_base->tip", ["xy0_breast_l_base", "xy0_breast_l_tip"]),
        ("R3 右胸双层串联 breast_r_base->tip", ["xy0_breast_r_base", "xy0_breast_r_tip"]),
    ]
    sim_summary = {}
    for slabel, chain in sim_chains:
        fjz.sim_chain_verify(rec_world_p, nodes_p, n2i_p, specs, chain, slabel)
        sim_summary[slabel] = {"chain": chain, "status": "PASS_60FPS_AND_20FPS"}

    r3_spring_sim = sim_r3_breast_base_spring_verify()
    print(f"  [R3 Breast Base Spring 60/20 FPS Sim PASS]: {json.dumps(r3_spring_sim, ensure_ascii=False)}")

    print("\n=== [P4] Step 3: Writing Aligned Skeletons, jigglebone.qci, Normalized _light Anims & Remake QCs ===")
    rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "proportions.smd", new_loc_p)
    rewrite_smd_skeleton_hp(cfg.SHARED_DIR / "ref.smd", new_loc_r)
    for fn in BP_FILES:
        rewrite_smd_skeleton_hp(cfg.SHARED_DIR / fn, new_loc_p)
    write_definebones_qci_hp(
        cfg.SHARED_DIR / "DefineBones.qci",
        nodes_p,
        new_loc_p,
        "// Tushan Xiaoyu (Orig) Zoey 128-bone hierarchy (57 JiggleBones +Z aligned, R3 breast ortho-basis)",
    )
    (cfg.SHARED_DIR / "jigglebone.qci").write_text(build_jigglebone_qci(jnames, specs), encoding="utf-8")

    # 同步刷新 _light 过场动画归一化（对齐最新 +Z 对齐后的 ref.smd）
    nodes_list = [(bid, nm, par) for bid, (nm, par) in sorted(nodes_r.items())]
    p1.filter_and_normalize_anim_smds(set(n2i_r.keys()), rec_world_r, nodes_list)

    p1_rep = json.loads((cfg.QA_SINGLE_DIR / "p1_build_3p_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])
    p1.write_3p_qc(cfg.QC_DIR / "survivor_teenangst.qc", stage="remake", eye_z=eye_z, is_light=False)
    p1.write_3p_qc(cfg.QC_DIR / "survivor_teenangst_light.qc", stage="remake", eye_z=eye_z, is_light=True)

    print("\n=== [P4] Step 4: Compiling game_remake 3P (949 seqs) & _light (11 seqs) via NekoMDL 2.3.0 ===")
    dst_mat = cfg.GAME_REMAKE_DIR / "materials" / cfg.MAT_ROOT_3P
    if dst_mat.exists():
        shutil.rmtree(dst_mat)
    shutil.copytree(cfg.GAME_BASE_DIR / "materials" / cfg.MAT_ROOT_3P, dst_mat)

    p2.compile_qc(cfg.QC_DIR / "survivor_teenangst.qc", cfg.GAME_REMAKE_DIR, cfg.QA_SINGLE_DIR / "p4_nekomdl_remake3p.log")
    p2.compile_qc(cfg.QC_DIR / "survivor_teenangst_light.qc", cfg.GAME_REMAKE_DIR, cfg.QA_SINGLE_DIR / "p4_nekomdl_light3p.log")

    print("\n=== [P4] Step 5: Binary Gates (proctype={0:64,2:7,5:57}, R3 0x0071, VVD <5e-4\", 71-Anim NO_ALIGN, Gate 8) ===")
    expect_proc = cfg.EXPECTED_3P_PROCTYPE_REMAKE
    rep_main = p2.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", expect_proc, check_gate8=True, is_light=False)
    rep_light = p2.verify_compiled_3p(cfg.GAME_REMAKE_DIR, "remake", expect_proc, check_gate8=False, is_light=True)

    rem_mdl_p = cfg.GAME_REMAKE_DIR / cfg.ZOEY_3P_MDL_REL
    rem_lmdl_p = cfg.GAME_REMAKE_DIR / cfg.ZOEY_LIGHT_MDL_REL
    rem_mdl_b = rem_mdl_p.read_bytes()
    jflags_main = inspect_compiled_jiggle_full(rem_mdl_b)
    jflags_light = inspect_compiled_jiggle_full(rem_lmdl_p.read_bytes())
    assert len(jflags_main) == 57 and len(jflags_light) == 57

    # 校验 R3 胸 base 父骨为 Spine4、flags == 0x0071，其余 55 骨 flags == 0x0031
    _nb, _bi = struct.unpack_from("<2i", rem_mdl_b, 156)
    _bnms, _bpars = [], []
    for _i in range(_nb):
        _bo = _bi + _i * 216
        _szi, _pa = struct.unpack_from("<2i", rem_mdl_b, _bo)
        _bnms.append(rem_mdl_b[_bo + _szi : rem_mdl_b.index(b"\x00", _bo + _szi)].decode("ascii", errors="replace"))
        _bpars.append(_pa)
    _par_map = {_bnms[i]: (_bnms[_bpars[i]] if _bpars[i] >= 0 else "") for i in range(_nb)}
    for _bb in cfg.BREAST_BASE_BONES:
        assert _par_map[_bb] == "ValveBiped.Bip01_Spine4", f"{_bb} parent must be Spine4, got {_par_map[_bb]}"

    for tag, jf in (("main", jflags_main), ("light", jflags_light)):
        for bn, v in jf.items():
            if bn in cfg.BREAST_BASE_BONES:
                assert v["flags"] == 0x0071, f"[{tag}] R3 breast base {bn} expected 0x0071, got {v}"
                bs_bin = v["base_spring"]
                assert abs(bs_bin["base_stiffness"] - R3_BASE_SPRING_PARAMS["stiffness"]) < 0.1
                assert abs(bs_bin["up"][1] - R3_BASE_SPRING_PARAMS["up_constraint"][1]) < 0.01
                assert abs(bs_bin["forward"][0] - R3_BASE_SPRING_PARAMS["forward_constraint"][0]) < 0.01
            else:
                assert v["flags"] == 0x0031, f"[{tag}] Jiggle {bn} expected 0x0031, got {v}"
    print(f"  [Binary mstudiojigglebone_t PASS]: 2x R3 base == 0x0071 (parent=Spine4), 55x others == 0x0031")

    # 静姿 VVD 零漂移校验 (< 5e-4")
    v_vrd = extract_vvd_positions((cfg.GAME_VRD_DIR / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd"))
    v_rem = extract_vvd_positions(rem_mdl_p.with_suffix(".vvd"))
    assert v_vrd.shape == v_rem.shape
    max_vvd_drift = float(np.max(np.linalg.norm(v_rem - v_vrd, axis=1)))
    print(f"  [Rest VVD Drift] game_vrd -> game_remake max_drift = {max_vvd_drift:.6e}\" (gate < 5e-4\")")
    assert max_vvd_drift < 5e-4, f"Rest mesh drifted after +Z alignment: {max_vvd_drift}"

    # 复验 Remilia 71 动画 & 7 姿接地 + 5 护裙 VRD 零负 w
    rem_vvd_b = rem_mdl_p.with_suffix(".vvd").read_bytes()
    rem_ik = rtk.verify_compiled_remilia_mdl(
        rem_mdl_b, rem_vvd_b,
        expected_bones=cfg.EXPECTED_3P_BONES,
        expected_proctype=expect_proc,
        expected_foot_z=cfg.FOOT_IK_TARGET_Z,
        helper_names=("xy0_foot_l", "xy0_foot_r"),
        check_poses=True,
        check_70_anims=True,
        label="xy0_orig_zoey/remake",
    )
    skirt_gate = b1.verify_all_skirt_and_foot_vrd_zero_neg_w(rem_mdl_b, rem_vvd_b, ("xy0_foot_l", "xy0_foot_r"), "xy0_orig_zoey/remake")
    print(f"  [Post-P4 71-Anim NO_ALIGN Gate PASS]: max_neg_w={skirt_gate['max_neg_w']}")

    # Step 6: Blender 5.x 6 宫格审图
    print("\n=== [P4] Step 6: Rendering 6-Panel R3 Breast, Jiggle & _light QA Sheet in Blender 5.x ===")
    render_script = cfg.SINGLE_SCRIPTS_DIR / "p4_render_jiggle_qa.py"
    cmd = [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "--python", str(render_script)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (cfg.QA_SINGLE_DIR / "p4_blender_render.log").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-2000:])
        print(res.stderr[-2000:])
        raise RuntimeError(f"Blender P4 render failed rc={res.returncode}")

    rdir = cfg.QA_SINGLE_DIR / "p4_renders"
    grid_out = cfg.QA_SINGLE_DIR / "p4_jiggle_qa.png"
    stitch_grid_3x2([
        ("1. Remake 3P Rest Front (0-Drift)", rdir / "01_rest_front.png"),
        ("2. Remake 3P Rest Back (Tail/Ribbons)", rdir / "02_rest_back.png"),
        ("3. R3 Breast Bounce UP (+0.38\"/+0.20\")", rdir / "03_r3_bounce_up.png"),
        ("4. R3 Breast Bounce DOWN (-0.38\"/-0.10\")", rdir / "04_r3_bounce_down.png"),
        ("5. RunN Jiggle Sim (Tail/Sleeves/Ribbons)", rdir / "05_run_jiggle_sim.png"),
        ("6. Cutscene _light (11 Seqs) Front", rdir / "06_light_front.png"),
    ], grid_out)

    out_json = {
        "stage": "remake_3p",
        "main": rep_main,
        "light": rep_light,
        "jigglebone_count": len(jflags_main),
        "r3_breast_base_flags": "0x0071",
        "other_55_flags": "0x0031",
        "min_Z_dot_target": round(min_dot_all, 8),
        "world_pos_err_prop": max_pos_err_p,
        "world_pos_err_ref": max_pos_err_r,
        "ref_vs_prop_rot_diff": max_rot_diff_rp,
        "non_zoey_64_pos_delta_max": max_sec_pos_diff_rp,
        "non_zoey_64_rot_delta_max": max_sec_rot_diff_rp,
        "rest_vvd_max_drift_vs_vrd": max_vvd_drift,
        "r3_base_spring_sim": r3_spring_sim,
        "sim_chains": sim_summary,
        "remilia_sim_gate": rem_ik,
        "skirt_71anim_gate": skirt_gate,
        "jigglebones": align_report,
        "compiled_jiggle_flags": jflags_main,
        "qa_grid": str(grid_out),
    }
    (cfg.QA_SINGLE_DIR / "p4_jiggle_sim.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")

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
