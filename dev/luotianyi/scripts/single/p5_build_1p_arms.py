# -*- coding: utf-8 -*-
"""
P5 原生 59 骨 + 4 根双节锁长物理飘带骨 = 63 骨 Louis 1P 全细节手模构建 (models/weapons/arms/v_arms_louis.mdl)：
1. 直接从官方 left4dead2_dlc2 提取的 references/official_v_arms_louis_dlc2.mdl 读取 100% 原生 59 骨 Bind Pose（0 误差复现），
   并在 #59..#62 追加 4 根局部 +Z 严格对齐垂丝带方向的锁长物理骨 (0x0031)：
   - #59 lty_1p_wrib_l_0 (父 ValveBiped.Bip01_L_Hand) -> #60 lty_1p_wrib_l_1 (父 lty_1p_wrib_l_0)
   - #61 lty_1p_wrib_r_0 (父 ValveBiped.Bip01_R_Hand) -> #62 lty_1p_wrib_r_1 (父 lty_1p_wrib_r_0)
   idle 序列标志严格为 0x0（不加 loop）；仅前 59 骨写 $bonemerge，4 根物理骨纯粹由 $jigglebone 驱动；
2. 完整保留《极昼星蝶 · 夜蝶回响圆舞曲 · 洛天依》手模全部 6 大类细节（零删减）：
   - [10] 身体 (lty_body)：完整保留半透明泡袖内侧手臂皮肤（绝不裁掉防空心断臂），沿 UpperArm t_ua >= 0.20 干净截断，
     每侧唯一 13 顶肩口闭环平滑延展 3 环纯肤色封闭穹顶至 |X| = 2.45"（100% 纯 UpperArm）；
   - [11] 指甲 (lty_body)：全部 10 片蓝色美甲（260 面，自动剔除脚趾甲，严格保护末节零拉扯）；
   - [12] 丝带 (lty_palette_cloth)：上臂/前臂缠绕交叉丝带 + 左右手腕蝴蝶结本体 + 左右手腕双条长垂坠飘带（4 骨物理飘动！）；
   - [27] 手镯 (lty_crystal)：左右不对称水晶手镯（1,464 面）；
   - [53] 金边 (lty_palette_gold)：薄纱泡泡袖袖口与肩花瓣金边（2,056 面）；
   - [54] 手袖 (lty_sleeve)：半透明薄纱泡泡袖（4,884 面，已烘焙 [55] 手袖AL 金线），写出 SMD 时强制排于所有不透明材质之后防透明排序穿帮；
3. 36 关节 4x4 仿射对齐（使用 PMX 原生 *先 指尖骨）+ 30 节指骨严格对齐官方正交基 + 远端四指 2D 掌平面 TPS 零剪切场 + 解剖 MCP 重构；
4. 前臂 C1 连续旋前权重（手臂皮肤、缠绕丝带、泡袖、金边、手镯同频零穿袖、零麻花扭腕）；
5. 5 份零重复 VTF 纯 VertexLitGeneric 1P VMT，NekoMDL 2.3.0 编译 + 全量二进制硬门禁验收 + rollback/arms_1p_v0/。
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import luotianyi_config as cfg
import build_3p as b3p
import build_materials as bmat
import compile_and_verify_base as cbase

sys.path.insert(0, str(cfg.SUGAR_8IN1_DIR / "scripts"))
sys.path.insert(0, str(cfg.SOURCEIO_PARENT))
from config_8in1 import inspect_mdl_bytes  # noqa: E402
from verify_8in1 import verify_vvd_bytes  # noqa: E402
from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49  # noqa: E402
from SourceIO.library.source1.vvd import Vvd  # noqa: E402
from SourceIO.library.utils.byte_io_mdl import ByteIO  # noqa: E402

P = "ValveBiped.Bip01_"
SIDES = (("左", "L"), ("右", "R"))
FINGER_PMX = (
    ("親指０", "親指１", "親指２", "親指先"),
    ("人指１", "人指２", "人指３", "人指先"),
    ("中指１", "中指２", "中指３", "中指先"),
    ("薬指１", "薬指２", "薬指３", "薬指先"),
    ("小指１", "小指２", "小指３", "小指先"),
)


def smoothstep01(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def norm_vec(v: np.ndarray) -> np.ndarray:
    ln = float(np.linalg.norm(v))
    return v / ln if ln > 1e-10 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def key_finger(side_u: str, digit: int, seg: int) -> str:
    return f"{P}{side_u}_Finger{digit}{seg if seg else ''}"


def build_frame(axis: np.ndarray, across: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    x = norm_vec(axis)
    proj = across - x * float(np.dot(x, across))
    if float(np.linalg.norm(proj)) < 1e-4 and fallback is not None:
        proj = fallback - x * float(np.dot(x, fallback))
    y = norm_vec(proj)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def build_z_aligned_frame(z_dir: np.ndarray, hint_x: np.ndarray) -> np.ndarray:
    """构造严格右手正交旋转矩阵，使 col[2] (+Z) == norm_vec(z_dir)（满足 Source 1 $jigglebone +Z 轴约定）。"""
    z = norm_vec(z_dir)
    proj = hint_x - z * float(np.dot(hint_x, z))
    if float(np.linalg.norm(proj)) < 1e-4:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(z[0])) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        proj = alt - z * float(np.dot(alt, z))
    x = norm_vec(proj)
    y = norm_vec(np.cross(z, x))
    x = norm_vec(np.cross(y, z))
    R = np.column_stack([x, y, z])
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-6
    return R


def palm_frame(pts: dict[str, np.ndarray], side_u: str) -> np.ndarray:
    b = f"{P}{side_u}_"
    return build_frame(pts[b + "Finger2"] - pts[b + "Hand"], pts[b + "Finger1"] - pts[b + "Finger4"])


def reduced_weights_dict(wdict: dict[str, float]) -> dict[str, float]:
    top = sorted(((n, float(w)) for n, w in wdict.items() if float(w) > 1e-6), key=lambda kv: (-kv[1], kv[0]))[:3]
    tot = sum(w for _, w in top)
    if tot <= 1e-9:
        return {}
    return {n: w / tot for n, w in top}


def reduced_weights_list(wdict: dict[str, float]) -> list[tuple[str, float]]:
    d = reduced_weights_dict(wdict)
    return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))


def forearm_wrist_blend(t: float) -> tuple[float, float, float, float]:
    """官方 C1 前臂旋前连续权重曲线（Forearm / Forearm_driven / Driven_ulna / Hand）。"""
    t = float(t)
    if t <= 0.15:
        return 1.0, 0.0, 0.0, 0.0
    if t >= 1.10:
        return 0.0, 0.0, 0.0, 1.0
    w_fa = max(0.0, 1.0 - smoothstep01((t - 0.15) / 0.50)) * 0.85
    w_fd = math.sin(max(0.0, min(1.0, (t - 0.12) / 0.78)) * math.pi) * 0.52
    if t < 0.18:
        w_du = 0.0
    elif t <= 0.74:
        w_du = smoothstep01((t - 0.18) / 0.56) * 0.82
    elif t <= 1.00:
        w_du = 0.82 - smoothstep01((t - 0.74) / 0.26) * 0.42
    else:
        w_du = 0.40 * (1.0 - smoothstep01((t - 1.00) / 0.10))
    if t <= 0.70:
        w_hand = 0.0
    elif t <= 1.00:
        w_hand = smoothstep01((t - 0.70) / 0.30) * 0.62
    else:
        w_hand = 0.62 + smoothstep01((t - 1.00) / 0.10) * 0.38
    tot = w_fa + w_fd + w_du + w_hand
    if tot <= 1e-8:
        return 1.0, 0.0, 0.0, 0.0
    return w_fa / tot, w_fd / tot, w_du / tot, w_hand / tot


def load_official_louis_59_skeleton() -> tuple[list[tuple[int, str, int]], dict[str, np.ndarray], MdlV49]:
    """直接从官方 left4dead2_dlc2 提取的 v_arms_louis.mdl 读取 100% 原生 59 骨位置与旋转！"""
    off_p = cfg.REFERENCES_DIR / "official_v_arms_louis_dlc2.mdl"
    assert off_p.is_file(), f"Missing official dlc2 Louis 1P MDL: {off_p}"
    raw = off_p.read_bytes()
    mdl = MdlV49(ByteIO(raw))
    mdl.read()
    assert len(mdl.bones) == cfg.EXPECTED_1P_BASE_BONES, f"Expected 59 official Louis dlc2 1P bones, got {len(mdl.bones)}"
    assert mdl.sequences[0].flags == 0, f"Official Louis dlc2 idle flags expected 0x0, got {mdl.sequences[0].flags:#x}"
    nodes: list[tuple[int, str, int]] = []
    world: dict[str, np.ndarray] = {}
    for i, b in enumerate(mdl.bones):
        nodes.append((i, b.name, int(b.parent_bone_index)))
        M_loc = np.eye(4, dtype=np.float64)
        M_loc[:3, :3] = b3p.euler_to_mat(float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2]))
        M_loc[:3, 3] = np.array(b.position, dtype=np.float64)
        if b.parent_bone_index >= 0:
            pnm = mdl.bones[b.parent_bone_index].name
            world[b.name] = world[pnm] @ M_loc
        else:
            world[b.name] = M_loc
    return nodes, world, mdl


def _rkey(p: np.ndarray) -> tuple[float, float, float]:
    return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))


def _connected_tri_components(pos_all: np.ndarray, cand_tris: np.ndarray) -> list[list[int]]:
    adj = defaultdict(set)
    for ti, (a, b, c) in enumerate(cand_tris):
        for ov in (int(a), int(b), int(c)):
            adj[_rkey(pos_all[ov])].add(ti)
    vis = np.zeros(len(cand_tris), dtype=bool)
    comps: list[list[int]] = []
    for ti in range(len(cand_tris)):
        if vis[ti]:
            continue
        comp = []
        st = [ti]
        vis[ti] = True
        while st:
            cur = st.pop()
            comp.append(cur)
            for ov in cand_tris[cur]:
                for nt in adj[_rkey(pos_all[int(ov)])]:
                    if not vis[nt]:
                        vis[nt] = True
                        st.append(nt)
        comps.append(comp)
    return comps


def load_luotianyi_1p_meshes(meta: dict, npz) -> dict:
    """
    提取《极昼星蝶 · 洛天依》全部 6 大类 1P 手模细节（0 删减，UV 经 transform_uv_gl 精确映射）：
    1) [10] 身体 (lty_body): 双臂完整皮肤管（绝不裁掉泡袖内侧手臂皮肤，沿 t_ua >= 0.20 截断得每侧唯一 13 顶肩口闭环）
    2) [11] 指甲 (lty_body): 全部 10 片蓝色美甲（260 面，自动剔除脚趾甲）
    3) [12] 丝带 (lty_palette_cloth): 上臂/前臂缠绕丝带 + 左右手腕蝴蝶结本体 + 左右手腕双条长垂坠飘带
    4) [27] 手镯 (lty_crystal): 左右不对称水晶手镯（1,464 面）
    5) [53] 金边 (lty_palette_gold): 泡袖袖口与肩口花瓣金边（2,056 面）
    6) [54] 手袖 (lty_sleeve): 半透明薄纱泡泡袖（4,884 面，已烘焙 [55] 手袖AL 金线）
    """
    pos_all = npz["pos_s1"].astype(np.float64)
    nrm_all = npz["nrm_s1"].astype(np.float64)
    uv_all = npz["uv_gl"].astype(np.float64)
    bi_all = npz["bi"].astype(np.int32)
    bw_all = npz["bw"].astype(np.float64)
    tris_all = npz["tris"].astype(np.int32)
    tmi_all = npz["tri_mat_idx"].astype(np.int32)
    pmx_bones = meta["bones"]
    pmx_mats = meta["materials"]
    b_by_jp = {b["name_jp"]: b for b in pmx_bones}
    b_names = [b["name_jp"] for b in pmx_bones]

    arm_ids = {
        b["index"] for b in pmx_bones
        if any(k in b["name_jp"] for k in ("腕", "ひじ", "手", "指", "袖")) and "肩" not in b["name_jp"]
    }
    w_arm = np.array([
        sum(float(bw_all[v, k]) for k in range(4) if int(bi_all[v, k]) in arm_ids and bw_all[v, k] > 1e-5)
        for v in range(len(pos_all))
    ], dtype=np.float64)

    part_tris: dict[str, list[tuple[int, str, tuple[int, int, int]]]] = {
        "arm_skin": [],
        "nails": [],
        "wrap_ribbon": [],
        "wrist_bow": [],
        "wrist_hang": [],
        "bracelet": [],
        "gold_trim": [],
        "sleeve": [],
    }

    # 1) [10] 身体完整双臂皮肤（t_ua >= 0.20 得每侧单一连通块 1,461 面、肩口唯一 13 顶完美闭环）
    m10_tris = tris_all[tmi_all == 10]
    for side_jp, side_u in SIDES:
        sgn = 1.0 if side_u == "L" else -1.0
        p_ua = np.array(b_by_jp[f"{side_jp}腕"]["pos_s1"], dtype=np.float64)
        p_fa = np.array(b_by_jp[f"{side_jp}ひじ"]["pos_s1"], dtype=np.float64)
        ax_ua = p_fa - p_ua
        len_ua = float(np.linalg.norm(ax_ua))
        t_ua = ((pos_all - p_ua) @ (ax_ua / len_ua)) / len_ua
        kv = (pos_all[:, 0] * sgn > 2.5) & (t_ua >= 0.20) & (w_arm > 0.25)
        cand = m10_tris[np.all(kv[m10_tris], axis=1)]
        comps = _connected_tri_components(pos_all, cand)
        assert len(comps) == 1 and len(comps[0]) >= 1400, f"Unexpected {side_u} body arm comps: {[len(c) for c in comps]}"
        for a, b, c in cand:
            part_tris["arm_skin"].append((10, "lty_body", (int(a), int(b), int(c))))

    # 2) [11] 指甲 -> 10 片蓝色手部美甲（自动过滤脚趾甲）
    m11_tris = tris_all[tmi_all == 11]
    cand11 = m11_tris[np.any(w_arm[m11_tris] > 0.20, axis=1)]
    comps11 = _connected_tri_components(pos_all, cand11)
    assert len(cand11) == 260 and len(comps11) == 10, f"Expected 10 hand nails (260 tris), got {len(comps11)} comps / {len(cand11)} tris"
    for a, b, c in cand11:
        part_tris["nails"].append((11, "lty_body", (int(a), int(b), int(c))))

    # 3) [12] 丝带 -> 精确分出缠绕丝带 (6 块) / 手腕蝴蝶结本体 (4 块) / 手腕双条长垂坠飘带 (4 块)
    m12_tris = tris_all[tmi_all == 12]
    cand12 = m12_tris[np.any(w_arm[m12_tris] > 0.20, axis=1)]
    comps12 = _connected_tri_components(pos_all, cand12)
    assert len(comps12) == 14, f"Expected 14 arm ribbon components in Mat[12], got {len(comps12)}"
    for comp in comps12:
        ct = cand12[comp]
        vs = np.unique(ct)
        z_span = float(pos_all[vs, 2].max() - pos_all[vs, 2].min())
        has_deep_wrib = any(
            bw_all[v, k] > 0.05 and bi_all[v, k] >= 0 and ("手丝带_" in b_names[bi_all[v, k]]) and any(f"_{d}_1" in b_names[bi_all[v, k]] for d in range(2, 8))
            for v in vs for k in range(4)
        )
        has_any_wrib = any(
            bw_all[v, k] > 0.05 and bi_all[v, k] >= 0 and ("手丝带_" in b_names[bi_all[v, k]])
            for v in vs for k in range(4)
        )
        mean_abs_x = float(np.abs(pos_all[vs, 0]).mean())
        if has_deep_wrib and z_span > 3.0:
            ptag = "wrist_hang"
        elif has_any_wrib or (len(comp) <= 40 and mean_abs_x > 14.5):
            ptag = "wrist_bow"
        else:
            ptag = "wrap_ribbon"
        for a, b, c in ct:
            part_tris[ptag].append((12, "lty_palette_cloth", (int(a), int(b), int(c))))
    assert len(part_tris["wrist_hang"]) == 94, f"Expected 94 wrist_hang tris, got {len(part_tris['wrist_hang'])}"
    assert len(part_tris["wrist_bow"]) == 320, f"Expected 320 wrist_bow tris, got {len(part_tris['wrist_bow'])}"
    assert len(part_tris["wrap_ribbon"]) == 1904, f"Expected 1904 wrap_ribbon tris, got {len(part_tris['wrap_ribbon'])}"

    # 4) [27] 水晶手镯（全保留 1,464 面）
    m27_tris = tris_all[tmi_all == 27]
    assert len(m27_tris) == 1464
    for a, b, c in m27_tris:
        part_tris["bracelet"].append((27, "lty_crystal", (int(a), int(b), int(c))))

    # 5) [53] 泡袖上下及袖口金边（2,056 面）
    m53_tris = tris_all[tmi_all == 53]
    cand53 = m53_tris[np.any(w_arm[m53_tris] > 0.20, axis=1)]
    assert len(cand53) == 2056, f"Expected 2056 arm gold_trim tris, got {len(cand53)}"
    for a, b, c in cand53:
        part_tris["gold_trim"].append((53, "lty_palette_gold", (int(a), int(b), int(c))))

    # 6) [54] 半透明薄纱泡泡袖（全保留 4,884 面）
    m54_tris = tris_all[tmi_all == 54]
    assert len(m54_tris) == 4884
    for a, b, c in m54_tris:
        part_tris["sleeve"].append((54, "lty_sleeve", (int(a), int(b), int(c))))

    # 组装局部顶点表（按部件分组，不透明部件全部在前、半透明 sleeve 严格置末，防 Source 1 透明排序穿帮！）
    pos_list, nrm_list, uv_list = [], [], []
    bi_list, bw_list, vert_part = [], [], []
    tris_out: list[tuple[str, tuple[int, int, int]]] = []

    part_order = ("arm_skin", "nails", "wrap_ribbon", "wrist_bow", "wrist_hang", "bracelet", "gold_trim", "sleeve")
    for ptag in part_order:
        v_map: dict[tuple[int, int], int] = {}
        for pmx_mi, smat, (a, b, c) in part_tris[ptag]:
            tp = pmx_mats[pmx_mi]["tex_path"]
            uv_tri = bmat.transform_uv_gl(pmx_mi, tp, uv_all[[a, b, c]])
            tri_l = []
            for k_c, ov in enumerate((a, b, c)):
                wk = (pmx_mi, ov)
                if wk not in v_map:
                    v_map[wk] = len(pos_list)
                    pos_list.append(pos_all[ov])
                    nrm_list.append(nrm_all[ov])
                    uv_list.append(uv_tri[k_c])
                    bi_list.append(bi_all[ov])
                    bw_list.append(bw_all[ov])
                    vert_part.append(ptag)
                tri_l.append(v_map[wk])
            tris_out.append((smat, (tri_l[0], tri_l[1], tri_l[2])))

    mc = Counter(m for m, _ in tris_out)
    pc = {k: len(v) for k, v in part_tris.items()}
    print(f"  Loaded Luotianyi 1P full-detail meshes: verts={len(pos_list)}, tris={len(tris_out)}")
    print(f"    parts={pc}")
    print(f"    mats={dict(mc)} (translucent lty_sleeve strictly sorted last)")
    return {
        "pos": np.array(pos_list, dtype=np.float64),
        "nrm": np.array(nrm_list, dtype=np.float64),
        "uv": np.array(uv_list, dtype=np.float64),
        "bi": np.array(bi_list, dtype=np.int32),
        "bw": np.array(bw_list, dtype=np.float64),
        "tris": tris_out,
        "vert_part": vert_part,
        "part_tri_counts": pc,
    }


def fit_proportions_and_align(
    pmx_bones_by_jp: dict[str, dict],
    off_world: dict[str, np.ndarray],
):
    """计算洛天依 PMX A-Pose -> 官方 Louis dlc2 59 骨原生 Bind Pose 的 36 关节 4x4 仿射矩阵 + 远端四指 2D TPS。"""
    src_pts: dict[str, np.ndarray] = {}
    src_tips: dict[tuple[str, int], np.ndarray] = {}
    stk_pts: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}
    targets: dict[str, np.ndarray] = {n: m[:3, 3].copy() for n, m in off_world.items()}

    for side_jp, side_u in SIDES:
        b = f"{P}{side_u}_"
        src_pts[b + "UpperArm"] = np.array(pmx_bones_by_jp[f"{side_jp}腕"]["pos_s1"], dtype=np.float64)
        src_pts[b + "Forearm"] = np.array(pmx_bones_by_jp[f"{side_jp}ひじ"]["pos_s1"], dtype=np.float64)
        src_pts[b + "Hand"] = np.array(pmx_bones_by_jp[f"{side_jp}手首"]["pos_s1"], dtype=np.float64)
        for d_i, (s0, s1, s2, stip) in enumerate(FINGER_PMX):
            src_pts[key_finger(side_u, d_i, 0)] = np.array(pmx_bones_by_jp[f"{side_jp}{s0}"]["pos_s1"], dtype=np.float64)
            src_pts[key_finger(side_u, d_i, 1)] = np.array(pmx_bones_by_jp[f"{side_jp}{s1}"]["pos_s1"], dtype=np.float64)
            src_pts[key_finger(side_u, d_i, 2)] = np.array(pmx_bones_by_jp[f"{side_jp}{s2}"]["pos_s1"], dtype=np.float64)
            src_tips[(side_u, d_i)] = np.array(pmx_bones_by_jp[f"{side_jp}{stip}"]["pos_s1"], dtype=np.float64)

    profiles = {}
    for _, side_u in SIDES:
        pre = f"{P}{side_u}_"
        wrist, elbow = pre + "Hand", pre + "Forearm"
        across = lambda pts: float(np.linalg.norm(pts[pre + "Finger1"] - pts[pre + "Finger4"]))
        ratio = float(np.linalg.norm(stk_pts[wrist] - stk_pts[elbow])) / float(np.linalg.norm(src_pts[wrist] - src_pts[elbow]))

        # 掌宽 0.98 贴合官方 59 骨指根轴心，彻底防小指偏心甩动 > 0.15"
        right = palm_frame(stk_pts, side_u)[:, 1]
        spread = stk_pts[pre + "Finger1"] - stk_pts[pre + "Finger4"]
        cur_lat = float(np.dot(spread, right))
        rem = float(np.sum((spread - right * cur_lat) ** 2))
        target_w = max(across(src_pts) * ratio, 0.98 * across(stk_pts))
        lateral = math.sqrt(max(0.01, target_w ** 2 - rem)) / abs(cur_lat)
        for digit in range(5):
            root = key_finger(side_u, digit, 0)
            offset = float(np.dot(stk_pts[root] - stk_pts[wrist], right)) * (lateral - 1.0) * right
            for seg in range(3):
                targets[key_finger(side_u, digit, seg)] = targets[key_finger(side_u, digit, seg)] + offset

        profiles[side_u] = {
            "view_scale": round(ratio, 5),
            "stock_width": round(across(stk_pts), 4),
            "target_width": round(target_w, 4),
            "pmx_width": round(across(src_pts), 4),
            "palm_width_ratio": round(target_w / across(stk_pts), 4),
        }

    base_targets = {k: v.copy() for k, v in targets.items()}

    # 数据驱动解剖指蹼微调
    webbing_applied = {}
    for _, side_u in SIDES:
        ratio = float(profiles[side_u]["view_scale"])
        ws_list = []
        for digit in range(5):
            k0 = key_finger(side_u, digit, 0)
            k1 = key_finger(side_u, digit, 1)
            if digit == 0:
                w_shift = 0.0
            else:
                len_stk = float(np.linalg.norm(targets[k1] - targets[k0]))
                len_pmx_s = float(np.linalg.norm(src_pts[k1] - src_pts[k0])) * ratio
                w_shift = float(np.clip((len_stk - len_pmx_s) * 0.65, 0.0, 0.26))
                if w_shift > 1e-4:
                    u_seg0 = norm_vec(targets[k1] - targets[k0])
                    targets[k0] = targets[k0] + w_shift * u_seg0
            ws_list.append(round(w_shift, 3))
        webbing_applied[side_u] = ws_list

    old = src_pts
    new = targets
    maps: dict[str, np.ndarray] = {}

    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        old_hand = palm_frame(old, side_u)
        new_hand = palm_frame(base_targets, side_u)
        old_elbow_ax = old[b + "Hand"] - old[b + "Forearm"]
        new_elbow_ax = base_targets[b + "Hand"] - base_targets[b + "Forearm"]
        old_upper_ax = old[b + "Forearm"] - old[b + "UpperArm"]
        new_upper_ax = base_targets[b + "Forearm"] - base_targets[b + "UpperArm"]

        src_across = old_hand[:, 1]
        dst_across = new_hand[:, 1]
        elbow_map = build_frame(new_elbow_ax, dst_across) @ build_frame(old_elbow_ax, src_across).T
        upper_map = build_frame(new_upper_ax, dst_across) @ build_frame(old_upper_ax, src_across).T

        for name, ax, new_ax, rot in (
            (b + "UpperArm", old_upper_ax, new_upper_ax, upper_map),
            (b + "Forearm", old_elbow_ax, new_elbow_ax, elbow_map),
            (b + "Hand", old[b + "Finger2"] - old[b + "Hand"], base_targets[b + "Finger2"] - base_targets[b + "Hand"], new_hand @ old_hand.T),
        ):
            u = norm_vec(ax)
            len_ratio = float(np.linalg.norm(new_ax)) / float(np.linalg.norm(ax))
            stretch = np.eye(3, dtype=np.float64) + (len_ratio - 1.0) * np.outer(u, u)
            if name.endswith("_Hand"):
                lat_scale = float(np.linalg.norm(base_targets[b + "Finger1"] - base_targets[b + "Finger4"])) / float(np.linalg.norm(old[b + "Finger1"] - old[b + "Finger4"]))
                rotation = new_hand @ np.diag([len_ratio, lat_scale, 1.0]) @ old_hand.T
            else:
                rotation = rot @ stretch
            assert np.linalg.det(rotation) > 0.0, f"Negative det on {name}"
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = rotation
            M[:3, 3] = new[name] - rotation @ old[name]
            maps[name] = M

        # 30 节指骨严格对齐官方每节指骨自身的正交基 off_world[name][:3, :3]
        s_back = -1.0 if side_u == "L" else +1.0
        ratio = float(profiles[side_u]["view_scale"])
        for digit in range(5):
            for seg in range(3):
                name = key_finger(side_u, digit, seg)
                if seg < 2:
                    child = key_finger(side_u, digit, seg + 1)
                    x = old[child] - old[name]
                    y = new[child] - new[name]
                    l_ratio = float(np.linalg.norm(y)) / max(1e-6, float(np.linalg.norm(x)))
                else:
                    x = src_tips[(side_u, digit)] - old[name]
                    prev_x = old[name] - old[key_finger(side_u, digit, seg - 1)]
                    prev_y = new[name] - new[key_finger(side_u, digit, seg - 1)]
                    l_prev = float(np.linalg.norm(prev_y)) / max(1e-6, float(np.linalg.norm(prev_x)))
                    l_ratio = 0.5 * (l_prev + ratio)

                if digit == 0:
                    old_f = build_frame(x, old_hand[:, 1], old_hand[:, 2])
                else:
                    old_f = build_frame(x, s_back * old_hand[:, 2], old_hand[:, 1])

                new_f = off_world[name][:3, :3].copy()
                assert np.linalg.det(old_f) > 0.99 and np.linalg.det(new_f) > 0.99
                mat = new_f @ np.diag([l_ratio, 1.0, 1.0]) @ old_f.T
                assert np.linalg.det(mat) > 0.0, f"Negative det on {name}"
                M = np.eye(4, dtype=np.float64)
                M[:3, :3] = mat
                M[:3, 3] = new[name] - mat @ old[name]
                maps[name] = M

        axes = {
            b + "UpperArm": old[b + "Forearm"] - old[b + "UpperArm"],
            b + "Forearm": old[b + "Hand"] - old[b + "Forearm"],
        }
        for digit in range(5):
            for seg in range(3):
                fname = key_finger(side_u, digit, seg)
                axes[fname] = (old[key_finger(side_u, digit, seg + 1)] - old[fname]) if seg < 2 else (src_tips[(side_u, digit)] - old[fname])
        for name, ax in axes.items():
            u = norm_vec(ax)
            c_sc = ratio * (1.18 if "_Finger4" in name else (1.08 if "_Finger" in name else 1.0))
            cross_scale = np.eye(3, dtype=np.float64) + (c_sc - 1.0) * (np.eye(3, dtype=np.float64) - np.outer(u, u))
            m3 = maps[name][:3, :3] @ cross_scale
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = m3
            M[:3, 3] = new[name] - m3 @ old[name]
            maps[name] = M

        wrist = b + "Hand"
        n_palm = old_hand[:, 2]
        thickness = np.eye(3, dtype=np.float64) + (ratio - 1.0) * np.outer(n_palm, n_palm)
        m3 = maps[wrist][:3, :3] @ thickness
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = m3
        M[:3, 3] = new[wrist] - m3 @ old[wrist]
        maps[wrist] = M

    max_res = max(float(np.linalg.norm((maps[nm][:3, :3] @ pt) + maps[nm][:3, 3] - new[nm])) for nm, pt in old.items())
    assert max_res < 1e-5, f"Anchor residual too large: {max_res}"

    # 远端四指 2D 掌平面 TPS 零剪切修正场
    palm_rbfs = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        M_h = maps[b + "Hand"]
        oh = palm_frame(old, side_u)
        p0_h = old[b + "Hand"].copy()
        e_u = oh[:, 0].copy()
        e_v = oh[:, 1].copy()

        ctrl_uv = [
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([0.75, 0.0], dtype=np.float64),
            np.array([0.75, -0.75], dtype=np.float64),
            np.array([0.75, 0.75], dtype=np.float64),
        ]
        ctrl_d = [np.zeros(3, dtype=np.float64) for _ in ctrl_uv]
        for digit in (1, 2, 3, 4):
            fn = key_finger(side_u, digit, 0)
            p_old_f = old[fn]
            p_by_h = (M_h[:3, :3] @ p_old_f) + M_h[:3, 3]
            dv = p_old_f - p0_h
            ctrl_uv.append(np.array([float(dv @ e_u), float(dv @ e_v)], dtype=np.float64))
            ctrl_d.append(new[fn] - p_by_h)

        C2 = np.array(ctrl_uv, dtype=np.float64)
        D = np.array(ctrl_d, dtype=np.float64)
        n_c = len(C2)
        r2 = np.sum((C2[:, None, :] - C2[None, :, :]) ** 2, axis=2)
        Phi = np.where(r2 > 1e-12, 0.5 * r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
        P_poly = np.hstack([np.ones((n_c, 1), dtype=np.float64), C2])
        A_sys = np.zeros((n_c + 3, n_c + 3), dtype=np.float64)
        A_sys[:n_c, :n_c] = Phi
        A_sys[:n_c, n_c:] = P_poly
        A_sys[n_c:, :n_c] = P_poly.T
        rhs = np.zeros((n_c + 3, 3), dtype=np.float64)
        rhs[:n_c] = D
        sol = np.linalg.solve(A_sys, rhs)
        palm_rbfs[side_u] = {
            "p0": p0_h, "e_u": e_u, "e_v": e_v,
            "C2": C2, "w": sol[:n_c], "a": sol[n_c:], "hand_bone": b + "Hand",
        }

    print(f"  fit_proportions_and_align PASS: max_anchor_residual={max_res:.2e}\", webbing={webbing_applied}, profiles={profiles}")
    return maps, targets, profiles, palm_rbfs, src_pts


def eval_palm_rbf_and_jac(p: np.ndarray, rbf: dict) -> tuple[np.ndarray, np.ndarray]:
    p0, e_u, e_v = rbf["p0"], rbf["e_u"], rbf["e_v"]
    C2, w, a = rbf["C2"], rbf["w"], rbf["a"]
    dv = p - p0
    u, v = float(dv @ e_u), float(dv @ e_v)
    uv = np.array([u, v], dtype=np.float64)

    t = (u - 0.70) / 0.95
    if t <= 0.0:
        return np.zeros(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
    if t >= 1.0:
        fade, dfade_du = 1.0, 0.0
    else:
        fade = t * t * (3.0 - 2.0 * t)
        dfade_du = (6.0 * t * (1.0 - t)) / 0.95

    diff = uv[None, :] - C2
    rr2 = np.sum(diff * diff, axis=1)
    mask = rr2 > 1e-12
    phi = np.zeros_like(rr2)
    phi[mask] = 0.5 * rr2[mask] * np.log(rr2[mask])
    grad_phi = np.zeros_like(diff)
    grad_phi[mask] = diff[mask] * (0.5 * np.log(rr2[mask])[:, None] + 0.5)

    raw_delta = phi @ w + a[0] + uv @ a[1:]
    J2 = (w.T @ grad_phi) + a[1:].T
    delta = raw_delta * fade
    d_du = J2[:, 0] * fade + raw_delta * dfade_du
    d_dv = J2[:, 1] * fade
    J = np.outer(d_du, e_u) + np.outer(d_dv, e_v)
    return delta, J


def reshape_mesh_and_normals(
    pos: np.ndarray,
    nrm: np.ndarray,
    reshape_weights: list[dict[str, float]],
    maps: dict[str, np.ndarray],
    palm_rbfs: dict,
) -> tuple[np.ndarray, np.ndarray]:
    n_v = len(pos)
    linear = np.zeros((n_v, 3, 3), dtype=np.float64)
    base_lin = np.zeros((n_v, 3, 3), dtype=np.float64)
    offset = np.zeros((n_v, 3), dtype=np.float64)
    rbf_disp = np.zeros((n_v, 3), dtype=np.float64)
    for i, wdict in enumerate(reshape_weights):
        for bn, w in wdict.items():
            M = maps[bn]
            base_lin[i] += w * M[:3, :3]
            linear[i] += w * M[:3, :3]
            offset[i] += w * M[:3, 3]
            if bn.endswith("_Hand"):
                side_u = "L" if "_L_" in bn else "R"
                d_p, J_p = eval_palm_rbf_and_jac(pos[i], palm_rbfs[side_u])
                rbf_disp[i] += w * d_p
                linear[i] += w * J_p

    out_pos = np.einsum("ijk,ik->ij", base_lin, pos) + offset + rbf_disp
    inv_t = np.stack(
        (
            np.cross(linear[:, :, 1], linear[:, :, 2]),
            np.cross(linear[:, :, 2], linear[:, :, 0]),
            np.cross(linear[:, :, 0], linear[:, :, 1]),
        ),
        axis=2,
    )
    out_nrm = np.einsum("ijk,ik->ij", inv_t, nrm)
    lns = np.linalg.norm(out_nrm, axis=1, keepdims=True)
    out_nrm = np.where(lns > 1e-10, out_nrm / np.maximum(lns, 1e-10), np.array([0.0, 0.0, 1.0]))
    return out_pos, out_nrm


def extend_arm_shoulder_domes_to_245(
    out_pos: np.ndarray,
    out_nrm: np.ndarray,
    out_uv: np.ndarray,
    tris: list[tuple[str, tuple[int, int, int]]],
    skin_links: list[list[tuple[str, float]]],
    vert_part: list[str],
    off_world: dict[str, np.ndarray],
):
    """
    仅定位左右手臂皮肤管 (arm_skin) 的唯一 13 顶点肩口开放环（严格跳过指尖 5 个甲床孔！），
    沿 UpperArm -> Clavicle 方向平滑渐缩延展 3 环纯肤色封闭穹顶至 |X| = 2.45"（材质 lty_body，100% 纯 L/R_UpperArm）。
    """
    ec = Counter()
    edge_dir = {}
    coord_pos, coord_nrm, coord_uv = {}, {}, {}
    for mname, (v0, v1, v2) in tris:
        if vert_part[v0] != "arm_skin":
            continue
        ks = []
        for vi in (v0, v1, v2):
            p = out_pos[vi]
            k = _rkey(p)
            ks.append(k)
            coord_pos.setdefault(k, p.copy())
            coord_nrm.setdefault(k, out_nrm[vi].copy())
            coord_uv.setdefault(k, out_uv[vi].copy())
        for i in range(3):
            ka, kb = ks[i], ks[(i + 1) % 3]
            if ka != kb:
                e = tuple(sorted((ka, kb)))
                ec[e] += 1
                edge_dir[e] = (ka, kb)

    # 仅取靠近肩口（|x| < 12.0" 且靠近 UpperArm）的开放边，完全不触碰指尖 5 个 12 顶甲床孔
    shoulder_open_edges = [
        e for e, c in ec.items()
        if c == 1 and abs(coord_pos[e[0]][0]) < 12.0 and coord_pos[e[0]][1] > 48.0
    ]
    assert shoulder_open_edges, "No shoulder open edges found on 1P arm_skin!"

    im_skin = np.array(Image.open(cfg.ORIG_TEX_DIR / "Tex/Skin1.png").convert("RGB"))
    ih, iw = im_skin.shape[:2]

    pos_list = list(out_pos)
    nrm_list = list(out_nrm)
    uv_list = list(out_uv)
    tris_list = list(tris)
    links_list = list(skin_links)
    vpart_list = list(vert_part)
    dome_stats = {}

    for _, side_u in SIDES:
        s_sign = 1.0 if side_u == "L" else -1.0
        side_open = [e for e in shoulder_open_edges if coord_pos[e[0]][0] * s_sign > 0.0]
        assert side_open, f"No shoulder open edges on {side_u}"

        dir_next = {}
        for e in side_open:
            ka, kb = edge_dir[e]
            assert ka not in dir_next, f"Branching shoulder edge on {side_u}: {ka}"
            dir_next[ka] = kb

        loops = []
        vis = set()
        for sk in sorted(dir_next.keys()):
            if sk in vis:
                continue
            lp = [sk]
            vis.add(sk)
            cur = sk
            while dir_next[cur] not in vis:
                cur = dir_next[cur]
                vis.add(cur)
                lp.append(cur)
            assert dir_next[cur] == sk and len(lp) >= 8, f"Invalid shoulder loop on {side_u}: len={len(lp)}"
            loops.append(lp)
        assert len(loops) == 1, f"Expected single shoulder loop on {side_u}, got {len(loops)}"
        loop = loops[0]

        n_v = len(loop)
        ring0_pts = [coord_pos[k] for k in loop]
        ring0_nrms = [coord_nrm[k] for k in loop]
        ring0_uvs = [coord_uv[k] for k in loop]
        c0 = np.mean(ring0_pts, axis=0)

        # 从肩口环选取 Skin1.png 上最明亮均匀纯肤色的安全 UV 锚点（绝不跨 UV 缝拉黑线！）
        best_uv = ring0_uvs[0]
        best_score = -1e9
        for uvc in ring0_uvs:
            px = int(np.clip((float(uvc[0]) % 1.0) * iw, 0, iw - 1))
            py = int(np.clip(((1.0 - float(uvc[1])) % 1.0) * ih, 0, ih - 1))
            r, g, b_c = im_skin[py, px].astype(np.float64)
            score = r + g + b_c - abs(r - g) * 0.4
            if score > best_score:
                best_score = score
                best_uv = uvc.copy()
        uv_anchor = best_uv

        # 顺着官方 Louis Forearm -> UpperArm -> Clavicle 解剖肩线饱满延展再圆润球面收口至 |X| = 2.45"（彻底消除锥形尖尾！）
        p_fa = off_world[f"{P}{side_u}_Forearm"][:3, 3]
        p_ua = off_world[f"{P}{side_u}_UpperArm"][:3, 3]
        p_clav = off_world[f"{P}{side_u}_Clavicle"][:3, 3]
        u_up = norm_vec(p_ua - p_fa)

        # 第一段沿上臂轴继续平滑上延至肩峰 (p_ua 附近)，再温和转入锁骨方向向 |X|=2.45" 饱满圆肩收口
        dist_to_ua = max(0.8, float(np.dot(p_ua - c0, u_up)))
        c_sh = c0 + u_up * min(dist_to_ua, 2.2)
        c_end = np.array([
            s_sign * 2.45,
            0.55 * float(p_clav[1]) + 0.45 * float(c_sh[1]),
            0.55 * float(p_clav[2]) + 0.45 * float(c_sh[2]),
        ], dtype=np.float64)

        def _bezier_quad(a: np.ndarray, b: np.ndarray, c: np.ndarray, t: float) -> np.ndarray:
            omt = 1.0 - t
            return (omt * omt) * a + (2.0 * omt * t) * b + (t * t) * c

        c_r1 = _bezier_quad(c0, c_sh, c_end, 0.30)
        c_r2 = _bezier_quad(c0, c_sh, c_end, 0.62)
        c_r3 = _bezier_quad(c0, c_sh, c_end, 0.88)
        p_tip = c_end.copy()
        inward_dir = norm_vec(p_tip - c_r3)

        stage_specs = [
            (c0,   1.00, 1.00, 1.00, 0.00),
            (c_r1, 0.96, 0.96, 0.96, 0.15),
            (c_r2, 0.86, 0.88, 0.88, 0.42),
            (c_r3, 0.56, 0.60, 0.62, 0.82),
        ]
        rings_vi = []
        for s_idx, (c_s, sc, sx_m, sz_m, t_n) in enumerate(stage_specs):
            rv = []
            for p0, n0 in zip(ring0_pts, ring0_nrms):
                if s_idx == 0:
                    pt, nrm = p0.copy(), n0.copy()
                else:
                    off = (p0 - c0) * sc
                    off[0] *= sx_m
                    off[2] *= sz_m
                    pt = c_s + off
                    nrm = norm_vec((1.0 - 0.55 * t_n) * n0 + (0.55 * t_n) * inward_dir)
                rv.append(len(pos_list))
                pos_list.append(pt)
                nrm_list.append(nrm)
                uv_list.append(uv_anchor.copy())
                links_list.append([(f"{P}{side_u}_UpperArm", 1.0)])
                vpart_list.append("arm_skin")
            rings_vi.append(rv)

        tip_vi = len(pos_list)
        pos_list.append(p_tip)
        nrm_list.append(inward_dir.copy())
        uv_list.append(uv_anchor.copy())
        links_list.append([(f"{P}{side_u}_UpperArm", 1.0)])
        vpart_list.append("arm_skin")

        # 注意：确保肩穹顶插在半透明 sleeve 之前（不透明队列），维持严格透明排序！
        dome_tris_new = []
        for r_idx in range(len(rings_vi) - 1):
            vA, vB = rings_vi[r_idx], rings_vi[r_idx + 1]
            for i in range(n_v):
                j = (i + 1) % n_v
                dome_tris_new.append(("lty_body", (vA[j], vA[i], vB[i])))
                dome_tris_new.append(("lty_body", (vA[j], vB[i], vB[j])))
        vL = rings_vi[-1]
        for i in range(n_v):
            j = (i + 1) % n_v
            dome_tris_new.append(("lty_body", (vL[j], vL[i], tip_vi)))
        tris_list = dome_tris_new + tris_list

        dome_stats[side_u] = {
            "ring_verts": n_v,
            "c0": [round(float(x), 3) for x in c0],
            "p_tip": [round(float(x), 3) for x in p_tip],
            "added_tris": len(dome_tris_new),
        }

    out_pos_new = np.array(pos_list, dtype=np.float64)
    out_nrm_new = np.array(nrm_list, dtype=np.float64)
    out_uv_new = np.array(uv_list, dtype=np.float64)

    # 校验肩部区 (|x| < 12.0", y > 48.0") 0 开放边且 0 反向缠绕边
    ec_after = Counter()
    dir_occ = defaultdict(list)
    for mname, (v0, v1, v2) in tris_list:
        if vpart_list[v0] != "arm_skin":
            continue
        ks = [_rkey(out_pos_new[v]) for v in (v0, v1, v2)]
        for i in range(3):
            a, b = ks[i], ks[(i + 1) % 3]
            if a != b:
                e = tuple(sorted((a, b)))
                ec_after[e] += 1
                dir_occ[e].append((a, b))
    rem_open = sum(1 for e, c in ec_after.items() if c == 1 and abs(e[0][0]) < 12.0 and e[0][1] > 48.0)
    inconsistent = sum(1 for occs in dir_occ.values() if len(occs) == 2 and occs[0] == occs[1])
    assert rem_open == 0 and inconsistent == 0, f"Shoulder dome closure failed: open={rem_open}, inconsistent={inconsistent}"
    dome_stats["shoulder_open_edges_after"] = rem_open
    dome_stats["inconsistent_winding_edges"] = inconsistent
    return out_pos_new, out_nrm_new, out_uv_new, tris_list, links_list, vpart_list, dome_stats


def smooth_hand_palm_finger_weights(
    out_pos: np.ndarray,
    tris: list[tuple[str, tuple[int, int, int]]],
    skin_weights: list[list[tuple[str, float]]],
    vert_part: list[str],
    off_world: dict[str, np.ndarray],
):
    """宽幅解剖 MCP (Hand <-> Finger1..4) 权重重构 + 1 轮跨指隔离平滑（仅作用于 arm_skin，严密保护 10 片蓝美甲 nails 与腕部饰品！）。"""
    def _finger_digit(bn: str) -> int | None:
        idx = bn.find("_Finger")
        if idx < 0:
            return None
        ch = bn[idx + 7 : idx + 8]
        return int(ch) if ch.isdigit() else None

    adj = defaultdict(set)
    hand_vs = set()
    for _, (v0, v1, v2) in tris:
        if vert_part[v0] != "arm_skin":
            continue
        hand_vs.update((v0, v1, v2))
        adj[v0].update((v1, v2))
        adj[v1].update((v0, v2))
        adj[v2].update((v0, v1))

    mcp_ranges = {1: (-0.20, 0.78), 2: (-0.18, 0.90), 3: (-0.18, 0.88), 4: (-0.18, 0.80)}
    finger_invs, finger_lens = {}, {}
    for _, side_u in SIDES:
        for d in (1, 2, 3, 4):
            fn0, fn1 = key_finger(side_u, d, 0), key_finger(side_u, d, 1)
            finger_invs[(side_u, d)] = np.linalg.inv(off_world[fn0])
            finger_lens[(side_u, d)] = float(np.linalg.norm(off_world[fn1][:3, 3] - off_world[fn0][:3, 3]))

    mcp_rebuilt = 0
    for vi in hand_vs:
        wmap = dict(skin_weights[vi])
        side_u = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{side_u}_"
        if any(bn in wmap for bn in (b + "UpperArm", b + "Forearm", b + "Forearm_driven", b + "Driven_ulna")):
            continue
        if any(bn.startswith(b + "Finger0") for bn in wmap):
            continue
        if any(bn.startswith(b + "Finger") and (bn.endswith("1") or bn.endswith("2")) and wmap[bn] > 1e-4 for bn in wmap):
            continue

        p = out_pos[vi]
        existing_d = {d: wmap[key_finger(side_u, d, 0)] for d in (1, 2, 3, 4) if wmap.get(key_finger(side_u, d, 0), 0.0) > 1e-4}
        chosen_d = None
        is_pure_hand = False
        if existing_d:
            chosen_d = max(existing_d.items(), key=lambda kv: kv[1])[0]
        elif wmap.get(b + "Hand", 0.0) >= 0.98:
            best_lat = 1e9
            best_cand = None
            for d in (1, 2, 3, 4):
                Minv = finger_invs[(side_u, d)]
                lp = Minv[:3, :3] @ p + Minv[:3, 3]
                x0_d, _ = mcp_ranges[d]
                if x0_d < lp[0] < finger_lens[(side_u, d)] - 0.15 and abs(lp[2]) <= 0.54 and abs(lp[1]) <= 0.82:
                    lat = math.hypot(lp[2], 0.55 * lp[1])
                    if lat < best_lat:
                        best_lat = lat
                        best_cand = d
            if best_cand is not None:
                chosen_d = best_cand
                is_pure_hand = True

        if chosen_d is not None:
            Minv = finger_invs[(side_u, chosen_d)]
            lp = Minv[:3, :3] @ p + Minv[:3, 3]
            x0_d, x1_d = mcp_ranges[chosen_d]
            if lp[0] < finger_lens[(side_u, chosen_d)] - 0.12:
                w_f = smoothstep01((lp[0] - x0_d) / (x1_d - x0_d))
                if is_pure_hand:
                    w_f *= (1.0 - smoothstep01((abs(lp[2]) - 0.34) / 0.22))
                w_f = float(np.clip(w_f, 0.0, 1.0))
                fn0 = key_finger(side_u, chosen_d, 0)
                if w_f <= 1e-4:
                    skin_weights[vi] = [(b + "Hand", 1.0)]
                elif w_f >= 1.0 - 1e-4:
                    skin_weights[vi] = [(fn0, 1.0)]
                else:
                    skin_weights[vi] = reduced_weights_list({b + "Hand": 1.0 - w_f, fn0: w_f})
                mcp_rebuilt += 1

    dom_digit: dict[int, int | None] = {}
    for vi in hand_vs:
        ds = defaultdict(float)
        for bn, w in skin_weights[vi]:
            d = _finger_digit(bn)
            if d is not None:
                ds[d] += w
        if not ds:
            dom_digit[vi] = None
        else:
            bd, bw_ = max(ds.items(), key=lambda kv: kv[1])
            dom_digit[vi] = bd if bw_ >= 0.20 else None

    smooth_set = set()
    for vi in hand_vs:
        wmap = dict(skin_weights[vi])
        side_u = "L" if out_pos[vi, 0] >= 0.0 else "R"
        b = f"{P}{side_u}_"
        has_arm = sum(w for bn, w in wmap.items() if bn in (b + "UpperArm", b + "Forearm", b + "Forearm_driven", b + "Driven_ulna"))
        has_fin = sum(w for bn, w in wmap.items() if bn.startswith(b + "Finger"))
        if has_arm < 0.02 and has_fin > 0.0 and not any(bn.endswith("2") and w >= 0.95 for bn, w in wmap.items()):
            smooth_set.add(vi)

    nxt = {}
    for vi in smooth_set:
        nbs = [nb for nb in adj[vi] if nb in hand_vs]
        if not nbs:
            continue
        my_d = dom_digit.get(vi)
        p0 = out_pos[vi]
        acc = defaultdict(float)
        for bn, w in skin_weights[vi]:
            acc[bn] += 0.80 * w
        inv_sum = 0.0
        nb_w = []
        for nb in nbs:
            nb_d = dom_digit.get(nb)
            if my_d is not None and nb_d is not None and nb_d != my_d:
                continue
            iw = 1.0 / max(0.03, float(np.linalg.norm(out_pos[nb] - p0)))
            inv_sum += iw
            nb_w.append((nb, iw))
        if inv_sum <= 1e-9:
            continue
        sc = 0.20 / inv_sum
        for nb, iw in nb_w:
            for bn, w in skin_weights[nb]:
                d_bn = _finger_digit(bn)
                if my_d is not None and d_bn is not None and d_bn != my_d:
                    continue
                acc[bn] += (iw * sc) * w
        nxt[vi] = reduced_weights_list(acc)
    for vi, wl in nxt.items():
        skin_weights[vi] = wl
    print(f"  [1P Weight Isolation] Anatomical MCP rebuilt={mcp_rebuilt} verts, isolated-smoothed={len(smooth_set)} (10 blue nails 100% protected)")


def build_pmx_arm_map() -> dict[str, str]:
    m: dict[str, str] = {}
    for s_jp, s_u in SIDES:
        b = f"{P}{s_u}_"
        for k in ("腕", "腕捩", "腕捩1", "腕捩2", "腕捩3"):
            m[f"{s_jp}{k}"] = b + "UpperArm"
        for k in ("ひじ", "ひじ補助", "手捩", "手捩1", "手捩2", "手捩3"):
            m[f"{s_jp}{k}"] = b + "Forearm"
        m[f"+{s_jp}ひじ補助"] = b + "Forearm"
        m[f"{s_jp}手首"] = b + "Hand"
        m[f"{s_jp}手先"] = b + "Hand"
        for d_i, (s0, s1, s2, stip) in enumerate(FINGER_PMX):
            m[f"{s_jp}{s0}"] = key_finger(s_u, d_i, 0)
            m[f"{s_jp}{s1}"] = key_finger(s_u, d_i, 1)
            m[f"{s_jp}{s2}"] = key_finger(s_u, d_i, 2)
            m[f"{s_jp}{stip}"] = key_finger(s_u, d_i, 2)
    return m


def inspect_mdl_jiggle_flags(mdl_bytes: bytes) -> dict[str, dict]:
    """直接解析编译态 MDL v49 二进制 mstudiojigglebone_t，核实 proctype == 5 与 flags == 0x0031。"""
    bone_count, bone_offset = struct.unpack_from("<ii", mdl_bytes, 156)
    res = {}
    for i in range(bone_count):
        off = bone_offset + i * 216
        sznameindex = struct.unpack_from("<i", mdl_bytes, off)[0]
        name_off = off + sznameindex
        name_end = mdl_bytes.index(b"\x00", name_off)
        bname = mdl_bytes[name_off:name_end].decode("ascii", errors="replace")
        proctype, procindex = struct.unpack_from("<ii", mdl_bytes, off + 164)
        if proctype == 5:
            joff = off + procindex
            flags = struct.unpack_from("<i", mdl_bytes, joff)[0]
            length, tip_mass = struct.unpack_from("<ff", mdl_bytes, joff + 4)
            res[bname] = {"proctype": proctype, "flags": flags, "flags_hex": f"0x{flags:04x}", "length": round(length, 3), "tip_mass": round(tip_mass, 3)}
    return res


def main() -> None:
    print("=== [P5 1P Arms 63-Bone Full-Detail + Jiggle] Step 1: Loading Official Louis dlc2 59-Bone Native Bind Pose & Luotianyi Arm Parts ===")
    off_nodes, off_world, mdl_off = load_official_louis_59_skeleton()

    meta = json.loads((cfg.ORIG_SRC_DIR / "luotianyi_pmx_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cfg.ORIG_SRC_DIR / "luotianyi_pmx_data.npz")
    pmx_bones = meta["bones"]
    pmx_by_jp = {b["name_jp"]: b for b in pmx_bones}
    pmx_arm_map = build_pmx_arm_map()

    arm_mesh = load_luotianyi_1p_meshes(meta, npz)
    pos, nrm, uv = arm_mesh["pos"], arm_mesh["nrm"], arm_mesh["uv"]
    bi, bw, vert_part = arm_mesh["bi"], arm_mesh["bw"], arm_mesh["vert_part"]
    n_verts = len(pos)

    maps, fitted_targets, profiles, palm_rbfs, src_pts = fit_proportions_and_align(pmx_by_jp, off_world)

    # 构建 4 根 1P 左右手腕垂丝带双节锁长物理骨（#59..#62，局部 +Z 严格对齐下一节/末梢）
    nodes_63 = list(off_nodes)
    world_63 = dict(off_world)
    name_to_id59 = {n: i for i, n, _ in off_nodes}
    jiggle_specs_1p: list[dict] = []

    for side_jp, side_u in SIDES:
        s_lo = side_u.lower()
        b_hand = f"{P}{side_u}_Hand"
        M_fa = maps[f"{P}{side_u}_Forearm"]
        p0_pmx = np.array(pmx_by_jp[f"{side_jp}手丝带_0_1"]["pos_s1"], dtype=np.float64)
        p3_pmx = np.array(pmx_by_jp[f"{side_jp}手丝带_3_1"]["pos_s1"], dtype=np.float64)
        p7_pmx = np.array(pmx_by_jp[f"{side_jp}手丝带_7_1"]["pos_s1"], dtype=np.float64)

        p0_1p = M_fa[:3, :3] @ p0_pmx + M_fa[:3, 3]
        p3_1p = M_fa[:3, :3] @ p3_pmx + M_fa[:3, 3]
        p7_1p = M_fa[:3, :3] @ p7_pmx + M_fa[:3, 3]

        d0 = p3_1p - p0_1p
        d1 = p7_1p - p3_1p
        L0 = float(np.linalg.norm(d0))
        L1 = float(np.linalg.norm(d1))
        hint_x = off_world[b_hand][:3, 0]

        R0 = build_z_aligned_frame(d0, hint_x)
        R1 = build_z_aligned_frame(d1, hint_x)
        assert float(np.dot(R0[:, 2], norm_vec(d0))) > 0.999999
        assert float(np.dot(R1[:, 2], norm_vec(d1))) > 0.999999

        M0 = b3p.make_transform(R0, p0_1p)
        M1 = b3p.make_transform(R1, p3_1p)
        bn0 = f"lty_1p_wrib_{s_lo}_0"
        bn1 = f"lty_1p_wrib_{s_lo}_1"
        id0 = len(nodes_63)
        nodes_63.append((id0, bn0, name_to_id59[b_hand]))
        id1 = len(nodes_63)
        nodes_63.append((id1, bn1, id0))
        world_63[bn0] = M0
        world_63[bn1] = M1
        jiggle_specs_1p.append({"name": bn0, "length": L0, "tip_mass": 1.8, "stiff": 120.0, "damp": 12.0, "ang": 24.0})
        jiggle_specs_1p.append({"name": bn1, "length": L1, "tip_mass": 2.2, "stiff": 85.0, "damp": 9.0, "ang": 32.0})
        print(f"  [1P Jiggle Chain {side_u}] {bn0} (L={L0:.2f}\") -> {bn1} (L={L1:.2f}\"), +Z dot=1.000000")

    assert len(nodes_63) == cfg.EXPECTED_1P_BONES

    # 构建形变权重与初始蒙皮权重（彻底清洗 Clavicle/Spine/Neck/Pelvis/Head；全部件同频不穿袖！）
    reshape_weights: list[dict[str, float]] = [{} for _ in range(n_verts)]
    base_weights: list[dict[str, float]] = [{} for _ in range(n_verts)]
    wrib_r_eff = np.full(n_verts, -1.0, dtype=np.float64)

    pmx_fa_axes = {}
    for _, side_u in SIDES:
        b = f"{P}{side_u}_"
        p_el, p_ha = src_pts[b + "Forearm"], src_pts[b + "Hand"]
        pmx_fa_axes[side_u] = (p_el, p_ha - p_el, float(np.dot(p_ha - p_el, p_ha - p_el)))

    for vi in range(n_verts):
        side_u = "L" if float(pos[vi, 0]) >= 0.0 else "R"
        b = f"{P}{side_u}_"
        ptag = vert_part[vi]
        p_el, ax_fa, ax_len2 = pmx_fa_axes[side_u]
        t_fa_pmx = float(np.dot(pos[vi] - p_el, ax_fa) / (ax_len2 + 1e-12))

        # 蝴蝶结本体 & 双条长垂坠飘带：使用同一 maps[Forearm] 100% 保形映射（与手腕袖口/手镯保持原厂零错位！）
        if ptag == "wrist_bow":
            reshape_weights[vi] = {b + "Forearm": 1.0}
            base_weights[vi] = {b + "Hand": 1.0}
            continue
        if ptag == "wrist_hang":
            reshape_weights[vi] = {b + "Forearm": 1.0}
            # 按原 PMX 手丝带_0_1..7_1 加权计算精确弧长深度 r_eff
            num = 0.0
            den = 0.0
            for k in range(4):
                w = float(bw[vi, k])
                b_idx = int(bi[vi, k])
                if w <= 1e-6 or b_idx < 0:
                    continue
                jp = pmx_bones[b_idx]["name_jp"]
                if "手丝带_" in jp:
                    r_val = float(jp.split("_")[1])
                    num += w * (r_val + 1.0)
                    den += w
                else:
                    # 最顶端根点沾手捩 -> 深度 0.0
                    den += w
            wrib_r_eff[vi] = (num / den) if den > 1e-6 else 0.0
            base_weights[vi] = {b + "Hand": 1.0}
            continue

        wdict = defaultdict(float)
        for k in range(4):
            w = float(bw[vi, k])
            b_idx = int(bi[vi, k])
            if w <= 1e-6 or b_idx < 0:
                continue
            jp = pmx_bones[b_idx]["name_jp"]
            dst = pmx_arm_map.get(jp)
            if dst is None or dst not in maps or any(tag in dst for tag in ("Clavicle", "Spine", "Neck", "Pelvis", "Head")):
                dst = b + ("UpperArm" if t_fa_pmx < 0.0 else ("Forearm" if t_fa_pmx < 0.98 else "Hand"))
            wdict[dst] += w

        red = reduced_weights_dict(wdict) or {b + ("UpperArm" if t_fa_pmx < 0.0 else "Hand"): 1.0}
        base_weights[vi] = dict(red)

        # 手腕前段 (0.45 <= t_fa_pmx < 1.04) 走 Forearm，平滑接入 Hand，保证泡袖袖口/金边/手镯/皮肤等比顺滑不被 Hand lat_scale 挤压
        if 0.45 <= t_fa_pmx < 1.04 and all(not k.startswith(b + "Finger") for k in red):
            if t_fa_pmx <= 0.96:
                reshape_weights[vi] = {b + "Forearm": 1.0}
            else:
                aw = smoothstep01((t_fa_pmx - 0.96) / 0.08)
                bl = defaultdict(float)
                bl[b + "Forearm"] += (1.0 - aw)
                for bn_k, w_k in red.items():
                    bl[bn_k] += aw * w_k
                reshape_weights[vi] = reduced_weights_dict(bl)
        else:
            reshape_weights[vi] = dict(red)

    # 统一各自子网格内部共点形变权重，防 UV 缝裂开
    for ptag_cur in ("arm_skin", "nails", "wrap_ribbon", "wrist_bow", "wrist_hang", "bracelet", "gold_trim", "sleeve"):
        cb = defaultdict(list)
        for vi in range(n_verts):
            if vert_part[vi] != ptag_cur:
                continue
            cb[_rkey(pos[vi])].append(vi)
        for idxs in cb.values():
            if len(idxs) > 1:
                mg = defaultdict(float)
                for vi in idxs:
                    for bn, w in reshape_weights[vi].items():
                        mg[bn] += w
                uni = reduced_weights_dict(mg)
                if uni:
                    for vi in idxs:
                        reshape_weights[vi] = dict(uni)
                        if ptag_cur not in ("wrist_bow", "wrist_hang"):
                            base_weights[vi] = dict(uni)

    out_pos, out_nrm = reshape_mesh_and_normals(pos, nrm, reshape_weights, maps, palm_rbfs)

    # 测量泡泡袖在 1P 空间的径向最大直径
    slv_l = [vi for vi in range(n_verts) if vert_part[vi] == "sleeve" and out_pos[vi, 0] > 0]
    p_fa_l, p_ha_l = off_world[f"{P}L_Forearm"][:3, 3], off_world[f"{P}L_Hand"][:3, 3]
    u_fa_l = norm_vec(p_ha_l - p_fa_l)
    rel_sl = out_pos[slv_l] - p_fa_l
    r_sl = np.linalg.norm(rel_sl - (rel_sl @ u_fa_l)[:, None] * u_fa_l[None, :], axis=1)
    sleeve_diam_1p = float(r_sl.max() * 2.0)
    print(f"  1P Puff Sleeve max diameter (left @ {profiles['L']['view_scale']:.3f}x) = {sleeve_diam_1p:.2f}\"")

    # 赋全量蒙皮权重：
    # - arm_skin / wrap_ribbon / gold_trim / sleeve / bracelet: 共享前臂 C1 连续旋前权重（0 穿袖 0 麻花扭腕）
    # - nails: 100% 末节指骨严格保形
    # - wrist_bow: 100% L/R_Hand（与垂丝带父骨同源，根部零撕裂！）
    # - wrist_hang: 双节锁长物理骨平滑绑权 (Hand -> lty_1p_wrib_*_0 -> lty_1p_wrib_*_1)
    skin_weights: list[list[tuple[str, float]]] = [[] for _ in range(n_verts)]
    for vi in range(n_verts):
        ptag = vert_part[vi]
        side_u = "L" if float(out_pos[vi, 0]) >= 0.0 else "R"
        s_lo = side_u.lower()
        b = f"{P}{side_u}_"

        if ptag == "wrist_bow":
            skin_weights[vi] = [(b + "Hand", 1.0)]
            continue

        if ptag == "wrist_hang":
            r_eff = float(wrib_r_eff[vi])
            b0 = f"lty_1p_wrib_{s_lo}_0"
            b1 = f"lty_1p_wrib_{s_lo}_1"
            if r_eff <= 0.35:
                wdict_h = {b + "Hand": 0.55, b0: 0.45}
            elif r_eff <= 1.25:
                wdict_h = {b + "Hand": 0.20, b0: 0.80}
            elif r_eff <= 2.65:
                wdict_h = {b0: 1.0}
            elif r_eff <= 3.85:
                wdict_h = {b0: 0.50, b1: 0.50}
            elif r_eff <= 4.85:
                wdict_h = {b0: 0.20, b1: 0.80}
            else:
                wdict_h = {b1: 1.0}
            skin_weights[vi] = reduced_weights_list(wdict_h)
            continue

        if ptag == "nails":
            skin_weights[vi] = reduced_weights_list(base_weights[vi])
            continue

        rw = base_weights[vi]
        fa, fd, du, ha = b + "Forearm", b + "Forearm_driven", b + "Driven_ulna", b + "Hand"
        fa_pt, ha_pt = off_world[fa][:3, 3], off_world[ha][:3, 3]
        axis = ha_pt - fa_pt
        t = float(np.dot(out_pos[vi] - fa_pt, axis) / (np.dot(axis, axis) + 1e-12))

        w_fa_orig, w_ha_orig = rw.get(fa, 0.0), rw.get(ha, 0.0)
        w_span = w_fa_orig + w_ha_orig
        if w_span > 1e-4 and 0.15 < t < 1.10 and (w_fa_orig > 1e-4 or (w_ha_orig > 0.5 and t <= 1.02)):
            rf, rd, ru, rh = forearm_wrist_blend(t)
            acc = {k: val for k, val in rw.items() if k not in (fa, fd, du, ha)}
            if w_span * rf > 1e-5:
                acc[fa] = acc.get(fa, 0.0) + w_span * rf
            if w_span * rd > 1e-5:
                acc[fd] = acc.get(fd, 0.0) + w_span * rd
            if w_span * ru > 1e-5:
                acc[du] = acc.get(du, 0.0) + w_span * ru
            if w_span * rh > 1e-5:
                acc[ha] = acc.get(ha, 0.0) + w_span * rh
            skin_weights[vi] = reduced_weights_list(acc)
        else:
            skin_weights[vi] = reduced_weights_list(rw)

    smooth_hand_palm_finger_weights(out_pos, arm_mesh["tris"], skin_weights, vert_part, off_world)

    # 肩口 13 顶单一闭环平滑延展 3 环纯肤色封闭穹顶至 |X| = 2.45"（100% 纯 UpperArm）
    out_pos, out_nrm, out_uv, arm_tris, skin_weights, vert_part, dome_stats = extend_arm_shoulder_domes_to_245(
        out_pos, out_nrm, uv, arm_mesh["tris"], skin_weights, vert_part, off_world
    )

    # 校验半透明材质 lty_sleeve 严格排于所有不透明三角形之后！
    first_sheer = next((i for i, (m, _) in enumerate(arm_tris) if m == "lty_sleeve"), len(arm_tris))
    last_opaque = max((i for i, (m, _) in enumerate(arm_tris) if m != "lty_sleeve"), default=-1)
    assert last_opaque < first_sheer, f"Translucent sorting violated: last_opaque={last_opaque} >= first_sheer={first_sheer}"

    skin_vids = sorted({v for mn, vs in arm_tris if mn == "lty_body" for v in vs})
    min_abs_x_l = float(min(out_pos[v, 0] for v in skin_vids if out_pos[v, 0] > 0))
    min_abs_x_r = float(min(-out_pos[v, 0] for v in skin_vids if out_pos[v, 0] < 0))
    print(f"  Shoulder dome reach: L min_x=+{min_abs_x_l:.3f}\", R min_|x|={min_abs_x_r:.3f}\" (gate <= 2.46\")")
    assert min_abs_x_l <= 2.46 and min_abs_x_r <= 2.46

    # 全局并查集共点权重统一（模拟 SMD %.6f -> float32 + 错格并查集，严保 coincident_diff_w == 0）
    n_all = len(out_pos)
    pos_smd_f32 = np.round(out_pos, 6).astype(np.float32)
    uf_par = list(range(n_all))

    def uf_find(x: int) -> int:
        while uf_par[x] != x:
            uf_par[x] = uf_par[uf_par[x]]
            x = uf_par[x]
        return x

    def uf_union(a: int, b: int) -> None:
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            uf_par[rb] = ra

    cell = 3e-4
    g_map = defaultdict(list)
    for arr_ref in (pos_smd_f32, out_pos):
        r4_map = defaultdict(list)
        for vi in range(n_all):
            p = arr_ref[vi]
            r4_map[(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4))].append(vi)
        for idxs in r4_map.values():
            for j in idxs[1:]:
                uf_union(idxs[0], j)
    for vi in range(n_all):
        p = out_pos[vi]
        g_map[(int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)), int(math.floor(p[2] / cell)))].append(vi)
    for vi in range(n_all):
        p0 = out_pos[vi]
        cx, cy, cz = int(math.floor(p0[0] / cell)), int(math.floor(p0[1] / cell)), int(math.floor(p0[2] / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for nb in g_map.get((cx + dx, cy + dy, cz + dz), ()):
                        if nb > vi and float(np.linalg.norm(out_pos[nb] - p0)) < 2.5e-4:
                            uf_union(vi, nb)
    clusters = defaultdict(list)
    for vi in range(n_all):
        clusters[uf_find(vi)].append(vi)
    uni_cnt = 0
    for cl in clusters.values():
        if len(cl) > 1 and any(skin_weights[v] != skin_weights[cl[0]] for v in cl[1:]):
            mg = defaultdict(float)
            for v in cl:
                for bn, w in skin_weights[v]:
                    mg[bn] += w
            uni = reduced_weights_list(mg)
            for v in cl:
                skin_weights[v] = list(uni)
            uni_cnt += 1
    print(f"  [1P Coincident Unify] Unified {uni_cnt} coincident clusters.")

    # 门禁断言：0 Clavicle / 0 Spine* / 0 Neck / 0 Pelvis / 0 thumbroot；4 根物理飘带骨全有真实蒙皮
    bone_v_cnt = Counter()
    used_v = {v for _, vs in arm_tris for v in vs}
    for vi in sorted(used_v):
        for bn, w in skin_weights[vi]:
            if w > 1e-5:
                assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis")), f"Forbidden 1P bone: {bn}"
                bone_v_cnt[bn] += 1
    assert bone_v_cnt[f"{P}L_UpperArm"] >= 100 and bone_v_cnt[f"{P}R_UpperArm"] >= 100
    assert bone_v_cnt[f"{P}L_thumbroot"] == 0 and bone_v_cnt[f"{P}R_thumbroot"] == 0
    for jsp in jiggle_specs_1p:
        assert bone_v_cnt[jsp["name"]] >= 8, f"1P jiggle bone {jsp['name']} has too few skinned verts: {bone_v_cnt[jsp['name']]}"
    mat_counts = Counter(m for m, _ in arm_tris)
    print(
        f"  1P tris={len(arm_tris)} ({dict(mat_counts)}), UA=({bone_v_cnt[f'{P}L_UpperArm']},{bone_v_cnt[f'{P}R_UpperArm']}), "
        f"jiggle_verts={ {jsp['name']: bone_v_cnt[jsp['name']] for jsp in jiggle_specs_1p} }"
    )

    # 写出 63 骨 SMD、idle SMD、纯 59 骨 bonemerge qci 与 v_arms_louis.qc
    arms_smd = cfg.SHARED_DIR / "luotianyi_arms.smd"
    idle_smd = cfg.SHARED_DIR / "luotianyi_arms_idle.smd"
    bm59_qci = cfg.SHARED_DIR / "arms_bonemerge_louis59.qci"

    b3p.write_mesh_smd(arms_smd, nodes_63, world_63, out_pos, out_nrm, out_uv, skin_weights, arm_tris)
    idle_smd.write_text("\n".join(b3p.write_skeleton_smd_lines(nodes_63, world_63)) + "\n", encoding="utf-8")
    bm59_qci.write_text("\n".join(f'$bonemerge "{n}"' for _, n, _ in off_nodes) + "\n", encoding="utf-8")

    # 写出 QC（严格：idle 无 loop -> 0x0；$jigglebone 不写 allow_length_flex -> 严格锁长 0x0031！）
    qc_lines = [
        '$modelname "weapons/arms/v_arms_louis.mdl"',
        '$model "arms" "../shared/luotianyi_arms.smd"',
        '$surfaceprop "flesh"',
        '$contents "solid"',
        '$mostlyopaque',
        f'$cdmaterials "{cfg.MAT_ROOT_1P}/"',
        '',
        '$include "../shared/arms_bonemerge_louis59.qci"',
        '',
        '// 4 根左右手腕双条垂丝带双节锁长物理飘动骨（严格不写 allow_length_flex -> flags == 0x0031）',
    ]
    for jsp in jiggle_specs_1p:
        qc_lines.extend([
            f'$jigglebone "{jsp["name"]}"',
            '{',
            '\tis_flexible',
            '\t{',
            f'\t\tlength {jsp["length"]:.3f}',
            f'\t\ttip_mass {jsp["tip_mass"]:.2f}',
            f'\t\tpitch_stiffness {jsp["stiff"]:.1f}',
            f'\t\tpitch_damping {jsp["damp"]:.1f}',
            f'\t\tyaw_stiffness {jsp["stiff"]:.1f}',
            f'\t\tyaw_damping {jsp["damp"]:.1f}',
            '\t\talong_stiffness 100',
            '\t\talong_damping 0',
            f'\t\tangle_constraint {jsp["ang"]:.1f}',
            '\t}',
            '}',
            '',
        ])
    qc_lines.append('$sequence "idle" "../shared/luotianyi_arms_idle.smd" fps 30')
    qc_path = cfg.QC_DIR / "v_arms_louis.qc"
    qc_path.write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

    print("\n=== [P5 1P Arms] Step 2: Building Zero-Duplicate Pure VLG 1P Materials & Compiling via NekoMDL 2.3.0 ===")
    mat1p_audit = bmat.build_1p_materials(cfg.GAME_REMAKE_DIR, used_mats=set(mat_counts.keys()))
    cbase.compile_qc(qc_path, cfg.GAME_REMAKE_DIR, cfg.QA_DIR / "p5_nekomdl_1p.log")

    print("\n=== [P5 1P Arms] Step 3: Verifying Compiled 1P Binary (59 Native Louis Bones + 4x 0x0031 Jiggle, idle=0x0) ===")
    p1_base = cfg.GAME_REMAKE_DIR / "models" / "weapons" / "arms" / "v_arms_louis"
    mdl_b = p1_base.with_suffix(".mdl").read_bytes()
    vvd_b = p1_base.with_suffix(".vvd").read_bytes()
    info = inspect_mdl_bytes(mdl_b)
    vvd_rep = verify_vvd_bytes(vvd_b, info["checksum"])
    mdl1 = MdlV49(ByteIO(mdl_b))
    mdl1.read()
    vvd1 = Vvd(ByteIO(vvd_b))
    vvd1.read()

    assert len(mdl1.bones) == cfg.EXPECTED_1P_BONES, f"Expected {cfg.EXPECTED_1P_BONES} bones, got {len(mdl1.bones)}"
    assert len(mdl1.sequences) == 1 and mdl1.sequences[0].label.lower() == "idle"
    assert mdl1.sequences[0].flags == 0, f"1P idle flags MUST be 0x0 (no loop), got {mdl1.sequences[0].flags:#x}"
    assert mdl1.header.key_value_size == 0, "1P must have zero particle keyvalues!"

    # 校验前 59 骨与官方 dlc2 零偏差
    max_bone_pos_err = max_bone_rot_err = 0.0
    for b_new, b_off in zip(mdl1.bones[:59], mdl_off.bones):
        assert b_new.name == b_off.name and b_new.parent_bone_index == b_off.parent_bone_index
        max_bone_pos_err = max(max_bone_pos_err, float(np.linalg.norm(np.array(b_new.position) - np.array(b_off.position))))
        R1 = b3p.euler_to_mat(*b_new.rotation)
        R2 = b3p.euler_to_mat(*b_off.rotation)
        ang_err = math.degrees(math.acos(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0)))
        max_bone_rot_err = max(max_bone_rot_err, ang_err)
    print(
        f"  Native 59-bone fidelity vs official dlc2 v_arms_louis: "
        f"max_pos_err={max_bone_pos_err:.2e}\", max_rot_err={max_bone_rot_err:.4f} deg, idle_flags=0x{mdl1.sequences[0].flags:x}"
    )
    assert max_bone_pos_err < 1e-3 and max_bone_rot_err < 0.05

    # 校验后 4 骨 proctype == 5 且二进制 flags == 0x0031（锁长 + 球锥限角）
    j_info = inspect_mdl_jiggle_flags(mdl_b)
    assert len(j_info) == cfg.EXPECTED_1P_JIGGLE_BONES, f"Expected 4 jiggle bones, got {j_info}"
    for jsp in jiggle_specs_1p:
        bn = jsp["name"]
        assert bn in j_info, f"Missing compiled jiggle bone {bn}"
        assert j_info[bn]["flags"] == 0x0031, f"1P jiggle bone {bn} MUST have locked-length flags 0x0031, got {j_info[bn]['flags_hex']}"
    proctype_dist = dict(Counter(p for _, _, p in info["bones"]))
    assert proctype_dist == {0: 59, 5: 4}, f"Unexpected 1P proctype dist: {proctype_dist}"
    print(f"  4x 1P Wrist Ribbon Jiggle Bones PASS: proctype={proctype_dist}, flags={ {k: v['flags_hex'] for k, v in j_info.items()} }")

    # 校验 VVD 无禁用骨、无共点权重分裂
    vd1 = vvd1.lod_data[0]
    b_cnt_vvd = Counter()
    for i in range(len(vd1["vertex"])):
        for k in range(3):
            if vd1["weight"][i, k] > 1e-5:
                bn = mdl1.bones[int(vd1["bone_id"][i, k])].name
                assert not any(tag in bn for tag in ("Clavicle", "Spine", "Neck", "Pelvis")), f"Forbidden VVD bone: {bn}"
                b_cnt_vvd[bn] += 1
    assert b_cnt_vvd[f"{P}L_thumbroot"] == 0 and b_cnt_vvd[f"{P}R_thumbroot"] == 0
    assert vvd_rep["coincident_vertices_with_different_weights"] == 0

    # 30 节手指 VVD 轴心居中度审计（<= 0.15", 拇指根 <= 0.20"）
    bname_by_id = [b.name for b in mdl1.bones]
    max_finger_ecc_z = 0.0
    finger_ecc_detail = {}
    for _, side_u in SIDES:
        for d_i in range(5):
            for seg in range(3):
                fn = key_finger(side_u, d_i, seg)
                bid = bname_by_id.index(fn)
                M_inv = np.linalg.inv(off_world[fn])
                lpts = []
                for vi in range(len(vd1["vertex"])):
                    for k in range(3):
                        if int(vd1["bone_id"][vi, k]) == bid and float(vd1["weight"][vi, k]) >= 0.45:
                            p_v = np.array(vd1["vertex"][vi], dtype=np.float64)
                            lpts.append((M_inv[:3, :3] @ p_v) + M_inv[:3, 3])
                            break
                if lpts:
                    mz = abs(float(np.mean([lp[2] for lp in lpts])))
                    max_finger_ecc_z = max(max_finger_ecc_z, mz)
                    finger_ecc_detail[fn] = round(mz, 4)
                    lim = 0.20 if (d_i == 0 and seg == 0) else 0.15
                    assert mz <= lim, f"1P finger {fn} lateral eccentricity too large: |mean_z|={mz:.3f}\" (>{lim}\")"
    print(f"  30-Finger VVD centering audit PASS: max |mean_z| = {max_finger_ecc_z:.4f}\" (gate <= 0.15\" fingers, <= 0.20\" thumb metacarpal)")

    rep = {
        "scheme": "native_59bone_louis_dlc2_plus_4_locked_jiggle_full_detail",
        "bones": len(mdl1.bones),
        "proctype": proctype_dist,
        "jiggle_bones": j_info,
        "idle_flags_hex": f"0x{mdl1.sequences[0].flags:x}",
        "native_bone_max_pos_err": round(max_bone_pos_err, 6),
        "native_bone_max_rot_err_deg": round(max_bone_rot_err, 5),
        "tris": len(arm_tris),
        "part_tri_counts": arm_mesh["part_tri_counts"],
        "material_tris": dict(mat_counts),
        "cdmaterials": [p.replace("\\", "/") for p in mdl1.materials_paths],
        "vvd_vertices": vvd_rep["vertices"],
        "vvd_coincident_diff_w": vvd_rep["coincident_vertices_with_different_weights"],
        "puff_sleeve_max_diam_in": round(sleeve_diam_1p, 3),
        "max_finger_ecc_z": round(max_finger_ecc_z, 4),
        "shoulder_min_abs_x": {"L": round(min_abs_x_l, 3), "R": round(min_abs_x_r, 3)},
        "L_UpperArm_vvd_verts": b_cnt_vvd[f"{P}L_UpperArm"],
        "R_UpperArm_vvd_verts": b_cnt_vvd[f"{P}R_UpperArm"],
        "jiggle_vvd_verts": {jsp["name"]: b_cnt_vvd[jsp["name"]] for jsp in jiggle_specs_1p},
        "thumbroot_vvd_verts": 0,
        "clavicle_spine_vvd_verts": 0,
        "profiles": profiles,
        "dome_stats": dome_stats,
        "materials_1p": mat1p_audit,
    }
    (cfg.QA_DIR / "p5_1p_verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    snap = cfg.ROLLBACK_DIR / "arms_1p_v0"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(cfg.GAME_REMAKE_DIR / "models" / "weapons", snap / "models" / "weapons")
    shutil.copy2(arms_smd, snap / "luotianyi_arms.smd")
    shutil.copy2(qc_path, snap / "v_arms_louis.qc")
    print(
        f"  bones=63 (59x 0.000deg native Louis dlc2 + 4x 0x0031 locked jiggle), idle=0x0, "
        f"vvd_verts={vvd_rep['vertices']}, diff_w=0, |x|={min_abs_x_l:.2f}\", thumbroot=0, Clavicle/Spine=0"
    )
    print(f"=== [P5 1P Arms] ALL PASS -> snapshot at {snap} ===")


if __name__ == "__main__":
    main()
