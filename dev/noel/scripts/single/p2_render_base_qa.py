# -*- coding: utf-8 -*-
"""
P2 基础本体 (game_base) Blender 5.3.1 9 宫格视觉审图渲染脚本：
  [0] 00_front_tpose       : 正面 T-Pose 全身（1.00x, 0.0°）
  [1] 01_back_tail_hair    : 背面全身（大狐狸尾巴 26.74" + 高马尾 + 披肩长发）
  [2] 02_walkn_shoulder    : WalkN_Rifle 正面（核验外移锁骨 + 压肩角与肩窝/衣领）
  [3] 03_face_glasses      : 面部基态特写（星空蓝瞳 + 常驻黑框眼镜 + 半透明镜片排序）
  [4] 04_face_vta_test     : 面部 VTA 实测（mouth_open=0.95 + upper_left_lowerer=1.0）
  [5] 05_calm_pan_front    : Calm_Pan 平静站姿正面（叠加红/青双中轴核验 02 扶正）
  [6] 06_calm_pistol_waist : Calm_Pistol 12° 扭腰露腰近景（核验前襟/腰扣/斜腰带零斜切）
  [7] 07_melee_grip        : 官方真实近战世界模型 (w_frying_pan) EF_BONEMERGE 掌心握持实拍
  [8] 08_attachments_prop  : 官方真实 w_eq_medkit/painpills/molotov/pipebomb 腰背挂身 3/4 实拍
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg
import qa_helper as qah

qrk = qah.get_render_kit()
from config_8in1 import OfficialVpkLoader  # noqa: E402

sys.path.insert(0, str(cfg.WORKSPACE_ROOT / "tools"))
import foot_ik_kit as rtk  # noqa: E402


def eval_pose_dict(rig_sim: rtk.ModRigSim, anim_lib: rtk.SourceAnimLibrary, anim_name: str, frame: int):
    res = rig_sim.eval_pose_full(anim_lib, anim_name, frame=frame, use_ik=True, strict_no_align=True)
    pose = {}
    for i, b in enumerate(rig_sim.bones):
        p = res["local_p"][i]
        q = res["local_q"][i]
        pose[b.name] = (
            Vector((float(p[0]), float(p[1]), float(p[2]))),
            Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
        )
    return pose, res


def load_official_world_prop(vpk: OfficialVpkLoader, tmp_dir: Path, mdl_rel: str):
    """从官方 VPK 提取世界模型 (.mdl/.vvd/.dx90.vtx) 返回 CompiledModel。"""
    base = Path(mdl_rel).with_suffix("")
    for ext in (".mdl", ".vvd", ".dx90.vtx"):
        p_rel = str(base).replace("\\", "/") + ext
        _, b = vpk.read(p_rel)
        dst = tmp_dir / p_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b)
    return qrk.CompiledModel(tmp_dir / base)


def spawn_official_prop_at_matrix(
    vpk: OfficialVpkLoader,
    tmp_dir: Path,
    mdl_rel: str,
    tag: str,
    mat_world: Matrix,
    fallback_rgba: tuple[float, float, float, float],
):
    """将官方世界模型网格放置到指定 4x4 矩阵（若官方贴图未解包则自动赋高对比区分色以清晰检视轮廓与穿模）。"""
    try:
        cm = load_official_world_prop(vpk, tmp_dir, mdl_rel)
        objs = cm.spawn_to_blender(tag, [tmp_dir])
        mat = bpy.data.materials.new(name=f"prop_mat_{tag}")
        mat.use_nodes = True
        bs = mat.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = fallback_rgba
        bs.inputs["Roughness"].default_value = 0.42
        for o in objs:
            o.matrix_world = mat_world @ o.matrix_world
            o.data.materials.clear()
            o.data.materials.append(mat)
        return objs
    except Exception as exc:
        print(f"  [Warn] spawn_official_prop {mdl_rel} failed: {exc}")
        return []


def spawn_bonemerged_weapon(
    vpk: OfficialVpkLoader,
    tmp_dir: Path,
    mdl_rel: str,
    tag: str,
    char_res: dict,
    char_b2i: dict[str, int],
    rgba: tuple[float, float, float, float],
):
    """按 L4D2 实机 EF_BONEMERGE 规则把世界武器模型逐同名骨绑定到角色编译态世界矩阵。"""
    cm = load_official_world_prop(vpk, tmp_dir, mdl_rel)
    # 找到武器根骨或匹配同名骨，构造 local_pose
    # 对于单骨/主控骨武器（w_frying_pan, w_bat 等），同名骨直接继承角色对应骨骼的 world 矩阵
    w_bones = cm.mdl.bones
    # 计算每个武器骨的 world 矩阵
    w_world = {}
    for bi, b in enumerate(w_bones):
        if b.name in char_b2i:
            w_world[bi] = Matrix([list(r) for r in char_res["world"][char_b2i[b.name]]])
        else:
            p_loc, q_loc = cm.rest_local[b.name]
            M_loc = Matrix.Translation(p_loc) @ q_loc.to_matrix().to_4x4()
            par = int(b.parent_bone_index)
            w_world[bi] = (w_world[par] @ M_loc) if (par >= 0 and par in w_world) else M_loc

    # 反推每个骨的 local_pose 传给 spawn_to_blender
    local_pose = {}
    for bi, b in enumerate(w_bones):
        par = int(b.parent_bone_index)
        M_loc = (w_world[par].inverted() @ w_world[bi]) if (par >= 0 and par in w_world) else w_world[bi]
        t, q, _ = M_loc.decompose()
        local_pose[b.name] = (t, q)

    objs = cm.spawn_to_blender(tag, [tmp_dir], local_pose=local_pose)
    mat = bpy.data.materials.new(name=f"wpn_mat_{tag}")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = rgba
    bs.inputs["Roughness"].default_value = 0.38
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(mat)
    return objs


def main() -> None:
    out_dir = cfg.QA_DIR / "p2_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    roots = [cfg.GAME_BASE_DIR]

    mdl_stem = cfg.GAME_BASE_DIR / "models" / "survivors" / "survivor_teenangst"
    m3p = qrk.CompiledModel(mdl_stem)
    pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
    eye_z = float(m3p.mdl.header.eye_position[2])
    print(f"[P2 Render] Loaded base 3P: pel_y={pel_y:+.3f}\", eye_z={eye_z:.2f}\"")

    # [0, 1, 3]: 静态 T-Pose 正面、背面（大狐尾）、面部眼镜特写
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_ground_grid(80.0, 0.0)
    m3p.spawn_to_blender("p2_rest", roots)

    cam = None
    for tag, loc, tgt, lens in [
        ("00_front_tpose",    (0.0, pel_y - 134.0, 36.0), (0.0, pel_y, 35.0), 48.0),
        ("01_back_tail_hair", (-28.0, pel_y + 125.0, 38.0), (0.0, pel_y + 8.0, 36.0), 48.0),
        ("03_face_glasses",   (0.0, pel_y - 24.0, eye_z + 0.4), (0.0, pel_y - 1.5, eye_z - 0.1), 72.0),
    ]:
        if cam is not None:
            bpy.data.objects.remove(cam, do_unlink=True)
        cam = qrk.aim_camera(loc, tgt, lens=lens)
        scene.render.filepath = str(out_dir / f"{tag}.png")
        bpy.ops.render.render(write_still=True)

    # [4] 面部 VTA 实测：mouth_open=0.95 + upper_left_lowerer=1.0
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
    scene.view_settings.view_transform = "Standard"
    m3p.spawn_to_blender("p2_vta", roots, flex_weights={"mouth_open": 0.95, "upper_left_lowerer": 1.0})
    qrk.aim_camera((0.0, pel_y - 24.0, eye_z + 0.4), (0.0, pel_y - 1.5, eye_z - 0.3), lens=72.0)
    scene.render.filepath = str(out_dir / "04_face_vta_test.png")
    bpy.ops.render.render(write_still=True)

    # 1:1 Source 动力学仿真
    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    rig_sim = rtk.ModRigSim(
        "noel_base",
        (mdl_stem.with_suffix(".mdl")).read_bytes(),
        (mdl_stem.with_suffix(".vvd")).read_bytes(),
    )
    b2i = {b.name: i for i, b in enumerate(rig_sim.bones)}
    pose_meta = {}

    # [2] WalkN_Rifle 正面（肩窝与衣领核验）
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_ground_grid(80.0, 0.0)
    pose_w, _ = eval_pose_dict(rig_sim, anim_lib, "a_WalkN_Rifle", 8)
    m3p.spawn_to_blender("p2_walkn", roots, local_pose=pose_w)
    qrk.aim_camera((0.0, pel_y - 82.0, 48.0), (0.0, pel_y, 46.0), lens=54.0)
    scene.render.filepath = str(out_dir / "02_walkn_shoulder.png")
    bpy.ops.render.render(write_still=True)

    # [5] Calm_Pan 平静站姿红青双轴正面
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_ground_grid(80.0, 0.0)
    pose_pan, res_pan = eval_pose_dict(rig_sim, anim_lib, "@Idle_Calm_Frying_Pan", 0)
    m3p.spawn_to_blender("p2_pan", roots, local_pose=pose_pan)
    cam = qrk.aim_camera((0.0, pel_y - 128.0, 34.0), (0.0, pel_y, 33.0), lens=48.0)
    scene.render.filepath = str(out_dir / "05_calm_pan_front.png")
    bpy.ops.render.render(write_still=True)

    bpy.context.view_layer.update()
    from bpy_extras.object_utils import world_to_camera_view
    p_hd = Vector(res_pan["world"][b2i["ValveBiped.Bip01_Head1"]][:3, 3])
    p_pel = Vector(res_pan["world"][b2i["ValveBiped.Bip01_Pelvis"]][:3, 3])
    pose_meta["calm_pan_head_u"] = float(world_to_camera_view(scene, cam, p_hd).x)
    pose_meta["calm_pan_pelvis_u"] = float(world_to_camera_view(scene, cam, p_pel).x)
    pose_meta["calm_pan_hd_pel_dx_in"] = float(p_hd.x - p_pel.x)

    # [6] Calm_Pistol 12° 扭腰露腰近景（躯干用 Calm_Pistol frame=4，双臂用 Calm_Pan 垂体侧防遮挡）
    scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
    scene.view_settings.view_transform = "Standard"
    pose_pis, _ = eval_pose_dict(rig_sim, anim_lib, "a_TeenAngst_AimMatrix_Pistol_Standing_Calm", 4)
    pose_waist = dict(pose_pis)
    for bnm in list(pose_waist.keys()):
        if any(k in bnm for k in ("_L_Clavicle", "_R_Clavicle", "_L_UpperArm", "_R_UpperArm", "_L_Forearm", "_R_Forearm", "_L_Hand", "_R_Hand", "_Finger")):
            pose_waist[bnm] = pose_pan[bnm]
    m3p.spawn_to_blender("p2_waist", roots, local_pose=pose_waist)
    qrk.aim_camera((0.0, pel_y - 46.0, 44.0), (0.0, pel_y - 1.0, 42.5), lens=58.0)
    scene.render.filepath = str(out_dir / "06_calm_pistol_waist.png")
    bpy.ops.render.render(write_still=True)

    # [7] 官方真实近战手持 EF_BONEMERGE 实拍（w_frying_pan 右手握持近景 + w_bat 左手测试）
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td)

        scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_ground_grid(80.0, 0.0)
        pose_fry, res_fry = eval_pose_dict(rig_sim, anim_lib, "@Idle_Standing_fry_pan", 0)
        m3p.spawn_to_blender("p2_fry", roots, local_pose=pose_fry)
        spawn_bonemerged_weapon(
            vpk, tmp_p, "models/weapons/melee/w_frying_pan.mdl", "frypan",
            res_fry, b2i, (0.28, 0.30, 0.36, 1.0)
        )
        p_rh = Vector(res_fry["world"][b2i["ValveBiped.Bip01_R_Hand"]][:3, 3])
        qrk.aim_camera((p_rh.x - 28.0, p_rh.y - 36.0, p_rh.z + 10.0), (p_rh.x + 2.0, p_rh.y, p_rh.z - 2.0), lens=54.0)
        scene.render.filepath = str(out_dir / "07_melee_grip.png")
        bpy.ops.render.render(write_still=True)

        # [8] 官方真实 w_eq_medkit / painpills / molotov / pipebomb 腰背挂身 3/4 实拍
        scene = qrk.reset_scene(600, 600, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
        scene.view_settings.view_transform = "Standard"
        qrk.add_ground_grid(80.0, 0.0)
        m3p.spawn_to_blender("p2_att", roots, local_pose=pose_pan)

        att_map = {att.name: att for att in m3p.mdl.attachments}

        def att_world_mat(name: str) -> Matrix:
            att = att_map[name]
            bi = int(att.parent_bone)
            M_bone = Matrix([list(r) for r in res_pan["world"][bi]])
            lm = np.asarray(att.local_mat, dtype=np.float64).ravel()
            arr4 = np.eye(4, dtype=np.float64)
            if len(lm) == 12:
                arr4[:3, :4] = lm.reshape(3, 4)
            elif len(lm) == 16:
                arr4[:, :] = lm.reshape(4, 4)
            return M_bone @ Matrix([list(r) for r in arr4])

        prop_specs = [
            ("medkit",  "models/w_models/weapons/w_eq_medkit.mdl",    (0.85, 0.15, 0.15, 1.0)),
            ("pills",   "models/w_models/weapons/w_eq_painpills.mdl", (0.95, 0.72, 0.15, 1.0)),
            ("molotov", "models/w_models/weapons/w_eq_molotov.mdl",   (0.20, 0.85, 0.35, 1.0)),
            ("grenade", "models/w_models/weapons/w_eq_pipebomb.mdl",  (0.25, 0.65, 0.95, 1.0)),
            ("pistol",  "models/w_models/weapons/w_pistol_a.mdl",     (0.82, 0.35, 0.88, 1.0)),
        ]
        for aname, mrel, rgba in prop_specs:
            if aname not in att_map:
                continue
            mw = att_world_mat(aname)
            spawn_official_prop_at_matrix(vpk, tmp_p, mrel, aname, mw, rgba)
            pose_meta[f"att_{aname}_pos"] = [round(float(x), 2) for x in mw.translation]

        qrk.aim_camera((58.0, pel_y + 72.0, 44.0), (0.0, pel_y + 4.0, 41.0), lens=48.0)
        scene.render.filepath = str(out_dir / "08_attachments_prop.png")
        bpy.ops.render.render(write_still=True)

    (out_dir / "p2_render_meta.json").write_text(json.dumps(pose_meta, indent=2), encoding="utf-8")
    print("[P2 Render] DONE 9 panels.")


if __name__ == "__main__":
    main()
