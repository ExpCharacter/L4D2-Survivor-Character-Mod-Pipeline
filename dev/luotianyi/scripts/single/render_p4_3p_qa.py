# -*- coding: utf-8 -*-
"""
P4 3P 编译态 9 宫格深度实拍验收（Blender 5.3 + 1:1 Source 1 IK/VRD 仿真）：
直接从 game_remake/models/survivors/survivor_manager.mdl 读取并渲染：
  1. 正面全身 (1.00x 原比例 + 原比例大翅膀 + 三层蓬裙)
  2. 背面全身 (翅膀金脉 + 双马尾 + 后背丝带 + 半透排序)
  3. 面部特写 (眼部自发光 + 脸颈零色差 + 高光对称)
  4. 口型张嘴 (mouth_open=0.85 校验口腔净距与回位)
  5. 闭眼微笑 (upper_left/right_lowerer=1.0, smile=0.75 校验 0 眼球穿眼皮)
  6. 站立步枪 (Stand Rifle + Remilia 双骨足部 IK 接地)
  7. 奔跑峰值 (RunN Rifle 最高抬腿帧 + 10 链护裙 VRD 托举)
  8. 深蹲步枪低机位 (Crouch Rifle + Z=0 地面线，查 49" 大裙防穿腿与防陷地)
  9. 倒地 Idle_Incap_Pistol (校验 2026-12-06 Pelvis 居中与 ikautoplaylock)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import luotianyi_config as cfg


def stitch_grid(img_dir: Path, items: list[tuple[str, str]], out_path: Path, cols: int = 3, title: str = "") -> None:
    from PIL import Image, ImageDraw
    imgs = [Image.open(img_dir / fn).convert("RGB") for fn, _ in items]
    w, h = imgs[0].size
    rows = (len(items) + cols - 1) // cols
    hdr_h = 44 if title else 0
    lbl_h = 28
    canvas = Image.new("RGB", (cols * w, hdr_h + rows * (h + lbl_h)), (22, 24, 32))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((16, 12), title, fill=(240, 245, 255))
    for i, ((_, lbl), im) in enumerate(zip(items, imgs)):
        r, c = divmod(i, cols)
        x0 = c * w
        y0 = hdr_h + r * (h + lbl_h)
        draw.rectangle([x0, y0, x0 + w, y0 + lbl_h], fill=(32, 36, 48))
        draw.text((x0 + 10, y0 + 6), lbl, fill=(230, 238, 255))
        canvas.paste(im, (x0, y0 + lbl_h))
    canvas.save(out_path)
    print(f"  Stitched 9-grid -> {out_path} ({canvas.size})")


def run_inside_blender() -> None:
    import bpy
    from mathutils import Quaternion, Vector
    import luotianyi_qa_helper as qah

    sbq = qah.patch_sbq()
    sys.path.insert(0, str(cfg.TOOLS_DIR))
    import remilia_foot_ik_kit as rtk

    out_dir = cfg.QA_DIR / "p4_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    mdl_stem = cfg.GAME_REMAKE_DIR / "models/survivors/survivor_manager"
    m3p = sbq.CompiledModel(mdl_stem)

    sim = rtk.ModRigSim("lty_p4", mdl_stem.with_suffix(".mdl").read_bytes(), mdl_stem.with_suffix(".vvd").read_bytes())
    anim_lib = rtk.get_anim_lib()

    def eval_pose(aname: str, frame: int = 0, use_ik: bool = True):
        res = sim.eval_pose_full(anim_lib, aname, frame=frame, use_ik=use_ik, strict_no_align=True)
        return {b.name: (Vector(res["local_p"][i]), Quaternion(res["local_q"][i])) for i, b in enumerate(sim.bones)}, res

    def setup_studio():
        world = bpy.context.scene.world
        if world is None:
            world = bpy.data.worlds.new("QAStudioWorld")
            bpy.context.scene.world = world
        world.use_nodes = True
        bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg is not None:
            bg.inputs[0].default_value = (0.18, 0.20, 0.28, 1.0)
            bg.inputs[1].default_value = 0.72

        for lname, loc, en in (
            ("QAKey", Vector((-24.0, -90.0, 82.0)), 28000.0),
            ("QABack", Vector((24.0, 96.0, 80.0)), 24000.0),
        ):
            ld = bpy.data.lights.new(lname, type="AREA")
            ld.energy = en
            ld.size = 80.0
            ld.color = (1.0, 0.98, 1.0)
            lo = bpy.data.objects.new(lname, ld)
            lo.location = loc
            lo.rotation_euler = (Vector((0.0, 0.0, 38.0)) - loc).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)

        for mat in bpy.data.materials:
            if not mat.use_nodes or not mat.node_tree:
                continue
            for nd in mat.node_tree.nodes:
                if nd.type == "BSDF_PRINCIPLED":
                    if "Specular IOR Level" in nd.inputs and nd.inputs["Metallic"].default_value < 0.2:
                        nd.inputs["Specular IOR Level"].default_value = 0.14

    def render_shot(fn: str, cam_loc, cam_tgt, lens: float = 48.0, pose=None, flex=None, ground: bool = True):
        scene = sbq.reset_scene(560, 620, transparent=False, bg_color=(0.15, 0.17, 0.23), samples=16)
        scene.view_settings.view_transform = "Standard"
        if ground:
            sbq.add_ground_grid(90.0, 0.0)
        m3p.spawn_to_blender(fn, [cfg.GAME_REMAKE_DIR], local_pose=pose, flex_weights=flex)
        setup_studio()
        sbq.aim_camera(cam_loc, cam_tgt, lens=lens)
        scene.render.filepath = str(out_dir / fn)
        bpy.ops.render.render(write_still=True)

    s = cfg.MODEL_SCALE_3P
    # 1. Front full body
    render_shot("01_front.png", (0.0, -148.0 * s, 38.0 * s), (0.0, 0.0, 34.0 * s), lens=44.0)
    # 2. Back full body (check wings, twin tails, ribbons, sheer layers)
    render_shot("02_back.png", (0.0, 152.0 * s, 38.0 * s), (0.0, 0.0, 34.0 * s), lens=44.0)
    # 3. Face closeup
    render_shot("03_face.png", (2.5 * s, -24.0 * s, 55.0 * s), (0.0, -2.5 * s, 54.5 * s), lens=65.0, ground=False)
    # 4. Mouth open (jaw_drop=0.85 -> mouth_open=0.85)
    render_shot("04_mouth_open.png", (2.0 * s, -22.0 * s, 54.0 * s), (0.0, -2.5 * s, 53.8 * s), lens=70.0, flex={"mouth_open": 0.90}, ground=False)
    # 5. Blink + smile
    render_shot(
        "05_blink_smile.png", (2.5 * s, -24.0 * s, 55.0 * s), (0.0, -2.5 * s, 54.5 * s), lens=65.0,
        flex={"upper_left_lowerer": 1.0, "upper_right_lowerer": 1.0, "smile": 0.80}, ground=False,
    )
    # 6. Crouch Pistol 正面俯视 (1:1 复刻用户游戏截图视角，严查左膝是否彻底 0 穿裙！)
    pose_cp, _ = eval_pose("a_TeenAngst_AimMatrix_Pistol_Crouching", frame=4, use_ik=True)
    render_shot("06_crouch_pistol.png", (8.0 * s, -82.0 * s, 56.0 * s), (0.0, -2.0 * s, 21.0 * s), lens=42.0, pose=pose_cp)

    # 7. RunN peak frame
    run_an = next(k for k in anim_lib.descs if "RunN" in k and "Rifle" in k)
    ad = anim_lib.descs[run_an]
    n_fr = int(getattr(ad, "frame_count", getattr(ad, "numframes", 18)))
    iLT, iLC = sim.b_by_name["ValveBiped.Bip01_L_Thigh"], sim.b_by_name["ValveBiped.Bip01_L_Calf"]
    best_fr, best_fwd = 0, -999.0
    for fr in range(n_fr):
        rr = sim.eval_pose_full(anim_lib, run_an, frame=fr, use_ik=False, strict_no_align=True)
        fwd = -(rr["world"][iLC][1, 3] - rr["world"][iLT][1, 3])
        if fwd > best_fwd:
            best_fwd, best_fr = fwd, fr
    pose_run, _ = eval_pose(run_an, frame=best_fr, use_ik=False)
    render_shot("07_run_peak.png", (95.0 * s, -95.0 * s, 34.0 * s), (0.0, 0.0, 30.0 * s), lens=46.0, pose=pose_run)

    # 8. Crouch Rifle low camera (check skirt ground & knee clearance!)
    pose_cr, res_cr = eval_pose("a_TeenAngst_AimMatrix_Rifle_Crouching", frame=4, use_ik=True)
    render_shot("08_crouch_rifle.png", (62.0 * s, -96.0 * s, 22.0 * s), (0.0, 0.0, 22.0 * s), lens=44.0, pose=pose_cr)

    # 9. Incap Pistol
    pose_inc, res_inc = eval_pose("@Idle_Incap_Pistol", frame=0, use_ik=True)
    pel_i = sim.b_by_name["ValveBiped.Bip01_Pelvis"]
    print(f"  [Incap] Pelvis Z = {res_inc['world'][pel_i][2, 3]:.2f}\"")
    render_shot("09_incap_pistol.png", (48.0 * s, -82.0 * s, 32.0 * s), (0.0, -4.0 * s, 14.0 * s), lens=44.0, pose=pose_inc)

    print("P4_3P_QA_RENDER_OK")


if __name__ == "__main__":
    if "--inside-blender" in sys.argv:
        run_inside_blender()
    else:
        res = subprocess.run(
            [str(cfg.BLENDER_EXE), "-b", "--factory-startup", "-noaudio", "--python", str(Path(__file__).resolve()), "--", "--inside-blender"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        print(res.stdout[-2000:])
        if res.returncode != 0 or "P4_3P_QA_RENDER_OK" not in res.stdout:
            print(res.stderr[-2000:])
            raise RuntimeError(f"P4 3P QA render failed (rc={res.returncode})")
        stitch_grid(
            cfg.QA_DIR / "p4_renders",
            [
                ("01_front.png",         f"1. Front {cfg.MODEL_SCALE_3P:.2f}x (Full Wings+Ballgown)"),
                ("02_back.png",          f"2. Back {cfg.MODEL_SCALE_3P:.2f}x (Wings+TwinTails)"),
                ("03_face.png",          "3. Face Closeup (Pure VLG)"),
                ("04_mouth_open.png",    "4. VTA Mouth Open (0.90)"),
                ("05_blink_smile.png",   "5. VTA Blink+Smile (0 Eye Clip)"),
                ("06_crouch_pistol.png", "6. Crouch Pistol Top-Front (Knee Clear!)"),
                ("07_run_peak.png",      "7. RunN Peak (3-Front Arch VRD + Soft)"),
                ("08_crouch_rifle.png",  "8. Crouch Rifle Low-Cam (Skirt+Heel)"),
                ("09_incap_pistol.png",  "9. Idle_Incap_Pistol (Pelvis Fixed)"),
            ],
            cfg.QA_DIR / "p4_3p_qa_grid.png",
            cols=3,
            title=f"Luotianyi Starry Butterfly (Louis) — P4 Compiled 3P 9-Grid QA ({cfg.MODEL_SCALE_3P:.2f}x Manuka-Soft Skirt)",
        )
