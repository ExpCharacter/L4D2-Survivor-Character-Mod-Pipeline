# -*- coding: utf-8 -*-
"""
《白银之城》阿芙（Alf）原版 1.0.6 (全无损) vs 轻量版 1.0.6_lite 1:1 实拍画质对比工具。

三阶段流水线（默认一键自动串联）：
1. prep (便携 Python)：从成品 VPK 真实解包原版与轻量版 Zoey 分包；对轻量版压缩 VTF 使用
   GPU 硬件级 BC1/BC3 解码器 (texture2ddecoder) 与精确 BGR888 解码，还原出 GPU 真实采样像素
   供 Blender 5.x 读取（严格 1:1 反映真实 DX9/NekoShader 显卡解压画质，绝不经由偏暗软件解码）；
2. blender (Blender 5.x CLI)：同一场景、同一灯光、同一姿势与采样，高清 900x900 渲染 4 大核心视角：
   - 01_front_full : 全身正面站姿（整体明度/头发/裙身）
   - 02_face_hair  : 脸部/眼部/粉发超近景（验无损 BGR888 五官 + 2K DXT1 粉发零色带）
   - 03_pbr_detail : 胸口领结/蕾丝/怀表金属/白丝 PBR 特写（验 DXT1/DXT5 法线、MRAO 金属高光与镂空）
   - 04_tail_glass : 背面 S 型猫尾流光 + 1024 DXT1 玻璃罩 + 后背蕾丝特写
3. stitch (便携 Python)：逐视角计算成图 PSNR / MAE，生成 10x 放大残差对比图与 100% 原像素特写对比图，
   落盘至 build/阿芙/1.0.6_lite/贴图对比图/。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]

WORK_DIR = PROJECT_ROOT / "build_lite" / "_compare_work"
ORIG_STAGE = WORK_DIR / "orig_stage"
LITE_STAGE = WORK_DIR / "lite_stage"
RENDER_DIR = WORK_DIR / "renders"
TARGET_VERSION = "1.0.7"
OUT_CMP_DIR = WORKSPACE_ROOT / "build" / "阿芙" / f"{TARGET_VERSION}_lite" / "贴图对比图"
QA_CMP_DIR = PROJECT_ROOT / "qa" / f"lite_compare_{TARGET_VERSION}"

SRC_ZOEY_VPK = WORKSPACE_ROOT / "build" / "阿芙" / TARGET_VERSION / "独立分包" / f"阿芙_Zoey_{TARGET_VERSION}.vpk"
LITE_ZOEY_VPK = WORKSPACE_ROOT / "build" / "阿芙" / f"{TARGET_VERSION}_lite" / "独立分包" / f"阿芙_Zoey_{TARGET_VERSION}_lite.vpk"
def _detect_blender_exe() -> Path:
    env_val = os.environ.get("BLENDER_EXE", "").strip()
    if env_val:
        return Path(env_val)
    found = shutil.which("blender")
    if found:
        return Path(found)
    for root in (
        Path(r"C:\Program Files (x86)\Steam"),
        Path(r"C:\Program Files\Steam"),
        Path(r"C:\SteamLibrary"),
        Path(r"D:\SteamLibrary"),
        Path(r"E:\SteamLibrary"),
    ):
        cand = root / "steamapps" / "common" / "Blender" / "blender.exe"
        if cand.exists():
            return cand
    return Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe")


BLENDER_EXE = _detect_blender_exe()


def _write_rgba_vtf_mirror(rgba: np.ndarray, out_path: Path, orig_flags: int) -> None:
    """将 GPU 解码后的单层顶层 RGBA 写入无损 VTF 7.2 RGBA8888 镜像，供 Blender 精确还原像素。"""
    h, w, _ = rgba.shape
    header = bytearray(80)
    struct.pack_into("<4sIIIHHIHH", header, 0, b"VTF\0", 7, 2, 80, w, h, orig_flags, 1, 0)
    struct.pack_into("<3f", header, 32, 0.5, 0.5, 0.5)
    struct.pack_into("<fIBiBBH", header, 48, 1.0, 0, 1, -1, 0, 0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(header) + np.ascontiguousarray(rgba, dtype=np.uint8).tobytes())


def stage_prep() -> None:
    for p in (
        SCRIPT_DIR,
        SCRIPT_DIR / "single",
        WORKSPACE_ROOT / "dev" / "shared" / "lib",
        WORKSPACE_ROOT / "tools" / "third_party",
        WORKSPACE_ROOT / "tools" / "_sourceio",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import build_lite_textures as blt  # noqa: E402
    from config_8in1 import read_vpk_index, read_vpk_payload  # noqa: E402

    print("=== [Compare Stage 1/3] Extracting 1.0.6 & 1.0.6_lite Zoey VPKs (GPU-exact BC1/BC3 decode) ===", flush=True)
    assert SRC_ZOEY_VPK.is_file(), SRC_ZOEY_VPK
    assert LITE_ZOEY_VPK.is_file(), LITE_ZOEY_VPK

    for st in (ORIG_STAGE, LITE_STAGE, RENDER_DIR):
        if st.exists():
            shutil.rmtree(st)
        st.mkdir(parents=True, exist_ok=True)

    for vpk_p, stage_d, decode_compressed in (
        (SRC_ZOEY_VPK, ORIG_STAGE, False),
        (LITE_ZOEY_VPK, LITE_STAGE, True),
    ):
        raw_dir, entries = read_vpk_index(vpk_p)
        vtf_decoded = 0
        for rel, ent in entries.items():
            data = read_vpk_payload(vpk_p, raw_dir, ent)
            out_p = stage_d / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            rel_low = rel.lower()
            if decode_compressed and rel_low.startswith("materials/models/survivors/alf_zoey/") and rel_low.endswith(".vtf"):
                fn = Path(rel_low).name
                if fn.startswith("lightwarp_"):
                    out_p.write_bytes(data)
                else:
                    _, _, _, _, _, _, flg = struct.unpack_from("<4sIIIHHI", data, 0)
                    gpu_rgba, _, _, _, _ = blt.decode_vtf_gpu_exact(data)
                    _write_rgba_vtf_mirror(gpu_rgba, out_p, flg)
                    vtf_decoded += 1
            else:
                out_p.write_bytes(data)
        print(f"  Extracted {vpk_p.name} -> {stage_d.name} (entries={len(entries)}, gpu_vtf_mirrored={vtf_decoded})", flush=True)


def stage_blender() -> None:
    import bpy
    from mathutils import Quaternion, Vector

    for p in (
        SCRIPT_DIR / "single",
        WORKSPACE_ROOT / "dev" / "shared" / "lib",
        WORKSPACE_ROOT / "tools" / "_sourceio",
        WORKSPACE_ROOT / "tools",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import config as cfg  # noqa: E402
    import qa_helper as qah  # noqa: E402
    import remilia_foot_ik_kit as rtk  # noqa: E402
    from config_8in1 import OfficialVpkLoader  # noqa: E402

    sbq = qah.patch_sbq()

    p1_rep = json.loads((cfg.QA_DIR / "p1_build_report.json").read_text(encoding="utf-8"))
    eye_z = float(p1_rep["eye_z"])
    sc = float(cfg.MODEL_SCALE_3P)

    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)

    mdl3_b = (ORIG_STAGE / cfg.ZOEY_3P_MDL_REL).read_bytes()
    vvd3_b = (ORIG_STAGE / cfg.ZOEY_3P_MDL_REL).with_suffix(".vvd").read_bytes()
    rig_sim = rtk.ModRigSim("alf_cmp", mdl3_b, vvd3_b)
    res_calm = rig_sim.eval_pose_full(anim_lib, "@Idle_Calm_Frying_Pan", frame=0, use_ik=True, strict_no_align=True)
    pose_calm = {
        b.name: (
            Vector((float(res_calm["local_p"][i][0]), float(res_calm["local_p"][i][1]), float(res_calm["local_p"][i][2]))),
            Quaternion((float(res_calm["local_q"][i][0]), float(res_calm["local_q"][i][1]), float(res_calm["local_q"][i][2]), float(res_calm["local_q"][i][3]))),
        )
        for i, b in enumerate(rig_sim.bones)
    }

    def add_lights(center_z: float) -> None:
        # 强立体感三点布光，充分暴露 PBR 法线、金属高光与色带差异
        specs = [
            ("Key", (-46.0, -82.0, center_z + 34.0), (0.0, 0.0, center_z), 17500.0, 48.0, (1.0, 0.99, 0.97)),
            ("Fill", (58.0, -68.0, center_z + 18.0), (0.0, 0.0, center_z), 7000.0, 62.0, (0.94, 0.96, 1.0)),
            ("Rim", (48.0, 88.0, center_z + 30.0), (0.0, 0.0, center_z), 14000.0, 46.0, (0.92, 0.96, 1.0)),
        ]
        for nm, loc, tgt, energy, sz, col in specs:
            ld = bpy.data.lights.new(nm, type="AREA")
            ld.energy = energy
            ld.size = sz
            ld.color = col
            lo = bpy.data.objects.new(nm, ld)
            lo.location = Vector(loc)
            lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(lo)

    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    for variant, stage_d in (("orig", ORIG_STAGE), ("lite", LITE_STAGE)):
        m3p = sbq.CompiledModel(stage_d / "models" / "survivors" / "survivor_teenangst")
        pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)

        # 场景 A: Calm 自然站姿 -> 全身、PBR 服装/怀表特写、猫尾流光+玻璃罩特写
        scene = sbq.reset_scene(900, 900, transparent=False, bg_color=(0.13, 0.15, 0.20), samples=24)
        scene.view_settings.view_transform = "Standard"
        add_lights(32.0 * sc)
        sbq.add_ground_grid(80.0, 0.0)
        m3p.spawn_to_blender(f"alf_{variant}_calm", [stage_d], local_pose=pose_calm, flex_weights={"smile": 0.55})
        cam = None
        for tag, loc, tgt, lens in [
            ("01_front_full", (0.0, -114.0 * sc, 32.0 * sc), (0.0, -1.0, 30.0 * sc), 52.0),
            ("03_pbr_detail", (-14.0 * sc, -48.0 * sc, 34.0 * sc), (0.0, -1.0, 32.0 * sc), 62.0),
            ("04_tail_glass", (-40.0 * sc, 45.0 * sc, 31.0 * sc), (0.0, 6.0 * sc, 29.5 * sc), 58.0),
        ]:
            if cam is not None:
                bpy.data.objects.remove(cam, do_unlink=True)
            cam = sbq.aim_camera(loc, tgt, lens=lens)
            scene.render.filepath = str(RENDER_DIR / f"{tag}_{variant}.png")
            bpy.ops.render.render(write_still=True)

        # 场景 B: Rest 态脸部/眼部/头发超近景
        scene = sbq.reset_scene(900, 900, transparent=False, bg_color=(0.13, 0.15, 0.20), samples=24)
        scene.view_settings.view_transform = "Standard"
        add_lights(eye_z)
        m3p.spawn_to_blender(f"alf_{variant}_face", [stage_d], flex_weights={"smile": 0.65})
        sbq.aim_camera((2.0 * sc, pel_y - 24.5 * sc, eye_z + 0.4 * sc), (0.0, pel_y - 1.0 * sc, eye_z - 0.3 * sc), lens=66.0)
        scene.render.filepath = str(RENDER_DIR / f"02_face_hair_{variant}.png")
        bpy.ops.render.render(write_still=True)


def stage_stitch() -> None:
    from PIL import Image, ImageDraw, ImageFont

    print("=== [Compare Stage 3/3] Computing Render PSNR/MAE & Stitching Side-by-Side Comparison ===", flush=True)
    OUT_CMP_DIR.mkdir(parents=True, exist_ok=True)
    QA_CMP_DIR.mkdir(parents=True, exist_ok=True)

    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
        font_sm = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    views = [
        ("01_front_full", "全身正面 (Calm)", (240, 200, 660, 620), "全身衣裙局部 1:1"),
        ("02_face_hair",  "脸/眼/粉发特写",  (190, 210, 610, 630), "眼部/粉发 1:1 放大"),
        ("03_pbr_detail", "服装/怀表/蕾丝 PBR", (200, 220, 620, 640), "织物法线/金属高光 1:1"),
        ("04_tail_glass", "猫尾流光/玻璃罩",  (220, 240, 640, 660), "猫尾管芯/玻璃法线 1:1"),
    ]

    cell_w, cell_h, bar_h = 560, 560, 36
    grid = Image.new("RGB", (cell_w * 3, (cell_h + bar_h) * len(views)), (18, 20, 26))
    dr = ImageDraw.Draw(grid)

    crop_w, crop_h = 460, 460
    zoom_grid = Image.new("RGB", (crop_w * 2, (crop_h + bar_h) * len(views)), (18, 20, 26))
    dr_z = ImageDraw.Draw(zoom_grid)

    metrics = {}
    for row_i, (tag, title, crop_box, crop_title) in enumerate(views):
        im_o = Image.open(RENDER_DIR / f"{tag}_orig.png").convert("RGB")
        im_l = Image.open(RENDER_DIR / f"{tag}_lite.png").convert("RGB")
        ao = np.array(im_o, dtype=np.float32)
        al = np.array(im_l, dtype=np.float32)
        abs_diff = np.abs(ao - al)
        mae = float(abs_diff.mean())
        mse = float(np.mean(abs_diff ** 2))
        p_db = 99.99 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)
        p99_diff = float(np.percentile(abs_diff, 99))
        max_diff = float(abs_diff.max())
        metrics[tag] = {
            "title": title,
            "render_psnr_db": round(p_db, 2),
            "render_mae": round(mae, 3),
            "render_p99_abs_diff": round(p99_diff, 2),
            "render_max_abs_diff": round(max_diff, 1),
        }
        print(f"  [{tag:14s}] Render PSNR={p_db:5.2f} dB | MAE={mae:.3f}/255 | p99={p99_diff:.1f} | max={max_diff:.0f}")

        # 10x 放大差异图（纯黑 = 0 误差，亮红/黄 = 差异）
        amp = np.clip(abs_diff * 10.0, 0, 255).astype(np.uint8)
        im_diff = Image.fromarray(amp, mode="RGB")

        y0 = row_i * (cell_h + bar_h)
        labels = [
            f"{title} | 原版 {TARGET_VERSION} 无损 (189.5 MB)",
            f"{title} | 轻量版 {TARGET_VERSION}_lite (48.6 MB)",
            f"10x 放大差异 | PSNR={p_db:.2f} dB, MAE={mae:.2f}/255",
        ]
        for col_i, (im_src, lbl) in enumerate(zip((im_o, im_l, im_diff), labels)):
            x0 = col_i * cell_w
            dr.rectangle([x0, y0, x0 + cell_w - 1, y0 + bar_h - 1], fill=(30, 34, 44))
            dr.text((x0 + 10, y0 + 6), lbl, fill=(238, 242, 250), font=font_sm)
            grid.paste(im_src.resize((cell_w, cell_h), Image.Resampling.LANCZOS), (x0, y0 + bar_h))
            dr.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h + bar_h - 1], outline=(58, 65, 82), width=1)

        # 100% 原像素局部裁切特写（左原版、右轻量版）
        yz = row_i * (crop_h + bar_h)
        co = im_o.crop(crop_box).resize((crop_w, crop_h), Image.Resampling.NEAREST)
        cl = im_l.crop(crop_box).resize((crop_w, crop_h), Image.Resampling.NEAREST)
        for ci, (cim, clbl) in enumerate((
            (co, f"{crop_title} | 原版 {TARGET_VERSION} 无损"),
            (cl, f"{crop_title} | 轻量版 (PSNR={p_db:.2f} dB)"),
        )):
            xz = ci * crop_w
            dr_z.rectangle([xz, yz, xz + crop_w - 1, yz + bar_h - 1], fill=(30, 34, 44))
            dr_z.text((xz + 10, yz + 6), clbl, fill=(238, 242, 250), font=font_sm)
            zoom_grid.paste(cim, (xz, yz + bar_h))
            dr_z.rectangle([xz, yz, xz + crop_w - 1, yz + crop_h + bar_h - 1], outline=(58, 65, 82), width=1)

    p_main = OUT_CMP_DIR / "01_画质对比_原版vs轻量版.png"
    p_zoom = OUT_CMP_DIR / "02_局部1比1特写对比.png"
    grid.save(p_main, format="PNG")
    zoom_grid.save(p_zoom, format="PNG")
    shutil.copy2(p_main, QA_CMP_DIR / p_main.name)
    shutil.copy2(p_zoom, QA_CMP_DIR / p_zoom.name)
    (QA_CMP_DIR / "render_compare_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_CMP_DIR / "render_compare_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved comparison images:\n    {p_main}\n    {p_zoom}", flush=True)


def main() -> None:
    global TARGET_VERSION, OUT_CMP_DIR, QA_CMP_DIR, SRC_ZOEY_VPK, LITE_ZOEY_VPK
    # Blender CLI 传入脚本参数位于 '--' 之后
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "prep", "blender", "stitch"), default="all")
    ap.add_argument("--version", default="1.0.7")
    args = ap.parse_args(argv)
    TARGET_VERSION = args.version
    OUT_CMP_DIR = WORKSPACE_ROOT / "build" / "阿芙" / f"{TARGET_VERSION}_lite" / "贴图对比图"
    QA_CMP_DIR = PROJECT_ROOT / "qa" / f"lite_compare_{TARGET_VERSION}"
    SRC_ZOEY_VPK = WORKSPACE_ROOT / "build" / "阿芙" / TARGET_VERSION / "独立分包" / f"阿芙_Zoey_{TARGET_VERSION}.vpk"
    LITE_ZOEY_VPK = WORKSPACE_ROOT / "build" / "阿芙" / f"{TARGET_VERSION}_lite" / "独立分包" / f"阿芙_Zoey_{TARGET_VERSION}_lite.vpk"

    if args.stage == "prep":
        stage_prep()
    elif args.stage == "blender":
        stage_blender()
    elif args.stage == "stitch":
        stage_stitch()
    else:
        stage_prep()
        print("\n=== [Compare Stage 2/3] Rendering 4x2 HD Views via Blender 5.x ===", flush=True)
        res = subprocess.run(
            [str(BLENDER_EXE), "--background", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--stage", "blender", "--version", TARGET_VERSION],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            print(res.stdout[-2500:])
            print(res.stderr[-2500:])
            raise RuntimeError(f"Blender render failed (rc={res.returncode})")
        stage_stitch()


if __name__ == "__main__":
    main()
