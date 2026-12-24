# -*- coding: utf-8 -*-
"""
通用示例预览 3：编译态面部 Flex 字节码等价预览（说话元音、待机/轻度战斗闭颌与眨眼防穿皮）。

原理：直接执行编译态 .mdl 内真实的 `flex_rules` 字节码（pack_pipeline_kit.eval_mdl_flex_rules），
将求值出的 22 帧 VTA 权重传入 Blender 渲染，1:1 等价预览游戏内说话口型与闭颌策略（档位 A vs 档位 B）。

用法：
    python preview_3p_face_flex_phonemes.py --input <game_dir_or_vpk> --role zoey --out <out_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _preview_common as pc  # noqa: E402

# 6 组最能暴露口型/闭颌/眨眼问题的 L4D2 实机控制器输入
FLEX_CASES: list[tuple[str, str, dict[str, float]]] = [
    ("01_basis", "1. Basis (Closed)", {}),
    (
        "02_exp_idle",
        "2. exp_idle_02/03 (jaw=0)",
        {
            "jaw_drop": 0.0,
            "left_stretcher": 0.35,
            "right_stretcher": 0.35,
            "left_part": 0.30,
            "right_part": 0.30,
            "left_mouth_drop": 0.25,
            "right_mouth_drop": 0.25,
        },
    ),
    (
        "03_exp_angry1",
        "3. exp_angry_1 (jaw_clench)",
        {
            "jaw_drop": 0.0,
            "jaw_clencher": 0.55,
            "left_stretcher": 0.40,
            "right_stretcher": 0.40,
            "left_part": 0.28,
            "right_part": 0.28,
            "left_upper_raiser": 0.35,
            "right_upper_raiser": 0.35,
        },
    ),
    (
        "04_phoneme_aa",
        "4. Phoneme 'aa' (Speech)",
        {
            "jaw_drop": 0.85,
            "left_mouth_drop": 0.45,
            "right_mouth_drop": 0.45,
        },
    ),
    (
        "05_phoneme_ow",
        "5. Phoneme 'ow' (Round)",
        {
            "jaw_drop": 0.55,
            "left_funneler": 0.85,
            "right_funneler": 0.85,
            "left_puckerer": 0.45,
            "right_puckerer": 0.45,
        },
    ),
    (
        "06_blink_smile",
        "6. Wink + Smile (Eye Check)",
        {
            "left_lid_closer": 1.0,
            "left_corner_puller": 0.55,
            "right_corner_puller": 0.55,
        },
    ),
]


def render_in_blender(input_path: Path, role: str, out_dir: Path, size: int = 560) -> None:
    import bpy
    import pack_pipeline_kit as ppk
    import qa_render_kit as qrk

    out_dir.mkdir(parents=True, exist_ok=True)
    mdl_rel, _ = pc.resolve_role_paths(role)
    eval_report = {}

    with pc.open_model_root(input_path) as root:
        mdl_stem = (root / mdl_rel).with_suffix("")
        m3p = qrk.CompiledModel(mdl_stem)
        pel_y = float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y)
        eye_z = float(m3p.mdl.header.eye_position[2])
        roots = [root]

        for tag, _label, ctrls in FLEX_CASES:
            fw = ppk.eval_mdl_flex_rules(m3p.mdl, ctrls) if ctrls else {}
            eval_report[tag] = {k: v for k, v in fw.items() if abs(v) > 1e-4}
            scene = qrk.reset_scene(size, size, transparent=False, bg_color=(0.17, 0.19, 0.24), samples=16)
            scene.view_settings.view_transform = "Standard"
            qrk.add_studio_fill(eye_z)
            m3p.spawn_to_blender(f"face_{tag}", roots, flex_weights=fw)
            qrk.aim_camera((0.0, pel_y - 23.0, eye_z - 0.3), (0.0, pel_y - 1.2, eye_z - 0.9), lens=72.0)
            scene.render.filepath = str(out_dir / f"{tag}.png")
            bpy.ops.render.render(write_still=True)

        del m3p

    (out_dir / "flex_eval_report.json").write_text(
        json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Preview Face Flex] Rendered {len(FLEX_CASES)} panels + flex_eval_report.json to {out_dir}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description="Compiled MDL flex_rules bytecode speech & closed-jaw preview")
    ap.add_argument("--input", required=True, help="Compiled game dir or .vpk file")
    ap.add_argument("--role", default="zoey", help="Survivor role key")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--size", type=int, default=560, help="Square panel size in px")
    ap.add_argument("--blender", default=None, help="Optional explicit Blender executable path")
    ap.add_argument("--in-blender", action="store_true", help="Internal flag when running inside Blender")
    args = ap.parse_args(argv)

    out_dir = Path(args.out).resolve()
    if args.in_blender:
        render_in_blender(Path(args.input), args.role, out_dir, size=args.size)
        return

    pc.launch_blender_script(
        Path(__file__).resolve(),
        ["--in-blender", "--input", str(Path(args.input).resolve()), "--role", args.role, "--out", str(out_dir), "--size", str(args.size)],
        blender_exe=Path(args.blender) if args.blender else None,
    )
    import qa_render_kit as qrk

    panels = [(out_dir / f"{tag}.png", label) for tag, label, _ in FLEX_CASES]
    grid_path = out_dir / "preview_3p_face_flex_grid.png"
    qrk.stitch_grid(panels, grid_path, cols=3, cell_size=(args.size, args.size))
    print(f"[Preview Face Flex] Grid saved: {grid_path}")


if __name__ == "__main__":
    main()
