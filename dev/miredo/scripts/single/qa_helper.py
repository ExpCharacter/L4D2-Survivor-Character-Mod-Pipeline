# -*- coding: utf-8 -*-
"""
米蕾朵（Miredo）Blender 5.3.1 编译态渲染与 QA 拼图薄封装（直连公共库 qa_render_kit）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import config as cfg

if str(cfg.DEV_SHARED_LIB) not in sys.path:
    sys.path.insert(0, str(cfg.DEV_SHARED_LIB))
import qa_render_kit as qrk  # noqa: E402

stitch_grid = qrk.stitch_grid


def get_render_kit():
    return SimpleNamespace(
        CompiledModel=qrk.CompiledModel,
        AnimDecoder=qrk.AnimDecoder,
        decode_viewmodel_anim_world=qrk.decode_viewmodel_anim_world,
        parse_vrd_file=qrk.parse_vrd_file,
        evaluate_vrd_helpers=qrk.evaluate_vrd_helpers,
        resolve_vmt=qrk.resolve_vmt,
        parse_vmt_kv=qrk.parse_vmt_kv,
        smd_euler_to_quat=qrk.smd_euler_to_quat,
        reset_scene=qrk.reset_scene,
        aim_camera=qrk.aim_camera,
        aim_camera_fov=qrk.aim_camera_fov,
        add_ground_grid=qrk.add_ground_grid,
        add_studio_fill=qrk.add_studio_fill,
        build_sim_pose=qrk.build_sim_pose,
        build_hand_tester_open=qrk.build_hand_tester_open,
        load_vtf_to_bpy_image=qrk.load_vtf_to_bpy_image,
        make_blender_material=qrk.make_blender_material,
    )


# 兼容 bill_deathpose_kit.py 调用 qah.patch_sbq()
patch_sbq = get_render_kit
