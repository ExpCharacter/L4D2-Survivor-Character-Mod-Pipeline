# -*- coding: utf-8 -*-
"""
通用示例预览 5：Blender MCP 持久化无头会话交互预览范本（适配 agy-blender 或其他 Blender MCP 工具）。

核心思路：
  用户提出修改/穿模排查需求时，在持久化 Blender worker 中一次加载编译态模型，
  秒级切换动作（经过 foot_ik_kit.ModRigSim.eval_pose_full 1:1 叠加 proportions+IK+VRD）、
  切换亮红皮肤对比或面部 Flex 字节码，再用 MCP 的 `blender_see`（或多角度抓拍工具）即时出图对齐问题，
  无需每次重启 Blender 或重编 VPK 进游戏验证。

在 Blender MCP (`blender_do`) 中调用示例：
    import sys
    sys.path.insert(0, "<WORKSPACE_ROOT>/.agents/skills/l4d2-character-mod-pipeline/examples")
    import preview_blender_mcp_session as mcp_prev

    ctx = mcp_prev.load_3p_context("<WORKSPACE_ROOT>/dev/noel/game_remake", role="zoey")
    mcp_prev.show_3p_pose(ctx, anim_name="a_TeenAngst_AimMatrix_Rifle_Crouching", frame=4, red_skin_mats=("body", "skin"))
    # 随后直接调用 blender_see(mode="texture", angles=["front", "right", "back", "closeup"]) 即可出图！
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _preview_common as pc  # noqa: E402


def load_3p_context(game_dir: str | Path, role: str = "zoey") -> dict:
    """在持久化 Blender 会话中预加载 3P 编译态模型与官方动画库（跨轮复用，避免重复读盘）。"""
    import foot_ik_kit as rtk
    import qa_render_kit as qrk
    from config_8in1 import OfficialVpkLoader

    root = Path(game_dir).resolve()
    mdl_rel, _ = pc.resolve_role_paths(role)
    mdl_stem = (root / mdl_rel).with_suffix("")
    m3p = qrk.CompiledModel(mdl_stem)
    vpk = OfficialVpkLoader()
    _, raw_ta_mdl = vpk.read("models/survivors/anim_teenangst.mdl")
    _, raw_ta_ani = vpk.read("models/survivors/anim_teenangst.ani")
    anim_lib = rtk.SourceAnimLibrary(raw_ta_mdl, raw_ta_ani)
    rig_sim = rtk.ModRigSim(
        f"mcp_{role}",
        mdl_stem.with_suffix(".mdl").read_bytes(),
        mdl_stem.with_suffix(".vvd").read_bytes(),
    )
    return {
        "root": root,
        "role": role,
        "m3p": m3p,
        "vpk": vpk,
        "anim_lib": anim_lib,
        "rig_sim": rig_sim,
        "pel_y": float(m3p.rest_local["ValveBiped.Bip01_Pelvis"][0].y),
        "eye_z": float(m3p.mdl.header.eye_position[2]),
    }


def show_3p_pose(
    ctx: dict,
    anim_name: str | None = "@Idle_Calm_Frying_Pan",
    frame: int = 0,
    flex_ctrls: dict[str, float] | None = None,
    red_skin_mats: Sequence[str] = (),
    res_x: int = 800,
    res_y: int = 800,
) -> dict:
    """将指定实机等价动作 + 可选 Flex 字节码 + 可选红腿着色实例化到当前 Blender 场景。"""
    import pack_pipeline_kit as ppk
    import qa_render_kit as qrk

    scene = qrk.reset_scene(res_x, res_y, transparent=False, bg_color=(0.15, 0.17, 0.22), samples=16)
    scene.view_settings.view_transform = "Standard"
    qrk.add_studio_fill(34.0)
    qrk.add_ground_grid(80.0, 0.0)

    local_pose = None
    if anim_name:
        local_pose, _ = pc.eval_pose_dict(ctx["rig_sim"], ctx["anim_lib"], anim_name, frame=frame, use_ik=True)
    flex_weights = ppk.eval_mdl_flex_rules(ctx["m3p"].mdl, flex_ctrls) if flex_ctrls else None
    objs = ctx["m3p"].spawn_to_blender(
        "mcp_3p", [ctx["root"]], local_pose=local_pose, flex_weights=flex_weights
    )

    skin_keys = tuple(s.strip().lower() for s in red_skin_mats if s.strip())
    if skin_keys:
        for o in objs:
            if o.type != "MESH":
                continue
            for slot in o.material_slots:
                bm = slot.material
                if bm is None or not bm.use_nodes:
                    continue
                nm = bm.name.lower()
                if any(nm == k or nm.endswith(f"_{k}") or nm.startswith(f"{k}_") for k in skin_keys):
                    bs = bm.node_tree.nodes.get("Principled BSDF")
                    if bs is not None:
                        for lk in list(bs.inputs["Base Color"].links):
                            bm.node_tree.links.remove(lk)
                        bs.inputs["Base Color"].default_value = (1.0, 0.05, 0.05, 1.0)

    pel_y = ctx["pel_y"]
    qrk.aim_camera((0.0, pel_y - 115.0, 34.0), (0.0, pel_y, 32.0), lens=48.0)
    return {
        "spawned_meshes": [o.name for o in objs if o.type == "MESH"],
        "anim": anim_name,
        "frame": frame,
        "active_flex": {k: v for k, v in (flex_weights or {}).items() if abs(v) > 1e-4},
    }
