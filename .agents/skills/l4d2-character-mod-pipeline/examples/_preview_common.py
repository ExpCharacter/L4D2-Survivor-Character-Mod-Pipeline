# -*- coding: utf-8 -*-
"""
通用 L4D2 游戏内等价预览脚本引导底座（跨角色、零硬编码）。

提供：
- 工作区与公共库路径自动注入（dev/shared/lib, tools, tools/_sourceio）
- Blender CLI 自动探测（BLENDER_EXE -> PATH -> 常见 Steam/Blender Foundation 目录）
- 角色槽位解析（zoey/bill/francis/louis/rochelle/nick/coach/ellis -> 3P/1P 相对路径）
- 输入自适应：支持直接传入解包目录（如 game_remake/）或成品 .vpk（自动提取到临时目录）
- Host Python 调起 Blender CLI + PIL 拼图统一辅助函数
"""
from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

EXAMPLES_DIR = Path(__file__).resolve().parent
_ws_env = os.environ.get("L4D2_WORKSPACE_ROOT", "").strip()
WORKSPACE_ROOT = Path(_ws_env) if _ws_env else EXAMPLES_DIR.parents[3]
DEV_SHARED_LIB = WORKSPACE_ROOT / "dev" / "shared" / "lib"
TOOLS_DIR = WORKSPACE_ROOT / "tools"
SOURCEIO_PARENT = TOOLS_DIR / "_sourceio"


def ensure_sys_paths() -> None:
    for p in (DEV_SHARED_LIB, TOOLS_DIR, SOURCEIO_PARENT):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


ensure_sys_paths()

from config_8in1 import SURVIVORS, read_vpk_index, read_vpk_payload  # noqa: E402

SURVIVOR_BY_KEY = {s.key: s for s in SURVIVORS}


def detect_blender_exe(override: str | None = None) -> Path:
    if override:
        p = Path(override)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Blender executable not found: {p}")
    env_val = os.environ.get("BLENDER_EXE", "").strip() or os.environ.get("AGY_BLENDER_EXE", "").strip()
    if env_val:
        p = Path(env_val)
        if p.is_file():
            return p
    found = shutil.which("blender")
    if found:
        return Path(found)
    candidates = [
        Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"),
        Path(r"D:\SteamLibrary\steamapps\common\Blender\blender.exe"),
        Path(r"E:\SteamLibrary\steamapps\common\Blender\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Blender not found. Set BLENDER_EXE environment variable or pass --blender.")


def resolve_role_paths(role: str) -> tuple[str, str]:
    """返回 (3P mdl 相对路径, 1P arms mdl 相对路径)，均以 models/ 开头。"""
    key = role.strip().lower()
    if key not in SURVIVOR_BY_KEY:
        raise ValueError(f"Unknown role '{role}'. Expected one of: {', '.join(SURVIVOR_BY_KEY)}")
    spec = SURVIVOR_BY_KEY[key]
    return f"models/{spec.mdl_rel}", f"models/{spec.arms_mdl_rel}"


@contextmanager
def open_model_root(input_path: Path) -> Iterator[Path]:
    """接收解包目录或 .vpk 文件，产出包含 models/ 与 materials/ 的根目录。"""
    inp = input_path.resolve()
    if inp.is_dir():
        yield inp
        return
    if inp.is_file() and inp.suffix.lower() == ".vpk":
        with tempfile.TemporaryDirectory(prefix="l4d2_preview_") as td:
            root = Path(td)
            raw_v, idx_v = read_vpk_index(inp)
            for rel, ent in idx_v.items():
                if rel.startswith(("models/", "materials/")):
                    dst = root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(read_vpk_payload(inp, raw_v, ent))
            try:
                yield root
            finally:
                gc.collect()
        return
    raise FileNotFoundError(f"Input must be an existing directory or .vpk file: {inp}")


def eval_pose_dict(rig_sim, anim_lib, anim_name: str, frame: int = 0, use_ik: bool = True):
    """按 L4D2 实机 1:1 管线（a_proportions + Studio_SolveIK + VRD NO_ALIGN）求值局部姿态。"""
    from mathutils import Quaternion, Vector

    target_anim = anim_name
    if target_anim not in anim_lib.descs:
        low_map = {k.lower(): k for k in anim_lib.descs}
        if target_anim.lower() in low_map:
            target_anim = low_map[target_anim.lower()]
    res = rig_sim.eval_pose_full(anim_lib, target_anim, frame=frame, use_ik=use_ik, strict_no_align=True)
    pose = {}
    for i, b in enumerate(rig_sim.bones):
        p = res["local_p"][i]
        q = res["local_q"][i]
        pose[b.name] = (
            Vector((float(p[0]), float(p[1]), float(p[2]))),
            Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
        )
    return pose, res


def launch_blender_script(
    script_path: Path,
    script_args: Sequence[str],
    blender_exe: Path | None = None,
) -> None:
    exe = blender_exe or detect_blender_exe()
    cmd = [
        str(exe),
        "-b",
        "--factory-startup",
        "-noaudio",
        "--python-exit-code",
        "1",
        "-P",
        str(script_path),
        "--",
        *script_args,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-2500:])
        raise RuntimeError(f"Blender preview failed (rc={res.returncode}): {script_path.name}")
    for ln in res.stdout.splitlines():
        if ln.startswith("[Preview"):
            print(ln)
