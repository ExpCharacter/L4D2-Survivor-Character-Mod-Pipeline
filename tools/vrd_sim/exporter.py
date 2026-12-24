# -*- coding: utf-8 -*-
"""
L4D2 VRD & Jigglebone 实时飘动模拟器 — .vrd / jigglebone.qci 双向解析、审计与导出模块
======================================================================================
严格对齐 Valve Source 1 / NekoMDL 编译规范：
  - .vrd 导出时模拟 nekomdl AngleMatrix -> MatrixQuaternion (含符号) 进行同半球铁门禁审计
  - 支持仅导出修改块或精准合并回原项目 .vrd（完整保留前臂/脚部 IK 等未修改 helper 块）
  - 支持导出完整规范 jigglebone.qci
  - 支持直接导入任意 .vrd 或 jigglebone.qci 文本实时预览
  - 写回工作区文件前强制创建时间戳 .bak 备份，并限定写入范围在工作区 dev/ 目录内
"""
from __future__ import annotations

import datetime
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import foot_ik_kit as kit  # noqa: E402


def _strip_vb(name: str) -> str:
    return name[len("ValveBiped."):] if name.startswith("ValveBiped.") else name


def _simulate_nekomdl_quat(eo_deg: tuple[float, float, float]) -> np.ndarray:
    """精确模拟 nekomdl AngleMatrix(eo_deg) -> MatrixQuaternion(R)（包含四元数 w 符号！）。"""
    R = kit.euler_xyz_rad_to_mat3(
        math.radians(eo_deg[0]),
        math.radians(eo_deg[1]),
        math.radians(eo_deg[2]),
    )
    return kit.mat_to_quat(R)


def _format_vrd_helper_block(rule: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    bone_name = rule["boneName"]
    parent_name = rule.get("parentName") or "ValveBiped.Bip01_Pelvis"
    ctrl_name = rule.get("ctrlName") or "ValveBiped.Bip01_L_Thigh"
    triggers = rule.get("triggers", [])

    lines = [
        f"<helper> {_strip_vb(bone_name)} {_strip_vb(parent_name)} {_strip_vb(parent_name)} {_strip_vb(ctrl_name)}",
        "<basepos> 0 0 0",
    ]

    compiled_qos: list[np.ndarray] = []
    for t in triggers:
        tol = float(t.get("tolDeg", 90.0))
        if "qt" in t and len(t["qt"]) == 4:
            qt = np.array(t["qt"], dtype=np.float64)
            qt /= max(1e-12, float(np.linalg.norm(qt)))
            et = kit.quat_wxyz_to_euler_xyz_deg(qt)
        else:
            et_arr = t.get("etDeg", [0.0, 0.0, 0.0])
            et = (float(et_arr[0]), float(et_arr[1]), float(et_arr[2]))

        if "qo" in t and len(t["qo"]) == 4:
            qo = np.array(t["qo"], dtype=np.float64)
            qo /= max(1e-12, float(np.linalg.norm(qo)))
            eo = kit.quat_wxyz_to_euler_xyz_deg(qo)
        else:
            eo_arr = t.get("eoDeg", [0.0, 0.0, 0.0])
            eo = (float(eo_arr[0]), float(eo_arr[1]), float(eo_arr[2]))

        pos = t.get("pos", rule.get("restLocalPos", [0.0, 0.0, 0.0]))
        compiled_qos.append(_simulate_nekomdl_quat(eo))
        lines.append(
            f"<trigger> {tol:.4f} "
            f"{et[0]:.4f} {et[1]:.4f} {et[2]:.4f} "
            f"{eo[0]:.4f} {eo[1]:.4f} {eo[2]:.4f} "
            f"{float(pos[0]):.6f} {float(pos[1]):.6f} {float(pos[2]):.6f}"
        )

    w_signs = sorted({1 if q[0] >= 0.0 else -1 for q in compiled_qos}) if compiled_qos else [1]
    min_dot = 1.0
    for i in range(len(compiled_qos)):
        for j in range(i + 1, len(compiled_qos)):
            d = float(np.dot(compiled_qos[i], compiled_qos[j]))
            if d < min_dot:
                min_dot = d

    warnings = []
    if len(triggers) > 32:
        warnings.append(f"触发器数量 {len(triggers)} 超过 NekoMDL 32 上限！")
    if len(w_signs) != 1:
        warnings.append(f"反半球翻号风险！nekomdl 编译后 w_signs={w_signs}（NO_ALIGN 下会爆裂，建议归零根骨静姿旋转）")
    elif min_dot < 0.35:
        warnings.append(f"触发器夹角过大 (min_pair_dot={min_dot:.4f} < 0.35)，可能接近反半球边界")

    audit = {
        "boneName": bone_name,
        "triggerCount": len(triggers),
        "wSigns": w_signs,
        "minPairDot": round(min_dot, 4),
        "ok": len(warnings) == 0,
        "warnings": warnings,
    }
    return "\n".join(lines) + "\n", audit


def _replace_helper_block_in_text(orig_text: str, helper_name: str, new_block: str) -> str:
    """在原 .vrd 文本中精准替换对应 <helper> 块（兼容带或不带 ValveBiped. 前缀）；不存在则追加。"""
    stripped_target = _strip_vb(helper_name)
    lines = orig_text.replace("\r\n", "\n").splitlines()
    out: list[str] = []
    i = 0
    replaced = False
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("<helper>"):
            parts = s.split()
            hname = parts[1] if len(parts) >= 2 else ""
            if hname == helper_name or _strip_vb(hname) == stripped_target:
                out.extend(new_block.rstrip("\n").splitlines())
                replaced = True
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("<helper>"):
                    i += 1
                continue
        out.append(lines[i])
        i += 1
    if not replaced:
        if out and out[-1].strip() != "":
            out.append("")
        out.extend(new_block.rstrip("\n").splitlines())
    return "\n".join(out).rstrip("\n") + "\n"


def export_vrd_document(
    vrd_rules: list[dict[str, Any]],
    only_categories: set[str] | None = None,
    original_vrd_path: str = "",
    merge_into_original: bool = True,
) -> dict[str, Any]:
    """生成完整 .vrd 文本与每根骨的 nekomdl 同半球编译审计报表。"""
    audits = []
    blocks: list[tuple[str, str]] = []
    for r in vrd_rules:
        if only_categories and r.get("category") not in only_categories:
            continue
        blk, aud = _format_vrd_helper_block(r)
        blocks.append((r["boneName"], blk))
        audits.append(aud)

    orig_p = Path(original_vrd_path) if original_vrd_path else None
    if merge_into_original and orig_p and orig_p.exists():
        text = orig_p.read_text(encoding="utf-8", errors="replace")
        for bname, blk in blocks:
            text = _replace_helper_block_in_text(text, bname, blk)
        merged = True
    else:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        header = f"// Exported by L4D2 VRD & Jigglebone Simulator at {ts}\n\n"
        text = header + "\n".join(blk for _, blk in blocks)
        merged = False

    n_warn = sum(1 for a in audits if not a["ok"])
    return {
        "text": text,
        "mergedWithOriginal": merged,
        "originalPath": original_vrd_path if merged else "",
        "helperCount": len(blocks),
        "warningCount": n_warn,
        "audits": audits,
    }


def parse_vrd_text_to_rules(vrd_text: str, bone_name_to_idx: dict[str, int]) -> list[dict[str, Any]]:
    """解析任意 .vrd 文本（兼容带或不带 ValveBiped. 前缀）为前端可直接注入的 VRD 规则列表。"""
    short_to_full = {_strip_vb(k): k for k in bone_name_to_idx.keys()}
    short_to_full_low = {k.lower(): v for k, v in short_to_full.items()}
    full_low = {k.lower(): k for k in bone_name_to_idx.keys()}

    def _resolve_bone(tok: str) -> tuple[int, str]:
        if tok in bone_name_to_idx:
            return bone_name_to_idx[tok], tok
        if tok in short_to_full:
            fn = short_to_full[tok]
            return bone_name_to_idx[fn], fn
        tl = tok.lower()
        if tl in full_low:
            fn = full_low[tl]
            return bone_name_to_idx[fn], fn
        if tl in short_to_full_low:
            fn = short_to_full_low[tl]
            return bone_name_to_idx[fn], fn
        return -1, tok

    parsed: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    basepos = np.zeros(3, dtype=np.float64)

    for raw_ln in vrd_text.replace("\r\n", "\n").splitlines():
        ln = raw_ln.split("//", 1)[0].strip()
        if not ln:
            continue
        parts = ln.split()
        tag = parts[0].lower()
        if tag == "<helper>" and len(parts) >= 5:
            if cur is not None:
                parsed.append(cur)
            bi, bname = _resolve_bone(parts[1])
            pi, pname = _resolve_bone(parts[2])
            ci, cname = _resolve_bone(parts[4])
            basepos = np.zeros(3, dtype=np.float64)
            cur = {
                "boneIndex": bi,
                "boneName": bname,
                "parentIndex": pi,
                "parentName": pname,
                "ctrlIndex": ci,
                "ctrlName": cname,
                "triggers": [],
            }
        elif tag == "<basepos>" and len(parts) >= 4 and cur is not None:
            basepos = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif tag == "<trigger>" and len(parts) >= 11 and cur is not None:
            tol = float(parts[1])
            et = (float(parts[2]), float(parts[3]), float(parts[4]))
            eo = (float(parts[5]), float(parts[6]), float(parts[7]))
            dp = np.array([float(parts[8]), float(parts[9]), float(parts[10])], dtype=np.float64)
            pos = basepos + dp
            qt = _simulate_nekomdl_quat(et)
            qo = _simulate_nekomdl_quat(eo)
            cur["triggers"].append({
                "tolDeg": round(tol, 4),
                "qt": [float(x) for x in qt],
                "qo": [float(x) for x in qo],
                "pos": [float(x) for x in pos],
                "etDeg": [round(x, 4) for x in et],
                "eoDeg": [round(x, 4) for x in eo],
            })
    if cur is not None:
        parsed.append(cur)
    return [p for p in parsed if p["boneIndex"] >= 0 and p["ctrlIndex"] >= 0]


# ---------------------------------------------------------------------------
# Jigglebone QCI 导出与双向解析
# ---------------------------------------------------------------------------
JIGGLE_IS_FLEXIBLE = 0x01
JIGGLE_IS_RIGID = 0x02
JIGGLE_HAS_YAW_CONSTRAINT = 0x04
JIGGLE_HAS_PITCH_CONSTRAINT = 0x08
JIGGLE_HAS_ANGLE_CONSTRAINT = 0x10
JIGGLE_HAS_LENGTH_CONSTRAINT = 0x20
JIGGLE_HAS_BASE_SPRING = 0x40
JIGGLE_IS_BOING = 0x80


def export_jiggle_qci_document(jiggle_rules: list[dict[str, Any]]) -> dict[str, Any]:
    """将当前所有 Jigglebone 规则导出为标准 Source 1 / NekoMDL jigglebone.qci 文本。"""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"// Exported by L4D2 VRD & Jigglebone Simulator at {ts}",
        f"// Total JiggleBones: {len(jiggle_rules)}",
        "",
    ]

    for r in jiggle_rules:
        bname = r["boneName"]
        p = r["params"]
        flags = int(p.get("flags", JIGGLE_IS_FLEXIBLE | JIGGLE_HAS_ANGLE_CONSTRAINT | JIGGLE_HAS_LENGTH_CONSTRAINT))
        lines.append(f'$jigglebone "{bname}"')
        lines.append("{")

        if flags & JIGGLE_IS_FLEXIBLE:
            lines.append("\tis_flexible")
            lines.append("\t{")
            lines.append(f"\t\tlength {float(p.get('length', 14.0)):.2f}")
            lines.append(f"\t\ttip_mass {float(p.get('tipMass', 10.0)):.2f}")
            lines.append(f"\t\tpitch_stiffness {float(p.get('pitchStiffness', 50.0)):.2f}")
            lines.append(f"\t\tpitch_damping {float(p.get('pitchDamping', 7.0)):.2f}")
            lines.append(f"\t\tyaw_stiffness {float(p.get('yawStiffness', 50.0)):.2f}")
            lines.append(f"\t\tyaw_damping {float(p.get('yawDamping', 7.0)):.2f}")
            lines.append(f"\t\talong_stiffness {float(p.get('alongStiffness', 100.0)):.2f}")
            lines.append(f"\t\talong_damping {float(p.get('alongDamping', 0.0)):.2f}")
            if not (flags & JIGGLE_HAS_LENGTH_CONSTRAINT):
                lines.append("\t\tallow_length_flex")
            if flags & JIGGLE_HAS_ANGLE_CONSTRAINT:
                ang_deg = float(p.get("angleLimitDeg", math.degrees(float(p.get("angleLimit", 0.3)))))
                lines.append(f"\t\tangle_constraint {ang_deg:.2f}")
            if flags & JIGGLE_HAS_PITCH_CONSTRAINT:
                min_p = float(p.get("minPitchDeg", math.degrees(float(p.get("minPitch", 0.0)))))
                max_p = float(p.get("maxPitchDeg", math.degrees(float(p.get("maxPitch", 0.0)))))
                lines.append(f"\t\tpitch_constraint {min_p:.2f} {max_p:.2f}")
                if abs(float(p.get("pitchFriction", 0.0))) > 1e-4:
                    lines.append(f"\t\tpitch_friction {float(p['pitchFriction']):.2f}")
                if abs(float(p.get("pitchBounce", 0.0))) > 1e-4:
                    lines.append(f"\t\tpitch_bounce {float(p['pitchBounce']):.2f}")
            if flags & JIGGLE_HAS_YAW_CONSTRAINT:
                min_y = float(p.get("minYawDeg", math.degrees(float(p.get("minYaw", 0.0)))))
                max_y = float(p.get("maxYawDeg", math.degrees(float(p.get("maxYaw", 0.0)))))
                lines.append(f"\t\tyaw_constraint {min_y:.2f} {max_y:.2f}")
                if abs(float(p.get("yawFriction", 0.0))) > 1e-4:
                    lines.append(f"\t\tyaw_friction {float(p['yawFriction']):.2f}")
                if abs(float(p.get("yawBounce", 0.0))) > 1e-4:
                    lines.append(f"\t\tyaw_bounce {float(p['yawBounce']):.2f}")
            lines.append("\t}")
        elif flags & JIGGLE_IS_RIGID:
            lines.append("\tis_rigid")
            lines.append("\t{")
            lines.append(f"\t\tlength {float(p.get('length', 14.0)):.2f}")
            lines.append(f"\t\ttip_mass {float(p.get('tipMass', 10.0)):.2f}")
            if flags & JIGGLE_HAS_ANGLE_CONSTRAINT:
                ang_deg = float(p.get("angleLimitDeg", math.degrees(float(p.get("angleLimit", 0.3)))))
                lines.append(f"\t\tangle_constraint {ang_deg:.2f}")
            lines.append("\t}")

        if flags & JIGGLE_HAS_BASE_SPRING:
            lines.append("\thas_base_spring")
            lines.append("\t{")
            lines.append(f"\t\tbase_mass {float(p.get('baseMass', 0.0)):.2f}")
            lines.append(f"\t\tstiffness {float(p.get('baseStiffness', 100.0)):.2f}")
            lines.append(f"\t\tdamping {float(p.get('baseDamping', 0.0)):.2f}")
            lines.append(f"\t\tleft_constraint {float(p.get('baseMinLeft', 0.0)):.2f} {float(p.get('baseMaxLeft', 0.0)):.2f}")
            lines.append(f"\t\tup_constraint {float(p.get('baseMinUp', 0.0)):.2f} {float(p.get('baseMaxUp', 0.0)):.2f}")
            lines.append(f"\t\tforward_constraint {float(p.get('baseMinForward', 0.0)):.2f} {float(p.get('baseMaxForward', 0.0)):.2f}")
            lines.append("\t}")

        lines.append("}")

    return {"text": "\n".join(lines) + "\n", "boneCount": len(jiggle_rules)}


def parse_jiggle_qci_text(qci_text: str) -> dict[str, dict[str, Any]]:
    """解析标准 jigglebone.qci 文本，返回 {boneName: partial_params_dict} 供实时热导入。"""
    # 去注释
    clean_lines = [ln.split("//", 1)[0] for ln in qci_text.replace("\r\n", "\n").splitlines()]
    text = "\n".join(clean_lines)
    # 词法切分（保留引号字符串和大括号）
    tokens = re.findall(r'"[^"]*"|\{|\}|[^\s\{\}]+', text)
    out: dict[str, dict[str, Any]] = {}
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i].lower() == "$jigglebone" and i + 2 < n:
            bname = tokens[i + 1].strip('"')
            i += 2
            if i < n and tokens[i] == "{":
                i += 1
                depth = 1
                flags = 0
                params: dict[str, Any] = {
                    "length": 14.0, "tipMass": 0.0,
                    "yawStiffness": 100.0, "yawDamping": 0.0,
                    "pitchStiffness": 100.0, "pitchDamping": 0.0,
                    "alongStiffness": 100.0, "alongDamping": 0.0,
                    "angleLimitDeg": 0.0, "angleLimit": 0.0,
                    "minYawDeg": 0.0, "maxYawDeg": 0.0, "minYaw": 0.0, "maxYaw": 0.0,
                    "minPitchDeg": 0.0, "maxPitchDeg": 0.0, "minPitch": 0.0, "maxPitch": 0.0,
                }
                sub = ""
                has_allow_len = False
                while i < n and depth > 0:
                    tk = tokens[i]
                    if tk == "{":
                        depth += 1
                        i += 1
                    elif tk == "}":
                        depth -= 1
                        if depth == 1:
                            sub = ""
                        i += 1
                    else:
                        tkl = tk.lower()
                        if tkl == "is_flexible":
                            flags |= JIGGLE_IS_FLEXIBLE
                            sub = "flex"
                            i += 1
                        elif tkl == "is_rigid":
                            flags |= JIGGLE_IS_RIGID | JIGGLE_HAS_LENGTH_CONSTRAINT
                            sub = "rigid"
                            i += 1
                        elif tkl == "has_base_spring":
                            flags |= JIGGLE_HAS_BASE_SPRING
                            sub = "base"
                            i += 1
                        elif tkl == "allow_length_flex":
                            has_allow_len = True
                            i += 1
                        elif tkl == "length" and i + 1 < n:
                            params["length"] = float(tokens[i + 1]); i += 2
                        elif tkl == "tip_mass" and i + 1 < n:
                            params["tipMass"] = float(tokens[i + 1]); i += 2
                        elif tkl == "yaw_stiffness" and i + 1 < n:
                            params["yawStiffness"] = float(tokens[i + 1]); i += 2
                        elif tkl == "yaw_damping" and i + 1 < n:
                            params["yawDamping"] = float(tokens[i + 1]); i += 2
                        elif tkl == "pitch_stiffness" and i + 1 < n:
                            params["pitchStiffness"] = float(tokens[i + 1]); i += 2
                        elif tkl == "pitch_damping" and i + 1 < n:
                            params["pitchDamping"] = float(tokens[i + 1]); i += 2
                        elif tkl == "along_stiffness" and i + 1 < n:
                            params["alongStiffness"] = float(tokens[i + 1]); i += 2
                        elif tkl == "along_damping" and i + 1 < n:
                            params["alongDamping"] = float(tokens[i + 1]); i += 2
                        elif tkl == "angle_constraint" and i + 1 < n:
                            flags |= JIGGLE_HAS_ANGLE_CONSTRAINT
                            deg = float(tokens[i + 1])
                            params["angleLimitDeg"] = deg
                            params["angleLimit"] = math.radians(deg)
                            i += 2
                        elif tkl == "yaw_constraint" and i + 2 < n:
                            flags |= JIGGLE_HAS_YAW_CONSTRAINT
                            mn, mx = float(tokens[i + 1]), float(tokens[i + 2])
                            params["minYawDeg"], params["maxYawDeg"] = mn, mx
                            params["minYaw"], params["maxYaw"] = math.radians(mn), math.radians(mx)
                            i += 3
                        elif tkl == "pitch_constraint" and i + 2 < n:
                            flags |= JIGGLE_HAS_PITCH_CONSTRAINT
                            mn, mx = float(tokens[i + 1]), float(tokens[i + 2])
                            params["minPitchDeg"], params["maxPitchDeg"] = mn, mx
                            params["minPitch"], params["maxPitch"] = math.radians(mn), math.radians(mx)
                            i += 3
                        else:
                            i += 1
                if (flags & JIGGLE_IS_FLEXIBLE) and not has_allow_len:
                    flags |= JIGGLE_HAS_LENGTH_CONSTRAINT
                params["flags"] = flags
                out[bname] = params
        else:
            i += 1
    return out


def safe_save_workspace_file(target_path_str: str, content: str) -> dict[str, Any]:
    """
    安全写回工作区源文件：
      1. 严格限制仅允许写入工作区 dev/ 目录下的 .vrd 或 .qci 文件；
      2. 覆盖前强制自动备份原文件为 <原名>.bak_YYYYMMDD_HHMMSS。
    """
    target = Path(target_path_str).resolve()
    allowed_root = (WORKSPACE / "dev").resolve()
    if allowed_root not in target.parents:
        raise PermissionError(f"仅允许写回工作区 dev/ 目录内的源文件，拒绝路径：{target}")
    if target.suffix.lower() not in (".vrd", ".qci"):
        raise PermissionError(f"仅允许写回 .vrd 或 .qci 文件，拒绝扩展名：{target.suffix}")

    backup_path = ""
    if target.exists():
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = target.with_name(f"{target.name}.bak_{ts}")
        shutil.copy2(target, bak)
        backup_path = str(bak)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content.replace("\r\n", "\n").encode("utf-8"))
    return {"savedPath": str(target), "backupPath": backup_path, "bytes": len(content.encode("utf-8"))}
