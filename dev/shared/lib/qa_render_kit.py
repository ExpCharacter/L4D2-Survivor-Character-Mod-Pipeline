# -*- coding: utf-8 -*-
"""
L4D2 Blender 5.x 编译态模型渲染、动作解码与宿主机宫格拼图公共库
====================================================================================
路径：dev/shared/lib/qa_render_kit.py
定位：只读通用公共底座（完全自包含，零私有角色工程依赖；同时支持宿主机纯 Python
      调用 `stitch_grid` / `decode_vtf_raw` / `parse_vmt_kv` 与 Blender 内渲染）。
"""
from __future__ import annotations

import io
import math
import re
import struct
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = LIB_DIR.parents[2]
TOOLS_DIR = WORKSPACE_ROOT / "tools"
SOURCEIO_PARENT = TOOLS_DIR / "_sourceio"
for _p in (LIB_DIR, TOOLS_DIR, SOURCEIO_PARENT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ---------------------------------------------------------------------------
# 一、宿主机与 Blender 通用原语（无 bpy 硬依赖）
# ---------------------------------------------------------------------------
def decode_vtf_raw(raw: bytes, frame_idx: int | None = None) -> tuple[np.ndarray, int, int]:
    """直接解码无损 VTF 7.1~7.5 RGBA8888 / RGB888（支持多帧指定帧号），否则回退 SourceIO load_texture。"""
    sig, vmaj, vmin, _hdr_sz, w, h, _flags, num_frames = struct.unpack_from("<4sIIIHHIH", raw, 0)
    if sig == b"VTF\0" and vmaj == 7 and vmin in (1, 2, 3, 4, 5):
        _bump, img_fmt, _mip_cnt = struct.unpack_from("<fIB", raw, 48)
        nframes = max(1, int(num_frames))
        fi = 0 if frame_idx is None else max(0, min(nframes - 1, int(frame_idx)))
        if img_fmt == 0:
            frame_bytes = w * h * 4
            mip0_start = len(raw) - frame_bytes * nframes
            f_start = mip0_start + fi * frame_bytes
            arr = np.frombuffer(raw[f_start : f_start + frame_bytes], dtype=np.uint8).reshape(h, w, 4)
            return np.flipud(arr).copy(), w, h
        if img_fmt == 2:
            frame_bytes = w * h * 3
            mip0_start = len(raw) - frame_bytes * nframes
            f_start = mip0_start + fi * frame_bytes
            rgb = np.frombuffer(raw[f_start : f_start + frame_bytes], dtype=np.uint8).reshape(h, w, 3)
            rgba = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)
            return np.flipud(rgba).copy(), w, h
    from SourceIO.library.source1.vtf import load_texture

    rgba, w, h = load_texture(io.BytesIO(raw))
    return rgba, w, h


def parse_vmt_kv(text: str) -> dict[str, str]:
    kv = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("//") or s in ("{", "}"):
            continue
        if "_shader" not in kv and not s.startswith("$"):
            kv["_shader"] = s.strip('"').lower()
            continue
        m = re.findall(r'"([^"]*)"', s)
        if len(m) >= 2:
            kv[m[0].lower()] = m[1]
        elif s.startswith("$"):
            parts = s.split(None, 1)
            if len(parts) == 2:
                kv[parts[0].lower()] = parts[1].strip('"')
    return kv


def resolve_vmt(
    mat_name: str,
    cdmaterials: Sequence[str],
    search_roots: Sequence[Path],
    vpk_loader=None,
) -> tuple[Path | None, dict[str, str]]:
    """按 $cdmaterials 顺序与挂载层解析 VMT，可选回退到官方 VPK。"""
    mat_clean = mat_name.strip("/\\").replace("\\", "/")
    candidates = []
    for cd in cdmaterials:
        cd_clean = cd.strip("/\\").replace("\\", "/")
        if cd_clean:
            candidates.append(f"materials/{cd_clean}/{mat_clean}.vmt")
        else:
            candidates.append(f"materials/{mat_clean}.vmt")
    for rel_vmt in candidates:
        for root in search_roots:
            cand = root / rel_vmt
            if cand.exists():
                return cand, parse_vmt_kv(cand.read_text(encoding="utf-8", errors="ignore"))
    if vpk_loader is not None:
        for rel_vmt in candidates:
            try:
                _, raw = vpk_loader.read(rel_vmt)
                return None, parse_vmt_kv(raw.decode("utf-8", errors="ignore"))
            except Exception:
                continue
    return None, {}


def stitch_grid(
    panels: Sequence[tuple[Path, str]],
    out_path: Path,
    cols: int = 3,
    cell_size: tuple[int, int] = (540, 540),
    bar_h: int = 34,
) -> Path:
    """将多张渲染 PNG 拼合为带标题栏的高清验收宫格图（宿主机 PIL 运行）。"""
    from PIL import Image, ImageDraw, ImageFont

    rows = math.ceil(len(panels) / cols)
    cw, ch = cell_size
    canvas = Image.new("RGB", (cols * cw, rows * (ch + bar_h)), (22, 24, 30))
    dr = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
    except Exception:
        font = ImageFont.load_default()

    for idx, (img_p, label) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0 = c * cw
        y0 = r * (ch + bar_h)
        dr.rectangle([x0, y0, x0 + cw - 1, y0 + bar_h - 1], fill=(32, 36, 46))
        dr.text((x0 + 10, y0 + 6), label, fill=(235, 240, 250), font=font)
        if img_p.is_file():
            im = Image.open(img_p).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0 + bar_h))
        dr.rectangle([x0, y0, x0 + cw - 1, y0 + ch + bar_h - 1], outline=(55, 62, 78), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


# ---------------------------------------------------------------------------
# 二、Blender 内渲染原语（惰性导入 bpy / mathutils）
# ---------------------------------------------------------------------------
def smd_euler_to_quat(rx: float, ry: float, rz: float):
    from mathutils import Euler

    return Euler((rx, ry, rz), "XYZ").to_quaternion().normalized()


def decode_q48s(chunk: bytes):
    from mathutils import Quaternion

    a, b, c = struct.unpack("<3H", chunk)
    scale = 16384.0 * math.sqrt(2.0)
    va = ((a & 0x7FFF) - 16384) / scale
    vb = ((b & 0x7FFF) - 16384) / scale
    vc = ((c & 0x7FFF) - 16384) / scale
    raw_idx = ((a >> 15) << 1) | (b >> 15)
    offset = (raw_idx + 3) % 4
    mv = math.sqrt(max(0.0, 1.0 - (va * va + vb * vb + vc * vc)))
    if c >> 15:
        mv = -mv
    q = [0.0, 0.0, 0.0, 0.0]
    q[offset] = mv
    q[(offset + 1) % 4] = va
    q[(offset + 2) % 4] = vb
    q[(offset + 3) % 4] = vc
    return Quaternion((q[3], q[0], q[1], q[2])).normalized()


class AnimDecoder:
    """解码 L4D2 角色动画库的序列与动作帧（含 block_id==0）。"""

    def __init__(self, mdl, raw_mdl: bytes, raw_ani: bytes = b""):
        self.mdl = mdl
        self.raw = raw_mdl
        self.ani = raw_ani
        h = mdl.header
        self.blks = [struct.unpack_from("<2i", self.raw, h.anim_block_offset + i * 8) for i in range(h.anim_block_count)]
        self.descs = {a.name: a for a in mdl.anim_descs}
        self.seqs = {s.label: s for s in mdl.sequences}

    def eval_local(self, anim_name: str, frame: int = 0, undo_root_z90: bool = True):
        from mathutils import Quaternion, Vector

        ad = self.descs[anim_name]
        f = max(0, min(frame, max(0, ad.frame_count - 1)))
        sec = ad.find_section(f)
        lf = f - sec.first_frame
        if sec.block_id == 0:
            buf = self.raw
            off = self.blks[0][0] + sec.anim_offset
        else:
            buf = self.ani
            off = self.blks[sec.block_id][0] + sec.anim_offset

        c, o, st = struct.unpack_from("<3i", buf, off)
        bfl = list(buf[off + 24 : off + 24 + len(self.mdl.bones)])
        cp, fp = off + c, off + o + lf * st
        out = {}
        root_undo = Quaternion((0, 0, 1), -math.pi / 2) if undo_root_z90 else Quaternion((1, 0, 0, 0))
        for i, bone in enumerate(self.mdl.bones):
            fl = bfl[i]
            q = smd_euler_to_quat(*bone.rotation)
            pos = Vector(bone.position)
            if fl & 0x02:
                a, b, cc = struct.unpack_from("<3H", buf, cp); cp += 6
                qx, qy, qz = (a - 32768) / 32768, (b - 32768) / 32768, ((cc & 0x7FFF) - 16384) / 16384
                qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz)) * (-1 if cc >> 15 else 1)
                q = Quaternion((qw, qx, qy, qz)).normalized()
            if fl & 0x40:
                q = decode_q48s(buf[cp : cp + 6]); cp += 6
            if fl & 0x01:
                pos = Vector(struct.unpack_from("<3e", buf, cp)); cp += 6
            if fl & 0x20:
                pos = Vector(struct.unpack_from("<3f", buf, cp)); cp += 12
            if fl & 0x08:
                a, b, cc = struct.unpack_from("<3H", buf, fp); fp += 6
                qx, qy, qz = (a - 32768) / 32768, (b - 32768) / 32768, ((cc & 0x7FFF) - 16384) / 16384
                qw = math.sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz)) * (-1 if cc >> 15 else 1)
                q = Quaternion((qw, qx, qy, qz)).normalized()
            if fl & 0x80:
                q = decode_q48s(buf[fp : fp + 6]); fp += 6
            if fl & 0x04:
                pos = Vector(struct.unpack_from("<3e", buf, fp)); fp += 6
            if fl & 0x10:
                pos = Vector(struct.unpack_from("<3f", buf, fp)); fp += 12
            if bone.parent_bone_index < 0 and undo_root_z90:
                q = root_undo @ q
                pos = root_undo @ pos
            out[bone.name] = (pos, q, fl)
        return out


def decode_viewmodel_anim_world(mdl, raw_mdl: bytes, anim_name: str = "a_idle_1", frame: int = 0) -> dict:
    """解码非 FrameAnim 的 L4D2 Viewmodel 动画（含无 DELTA 标志的 ANIMROT/ANIMPOS 绑定姿态补偿）。"""
    from mathutils import Quaternion, Vector
    from SourceIO.library.source1.mdl.structs.animation import AnimationFlags, _decode_anim_track_rle
    from SourceIO.library.source1.mdl.structs.compressed_vectors import Quat48, Quat64
    from SourceIO.library.utils.byte_io_mdl import ByteIO

    ad = next((a for a in mdl.anim_descs if a.name == anim_name), None)
    if ad is None:
        ad = next((a for a in mdl.anim_descs if "idle" in a.name.lower()), mdl.anim_descs[0])
    f = max(0, min(frame, max(0, ad.frame_count - 1)))
    sec = ad.find_section(f)
    lf = f - sec.first_frame
    r = ByteIO(raw_mdl)

    local_mats = {}
    for bi, b in enumerate(mdl.bones):
        tr = sec.anim_data.tracks.get(bi)
        pos = Vector(b.position)
        q = smd_euler_to_quat(*b.rotation)
        if tr is not None:
            r.seek(tr.offset + 4)
            fl = tr.flags
            if fl & AnimationFlags.RAWROT:
                qx, qy, qz, qw = Quat48.read(r)
                q = Quaternion((qw, qx, qy, qz)).normalized()
            elif fl & AnimationFlags.RAWROT2:
                qx, qy, qz, qw = Quat64.read(r)
                q = Quaternion((qw, qx, qy, qz)).normalized()
            elif fl & AnimationFlags.ANIMROT:
                off = r.tell()
                rx = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.rotation_scale[0])
                ry = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.rotation_scale[1])
                rz = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.rotation_scale[2])
                if not (fl & AnimationFlags.DELTA):
                    rx += b.rotation[0]
                    ry += b.rotation[1]
                    rz += b.rotation[2]
                q = smd_euler_to_quat(rx, ry, rz)

            if fl & AnimationFlags.RAWPOS:
                pos = Vector(r.read_fmt("3e"))
            elif fl & AnimationFlags.ANIMPOS:
                off = r.tell()
                px = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.position_scale[0])
                py = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.position_scale[1])
                pz = _decode_anim_track_rle(r, off, r.read_uint16(), lf, b.position_scale[2])
                if not (fl & AnimationFlags.DELTA):
                    px += b.position[0]
                    py += b.position[1]
                    pz += b.position[2]
                pos = Vector((px, py, pz))

        m = q.to_matrix().to_4x4()
        m.translation = pos
        if b.parent_bone_index >= 0:
            m = local_mats[mdl.bones[b.parent_bone_index].name] @ m
        local_mats[b.name] = m
    return local_mats


def parse_vrd_file(vrd_path: Path) -> list[dict]:
    from mathutils import Vector

    def full_vb(nm: str) -> str:
        return f"ValveBiped.{nm}" if nm.startswith("Bip01") else nm

    helpers = []
    cur = None
    for raw_ln in vrd_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("//"):
            continue
        ps = ln.split()
        if ps[0] == "<helper>" and len(ps) >= 5:
            cur = {
                "bone": full_vb(ps[1]),
                "parent": full_vb(ps[2]),
                "ctrl_parent": full_vb(ps[3]),
                "ctrl": full_vb(ps[4]),
                "basepos": Vector((0, 0, 0)),
                "triggers": [],
            }
            helpers.append(cur)
        elif ps[0] == "<basepos>" and cur is not None and len(ps) >= 4:
            cur["basepos"] = Vector((float(ps[1]), float(ps[2]), float(ps[3])))
        elif ps[0] == "<trigger>" and cur is not None and len(ps) >= 8:
            ang_tol = math.radians(float(ps[1]))
            q_trig = smd_euler_to_quat(math.radians(float(ps[2])), math.radians(float(ps[3])), math.radians(float(ps[4])))
            q_help = smd_euler_to_quat(math.radians(float(ps[5])), math.radians(float(ps[6])), math.radians(float(ps[7])))
            cur["triggers"].append((ang_tol, q_trig, q_help))
    return helpers


def evaluate_vrd_helpers(helpers: list[dict], local_pose: dict):
    from mathutils import Quaternion, Vector

    for h in helpers:
        ctrl = h["ctrl"]
        if ctrl not in local_pose:
            continue
        _, q_c = local_pose[ctrl]
        q_acc = Quaternion((0.0, 0.0, 0.0, 0.0))
        w_sum = 0.0
        for tol, q_t, q_help in h["triggers"]:
            dot = min(1.0, max(-1.0, abs(q_c.dot(q_t))))
            ang = 2.0 * math.acos(dot)
            if tol > 1e-6 and ang < tol:
                w = (1.0 - ang / tol) ** 2
                qh = q_help if q_acc.w == 0.0 or q_acc.dot(q_help) >= 0.0 else -q_help
                q_acc.w += w * qh.w
                q_acc.x += w * qh.x
                q_acc.y += w * qh.y
                q_acc.z += w * qh.z
                w_sum += w
        if w_sum > 1e-6 and q_acc.magnitude > 1e-8:
            q_final = q_acc.normalized()
        else:
            q_final = h["triggers"][0][2] if h["triggers"] else local_pose.get(h["bone"], (Vector((0, 0, 0)), Quaternion()))[1]
        pos_b = h["basepos"] if h["basepos"].length > 1e-6 else local_pose[h["bone"]][0]
        local_pose[h["bone"]] = (pos_b, q_final)


def connect_dx_normal_map(nt, norm_img, bsdf_normal_input, strength: float = 0.75):
    """将 DirectX (-Y) 法线贴图翻转为 Blender OpenGL (+Y) 并接入 Principled BSDF Normal。"""
    n_tex = nt.nodes.new("ShaderNodeTexImage")
    n_tex.image = norm_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    inv_g = nt.nodes.new("ShaderNodeMath")
    inv_g.operation = "SUBTRACT"
    inv_g.inputs[0].default_value = 1.0
    comb = nt.nodes.new("ShaderNodeCombineColor")
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = strength

    nt.links.new(n_tex.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Red"], comb.inputs["Red"])
    nt.links.new(sep.outputs["Green"], inv_g.inputs[1])
    nt.links.new(inv_g.outputs["Value"], comb.inputs["Green"])
    nt.links.new(sep.outputs["Blue"], comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf_normal_input)


def load_vtf_to_bpy_image(
    vtf_rel: str,
    search_roots: Sequence[Path],
    cache: dict,
    vpk_loader=None,
    non_color: bool = False,
    frame_resolver: Callable[[str], int | None] | None = None,
):
    import bpy

    rel = vtf_rel.strip("/\\").replace("\\", "/")
    fi = frame_resolver(rel) if frame_resolver is not None else None
    ckey = f"{rel}__f{fi}__{'nc' if non_color else 'c'}"
    if ckey in cache:
        return cache[ckey]
    raw_bytes = None
    for root in search_roots:
        p = root / "materials" / f"{rel}.vtf"
        if p.exists():
            raw_bytes = p.read_bytes()
            break
    if raw_bytes is None and vpk_loader is not None:
        try:
            _, raw_bytes = vpk_loader.read(f"materials/{rel}.vtf")
        except Exception:
            raw_bytes = None
    if raw_bytes is None:
        return None

    rgba, w, h = decode_vtf_raw(raw_bytes, frame_idx=fi)
    arr = (rgba.astype(np.float32) / 255.0).ravel()
    img = bpy.data.images.new(
        name=f"vtf_{Path(rel).name}_{fi or 0}_{'nc' if non_color else 'c'}",
        width=w,
        height=h,
        alpha=True,
    )
    if non_color:
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    img.pixels.foreach_set(arr)
    img.pack()
    cache[ckey] = img
    return img


def make_blender_material(
    mat_name: str,
    vmt_kv: dict[str, str],
    search_roots: Sequence[Path],
    img_cache: dict,
    tag: str = "",
    vpk_loader=None,
    frame_resolver: Callable[[str], int | None] | None = None,
    normal_strength: float = 0.70,
):
    import bpy

    if vmt_kv.get("$no_draw", "0") == "1":
        bmat = bpy.data.materials.new(name=f"{tag}_{mat_name}_nodraw" if tag else f"{mat_name}_nodraw")
        return bmat, True

    bmat = bpy.data.materials.new(name=f"{tag}_{mat_name}" if tag else mat_name)
    bmat.use_nodes = True
    nt = bmat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    nocull = vmt_kv.get("$nocull", "0") == "1"
    bmat.use_backface_culling = not nocull

    bt_rel = vmt_kv.get("$basetexture", "")
    img = (
        load_vtf_to_bpy_image(bt_rel, search_roots, img_cache, vpk_loader=vpk_loader, frame_resolver=frame_resolver)
        if bt_rel
        else None
    )

    shader = vmt_kv.get("_shader", "vertexlitgeneric").lower()
    is_translucent = vmt_kv.get("$translucent", "0") == "1"
    is_alphatest = vmt_kv.get("$alphatest", "0") == "1"
    alpha_ref = float(vmt_kv.get("$alphatestreference", "0.5"))
    em_en = vmt_kv.get("$emissiveblendenabled", "0") == "1"
    em_str = float(vmt_kv.get("$emissiveblendstrength", "0.0"))
    si_en = vmt_kv.get("$selfillum", "0") == "1"
    si_mask_rel = vmt_kv.get("$selfillummask", "")
    si_tint_str = vmt_kv.get("$selfillumtint", "[1 1 1]")
    bump_rel = vmt_kv.get("$bumpmap", "")

    def _parse_vec3(s: str, default=(1.0, 1.0, 1.0)) -> tuple[float, float, float]:
        toks = s.strip().strip("[]{}").split()
        if len(toks) >= 3:
            try:
                return (float(toks[0]), float(toks[1]), float(toks[2]))
            except Exception:
                pass
        return default

    if shader == "unlitgeneric" and img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 0.88
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        if is_alphatest or is_translucent:
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            mx = nt.nodes.new("ShaderNodeMixShader")
            if is_alphatest:
                gt = nt.nodes.new("ShaderNodeMath")
                gt.operation = "GREATER_THAN"
                gt.inputs[1].default_value = alpha_ref
                nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
                nt.links.new(gt.outputs["Value"], mx.inputs["Fac"])
            else:
                nt.links.new(tex.outputs["Alpha"], mx.inputs["Fac"])
            nt.links.new(tr.outputs["BSDF"], mx.inputs[1])
            nt.links.new(em.outputs["Emission"], mx.inputs[2])
            nt.links.new(mx.outputs["Shader"], out.inputs["Surface"])
            bmat.surface_render_method = "BLENDED"
            return bmat, False
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return bmat, False

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.14
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex = None
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if bump_rel and not bump_rel.lower().endswith("flat_n"):
        n_img = load_vtf_to_bpy_image(
            bump_rel, search_roots, img_cache, vpk_loader=vpk_loader, non_color=True, frame_resolver=frame_resolver
        )
        if n_img is not None:
            connect_dx_normal_map(nt, n_img, bsdf.inputs["Normal"], strength=normal_strength)

    if si_en and si_mask_rel and tex is not None:
        m_img = load_vtf_to_bpy_image(
            si_mask_rel, search_roots, img_cache, vpk_loader=vpk_loader, non_color=True, frame_resolver=frame_resolver
        )
        if m_img is not None:
            m_tex = nt.nodes.new("ShaderNodeTexImage")
            m_tex.image = m_img
            tint_mul = nt.nodes.new("ShaderNodeVectorMath")
            tint_mul.operation = "MULTIPLY"
            tint_mul.inputs[1].default_value = _parse_vec3(si_tint_str)
            nt.links.new(tex.outputs["Color"], tint_mul.inputs[0])
            em_si = nt.nodes.new("ShaderNodeEmission")
            em_si.inputs["Strength"].default_value = 1.0
            nt.links.new(tint_mul.outputs["Vector"], em_si.inputs["Color"])
            mx_si = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(m_tex.outputs["Color"], mx_si.inputs["Fac"])
            nt.links.new(bsdf.outputs["BSDF"], mx_si.inputs[1])
            nt.links.new(em_si.outputs["Emission"], mx_si.inputs[2])
            nt.links.new(mx_si.outputs["Shader"], out.inputs["Surface"])
    elif em_en and em_str > 0.0 and tex is not None:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.25 if "eye_" in mat_name.lower() else min(0.15, em_str * 1.5)

    if tex is not None:
        if is_translucent:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            bmat.surface_render_method = "BLENDED"
        elif is_alphatest:
            gt = nt.nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = alpha_ref
            nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
            nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
            bmat.surface_render_method = "DITHERED"

    return bmat, False


class CompiledModel:
    """直接解析编译态 .mdl + .vvd + .dx90.vtx 并蒙皮实例化到 Blender 5.x 场景。"""

    def __init__(
        self,
        mdl_base_path: Path | None = None,
        raw_mdl: bytes | None = None,
        raw_vvd: bytes | None = None,
        raw_vtx: bytes | None = None,
        frame_resolver: Callable[[str], int | None] | None = None,
    ):
        from mathutils import Vector
        from SourceIO.library.source1.mdl.v49.mdl_file import MdlV49
        from SourceIO.library.source1.vtx.v7.vtx import Vtx
        from SourceIO.library.source1.vvd import Vvd
        from SourceIO.library.utils.byte_io_mdl import ByteIO

        self.frame_resolver = frame_resolver
        if mdl_base_path is not None:
            self.mdl_path = mdl_base_path.with_suffix(".mdl")
            self.vvd_path = mdl_base_path.with_suffix(".vvd")
            self.vtx_path = mdl_base_path.parent / f"{mdl_base_path.name}.dx90.vtx"
            self.raw_mdl = self.mdl_path.read_bytes()
            vvd_b = self.vvd_path.read_bytes()
            vtx_b = self.vtx_path.read_bytes()
        else:
            assert raw_mdl is not None and raw_vvd is not None and raw_vtx is not None
            self.raw_mdl = raw_mdl
            vvd_b = raw_vvd
            vtx_b = raw_vtx
        self.mdl = MdlV49(ByteIO(self.raw_mdl)); self.mdl.read()
        self.vvd = Vvd(ByteIO(vvd_b)); self.vvd.read()
        self.vtx = Vtx(ByteIO(vtx_b)); self.vtx.read()
        self.cdmaterials = list(self.mdl.materials_paths)
        self.mat_names = [m.name for m in self.mdl.materials]

        self.rest_local = {}
        for b in self.mdl.bones:
            self.rest_local[b.name] = (Vector(b.position), smd_euler_to_quat(*b.rotation))

    @classmethod
    def from_bytes(cls, raw_mdl: bytes, raw_vvd: bytes, raw_vtx: bytes, frame_resolver=None) -> "CompiledModel":
        return cls(mdl_base_path=None, raw_mdl=raw_mdl, raw_vvd=raw_vvd, raw_vtx=raw_vtx, frame_resolver=frame_resolver)

    def compute_world_mats(self, local_pose: dict) -> dict:
        w = {}
        for b in self.mdl.bones:
            pos, q = local_pose[b.name]
            m = q.to_matrix().to_4x4()
            m.translation = pos
            if b.parent_bone_index >= 0:
                m = w[self.mdl.bones[b.parent_bone_index].name] @ m
            w[b.name] = m
        return w

    def spawn_to_blender(
        self,
        name_prefix: str,
        search_roots: Sequence[Path],
        local_pose: dict | None = None,
        flex_weights: dict[str, float] | None = None,
        world_offset=None,
        exclude_materials: set[str] | None = None,
        img_cache: dict | None = None,
        override_world_mats: dict | None = None,
        vpk_loader=None,
        frame_resolver: Callable[[str], int | None] | None = None,
    ) -> list:
        import bpy
        from mathutils import Matrix, Vector

        if world_offset is None:
            world_offset = Vector((0, 0, 0))
        if img_cache is None:
            img_cache = {}
        exclude_materials = exclude_materials or set()
        fr_cb = frame_resolver if frame_resolver is not None else self.frame_resolver

        w_rest = self.compute_world_mats(self.rest_local)
        if override_world_mats is not None:
            w_cur = {}
            for b in self.mdl.bones:
                if b.name in override_world_mats:
                    w_cur[b.name] = override_world_mats[b.name].copy()
                else:
                    pos, q = self.rest_local[b.name]
                    m_loc = q.to_matrix().to_4x4()
                    m_loc.translation = pos
                    if b.parent_bone_index >= 0:
                        pname = self.mdl.bones[b.parent_bone_index].name
                        w_cur[b.name] = w_cur[pname] @ m_loc
                    else:
                        w_cur[b.name] = m_loc
            skin_mats = [w_cur[b.name] @ w_rest[b.name].inverted() for b in self.mdl.bones]
        elif local_pose is None:
            skin_mats = [Matrix.Identity(4) for _ in self.mdl.bones]
        else:
            w_cur = self.compute_world_mats(local_pose)
            skin_mats = [w_cur[b.name] @ w_rest[b.name].inverted() for b in self.mdl.bones]

        vd = self.vvd.lod_data[0]
        verts_pos = vd["vertex"].astype(np.float64).copy()
        verts_nrm = vd["normal"].astype(np.float64).copy()
        verts_uv = vd["uv"].astype(np.float64).copy()
        bone_ids = vd["bone_id"]
        weights = vd["weight"]

        if flex_weights:
            for bp in self.mdl.body_parts:
                for m in bp.models:
                    m_v_off = m.vertex_offset
                    for mesh in m.meshes:
                        base_off = m_v_off + mesh.vertex_index_start
                        for fl in mesh.flexes:
                            fw = float(flex_weights.get(fl.name, 0.0))
                            if abs(fw) <= 1e-6:
                                continue
                            va = fl.vertex_animations
                            idxs = va["index"][:, 0].astype(np.int32) + base_off
                            deltas = va["vertex_delta"].astype(np.float64) * fw
                            verts_pos[idxs] += deltas

        if local_pose is not None or override_world_mats is not None:
            n_v = len(verts_pos)
            skin_np = np.array([np.array(m, dtype=np.float64) for m in skin_mats])
            M_blend = (
                weights[:, 0:1, None] * skin_np[bone_ids[:, 0]]
                + weights[:, 1:2, None] * skin_np[bone_ids[:, 1]]
                + weights[:, 2:3, None] * skin_np[bone_ids[:, 2]]
            )
            vh = np.ones((n_v, 4), dtype=np.float64)
            vh[:, :3] = verts_pos
            verts_pos = np.einsum("vij,vj->vi", M_blend, vh)[:, :3]
            verts_nrm = np.einsum("vij,vj->vi", M_blend[:, :3, :3], verts_nrm)
            nlens = np.linalg.norm(verts_nrm, axis=1, keepdims=True)
            verts_nrm = np.where(nlens > 1e-8, verts_nrm / np.maximum(nlens, 1e-8), np.array([0.0, 0.0, 1.0]))

        verts_pos[:, 0] += world_offset.x
        verts_pos[:, 1] += world_offset.y
        verts_pos[:, 2] += world_offset.z

        mat_objs = {}
        mat_hidden = {}
        for mname in self.mat_names:
            if mname in exclude_materials:
                mat_hidden[mname] = True
                continue
            _, vmt_kv = resolve_vmt(mname, self.cdmaterials, search_roots, vpk_loader=vpk_loader)
            bm, is_nd = make_blender_material(
                mname, vmt_kv, search_roots, img_cache, tag=name_prefix, vpk_loader=vpk_loader, frame_resolver=fr_cb
            )
            mat_objs[mname] = bm
            mat_hidden[mname] = is_nd

        created = []
        for bp_idx, bp in enumerate(self.mdl.body_parts):
            vtx_bp = self.vtx.body_parts[bp_idx]
            for m_idx, m in enumerate(bp.models):
                if not m.meshes:
                    continue
                vtx_lod0 = vtx_bp.models[m_idx].model_lods[0]
                m_v_off = m.vertex_offset

                local_v_map = {}
                loc_coords, loc_norms, loc_uvs = [], [], []
                faces, face_mats, slot_mats, slot_map = [], [], [], {}

                for mesh_i, mesh in enumerate(m.meshes):
                    mname = self.mat_names[mesh.material_index]
                    if mat_hidden.get(mname, False):
                        continue
                    if mname not in slot_map:
                        slot_map[mname] = len(slot_mats)
                        slot_mats.append(mat_objs[mname])
                    mslot = slot_map[mname]

                    v_base = m_v_off + mesh.vertex_index_start
                    vtx_mesh = vtx_lod0.meshes[mesh_i]
                    for sg in vtx_mesh.strip_groups:
                        sg_v = sg.vertexes["original_mesh_vertex_index"][:, 0].astype(np.int32) + v_base
                        sg_idx = sg.indexes.astype(np.int32)
                        for k in range(0, len(sg_idx), 3):
                            i0, i1, i2 = int(sg_v[sg_idx[k]]), int(sg_v[sg_idx[k + 1]]), int(sg_v[sg_idx[k + 2]])
                            tri = []
                            for gi in (i0, i2, i1):
                                if gi not in local_v_map:
                                    local_v_map[gi] = len(loc_coords)
                                    loc_coords.append(tuple(float(x) for x in verts_pos[gi]))
                                    loc_norms.append(tuple(float(x) for x in verts_nrm[gi]))
                                    loc_uvs.append((float(verts_uv[gi, 0]), 1.0 - float(verts_uv[gi, 1])))
                                tri.append(local_v_map[gi])
                            if tri[0] != tri[1] and tri[1] != tri[2] and tri[0] != tri[2]:
                                faces.append(tuple(tri))
                                face_mats.append(mslot)

                if not faces:
                    continue
                bmesh_data = bpy.data.meshes.new(f"{name_prefix}_{bp.name}")
                bmesh_data.from_pydata(loc_coords, [], faces)
                for bm in slot_mats:
                    bmesh_data.materials.append(bm)
                for pi, mslot in enumerate(face_mats):
                    bmesh_data.polygons[pi].material_index = mslot
                uv_layer = bmesh_data.uv_layers.new(name="UVMap")
                for poly in bmesh_data.polygons:
                    for li in poly.loop_indices:
                        vi = bmesh_data.loops[li].vertex_index
                        uv_layer.data[li].uv = loc_uvs[vi]
                bmesh_data.normals_split_custom_set_from_vertices(loc_norms)
                bmesh_data.update()

                obj = bpy.data.objects.new(f"{name_prefix}_{bp.name}", bmesh_data)
                bpy.context.collection.objects.link(obj)
                created.append(obj)
        return created


# ---------------------------------------------------------------------------
# 三、Blender 场景、灯光、相机与仿真姿态辅助
# ---------------------------------------------------------------------------
def reset_scene(
    res_x: int = 1280,
    res_y: int = 720,
    transparent: bool = False,
    bg_color: tuple[float, float, float] = (0.12, 0.14, 0.18),
    samples: int = 16,
):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = transparent
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.05

    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (*bg_color, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    def add_area(name, loc, rot_deg, energy, size, color=(1.0, 1.0, 1.0)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        bpy.context.collection.objects.link(lobj)

    add_area("KeyLight", (40, -90, 85), (58, 0, 22), 16000, 48, (1.0, 0.98, 0.96))
    add_area("FillLight", (-60, -75, 55), (68, 0, -38), 9500, 62, (0.88, 0.94, 1.0))
    add_area("RimLight", (0, 80, 75), (-55, 0, 180), 15000, 42, (0.82, 0.92, 1.0))
    return scene


def aim_camera(
    loc: tuple[float, float, float],
    target: tuple[float, float, float],
    lens: float = 50.0,
    sensor_width: float = 36.0,
):
    import bpy
    from mathutils import Vector

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens
    cam_data.sensor_width = sensor_width
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new("Cam", cam_data)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def aim_camera_fov(loc, target, fov_deg: float = 91.0):
    import bpy
    from mathutils import Vector

    cam_data = bpy.data.cameras.new("CamFOV")
    cam_data.type = "PERSP"
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1000.0
    cam = bpy.data.objects.new("CamFOV", cam_data)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def add_ground_grid(size: float = 40.0, z: float = 0.0):
    import bpy

    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    pl = bpy.context.active_object
    m = bpy.data.materials.new("GroundMat")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 12.0
    chk.inputs["Color1"].default_value = (0.22, 0.24, 0.28, 1.0)
    chk.inputs["Color2"].default_value = (0.30, 0.33, 0.38, 1.0)
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    pl.data.materials.append(m)


def add_studio_fill(center_z: float = 34.0):
    import bpy
    from mathutils import Vector

    for nm, loc, energy, sz, col in [
        ("QAKey", Vector((-42.0, -90.0, center_z + 36.0)), 16000.0, 60.0, (1.0, 0.99, 0.97)),
        ("QARim", Vector((55.0, 95.0, center_z + 30.0)), 12000.0, 55.0, (0.94, 0.96, 1.0)),
    ]:
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = (Vector((0.0, 0.0, center_z)) - lo.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)


def build_sim_pose(rig_sim, anim_lib, anim_name: str, frame: int = 0, use_ik: bool = True):
    from mathutils import Quaternion, Vector

    res = rig_sim.eval_pose_full(anim_lib, anim_name, frame=frame, use_ik=use_ik, strict_no_align=True)
    pose = {}
    for i, b in enumerate(rig_sim.bones):
        p = res["local_p"][i]
        q = res["local_q"][i]
        pose[b.name] = (
            Vector((float(p[0]), float(p[1]), float(p[2]))),
            Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))),
        )
    return pose, res


def build_hand_tester_open(mdl_off) -> dict:
    """基于官方 59 骨生成 1P 正面伸掌测试世界矩阵字典。"""
    from mathutils import Vector

    w_mats = {}
    for b in mdl_off.bones:
        rx, ry, rz = float(b.rotation[0]), float(b.rotation[1]), float(b.rotation[2])
        if "_Finger" in b.name and not any(b.name.endswith("Finger0" + s) for s in ("", "1", "2")):
            if b.name.endswith("1") or b.name.endswith("2"):
                rz = 0.0
            else:
                rz = rz * 0.20
        elif "_Finger01" in b.name:
            rz = 0.0
            ry = 0.0
        elif "_Finger02" in b.name:
            rz = 0.0
        q_b = smd_euler_to_quat(rx, ry, rz)
        M_f = q_b.to_matrix().to_4x4()
        M_f.translation = Vector(b.position)
        if b.parent_bone_index >= 0:
            M_f = w_mats[mdl_off.bones[b.parent_bone_index].name] @ M_f
        w_mats[b.name] = M_f
    return w_mats
