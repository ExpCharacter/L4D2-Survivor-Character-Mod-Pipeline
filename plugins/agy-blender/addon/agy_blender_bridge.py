# -*- coding: utf-8 -*-
"""AGY Blender Bridge — Antigravity GUI Addon for Blender 3.0 - 5.3+.

Listens on 127.0.0.1:29876 (configurable via scene.agybb_port or AGY_BLENDER_ADDON_PORT)
using newline-delimited JSON and executes bpy operations safely on Blender's main thread
via a single persistent bpy.app.timers queue drain.
"""

import base64
import contextlib
import io
import json
import os
import queue
import socket
import struct
import tempfile
import threading
import time
import traceback
import types
import zlib

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, IntProperty
from mathutils import Matrix, Vector

bl_info = {
    "name": "AGY Blender Bridge",
    "author": "Antigravity Local Plugin",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar > AGY Bridge",
    "description": "Connect Blender GUI to Antigravity MCP (agy-blender)",
    "category": "Interface",
}

ADDON_PROTOCOL_VERSION = 1
_user_stopped_server = False
_READ_ONLY_COMMANDS = {
    "ping",
    "get_addon_info",
    "get_scene_info",
    "get_object_info",
    "get_selection",
    "get_viewport_screenshot",
    "render_view",
    "bpy_api_lookup",
    "describe_node_type",
}


def _port_has_listener(host, port):
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(0.15)
    try:
        return probe.connect_ex((host, int(port))) == 0
    finally:
        probe.close()


def _write_png_rgba(filepath, width, height, rgba_bytes, flip=True):
    stride = width * 4
    raw = bytearray()
    row_range = range(height - 1, -1, -1) if flip else range(height)
    for y in row_range:
        raw.append(0)
        raw += rgba_bytes[y * stride : (y + 1) * stride]

    def _chunk(ctype, body):
        return (
            struct.pack(">I", len(body))
            + ctype
            + body
            + struct.pack(">I", zlib.crc32(ctype + body) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + _chunk(b"IEND", b"")
    )
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as fh:
        fh.write(png)
    return len(png)


def _buffer_to_rgba_bytes(buf, width, height):
    import numpy as np

    arr = np.asarray(buf, dtype=np.uint8)
    expected = width * height * 4
    if arr.size == expected:
        return arr.tobytes()
    mv = memoryview(buf)
    raw = bytes(mv)
    if len(raw) == expected:
        return raw
    raise RuntimeError(f"Unexpected GPU buffer byte size: got {len(raw)}, expected {expected}")


def _make_view_matrix(frm, look_at):
    frm_v = Vector(frm[:3])
    look_v = Vector(look_at[:3])
    d = look_v - frm_v
    if d.length < 1e-9:
        d = Vector((0.0, 1.0, 0.0))
    d.normalize()
    q = d.to_track_quat("-Z", "Y")
    return (Matrix.Translation(frm_v) @ q.to_matrix().to_4x4()).inverted()


def _make_proj_matrix(
    w,
    h,
    lens=50.0,
    sensor=36.0,
    clip_start=0.05,
    clip_end=1000.0,
    sensor_fit="AUTO",
    ortho=False,
    ortho_scale=2.5,
):
    w = float(max(1, w))
    h = float(max(1, h))
    fit = ("H" if w >= h else "V") if str(sensor_fit).upper().startswith("AUTO") else str(sensor_fit)[0].upper()
    if fit == "H":
        hx = sensor / 2.0
        hy = hx * (h / w)
    else:
        hy = sensor / 2.0
        hx = hy * (w / h)
    cs = float(clip_start)
    ce = float(clip_end)
    if ortho:
        sx = float(ortho_scale)
        x_ext = sx if fit == "H" else sx * (w / h)
        y_ext = sx * (h / w) if fit == "H" else sx
        return Matrix((
            (2.0 / x_ext, 0.0, 0.0, 0.0),
            (0.0, 2.0 / y_ext, 0.0, 0.0),
            (0.0, 0.0, -2.0 / (ce - cs), -(ce + cs) / (ce - cs)),
            (0.0, 0.0, 0.0, 1.0),
        ))
    return Matrix((
        (lens / hx, 0.0, 0.0, 0.0),
        (0.0, lens / hy, 0.0, 0.0),
        (0.0, 0.0, -(ce + cs) / (ce - cs), -(2.0 * ce * cs) / (ce - cs)),
        (0.0, 0.0, -1.0, 0.0),
    ))


def _describe_property(prop):
    entry = {
        "identifier": prop.identifier,
        "name": prop.name,
        "type": prop.type,
        "description": prop.description,
    }
    if prop.type == "ENUM":
        try:
            entry["enum_items"] = [item.identifier for item in prop.enum_items]
        except Exception:
            pass
    elif prop.type in ("FLOAT", "INT", "BOOLEAN", "STRING"):
        try:
            dv = prop.default_array if getattr(prop, "array_length", 0) else prop.default
            entry["default"] = list(dv) if hasattr(dv, "__len__") and not isinstance(dv, str) else dv
        except Exception:
            pass
    return entry


class AGYBlenderBridgeServer:
    def __init__(self, host="127.0.0.1", port=29876):
        self.host = host
        self.port = int(port)
        self.running = False
        self.socket = None
        self.server_thread = None
        self.command_queue = queue.Queue()
        self._clients = set()
        self._clients_lock = threading.Lock()

    def start(self):
        if bpy.app.background:
            print("AGY Blender Bridge: background mode detected; GUI socket server skipped.")
            return
        if self.running:
            return
        self.running = True
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(8)
            self.server_thread = threading.Thread(target=self._server_loop, daemon=True)
            self.server_thread.start()
            if not bpy.app.timers.is_registered(self._drain_command_queue):
                bpy.app.timers.register(self._drain_command_queue, first_interval=0.01, persistent=True)
            print(f"AGY Blender Bridge listening on {self.host}:{self.port}")
        except Exception as exc:
            print(f"AGY Blender Bridge failed to start: {exc}")
            self.stop()

    def stop(self):
        self.running = False
        try:
            if bpy.app.timers.is_registered(self._drain_command_queue):
                bpy.app.timers.unregister(self._drain_command_queue)
        except Exception:
            pass
        if self.socket:
            try:
                self.socket.close()
            except Exception:
                pass
            self.socket = None
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for cl in clients:
            try:
                cl.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                cl.close()
            except Exception:
                pass
        while True:
            try:
                self.command_queue.get_nowait()
            except queue.Empty:
                break
        if self.server_thread and self.server_thread.is_alive():
            self.server_thread.join(timeout=1.0)
        self.server_thread = None

    def _server_loop(self):
        self.socket.settimeout(0.5)
        while self.running:
            try:
                client, _addr = self.socket.accept()
            except socket.timeout:
                continue
            except Exception:
                if self.running:
                    time.sleep(0.05)
                continue
            th = threading.Thread(target=self._handle_client, args=(client,), daemon=True)
            th.start()

    def _handle_client(self, client):
        with self._clients_lock:
            self._clients.add(client)
        buf = b""
        try:
            client.settimeout(None)
            while self.running:
                chunk = client.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    self._process_line(client, line)
                if buf.strip() and buf.strip().startswith(b"{"):
                    try:
                        txt = buf.decode("utf-8", "strict").strip()
                        json.loads(txt)
                        buf = b""
                        self._process_line(client, txt)
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            with self._clients_lock:
                self._clients.discard(client)
            try:
                client.close()
            except Exception:
                pass

    def _process_line(self, client, line):
        rid = None
        try:
            req = json.loads(line)
            rid = req.get("id")
        except Exception as exc:
            resp = {"id": rid, "status": "error", "message": f"Invalid JSON: {exc}"}
            client.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            return

        done = threading.Event()
        holder = {}
        self.command_queue.put((req, done, holder))
        done.wait()
        resp = holder.get("response") or {"id": rid, "status": "error", "message": "Empty response"}
        try:
            client.sendall((json.dumps(resp, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
        except Exception:
            pass

    def _drain_command_queue(self):
        if not self.running:
            return None
        for _ in range(16):
            try:
                req, done, holder = self.command_queue.get_nowait()
            except queue.Empty:
                break
            try:
                holder["response"] = self._execute_command(req)
            except Exception as exc:
                holder["response"] = {
                    "id": req.get("id"),
                    "status": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                    "detail": traceback.format_exc()[-2000:],
                }
            finally:
                done.set()
        return 0.01

    def _execute_command(self, req):
        rid = req.get("id")
        cmd = str(req.get("command") or req.get("type") or "")
        params = req.get("params") or {}
        sc = bpy.context.scene
        if getattr(sc, "agybb_ai_paused", False) and cmd not in _READ_ONLY_COMMANDS:
            return {
                "id": rid,
                "status": "error",
                "code": "AI_PAUSED",
                "message": "AI actions are paused from the Blender AGY Bridge panel.",
            }
        handler = getattr(self, f"cmd_{cmd}", None)
        if handler is None:
            return {
                "id": rid,
                "status": "error",
                "code": "UNKNOWN_COMMAND",
                "message": f"Unknown command: {cmd}",
            }
        res = handler(**params) if isinstance(params, dict) else handler()
        return {"id": rid, "status": "success", "result": res}

    def cmd_ping(self):
        return {"pong": True, "blender": bpy.app.version_string, "pid": os.getpid()}

    def cmd_get_addon_info(self):
        return {
            "name": "AGY Blender Bridge",
            "addon_version": list(bl_info["version"]),
            "protocol": ADDON_PROTOCOL_VERSION,
            "blender_version": list(bpy.app.version),
            "blender_string": bpy.app.version_string,
            "port": self.port,
            "paused": bool(getattr(bpy.context.scene, "agybb_ai_paused", False)),
            "filepath": bpy.data.filepath or None,
        }

    def cmd_get_scene_info(self):
        sc = bpy.context.scene
        objs = []
        for o in sc.objects:
            entry = {
                "name": o.name,
                "type": o.type,
                "visible": o.visible_get(),
                "location": [round(float(v), 5) for v in o.location],
            }
            if o.type == "MESH" and o.data:
                entry["vertices"] = len(o.data.vertices)
                entry["polygons"] = len(o.data.polygons)
            objs.append(entry)
        return {
            "filepath": bpy.data.filepath or None,
            "scene": sc.name,
            "engine": sc.render.engine,
            "object_count": len(objs),
            "objects": objs,
            "materials": [m.name for m in bpy.data.materials],
        }

    def cmd_get_object_info(self, name):
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"Object not found: {name}")
        pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        info = {
            "name": obj.name,
            "type": obj.type,
            "visible": obj.visible_get(),
            "location": [float(v) for v in obj.location],
            "rotation": [float(v) for v in obj.rotation_euler],
            "scale": [float(v) for v in obj.scale],
            "world_bbox": [
                [min(p[i] for p in pts) for i in range(3)],
                [max(p[i] for p in pts) for i in range(3)],
            ],
            "materials": [s.material.name if s.material else None for s in obj.material_slots],
        }
        if obj.type == "MESH" and obj.data:
            info["mesh"] = {
                "vertices": len(obj.data.vertices),
                "edges": len(obj.data.edges),
                "polygons": len(obj.data.polygons),
                "uv_layers": [uv.name for uv in obj.data.uv_layers],
            }
        return info

    def cmd_get_selection(self):
        act = bpy.context.active_object
        sel = [o.name for o in bpy.context.selected_objects]
        return {
            "mode": bpy.context.mode,
            "active": act.name if act else None,
            "selected": sel,
        }

    def _find_view3d(self, area_index=None):
        cands = []
        for win in bpy.context.window_manager.windows:
            scr = win.screen
            if not scr:
                continue
            for area in scr.areas:
                if area.type == "VIEW_3D":
                    cands.append((win, area))
        if not cands:
            raise RuntimeError("No VIEW_3D area found in Blender GUI")
        idx = 0 if area_index is None else min(max(0, int(area_index)), len(cands) - 1)
        win, area = cands[idx]
        reg = next((r for r in area.regions if r.type == "WINDOW"), None)
        if reg is None:
            raise RuntimeError("VIEW_3D has no WINDOW region")
        return win, area, reg, area.spaces.active

    def cmd_get_viewport_screenshot(self, max_size=800, filepath=None, area_index=None):
        import gpu

        win, area, reg, space = self._find_view3d(area_index)
        r3d = space.region_3d
        src_w, src_h = max(1, reg.width), max(1, reg.height)
        if max(src_w, src_h) > max_size:
            scale = max_size / max(src_w, src_h)
            w, h = max(1, int(src_w * scale)), max(1, int(src_h * scale))
        else:
            w, h = src_w, src_h

        off = gpu.types.GPUOffScreen(w, h)
        try:
            with off.bind():
                fb = gpu.state.active_framebuffer_get()
                fb.clear(color=(0.08, 0.08, 0.08, 1.0), depth=1.0)
                scene = getattr(win, "scene", None) or bpy.context.scene
                vl = getattr(win, "view_layer", None) or bpy.context.view_layer
                off.draw_view3d(scene, vl, space, reg, r3d.view_matrix, r3d.window_matrix, do_color_management=True)
                buf = off.texture_color.read()
                rgba = _buffer_to_rgba_bytes(buf, w, h)
        finally:
            off.free()

        out_path = filepath or os.path.join(tempfile.gettempdir(), f"agy_gui_vp_{os.getpid()}.png")
        _write_png_rgba(out_path, w, h, rgba, flip=True)
        raw = open(out_path, "rb").read()
        return {
            "ok": True,
            "width": w,
            "height": h,
            "path": out_path,
            "png_b64": base64.b64encode(raw).decode("ascii"),
        }

    def cmd_render_view(
        self,
        from_pos=None,
        look_at=None,
        lens=50.0,
        ortho=False,
        ortho_scale=2.5,
        width=640,
        height=360,
        shading=None,
        overlays=None,
        filepath=None,
        area_index=None,
    ):
        import gpu

        win, area, reg, space = self._find_view3d(area_index)
        frm = from_pos or [0.0, -3.5, 1.0]
        tgt = look_at or [0.0, 0.0, 1.0]
        w = max(64, min(2560, int(width)))
        h = max(64, min(2560, int(height)))
        vm = _make_view_matrix(frm, tgt)
        pm = _make_proj_matrix(w, h, lens=float(lens), ortho=bool(ortho), ortho_scale=float(ortho_scale))

        old_shading = space.shading.type
        old_overlays = space.overlay.show_overlays
        try:
            if shading:
                space.shading.type = str(shading).upper()
            if overlays is not None:
                space.overlay.show_overlays = bool(overlays)
            off = gpu.types.GPUOffScreen(w, h)
            try:
                with off.bind():
                    fb = gpu.state.active_framebuffer_get()
                    fb.clear(color=(0.06, 0.06, 0.07, 1.0), depth=1.0)
                    scene = getattr(win, "scene", None) or bpy.context.scene
                    vl = getattr(win, "view_layer", None) or bpy.context.view_layer
                    off.draw_view3d(scene, vl, space, reg, vm, pm, do_color_management=True)
                    buf = off.texture_color.read()
                    rgba = _buffer_to_rgba_bytes(buf, w, h)
            finally:
                off.free()
        finally:
            try:
                space.shading.type = old_shading
                space.overlay.show_overlays = old_overlays
            except Exception:
                pass

        out_path = filepath or os.path.join(tempfile.gettempdir(), f"agy_gui_view_{os.getpid()}.png")
        _write_png_rgba(out_path, w, h, rgba, flip=True)
        raw = open(out_path, "rb").read()
        return {
            "ok": True,
            "width": w,
            "height": h,
            "path": out_path,
            "png_b64": base64.b64encode(raw).decode("ascii"),
        }

    def cmd_execute_code(self, code):
        import bmesh
        import math
        import mathutils

        K = sys.modules.get("agy_rt_kernel")
        if K is None:
            K = types.ModuleType("agy_rt_kernel")
            sys.modules["agy_rt_kernel"] = K
        K.bpy = bpy
        K.bmesh = bmesh
        K.math = math
        K.mathutils = mathutils
        K.Vector = Vector
        K.Matrix = Matrix

        buf = io.StringIO()
        err = io.StringIO()
        ns = {"K": K, "bpy": bpy, "bmesh": bmesh, "math": math, "mathutils": mathutils, "Vector": Vector, "Matrix": Matrix}
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            exec(compile(str(code), "<agy_gui>", "exec"), ns)
        stdout = buf.getvalue()
        result = None
        lines = [ln for ln in stdout.splitlines() if ln.startswith("HEADLESS ")]
        if lines:
            try:
                result = json.loads(lines[-1][len("HEADLESS "):].strip())
            except Exception:
                pass
        return {
            "executed": True,
            "stdout": stdout[-12000:],
            "stderr": err.getvalue()[-4000:],
            "result": result,
        }

    def cmd_bpy_api_lookup(self, query):
        q = (query or "").strip()
        if not q:
            return {"error": "Empty query"}
        q = q[4:] if q.startswith("bpy.") else q
        if q.startswith("ops."):
            parts = [p.split("(")[0] for p in q[4:].split(".") if p]
            if len(parts) < 2:
                return {"error": f"Incomplete operator: {query}"}
            op = getattr(getattr(bpy.ops, parts[0], None), parts[1], None)
            if op is None:
                return {"error": f"Unknown operator: {query}"}
            rna = op.get_rna_type()
            return {
                "kind": "operator",
                "idname": f"bpy.ops.{parts[0]}.{parts[1]}",
                "parameters": [_describe_property(p) for p in rna.properties if p.identifier != "rna_type"],
            }
        parts = [p for p in q.split(".") if p and p != "types"]
        cls = getattr(bpy.types, parts[0], None)
        if cls is None:
            return {"error": f"Unknown type: {parts[0]}"}
        bl_rna = getattr(cls, "bl_rna", None)
        if bl_rna is None:
            return {"type": parts[0], "dir": [a for a in dir(cls) if not a.startswith("_")][:60]}
        if len(parts) == 1:
            return {
                "kind": "type",
                "name": parts[0],
                "properties": [_describe_property(p) for p in bl_rna.properties if p.identifier != "rna_type"],
            }
        prop = bl_rna.properties.get(parts[1])
        return _describe_property(prop) if prop else {"error": f"Property {parts[1]} not found"}

    def cmd_describe_node_type(self, bl_idname, property_overrides=None):
        cls = getattr(bpy.types, bl_idname, None)
        if cls is None or not (isinstance(cls, type) and issubclass(cls, bpy.types.Node)):
            return {"error": f"Unknown node type: {bl_idname}"}
        tree = None
        node = None
        for ttype in ("ShaderNodeTree", "GeometryNodeTree", "CompositorNodeTree"):
            tmp = None
            try:
                tmp = bpy.data.node_groups.new("__agy_node_probe__", type=ttype)
                node = tmp.nodes.new(type=bl_idname)
                tree = tmp
                break
            except Exception:
                if tmp:
                    bpy.data.node_groups.remove(tmp)
        if node is None:
            return {"error": f"Failed to instantiate {bl_idname}"}
        try:
            if property_overrides:
                for k, v in property_overrides.items():
                    setattr(node, k, v)
            return {
                "bl_idname": bl_idname,
                "inputs": [{"index": i, "name": s.name, "identifier": s.identifier, "type": s.type} for i, s in enumerate(node.inputs)],
                "outputs": [{"index": i, "name": s.name, "identifier": s.identifier, "type": s.type} for i, s in enumerate(node.outputs)],
            }
        finally:
            bpy.data.node_groups.remove(tree)


import sys


class AGYBB_PT_Panel(bpy.types.Panel):
    bl_label = "AGY Blender Bridge"
    bl_idname = "AGYBB_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AGY Bridge"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        srv = getattr(bpy.types, "agybb_server", None)
        running = bool(srv and srv.running)
        row = layout.row()
        row.label(text=f"Status: {'Connected' if running else 'Stopped'}")
        layout.prop(scene, "agybb_port")
        layout.prop(scene, "agybb_ai_paused", text="Pause AI Writes", toggle=True)
        if running:
            layout.operator("agybb.stop_server", text="Disconnect")
        else:
            layout.operator("agybb.start_server", text="Connect")


class AGYBB_OT_StartServer(bpy.types.Operator):
    bl_idname = "agybb.start_server"
    bl_label = "Connect AGY Bridge"

    def execute(self, context):
        global _user_stopped_server
        _user_stopped_server = False
        port = int(getattr(context.scene, "agybb_port", 29876))
        srv = getattr(bpy.types, "agybb_server", None)
        if srv is None:
            srv = AGYBlenderBridgeServer(port=port)
            bpy.types.agybb_server = srv
        srv.port = port
        srv.start()
        context.scene.agybb_server_running = srv.running
        return {"FINISHED"}


class AGYBB_OT_StopServer(bpy.types.Operator):
    bl_idname = "agybb.stop_server"
    bl_label = "Disconnect AGY Bridge"

    def execute(self, context):
        global _user_stopped_server
        _user_stopped_server = True
        srv = getattr(bpy.types, "agybb_server", None)
        if srv:
            srv.stop()
        context.scene.agybb_server_running = False
        return {"FINISHED"}


def _ensure_server_running():
    if bpy.app.background:
        return None
    scene = getattr(bpy.context, "scene", None)
    if scene is None:
        return 0.5
    if _user_stopped_server:
        return None
    port = int(os.environ.get("AGY_BLENDER_ADDON_PORT") or getattr(scene, "agybb_port", 29876))
    scene.agybb_port = port
    srv = getattr(bpy.types, "agybb_server", None)
    if srv is None:
        if _port_has_listener("127.0.0.1", port):
            print(f"AGY Blender Bridge: port {port} already in use.")
            return None
        srv = AGYBlenderBridgeServer(port=port)
        bpy.types.agybb_server = srv
    if not srv.running:
        srv.port = port
        srv.start()
    scene.agybb_server_running = srv.running
    return None if srv.running else 1.0


@persistent
def _load_post(_unused):
    if not bpy.app.timers.is_registered(_ensure_server_running):
        bpy.app.timers.register(_ensure_server_running, first_interval=0.4, persistent=True)


_CLASSES = (AGYBB_PT_Panel, AGYBB_OT_StartServer, AGYBB_OT_StopServer)


def register():
    bpy.types.Scene.agybb_port = IntProperty(
        name="Port",
        default=int(os.environ.get("AGY_BLENDER_ADDON_PORT") or 29876),
        min=1024,
        max=65535,
    )
    bpy.types.Scene.agybb_server_running = BoolProperty(name="Running", default=False)
    bpy.types.Scene.agybb_ai_paused = BoolProperty(name="Pause AI Writes", default=False)
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    if _load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_post)
    if not bpy.app.timers.is_registered(_ensure_server_running):
        bpy.app.timers.register(_ensure_server_running, first_interval=0.2, persistent=True)


def unregister():
    srv = getattr(bpy.types, "agybb_server", None)
    if srv:
        srv.stop()
        del bpy.types.agybb_server
    if _load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_load_post)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    for attr in ("agybb_port", "agybb_server_running", "agybb_ai_paused"):
        if hasattr(bpy.types.Scene, attr):
            delattr(bpy.types.Scene, attr)


if __name__ == "__main__":
    register()
