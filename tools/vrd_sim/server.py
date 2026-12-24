# -*- coding: utf-8 -*-
"""
L4D2 VRD & Jigglebone 实时飘动模拟器 — 本地 Web 后端服务
=======================================================
启动方式：
  python tools/vrd_sim/server.py [--port 8765] [--open]
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import socket
import sys
import tempfile
import traceback
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SIM_DIR = Path(__file__).resolve().parent
STATIC_DIR = SIM_DIR / "static"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import exporter  # noqa: E402
import model_loader  # noqa: E402

# 内存缓存已加载模型会话，避免重复解析
LOADED_MODELS: dict[str, model_loader.LoadedModel] = {}
UPLOAD_TMP_DIR = Path(tempfile.mkdtemp(prefix="l4d2_vrd_sim_uploads_"))


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class SimRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # 仅记录 API 请求或异常，避免静态资源刷屏
        msg = fmt % args
        if "/api/" in msg or " 500 " in msg or " 404 " in msg:
            sys.stderr.write(f"[vrd_sim] {msg}\n")

    def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        self._send_bytes(status, "application/json; charset=utf-8", _json_bytes(obj))

    def _send_error_json(self, status: int, message: str, detail: str = "") -> None:
        self._send_json({"error": message, "detail": detail}, status=status)

    def _read_body(self) -> bytes:
        cl = int(self.headers.get("Content-Length", "0") or "0")
        if cl <= 0:
            return b""
        return self.rfile.read(cl)

    def _read_json_body(self) -> dict[str, Any]:
        raw = self._read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    # -----------------------------------------------------------------------
    # GET 路由
    # -----------------------------------------------------------------------
    def do_GET(self) -> None:
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path.startswith("/static/"):
                rel = urllib.parse.unquote(path[len("/static/"):])
                self._serve_static(rel)
                return

            if path == "/api/health":
                self._send_json({"ok": True, "loadedModels": len(LOADED_MODELS)})
                return

            if path == "/api/models":
                self._send_json({"models": model_loader.discover_workspace_models()})
                return

            if path == "/api/animations":
                self._send_json(model_loader.get_curated_animations())
                return

            # /api/model/<id>/geometry
            if path.startswith("/api/model/"):
                segs = [s for s in path.split("/") if s]
                # ['api', 'model', '<id>', '<action>', ...]
                if len(segs) >= 4:
                    mid = segs[2]
                    action = segs[3]
                    lm = LOADED_MODELS.get(mid)
                    if lm is None:
                        self._send_error_json(404, f"Model session not found: {mid}")
                        return

                    if action == "geometry":
                        self._send_bytes(200, "application/octet-stream", lm.geometry_bytes)
                        return

                    if action == "texture" and len(segs) >= 5:
                        mat_idx = int(segs[4])
                        png = lm.get_texture_png(mat_idx)
                        if png is None:
                            self._send_error_json(404, f"Texture unavailable for material {mat_idx}")
                            return
                        self._send_bytes(200, "image/png", png, {"Cache-Control": "public, max-age=3600"})
                        return

                    if action == "anim":
                        anim_name = (qs.get("name") or ["a_RunN_Rifle"])[0]
                        use_ik = (qs.get("ik") or ["1"])[0] != "0"
                        f_str = (qs.get("frame") or [""])[0]
                        fixed_frame = int(f_str) if f_str.strip() != "" else None
                        blob = lm.get_animation_binary(anim_name, use_ik=use_ik, fixed_frame=fixed_frame)
                        self._send_bytes(200, "application/octet-stream", blob)
                        return

            self._send_error_json(404, f"Not found: {path}")
        except Exception as e:
            traceback.print_exc()
            self._send_error_json(500, str(e), traceback.format_exc())

    # -----------------------------------------------------------------------
    # POST 路由
    # -----------------------------------------------------------------------
    def do_POST(self) -> None:
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/api/model/list_vpk_mdls":
                body = self._read_json_body()
                vpk_path = Path(body.get("path", "").strip().strip('"'))
                if not vpk_path.exists():
                    self._send_error_json(400, f"文件不存在：{vpk_path}")
                    return
                self._send_json({"mdls": model_loader.list_mdls_in_vpk(vpk_path)})
                return

            if path == "/api/model/load":
                body = self._read_json_body()
                key = body.get("key", "")
                custom_path = body.get("path", "").strip().strip('"')
                mdl_rel = body.get("mdl", "") or None
                vrd_path = body.get("vrdPath", "")
                jiggle_path = body.get("jigglePath", "")
                title = body.get("title", "") or None

                if key:
                    catalog = {m["key"]: m for m in model_loader.discover_workspace_models()}
                    if key not in catalog:
                        self._send_error_json(404, f"Workspace model key not found: {key}")
                        return
                    entry = catalog[key]
                    lm = model_loader.load_model_from_vpk(
                        Path(entry["vpk"]),
                        mdl_rel=mdl_rel or entry["mdl"],
                        title=entry["title"],
                        vrd_path=entry.get("vrd", ""),
                        jiggle_path=entry.get("jiggle", ""),
                    )
                elif custom_path:
                    p = Path(custom_path)
                    if not p.exists():
                        self._send_error_json(400, f"找不到路径：{p}")
                        return
                    if p.suffix.lower() == ".vpk":
                        lm = model_loader.load_model_from_vpk(p, mdl_rel=mdl_rel, title=title, vrd_path=vrd_path, jiggle_path=jiggle_path)
                    elif p.suffix.lower() == ".mdl":
                        lm = model_loader.load_model_from_loose_mdl(p, vrd_path=vrd_path, jiggle_path=jiggle_path)
                    else:
                        self._send_error_json(400, f"仅支持 .vpk 或 .mdl 文件，收到：{p.suffix}")
                        return
                else:
                    self._send_error_json(400, "缺少模型 key 或 path 参数")
                    return

                LOADED_MODELS[lm.model_id] = lm
                # 若是 VPK，顺便列出包内所有可用 .mdl 方便用户切人
                vpk_mdls = model_loader.list_mdls_in_vpk(lm.vpk_path) if lm.vpk_path else []
                payload = dict(lm.meta_payload)
                payload["availableMdls"] = vpk_mdls
                self._send_json(payload)
                return

            if path == "/api/model/upload_vpk":
                filename = urllib.parse.unquote(self.headers.get("X-Filename", "uploaded.vpk"))
                safe_name = Path(filename).name
                if not safe_name.lower().endswith(".vpk"):
                    self._send_error_json(400, "请上传 .vpk 文件")
                    return
                data = self._read_body()
                if not data:
                    self._send_error_json(400, "上传文件为空")
                    return
                dst = UPLOAD_TMP_DIR / safe_name
                dst.write_bytes(data)
                lm = model_loader.load_model_from_vpk(dst, title=f"[已上传] {dst.stem}")
                LOADED_MODELS[lm.model_id] = lm
                payload = dict(lm.meta_payload)
                payload["availableMdls"] = model_loader.list_mdls_in_vpk(dst)
                self._send_json(payload)
                return

            if path == "/api/export/vrd":
                body = self._read_json_body()
                rules = body.get("vrdRules", [])
                cats = set(body["onlyCategories"]) if body.get("onlyCategories") else None
                orig_path = body.get("originalVrdPath", "")
                merge = bool(body.get("mergeIntoOriginal", True))
                res = exporter.export_vrd_document(rules, only_categories=cats, original_vrd_path=orig_path, merge_into_original=merge)
                self._send_json(res)
                return

            if path == "/api/export/jiggle":
                body = self._read_json_body()
                rules = body.get("jiggleRules", [])
                res = exporter.export_jiggle_qci_document(rules)
                self._send_json(res)
                return

            if path == "/api/import/vrd":
                body = self._read_json_body()
                mid = body.get("modelId", "")
                text = body.get("text", "")
                lm = LOADED_MODELS.get(mid)
                if lm is None:
                    self._send_error_json(404, "当前未加载模型")
                    return
                rules = exporter.parse_vrd_text_to_rules(text, lm.sim.b_by_name)
                self._send_json({"parsedCount": len(rules), "rules": rules})
                return

            if path == "/api/import/jiggle":
                body = self._read_json_body()
                text = body.get("text", "")
                parsed_map = exporter.parse_jiggle_qci_text(text)
                self._send_json({"parsedCount": len(parsed_map), "paramsByBone": parsed_map})
                return

            if path == "/api/save_file":
                body = self._read_json_body()
                target = body.get("targetPath", "")
                content = body.get("content", "")
                res = exporter.safe_save_workspace_file(target, content)
                self._send_json(res)
                return

            self._send_error_json(404, f"Not found: {path}")
        except PermissionError as pe:
            self._send_error_json(403, str(pe))
        except Exception as e:
            traceback.print_exc()
            self._send_error_json(500, str(e), traceback.format_exc())

    def _serve_static(self, rel_path: str) -> None:
        clean = Path(rel_path).as_posix().lstrip("/")
        if ".." in clean.split("/"):
            self._send_error_json(403, "Forbidden")
            return
        fp = (STATIC_DIR / clean).resolve()
        if STATIC_DIR.resolve() not in fp.parents and fp != STATIC_DIR.resolve():
            self._send_error_json(403, "Forbidden")
            return
        if not fp.exists() or not fp.is_file():
            self._send_error_json(404, f"Static file not found: {clean}")
            return
        ctype, _ = mimetypes.guess_type(str(fp))
        if fp.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif fp.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif fp.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"
        self._send_bytes(200, ctype, fp.read_bytes())


def find_free_port(host: str, preferred: int) -> int:
    for p in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return preferred


def main() -> None:
    ap = argparse.ArgumentParser(description="L4D2 VRD & Jigglebone Real-Time Simulator Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="启动后自动在浏览器中打开")
    args = ap.parse_args()

    port = find_free_port(args.host, args.port)
    srv = ThreadingHTTPServer((args.host, port), SimRequestHandler)
    url = f"http://{args.host}:{port}/"
    print(f"============================================================", flush=True)
    print(f"  L4D2 VRD & Jigglebone 实时飘动模拟器 已启动！", flush=True)
    print(f"  访问地址: {url}", flush=True)
    print(f"============================================================", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[vrd_sim] 服务已停止。")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
