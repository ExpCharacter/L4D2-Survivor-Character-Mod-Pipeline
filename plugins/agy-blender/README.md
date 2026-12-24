# agy-blender（Blender MCP 示例插件）

> [!NOTE]
> **仅作示例参考**：本插件作为可选的 Blender 4.x/5.x MCP 桥接示例提供，用于加速 P0/P6 材质通道、共面闪面、法线朝向与多视角交互排查。**你也可以自由替换为其他任意 Blender MCP 工具**，或在未安装任何 Blender MCP 时直接使用本仓库的 Blender CLI 离线脚本。

Antigravity Blender 4.x/5.x bridge plugin modeled after `@dsh-external/dsh-blender-plugin`.

## Architecture

- **MCP Server**: `server/mcp.mjs` (Stdio JSON-RPC 2.0, zero external npm dependencies).
- **Daemon & Worker Pool**: `server/daemon.mjs` + `server/worker_host.mjs` + `server/worker.py` (persistent `blender -b` sessions on `127.0.0.1:29879+`, HTTP control on `127.0.0.1:29877`).
- **GUI Addon**: `addon/agy_blender_bridge.py` (Blender 3.0 - 5.3+, TCP JSON on `127.0.0.1:29876`, View3D Sidebar > `AGY Bridge`).
- **CLI fallback**: `node server/cli.mjs <endpoint> '<json>'`.

## Setup

1. Copy this folder to your Antigravity plugins directory (e.g., `~/.gemini/config/plugins/agy-blender/`).
2. Update `mcp_config.json` with your local absolute paths for `server/mcp.mjs` and `AGY_BLENDER_EXE` (or rely on `AGY_BLENDER_EXE` / `BLENDER_EXE` / `PATH` auto-detection).
3. Ensure Node.js 18+ and Blender 4.x/5.x are installed.

## Verification

Run `node tests/selftest.mjs` inside this directory.
