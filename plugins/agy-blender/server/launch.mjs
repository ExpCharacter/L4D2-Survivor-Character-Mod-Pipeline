import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { CFG, resolveBlenderExe } from './config.mjs';
import { callGuiAddon, probeTcp } from './bridge_client.mjs';

function buildGuiBootScript(addonPath, port) {
  return [
    'import importlib.util, os, sys, bpy',
    `os.environ["AGY_BLENDER_ADDON_PORT"] = ${JSON.stringify(String(port))}`,
    `addon_path = ${JSON.stringify(addonPath)}`,
    'if not getattr(bpy.types, "agybb_server", None):',
    '    spec = importlib.util.spec_from_file_location("agy_blender_bridge", addon_path)',
    '    mod = importlib.util.module_from_spec(spec)',
    '    sys.modules["agy_blender_bridge"] = mod',
    '    spec.loader.exec_module(mod)',
    '    if hasattr(mod, "register"):',
    '        mod.register()',
  ].join('\n');
}

export async function launchBlenderGui(opts = {}) {
  const port = Number(opts.port || CFG.addonPort);
  const host = CFG.addonHost;

  if (!opts.force && (await probeTcp(host, port, 300))) {
    try {
      const info = await callGuiAddon(host, port, 'get_addon_info', {}, 5000);
      return {
        ok: true,
        already_running: true,
        host,
        port,
        addon_info: info,
      };
    } catch {
      // Port responded to TCP but addon call failed; continue if force or report
    }
  }

  const exe = resolveBlenderExe(opts.exe || null);
  const bootPath = path.join(CFG.tmpDir, `agy_gui_boot_${Date.now()}.py`);
  fs.writeFileSync(bootPath, buildGuiBootScript(CFG.addonPath, port), 'utf8');

  const args = [];
  if (opts.file) {
    if (!fs.existsSync(opts.file)) {
      throw new Error(`Blend file not found: ${opts.file}`);
    }
    args.push(path.resolve(opts.file));
  }
  args.push('--python', bootPath);

  const proc = spawn(exe, args, {
    detached: true,
    stdio: 'ignore',
    windowsHide: false,
    env: { ...process.env, AGY_BLENDER_ADDON_PORT: String(port) },
  });
  proc.unref();

  const waitMs = Number(opts.wait_ms || 18000);
  const deadline = Date.now() + waitMs;
  while (Date.now() < deadline) {
    if (await probeTcp(host, port, 250)) {
      try {
        const info = await callGuiAddon(host, port, 'get_addon_info', {}, 3000);
        return {
          ok: true,
          already_running: false,
          pid: proc.pid,
          exe,
          host,
          port,
          addon_info: info,
        };
      } catch {
        // wait for main timer registration
      }
    }
    await new Promise((r) => setTimeout(r, 350));
  }

  throw new Error(
    `Launched Blender GUI (${exe}) on pid=${proc.pid}, but AGY Bridge did not listen on ${host}:${port} within ${waitMs}ms.`
  );
}

export async function runHeadlessOnce(opts = {}) {
  const exe = resolveBlenderExe(opts.exe || null);
  const timeoutMs = Number(opts.timeout_ms || 90000);
  const scriptPath = path.join(CFG.tmpDir, `agy_headless_${Date.now()}.py`);

  const shots = Array.isArray(opts.shots) ? opts.shots : [];
  const userCode = String(opts.code || '');

  const py = [
    'import base64, json, os, sys',
    `sys.path.insert(0, ${JSON.stringify(path.dirname(CFG.workerPyPath))})`,
    'import worker as W',
    'K = W._kernel_bootstrap()',
    `user_code = ${JSON.stringify(userCode)}`,
    `shots = ${JSON.stringify(shots)}`,
    'exec_res = W._exec(user_code) if user_code.strip() else None',
    'shot_results = []',
    'for idx, sh in enumerate(shots):',
    '    s = dict(sh)',
    '    if not s.get("save_path"):',
    `        s["save_path"] = os.path.join(${JSON.stringify(CFG.framesDir)}, f"agy_hl_{os.getpid()}_{idx}.png")`,
    '    r = W._see(s)',
    '    shot_results.append(r)',
    'out = {"ok": (exec_res is None or exec_res.get("ok", False)) and all(r.get("ok") for r in shot_results), "exec": exec_res, "shots": shot_results}',
    'print("AGY_HEADLESS_RESULT " + json.dumps(out, ensure_ascii=False, default=str), flush=True)',
  ].join('\n');

  fs.writeFileSync(scriptPath, py, 'utf8');

  const args = ['-b'];
  if (opts.factory_startup !== false) args.push('--factory-startup');
  if (opts.file) {
    if (!fs.existsSync(opts.file)) throw new Error(`Blend file not found: ${opts.file}`);
    args.push(path.resolve(opts.file));
  }
  args.push('--python', scriptPath);

  return await new Promise((resolve, reject) => {
    const proc = spawn(exe, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, AGY_BLENDER_FRAMES_DIR: CFG.framesDir },
    });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      try { proc.kill(); } catch { /* ignore */ }
      reject(new Error(`Headless run timed out after ${timeoutMs}ms`));
    }, timeoutMs);

    proc.stdout.on('data', (c) => { stdout += c.toString('utf8'); });
    proc.stderr.on('data', (c) => { stderr += c.toString('utf8'); });
    proc.once('exit', (code) => {
      clearTimeout(timer);
      try { fs.unlinkSync(scriptPath); } catch { /* ignore */ }
      const marker = 'AGY_HEADLESS_RESULT ';
      const line = stdout.split(/\r?\n/).reverse().find((l) => l.startsWith(marker));
      if (line) {
        try {
          const parsed = JSON.parse(line.slice(marker.length));
          resolve({ ...parsed, exit_code: code, stderr: stderr.slice(-2000) });
          return;
        } catch {
          // fall through
        }
      }
      resolve({
        ok: code === 0,
        exit_code: code,
        stdout: stdout.slice(-8000),
        stderr: stderr.slice(-4000),
      });
    });
  });
}
