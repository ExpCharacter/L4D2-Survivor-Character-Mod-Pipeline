import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { CFG, PLUGIN_VERSION, detectBlenderCandidates, probeBlenderVersion } from './config.mjs';
import { callGuiAddon, probeTcp } from './bridge_client.mjs';
import { launchBlenderGui, runHeadlessOnce } from './launch.mjs';
import { WorkerPool } from './worker_host.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const pool = new WorkerPool();
const startedAt = Date.now();
let httpServer = null;

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (c) => {
      size += c.length;
      if (size > 8 * 1024 * 1024) {
        reject(new Error('Request body too large'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8').trim();
      if (!raw) return resolve({});
      try {
        resolve(JSON.parse(raw));
      } catch (err) {
        reject(new Error(`Invalid JSON body: ${err.message}`));
      }
    });
    req.on('error', reject);
  });
}

function sendJson(res, statusCode, data) {
  res.writeHead(statusCode, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' });
  res.end(JSON.stringify(data));
}

async function getStatus() {
  const guiOnline = await probeTcp(CFG.addonHost, CFG.addonPort, 250);
  let guiInfo = null;
  if (guiOnline) {
    try {
      guiInfo = await callGuiAddon(CFG.addonHost, CFG.addonPort, 'get_addon_info', {}, 2500);
    } catch (err) {
      guiInfo = { error: err.message };
    }
  }
  const exes = detectBlenderCandidates();
  return {
    ok: true,
    plugin: 'agy-blender',
    version: PLUGIN_VERSION,
    pkgRoot: CFG.pkgRoot,
    daemonPid: process.pid,
    uptimeMs: Date.now() - startedAt,
    ports: { http: CFG.httpPort, addon: CFG.addonPort, workerBase: CFG.workerBasePort },
    blender: exes.map((exe) => ({ exe, version: probeBlenderVersion(exe) })),
    gui: { online: guiOnline, info: guiInfo },
    workers: pool.list(),
    workDir: CFG.workDir,
  };
}

async function runDoctor() {
  const status = await getStatus();
  let guiDoctor = { reachable: false };
  if (status.gui.online) {
    try {
      const ping = await callGuiAddon(CFG.addonHost, CFG.addonPort, 'ping', {}, 3000);
      const code = await callGuiAddon(CFG.addonHost, CFG.addonPort, 'execute_code', { code: 'import bpy; print("AGY_GUI_OK", bpy.app.version_string)' }, 5000);
      guiDoctor = { reachable: true, kind: 'ok', ping, code };
    } catch (err) {
      guiDoctor = { reachable: false, kind: 'error', error: err.message };
    }
  }
  return {
    kind: status.blender.length > 0 ? 'ok' : 'no-blender',
    status,
    guiDoctor,
  };
}

async function resolveTargetSession(body = {}) {
  if (body.session) {
    const name = String(body.session);
    const active = pool.list().find((w) => w.session === name && !w.dead);
    if (!active) {
      if (body.auto !== false && body.file) {
        await pool.start({ name, file: body.file, exe: body.exe || null, engine: body.engine || 'keep' });
      } else {
        throw new Error(`Worker session "${name}" is not running (pass file or start worker first).`);
      }
    }
    return { mode: 'worker', session: name };
  }
  if (body.target === 'gui') {
    return { mode: 'gui' };
  }
  const guiOnline = await probeTcp(CFG.addonHost, CFG.addonPort, 200);
  if (guiOnline && body.target !== 'worker') {
    return { mode: 'gui' };
  }
  if (body.auto === false) {
    throw new Error('GUI Blender is offline and auto fallback to headless worker is disabled.');
  }
  const activeWorkers = pool.list().filter((w) => !w.dead);
  if (activeWorkers.length > 0) {
    return { mode: 'worker', session: activeWorkers[0].session };
  }
  await pool.start({ name: 'default', file: body.file || null, exe: body.exe || null, engine: body.engine || 'keep' });
  return { mode: 'worker', session: 'default' };
}

async function handleApi(urlPath, body) {
  if (urlPath === '/health') {
    return { ok: true, plugin: 'agy-blender', version: PLUGIN_VERSION, pkgRoot: CFG.pkgRoot, pid: process.pid };
  }
  if (urlPath === '/status') return await getStatus();
  if (urlPath === '/doctor') return await runDoctor();
  if (urlPath === '/launch') return await launchBlenderGui(body);
  if (urlPath === '/stop-daemon') {
    setTimeout(async () => {
      await pool.stopAll();
      if (httpServer) httpServer.close();
      process.exit(0);
    }, 80);
    return { ok: true, stopping: true };
  }

  if (urlPath === '/worker') {
    const op = String(body.op || 'list');
    const name = String(body.name || body.session || 'default');
    if (op === 'list') return { ok: true, workers: pool.list() };
    if (op === 'start') return await pool.start({ ...body, name });
    if (op === 'stop') return await pool.stop(name);
    if (op === 'status') return await pool.call(name, { id: Date.now(), op: 'status' }, 10000);
    if (op === 'reset') return await pool.call(name, { id: Date.now(), op: 'reset' }, 15000);
    if (op === 'open') return await pool.call(name, { id: Date.now(), op: 'open', filepath: body.file || body.filepath }, 60000);
    if (op === 'exec') return await pool.call(name, { id: Date.now(), op: 'exec', code: body.code || '' }, Number(body.timeout_ms || 120000));
    if (op === 'see') return await pool.call(name, { id: Date.now(), op: 'see', spec: body }, Number(body.timeout_ms || 60000));
    if (op === 'watch') return await pool.call(name, { id: Date.now(), op: 'watch', spec: body }, Number(body.timeout_ms || 120000));
    throw new Error(`Unknown worker op: ${op}`);
  }

  if (urlPath === '/do') {
    const tgt = await resolveTargetSession(body);
    const timeoutMs = Number(body.timeout_ms || 120000);
    if (tgt.mode === 'gui') {
      const execRes = await callGuiAddon(CFG.addonHost, CFG.addonPort, 'execute_code', { code: body.code || '' }, timeoutMs);
      let seeRes = null;
      if (body.see) {
        const s = body.see_spec || {};
        if (s.from || s.look_at) {
          seeRes = await callGuiAddon(CFG.addonHost, CFG.addonPort, 'render_view', {
            from_pos: s.from,
            look_at: s.look_at,
            width: s.width || 640,
            height: s.height || 360,
            lens: s.lens || 50,
            shading: s.shading || null,
          }, 30000);
        } else {
          seeRes = await callGuiAddon(CFG.addonHost, CFG.addonPort, 'get_viewport_screenshot', { max_size: s.max_size || 720 }, 30000);
        }
      }
      return { ok: true, mode: 'gui', exec: execRes, see: seeRes };
    }
    const execRes = await pool.call(tgt.session, { id: Date.now(), op: 'exec', code: body.code || '' }, timeoutMs);
    let seeRes = null;
    if (body.see && execRes.ok) {
      seeRes = await pool.call(tgt.session, { id: Date.now(), op: 'see', spec: body.see_spec || {} }, 60000);
    }
    return { ok: Boolean(execRes.ok), mode: 'worker', session: tgt.session, exec: execRes, see: seeRes };
  }

  if (urlPath === '/see') {
    const tgt = await resolveTargetSession(body);
    if (tgt.mode === 'gui') {
      if (body.from || body.look_at) {
        return await callGuiAddon(CFG.addonHost, CFG.addonPort, 'render_view', {
          from_pos: body.from,
          look_at: body.look_at,
          width: body.width || 640,
          height: body.height || 360,
          lens: body.lens || 50,
          ortho: Boolean(body.ortho),
          ortho_scale: body.ortho_scale || 2.5,
          shading: body.shading || null,
          filepath: body.save_path || null,
        }, Number(body.timeout_ms || 30000));
      }
      return await callGuiAddon(CFG.addonHost, CFG.addonPort, 'get_viewport_screenshot', {
        max_size: body.max_size || 800,
        filepath: body.save_path || null,
      }, Number(body.timeout_ms || 30000));
    }
    return await pool.call(tgt.session, { id: Date.now(), op: 'see', spec: body }, Number(body.timeout_ms || 60000));
  }

  if (urlPath === '/watch') {
    const tgt = await resolveTargetSession({ ...body, target: 'worker' });
    return await pool.call(tgt.session, { id: Date.now(), op: 'watch', spec: body }, Number(body.timeout_ms || 120000));
  }

  if (urlPath === '/inspect') {
    const target = String(body.target || 'scene');
    const guiOnline = !body.session && (await probeTcp(CFG.addonHost, CFG.addonPort, 200));
    if (guiOnline && ['scene', 'object', 'bpy_api', 'node_type'].includes(target)) {
      const cmdMap = {
        scene: ['get_scene_info', {}],
        object: ['get_object_info', { name: body.name }],
        bpy_api: ['bpy_api_lookup', { query: body.name }],
        node_type: ['describe_node_type', { bl_idname: body.name, property_overrides: body.property_overrides }],
      };
      const [cmd, params] = cmdMap[target];
      const data = await callGuiAddon(CFG.addonHost, CFG.addonPort, cmd, params, 20000);
      return { ok: true, mode: 'gui', data };
    }
    const tgt = await resolveTargetSession({ ...body, target: 'worker' });
    return await pool.call(tgt.session, {
      id: Date.now(),
      op: 'inspect',
      target,
      name: body.name || null,
      tol: body.tol || 1e-4,
      property_overrides: body.property_overrides || null,
    }, 60000);
  }

  if (urlPath === '/cmd') {
    const res = await callGuiAddon(
      CFG.addonHost,
      CFG.addonPort,
      String(body.command || 'ping'),
      body.params || {},
      Number(body.timeout_ms || 30000)
    );
    return { ok: true, result: res };
  }

  if (urlPath === '/headless') {
    return await runHeadlessOnce(body);
  }

  if (urlPath === '/txn') {
    const op = String(body.op || 'list');
    if (op === 'list') {
      const files = fs.readdirSync(CFG.snapshotsDir)
        .filter((f) => f.endsWith('.blend'))
        .map((f) => {
          const full = path.join(CFG.snapshotsDir, f);
          const st = fs.statSync(full);
          return { name: f, path: full, bytes: st.size, mtime: st.mtime.toISOString() };
        })
        .sort((a, b) => b.mtime.localeCompare(a.mtime));
      return { ok: true, snapshots: files };
    }
    const tgt = await resolveTargetSession({ ...body, target: 'worker' });
    if (op === 'snapshot') {
      const label = String(body.label || 'snap').replace(/[^a-zA-Z0-9_.-]/g, '_');
      const snapPath = body.path || path.join(CFG.snapshotsDir, `${label}_${Date.now()}.blend`);
      return await pool.call(tgt.session, { id: Date.now(), op: 'snapshot', filepath: snapPath }, 60000);
    }
    if (op === 'restore') {
      if (!body.path) throw new Error('restore requires snapshot path');
      return await pool.call(tgt.session, { id: Date.now(), op: 'restore', filepath: body.path }, 60000);
    }
    throw new Error(`Unknown txn op: ${op}`);
  }

  throw new Error(`Unknown endpoint: ${urlPath}`);
}

export async function startDaemonServer() {
  httpServer = http.createServer(async (req, res) => {
    try {
      const urlPath = (req.url || '/').split('?')[0];
      const body = req.method === 'POST' ? await readJsonBody(req) : {};
      const out = await handleApi(urlPath, body);
      sendJson(res, 200, out);
    } catch (err) {
      sendJson(res, 500, { ok: false, error: err?.message || String(err) });
    }
  });

  await new Promise((resolve, reject) => {
    httpServer.once('error', reject);
    httpServer.listen(CFG.httpPort, CFG.httpHost, resolve);
  });

  const cleanup = async () => {
    await pool.stopAll();
    process.exit(0);
  };
  process.on('SIGINT', cleanup);
  process.on('SIGTERM', cleanup);

  return httpServer;
}

export async function ensureDaemonRunning() {
  const baseUrl = `http://${CFG.httpHost}:${CFG.httpPort}`;
  try {
    const r = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(800) });
    if (r.ok) {
      const j = await r.json();
      if (j.plugin === 'agy-blender' && j.pkgRoot === CFG.pkgRoot) {
        return baseUrl;
      }
    }
  } catch {
    // not running yet
  }

  const daemonEntry = path.join(HERE, 'daemon.mjs');
  const child = spawn(process.execPath, [daemonEntry, '--serve'], {
    detached: true,
    stdio: 'ignore',
    windowsHide: true,
    env: process.env,
  });
  child.unref();

  const deadline = Date.now() + 8000;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(600) });
      if (r.ok) return baseUrl;
    } catch {
      // wait
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`agy-blender daemon did not start on ${baseUrl}`);
}

export async function callDaemon(endpoint, body = {}, timeoutMs = 150000) {
  const baseUrl = await ensureDaemonRunning();
  const method = ['/health', '/status', '/doctor'].includes(endpoint) && !Object.keys(body).length ? 'GET' : 'POST';
  const init = {
    method,
    signal: AbortSignal.timeout(timeoutMs),
  };
  if (method === 'POST') {
    init.headers = { 'content-type': 'application/json' };
    init.body = JSON.stringify(body);
  }
  const resp = await fetch(`${baseUrl}${endpoint}`, init);
  const data = await resp.json();
  if (!resp.ok && !data.ok) {
    throw new Error(data.error || `HTTP ${resp.status} from ${endpoint}`);
  }
  return data;
}

if (process.argv.includes('--serve')) {
  await startDaemonServer();
}
