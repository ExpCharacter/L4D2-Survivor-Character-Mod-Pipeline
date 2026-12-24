import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { CFG, resolveBlenderExe } from './config.mjs';
import { findFreePort, sendTcpJson } from './bridge_client.mjs';

export class WorkerPool {
  constructor() {
    this.sessions = new Map();
    this._sweeper = setInterval(() => this.sweepIdle(), 30000);
    this._sweeper.unref();
  }

  async start(opts = {}) {
    const name = String(opts.name || 'default');
    const existing = this.sessions.get(name);
    if (existing && !existing.dead) {
      if (opts.file && existing.file !== opts.file) {
        await this.call(name, { op: 'open', filepath: opts.file }, 60000);
        existing.file = opts.file;
      }
      return {
        ok: true,
        reused: true,
        session: name,
        port: existing.port,
        pid: existing.pid,
        blender: existing.blender,
        file: existing.file || null,
      };
    }

    const exe = resolveBlenderExe(opts.exe || null);
    const port = await findFreePort('127.0.0.1', CFG.workerBasePort, 100);
    const engine = String(opts.engine || 'keep');
    const gpu = String(opts.gpu || 'auto');

    const args = [
      '-b',
      '--factory-startup',
      '--python',
      CFG.workerPyPath,
      '--',
      '--port',
      String(port),
      '--host',
      '127.0.0.1',
      '--engine',
      engine,
      '--gpu',
      gpu,
      '--frame-dir',
      CFG.framesDir,
    ];
    if (opts.file) {
      if (!fs.existsSync(opts.file)) {
        throw new Error(`Blend file not found: ${opts.file}`);
      }
      args.push('--file', path.resolve(opts.file));
    }

    const proc = spawn(exe, args, {
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, AGY_BLENDER_FRAMES_DIR: CFG.framesDir },
    });

    const entry = {
      name,
      exe,
      port,
      pid: proc.pid,
      proc,
      file: opts.file ? path.resolve(opts.file) : null,
      blender: null,
      startedAt: Date.now(),
      lastActiveAt: Date.now(),
      dead: false,
      queue: Promise.resolve(),
      logs: [],
    };
    this.sessions.set(name, entry);

    const ready = await new Promise((resolve, reject) => {
      let stdoutBuf = '';
      let stderrBuf = '';
      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          try { proc.kill(); } catch { /* ignore */ }
          this.sessions.delete(name);
          reject(new Error(`Worker "${name}" timed out starting Blender.\nstderr=${stderrBuf.slice(-800)}`));
        }
      }, Number(opts.timeout_ms || 30000));

      proc.stdout.on('data', (chunk) => {
        const text = chunk.toString('utf8');
        stdoutBuf += text;
        entry.logs.push(text);
        if (entry.logs.length > 50) entry.logs.shift();
        for (const line of stdoutBuf.split(/\r?\n/)) {
          if (line.startsWith('AGY_WORKER ')) {
            try {
              const info = JSON.parse(line.slice('AGY_WORKER '.length));
              if (!settled) {
                settled = true;
                clearTimeout(timer);
                entry.blender = info.blender;
                resolve(info);
              }
            } catch {
              // wait for complete line
            }
          }
        }
      });

      proc.stderr.on('data', (chunk) => {
        stderrBuf += chunk.toString('utf8');
      });

      proc.once('exit', (code, sig) => {
        entry.dead = true;
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          this.sessions.delete(name);
          reject(
            new Error(
              `Worker "${name}" exited prematurely (code=${code}, sig=${sig}).\nstdout=${stdoutBuf.slice(-800)}\nstderr=${stderrBuf.slice(-800)}`
            )
          );
        }
      });
    });

    return {
      ok: true,
      reused: false,
      session: name,
      port,
      pid: proc.pid,
      blender: ready.blender,
      engine: ready.engine,
      file: ready.file || entry.file,
    };
  }

  async call(name, payload, timeoutMs = 120000) {
    const sessionName = String(name || 'default');
    const entry = this.sessions.get(sessionName);
    if (!entry || entry.dead) {
      throw new Error(`Worker session "${sessionName}" is not running. Start it with op="start" first.`);
    }
    const run = async () => {
      entry.lastActiveAt = Date.now();
      const resp = await sendTcpJson('127.0.0.1', entry.port, payload, timeoutMs);
      entry.lastActiveAt = Date.now();
      return resp;
    };
    const next = entry.queue.then(run, run);
    entry.queue = next.catch(() => {});
    return next;
  }

  async stop(name) {
    const sessionName = String(name || 'default');
    const entry = this.sessions.get(sessionName);
    if (!entry) return { ok: true, stopped: false, reason: 'not_found' };
    try {
      if (!entry.dead) {
        await sendTcpJson('127.0.0.1', entry.port, { id: 0, op: 'shutdown' }, 3000).catch(() => {});
        try { entry.proc.kill(); } catch { /* ignore */ }
      }
    } finally {
      entry.dead = true;
      this.sessions.delete(sessionName);
    }
    return { ok: true, stopped: true, session: sessionName };
  }

  async stopAll() {
    const names = [...this.sessions.keys()];
    await Promise.all(names.map((n) => this.stop(n)));
  }

  list() {
    const now = Date.now();
    return [...this.sessions.values()].map((s) => ({
      session: s.name,
      pid: s.pid,
      port: s.port,
      blender: s.blender,
      file: s.file,
      dead: s.dead,
      idleMs: now - s.lastActiveAt,
      uptimeMs: now - s.startedAt,
    }));
  }

  sweepIdle() {
    if (!CFG.workerTtlMs || CFG.workerTtlMs <= 0) return;
    const now = Date.now();
    for (const [name, s] of this.sessions.entries()) {
      if (s.dead || now - s.lastActiveAt > CFG.workerTtlMs) {
        void this.stop(name);
      }
    }
  }
}
