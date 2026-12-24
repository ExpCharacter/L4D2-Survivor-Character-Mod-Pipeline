import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const PKG_ROOT = path.resolve(HERE, '..');
export const PLUGIN_VERSION = '1.0.0';
export const IS_WIN = process.platform === 'win32';

function resolveExistingFile(candidates) {
  for (const p of candidates) {
    if (!p) continue;
    try {
      if (fs.existsSync(p) && fs.statSync(p).isFile()) return p;
    } catch {
      // ignore invalid paths
    }
  }
  return null;
}

export function detectBlenderCandidates() {
  const candidates = [];
  const push = (p) => {
    if (p && !candidates.includes(p)) candidates.push(p);
  };

  push(process.env.AGY_BLENDER_EXE);
  push(process.env.BLENDER_EXE);
  push('C:/Program Files (x86)/Steam/steamapps/common/Blender/blender.exe');
  push('D:/SteamLibrary/steamapps/common/Blender/blender.exe');
  push('C:/Program Files/Blender Foundation/Blender 5.3/blender.exe');
  push('C:/Program Files/Blender Foundation/Blender 5.1/blender.exe');
  push('C:/Program Files/Blender Foundation/Blender 4.2/blender.exe');

  try {
    const cmd = IS_WIN ? 'where.exe' : 'which';
    const out = execFileSync(cmd, ['blender'], { encoding: 'utf8', timeout: 3000 });
    for (const line of out.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (trimmed) push(trimmed);
    }
  } catch {
    // blender not on PATH
  }

  return candidates.filter((p) => {
    try {
      return fs.existsSync(p) && fs.statSync(p).isFile();
    } catch {
      return false;
    }
  });
}

export function probeBlenderVersion(exe) {
  if (!exe) return null;
  try {
    const out = execFileSync(exe, ['--version'], { encoding: 'utf8', timeout: 5000 });
    const first = out.split(/\r?\n/)[0]?.trim();
    return first || null;
  } catch {
    return null;
  }
}

export function resolveBlenderExe(overrideExe = null) {
  if (overrideExe) {
    const hit = resolveExistingFile([overrideExe]);
    if (!hit) throw new Error(`Blender executable not found: ${overrideExe}`);
    return hit;
  }
  const found = detectBlenderCandidates();
  if (!found.length) {
    throw new Error('No Blender executable found. Set AGY_BLENDER_EXE or pass exe explicitly.');
  }
  return found[0];
}

export function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function loadConfig() {
  const workDir = path.resolve(
    process.env.AGY_BLENDER_WORKDIR || path.join(PKG_ROOT, 'work')
  );
  const framesDir = ensureDir(path.join(workDir, 'frames'));
  const tmpDir = ensureDir(path.join(workDir, 'tmp'));
  const snapshotsDir = ensureDir(path.join(workDir, 'snapshots'));

  return {
    version: PLUGIN_VERSION,
    pkgRoot: PKG_ROOT,
    addonPath: path.join(PKG_ROOT, 'addon', 'agy_blender_bridge.py'),
    workerPyPath: path.join(PKG_ROOT, 'server', 'worker.py'),
    workDir,
    framesDir,
    tmpDir,
    snapshotsDir,
    addonHost: process.env.AGY_BLENDER_ADDON_HOST || '127.0.0.1',
    addonPort: Number(process.env.AGY_BLENDER_ADDON_PORT || 29876),
    httpHost: '127.0.0.1',
    httpPort: Number(process.env.AGY_BLENDER_HTTP_PORT || 29877),
    workerBasePort: Number(process.env.AGY_BLENDER_WORKER_PORT || 29879),
    workerTtlMs: Number(process.env.AGY_WORKER_TTL_MS ?? 900000),
    hostname: os.hostname(),
  };
}

export const CFG = loadConfig();
