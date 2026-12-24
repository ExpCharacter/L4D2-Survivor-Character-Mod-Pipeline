import fs from 'node:fs';
import { callDaemon } from './daemon.mjs';

const [, , cmd, rawArg] = process.argv;

const ENDPOINTS = {
  status: '/status',
  doctor: '/doctor',
  launch: '/launch',
  stop_daemon: '/stop-daemon',
  worker: '/worker',
  do: '/do',
  see: '/see',
  watch: '/watch',
  inspect: '/inspect',
  cmd: '/cmd',
  headless: '/headless',
  txn: '/txn',
};

if (!cmd || !ENDPOINTS[cmd]) {
  console.error('Usage: node cli.mjs <status|doctor|launch|stop_daemon|worker|do|see|watch|inspect|cmd|headless|txn> [json_or_@file]');
  process.exit(2);
}

let payload = {};
if (rawArg) {
  const txt = rawArg.startsWith('@') ? fs.readFileSync(rawArg.slice(1), 'utf8') : rawArg;
  payload = JSON.parse(txt);
}

function stripB64(v) {
  if (!v || typeof v !== 'object') return v;
  if (Array.isArray(v)) return v.map(stripB64);
  const out = {};
  for (const [k, val] of Object.entries(v)) {
    if (k === 'png_b64') continue;
    out[k] = stripB64(val);
  }
  return out;
}

try {
  const res = await callDaemon(ENDPOINTS[cmd], payload, Number(payload.timeout_ms || 150000) + 10000);
  console.log(JSON.stringify(stripB64(res), null, 2));
} catch (err) {
  console.error(JSON.stringify({ ok: false, error: err?.message || String(err) }, null, 2));
  process.exit(1);
}
