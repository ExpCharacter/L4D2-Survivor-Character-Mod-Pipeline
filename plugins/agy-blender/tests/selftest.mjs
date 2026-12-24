import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const MCP_PATH = path.join(ROOT, 'server', 'mcp.mjs');

const proc = spawn(process.execPath, [MCP_PATH], {
  stdio: ['pipe', 'pipe', 'pipe'],
  env: { ...process.env },
});

let buf = '';
const pending = new Map();
let seq = 0;

proc.stdout.on('data', (chunk) => {
  buf += chunk.toString('utf8');
  while (true) {
    const idx = buf.indexOf('\n');
    if (idx < 0) break;
    const line = buf.slice(0, idx).trim();
    buf = buf.slice(idx + 1);
    if (!line) continue;
    const msg = JSON.parse(line);
    const waiter = pending.get(msg.id);
    if (waiter) {
      pending.delete(msg.id);
      waiter.resolve(msg);
    }
  }
});

let stderrLog = '';
proc.stderr.on('data', (c) => { stderrLog += c.toString('utf8'); });

function rpc(method, params = undefined, timeoutMs = 45000) {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error(`Timeout waiting for ${method} (id=${id}). stderr=${stderrLog}`));
    }, timeoutMs);
    pending.set(id, {
      resolve: (msg) => {
        clearTimeout(timer);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      },
    });
    const req = { jsonrpc: '2.0', id, method };
    if (params !== undefined) req.params = params;
    proc.stdin.write(JSON.stringify(req) + '\n');
  });
}

function parseCallResult(res) {
  assert.ok(!res.isError, `Tool call returned error: ${JSON.stringify(res)}`);
  const textBlock = res.content.find((c) => c.type === 'text');
  const images = res.content.filter((c) => c.type === 'image');
  return { data: JSON.parse(textBlock.text), images };
}

async function main() {
  try {
    const init = await rpc('initialize', {
      protocolVersion: '2025-06-18',
      capabilities: {},
      clientInfo: { name: 'agy-blender-selftest', version: '1.0' },
    });
    assert.equal(init.serverInfo.name, 'agy-blender');
    proc.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');

    const { tools } = await rpc('tools/list');
    assert.equal(tools.length, 9, `Expected 9 tools, got ${tools.length}`);
    console.log('[1/7] MCP initialize + 9 tools verified.');

    const st = parseCallResult(await rpc('tools/call', { name: 'blender_status', arguments: { op: 'status' } }));
    assert.equal(st.data.ok, true);
    assert.ok(st.data.blender.length >= 1, 'Expected at least one Blender binary');
    console.log('[2/7] blender_status OK:', st.data.blender.map((b) => b.version));

    const session = 'selftest_session';
    try {
      const started = parseCallResult(await rpc('tools/call', {
        name: 'blender_worker',
        arguments: { op: 'start', name: session, engine: 'keep' },
      }));
      assert.equal(started.data.ok, true);
      console.log('[3/7] Worker started:', started.data.blender, 'pid=', started.data.pid);

      const doRes = parseCallResult(await rpc('tools/call', {
        name: 'blender_do',
        arguments: {
          session,
          code: 'bpy.ops.mesh.primitive_monkey_add(size=1.5, location=(0,0,1)); print("HEADLESS " + __import__("json").dumps({"objs": len(bpy.data.objects)}))',
          see: true,
          see_spec: { from: [3, -3, 2], look_at: [0, 0, 1], view_mode: 'eevee', width: 320, height: 180 },
        },
      }));
      assert.equal(doRes.data.ok, true);
      assert.equal(doRes.data.exec.result.objs >= 1, true);
      assert.equal(doRes.images.length, 1);
      assert.ok(fs.existsSync(doRes.data.see.path));
      console.log('[4/7] blender_do + EEVEE see OK, bytes=', doRes.data.see.bytes);

      const foRes = parseCallResult(await rpc('tools/call', {
        name: 'blender_see',
        arguments: { session, from: [3, -3, 2], look_at: [0, 0, 1], view_mode: 'face_orientation', width: 320, height: 180 },
      }));
      assert.equal(foRes.data.ok, true);
      assert.equal(foRes.images.length, 1);
      console.log('[5/7] face_orientation render OK');

      const insp = parseCallResult(await rpc('tools/call', {
        name: 'blender_inspect',
        arguments: { session, target: 'node_type', name: 'ShaderNodeMix', property_overrides: { data_type: 'RGBA' } },
      }));
      assert.equal(insp.data.ok, true);
      assert.ok(insp.data.data.inputs.some((s) => s.identifier === 'A_Color' && s.type === 'RGBA'));

      const watchRes = parseCallResult(await rpc('tools/call', {
        name: 'blender_watch',
        arguments: {
          session,
          orbit: { center: [0, 0, 1], radius: 3.0, z: 2.0, count: 3, start_deg: -60, end_deg: 60 },
          view_mode: 'workbench',
          width: 240,
          height: 160,
        },
      }));
      assert.equal(watchRes.data.ok, true);
      assert.equal(watchRes.data.distinct, 3);
      assert.equal(watchRes.images.length, 3);
      console.log('[6/7] blender_inspect + blender_watch orbit OK (distinct=3)');
    } finally {
      await rpc('tools/call', { name: 'blender_worker', arguments: { op: 'stop', name: session } });
    }

    await rpc('tools/call', { name: 'blender_status', arguments: { op: 'stop_daemon' } });
    console.log('[7/7] Cleanup & daemon stop OK. ALL TESTS PASSED.');
  } finally {
    proc.stdin.end();
    proc.kill();
  }
}

await main();
