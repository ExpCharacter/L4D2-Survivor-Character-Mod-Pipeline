import { createInterface } from 'node:readline';
import { PLUGIN_VERSION } from './config.mjs';
import { callDaemon } from './daemon.mjs';

const stdoutWrite = process.stdout.write.bind(process.stdout);
console.log = console.info = (...args) => console.error(...args);

function reply(id, result) {
  stdoutWrite(JSON.stringify({ jsonrpc: '2.0', id, result }) + '\n');
}

function protocolError(id, code, message) {
  stdoutWrite(JSON.stringify({ jsonrpc: '2.0', id, error: { code, message } }) + '\n');
}

function extractImagesAndStrip(obj, images = []) {
  if (!obj || typeof obj !== 'object') return obj;
  if (Array.isArray(obj)) {
    return obj.map((item) => extractImagesAndStrip(item, images));
  }
  const clone = {};
  for (const [k, v] of Object.entries(obj)) {
    if (k === 'png_b64' && typeof v === 'string' && v.length > 24) {
      images.push({ type: 'image', mimeType: 'image/png', data: v });
      continue;
    }
    clone[k] = extractImagesAndStrip(v, images);
  }
  return clone;
}

const TOOLS = [
  {
    name: 'blender_status',
    description: 'Check agy-blender status, installed Blender executables, active headless worker sessions, or launch GUI Blender.',
    inputSchema: {
      type: 'object',
      properties: {
        op: { type: 'string', enum: ['status', 'doctor', 'launch', 'stop_daemon'], default: 'status' },
        file: { type: 'string', description: 'Optional .blend file to open when op="launch"' },
        exe: { type: 'string', description: 'Optional Blender executable override' },
        force: { type: 'boolean', description: 'Force relaunch GUI when op="launch"' },
        wait_ms: { type: 'number', description: 'Startup wait timeout in ms' },
      },
    },
    async run(args) {
      const op = args.op || 'status';
      if (op === 'status') return await callDaemon('/status', {});
      if (op === 'doctor') return await callDaemon('/doctor', {});
      if (op === 'launch') return await callDaemon('/launch', args, Number(args.wait_ms || 18000) + 5000);
      if (op === 'stop_daemon') return await callDaemon('/stop-daemon', {});
      throw new Error(`Unknown blender_status op: ${op}`);
    },
  },
  {
    name: 'blender_worker',
    description: 'Manage persistent headless Blender worker sessions (start, open, exec, see, watch, reset, status, stop, list).',
    inputSchema: {
      type: 'object',
      properties: {
        op: { type: 'string', enum: ['start', 'open', 'exec', 'see', 'watch', 'reset', 'status', 'stop', 'list'], default: 'list' },
        name: { type: 'string', description: 'Session name (default: "default")' },
        file: { type: 'string', description: 'Optional .blend file path to load' },
        exe: { type: 'string', description: 'Optional Blender executable path' },
        engine: { type: 'string', enum: ['keep', 'workbench', 'eevee', 'cycles'], default: 'keep' },
        code: { type: 'string', description: 'Python code when op="exec"' },
        timeout_ms: { type: 'number' },
      },
    },
    async run(args) {
      return await callDaemon('/worker', args, Number(args.timeout_ms || 120000) + 5000);
    },
  },
  {
    name: 'blender_do',
    description: 'Execute Python code inside a persistent Blender session (or GUI addon) with shared kernel K, optionally capturing a frame.',
    inputSchema: {
      type: 'object',
      required: ['code'],
      properties: {
        code: { type: 'string', description: 'Python code to execute in Blender' },
        session: { type: 'string', description: 'Headless worker session name (auto-routes if omitted)' },
        file: { type: 'string', description: 'Optional .blend file when auto-starting a worker' },
        see: { type: 'boolean', description: 'Capture a diagnostic render after running code' },
        see_spec: { type: 'object', description: 'Options forwarded to blender_see when see=true' },
        target: { type: 'string', enum: ['auto', 'gui', 'worker'] },
        auto: { type: 'boolean', default: true },
        timeout_ms: { type: 'number' },
      },
    },
    async run(args) {
      return await callDaemon('/do', args, Number(args.timeout_ms || 120000) + 5000);
    },
  },
  {
    name: 'blender_see',
    description: 'Capture a frame from a custom camera viewpoint without modifying scene cameras or user viewport. Supports workbench, texture, eevee, backface, and face_orientation modes plus temporary test_lights.',
    inputSchema: {
      type: 'object',
      properties: {
        session: { type: 'string', description: 'Headless worker session name' },
        file: { type: 'string', description: 'Optional .blend file when auto-starting a worker' },
        from: { type: 'array', items: { type: 'number' }, description: 'Camera world position [x,y,z]' },
        look_at: { type: 'array', items: { type: 'number' }, description: 'Look-at target [x,y,z]' },
        view_mode: { type: 'string', enum: ['workbench', 'texture', 'eevee', 'material', 'backface', 'face_orientation', 'cycles'], default: 'workbench' },
        lens: { type: 'number', default: 50 },
        ortho: { type: 'boolean', default: false },
        ortho_scale: { type: 'number', default: 2.5 },
        width: { type: 'number', default: 640 },
        height: { type: 'number', default: 360 },
        samples: { type: 'number', default: 32 },
        backface_culling: { type: 'boolean' },
        shading_light: { type: 'string', enum: ['STUDIO', 'FLAT', 'MATCAP'] },
        color_type: { type: 'string', enum: ['TEXTURE', 'MATERIAL', 'SINGLE', 'OBJECT', 'RANDOM'] },
        only_objects: { type: 'array', items: { type: 'string' } },
        hide_objects: { type: 'array', items: { type: 'string' } },
        test_lights: { type: 'array', items: { type: 'object' }, description: 'Temporary lights removed immediately after capture' },
        world_strength: { type: 'number', description: 'Temporary world background strength during capture' },
        transparent: { type: 'boolean', default: false },
        save_path: { type: 'string' },
        timeout_ms: { type: 'number' },
      },
    },
    async run(args) {
      return await callDaemon('/see', args, Number(args.timeout_ms || 60000) + 5000);
    },
  },
  {
    name: 'blender_watch',
    description: 'Capture a multi-frame sequence (camera orbit, explicit cameras list, or animation frames) and compute MD5 + inter-frame pixel diffs to detect motion or shading flicker.',
    inputSchema: {
      type: 'object',
      properties: {
        session: { type: 'string' },
        file: { type: 'string' },
        code: { type: 'string', description: 'Optional setup code executed before sampling' },
        orbit: { type: 'object', description: '{center:[x,y,z], radius, z, count, start_deg, end_deg}' },
        cameras: { type: 'array', items: { type: 'object' }, description: 'List of {name, from, look_at}' },
        frames: { type: 'array', items: { type: 'number' } },
        frame_start: { type: 'number' },
        frame_end: { type: 'number' },
        max_frames: { type: 'number', default: 6 },
        from: { type: 'array', items: { type: 'number' } },
        look_at: { type: 'array', items: { type: 'number' } },
        view_mode: { type: 'string', default: 'eevee' },
        width: { type: 'number', default: 480 },
        height: { type: 'number', default: 270 },
        samples: { type: 'number', default: 16 },
        backface_culling: { type: 'boolean' },
        only_objects: { type: 'array', items: { type: 'string' } },
        hide_objects: { type: 'array', items: { type: 'string' } },
        test_lights: { type: 'array', items: { type: 'object' } },
        world_strength: { type: 'number' },
        timeout_ms: { type: 'number' },
      },
    },
    async run(args) {
      return await callDaemon('/watch', args, Number(args.timeout_ms || 120000) + 5000);
    },
  },
  {
    name: 'blender_inspect',
    description: 'Structured inspection of scene, object geometry/weights, materials & image alpha stats, coplanar overlapping faces, bpy RNA API, or shader/geometry node sockets.',
    inputSchema: {
      type: 'object',
      required: ['target'],
      properties: {
        target: { type: 'string', enum: ['scene', 'object', 'materials', 'coplanar', 'bpy_api', 'node_type'] },
        name: { type: 'string', description: 'Object name, bpy type/op query, or node bl_idname' },
        session: { type: 'string' },
        file: { type: 'string' },
        tol: { type: 'number', default: 0.0001, description: 'Position tolerance for target="coplanar"' },
        property_overrides: { type: 'object', description: 'Property overrides for target="node_type"' },
      },
    },
    async run(args) {
      return await callDaemon('/inspect', args, 60000);
    },
  },
  {
    name: 'blender_cmd',
    description: 'Send a raw command directly to the live GUI Blender Addon (port 29876).',
    inputSchema: {
      type: 'object',
      required: ['command'],
      properties: {
        command: { type: 'string' },
        params: { type: 'object', default: {} },
        timeout_ms: { type: 'number', default: 30000 },
      },
    },
    async run(args) {
      return await callDaemon('/cmd', args, Number(args.timeout_ms || 30000) + 5000);
    },
  },
  {
    name: 'blender_headless',
    description: 'Run an isolated one-shot blender -b process on an optional .blend file, execute code, and optionally render multiple shots.',
    inputSchema: {
      type: 'object',
      properties: {
        file: { type: 'string' },
        code: { type: 'string' },
        shots: { type: 'array', items: { type: 'object' } },
        exe: { type: 'string' },
        factory_startup: { type: 'boolean', default: true },
        timeout_ms: { type: 'number', default: 90000 },
      },
    },
    async run(args) {
      return await callDaemon('/headless', args, Number(args.timeout_ms || 90000) + 10000);
    },
  },
  {
    name: 'blender_txn',
    description: 'Save, list, or restore .blend snapshots for the active headless worker session.',
    inputSchema: {
      type: 'object',
      required: ['op'],
      properties: {
        op: { type: 'string', enum: ['snapshot', 'restore', 'list'] },
        session: { type: 'string' },
        label: { type: 'string' },
        path: { type: 'string' },
      },
    },
    async run(args) {
      return await callDaemon('/txn', args, 60000);
    },
  },
];

const TOOL_MAP = new Map(TOOLS.map((t) => [t.name, t]));
const inFlight = new Map();

async function handleRequest(req) {
  const { id, method, params } = req;
  if (method === 'notifications/cancelled') {
    inFlight.get(params?.requestId)?.abort();
    return;
  }
  if (id == null) return;

  if (method === 'initialize') {
    const supported = ['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25'];
    const pv = supported.includes(params?.protocolVersion) ? params.protocolVersion : supported.at(-1);
    return reply(id, {
      protocolVersion: pv,
      capabilities: { tools: {} },
      serverInfo: { name: 'agy-blender', version: PLUGIN_VERSION },
      instructions:
        'Local Blender bridge (Blender 4.x/5.x). Use blender_status first; use blender_worker + blender_inspect + blender_see + blender_watch for persistent interactive headless inspection and rendering.',
    });
  }
  if (method === 'ping') return reply(id, {});
  if (method === 'tools/list') {
    return reply(id, {
      tools: TOOLS.map((t) => ({
        name: t.name,
        description: t.description,
        inputSchema: t.inputSchema,
      })),
    });
  }
  if (method !== 'tools/call') return protocolError(id, -32601, `Method not found: ${method}`);

  const tool = TOOL_MAP.get(params?.name);
  if (!tool) return protocolError(id, -32602, `Unknown tool: ${params?.name}`);

  const controller = new AbortController();
  inFlight.set(id, controller);
  try {
    const rawResult = await tool.run(params?.arguments || {});
    const images = [];
    const cleaned = extractImagesAndStrip(rawResult, images);
    const content = [{ type: 'text', text: JSON.stringify(cleaned, null, 2) }, ...images];
    reply(id, { content });
  } catch (err) {
    reply(id, {
      isError: true,
      content: [{ type: 'text', text: err?.message || String(err) }],
    });
  } finally {
    inFlight.delete(id);
  }
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  try {
    const req = JSON.parse(line);
    void handleRequest(req).catch((err) => console.error(err));
  } catch {
    protocolError(null, -32700, 'Parse error');
  }
});
rl.on('close', () => {
  for (const c of inFlight.values()) c.abort();
});
