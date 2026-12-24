import net from 'node:net';

export function probeTcp(host, port, timeoutMs = 400) {
  return new Promise((resolve) => {
    const sock = new net.Socket();
    let settled = false;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      try { sock.destroy(); } catch { /* ignore */ }
      resolve(ok);
    };
    sock.setTimeout(timeoutMs);
    sock.once('connect', () => finish(true));
    sock.once('timeout', () => finish(false));
    sock.once('error', () => finish(false));
    sock.connect(port, host);
  });
}

export async function findFreePort(host = '127.0.0.1', startPort = 29879, maxSpan = 100) {
  for (let p = startPort; p < startPort + maxSpan; p++) {
    const inUse = await probeTcp(host, p, 150);
    if (!inUse) {
      const canBind = await new Promise((resolve) => {
        const srv = net.createServer();
        srv.unref();
        srv.once('error', () => resolve(false));
        srv.listen(p, host, () => {
          srv.close(() => resolve(true));
        });
      });
      if (canBind) return p;
    }
  }
  throw new Error(`No free TCP port found in range ${startPort}..${startPort + maxSpan - 1}`);
}

let reqSeq = 0;

/**
 * Send one newline-delimited JSON command over TCP and wait for the matching JSON reply.
 */
export function sendTcpJson(host, port, payload, timeoutMs = 30000) {
  return new Promise((resolve, reject) => {
    const sock = new net.Socket();
    let settled = false;
    let buf = '';
    const timer = setTimeout(() => {
      done(new Error(`TCP request timed out after ${timeoutMs}ms (${host}:${port})`));
    }, timeoutMs);

    const done = (err, data) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try { sock.destroy(); } catch { /* ignore */ }
      if (err) reject(err);
      else resolve(data);
    };

    sock.once('error', (err) => done(err));
    sock.connect(port, host, () => {
      try {
        sock.write(JSON.stringify(payload) + '\n', 'utf8');
      } catch (err) {
        done(err);
      }
    });

    sock.on('data', (chunk) => {
      buf += chunk.toString('utf8');
      const nl = buf.indexOf('\n');
      if (nl >= 0) {
        const line = buf.slice(0, nl).trim();
        try {
          const parsed = JSON.parse(line);
          done(null, parsed);
        } catch (err) {
          done(new Error(`Invalid JSON reply from ${host}:${port}: ${err.message}; raw=${line.slice(0, 200)}`));
        }
      } else {
        // Fallback for non-newline-terminated single JSON payload
        try {
          const parsed = JSON.parse(buf);
          done(null, parsed);
        } catch {
          // keep buffering
        }
      }
    });

    sock.once('end', () => {
      if (!settled && buf.trim()) {
        try {
          done(null, JSON.parse(buf.trim()));
        } catch (err) {
          done(new Error(`Connection closed with partial JSON: ${err.message}`));
        }
      } else if (!settled) {
        done(new Error(`Connection closed without response (${host}:${port})`));
      }
    });
  });
}

export async function callGuiAddon(host, port, command, params = {}, timeoutMs = 30000) {
  const id = ++reqSeq;
  const resp = await sendTcpJson(host, port, { id, type: command, command, params }, timeoutMs);
  if (resp && resp.status === 'error') {
    const err = new Error(resp.message || `Addon command ${command} failed`);
    err.code = resp.code || 'ADDON_ERROR';
    err.detail = resp.detail || null;
    throw err;
  }
  return resp?.result !== undefined ? resp.result : resp;
}
