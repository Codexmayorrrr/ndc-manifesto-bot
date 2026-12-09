import http from 'node:http';

const keepAliveAgent = new http.Agent({
  keepAlive: true,
  maxSockets: 256,
  maxFreeSockets: 64,
  keepAliveMsecs: 30_000,
});

/**
 * High-throughput pooled node:http JSON POST helper for local http:// REST endpoints,
 * avoiding per-request Web Fetch/Stream allocations under high concurrency.
 */
export function postJsonHttp<T>(
  targetUrl: string,
  headers: Record<string, string>,
  body: unknown,
  timeoutMs: number,
  signal?: AbortSignal
): Promise<{ status: number; data: T }> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError'));
      return;
    }

    const url = new URL(targetUrl);
    const payload = typeof body === 'string' ? body : JSON.stringify(body);
    let settled = false;

    const cleanup = () => {
      if (signal) {
        signal.removeEventListener('abort', onAbort);
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      req.destroy();
      reject(signal?.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError'));
    };

    const req = http.request(
      {
        hostname: url.hostname,
        port: url.port || 80,
        path: `${url.pathname}${url.search}`,
        method: 'POST',
        agent: keepAliveAgent,
        headers: {
          ...headers,
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(payload),
        },
        timeout: timeoutMs,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk: Buffer) => chunks.push(chunk));
        res.on('end', () => {
          if (settled) return;
          settled = true;
          cleanup();
          const text = Buffer.concat(chunks).toString('utf8');
          try {
            const data = (text ? JSON.parse(text) : null) as T;
            resolve({ status: res.statusCode ?? 200, data });
          } catch (err) {
            reject(err);
          }
        });
        res.on('error', (err) => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(err);
        });
      }
    );

    req.on('timeout', () => {
      if (settled) return;
      settled = true;
      cleanup();
      req.destroy(new Error(`HTTP POST timeout after ${timeoutMs}ms`));
    });

    req.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });

    if (signal) {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    req.end(payload);
  });
}
