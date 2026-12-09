import http from 'node:http';
import next from 'next';
import {
  handleChatPipeline,
  handleFaqsRequest,
  handleHealthRequest,
  handleManifestoPageRequest,
  handleRefreshCacheRequest,
} from '../lib/chat-service';
import { warmRetriever } from '../lib/retriever';

const PORT = Number(process.env.PORT || 8080);
const HOSTNAME = process.env.HOSTNAME || '0.0.0.0';

function readRequestBody(req: http.IncomingMessage, maxBytes = 128 * 1024): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    req.on('data', (chunk: Buffer) => {
      size += chunk.length;
      if (size > maxBytes) {
        reject(new Error('Payload too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function createHeaderGetter(req: http.IncomingMessage) {
  return (name: string): string | null => {
    const val = req.headers[name.toLowerCase()];
    if (Array.isArray(val)) return val[0] ?? null;
    return typeof val === 'string' ? val : null;
  };
}

function sendJson(
  res: http.ServerResponse,
  status: number,
  headers: Record<string, string>,
  body: unknown
): void {
  if (res.writableEnded || res.destroyed) return;
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': String(Buffer.byteLength(payload)),
    ...headers,
  });
  res.end(payload);
}

async function handleApiRequest(req: http.IncomingMessage, res: http.ServerResponse, url: URL): Promise<void> {
  const pathname = url.pathname;
  const getHeader = createHeaderGetter(req);

  if (pathname === '/api/health' && req.method === 'GET') {
    const result = await handleHealthRequest();
    sendJson(res, result.status, result.headers, result.body);
    return;
  }

  if (pathname === '/api/faqs' && req.method === 'GET') {
    const result = await handleFaqsRequest(url.searchParams);
    sendJson(res, result.status, result.headers, result.body);
    return;
  }

  if (pathname === '/api/manifesto' && req.method === 'GET') {
    const result = await handleManifestoPageRequest(url.searchParams);
    sendJson(res, result.status, result.headers, result.body);
    return;
  }

  if (pathname === '/api/internal/refresh-cache' && req.method === 'POST') {
    let body: unknown;
    try {
      const raw = await readRequestBody(req);
      if (raw.trim()) body = JSON.parse(raw);
    } catch {
      // Ignore malformed/empty body on cron call
    }
    const result = await handleRefreshCacheRequest({
      getHeader,
      forceQuery: url.searchParams.get('force') === 'true',
      body,
    });
    sendJson(res, result.status, result.headers, result.body);
    return;
  }

  if (pathname === '/api/chat' && req.method === 'POST') {
    const abortController = new AbortController();
    let clientClosed = false;
    let streamCancel: (() => void) | null = null;

    const onClose = () => {
      if (!res.writableEnded && !clientClosed) {
        clientClosed = true;
        abortController.abort(new DOMException('Client disconnected', 'AbortError'));
        if (streamCancel) {
          streamCancel();
        }
      }
    };
    res.on('close', onClose);

    let rawBody: unknown;
    let parseError = false;
    try {
      const rawText = await readRequestBody(req);
      rawBody = rawText ? JSON.parse(rawText) : {};
    } catch {
      parseError = true;
    }

    try {
      const outcome = await handleChatPipeline({
        getHeader,
        rawBody,
        parseError,
        signal: abortController.signal,
      });

      if (clientClosed || res.destroyed) {
        if (outcome.kind === 'sse-stream') outcome.cancel();
        return;
      }

      if (outcome.kind === 'json') {
        sendJson(res, outcome.status, outcome.headers, outcome.body);
        return;
      }

      if (outcome.kind === 'sse-buffer') {
        res.writeHead(outcome.status, {
          ...outcome.headers,
          'Content-Length': String(Buffer.byteLength(outcome.ssePayload)),
        });
        res.end(outcome.ssePayload);
        return;
      }

      streamCancel = outcome.cancel;
      res.writeHead(outcome.status, outcome.headers);
      if (typeof res.flushHeaders === 'function') {
        res.flushHeaders();
      }

      await outcome.runStream(
        (chunk) => {
          if (!clientClosed && !res.writableEnded && !res.destroyed) {
            res.write(chunk);
          }
        },
        () => {
          if (!res.writableEnded && !res.destroyed) {
            res.end();
          }
        },
        () => clientClosed || res.writableEnded || res.destroyed
      );
    } finally {
      res.off('close', onClose);
    }
    return;
  }

  sendJson(res, 405, {}, { error: `Method ${req.method} not allowed for ${pathname}` });
}

async function start(): Promise<void> {
  const dir = process.cwd();
  const nextApp = next({
    dev: false,
    dir,
    hostname: HOSTNAME,
    port: PORT,
  });

  const [, warmStats] = await Promise.all([nextApp.prepare(), warmRetriever()]);
  console.log('[api-gateway] Hybrid retriever ready:', warmStats);
  const nextHandler = nextApp.getRequestHandler();

  const server = http.createServer((req, res) => {
    const rawUrl = req.url || '/';
    if (
      rawUrl === '/api/health' ||
      rawUrl.startsWith('/api/health?') ||
      rawUrl === '/api/faqs' ||
      rawUrl.startsWith('/api/faqs?') ||
      rawUrl === '/api/manifesto' ||
      rawUrl.startsWith('/api/manifesto?') ||
      rawUrl === '/api/chat' ||
      rawUrl.startsWith('/api/chat?') ||
      rawUrl === '/api/internal/refresh-cache' ||
      rawUrl.startsWith('/api/internal/refresh-cache?')
    ) {
      const url = new URL(rawUrl, `http://${req.headers.host || '127.0.0.1'}`);
      handleApiRequest(req, res, url).catch((err) => {
        console.error('[api-gateway] unhandled API error:', err);
        if (!res.headersSent) {
          sendJson(res, 500, {}, { error: 'Internal server error' });
        } else if (!res.writableEnded) {
          res.end();
        }
      });
      return;
    }

    void nextHandler(req, res);
  });

  // High-concurrency keep-alive & TCP listen backlog tuning
  server.keepAliveTimeout = 65_000;
  server.headersTimeout = 66_000;
  server.maxRequestsPerSocket = 0;

  server.listen(PORT, HOSTNAME, 2048, () => {
    console.log(`[api-gateway] NDC Manifesto Bot listening on http://${HOSTNAME}:${PORT}`);
  });

  const shutdown = () => {
    server.close(() => process.exit(0));
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

start().catch((err) => {
  console.error('[api-gateway] failed to start:', err);
  process.exit(1);
});
