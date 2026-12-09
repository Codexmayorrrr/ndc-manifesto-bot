#!/usr/bin/env node
/**
 * Standalone Node ESM pre-warm script (zero external npm dependencies).
 *
 * Reads ./data/top_100_faqs.json, computes question embeddings via
 * GEMINI_API_BASE_URL or Gemini / Vertex AI embedding endpoints,
 * upserts vectors + Q&A metadata into Upstash Vector (UPSTASH_VECTOR_REST_URL),
 * and optionally triggers POST /api/internal/refresh-cache if CRON_SECRET and
 * APP_URL are provided.
 */

import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');

function loadEnvMap() {
  const fileVars = {};
  for (const envName of ['.env', '.env.local']) {
    const fullPath = path.join(ROOT_DIR, envName);
    if (!fs.existsSync(fullPath)) continue;
    const lines = fs.readFileSync(fullPath, 'utf8').split(/\r?\n/);
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const eq = trimmed.indexOf('=');
      if (eq === -1) continue;
      const key = trimmed.slice(0, eq).trim();
      const val = trimmed.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '');
      fileVars[key] = val;
    }
  }
  return fileVars;
}

const FILE_ENV = loadEnvMap();

function getEnv(key, fallback = '') {
  const v = process.env[key] ?? FILE_ENV[key] ?? fallback;
  return typeof v === 'string' ? v.trim() : fallback;
}

function parseArgs(argv) {
  const opts = {
    dryRun: false,
    clearStale: true,
    batchSize: 25,
    faqFile: path.join(ROOT_DIR, 'data', 'top_100_faqs.json'),
    forceRefresh: false,
  };
  for (const arg of argv) {
    if (arg === '--dry-run') opts.dryRun = true;
    else if (arg === '--no-clear') opts.clearStale = false;
    else if (arg === '--clear') opts.clearStale = true;
    else if (arg === '--force-refresh') opts.forceRefresh = true;
    else if (arg.startsWith('--batch-size=')) {
      const n = Number(arg.split('=')[1]);
      if (Number.isInteger(n) && n > 0 && n <= 100) opts.batchSize = n;
    } else if (arg.startsWith('--file=')) {
      opts.faqFile = path.resolve(arg.split('=')[1]);
    }
  }
  return opts;
}

async function getVertexAccessToken() {
  const envToken = getEnv('GOOGLE_ACCESS_TOKEN') || getEnv('ACCESS_TOKEN');
  if (envToken) return envToken;

  // Try GCE/Cloud Run metadata server first
  try {
    const metaRes = await fetch(
      'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token',
      {
        headers: { 'Metadata-Flavor': 'Google' },
        signal: AbortSignal.timeout(1500),
      }
    );
    if (metaRes.ok) {
      const metaJson = await metaRes.json();
      if (metaJson?.access_token) return metaJson.access_token;
    }
  } catch {
    // Not on GCE/Cloud Run metadata environment
  }

  // Fallback to gcloud CLI if available locally
  try {
    const token = execSync('gcloud auth print-access-token', {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    if (token) return token;
  } catch {
    // gcloud unavailable
  }

  return '';
}

async function fetchJsonWithRetry(url, init, retries = 3) {
  let lastErr;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await fetch(url, init);
      const raw = await res.text();
      let data = null;
      try {
        data = raw ? JSON.parse(raw) : null;
      } catch {
        data = raw;
      }
      if (res.ok) {
        return data;
      }
      const retryable = res.status === 429 || res.status >= 500;
      const errMsg = `HTTP ${res.status} from ${url}: ${typeof data === 'string' ? data.slice(0, 200) : JSON.stringify(data).slice(0, 200)}`;
      if (!retryable || attempt === retries) {
        throw new Error(errMsg);
      }
      lastErr = new Error(errMsg);
    } catch (err) {
      lastErr = err;
      if (attempt === retries) throw err;
    }
    const backoffMs = Math.min(2000, 150 * Math.pow(2, attempt)) + Math.floor(Math.random() * 100);
    await new Promise((r) => setTimeout(r, backoffMs));
  }
  throw lastErr;
}

async function embedBatch(texts, config) {
  const { customBaseUrl, apiKey, embedModel, useVertex, project, location, vertexToken } = config;

  // 1. Custom base URL (e.g. local HTTP mock or proxy) or Gemini Developer API
  if (customBaseUrl || (!useVertex && apiKey)) {
    const base = customBaseUrl || 'https://generativelanguage.googleapis.com';
    const headers = {
      'Content-Type': 'application/json',
      ...(apiKey ? { 'x-goog-api-key': apiKey } : {}),
      ...(customBaseUrl ? { 'x-vertex-region': location } : {}),
    };

    try {
      const batchUrl = `${base}/v1beta/models/${encodeURIComponent(embedModel)}:batchEmbedContents`;
      const payload = await fetchJsonWithRetry(batchUrl, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          requests: texts.map((text) => ({
            model: `models/${embedModel}`,
            content: { parts: [{ text }] },
          })),
        }),
        signal: AbortSignal.timeout(20_000),
      });
      if (Array.isArray(payload?.embeddings) && payload.embeddings.length === texts.length) {
        return payload.embeddings.map((e) => e.values);
      }
    } catch (batchErr) {
      // Fallback to sequential :embedContent if custom server doesn't implement :batchEmbedContents
      if (!customBaseUrl) throw batchErr;
    }

    const singleUrl = `${base}/v1beta/models/${encodeURIComponent(embedModel)}:embedContent`;
    const vectors = [];
    for (const text of texts) {
      const payload = await fetchJsonWithRetry(singleUrl, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model: `models/${embedModel}`,
          content: { parts: [{ text }] },
        }),
        signal: AbortSignal.timeout(15_000),
      });
      const vec = payload?.embedding?.values ?? payload?.embeddings?.[0]?.values;
      if (!Array.isArray(vec) || vec.length === 0) {
        throw new Error(`Empty embedding returned from ${singleUrl}`);
      }
      vectors.push(vec);
    }
    return vectors;
  }

  // 2. Vertex AI Publisher Model :predict endpoint
  if (useVertex) {
    if (!project) {
      throw new Error('GOOGLE_CLOUD_PROJECT is required when GOOGLE_GENAI_USE_VERTEXAI=true.');
    }
    if (!vertexToken) {
      throw new Error(
        'Could not obtain Vertex AI access token (set GOOGLE_ACCESS_TOKEN, run on GCP, or authenticate gcloud).'
      );
    }
    const vertexUrl = `https://${location}-aiplatform.googleapis.com/v1/projects/${encodeURIComponent(project)}/locations/${encodeURIComponent(location)}/publishers/google/models/${encodeURIComponent(embedModel)}:predict`;
    const payload = await fetchJsonWithRetry(vertexUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${vertexToken}`,
      },
      body: JSON.stringify({
        instances: texts.map((content) => ({ content })),
      }),
      signal: AbortSignal.timeout(25_000),
    });

    const predictions = payload?.predictions;
    if (!Array.isArray(predictions) || predictions.length !== texts.length) {
      throw new Error(`Unexpected Vertex :predict response shape from ${vertexUrl}`);
    }
    return predictions.map((p) => {
      const vec = p?.embeddings?.values ?? p?.values;
      if (!Array.isArray(vec) || vec.length === 0) {
        throw new Error('Empty embedding vector in Vertex :predict prediction');
      }
      return vec;
    });
  }

  throw new Error(
    'No embedding endpoint configured. Set GEMINI_API_BASE_URL, GEMINI_API_KEY, or GOOGLE_GENAI_USE_VERTEXAI=true + GOOGLE_CLOUD_PROJECT.'
  );
}

async function resetUpstashVectors(vectorUrl, vectorToken) {
  const cleanUrl = vectorUrl.replace(/\/+$/, '');
  return fetchJsonWithRetry(`${cleanUrl}/reset`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${vectorToken || 'mock-token'}`,
    },
    signal: AbortSignal.timeout(15_000),
  });
}

async function upsertUpstashVectors(records, vectorUrl, vectorToken) {
  const cleanUrl = vectorUrl.replace(/\/+$/, '');
  const payload = await fetchJsonWithRetry(`${cleanUrl}/upsert`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${vectorToken || 'mock-token'}`,
    },
    body: JSON.stringify(records),
    signal: AbortSignal.timeout(20_000),
  });
  return payload;
}

async function triggerRefreshCache(appUrl, cronSecret, force) {
  const cleanAppUrl = appUrl.replace(/\/+$/, '');
  const endpoint = `${cleanAppUrl}/api/internal/refresh-cache${force ? '?force=true' : ''}`;
  return fetchJsonWithRetry(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-cron-secret': cronSecret,
      Authorization: `Bearer ${cronSecret}`,
    },
    body: JSON.stringify({ force }),
    signal: AbortSignal.timeout(30_000),
  });
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(opts.faqFile)) {
    throw new Error(`FAQ file not found: ${opts.faqFile}`);
  }

  const parsed = JSON.parse(fs.readFileSync(opts.faqFile, 'utf8'));
  const faqs = Array.isArray(parsed) ? parsed : parsed?.faqs;
  if (!Array.isArray(faqs) || faqs.length === 0) {
    throw new Error(`No FAQs found in ${opts.faqFile}`);
  }

  const customBaseUrl = getEnv('GEMINI_API_BASE_URL').replace(/\/+$/, '');
  const apiKey = getEnv('GEMINI_API_KEY') || getEnv('GOOGLE_API_KEY');
  const embedModel = getEnv('GEMINI_EMBED_MODEL', 'gemini-embedding-001');
  const project = getEnv('GOOGLE_CLOUD_PROJECT');
  const location =
    getEnv('GOOGLE_CLOUD_LOCATION') ||
    getEnv('VERTEX_REGIONS', 'us-central1').split(',')[0].trim() ||
    'us-central1';
  const explicitVertex = getEnv('GOOGLE_GENAI_USE_VERTEXAI').toLowerCase();
  const useVertex =
    explicitVertex === 'true' ||
    (explicitVertex !== 'false' && Boolean(project) && !apiKey && !customBaseUrl);

  const vectorUrl = getEnv('UPSTASH_VECTOR_REST_URL').replace(/\/+$/, '');
  const vectorToken = getEnv('UPSTASH_VECTOR_REST_TOKEN');
  const appUrl = getEnv('APP_URL').replace(/\/+$/, '');
  const cronSecret = getEnv('CRON_SECRET');

  console.log(`[prewarm] Loaded ${faqs.length} FAQs from ${opts.faqFile}`);
  console.log(
    `[prewarm] Embedding target: ${
      customBaseUrl
        ? `custom=${customBaseUrl}`
        : useVertex
          ? `vertex=${location}/${project}`
          : 'gemini-api'
    } (model=${embedModel})`
  );

  if (opts.dryRun) {
    console.log(
      `[prewarm] Dry run complete. Would embed and upsert ${faqs.length} FAQs in batches of ${opts.batchSize} to ${vectorUrl || '(UPSTASH_VECTOR_REST_URL unset)'}.`
    );
    if (appUrl && cronSecret) {
      console.log(`[prewarm] Would trigger POST ${appUrl}/api/internal/refresh-cache`);
    }
    return;
  }

  if (!vectorUrl) {
    throw new Error('UPSTASH_VECTOR_REST_URL is required.');
  }
  if (!vectorToken && !vectorUrl.startsWith('http://')) {
    throw new Error('UPSTASH_VECTOR_REST_TOKEN is required for non-local Upstash Vector URLs.');
  }

  const vertexToken = useVertex && !customBaseUrl ? await getVertexAccessToken() : '';
  const embedConfig = {
    customBaseUrl,
    apiKey,
    embedModel,
    useVertex,
    project,
    location,
    vertexToken,
  };

  if (opts.clearStale) {
    console.log(`[prewarm] Clearing stale semantic cache entries via POST ${vectorUrl}/reset ...`);
    await resetUpstashVectors(vectorUrl, vectorToken);
  }

  let upserted = 0;
  let vectorDim = 0;

  for (let i = 0; i < faqs.length; i += opts.batchSize) {
    const batch = faqs.slice(i, i + opts.batchSize);
    const questions = batch.map((item) => String(item.question || '').trim());
    const vectors = await embedBatch(questions, embedConfig);

    const records = batch.map((item, idx) => {
      const vec = vectors[idx];
      if (!vectorDim) vectorDim = vec.length;
      return {
        id: String(item.id),
        vector: vec,
        metadata: {
          id: String(item.id),
          category: String(item.category || ''),
          pillar: item.pillar !== null && item.pillar !== undefined ? String(item.pillar) : String(item.category || 'general'),
          question: String(item.question || ''),
          answer: String(item.answer || ''),
          citations: Array.isArray(item.citations) ? item.citations : [],
          pages: Array.isArray(item.pages) ? item.pages : [],
          cacheVersion: 'v2-vision',
          grounded: true,
        },
      };
    });

    await upsertUpstashVectors(records, vectorUrl, vectorToken);
    upserted += records.length;
    console.log(`[prewarm] Upserted ${upserted}/${faqs.length} vectors (dim=${vectorDim})`);
  }

  if (appUrl && cronSecret) {
    console.log(`[prewarm] Triggering POST ${appUrl}/api/internal/refresh-cache ...`);
    const refreshResult = await triggerRefreshCache(appUrl, cronSecret, opts.forceRefresh);
    console.log('[prewarm] Context cache refresh response:', JSON.stringify(refreshResult));
  } else {
    console.log(
      '[prewarm] Skipping /api/internal/refresh-cache (provide both APP_URL and CRON_SECRET to trigger).'
    );
  }

  console.log(`[prewarm] Done! Successfully pre-warmed ${upserted} FAQ vectors.`);
}

main().catch((err) => {
  console.error('[prewarm] Failed:', err instanceof Error ? err.message : err);
  process.exit(1);
});
