#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');

function loadEnvFallback(key) {
  if (process.env[key]) return process.env[key];
  for (const envFile of ['.env.local', '.env']) {
    const fullPath = path.join(ROOT_DIR, envFile);
    if (!fs.existsSync(fullPath)) continue;
    const lines = fs.readFileSync(fullPath, 'utf8').split(/\r?\n/);
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const eq = trimmed.indexOf('=');
      if (eq === -1) continue;
      const k = trimmed.slice(0, eq).trim();
      if (k === key) {
        return trimmed.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '');
      }
    }
  }
  return '';
}

const BASE_URL = (process.env.BASE_URL || 'http://127.0.0.1:8080').replace(/\/$/, '');
const MOCK_URL = (process.env.MOCK_URL || 'http://127.0.0.1:4010').replace(/\/$/, '');
const CRON_SECRET = loadEnvFallback('CRON_SECRET') || 'replace-with-32-byte-random-secret';

function loadSampleFaqQuestion() {
  const faqPath = path.join(ROOT_DIR, 'data', 'top_100_faqs.json');
  if (fs.existsSync(faqPath)) {
    const parsed = JSON.parse(fs.readFileSync(faqPath, 'utf8'));
    const list = Array.isArray(parsed) ? parsed : (parsed.faqs || []);
    const first = list.find((item) => item && typeof item.question === 'string' && item.question.trim());
    if (first) return first.question;
  }
  return 'What are the key priorities of the NDC 2027-2031 Manifesto for job creation?';
}

function extractReadableText(rawBody) {
  if (!rawBody) return '';
  if (!rawBody.includes('data:')) return rawBody;

  const chunks = [];
  for (const line of rawBody.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed.startsWith('data:')) continue;
    const data = trimmed.slice(5).trim();
    if (!data || data === '[DONE]') continue;
    try {
      const parsed = JSON.parse(data);
      const candidateText = parsed?.candidates?.[0]?.content?.parts?.map((p) => p?.text ?? '').join('');
      if (candidateText) chunks.push(candidateText);
      else if (typeof parsed?.text === 'string') chunks.push(parsed.text);
      else if (typeof parsed?.textDelta === 'string') chunks.push(parsed.textDelta);
      else if (typeof parsed?.delta === 'string') chunks.push(parsed.delta);
      else if (typeof parsed?.token === 'string') chunks.push(parsed.token);
      else if (typeof parsed?.chunk === 'string') chunks.push(parsed.chunk);
      else if (typeof parsed?.content === 'string') chunks.push(parsed.content);
      else if (typeof parsed?.answer === 'string') chunks.push(parsed.answer);
    } catch {
      chunks.push(data);
    }
  }
  return chunks.length > 0 ? chunks.join('') : rawBody;
}

async function getMockStats() {
  const res = await fetch(`${MOCK_URL}/mock/stats`);
  assert.equal(res.status, 200, `Expected 200 from ${MOCK_URL}/mock/stats`);
  return res.json();
}

async function redisCommand(cmdArray) {
  const res = await fetch(`${MOCK_URL}/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(cmdArray),
  });
  assert.equal(res.status, 200, `Mock Redis command ${cmdArray[0]} failed`);
  const data = await res.json();
  return data.result;
}

async function sendChat(messages, ip, extraHeaders = {}) {
  const res = await fetch(`${BASE_URL}/api/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Forwarded-For': ip,
      ...extraHeaders,
    },
    body: JSON.stringify({ messages }),
  });
  const rawBody = await res.text();
  return {
    status: res.status,
    headers: res.headers,
    xCache: (res.headers.get('x-cache') || '').trim().toUpperCase(),
    rawBody,
    text: extractReadableText(rawBody),
  };
}

const results = [];

async function runTest(name, fn) {
  const start = Date.now();
  try {
    const detail = await fn();
    const elapsedMs = Date.now() - start;
    results.push({ name, passed: true, elapsedMs, detail });
    console.log(`PASS [${elapsedMs}ms] ${name}${detail ? ` — ${detail}` : ''}`);
  } catch (err) {
    const elapsedMs = Date.now() - start;
    results.push({ name, passed: false, elapsedMs, error: err.message });
    console.error(`FAIL [${elapsedMs}ms] ${name} — ${err.message}`);
  }
}

async function main() {
  const runNonce = `${Date.now()}-${Math.floor(Math.random() * 10000)}`;
  const faqQuestion = loadSampleFaqQuestion();

  console.log(`Running pipeline verification against BASE_URL=${BASE_URL}, MOCK_URL=${MOCK_URL}`);
  console.log(`Sample FAQ question: "${faqQuestion}"\n`);

  // Ensure health endpoint is up before running suite
  await runTest('0. Health endpoint responds 200', async () => {
    const res = await fetch(`${BASE_URL}/api/health`);
    assert.equal(res.status, 200, `Expected 200 from /api/health, got ${res.status}`);
    return 'healthy';
  });

  // 1. Sliding-window rate limiter: 20 allowed, 21st -> 429
  await runTest('1. Rate limiter allows 20 requests/min per IP and returns 429 on 21st', async () => {
    const testIp = `10.240.${Math.floor(Math.random() * 200) + 1}.${Math.floor(Math.random() * 200) + 1}`;
    for (let i = 1; i <= 20; i++) {
      const r = await sendChat([{ role: 'user', content: faqQuestion }], testIp);
      assert.equal(r.status, 200, `Expected HTTP 200 on request #${i}, got ${r.status}`);
    }
    const r21 = await sendChat([{ role: 'user', content: faqQuestion }], testIp);
    assert.equal(r21.status, 429, `Expected HTTP 429 on request #21, got ${r21.status}`);
    return `IP ${testIp}: 20x 200 OK, 21st -> 429`;
  });

  // 2. Semantic cache HIT on FAQ question
  await runTest('2. Semantic cache HIT on FAQ question (X-Cache: HIT + cited answer)', async () => {
    const r = await sendChat([{ role: 'user', content: faqQuestion }], `10.241.1.${Math.floor(Math.random() * 200) + 1}`);
    assert.equal(r.status, 200, `Expected 200, got ${r.status}`);
    assert.equal(r.xCache, 'HIT', `Expected X-Cache: HIT, got "${r.xCache}"`);
    assert.ok(r.text.trim().length > 10, 'Expected non-empty cached answer');
    assert.match(r.text, /\[Pillar\s+\d+|p\.\s*\d+/i, `Expected citation in cached answer, got: ${r.text.slice(0, 160)}`);
    return `X-Cache=${r.xCache}, ${r.text.length} chars`;
  });

  // 3. Multi-turn follow-up bypasses semantic cache
  await runTest('3. Multi-turn follow-up bypasses semantic cache (X-Cache: BYPASS)', async () => {
    const r = await sendChat(
      [
        { role: 'user', content: faqQuestion },
        { role: 'assistant', content: 'The manifesto establishes priority targets under Pillar 1 [Pillar 1, p. 12].' },
        { role: 'user', content: `How will that be monitored at the district level (${runNonce})?` },
      ],
      `10.241.2.${Math.floor(Math.random() * 200) + 1}`
    );
    assert.equal(r.status, 200, `Expected 200, got ${r.status}`);
    assert.equal(r.xCache, 'BYPASS', `Expected X-Cache: BYPASS, got "${r.xCache}"`);
    assert.ok(r.text.trim().length > 10, 'Expected non-empty streamed follow-up answer');
    return `X-Cache=${r.xCache}`;
  });

  // 4. Novel query triggers Gemini stream (X-Cache: MISS) with [Pillar X, p. Y] citations
  await runTest('4. Novel query triggers Gemini stream (X-Cache: MISS) with [Pillar X, p. Y] citations', async () => {
    const novelQ = `Explain the manifesto commitments for geothermal coastal desalination pilot zones (${runNonce})?`;
    const r = await sendChat(
      [{ role: 'user', content: novelQ }],
      `10.241.3.${Math.floor(Math.random() * 200) + 1}`
    );
    assert.equal(r.status, 200, `Expected 200, got ${r.status}`);
    assert.equal(r.xCache, 'MISS', `Expected X-Cache: MISS, got "${r.xCache}"`);
    assert.match(
      r.text,
      /\[Pillar\s+\d+,\s*p\.\s*\d+\]/i,
      `Expected [Pillar X, p. Y] citation in streamed response, got: ${r.text.slice(0, 200)}`
    );
    return `X-Cache=${r.xCache}, citations verified`;
  });

  // 5. Multi-region fallback + jittered backoff when primary region returns 429/503
  await runTest('5. Multi-region fallback + jittered backoff recovers from 503/429 fault', async () => {
    const statsBefore = await getMockStats();
    const observedRegions = Object.keys(statsBefore.gemini.callsByRegion || {});
    const primaryRegion = observedRegions.includes('us-central1')
      ? 'us-central1'
      : (observedRegions[0] || 'us-central1');

    const faultRes = await fetch(`${MOCK_URL}/mock/fault`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ region: primaryRegion, status: 503, count: 2 }),
    });
    assert.equal(faultRes.status, 200, 'Failed to inject fault on mock upstream');

    try {
      const r = await sendChat(
        [{ role: 'user', content: `How does the manifesto finance rural agricultural cold chains (${runNonce}-fallback)?` }],
        `10.241.4.${Math.floor(Math.random() * 200) + 1}`,
        { 'x-mock-fail-region': primaryRegion }
      );
      assert.equal(r.status, 200, `Expected recovery to 200 after fallback/backoff, got ${r.status}: ${r.rawBody}`);
      assert.match(r.text, /\[Pillar\s+\d+,\s*p\.\s*\d+\]/i, 'Expected valid cited response after recovery');

      const statsAfter = await getMockStats();
      assert.ok(
        statsAfter.gemini.faultsInjected > statsBefore.gemini.faultsInjected,
        `Expected mock faultsInjected to increase (before=${statsBefore.gemini.faultsInjected}, after=${statsAfter.gemini.faultsInjected})`
      );
      return `primary=${primaryRegion}, faultsInjected=${statsBefore.gemini.faultsInjected}->${statsAfter.gemini.faultsInjected}`;
    } finally {
      await fetch(`${MOCK_URL}/mock/fault`, { method: 'DELETE' });
    }
  });

  // 6. Client abort mid-stream triggers upstream abort counter increment on mock server
  await runTest('6. Client abort mid-stream increments mock upstream abortedStreams counter', async () => {
    const statsBefore = await getMockStats();
    const controller = new AbortController();

    const res = await fetch(`${BASE_URL}/api/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Forwarded-For': `10.241.5.${Math.floor(Math.random() * 200) + 1}`,
        'x-mock-chunk-delay-ms': '100',
      },
      body: JSON.stringify({
        messages: [
          {
            role: 'user',
            content: `Detail all fiscal transparency reforms and procurement audits (${runNonce}-abort)?`,
          },
        ],
      }),
      signal: controller.signal,
    });

    assert.equal(res.status, 200, `Expected 200 stream start, got ${res.status}`);
    assert.ok(res.body, 'Expected readable response stream');

    const reader = res.body.getReader();
    const firstChunk = await reader.read();
    assert.ok(!firstChunk.done, 'Expected stream to emit at least one chunk before abort');

    // Abort mid-stream
    controller.abort();
    await reader.cancel().catch(() => {});

    // Allow abort propagation across Next.js -> mock-upstream socket
    let aborted = false;
    let statsAfter = statsBefore;
    for (let attempt = 0; attempt < 15; attempt++) {
      await new Promise((r) => setTimeout(r, 100));
      statsAfter = await getMockStats();
      if (statsAfter.gemini.abortedStreams > statsBefore.gemini.abortedStreams) {
        aborted = true;
        break;
      }
    }

    assert.ok(
      aborted,
      `Expected abortedStreams to increment (before=${statsBefore.gemini.abortedStreams}, after=${statsAfter.gemini.abortedStreams})`
    );
    return `abortedStreams=${statsBefore.gemini.abortedStreams}->${statsAfter.gemini.abortedStreams}`;
  });

  // 7. /api/internal/refresh-cache auth & atomic Redis Context Cache ID rotation
  await runTest('7. /api/internal/refresh-cache rejects bad/missing secret (401) & rotates Redis cache ID', async () => {
    const resMissing = await fetch(`${BASE_URL}/api/internal/refresh-cache`, { method: 'POST' });
    assert.equal(resMissing.status, 401, `Expected 401 without secret, got ${resMissing.status}`);

    const resBad = await fetch(`${BASE_URL}/api/internal/refresh-cache`, {
      method: 'POST',
      headers: { 'X-Cron-Secret': 'definitely-wrong-secret' },
    });
    assert.equal(resBad.status, 401, `Expected 401 with bad secret, got ${resBad.status}`);

    const statsBefore = await getMockStats();

    const resOk1 = await fetch(`${BASE_URL}/api/internal/refresh-cache`, {
      method: 'POST',
      headers: { 'X-Cron-Secret': CRON_SECRET },
    });
    assert.equal(resOk1.status, 200, `Expected 200 with valid X-Cron-Secret, got ${resOk1.status}`);
    const body1 = await resOk1.json();

    const keysAfter1 = await redisCommand(['KEYS', '*']);
    const snapshot1 = {};
    for (const k of keysAfter1) {
      const t = await redisCommand(['TYPE', k]);
      if (t === 'string') snapshot1[k] = await redisCommand(['GET', k]);
    }

    await new Promise((r) => setTimeout(r, 20));

    const resOk2 = await fetch(`${BASE_URL}/api/internal/refresh-cache`, {
      method: 'POST',
      headers: { 'X-Cron-Secret': CRON_SECRET },
    });
    assert.equal(resOk2.status, 200, `Expected 200 on second refresh, got ${resOk2.status}`);
    const body2 = await resOk2.json();

    const keysAfter2 = await redisCommand(['KEYS', '*']);
    const snapshot2 = {};
    for (const k of keysAfter2) {
      const t = await redisCommand(['TYPE', k]);
      if (t === 'string') snapshot2[k] = await redisCommand(['GET', k]);
    }

    const statsAfter = await getMockStats();
    assert.ok(
      statsAfter.gemini.cachedContentCalls >= statsBefore.gemini.cachedContentCalls + 2,
      'Expected cachedContents API calls for each rotation'
    );

    const id1 = body1?.cacheName || body1?.cacheId || body1?.name || body1?.id || JSON.stringify(body1);
    const id2 = body2?.cacheName || body2?.cacheId || body2?.name || body2?.id || JSON.stringify(body2);
    assert.notEqual(id1, id2, `Expected rotated Context Cache ID on refresh, both were ${id1}`);

    const rotatedInRedis = Object.keys(snapshot2).some((k) => snapshot2[k] && snapshot2[k] !== snapshot1[k]);
    assert.ok(rotatedInRedis, 'Expected Redis Context Cache ID key to rotate atomically between calls');

    return `rotated ${id1} -> ${id2}`;
  });

  console.log('\n--- Summary ---');
  const failed = results.filter((r) => !r.passed);
  console.log(`Passed: ${results.length - failed.length}/${results.length}`);
  if (failed.length > 0) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error('Fatal verification error:', err);
  process.exit(1);
});
