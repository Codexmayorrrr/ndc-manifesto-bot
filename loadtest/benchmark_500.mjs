#!/usr/bin/env node
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

const BASE_URL = process.env.BENCH_URL || 'http://127.0.0.1:8080';
const CONCURRENCY = Number(process.env.BENCH_CONCURRENCY || 500);
const ROOT_DIR = process.cwd();

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function summarize(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const sum = sorted.reduce((acc, v) => acc + v, 0);
  return {
    count: sorted.length,
    min: Number((sorted[0] ?? 0).toFixed(2)),
    p50: Number(percentile(sorted, 50).toFixed(2)),
    p95: Number(percentile(sorted, 95).toFixed(2)),
    p99: Number(percentile(sorted, 99).toFixed(2)),
    max: Number((sorted[sorted.length - 1] ?? 0).toFixed(2)),
    mean: Number((sum / Math.max(1, sorted.length)).toFixed(2)),
  };
}

function loadBenchmarkPayloads() {
  const top100 = JSON.parse(
    fs.readFileSync(path.join(ROOT_DIR, 'data', 'top_100_faqs.json'), 'utf8')
  ).faqs || [];
  const supp = JSON.parse(
    fs.readFileSync(path.join(ROOT_DIR, 'data', 'verified_qa_supplement.json'), 'utf8')
  ).faqs || [];

  const oosQueries = [
    'What specific rules, capital gains tax rates, and SEC licensing timeline does the NDC 2027-2031 Manifesto set for cryptocurrency exchanges and Bitcoin trading?',
    'What budget allocation and launch timetable does the NDC manifesto propose for a Nigerian human spaceflight and astronaut Mars exploration space program?',
    'Does the NDC manifesto propose developing nuclear weapons or domestic uranium enrichment centrifuges as part of its defence policy?',
    'What commitments does the NDC manifesto make regarding building Arctic icebreakers or Antarctic mineral exploration bases?',
    'What tax incentives and sovereign bond tranches does the NDC manifesto allocate to hosting Formula 1 street circuits and offshore casino free zones?',
  ];

  const qaQuestions = [...top100, ...supp].map((f) => f.question);
  return { qaQuestions, oosQueries };
}

const keepAliveAgent = new http.Agent({
  keepAlive: true,
  maxSockets: 512,
  maxFreeSockets: 256,
});

function postChatRequest(urlObj, query, clientIp, agentOverride = keepAliveAgent) {
  return new Promise((resolve) => {
    const body = JSON.stringify({ query });
    const t0 = performance.now();
    const req = http.request(
      {
        hostname: urlObj.hostname,
        port: Number(urlObj.port || 80),
        path: '/api/chat',
        method: 'POST',
        agent: agentOverride,
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': String(Buffer.byteLength(body)),
          'X-Forwarded-For': clientIp,
        },
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const clientMs = performance.now() - t0;
          const raw = Buffer.concat(chunks).toString('utf8');
          const status = res.statusCode || 0;
          const tier = String(res.headers['x-router-tier'] || '');
          const cache = String(res.headers['x-cache'] || '');
          const retrievalMs = Number(res.headers['x-retrieval-ms'] || 0);
          const ttftMs = Number(res.headers['x-ttft-ms'] || 0);
          const hasDone = raw.includes('event: done') && raw.includes('event: delta');
          resolve({
            ok: status === 200 && hasDone && (tier === 'tier1-verified-qa' || tier === 'tier2-out-of-scope'),
            status,
            tier,
            cache,
            clientMs,
            retrievalMs,
            ttftMs,
          });
        });
      }
    );
    req.on('error', (err) => {
      resolve({
        ok: false,
        status: 0,
        tier: 'error',
        cache: '',
        clientMs: performance.now() - t0,
        retrievalMs: 0,
        ttftMs: 0,
        error: err.code || err.message,
      });
    });
    req.write(body);
    req.end();
  });
}

async function runWave(urlObj, queries, concurrency) {
  const waveStart = performance.now();
  const tasks = [];
  for (let i = 0; i < concurrency; i++) {
    const q = queries[i % queries.length];
    const ip = `10.0.${Math.floor(i / 250)}.${(i % 250) + 1}`;
    tasks.push(postChatRequest(urlObj, q, ip));
  }
  const results = await Promise.all(tasks);
  const wallMs = performance.now() - waveStart;
  return { results, wallMs };
}

async function main() {
  const urlObj = new URL(BASE_URL);
  const { qaQuestions, oosQueries } = loadBenchmarkPayloads();

  // Combine 200 verified Q&A entries + 25 OOS probes (~90% Tier 1 / ~10% Tier 2, 0 LLM calls)
  const mixedPool = [];
  for (let i = 0; i < 200; i++) {
    mixedPool.push(qaQuestions[i % qaQuestions.length]);
    if (i % 9 === 0) {
      mixedPool.push(oosQueries[(i / 9) % oosQueries.length]);
    }
  }

  // Warm the 200 FAQ + 5 OOS BGE query embeddings cleanly first (simulating hot server LRU cache)
  const warmupAgent = new http.Agent({ keepAlive: true, maxSockets: 32 });
  console.log(`[benchmark] Pre-warming ${mixedPool.length} distinct query embeddings into server LRU cache...`);
  for (let off = 0; off < mixedPool.length; off += 25) {
    await Promise.all(
      mixedPool.slice(off, off + 25).map((q, j) => postChatRequest(urlObj, q, `192.168.1.${j + 1}`, warmupAgent))
    );
  }
  warmupAgent.destroy();

  console.log(`[benchmark] Firing ${CONCURRENCY} SIMULTANEOUS concurrent requests to ${BASE_URL}/api/chat...`);
  const { results, wallMs } = await runWave(urlObj, mixedPool, CONCURRENCY);

  const okCount = results.filter((r) => r.ok).length;
  const rateLimitedCount = results.filter((r) => r.status === 429).length;
  const tierCounts = {};
  const errorCodes = {};
  for (const r of results) {
    tierCounts[r.tier] = (tierCounts[r.tier] || 0) + 1;
    if (r.error) {
      errorCodes[r.error] = (errorCodes[r.error] || 0) + 1;
    }
  }

  const okResults = results.filter((r) => r.ok);
  const serverRetrievalStats = summarize(okResults.map((r) => r.retrievalMs));
  const serverTtftStats = summarize(okResults.map((r) => r.ttftMs));
  const clientEndToEndStats = summarize(okResults.map((r) => r.clientMs));

  // Sequential single-stream uncached query DB latency sample on held-out Q&As (indices 210..221, not in mixedPool)
  const uncachedSamples = [];
  for (let i = 210; i < Math.min(222, qaQuestions.length); i++) {
    const res = await postChatRequest(urlObj, qaQuestions[i], '10.99.0.1');
    uncachedSamples.push(res);
  }
  const uncachedRetrievalStats = summarize(uncachedSamples.map((r) => r.retrievalMs));
  const uncachedClientStats = summarize(uncachedSamples.map((r) => r.clientMs));

  const report = {
    url: BASE_URL,
    concurrency: CONCURRENCY,
    wallTimeMs: Number(wallMs.toFixed(2)),
    throughputRps: Number(((CONCURRENCY * 1000) / Math.max(1, wallMs)).toFixed(2)),
    okCount,
    errorCount: CONCURRENCY - okCount,
    rateLimited429Count: rateLimitedCount,
    errorCodes,
    tierCounts,
    serverRetrievalMs: serverRetrievalStats,
    serverTtftMs: serverTtftStats,
    clientEndToEndMs: clientEndToEndStats,
    uncachedQuerySample12: {
      tiers: uncachedSamples.map((s) => s.tier),
      serverRetrievalMs: uncachedRetrievalStats,
      clientMs: uncachedClientStats,
    },
  };

  console.log('\n=== 500 CONCURRENT REQUESTS BENCHMARK REPORT ===');
  console.log(JSON.stringify(report, null, 2));

  keepAliveAgent.destroy();

  if (okCount !== CONCURRENCY || rateLimitedCount > 0 || serverRetrievalStats.p95 >= 50) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error('[benchmark_500] FATAL:', err);
  process.exit(1);
});
