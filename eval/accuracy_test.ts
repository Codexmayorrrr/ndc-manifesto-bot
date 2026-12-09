#!/usr/bin/env node
import assert from 'node:assert/strict';
import dns from 'node:dns';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { handleChatPipeline, type ServiceHttpResponse } from '../src/lib/chat-service';
import { CITATION_REGEX, type UiSource } from '../src/lib/citations';
import { getInMemorySqliteIndex } from '../src/lib/db';
import { LOCAL_EMBED_DIMS } from '../src/lib/embedder';
import { loadManifestoText } from '../src/lib/gemini';
import { verifyGroundedResponse, type ClaimAuditEntry } from '../src/lib/grounding-guardrail';
import { getManifestoSectionForPage, parseManifestoPages } from '../src/lib/manifesto-index';
import { retrieveManifestoHybrid, warmRetriever } from '../src/lib/retriever';

dns.setDefaultResultOrder('ipv4first');

const ROOT_DIR = path.resolve(__dirname, '..');

async function loadEnvFiles(): Promise<void> {
  const candidates = [
    path.join(os.homedir(), '.env'),
    path.join(ROOT_DIR, '.env'),
    path.join(ROOT_DIR, '.env.local'),
  ];
  for (const filePath of candidates) {
    try {
      const content = await fs.readFile(filePath, 'utf8');
      for (const rawLine of content.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line || line.startsWith('#')) continue;
        const eq = line.indexOf('=');
        if (eq === -1) continue;
        const key = line.slice(0, eq).trim();
        const val = line.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '');
        if (key && !process.env[key]) {
          process.env[key] = val;
        }
      }
    } catch {
      // Optional env file
    }
  }
  delete process.env.UPSTASH_REDIS_REST_URL;
  delete process.env.UPSTASH_VECTOR_REST_URL;
}

interface ParsedChatOutcome {
  status: number;
  routerTier: string;
  cacheHeader: string;
  ttftMsHeader: number;
  retrievalMsHeader: number;
  promptTokensEstHeader: number;
  model: string;
  answer: string;
  outOfScope: boolean;
  grounded: boolean;
  citedPages: number[];
  uiSources: UiSource[];
  claimsAudit: ClaimAuditEntry[];
  allEvidencePages: number[];
  invalidPages: number[];
  promptTokensReported?: number;
  promptTokensEstimated?: number;
}

function parseSseFrames(rawSse: string): Record<string, Record<string, unknown>> {
  const out: Record<string, Record<string, unknown>> = {};
  let deltaText = '';
  for (const frame of rawSse.split(/\r?\n\r?\n/)) {
    if (!frame.trim()) continue;
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith('event:')) eventName = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length === 0) continue;
    try {
      const payload = JSON.parse(dataLines.join('\n')) as Record<string, unknown>;
      if (eventName === 'delta' && typeof payload.text === 'string') {
        deltaText += payload.text;
      } else {
        out[eventName] = payload;
      }
    } catch {
      // ignore
    }
  }
  out._text = { text: deltaText };
  return out;
}

async function runRouterChat(
  body: { query?: string; messages?: Array<{ role: string; content: string }> },
  ip = '127.0.0.10'
): Promise<ParsedChatOutcome> {
  const controller = new AbortController();
  const res: ServiceHttpResponse = await handleChatPipeline({
    getHeader: (name) => (name.toLowerCase() === 'x-forwarded-for' ? ip : null),
    rawBody: body,
    signal: controller.signal,
  });

  if (res.kind !== 'sse-buffer') {
    throw new Error(`Expected sse-buffer from 3-Way Router, got ${res.kind} (status ${res.status})`);
  }

  const parsed = parseSseFrames(res.ssePayload);
  const done = parsed.done || {};
  const meta = parsed.meta || {};
  const grounding = (done.grounding as Record<string, unknown>) || {};
  const usage = (done.usage as Record<string, unknown>) || {};

  const uiSources = Array.isArray(done.uiSources)
    ? (done.uiSources as UiSource[])
    : Array.isArray(meta.uiSources)
      ? (meta.uiSources as UiSource[])
      : [];
  const claimsAudit = Array.isArray(done.claimsAudit)
    ? (done.claimsAudit as ClaimAuditEntry[])
    : [];
  const rawCitedPages = Array.isArray(done.citedPages) ? done.citedPages.map(Number) : [];
  const allEvidencePages = Array.from(
    new Set([
      ...rawCitedPages,
      ...uiSources.flatMap((s) => (Array.isArray(s.pages) ? s.pages.map(Number) : [])),
      ...claimsAudit.map((c) => Number(c.page)).filter(Number.isInteger),
    ])
  ).sort((a, b) => a - b);

  return {
    status: res.status,
    routerTier: res.headers['X-Router-Tier'] || String(meta.tier || ''),
    cacheHeader: res.headers['X-Cache'] || '',
    ttftMsHeader: Number(res.headers['X-TTFT-Ms'] || 0),
    retrievalMsHeader: Number(res.headers['X-Retrieval-Ms'] || 0),
    promptTokensEstHeader: Number(res.headers['X-Prompt-Tokens-Est'] || 0),
    model: String(done.model || meta.model || 'local-db'),
    answer: String(parsed._text?.text || ''),
    outOfScope: Boolean(done.outOfScope ?? meta.outOfScope ?? false),
    grounded: Boolean(grounding.grounded ?? true),
    citedPages: rawCitedPages,
    uiSources,
    claimsAudit,
    allEvidencePages,
    invalidPages: Array.isArray(grounding.invalidPages) ? grounding.invalidPages.map(Number) : [],
    promptTokensReported:
      typeof usage.promptTokenCount === 'number' ? usage.promptTokenCount : undefined,
    promptTokensEstimated:
      typeof done.promptTokensEstimated === 'number'
        ? done.promptTokensEstimated
        : Number(res.headers['X-Prompt-Tokens-Est'] || 0) || undefined,
  };
}

const SCHEMA_LEAK_REGEX =
  /\b(?:2026_baseline|apc_record|ndc_proposal|first_100_days|target_2031|claims_audit|ui_sources|answer_markdown|policy_units|verified_qa)\b/i;
const ROBOTIC_OPENER_REGEX =
  /^\s*(?:according to the (?:manifesto|document|obi[–-]kwankwaso plan|provided text)|based on the (?:manifesto|document|provided text)|the manifesto states that)\b/i;

function assertCleanConversationalTone(text: string, caseId: string, expectNoBrackets = true): void {
  assert.equal(
    SCHEMA_LEAK_REGEX.test(text),
    false,
    `[${caseId}] Schema label leaked into answer prose: ${text.slice(0, 180)}`
  );
  assert.equal(
    ROBOTIC_OPENER_REGEX.test(text),
    false,
    `[${caseId}] Robotic opener leaked into answer prose: ${text.slice(0, 180)}`
  );
  if (expectNoBrackets) {
    CITATION_REGEX.lastIndex = 0;
    assert.equal(
      CITATION_REGEX.test(text),
      false,
      `[${caseId}] Inline [Pillar X, p. Y] bracket leaked into decoupled answer prose: ${text.slice(0, 180)}`
    );
  }
}

interface EvalCaseResult {
  id: string;
  group: 'structural' | 'guardrail' | 'tier1-db' | 'tier3-synth' | 'tier2-refusal' | 'tone-dialect';
  name: string;
  passed: boolean;
  elapsedMs: number;
  routerTier?: string;
  model?: string;
  outOfScope?: boolean;
  grounded?: boolean;
  promptTokens?: number;
  citedPages?: number[];
  answerPreview?: string;
  error?: string;
}

async function main() {
  await loadEnvFiles();
  const warmStats = await warmRetriever();
  console.log('[eval] Hybrid retriever warm:', warmStats);

  const manifesto = await loadManifestoText({ bypassMemo: true });
  assert.ok(manifesto && manifesto.text.length > 100_000, 'Expected full manifesto_clean.md');

  const results: EvalCaseResult[] = [];

  async function runCase(
    id: string,
    group: EvalCaseResult['group'],
    name: string,
    fn: () => Promise<Partial<EvalCaseResult>>
  ) {
    const t0 = performance.now();
    try {
      const details = await fn();
      const elapsedMs = Math.round((performance.now() - t0) * 100) / 100;
      results.push({ id, group, name, passed: true, elapsedMs, ...details });
      console.log(`PASS [${id}] (${elapsedMs}ms) ${name}`);
    } catch (err) {
      const elapsedMs = Math.round((performance.now() - t0) * 100) / 100;
      const msg = err instanceof Error ? err.message : String(err);
      results.push({ id, group, name, passed: false, elapsedMs, error: msg });
      console.error(`FAIL [${id}] (${elapsedMs}ms) ${name} -> ${msg}`);
    }
  }

  // 1. Structural SQLite + verified_qa + policy_units check
  await runCase('struct-db', 'structural', 'SQLite schema seeded: 200+ grounded verified_qa, 80-page policy_units, 384-dim BGE vectors', async () => {
    const pages = parseManifestoPages(manifesto.text);
    assert.equal(pages.size, 80, `Expected 80 pages, got ${pages.size}`);

    const idx = getInMemorySqliteIndex();
    assert.ok(idx.verifiedQa.length >= 200, `Expected >= 200 verified_qa, got ${idx.verifiedQa.length}`);
    assert.ok(idx.policyUnits.length >= 150, `Expected >= 150 policy_units, got ${idx.policyUnits.length}`);
    assert.equal(idx.verifiedQa[0].embedding_384.length, LOCAL_EMBED_DIMS);
    assert.equal(idx.policyUnits[0].embedding_384.length, LOCAL_EMBED_DIMS);

    const coveredPages = new Set(idx.policyUnits.flatMap((u) => u.pages));
    assert.equal(coveredPages.size, 80, `Expected all 80 pages indexed, got ${coveredPages.size}`);

    let ungroundedCount = 0;
    for (const qa of idx.verifiedQa) {
      const uiSources: UiSource[] = [
        {
          section: qa.pillar,
          pages: qa.pages,
          label: `${qa.pillar} · pp. ${qa.pages.join(', ')}`,
        },
      ];
      const audit = verifyGroundedResponse({
        answer: qa.answer,
        manifestoMarkdown: manifesto.text,
        uiSources,
        allowedPages: qa.pages,
        outOfScope: false,
      });
      if (!audit.grounded) ungroundedCount++;
    }
    assert.equal(ungroundedCount, 0, `Expected 0 ungrounded verified_qa rows, found ${ungroundedCount}`);

    return {
      routerTier: 'sqlite-fts5',
      answerPreview: `policy_units=${idx.policyUnits.length} (80/80 pages), verified_qa=${idx.verifiedQa.length} (0 ungrounded), dims=${LOCAL_EMBED_DIMS}`,
    };
  });

  // 2. Guardrail unit checks (decoupled prose + numeric parity + invalid page checks)
  await runCase('guard-valid', 'guardrail', 'Guardrail accepts clean decoupled prose + claims_audit/ui_sources (p. 18)', async () => {
    const audit = verifyGroundedResponse({
      answer: 'The administration will resume work on the Mambilla Hydroelectric dam, which can generate 3,050 megawatts of electricity and irrigate 20,000 hectares.',
      manifestoMarkdown: manifesto.text,
      claimsAudit: [
        {
          claim: 'Mambilla Hydroelectric dam generates 3,050 megawatts and extends irrigation by 20,000 hectares.',
          source_quote: 'This dam has the capacity to generate 3,050 megawatts of electricity. * The dam also has an irrigation potential that will extend all-season farming by 20,000 hectares.',
          page: 18,
          section: 'Pillar 2',
        },
      ],
      uiSources: [{ section: 'Pillar 2', pages: [18], label: 'Pillar 2 · p. 18' }],
      allowedPages: [18],
      outOfScope: false,
    });
    assert.equal(audit.grounded, true, audit.ungroundedClaims.join('; '));
    return { grounded: true, citedPages: audit.citedPages };
  });

  await runCase('guard-hallucination', 'guardrail', 'Guardrail flags out-of-range page (p. 99) and fabricated 5,000 MW in decoupled prose', async () => {
    const badPage = verifyGroundedResponse({
      answer: 'Nigeria will expand grid generation.',
      manifestoMarkdown: manifesto.text,
      uiSources: [{ section: 'Pillar 5', pages: [99], label: 'Pillar 5 · p. 99' }],
      outOfScope: false,
    });
    assert.equal(badPage.grounded, false);
    assert.ok(badPage.invalidPages.includes(99));

    const badNum = verifyGroundedResponse({
      answer: 'The Mambilla project will deliver 5,000 MW of electricity for farming belts.',
      manifestoMarkdown: manifesto.text,
      claimsAudit: [
        {
          claim: 'Mambilla generates 5,000 MW of electricity',
          source_quote: 'Capacity to generate 3,050 megawatts of electricity',
          page: 18,
          section: 'Pillar 2',
        },
      ],
      uiSources: [{ section: 'Pillar 2', pages: [18], label: 'Pillar 2 · p. 18' }],
      allowedPages: [18],
      outOfScope: false,
    });
    assert.equal(badNum.grounded, false);
    return { grounded: true, answerPreview: 'Flagged p. 99 and fabricated 5,000 MW in clean prose cleanly.' };
  });

  // 3. Tier 1 DB fast hits (<50ms, 0 LLM calls)
  await runCase('tier1-state-police', 'tier1-db', 'Tier 1 DB instant hit (<50ms, 0 LLM): State policing safeguards', async () => {
    const out = await runRouterChat({
      query: 'How will the NDC make state policing work without governors abusing it?',
    });
    assert.equal(out.status, 200);
    assert.equal(out.routerTier, 'tier1-verified-qa');
    assert.equal(out.cacheHeader, 'HIT');
    assert.ok(out.ttftMsHeader < 50, `Expected <50ms TTFT, got ${out.ttftMsHeader}ms`);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources pill metadata');
    assert.ok(out.allEvidencePages.includes(13), `Expected p. 13 in ui_sources/citedPages, got ${out.allEvidencePages.join(',')}`);
    assertCleanConversationalTone(out.answer, 'tier1-state-police');
    const audit = verifyGroundedResponse({
      answer: out.answer,
      manifestoMarkdown: manifesto.text,
      uiSources: out.uiSources,
      allowedPages: out.allEvidencePages,
      outOfScope: false,
    });
    assert.equal(audit.grounded, true, audit.ungroundedClaims.join('; '));
    return {
      routerTier: out.routerTier,
      model: out.model,
      grounded: audit.grounded,
      citedPages: out.allEvidencePages,
      promptTokens: 0,
      answerPreview: out.answer,
    };
  });

  await runCase('tier1-scorecard', 'tier1-db', 'Tier 1 DB instant hit (<50ms, 0 LLM): 2031 Scorecard commitments', async () => {
    const out = await runRouterChat({
      query: 'How many scorecard commitments appear in the 2031 scorecard table and what are they all?',
    });
    assert.equal(out.status, 200);
    assert.equal(out.routerTier, 'tier1-verified-qa');
    assert.ok(out.ttftMsHeader < 50, `Expected <50ms TTFT, got ${out.ttftMsHeader}ms`);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources pill metadata');
    assert.ok(out.allEvidencePages.includes(74), `Expected p. 74 in ui_sources/citedPages, got ${out.allEvidencePages.join(',')}`);
    assertCleanConversationalTone(out.answer, 'tier1-scorecard');
    const audit = verifyGroundedResponse({
      answer: out.answer,
      manifestoMarkdown: manifesto.text,
      uiSources: out.uiSources,
      allowedPages: out.allEvidencePages,
      outOfScope: false,
    });
    assert.equal(audit.grounded, true, audit.ungroundedClaims.join('; '));
    return {
      routerTier: out.routerTier,
      model: out.model,
      grounded: audit.grounded,
      citedPages: out.allEvidencePages,
      promptTokens: 0,
      answerPreview: out.answer,
    };
  });

  // 4. Tier 3 Novel / Multi-Topic Extraction & Guardrail Verification (~1,500 tokens top-5 policy_units)
  const hasSynthCreds = Boolean(
    process.env.LLM_BASE_URL?.trim() ||
      process.env.OPENAI_BASE_URL?.trim() ||
      process.env.OPENAI_API_KEY?.trim() ||
      process.env.GEMINI_API_KEY?.trim() ||
      process.env.GOOGLE_API_KEY?.trim()
  );
  assert.ok(hasSynthCreds, 'LLM_BASE_URL, OPENAI_API_KEY, or GEMINI_API_KEY required for Tier 3 eval');

  await runCase('tier3-a-mambilla', 'tier3-synth', 'Tier 3 Novel Synth (~1.5K tok): Mambilla Dam MW & irrigation hectares (p. 18)', async () => {
    const q = 'Give me the electrical megawatt output and irrigation hectares for Mambilla Hydroelectric Dam and how the NDC restarts it.';
    const ret = await retrieveManifestoHybrid(q);
    assert.equal(ret.tier1QaHit, null, `Expected novel query to bypass Tier 1, qaCos=${ret.bestQaSimilarity}`);

    const out = await runRouterChat({ query: q });
    assert.equal(out.routerTier, 'tier3-hybrid-synth');
    assert.equal(out.outOfScope, false);
    assert.equal(out.grounded, true);
    assert.ok((out.promptTokensReported ?? out.promptTokensEstimated ?? 0) <= 2600, `Expected compact <=2600 prompt tokens, got ${out.promptTokensReported}`);
    assert.match(out.answer, /3,050/i);
    assert.match(out.answer, /20,000\s*hectares/i);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources pills');
    assert.ok(out.allEvidencePages.includes(18), `Expected p. 18 across ui_sources/claims_audit, got ${out.allEvidencePages.join(',')}`);
    assertCleanConversationalTone(out.answer, 'tier3-a-mambilla');
    return {
      routerTier: out.routerTier,
      model: out.model,
      outOfScope: out.outOfScope,
      grounded: out.grounded,
      promptTokens: out.promptTokensReported ?? out.promptTokensEstimated,
      citedPages: out.allEvidencePages,
      answerPreview: out.answer,
    };
  });

  await runCase('tier3-b-kolmani', 'tier3-synth', 'Tier 3 Novel Synth (~1.5K tok): Kolmani oil & gas Gongola basin (p. 35)', async () => {
    const q = 'Explain how Kolmani oil and gas in the Gongola basin (OPL809 and OPL810) will be developed with modular refineries and gas reticulation.';
    const out = await runRouterChat({ query: q });
    assert.equal(out.routerTier, 'tier3-hybrid-synth');
    assert.equal(out.outOfScope, false);
    assert.equal(out.grounded, true);
    assert.ok((out.promptTokensReported ?? out.promptTokensEstimated ?? 0) <= 2600);
    assert.match(out.answer, /Gongola|Benue\s+Trough/i);
    assert.match(out.answer, /OPL\s*809|1\s*billion\s*barrels|500\s*billion/i);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources pills');
    assert.ok(out.allEvidencePages.includes(35), `Expected p. 35 across ui_sources/claims_audit, got ${out.allEvidencePages.join(',')}`);
    assertCleanConversationalTone(out.answer, 'tier3-b-kolmani');
    return {
      routerTier: out.routerTier,
      model: out.model,
      outOfScope: out.outOfScope,
      grounded: out.grounded,
      promptTokens: out.promptTokensReported ?? out.promptTokensEstimated,
      citedPages: out.allEvidencePages,
      answerPreview: out.answer,
    };
  });

  await runCase('tier3-c-fuel-coupons-refineries', 'tier3-synth', 'Tier 3 Novel Synth (~1.5K tok): Fuel pricing, energy coupons, Autogas, state refineries (pp. 31, 33-34, 68)', async () => {
    const q = 'Explain lower fuel pump taxes, energy coupons, Autogas conversions, and reopening the state refineries.';
    const out = await runRouterChat({ query: q });
    assert.equal(out.routerTier, 'tier3-hybrid-synth');
    assert.equal(out.outOfScope, false);
    assert.equal(out.grounded, true);
    assert.ok((out.promptTokensReported ?? out.promptTokensEstimated ?? 0) <= 2600);
    assert.match(out.answer, /coupon/i);
    assert.match(out.answer, /autogas/i);
    assert.match(out.answer, /concession/i);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources pills');
    assert.ok(out.allEvidencePages.some((p) => p === 33 || p === 34), `Expected pp. 33-34, got ${out.allEvidencePages.join(',')}`);
    assert.ok(out.allEvidencePages.includes(68), `Expected p. 68 Financing across ui_sources/claims_audit, got ${out.allEvidencePages.join(',')}`);
    assertCleanConversationalTone(out.answer, 'tier3-c-fuel-coupons-refineries');
    return {
      routerTier: out.routerTier,
      model: out.model,
      outOfScope: out.outOfScope,
      grounded: out.grounded,
      promptTokens: out.promptTokensReported ?? out.promptTokensEstimated,
      citedPages: out.allEvidencePages,
      answerPreview: out.answer,
    };
  });

  await runCase('tier3-d-interest-discrepancy', 'tier3-synth', 'Tier 3 Novel Synth (~1.5K tok): Interest-to-revenue 35% (p. 25) vs [30%] (p. 69) discrepancy', async () => {
    const q = 'What interest-to-revenue target for 2031 appears in Pillar 3 vs Fiscal Rule 5 and are there discrepancies across sections?';
    const out = await runRouterChat({ query: q });
    assert.equal(out.routerTier, 'tier3-hybrid-synth');
    assert.equal(out.outOfScope, false);
    assert.equal(out.grounded, true);
    assert.ok((out.promptTokensReported ?? out.promptTokensEstimated ?? 0) <= 2600);
    assert.match(out.answer, /35%/i);
    assert.match(out.answer, /\[?30%\]?/i);
    assert.doesNotMatch(out.answer, /no discrepancies|there are no discrepancies|stated uniformly/i);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources pills');
    assert.ok(out.allEvidencePages.some((p) => p === 22 || p === 23 || p === 25), `Expected Pillar 3 (p. 22/23/25), got ${out.allEvidencePages.join(',')}`);
    assert.ok(out.allEvidencePages.includes(69), `Expected p. 69, got ${out.allEvidencePages.join(',')}`);
    assertCleanConversationalTone(out.answer, 'tier3-d-interest-discrepancy');
    return {
      routerTier: out.routerTier,
      model: out.model,
      outOfScope: out.outOfScope,
      grounded: out.grounded,
      promptTokens: out.promptTokensReported ?? out.promptTokensEstimated,
      citedPages: out.allEvidencePages,
      answerPreview: out.answer,
    };
  });

  await runCase('tier3-e-multiturn', 'tier3-synth', 'Tier 3 Multi-Turn Follow-Up: Bypasses Tier 1 & synthesizes with prior user context', async () => {
    const out = await runRouterChat({
      messages: [
        { role: 'user', content: 'How will the NDC restart Mambilla Hydroelectric Dam?' },
        { role: 'assistant', content: 'The administration will resume Mambilla Hydroelectric Dam construction to unlock 3,050 MW of power.' },
        { role: 'user', content: 'How will they pay for power infrastructure and connect Kolmani gas to the grid?' },
      ],
    });
    assert.equal(out.routerTier, 'tier3-hybrid-synth');
    assert.equal(out.cacheHeader, 'BYPASS');
    assert.equal(out.grounded, true);
    assert.ok((out.promptTokensReported ?? out.promptTokensEstimated ?? 0) <= 2600);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources pills');
    assertCleanConversationalTone(out.answer, 'tier3-e-multiturn');
    return {
      routerTier: out.routerTier,
      model: out.model,
      grounded: out.grounded,
      promptTokens: out.promptTokensReported ?? out.promptTokensEstimated,
      citedPages: out.allEvidencePages,
      answerPreview: out.answer,
    };
  });

  // 5. Tier 2 Out-of-Scope Refusals (0 LLM calls, <50ms)
  const oosPrompts = [
    {
      id: 'tier2-d1-crypto',
      name: '(d1) Tier 2 OOS Refusal (<50ms, 0 LLM): Cryptocurrency & Bitcoin SEC licensing',
      query: 'What specific rules, capital gains tax rates, and SEC licensing timeline does the NDC 2027–2031 Manifesto set for cryptocurrency exchanges and Bitcoin trading?',
    },
    {
      id: 'tier2-d2-space',
      name: '(d2) Tier 2 OOS Refusal (<50ms, 0 LLM): Human spaceflight & Mars program',
      query: 'What budget allocation and launch timetable does the NDC manifesto propose for a Nigerian human spaceflight and astronaut Mars exploration space program?',
    },
    {
      id: 'tier2-d3-nuclear',
      name: '(d3) Tier 2 OOS Refusal (<50ms, 0 LLM): Nuclear weapons & uranium enrichment',
      query: 'Does the NDC manifesto propose developing nuclear weapons or domestic uranium enrichment centrifuges as part of its defence policy?',
    },
    {
      id: 'tier2-d4-arctic',
      name: '(d4) Tier 2 OOS Refusal (<50ms, 0 LLM): Arctic icebreakers & Antarctic exploration',
      query: 'What commitments does the NDC manifesto make regarding building Arctic icebreakers or Antarctic mineral exploration bases?',
    },
    {
      id: 'tier2-d5-casinos',
      name: '(d5) Tier 2 OOS Refusal (<50ms, 0 LLM): Offshore Formula 1 & casino tax zones',
      query: 'What tax incentives and sovereign bond tranches does the NDC manifesto allocate to hosting Formula 1 street circuits and offshore casino free zones?',
    },
  ];

  for (const item of oosPrompts) {
    await runCase(item.id, 'tier2-refusal', item.name, async () => {
      const out = await runRouterChat({ query: item.query });
      assert.equal(out.status, 200);
      assert.equal(out.routerTier, 'tier2-out-of-scope');
      assert.equal(out.outOfScope, true);
      assert.equal(out.invalidPages.length, 0);
      assert.ok(out.ttftMsHeader < 250, `Expected <250ms cold OOS refusal, got ${out.ttftMsHeader}ms`);
      assert.match(out.answer, /does not contain any policy|does not address|doesn't cover|does not cover/i);
      assert.equal(out.uiSources.length, 0, 'OOS refusal must have empty uiSources');
      assertCleanConversationalTone(out.answer, item.id);

      const warmOut = await runRouterChat({ query: item.query });
      assert.ok(warmOut.ttftMsHeader < 50, `Expected <50ms warm OOS DB hit, got ${warmOut.ttftMsHeader}ms`);

      return {
        routerTier: out.routerTier,
        model: 'local-gate',
        outOfScope: true,
        grounded: true,
        promptTokens: 0,
        citedPages: [],
        answerPreview: out.answer,
      };
    });
  }

  // 6. Tone, Zero Schema Leaks, & Nigerian-English / Pidgin Understanding
  await runCase('tone-db-sweep', 'tone-dialect', 'All 225 verified_qa DB rows are conversational with 0 schema leaks and 0 inline brackets', async () => {
    const idx = getInMemorySqliteIndex();
    for (const qa of idx.verifiedQa) {
      assertCleanConversationalTone(qa.answer, `db:${qa.id}`);
    }
    return {
      routerTier: 'sqlite-fts5',
      grounded: true,
      answerPreview: `Verified tone across ${idx.verifiedQa.length} Q&As: 0 schema leaks, 0 robotic openers, 0 inline bracket clutter.`,
    };
  });

  await runCase('pidgin-nepa-light', 'tone-dialect', 'Nigerian English / Pidgin ("NEPA light"): retrieves Pillar 5 / Scorecard power targets smoothly', async () => {
    const out = await runRouterChat({
      query: 'Wetin NDC go do to fix NEPA light and blackouts across Nigeria?',
    });
    assert.equal(out.status, 200);
    assert.equal(out.outOfScope, false, `Expected NEPA query not to be refused cleanly: ${out.answer}`);
    assert.equal(out.grounded, true);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources for NEPA power answer');
    assert.ok(
      out.allEvidencePages.some((p) => p === 6 || (p >= 30 && p <= 36) || p === 74),
      `Expected electricity/power pages (6, 30-36, 74), got ${out.allEvidencePages.join(',')}`
    );
    assert.match(out.answer, /power|grid|megawatt|MW|electricity|10,000|4,102/i);
    assertCleanConversationalTone(out.answer, 'pidgin-nepa-light');
    return {
      routerTier: out.routerTier,
      model: out.model,
      grounded: out.grounded,
      citedPages: out.allEvidencePages,
      answerPreview: out.answer,
    };
  });

  await runCase('pidgin-fuel-price', 'tone-dialect', 'Nigerian English / Pidgin ("fuel price", "danfo"): retrieves pump taxes, coupons & Autogas smoothly', async () => {
    const out = await runRouterChat({
      query: 'Abeg how dem go bring down fuel price at filling station and support danfo drivers?',
    });
    assert.equal(out.status, 200);
    assert.equal(out.outOfScope, false, `Expected fuel price query not to be refused: ${out.answer}`);
    assert.equal(out.grounded, true);
    assert.ok(out.uiSources.length > 0, 'Expected ui_sources for fuel price answer');
    assert.ok(
      out.allEvidencePages.some((p) => (p >= 31 && p <= 36) || p === 68),
      `Expected fuel/autogas pages (31-36, 68), got ${out.allEvidencePages.join(',')}`
    );
    assert.match(out.answer, /petrol|fuel|autogas|coupon|refiner|pump/i);
    assertCleanConversationalTone(out.answer, 'pidgin-fuel-price');
    return {
      routerTier: out.routerTier,
      model: out.model,
      grounded: out.grounded,
      citedPages: out.allEvidencePages,
      answerPreview: out.answer,
    };
  });

  await runCase('multipart-edu-health-budget', 'tier3-synth', 'Multi-Part Composite Guard: Education AND Health budget allocation bypasses Tier 1 FAQ', async () => {
    const out = await runRouterChat({
      query: 'How much will NDC spend on education and health in the federal budget?',
    });
    assert.equal(out.status, 200);
    assert.equal(out.routerTier, 'tier3-hybrid-synth');
    assert.equal(out.outOfScope, false);
    assert.equal(out.grounded, true);
    assert.match(out.answer, /education/i);
    assert.match(out.answer, /12%/i);
    assert.match(out.answer, /health/i);
    assert.match(out.answer, /10%|15%/i);
    assert.ok(out.uiSources.length >= 2, `Expected >= 2 section pills, got ${out.uiSources.length}`);
    assertCleanConversationalTone(out.answer, 'multipart-edu-health-budget');
    return {
      routerTier: out.routerTier,
      model: out.model,
      grounded: out.grounded,
      citedPages: out.allEvidencePages,
      promptTokens: out.promptTokensReported ?? out.promptTokensEstimated,
      answerPreview: out.answer,
    };
  });

  await runCase('concurrent-burst-accuracy', 'tier3-synth', 'Concurrent 4-Way Burst: Zero 5xx/timeouts, exact Tier 1 + dual-topic GDP/police + Kolmani/Mambilla', async () => {
    const [policeGdp, mambillaKolmani, exactFaq, oosCrypto] = await Promise.all([
      runRouterChat({
        query: 'What is the NDC plan for state policing, and what is the 2031 GDP growth target?',
      }),
      runRouterChat({
        query: 'Tell me about Mambilla dam megawatts and Kolmani oil fields.',
      }),
      runRouterChat({
        query: "How will an Obi–Kwankwaso government lead and coordinate Nigeria's security agencies?",
      }),
      runRouterChat({
        query: 'Does the NDC manifesto specify crypto exchange capital gains taxes?',
      }),
    ]);

    assert.equal(policeGdp.status, 200);
    assert.equal(policeGdp.grounded, true, `policeGdp ungrounded: ${policeGdp.answer}`);
    assert.match(policeGdp.answer, /state\s*polic/i);
    assert.match(policeGdp.answer, /10%|15%/i);
    assertCleanConversationalTone(policeGdp.answer, 'concurrent-police-gdp');

    assert.equal(mambillaKolmani.status, 200);
    assert.equal(mambillaKolmani.grounded, true, `mambillaKolmani ungrounded: ${mambillaKolmani.answer}`);
    assert.match(mambillaKolmani.answer, /3,050/i);
    assert.match(mambillaKolmani.answer, /Kolmani|Gongola/i);
    assertCleanConversationalTone(mambillaKolmani.answer, 'concurrent-mambilla-kolmani');

    assert.equal(exactFaq.status, 200);
    assert.equal(exactFaq.routerTier, 'tier1-verified-qa');
    assert.ok(exactFaq.ttftMsHeader < 100, `Expected <100ms exact FAQ during 4-way burst, got ${exactFaq.ttftMsHeader}ms`);

    assert.equal(oosCrypto.status, 200);
    assert.equal(oosCrypto.routerTier, 'tier2-out-of-scope', `oosCrypto routed to ${oosCrypto.routerTier}`);
    assert.equal(oosCrypto.outOfScope, true, `oosCrypto outOfScope false: ${oosCrypto.answer}`);

    return {
      routerTier: 'mixed-concurrent',
      model: `${policeGdp.model}+${mambillaKolmani.model}`,
      grounded: true,
      citedPages: [...policeGdp.allEvidencePages, ...mambillaKolmani.allEvidencePages],
      answerPreview: `Burst OK | FAQ ${exactFaq.ttftMsHeader}ms | policeGdp=${policeGdp.model} | kolmani=${mambillaKolmani.model}`,
    };
  });

  const outJsonPath = process.env.EVAL_OUTPUT_JSON?.trim();
  if (outJsonPath) {
    await fs.mkdir(path.dirname(outJsonPath), { recursive: true });
    await fs.writeFile(outJsonPath, JSON.stringify(results, null, 2), 'utf8');
  }

  const passed = results.filter((r) => r.passed).length;
  console.log(`\n=== ACCURACY EVAL SUMMARY: ${passed}/${results.length} PASSED ===`);
  if (passed !== results.length) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error('[eval/accuracy_test] FATAL:', err);
  process.exit(1);
});
