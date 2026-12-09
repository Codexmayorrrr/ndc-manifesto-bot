import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  buildUiSourcesFromCitations,
  extractCitations,
  stripInlineBracketCitations,
  uiSourcesToParsedCitations,
} from './citations';
import { getDbPath, getInMemorySqliteIndex, isPostgresMode } from './db';
import { getLastEmbedderError, isEmbedderWarmed, LOCAL_EMBED_MODEL_ID } from './embedder';
import { loadManifestoText, refreshOrRotateContextCache, type ChatTurnInput } from './gemini';
import { getManifestoSectionForPage, parseManifestoPages } from './manifesto-index';
import { checkRateLimit, isRedisConfigured, type RateLimitResult } from './redis';
import { isCompositeMultiPartQuery, retrieveManifestoHybrid } from './retriever';
import { clearStaleSemanticCache, isStandaloneQuery } from './semantic-cache';
import { synthesizeFromPolicyUnits } from './synthesizer';

const MAX_TOTAL_CHARS = 32_000;
const FAQS_PATH = path.join(process.cwd(), 'data', 'top_100_faqs.json');
const MANIFESTO_PATH = path.join(process.cwd(), 'data', 'manifesto_clean.md');

export interface FaqItem {
  id: string;
  question: string;
  section: string;
  category: string;
  answer?: string;
}

export type ServiceHttpResponse =
  | {
      kind: 'json';
      status: number;
      headers: Record<string, string>;
      body: unknown;
    }
  | {
      kind: 'sse-buffer';
      status: number;
      headers: Record<string, string>;
      ssePayload: string;
    }
  | {
      kind: 'sse-stream';
      status: number;
      headers: Record<string, string>;
      runStream: (
        write: (chunk: string) => void,
        end: () => void,
        isClosed: () => boolean
      ) => Promise<void>;
      cancel: () => void;
    };

const FALLBACK_FAQS: FaqItem[] = [
  {
    id: 'faq-pillar-1',
    section: 'Pillar 1',
    category: 'Pillar 1',
    question: 'What security, policing, and national unity commitments are set out in Pillar 1?',
  },
  {
    id: 'faq-pillar-2',
    section: 'Pillar 2',
    category: 'Pillar 2',
    question: 'How does Pillar 2 plan to tackle food inflation and lower the cost of living?',
  },
  {
    id: 'faq-pillar-3',
    section: 'Pillar 3',
    category: 'Pillar 3',
    question: 'What macroeconomic stabilization and honest public finance reforms appear in Pillar 3?',
  },
  {
    id: 'faq-pillar-4',
    section: 'Pillar 4',
    category: 'Pillar 4',
    question: 'How does Pillar 4 move Nigeria from consumption to production across industry and jobs?',
  },
  {
    id: 'faq-pillar-5',
    section: 'Pillar 5',
    category: 'Pillar 5',
    question: 'What power, fuel, oil, and gas reforms are committed in Pillar 5?',
  },
  {
    id: 'faq-pillar-6',
    section: 'Pillar 6',
    category: 'Pillar 6',
    question: 'How does Pillar 6 propose to get every child in school and learning?',
  },
  {
    id: 'faq-pillar-7',
    section: 'Pillar 7',
    category: 'Pillar 7',
    question: 'What infrastructure, water, housing, and digital economy investments are in Pillar 7?',
  },
  {
    id: 'faq-pillar-8',
    section: 'Pillar 8',
    category: 'Pillar 8',
    question: 'What good governance, accountability, federalism, and electoral reforms are in Pillar 8?',
  },
  {
    id: 'faq-pillar-9',
    section: 'Pillar 9',
    category: 'Pillar 9',
    question: 'How does Pillar 9 address foreign policy, the diaspora, and the blue economy?',
  },
  {
    id: 'faq-pillar-10',
    section: 'Pillar 10',
    category: 'Pillar 10',
    question: 'What healthcare quality and access commitments are outlined in Pillar 10?',
  },
  {
    id: 'faq-pillar-11',
    section: 'Pillar 11',
    category: 'Pillar 11',
    question: 'What technology, digital economy, and transparent state reforms are in Pillar 11?',
  },
  {
    id: 'faq-pillar-12',
    section: 'Pillar 12',
    category: 'Pillar 12',
    question: 'How does Pillar 12 address fairness, inequality, and social justice?',
  },
  {
    id: 'faq-financing',
    section: 'Financing',
    category: 'Financing',
    question: 'How will the NDC 2027–2031 Manifesto pay for its commitments?',
  },
  {
    id: 'faq-first-100-days',
    section: 'First 100 Days',
    category: 'First 100 Days',
    question: 'Which actions and priority reforms are scheduled for the First 100 Days?',
  },
  {
    id: 'faq-2031-scorecard',
    section: '2031 Scorecard',
    category: '2031 Scorecard',
    question: 'What measurable KPIs and delivery benchmarks make up the 2031 Scorecard?',
  },
];

let cachedFileFaqs: { mtimeMs: number; items: FaqItem[] } | null = null;

function normalizeSectionName(raw: unknown): string {
  if (typeof raw === 'number' && Number.isInteger(raw) && raw >= 1 && raw <= 12) {
    return `Pillar ${raw}`;
  }
  if (typeof raw !== 'string' || !raw.trim()) return 'General';
  const clean = raw.trim();
  const pillarMatch = /\bpillar\s*(\d{1,2})\b/i.exec(clean);
  if (pillarMatch) return `Pillar ${Number(pillarMatch[1])}`;
  if (/financ|how\s+we\s+will\s+pay/i.test(clean)) return 'Financing';
  if (/100\s*days/i.test(clean)) return 'First 100 Days';
  if (/2031|scorecard/i.test(clean)) return '2031 Scorecard';
  return clean;
}

function normalizeFaqItems(parsed: unknown): FaqItem[] {
  const list = Array.isArray(parsed)
    ? parsed
    : parsed && typeof parsed === 'object'
      ? ((parsed as Record<string, unknown>).faqs ??
          (parsed as Record<string, unknown>).items ??
          (parsed as Record<string, unknown>).questions ??
          [])
      : [];

  if (!Array.isArray(list)) return [];

  const items: FaqItem[] = [];
  for (let i = 0; i < list.length; i++) {
    const entry = list[i];
    if (typeof entry === 'string' && entry.trim()) {
      items.push({
        id: `faq-${i + 1}`,
        question: entry.trim(),
        section: 'General',
        category: 'General',
      });
      continue;
    }
    if (!entry || typeof entry !== 'object') continue;
    const obj = entry as Record<string, unknown>;
    const question =
      (typeof obj.question === 'string' && obj.question.trim()) ||
      (typeof obj.prompt === 'string' && obj.prompt.trim()) ||
      (typeof obj.q === 'string' && obj.q.trim()) ||
      '';
    if (!question) continue;

    const rawSection =
      typeof obj.pillar === 'number'
        ? obj.pillar
        : (obj.section ?? obj.category ?? obj.topic ?? 'General');
    const section = normalizeSectionName(rawSection);
    const category =
      typeof obj.category === 'string' && obj.category.trim() ? obj.category.trim() : section;

    items.push({
      id: typeof obj.id === 'string' && obj.id ? obj.id : `faq-${i + 1}`,
      question,
      section,
      category,
    });
  }
  return items;
}

async function loadFaqsFromDisk(): Promise<{ items: FaqItem[]; source: 'file' | 'fallback' }> {
  try {
    const stat = await fs.stat(FAQS_PATH);
    if (cachedFileFaqs && cachedFileFaqs.mtimeMs === stat.mtimeMs) {
      return { items: cachedFileFaqs.items, source: 'file' };
    }
    const raw = await fs.readFile(FAQS_PATH, 'utf8');
    const parsed = JSON.parse(raw) as unknown;
    const items = normalizeFaqItems(parsed);
    if (items.length === 0) {
      return { items: FALLBACK_FAQS, source: 'fallback' };
    }
    cachedFileFaqs = { mtimeMs: stat.mtimeMs, items };
    return { items, source: 'file' };
  } catch {
    return { items: FALLBACK_FAQS, source: 'fallback' };
  }
}

export async function handleHealthRequest() {
  let manifestoAvailable = false;
  try {
    await fs.access(MANIFESTO_PATH);
    manifestoAvailable = true;
  } catch {
    manifestoAvailable = false;
  }

  let dbReady = false;
  let policyUnitCount = 0;
  let verifiedQaCount = 0;
  if (!isPostgresMode()) {
    try {
      const idx = getInMemorySqliteIndex();
      dbReady = true;
      policyUnitCount = idx.policyUnits.length;
      verifiedQaCount = idx.verifiedQa.length;
    } catch {
      dbReady = false;
    }
  } else {
    dbReady = true;
  }

  return {
    status: 200,
    headers: { 'Cache-Control': 'no-store' },
    body: {
      status: 'ok',
      service: 'ndc-manifesto-bot',
      architecture: 'hybrid-search-3way-router',
      backend: isPostgresMode() ? 'postgres' : 'sqlite-fts5',
      dbPath: isPostgresMode() ? undefined : getDbPath(),
      dbReady,
      policyUnits: policyUnitCount,
      verifiedQa: verifiedQaCount,
      embedModel: LOCAL_EMBED_MODEL_ID,
      embedderWarmed: isEmbedderWarmed(),
      embedderError: getLastEmbedderError(),
      redisConfigured: isRedisConfigured(),
      manifestoAvailable,
      timestamp: new Date().toISOString(),
    },
  };
}

export async function handleFaqsRequest(searchParams: URLSearchParams) {
  let items: FaqItem[] = [];
  let source: 'database' | 'file' | 'fallback' = 'file';

  if (!isPostgresMode()) {
    try {
      const index = getInMemorySqliteIndex();
      if (index.verifiedQa.length > 0) {
        items = index.verifiedQa.map((qa) => ({
          id: qa.id,
          question: qa.question,
          section: normalizeSectionName(qa.pillar),
          category: qa.category,
        }));
        source = 'database';
      }
    } catch {
      // Fall back to disk JSON
    }
  }

  if (items.length === 0) {
    const disk = await loadFaqsFromDisk();
    items = disk.items;
    source = disk.source;
  }

  const sectionFilter = searchParams.get('section')?.trim().toLowerCase();
  const limitParam = Number(searchParams.get('limit') || 100);
  const limit = Number.isFinite(limitParam) && limitParam > 0 ? Math.min(250, limitParam) : 100;

  const filtered = sectionFilter
    ? items.filter(
        (item) =>
          item.section.toLowerCase() === sectionFilter ||
          item.category.toLowerCase().includes(sectionFilter)
      )
    : items;

  return {
    status: 200,
    headers: {
      'Cache-Control': 'public, max-age=60, stale-while-revalidate=300',
    },
    body: {
      faqs: filtered.slice(0, limit),
      total: filtered.length,
      source,
    },
  };
}

let cachedManifestoPages: Map<number, string> | null = null;
let cachedManifestoSha: string | null = null;

export async function handleManifestoPageRequest(searchParams: URLSearchParams) {
  const rawPage = Number(searchParams.get('page') || 0);
  if (!Number.isInteger(rawPage) || rawPage < 1 || rawPage > 80) {
    return {
      status: 400,
      headers: {} as Record<string, string>,
      body: { error: 'Choose a page between 1 and 80.' },
    };
  }

  const manifesto = await loadManifestoText();
  if (!manifesto) {
    return {
      status: 404,
      headers: {} as Record<string, string>,
      body: { error: 'Unable to open the manifesto right now. Try again shortly.' },
    };
  }

  if (!cachedManifestoPages || cachedManifestoSha !== manifesto.sha256) {
    cachedManifestoPages = parseManifestoPages(manifesto.text);
    cachedManifestoSha = manifesto.sha256;
  }

  const markdown = cachedManifestoPages.get(rawPage);
  if (markdown === undefined) {
    return {
      status: 404,
      headers: {} as Record<string, string>,
      body: { error: `Page ${rawPage} is not available.` },
    };
  }

  return {
    status: 200,
    headers: {
      'Cache-Control': 'public, max-age=300, stale-while-revalidate=600',
    },
    body: {
      page: rawPage,
      section: getManifestoSectionForPage(rawPage),
      markdown,
    },
  };
}

function timingSafeMatch(expected: string, candidate: string): boolean {
  if (!expected || !candidate) return false;
  const expectedDigest = crypto.createHash('sha256').update(expected, 'utf8').digest();
  const candidateDigest = crypto.createHash('sha256').update(candidate, 'utf8').digest();
  return crypto.timingSafeEqual(expectedDigest, candidateDigest);
}

export function extractCronSecret(getHeader: (name: string) => string | null | undefined): string {
  const cronHeader = getHeader('x-cron-secret')?.trim();
  if (cronHeader) return cronHeader;

  const authHeader = getHeader('authorization')?.trim();
  if (authHeader && /^Bearer\s+/i.test(authHeader)) {
    return authHeader.replace(/^Bearer\s+/i, '').trim();
  }
  return '';
}

export async function handleRefreshCacheRequest(params: {
  getHeader: (name: string) => string | null | undefined;
  forceQuery: boolean;
  body?: unknown;
}) {
  const expectedSecret = process.env.CRON_SECRET?.trim() || '';
  if (!expectedSecret) {
    return {
      status: 500,
      headers: {} as Record<string, string>,
      body: { error: 'CRON_SECRET is not configured on this service.' },
    };
  }

  const candidateSecret = extractCronSecret(params.getHeader);
  if (!timingSafeMatch(expectedSecret, candidateSecret)) {
    return {
      status: 401,
      headers: {} as Record<string, string>,
      body: { error: 'Unauthorized' },
    };
  }

  let force = params.forceQuery;
  let clearSemantic = false;
  if (params.body && typeof params.body === 'object') {
    const bodyObj = params.body as { force?: unknown; clearSemanticCache?: unknown };
    if (bodyObj.force === true) force = true;
    if (bodyObj.clearSemanticCache === true) clearSemantic = true;
  }

  try {
    const semanticCleared = clearSemantic ? await clearStaleSemanticCache() : undefined;
    const outcome = await refreshOrRotateContextCache({ force });
    return {
      status: outcome.ok ? 200 : 500,
      headers: {} as Record<string, string>,
      body: {
        ok: outcome.ok,
        force,
        ...(semanticCleared ? { semanticCleared } : {}),
        timestamp: new Date().toISOString(),
        results: outcome.results,
      },
    };
  } catch (err) {
    return {
      status: 500,
      headers: {} as Record<string, string>,
      body: {
        ok: false,
        error: err instanceof Error ? err.message : 'Failed to refresh context cache.',
      },
    };
  }
}

export function getClientIpFromHeaders(getHeader: (name: string) => string | null | undefined): string {
  const forwarded = getHeader('x-forwarded-for');
  if (forwarded) {
    const first = forwarded.split(',')[0]?.trim();
    if (first) return first;
  }
  const realIp = getHeader('x-real-ip')?.trim();
  if (realIp) return realIp;
  return '127.0.0.1';
}

function buildRateLimitHeaders(rl: RateLimitResult): Record<string, string> {
  return {
    'X-RateLimit-Limit': String(rl.limit),
    'X-RateLimit-Remaining': String(rl.remaining),
    'X-RateLimit-Reset': String(rl.reset),
  };
}

function sseHeaders(extra: Record<string, string>, rl: RateLimitResult): Record<string, string> {
  return {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-transform',
    Connection: 'keep-alive',
    'X-Accel-Buffering': 'no',
    ...buildRateLimitHeaders(rl),
    ...extra,
  };
}

function formatSse(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

function parseChatMessages(body: unknown): ChatTurnInput[] | null {
  if (!body || typeof body !== 'object') return null;
  const record = body as { messages?: unknown; query?: unknown };

  if (Array.isArray(record.messages) && record.messages.length > 0) {
    const parsed: ChatTurnInput[] = [];
    for (const item of record.messages) {
      if (!item || typeof item !== 'object') continue;
      const msg = item as { role?: unknown; content?: unknown };
      const role =
        msg.role === 'assistant' || msg.role === 'model'
          ? 'assistant'
          : msg.role === 'system'
            ? 'system'
            : 'user';
      const content = typeof msg.content === 'string' ? msg.content.trim() : '';
      if (content) {
        parsed.push({ role, content });
      }
    }
    return parsed.length > 0 ? parsed : null;
  }

  if (typeof record.query === 'string' && record.query.trim()) {
    return [{ role: 'user', content: record.query.trim() }];
  }

  return null;
}

export async function handleChatPipeline(params: {
  getHeader: (name: string) => string | null | undefined;
  rawBody: unknown;
  parseError?: boolean;
  signal: AbortSignal;
}): Promise<ServiceHttpResponse> {
  const requestStartMs = performance.now();
  const clientIp = getClientIpFromHeaders(params.getHeader);

  // Tier 1: Atomic sliding-window rate limiter (20 req/min per IP)
  const rl = await checkRateLimit(clientIp);
  if (!rl.allowed) {
    return {
      kind: 'json',
      status: 429,
      headers: {
        ...buildRateLimitHeaders(rl),
        'Retry-After': String(rl.retryAfter),
      },
      body: {
        error: 'You have sent too many questions. Wait a minute and try again.',
        retryAfter: rl.retryAfter,
      },
    };
  }

  if (params.parseError) {
    return {
      kind: 'json',
      status: 400,
      headers: buildRateLimitHeaders(rl),
      body: { error: 'Unable to read the request. Refresh the page and try again.' },
    };
  }

  const messages = parseChatMessages(params.rawBody);
  if (!messages) {
    return {
      kind: 'json',
      status: 400,
      headers: buildRateLimitHeaders(rl),
      body: { error: 'Enter a question and try again.' },
    };
  }

  const totalChars = messages.reduce((sum, m) => sum + m.content.length, 0);
  if (totalChars > MAX_TOTAL_CHARS) {
    return {
      kind: 'json',
      status: 400,
      headers: buildRateLimitHeaders(rl),
      body: {
        error: `This conversation reached the ${MAX_TOTAL_CHARS.toLocaleString()}-character limit. Start a new chat to keep asking.`,
      },
    };
  }

  const latestUserMessage = [...messages].reverse().find((m) => m.role === 'user');
  if (!latestUserMessage) {
    return {
      kind: 'json',
      status: 400,
      headers: buildRateLimitHeaders(rl),
      body: { error: 'Enter a question and try again.' },
    };
  }

  // 3-Way Fast Router: Tier 1 (Verified QA DB >= 0.90) -> Tier 2 (Out-of-Scope Refusal) -> Tier 3 (Top-5 Policy Units Synth)
  const standalone = isStandaloneQuery(messages);
  const cacheStatus: 'HIT' | 'MISS' | 'BYPASS' = standalone ? 'MISS' : 'BYPASS';

  let retrievalQuery = latestUserMessage.content;
  if (!standalone) {
    const priorUser = messages
      .slice(0, messages.lastIndexOf(latestUserMessage))
      .reverse()
      .find((m) => m.role === 'user');
    if (priorUser) {
      retrievalQuery = `${priorUser.content} ${latestUserMessage.content}`.slice(0, 1000);
    }
  }

  let retrieval: Awaited<ReturnType<typeof retrieveManifestoHybrid>>;
  try {
    retrieval = await retrieveManifestoHybrid(retrievalQuery, {
      topUnits: isCompositeMultiPartQuery(retrievalQuery) ? 7 : 6,
      topQa: 5,
      skipUnitsOnTier1: standalone,
    });
  } catch (err) {
    console.error('[api/chat] Hybrid retrieval error:', err instanceof Error ? err.message : err);
    return {
      kind: 'json',
      status: 500,
      headers: buildRateLimitHeaders(rl),
      body: { error: 'Unable to search the manifesto right now. Try again shortly.' },
    };
  }

  const backendRegion = `local-${retrieval.backend}`;

  // Tier 1: verified_qa similarity >= 0.90 -> instant verified DB answer (<50ms, 0 LLM calls)
  if (standalone && retrieval.tier1QaHit) {
    const qaHit = retrieval.tier1QaHit;
    const uiSources = buildUiSourcesFromCitations(
      qaHit.qa.citations,
      qaHit.qa.pages,
      getManifestoSectionForPage
    );
    const citations =
      uiSources.length > 0
        ? uiSourcesToParsedCitations(uiSources)
        : extractCitations(qaHit.qa.answer);
    const cleanAnswer = stripInlineBracketCitations(qaHit.qa.answer);
    const ttftMs = Math.max(1, Math.round(performance.now() - requestStartMs));

    const ssePayload =
      formatSse('meta', {
        cache: 'HIT',
        tier: 'tier1-verified-qa',
        region: backendRegion,
        ttftMs,
        score: Number(qaHit.cosine.toFixed(4)),
        qaId: qaHit.qa.id,
        retrievalMs: retrieval.timingsMs.totalMs,
        citations,
        uiSources,
      }) +
      formatSse('delta', { text: cleanAnswer }) +
      formatSse('done', {
        cache: 'HIT',
        tier: 'tier1-verified-qa',
        region: backendRegion,
        ttftMs,
        totalMs: ttftMs,
        citations,
        uiSources,
        citedPages: qaHit.qa.pages,
        grounding: {
          grounded: true,
          outOfScope: false,
          invalidPages: [],
          ungroundedClaims: [],
          verifiedFactCount: Math.max(citations.length, uiSources.length),
        },
      });

    return {
      kind: 'sse-buffer',
      status: 200,
      headers: sseHeaders(
        {
          'X-Cache': 'HIT',
          'X-Router-Tier': 'tier1-verified-qa',
          'X-Region': backendRegion,
          'X-Semantic-Score': qaHit.cosine.toFixed(4),
          'X-Retrieval-Ms': String(retrieval.timingsMs.totalMs),
          'X-TTFT-Ms': String(ttftMs),
        },
        rl
      ),
      ssePayload,
    };
  }

  // Tier 2: top policy_units score below refusal threshold -> conversational out-of-scope refusal (0 LLM calls)
  if (retrieval.isOutOfScope) {
    const closestUnit = retrieval.topPolicyUnits[0]?.unit;
    let closestHint = '';
    if (closestUnit && retrieval.topPolicySimilarity >= 0.5) {
      const colonIdx = closestUnit.pillar.indexOf(':');
      const secName = colonIdx > -1 ? closestUnit.pillar.slice(0, colonIdx).trim() : closestUnit.pillar;
      const secSub = colonIdx > -1 ? closestUnit.pillar.slice(colonIdx + 1).trim() : '';
      closestHint = secSub
        ? ` If you're exploring adjacent topics, **${secName}** covers ${secSub.toLowerCase()}.`
        : ` The closest section is **${secName}**.`;
    }
    const refusalText = `The NDC 2027–2031 Manifesto doesn't cover that topic.${closestHint} You can ask about security, food prices, the economy, jobs, power and fuel, education, health, infrastructure, governance, financing, the First 100 Days, or the 2031 Scorecard.`;
    const ttftMs = Math.max(1, Math.round(performance.now() - requestStartMs));

    const ssePayload =
      formatSse('meta', {
        cache: 'MISS',
        tier: 'tier2-out-of-scope',
        region: backendRegion,
        outOfScope: true,
        score: Number(retrieval.topPolicySimilarity.toFixed(4)),
        retrievalMs: retrieval.timingsMs.totalMs,
        ttftMs,
        uiSources: [],
      }) +
      formatSse('delta', { text: refusalText }) +
      formatSse('done', {
        cache: 'MISS',
        tier: 'tier2-out-of-scope',
        region: backendRegion,
        outOfScope: true,
        ttftMs,
        totalMs: ttftMs,
        citations: [],
        uiSources: [],
        citedPages: [],
        grounding: {
          grounded: true,
          outOfScope: true,
          invalidPages: [],
          ungroundedClaims: [],
          verifiedFactCount: 0,
        },
      });

    return {
      kind: 'sse-buffer',
      status: 200,
      headers: sseHeaders(
        {
          'X-Cache': 'MISS',
          'X-Router-Tier': 'tier2-out-of-scope',
          'X-Region': backendRegion,
          'X-Policy-Similarity': retrieval.topPolicySimilarity.toFixed(4),
          'X-Retrieval-Ms': String(retrieval.timingsMs.totalMs),
          'X-TTFT-Ms': String(ttftMs),
        },
        rl
      ),
      ssePayload,
    };
  }

  // Tier 3: Novel or multi-topic query -> pass ONLY top 5 policy_units (~1,500 tokens) to OpenAI-compatible synthesizer
  try {
    const syn = await synthesizeFromPolicyUnits({
      query: latestUserMessage.content,
      history: messages.slice(0, -1),
      topUnits: retrieval.topPolicyUnits,
      signal: params.signal,
    });

    if (params.signal.aborted) {
      return {
        kind: 'json',
        status: 499,
        headers: buildRateLimitHeaders(rl),
        body: { error: 'Client disconnected' },
      };
    }

    const totalMs = Math.max(1, Math.round(performance.now() - requestStartMs));
    const ssePayload =
      formatSse('meta', {
        cache: cacheStatus,
        tier: 'tier3-hybrid-synth',
        region: syn.provider,
        model: syn.model,
        ttftMs: totalMs,
        retrievalMs: retrieval.timingsMs.totalMs,
        promptTokensEstimated: syn.promptTokensEstimated,
        unitsPassed: syn.unitsPassed,
        citations: syn.citations,
        uiSources: syn.uiSources,
      }) +
      formatSse('delta', { text: syn.answer }) +
      formatSse('done', {
        cache: cacheStatus,
        tier: 'tier3-hybrid-synth',
        region: syn.provider,
        model: syn.model,
        outOfScope: syn.outOfScope,
        ttftMs: totalMs,
        totalMs,
        citations: syn.citations,
        uiSources: syn.uiSources,
        claimsAudit: syn.claimsAudit,
        citedPages: syn.citedPages,
        promptTokensEstimated: syn.promptTokensEstimated,
        grounding: {
          grounded: syn.groundingAudit.grounded,
          outOfScope: syn.groundingAudit.outOfScope,
          invalidPages: syn.groundingAudit.invalidPages,
          ungroundedClaims: syn.groundingAudit.ungroundedClaims,
          verifiedFactCount: syn.groundingAudit.verifiedFactCount,
          retriedForGrounding: syn.retriedForGrounding,
        },
        usage: {
          promptTokenCount: syn.promptTokensReported ?? syn.promptTokensEstimated,
          candidatesTokenCount: syn.completionTokensReported,
        },
      });

    return {
      kind: 'sse-buffer',
      status: 200,
      headers: sseHeaders(
        {
          'X-Cache': cacheStatus,
          'X-Router-Tier': 'tier3-hybrid-synth',
          'X-Region': syn.provider,
          'X-LLM-Model': syn.model,
          'X-Prompt-Tokens-Est': String(syn.promptTokensEstimated),
          'X-Retrieval-Ms': String(retrieval.timingsMs.totalMs),
          'X-TTFT-Ms': String(totalMs),
        },
        rl
      ),
      ssePayload,
    };
  } catch (err) {
    if (params.signal.aborted || (err instanceof Error && err.name === 'AbortError')) {
      return {
        kind: 'json',
        status: 499,
        headers: buildRateLimitHeaders(rl),
        body: { error: 'Client disconnected' },
      };
    }
    const rawMessage = err instanceof Error ? err.message : 'Upstream LLM error';
    console.error('[api/chat] Tier 3 synthesis failed:', rawMessage);
    const isBusy = /429|503|RESOURCE_EXHAUSTED|UNAVAILABLE/i.test(rawMessage);
    const status = isBusy ? 503 : 502;
    return {
      kind: 'json',
      status,
      headers: buildRateLimitHeaders(rl),
      body: {
        error: isBusy
          ? 'Too many questions are coming in right now. Wait a moment and try again.'
          : 'Unable to write an answer right now. Try again shortly.',
      },
    };
  }
}
