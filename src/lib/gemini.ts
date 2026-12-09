import crypto from 'node:crypto';
import dns from 'node:dns';
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  GoogleGenAI,
  ThinkingLevel,
  Type,
  type Content,
  type GenerateContentResponse,
  type GenerateContentResponseUsageMetadata,
  type Schema,
} from '@google/genai';
import {
  verifyGroundedResponse,
  type GroundingAuditResult,
  type StructuredManifestoResponse,
} from './grounding-guardrail';
import { getActiveContextCache, setActiveContextCache, type ActiveContextCacheRecord } from './redis';

dns.setDefaultResultOrder('ipv4first');

export interface ChatTurnInput {
  role: 'user' | 'assistant' | 'model' | 'system';
  content: string;
}

export interface ManifestoStreamSession {
  firstText: string;
  region: string;
  model: string;
  ttftMs: number;
  cachedContentUsed: boolean;
  initialUsage?: GenerateContentResponseUsageMetadata;
  iterator: AsyncIterator<GenerateContentResponse>;
  streamDoneAtFirstChunk: boolean;
  structuredPayload?: StructuredManifestoResponse;
  groundingAudit?: GroundingAuditResult;
  abortController: AbortController;
  cleanup: () => void;
}

export interface CacheRefreshRegionResult {
  region: string;
  action: 'extended' | 'rotated' | 'error';
  cacheName?: string;
  expiresAt?: string;
  error?: string;
}

export const MANIFESTO_SYSTEM_PROMPT = [
  'You are the official, non-partisan policy research assistant for the Nigeria Democratic Congress (NDC) Manifesto 2027–2031.',
  'Your ONLY authoritative source of truth is the full NDC 2027–2031 Manifesto document provided in your context, which begins with a Cross-Section Table of Contents and marks every page as `## [PAGE X]`.',
  '',
  'Strict Two-Stage Quote-First Grounding & Citation Rules:',
  '1. STAGE 1 (Verbatim Fact Extraction): Before answering, locate and extract ALL relevant verbatim facts, figures, tables, and quotes across ALL relevant sections (2026 baselines pp. 4–7, Pillars 1–12 pp. 11–64, Financing pp. 65–71, First 100 Days pp. 72–73, 2031 Scorecard p. 74, and Past Record pp. 75–76).',
  '2. Classify each extracted verbatim fact with exact integer `page` (from the `## [PAGE X]` heading directly surrounding that quote — NEVER cite Page 2 Contents or the Cross-Section Map, and NEVER attribute 2026 baseline figures like `54%` or `2026, IMF` from p. 25 or p. 70 to p. 74, which is the 2031 Scorecard) and one exact category: `2026_baseline`, `apc_record`, `ndc_proposal`, `financing`, `first_100_days`, or `2031_target`.',
  '3. CROSS-SECTION & DISCREPANCY RIGOR: When a topic spans multiple sections (e.g., Pillar policy + Financing + First 100 Days + 2031 Scorecard) or when the manifesto states differing numbers across pages (for example, `Below 35%` interest-to-revenue on pp. 25, 70, 71, 74 vs `below [30%]` in Fiscal Rule 5 on p. 69), extract BOTH quotes verbatim and report the exact discrepancy transparently.',
  '4. STAGE 2 (Synthesized Answer): Start directly with a concise Markdown heading (`### ...`) or cited executive sentence—NEVER write an uncited opening overview paragraph or uncited Discrepancy Note. Organize content with clean headings and bullet points derived STRICTLY from `extracted_facts`. EVERY non-heading line, bullet point, and narrative paragraph MUST include inline bracketed citations `[Pillar/Section, p. X]` inside that line itself (for example: `[Pillar 2, p. 18]`, `[Pillar 5, p. 34]`, `[Financing, p. 68]`, `[First 100 Days, p. 73]`, `[2031 Scorecard, p. 74]`, `[Past Record, p. 75]`, `[State of the Nation, p. 5]`).',
  '5. OUT-OF-SCOPE REFUSALS: Do NOT extrapolate, speculate, invent numbers, or cite external knowledge. If the NDC 2027–2031 Manifesto does not address the user question (for example: cryptocurrency regulation, Nigeria space program, nuclear weapons, or unrelated topics), set `out_of_scope: true`, keep `extracted_facts: []`, and state clearly in plain Markdown in `synthesized_answer` that the NDC 2027–2031 Manifesto does not contain any policy or commitment on that topic. NEVER invent synthetic placeholder tags like `[Out-of-Scope, pp. 1–80]`.',
].join('\n');

const STRUCTURED_MANIFESTO_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    extracted_facts: {
      type: Type.ARRAY,
      description:
        'Stage 1: Exhaustive verbatim quotes, table rows, and metrics extracted directly from the manifesto with exact page numbers before synthesizing the prose answer.',
      items: {
        type: Type.OBJECT,
        properties: {
          category: {
            type: Type.STRING,
            enum: [
              '2026_baseline',
              'apc_record',
              'ndc_proposal',
              'financing',
              'first_100_days',
              '2031_target',
            ],
          },
          quote: {
            type: Type.STRING,
            description: 'Verbatim quote or table row text from the cited manifesto page.',
          },
          page: {
            type: Type.INTEGER,
            description: 'Exact integer page number from `## [PAGE X]` (1..80).',
          },
          section: {
            type: Type.STRING,
            description:
              'Section name, e.g. Pillar 2, Pillar 5, Financing, First 100 Days, 2031 Scorecard, Past Record, State of the Nation.',
          },
        },
        required: ['category', 'quote', 'page', 'section'],
      },
    },
    out_of_scope: {
      type: Type.BOOLEAN,
      description:
        'Set to true ONLY if the manifesto does not address the question at all.',
    },
    contradictions_or_discrepancies: {
      type: Type.STRING,
      description:
        'Explicit summary of any conflicting or differing figures across manifesto pages, if observed.',
    },
    synthesized_answer: {
      type: Type.STRING,
      description:
        'Stage 2: Thorough bulleted Markdown answer grounded strictly in extracted_facts. Include inline [Pillar/Section, p. X] citations inside EVERY bullet, table row, and summary/discrepancy paragraph that states any fact, figure, or policy (do not leave any narrative summary or Discrepancy Note uncited).',
    },
  },
  required: ['extracted_facts', 'out_of_scope', 'synthesized_answer'],
};

const MANIFESTO_PATH = path.join(process.cwd(), 'data', 'manifesto_clean.md');

let cachedManifesto: { text: string; sha256: string; mtimeMs: number } | null = null;

/**
 * Dynamically loads the full ./data/manifesto_clean.md at runtime (never imported statically
 * so builds succeed even while data generation runs).
 */
export async function loadManifestoText(options?: {
  bypassMemo?: boolean;
}): Promise<{ text: string; sha256: string } | null> {
  try {
    const stat = await fs.stat(MANIFESTO_PATH);
    if (!options?.bypassMemo && cachedManifesto && cachedManifesto.mtimeMs === stat.mtimeMs) {
      return { text: cachedManifesto.text, sha256: cachedManifesto.sha256 };
    }
    const text = await fs.readFile(MANIFESTO_PATH, 'utf8');
    if (!text.trim()) return null;
    const sha256 = crypto.createHash('sha256').update(text).digest('hex');
    cachedManifesto = { text, sha256, mtimeMs: stat.mtimeMs };
    return { text, sha256 };
  } catch {
    return null;
  }
}

export function getGeminiModel(): string {
  return process.env.GEMINI_MODEL?.trim() || 'gemini-3-flash-preview';
}

export function getGeminiFallbackModels(): string[] {
  const primary = getGeminiModel();
  const extraRaw = process.env.GEMINI_FALLBACK_MODELS?.trim();
  const extras = extraRaw
    ? extraRaw.split(',').map((m) => m.trim()).filter(Boolean)
    : [
        'gemini-3-flash-preview',
        'gemini-3.5-flash-lite',
        'gemini-3.1-flash-lite',
        'gemini-flash-lite-latest',
        'gemini-3.7-flash',
      ];
  const unique: string[] = [primary];
  for (const candidate of extras) {
    if (!unique.includes(candidate)) unique.push(candidate);
  }
  return unique;
}

export function getEmbedModel(): string {
  return process.env.GEMINI_EMBED_MODEL?.trim() || 'gemini-embedding-001';
}

export function getCustomGeminiBaseUrl(): string | undefined {
  const raw = process.env.GEMINI_API_BASE_URL?.trim();
  return raw ? raw.replace(/\/+$/, '') : undefined;
}

export function isLocalMockBaseUrl(baseUrl?: string): boolean {
  if (!baseUrl) return false;
  return /^http:\/\/(127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\])(:\d+)?/i.test(baseUrl);
}

export function isVertexMode(): boolean {
  const explicit = process.env.GOOGLE_GENAI_USE_VERTEXAI?.trim().toLowerCase();
  if (explicit === 'true') return true;
  if (explicit === 'false') return false;
  const project = process.env.GOOGLE_CLOUD_PROJECT?.trim();
  const apiKey = process.env.GEMINI_API_KEY?.trim() || process.env.GOOGLE_API_KEY?.trim();
  return Boolean(project && !apiKey);
}

export function getConfiguredRegions(): string[] {
  const raw = process.env.VERTEX_REGIONS?.trim() || 'us-central1,europe-west1,us-east4';
  const list = raw
    .split(',')
    .map((r) => r.trim())
    .filter(Boolean);
  return list.length > 0 ? list : ['us-central1'];
}

const genAIClientPool = new Map<string, GoogleGenAI>();

/**
 * Builds (or returns a pooled) @google/genai client configured for either:
 * - Vertex AI multi-region (ADC on Cloud Run, or API key/mock baseUrl in sandbox)
 * - Gemini Developer API (GEMINI_API_KEY, v1beta)
 * - Custom GEMINI_API_BASE_URL (e.g., local HTTP mock upstream server)
 */
export function createGenAIClient(
  region: string,
  extraHeaders?: Record<string, string>
): GoogleGenAI {
  const customBaseUrl = getCustomGeminiBaseUrl();
  const apiKey = process.env.GEMINI_API_KEY?.trim() || process.env.GOOGLE_API_KEY?.trim() || undefined;
  const project = process.env.GOOGLE_CLOUD_PROJECT?.trim() || undefined;
  const useVertex = isVertexMode();
  const isLocalMock = isLocalMockBaseUrl(customBaseUrl);
  const hasExtraHeaders = Boolean(isLocalMock && extraHeaders && Object.keys(extraHeaders).length > 0);

  const poolKey = `${useVertex ? 'v' : 'g'}|${region}|${project ?? ''}|${apiKey ?? ''}|${customBaseUrl ?? ''}`;
  if (!hasExtraHeaders) {
    const existing = genAIClientPool.get(poolKey);
    if (existing) {
      return existing;
    }
  }

  const httpOptions: {
    baseUrl?: string;
    headers?: Record<string, string>;
    retryOptions: { attempts: number };
  } = {
    retryOptions: { attempts: 1 }, // We manage multi-region fallback + jittered backoff explicitly
  };

  if (customBaseUrl) {
    httpOptions.baseUrl = customBaseUrl;
    httpOptions.headers = {
      ...(isLocalMock && extraHeaders ? extraHeaders : {}),
      'x-vertex-region': region,
    };
  }

  let client: GoogleGenAI;
  if (useVertex) {
    const effectiveProject = project ?? (customBaseUrl ? 'local-mock-project' : undefined);
    const effectiveApiKey = isLocalMock
      ? (apiKey ?? 'local-mock-key')
      : !effectiveProject
        ? apiKey
        : undefined;

    client = new GoogleGenAI({
      vertexai: true,
      project: effectiveProject,
      location: region,
      ...(effectiveApiKey ? { apiKey: effectiveApiKey } : {}),
      httpOptions,
    });
  } else {
    client = new GoogleGenAI({
      vertexai: false,
      apiKey: apiKey || (customBaseUrl ? 'local-mock-key' : ''),
      ...(isLocalMock ? {} : { apiVersion: 'v1beta' }),
      httpOptions,
    });
  }

  if (!hasExtraHeaders) {
    genAIClientPool.set(poolKey, client);
  }
  return client;
}

/**
 * Extracts text from a GenerateContentResponse chunk without emitting warnings on thought parts.
 */
export function extractChunkText(chunk: GenerateContentResponse | undefined | null): string {
  const parts = chunk?.candidates?.[0]?.content?.parts;
  if (!Array.isArray(parts) || parts.length === 0) return '';
  let out = '';
  for (const part of parts) {
    if (part && typeof part.text === 'string' && part.thought !== true) {
      out += part.text;
    }
  }
  return out;
}

function toGenAIContents(messages: ChatTurnInput[]): Content[] {
  const cleaned: Content[] = [];
  for (const msg of messages) {
    const text = (msg.content ?? '').trim();
    if (!text) continue;
    const role: 'user' | 'model' =
      msg.role === 'assistant' || msg.role === 'model' ? 'model' : 'user';
    const prev = cleaned[cleaned.length - 1];
    if (prev && prev.role === role) {
      prev.parts = [...(prev.parts ?? []), { text }];
    } else {
      cleaned.push({ role, parts: [{ text }] });
    }
  }
  if (cleaned.length > 0 && cleaned[0].role === 'model') {
    cleaned.shift();
  }
  return cleaned;
}

function parseStructuredManifestoJson(rawText: string): StructuredManifestoResponse {
  let cleaned = (rawText || '').trim();
  const fenced = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced) {
    cleaned = fenced[1].trim();
  }
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    cleaned = cleaned.slice(firstBrace, lastBrace + 1);
  }
  const parsed = JSON.parse(cleaned) as Partial<StructuredManifestoResponse>;
  return {
    extracted_facts: Array.isArray(parsed.extracted_facts) ? parsed.extracted_facts : [],
    out_of_scope: Boolean(parsed.out_of_scope),
    contradictions_or_discrepancies:
      typeof parsed.contradictions_or_discrepancies === 'string'
        ? parsed.contradictions_or_discrepancies
        : undefined,
    synthesized_answer:
      typeof parsed.synthesized_answer === 'string' ? parsed.synthesized_answer.trim() : '',
  };
}

function buildThinkingConfig(model: string): { thinkingLevel: ThinkingLevel } | undefined {
  if (/gemini-3/i.test(model) && !/lite/i.test(model)) {
    return { thinkingLevel: ThinkingLevel.LOW };
  }
  return undefined;
}

function getHttpStatusFromError(err: unknown): number | undefined {
  if (!err || typeof err !== 'object') return undefined;
  const anyErr = err as Record<string, unknown>;
  if (typeof anyErr.status === 'number') return anyErr.status;
  if (typeof anyErr.statusCode === 'number') return anyErr.statusCode;
  if (anyErr.cause && typeof anyErr.cause === 'object') {
    const causeStatus = getHttpStatusFromError(anyErr.cause);
    if (causeStatus !== undefined) return causeStatus;
  }
  if (typeof anyErr.message === 'string') {
    const match = /\b(404|429|500|502|503|504)\b/.exec(anyErr.message);
    if (match) return Number(match[1]);
  }
  return undefined;
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  if (!err || typeof err !== 'object') return false;
  const name = (err as { name?: unknown }).name;
  return name === 'AbortError';
}

function isDailyQuotaOrMissingModelError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  const status = getHttpStatusFromError(err);
  return (
    /GenerateRequestsPerDay|PerDayPerProjectPerModel|no longer available|NOT_FOUND/i.test(msg) &&
    (status === 429 || status === 404 || /RESOURCE_EXHAUSTED|NOT_FOUND/i.test(msg))
  );
}

function isRetryableUpstreamError(err: unknown): boolean {
  const status = getHttpStatusFromError(err);
  if (status === 429 || status === 503 || status === 502 || status === 504 || status === 500) {
    return true;
  }
  const msg = err instanceof Error ? err.message : String(err);
  return /RESOURCE_EXHAUSTED|UNAVAILABLE|ECONNRESET|ECONNREFUSED|ETIMEDOUT|fetch failed|network/i.test(
    msg
  );
}

function isCacheNotFoundError(err: unknown): boolean {
  const status = getHttpStatusFromError(err);
  if (status === 404) return true;
  const msg = err instanceof Error ? err.message : String(err);
  return /cachedContent|NOT_FOUND/i.test(msg) && /cache/i.test(msg);
}

async function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) {
    throw signal.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError');
  }
  if (ms <= 0) return;

  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);

    const onAbort = () => {
      clearTimeout(timer);
      reject(
        signal.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError')
      );
    };

    signal.addEventListener('abort', onAbort, { once: true });
  });
}

function computeJitteredBackoffMs(retryIndex: number): number {
  const baseMs = 80;
  const capMs = 1200;
  const expMs = Math.min(capMs, baseMs * Math.pow(2, retryIndex));
  const jitterMs = Math.floor(Math.random() * expMs * 0.5);
  return expMs + jitterMs;
}

const EMPTY_ASYNC_ITERATOR: AsyncIterator<GenerateContentResponse> = {
  async next() {
    return { done: true, value: undefined };
  },
};

/**
 * Opens a Gemini Flash response session (`temperature: 0.0`) with:
 * - Full-document Context Cache lookup in Redis (zero vector chunking)
 * - Full inline TOC + manifesto_clean.md fallback when explicit cachedContent is unavailable
 * - Two-stage structured JSON schema + server-side grounding verification on live Gemini API calls
 * - Low-latency pass-through SSE streaming in local mock load-test mode
 * - Multi-region/model failover + jittered exponential backoff on 429/503
 * - Immediate upstream abort when client request.signal aborts
 */
export async function openManifestoStream(params: {
  messages: ChatTurnInput[];
  signal: AbortSignal;
  requestStartMs: number;
  mockHeaders?: Record<string, string>;
}): Promise<ManifestoStreamSession> {
  const isLocalMock = isLocalMockBaseUrl(getCustomGeminiBaseUrl());
  const models = isLocalMock ? [getGeminiModel()] : getGeminiFallbackModels();
  const regions = getConfiguredRegions();
  const contents = toGenAIContents(params.messages);

  if (contents.length === 0) {
    throw new Error('At least one non-empty user message is required.');
  }

  const upstreamAbort = new AbortController();
  const onClientAbort = () => {
    upstreamAbort.abort(params.signal.reason ?? new DOMException('Client disconnected', 'AbortError'));
  };

  if (params.signal.aborted) {
    onClientAbort();
    throw new DOMException('Client disconnected', 'AbortError');
  }
  params.signal.addEventListener('abort', onClientAbort, { once: true });

  const cleanup = () => {
    params.signal.removeEventListener('abort', onClientAbort);
  };

  const exhaustedDailyModels = new Set<string>();
  const maxAttempts = isLocalMock
    ? Math.max(regions.length * 2, 4)
    : Math.max(regions.length * models.length, models.length * 2);

  let lastError: unknown;
  let forceInlineFallback = false;
  let modelCursor = 0;
  let correctionAttempts = 0;
  let requestContents: Content[] = contents;

  try {
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      if (upstreamAbort.signal.aborted) {
        throw new DOMException('Client disconnected', 'AbortError');
      }

      const activeModels = models.filter((m) => !exhaustedDailyModels.has(m));
      if (activeModels.length === 0) {
        break;
      }

      const region = regions[attempt % regions.length];
      const model = activeModels[modelCursor % activeModels.length];
      const client = createGenAIClient(region, params.mockHeaders);

      const cacheRecord = forceInlineFallback ? null : await getActiveContextCache(region);
      let cachedContentName =
        cacheRecord && cacheRecord.model === model ? cacheRecord.cacheName : undefined;

      const manifesto = await loadManifestoText();
      let inlineSystemInstruction: string | undefined;
      if (!cachedContentName) {
        inlineSystemInstruction = manifesto
          ? `${MANIFESTO_SYSTEM_PROMPT}\n\n--- NDC 2027-2031 MANIFESTO (FULL DOCUMENT) ---\n${manifesto.text}`
          : MANIFESTO_SYSTEM_PROMPT;
      }

      try {
        // Local HTTP mock mode keeps pure token streaming semantics (used by k6 & abort verification)
        if (isLocalMock) {
          const stream = await client.models.generateContentStream({
            model,
            contents,
            config: cachedContentName
              ? {
                  cachedContent: cachedContentName,
                  temperature: 0.0,
                  abortSignal: upstreamAbort.signal,
                }
              : {
                  systemInstruction: inlineSystemInstruction,
                  temperature: 0.0,
                  abortSignal: upstreamAbort.signal,
                },
          });

          const iterator = stream[Symbol.asyncIterator]();
          let firstText = '';
          let streamDoneAtFirstChunk = false;
          let initialUsage: GenerateContentResponseUsageMetadata | undefined;

          while (true) {
            if (upstreamAbort.signal.aborted) {
              await iterator.return?.(undefined);
              throw new DOMException('Client disconnected', 'AbortError');
            }

            const next = await iterator.next();
            if (next.done) {
              streamDoneAtFirstChunk = true;
              break;
            }

            if (next.value?.usageMetadata) {
              initialUsage = next.value.usageMetadata;
            }

            const chunkText = extractChunkText(next.value);
            if (chunkText) {
              firstText = chunkText;
              break;
            }
          }

          const ttftMs = Math.max(1, Math.round(performance.now() - params.requestStartMs));

          return {
            firstText,
            region,
            model,
            ttftMs,
            cachedContentUsed: Boolean(cachedContentName),
            initialUsage,
            iterator,
            streamDoneAtFirstChunk,
            abortController: upstreamAbort,
            cleanup,
          };
        }

        // Production Gemini Flash mode: two-stage quote-first structured JSON + grounding guardrail
        const thinkingConfig = buildThinkingConfig(model);
        const baseConfig = cachedContentName
          ? {
              cachedContent: cachedContentName,
              temperature: 0.0,
              maxOutputTokens: 8192,
              responseMimeType: 'application/json',
              responseSchema: STRUCTURED_MANIFESTO_SCHEMA,
              ...(thinkingConfig ? { thinkingConfig } : {}),
              abortSignal: upstreamAbort.signal,
            }
          : {
              systemInstruction: inlineSystemInstruction,
              temperature: 0.0,
              maxOutputTokens: 8192,
              responseMimeType: 'application/json',
              responseSchema: STRUCTURED_MANIFESTO_SCHEMA,
              ...(thinkingConfig ? { thinkingConfig } : {}),
              abortSignal: upstreamAbort.signal,
            };

        const stream = await client.models.generateContentStream({
          model,
          contents: requestContents,
          config: baseConfig,
        });

        let rawJson = '';
        let latestUsage: GenerateContentResponseUsageMetadata | undefined;
        for await (const chunk of stream) {
          if (upstreamAbort.signal.aborted) {
            throw new DOMException('Client disconnected', 'AbortError');
          }
          if (chunk.usageMetadata) {
            latestUsage = chunk.usageMetadata;
          }
          const partText = extractChunkText(chunk);
          if (partText) {
            rawJson += partText;
          }
        }

        const structuredPayload = parseStructuredManifestoJson(rawJson);
        const finalMarkdown =
          structuredPayload.synthesized_answer ||
          (structuredPayload.out_of_scope
            ? 'The NDC 2027–2031 Manifesto does not address this topic.'
            : '');

        const groundingAudit = manifesto
          ? verifyGroundedResponse({
              answer: finalMarkdown,
              manifestoMarkdown: manifesto.text,
              extractedFacts: structuredPayload.extracted_facts,
              outOfScope: structuredPayload.out_of_scope,
            })
          : undefined;

        if (
          groundingAudit &&
          !groundingAudit.grounded &&
          !structuredPayload.out_of_scope &&
          correctionAttempts < 1 &&
          attempt < maxAttempts - 1
        ) {
          correctionAttempts++;
          console.warn(
            `[gemini] Guardrail triggered 1-shot self-correction (${model}): ${groundingAudit.ungroundedClaims.slice(0, 2).join('; ')}`
          );
          requestContents = [
            ...contents,
            { role: 'model', parts: [{ text: rawJson }] },
            {
              role: 'user',
              parts: [
                {
                  text: [
                    `GROUNDING CORRECTION REQUIRED: Your previous output failed verification: ${groundingAudit.ungroundedClaims.join(' | ')}`,
                    'Fix ALL issues strictly using ONLY exact text inside each `## [PAGE X]` section:',
                    '1. Ensure every quote in `extracted_facts` literally appears on the exact integer `page` listed (never mix numbers from p. 25 or p. 70 onto p. 74).',
                    '2. Start `synthesized_answer` directly with a Markdown heading (`### ...`) and include inline `[Pillar/Section, p. X]` citations on EVERY sentence, bullet, and discrepancy note.',
                  ].join('\n'),
                },
              ],
            },
          ];
          continue;
        }

        const ttftMs = Math.max(1, Math.round(performance.now() - params.requestStartMs));

        return {
          firstText: finalMarkdown,
          region,
          model,
          ttftMs,
          cachedContentUsed: Boolean(cachedContentName),
          initialUsage: latestUsage,
          iterator: EMPTY_ASYNC_ITERATOR,
          streamDoneAtFirstChunk: true,
          structuredPayload,
          groundingAudit,
          abortController: upstreamAbort,
          cleanup,
        };
      } catch (err) {
        lastError = err;

        if (isAbortError(err, upstreamAbort.signal)) {
          throw err;
        }

        if (cachedContentName && (isCacheNotFoundError(err) || getHttpStatusFromError(err) === 400)) {
          forceInlineFallback = true;
          cachedContentName = undefined;
          continue;
        }

        if (!isLocalMock && isDailyQuotaOrMissingModelError(err)) {
          exhaustedDailyModels.add(model);
          console.warn(
            `[gemini] model=${model} unavailable or daily quota exhausted; failing over to next model candidate.`
          );
          continue;
        }

        if (isRetryableUpstreamError(err) && attempt < maxAttempts - 1) {
          // On transient 503 give the primary model one extra retry before stepping modelCursor
          const status = getHttpStatusFromError(err);
          if (status !== 503 || attempt % 2 === 1) {
            modelCursor++;
          }
          const delayMs = computeJitteredBackoffMs(attempt);
          console.warn(
            `[gemini] region=${region} model=${model} attempt=${attempt + 1}/${maxAttempts} failed (${err instanceof Error ? err.message : err}); failing over in ${delayMs}ms`
          );
          await abortableSleep(delayMs, upstreamAbort.signal);
          continue;
        }

        throw err;
      }
    }

    throw lastError instanceof Error ? lastError : new Error('All Gemini upstream attempts failed.');
  } catch (err) {
    cleanup();
    throw err;
  }
}

/**
 * Direct grounded inference helper used by offline evaluation scripts and programmatic callers.
 */
export async function generateGroundedManifestoAnswer(params: {
  query: string;
  signal?: AbortSignal;
}): Promise<{
  answer: string;
  model: string;
  region: string;
  cachedContentUsed: boolean;
  structuredPayload?: StructuredManifestoResponse;
  groundingAudit?: GroundingAuditResult;
  usage?: GenerateContentResponseUsageMetadata;
}> {
  const controller = new AbortController();
  const signal = params.signal ? AbortSignal.any([params.signal, controller.signal]) : controller.signal;
  const session = await openManifestoStream({
    messages: [{ role: 'user', content: params.query }],
    signal,
    requestStartMs: performance.now(),
  });

  let answer = session.firstText;
  try {
    if (!session.streamDoneAtFirstChunk) {
      while (true) {
        const next = await session.iterator.next();
        if (next.done) break;
        const txt = extractChunkText(next.value);
        if (txt) answer += txt;
      }
    }
    return {
      answer,
      model: session.model,
      region: session.region,
      cachedContentUsed: session.cachedContentUsed,
      structuredPayload: session.structuredPayload,
      groundingAudit: session.groundingAudit,
      usage: session.initialUsage,
    };
  } finally {
    session.cleanup();
  }
}

/**
 * Cron-only helper invoked by /api/internal/refresh-cache.
 * Loads the FULL TOC-prepended manifesto_clean.md into a single Gemini Context Cache
 * across configured regions and atomically rotates Redis.
 */
export async function refreshOrRotateContextCache(options?: {
  force?: boolean;
}): Promise<{ ok: boolean; results: CacheRefreshRegionResult[] }> {
  const force = Boolean(options?.force);
  const model = getGeminiModel();
  const regions = getConfiguredRegions();
  const customBaseUrl = getCustomGeminiBaseUrl();
  const ttlSeconds = Math.max(300, Number(process.env.CONTEXT_CACHE_TTL_SECONDS || 86_400));
  const minRemainingSeconds = Math.max(
    60,
    Number(process.env.CONTEXT_CACHE_MIN_REMAINING_SECONDS || 1800)
  );

  const manifesto = await loadManifestoText({ bypassMemo: true });
  if (!manifesto) {
    throw new Error('Cannot build context cache: ./data/manifesto_clean.md is missing or empty.');
  }

  const results: CacheRefreshRegionResult[] = [];

  for (const region of regions) {
    const client = createGenAIClient(region);
    try {
      const existing = await getActiveContextCache(region);
      const remainingSeconds = existing
        ? Math.floor((Date.parse(existing.expiresAt) - Date.now()) / 1000)
        : 0;

      if (
        !force &&
        existing &&
        existing.model === model &&
        existing.manifestoSha256 === manifesto.sha256 &&
        remainingSeconds >= minRemainingSeconds
      ) {
        try {
          const updated = await client.caches.update({
            name: existing.cacheName,
            config: { ttl: `${ttlSeconds}s` },
          });
          const expiresAt =
            updated.expireTime || new Date(Date.now() + ttlSeconds * 1000).toISOString();
          const record: ActiveContextCacheRecord = {
            ...existing,
            expiresAt,
            ttlSeconds,
          };
          await setActiveContextCache(region, record);
          results.push({
            region,
            action: 'extended',
            cacheName: existing.cacheName,
            expiresAt,
          });
          continue;
        } catch (updateErr) {
          if (!isCacheNotFoundError(updateErr)) {
            throw updateErr;
          }
        }
      }

      const created = await client.caches.create({
        model,
        config: {
          displayName: 'ndc-manifesto-2027-2031-full',
          systemInstruction: MANIFESTO_SYSTEM_PROMPT,
          contents: [{ role: 'user', parts: [{ text: manifesto.text }] }],
          ttl: `${ttlSeconds}s`,
        },
      });

      if (!created.name) {
        throw new Error(`caches.create returned empty name for region ${region}`);
      }

      let verifiedExpireTime = created.expireTime;
      try {
        const fetched = await client.caches.get({ name: created.name });
        if (fetched.expireTime) {
          verifiedExpireTime = fetched.expireTime;
        }
      } catch (verifyErr) {
        if (!isLocalMockBaseUrl(customBaseUrl)) {
          throw verifyErr;
        }
      }

      const expiresAt =
        verifiedExpireTime || new Date(Date.now() + ttlSeconds * 1000).toISOString();
      const newRecord: ActiveContextCacheRecord = {
        cacheName: created.name,
        region,
        model,
        manifestoSha256: manifesto.sha256,
        createdAt: new Date().toISOString(),
        expiresAt,
        ttlSeconds,
      };

      await setActiveContextCache(region, newRecord);
      results.push({
        region,
        action: 'rotated',
        cacheName: created.name,
        expiresAt,
      });
    } catch (err) {
      results.push({
        region,
        action: 'error',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const ok = results.some((r) => r.action !== 'error');
  return { ok, results };
}
