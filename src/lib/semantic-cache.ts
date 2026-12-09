import crypto from 'node:crypto';
import { Index } from '@upstash/vector';
import { normalizeCitations, normalizeUiSources, type ParsedCitation } from './citations';
import { verifyGroundedResponse, type GroundingAuditResult } from './grounding-guardrail';
import { postJsonHttp } from './http-pool';
import {
  createGenAIClient,
  getConfiguredRegions,
  getCustomGeminiBaseUrl,
  getEmbedModel,
  loadManifestoText,
  type ChatTurnInput,
} from './gemini';
import { clearStaleRedisCacheEntries } from './redis';

export const SEMANTIC_CACHE_VERSION = 'v2-vision';
export const DEFAULT_SEMANTIC_CACHE_THRESHOLD = 0.95;

export interface SemanticCacheMetadata {
  answer?: string;
  response?: string;
  cachedAnswer?: string;
  text?: string;
  question?: string;
  pillar?: string;
  cacheVersion?: string;
  grounded?: boolean;
  citations?: ParsedCitation[];
  [key: string]: unknown;
}

export interface SemanticCacheLookupResult {
  hit: boolean;
  answer: string | null;
  score: number;
  citations: ParsedCitation[];
  matchedQuestion?: string;
}

interface VectorMatch {
  id: string | number;
  score: number;
  metadata?: SemanticCacheMetadata;
}

const ANAPHORA_PRONOUN_REGEX =
  /\b(it|its|itself|that|this|those|these|they|them|their|theirs|there|such|former|latter|same)\b/i;

const PRIOR_TURN_REFERENCE_REGEX =
  /\b(above|below|previous|earlier|prior|last|aforementioned|mentioned|said|explained|listed|stated|you|your)\b/i;

const ORDINAL_ITEM_REFERENCE_REGEX =
  /\b(first|second|third|fourth|fifth|next|other|final)\s+(one|point|item|option|part|pillar|section|target|step)\b/i;

const CONTINUATION_PREFIX_REGEX =
  /^(and|also|plus|moreover|but|however|so|then|well|ok|okay|yes|yeah|no|nope|please|now|why|how|when|where|which|explain|elaborate|clarify|expand|continue|summarize|simplify|compare|more|details|tell me more|what about|how about|and what|what else|anything else)\b/i;

/**
 * Returns false (BYPASS) when a multi-turn follow-up contains conversational
 * anaphora, ordinal references to prior assistant turns, or vague continuations.
 * Single-turn queries return true so they can benefit from semantic caching.
 */
export function isStandaloneQuery(messages: ChatTurnInput[]): boolean {
  const validMessages = messages.filter(
    (m) => m && (m.role === 'user' || m.role === 'assistant' || m.role === 'model') && m.content?.trim()
  );
  if (validMessages.length === 0) return false;

  let lastUserIndex = -1;
  for (let i = validMessages.length - 1; i >= 0; i--) {
    if (validMessages[i].role === 'user') {
      lastUserIndex = i;
      break;
    }
  }
  if (lastUserIndex === -1) return false;

  const priorTurns = validMessages.slice(0, lastUserIndex);
  if (priorTurns.length === 0) {
    return true;
  }

  const latestText = validMessages[lastUserIndex].content.trim();
  const wordCount = latestText.split(/\s+/).filter(Boolean).length;

  if (wordCount <= 4) {
    return false;
  }
  if (CONTINUATION_PREFIX_REGEX.test(latestText)) {
    return false;
  }
  if (ANAPHORA_PRONOUN_REGEX.test(latestText)) {
    return false;
  }
  if (PRIOR_TURN_REFERENCE_REGEX.test(latestText)) {
    return false;
  }
  if (ORDINAL_ITEM_REFERENCE_REGEX.test(latestText)) {
    return false;
  }

  return true;
}

function getVectorEnv(): { url: string; token: string } | null {
  const url = process.env.UPSTASH_VECTOR_REST_URL?.trim();
  const token = process.env.UPSTASH_VECTOR_REST_TOKEN?.trim();
  if (!url) return null;
  if (!token && !url.startsWith('http://')) return null;
  return {
    url: url.replace(/\/+$/, ''),
    token: token || 'mock-token',
  };
}

let cachedVectorIndexKey: string | null = null;
let cachedVectorIndex: Index<SemanticCacheMetadata> | null = null;

function getOfficialVectorIndex(url: string, token: string): Index<SemanticCacheMetadata> {
  const key = `${url}|${token}`;
  if (cachedVectorIndex && cachedVectorIndexKey === key) {
    return cachedVectorIndex;
  }
  cachedVectorIndex = new Index<SemanticCacheMetadata>({
    url,
    token,
    retry: {
      retries: 1,
      backoff: () => 25,
    },
  });
  cachedVectorIndexKey = key;
  return cachedVectorIndex;
}

async function queryVectorTopOne(
  vector: number[],
  signal?: AbortSignal
): Promise<VectorMatch | null> {
  const env = getVectorEnv();
  if (!env) return null;

  if (env.url.startsWith('http://')) {
    const { status, data: payload } = await postJsonHttp<
      | {
          result?: VectorMatch[];
          matches?: VectorMatch[];
          error?: string;
        }
      | VectorMatch[]
    >(
      `${env.url}/query`,
      { Authorization: `Bearer ${env.token}` },
      {
        vector,
        topK: 1,
        includeMetadata: true,
      },
      1500,
      signal
    );

    if (status >= 400) {
      throw new Error(`Vector query HTTP ${status}`);
    }

    if (!Array.isArray(payload) && payload?.error) {
      throw new Error(payload.error);
    }
    const list = Array.isArray(payload)
      ? payload
      : payload.result ?? payload.matches ?? [];
    return list[0] ?? null;
  }

  const index = getOfficialVectorIndex(env.url, env.token);
  const matches = await index.query<SemanticCacheMetadata>({
    vector,
    topK: 1,
    includeMetadata: true,
  });
  return matches?.[0] ?? null;
}

function hasGenAIConfig(): boolean {
  return Boolean(
    process.env.GEMINI_API_KEY?.trim() ||
      process.env.GOOGLE_API_KEY?.trim() ||
      process.env.GOOGLE_CLOUD_PROJECT?.trim() ||
      process.env.GEMINI_API_BASE_URL?.trim()
  );
}

const MAX_EMBED_CACHE_ENTRIES = 2000;
const EMBED_CACHE_TTL_MS = 10 * 60_000;
const embeddingLruCache = new Map<string, { values: number[]; expiresAt: number }>();

function getCachedEmbedding(cacheKey: string): number[] | null {
  const entry = embeddingLruCache.get(cacheKey);
  if (!entry) return null;
  if (Date.now() >= entry.expiresAt) {
    embeddingLruCache.delete(cacheKey);
    return null;
  }
  // Refresh LRU order
  embeddingLruCache.delete(cacheKey);
  embeddingLruCache.set(cacheKey, entry);
  return entry.values;
}

function setCachedEmbedding(cacheKey: string, values: number[]): void {
  if (embeddingLruCache.size >= MAX_EMBED_CACHE_ENTRIES) {
    const oldestKey = embeddingLruCache.keys().next().value;
    if (oldestKey !== undefined) {
      embeddingLruCache.delete(oldestKey);
    }
  }
  embeddingLruCache.set(cacheKey, {
    values,
    expiresAt: Date.now() + EMBED_CACHE_TTL_MS,
  });
}

/**
 * Generates an embedding vector for a query using gemini-embedding-001 / text-embedding-004.
 * Uses a bounded in-memory LRU cache for normalized query strings so repeated popular voter
 * questions skip redundant embedding network calls while still hitting Upstash Vector.
 */
export async function embedText(text: string, signal?: AbortSignal): Promise<number[] | null> {
  const clean = text.trim();
  if (!clean || !hasGenAIConfig()) return null;

  const model = getEmbedModel();
  const embedCacheKey = `${model}:${clean.toLowerCase().replace(/\s+/g, ' ')}`;
  const cachedValues = getCachedEmbedding(embedCacheKey);
  if (cachedValues) {
    return cachedValues;
  }

  const regions = getConfiguredRegions();
  const customBaseUrl = getCustomGeminiBaseUrl();
  let lastError: unknown;

  for (const region of regions) {
    if (signal?.aborted) {
      throw signal.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError');
    }

    try {
      const client = createGenAIClient(region);
      const res = await client.models.embedContent({
        model,
        contents: clean,
        config: {
          abortSignal: signal,
        },
      });
      const values = res.embeddings?.[0]?.values;
      if (Array.isArray(values) && values.length > 0) {
        setCachedEmbedding(embedCacheKey, values);
        return values;
      }
    } catch (err) {
      if (signal?.aborted) throw err;
      lastError = err;

      // Fallback for custom http:// mock servers that implement :embedContent instead of :batchEmbedContents
      if (customBaseUrl) {
        try {
          const res = await fetch(`${customBaseUrl}/v1beta/models/${encodeURIComponent(model)}:embedContent`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'x-vertex-region': region,
              ...(process.env.GEMINI_API_KEY
                ? { 'x-goog-api-key': process.env.GEMINI_API_KEY }
                : {}),
            },
            body: JSON.stringify({
              model: `models/${model}`,
              content: { parts: [{ text: clean }] },
            }),
            cache: 'no-store',
            signal,
          });
          if (res.ok) {
            const data = (await res.json()) as {
              embedding?: { values?: number[] };
              embeddings?: Array<{ values?: number[] }>;
            };
            const values = data.embedding?.values ?? data.embeddings?.[0]?.values;
            if (Array.isArray(values) && values.length > 0) {
              setCachedEmbedding(embedCacheKey, values);
              return values;
            }
          }
        } catch (fallbackErr) {
          if (signal?.aborted) throw fallbackErr;
        }
      }
    }
  }

  console.warn(
    '[semantic-cache] embedText failed across regions:',
    lastError instanceof Error ? lastError.message : lastError
  );
  return null;
}

/**
 * Looks up a standalone query in Upstash Vector and returns the cached cited
 * answer immediately when cosine similarity >= SEMANTIC_CACHE_THRESHOLD (0.95)
 * and the cached entry passes grounding + cache-version verification.
 */
export async function lookupSemanticCache(
  query: string,
  signal?: AbortSignal
): Promise<SemanticCacheLookupResult> {
  const miss: SemanticCacheLookupResult = {
    hit: false,
    answer: null,
    score: 0,
    citations: [],
  };

  if (!query.trim() || !getVectorEnv() || !hasGenAIConfig()) {
    return miss;
  }

  const threshold = Number(process.env.SEMANTIC_CACHE_THRESHOLD || DEFAULT_SEMANTIC_CACHE_THRESHOLD);
  const timeoutSignal = AbortSignal.timeout(1500);
  const combinedSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;

  try {
    const vector = await embedText(query, combinedSignal);
    if (!vector || vector.length === 0) {
      return miss;
    }

    const match = await queryVectorTopOne(vector, combinedSignal);
    if (!match || typeof match.score !== 'number' || match.score < threshold) {
      return {
        ...miss,
        score: match?.score ?? 0,
      };
    }

    const meta = match.metadata;
    if (meta?.cacheVersion !== SEMANTIC_CACHE_VERSION) {
      return miss;
    }

    const rawAnswer =
      meta?.answer ?? meta?.response ?? meta?.cachedAnswer ?? meta?.text ?? null;
    const answer = typeof rawAnswer === 'string' && rawAnswer.trim() ? rawAnswer.trim() : null;

    if (!answer) {
      return miss;
    }

    const citations = normalizeCitations(meta?.citations, answer);
    const uiSources = normalizeUiSources(undefined, citations);
    const manifesto = await loadManifestoText();
    if (manifesto) {
      const guard = verifyGroundedResponse({
        answer,
        manifestoMarkdown: manifesto.text,
        uiSources,
        outOfScope: false,
      });
      if (!guard.grounded) {
        return miss;
      }
    }

    return {
      hit: true,
      answer,
      score: match.score,
      citations,
      matchedQuestion: typeof meta?.question === 'string' ? meta.question : undefined,
    };
  } catch (err) {
    if (signal?.aborted) {
      throw err;
    }
    console.warn(
      '[semantic-cache] lookupSemanticCache bypassed due to error:',
      err instanceof Error ? err.message : err
    );
    return miss;
  }
}

/**
 * Saves a verified grounded standalone answer into Upstash Vector semantic cache.
 * Refuses to persist if the guardrail failed, outOfScope is true, or citations are absent.
 */
export async function saveVerifiedSemanticCacheEntry(params: {
  question: string;
  answer: string;
  audit?: GroundingAuditResult;
  signal?: AbortSignal;
}): Promise<{ saved: boolean; reason?: string }> {
  const question = params.question.trim();
  const answer = params.answer.trim();
  if (!question || !answer) {
    return { saved: false, reason: 'Empty question or answer.' };
  }
  const env = getVectorEnv();
  if (!env || !hasGenAIConfig()) {
    return { saved: false, reason: 'Semantic vector store or GenAI not configured.' };
  }

  let audit = params.audit;
  if (!audit) {
    const manifesto = await loadManifestoText();
    if (!manifesto) {
      return { saved: false, reason: 'Manifesto unavailable for grounding verification.' };
    }
    audit = verifyGroundedResponse({
      answer,
      manifestoMarkdown: manifesto.text,
      outOfScope: false,
    });
  }

  if (audit.outOfScope) {
    return { saved: false, reason: 'Refused saving out-of-scope response to semantic cache.' };
  }
  if (!audit.grounded || audit.invalidPages.length > 0 || audit.citedPages.length === 0) {
    return {
      saved: false,
      reason: `Grounding guardrail blocked cache write: ${audit.ungroundedClaims.join('; ') || 'no valid citations'}`,
    };
  }

  try {
    const vector = await embedText(question, params.signal);
    if (!vector || vector.length === 0) {
      return { saved: false, reason: 'Failed to compute question embedding.' };
    }

    const normalizedKey = question.toLowerCase().replace(/\s+/g, ' ');
    const id = `q-${crypto.createHash('sha256').update(normalizedKey).digest('hex').slice(0, 24)}`;
    const metadata: SemanticCacheMetadata = {
      question,
      answer,
      citations: audit.verifiedCitations,
      grounded: true,
      cacheVersion: SEMANTIC_CACHE_VERSION,
      cachedAt: new Date().toISOString(),
    };

    if (env.url.startsWith('http://')) {
      const { status } = await postJsonHttp(
        `${env.url}/upsert`,
        { Authorization: `Bearer ${env.token}` },
        [{ id, vector, metadata }],
        2000,
        params.signal
      );
      if (status >= 400) {
        return { saved: false, reason: `Vector upsert HTTP ${status}` };
      }
    } else {
      const index = getOfficialVectorIndex(env.url, env.token);
      await index.upsert([{ id, vector, metadata }]);
    }

    return { saved: true };
  } catch (err) {
    return {
      saved: false,
      reason: err instanceof Error ? err.message : String(err),
    };
  }
}

/**
 * Clears stale semantic cache entries from Upstash Vector, Redis, and local LRU cache.
 */
export async function clearStaleSemanticCache(): Promise<{
  vectorReset: boolean;
  redisKeysDeleted: number;
  lruCleared: number;
}> {
  const lruCleared = embeddingLruCache.size;
  embeddingLruCache.clear();
  const redisKeysDeleted = await clearStaleRedisCacheEntries();

  const env = getVectorEnv();
  let vectorReset = false;
  if (env) {
    try {
      if (env.url.startsWith('http://')) {
        const res = await fetch(`${env.url}/reset`, {
          method: 'POST',
          headers: { Authorization: `Bearer ${env.token}` },
        });
        vectorReset = res.ok;
      } else {
        const index = getOfficialVectorIndex(env.url, env.token);
        await index.reset();
        vectorReset = true;
      }
    } catch (err) {
      console.warn(
        '[semantic-cache] Failed resetting vector index:',
        err instanceof Error ? err.message : err
      );
    }
  }

  return { vectorReset, redisKeysDeleted, lruCleared };
}
