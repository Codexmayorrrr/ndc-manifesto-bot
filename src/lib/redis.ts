import crypto from 'node:crypto';
import { Redis } from '@upstash/redis';
import { postJsonHttp } from './http-pool';

export interface RateLimitResult {
  allowed: boolean;
  limit: number;
  remaining: number;
  reset: number;
  retryAfter: number;
}

export interface ActiveContextCacheRecord {
  cacheName: string;
  region: string;
  model: string;
  manifestoSha256: string;
  createdAt: string;
  expiresAt: string;
  ttlSeconds: number;
}

interface RedisAdapter {
  slidingWindowRateLimit(
    key: string,
    windowStart: number,
    now: number,
    member: string,
    windowMs: number
  ): Promise<number>;
  getString(key: string): Promise<string | null>;
  setString(key: string, value: string, ttlSeconds: number): Promise<void>;
  deleteByPrefixes(prefixes: string[]): Promise<number>;
}

const CONTEXT_CACHE_KEY_PREFIX = 'ndc:context_cache:v2:';
const LEGACY_CONTEXT_CACHE_PREFIX = 'ndc:context_cache:v1:';
const SEMANTIC_CACHE_REDIS_PREFIX = 'ndc:sem:';
const RATE_LIMIT_KEY_PREFIX = 'ndc:rl:v1:';

function getRedisEnv(): { url: string; token: string } | null {
  const url = process.env.UPSTASH_REDIS_REST_URL?.trim();
  const token = process.env.UPSTASH_REDIS_REST_TOKEN?.trim();
  if (!url) return null;
  if (!token && !url.startsWith('http://')) return null;
  return {
    url: url.replace(/\/+$/, ''),
    token: token || 'mock-token',
  };
}

/**
 * Fetch-compatible Upstash Redis REST adapter for http:// local mock servers.
 */
function createHttpMockRedisAdapter(baseUrl: string, token: string): RedisAdapter {
  const headers = {
    Authorization: `Bearer ${token}`,
  };

  return {
    async slidingWindowRateLimit(key, windowStart, now, member, windowMs) {
      const { status, data: payload } = await postJsonHttp<
        Array<{ result?: unknown; error?: string } | unknown>
      >(
        `${baseUrl}/pipeline`,
        headers,
        [
          ['ZREMRANGEBYSCORE', key, 0, windowStart],
          ['ZADD', key, now, member],
          ['ZCARD', key],
          ['PEXPIRE', key, windowMs],
        ],
        1500
      );

      if (status >= 400) {
        throw new Error(`Redis pipeline HTTP ${status}`);
      }

      const zcardEntry = Array.isArray(payload) ? payload[2] : undefined;
      if (zcardEntry && typeof zcardEntry === 'object' && 'error' in zcardEntry && zcardEntry.error) {
        throw new Error(String(zcardEntry.error));
      }
      const rawCount =
        zcardEntry && typeof zcardEntry === 'object' && 'result' in zcardEntry
          ? (zcardEntry as { result?: unknown }).result
          : zcardEntry;
      return Number(rawCount ?? 0);
    },

    async getString(key) {
      const { status, data: payload } = await postJsonHttp<{ result?: unknown; error?: string }>(
        baseUrl,
        headers,
        ['GET', key],
        1500
      );

      if (status >= 400) {
        throw new Error(`Redis GET HTTP ${status}`);
      }
      if (payload?.error) {
        throw new Error(payload.error);
      }
      if (payload?.result === null || payload?.result === undefined) {
        return null;
      }
      return typeof payload.result === 'string' ? payload.result : JSON.stringify(payload.result);
    },

    async setString(key, value, ttlSeconds) {
      const { status, data: payload } = await postJsonHttp<{ error?: string }>(
        baseUrl,
        headers,
        ['SET', key, value, 'EX', Math.max(1, Math.floor(ttlSeconds))],
        3000
      );

      if (status >= 400) {
        throw new Error(`Redis SET HTTP ${status}`);
      }
      if (payload?.error) {
        throw new Error(payload.error);
      }
    },

    async deleteByPrefixes(prefixes) {
      let deleted = 0;
      for (const prefix of prefixes) {
        const { status, data: payload } = await postJsonHttp<{ result?: unknown }>(
          baseUrl,
          headers,
          ['KEYS', `${prefix}*`],
          2000
        );
        if (status >= 400 || !Array.isArray(payload?.result) || payload.result.length === 0) {
          continue;
        }
        const keys = payload.result.map((k) => String(k));
        const delRes = await postJsonHttp<{ result?: number }>(
          baseUrl,
          headers,
          ['DEL', ...keys],
          2000
        );
        deleted += Number(delRes.data?.result ?? keys.length);
      }
      return deleted;
    },
  };
}

/**
 * Official @upstash/redis SDK adapter for production https:// endpoints.
 */
function createOfficialSdkRedisAdapter(url: string, token: string): RedisAdapter {
  const client = new Redis({
    url,
    token,
    automaticDeserialization: false,
    retry: {
      retries: 1,
      backoff: () => 25,
    },
  });

  return {
    async slidingWindowRateLimit(key, windowStart, now, member, windowMs) {
      const pipeline = client.pipeline();
      pipeline.zremrangebyscore(key, 0, windowStart);
      pipeline.zadd(key, { score: now, member });
      pipeline.zcard(key);
      pipeline.pexpire(key, windowMs);
      const results = await pipeline.exec<[number, number, number, number]>();
      return Number(results?.[2] ?? 0);
    },

    async getString(key) {
      const val = await client.get<string>(key);
      if (val === null || val === undefined) return null;
      return typeof val === 'string' ? val : JSON.stringify(val);
    },

    async setString(key, value, ttlSeconds) {
      await client.set(key, value, { ex: Math.max(1, Math.floor(ttlSeconds)) });
    },

    async deleteByPrefixes(prefixes) {
      let deleted = 0;
      for (const prefix of prefixes) {
        const keys = await client.keys(`${prefix}*`);
        if (Array.isArray(keys) && keys.length > 0) {
          deleted += Number(await client.del(...keys));
        }
      }
      return deleted;
    },
  };
}

let cachedAdapterKey: string | null = null;
let cachedAdapter: RedisAdapter | null = null;

function getRedisAdapter(): RedisAdapter | null {
  const env = getRedisEnv();
  if (!env) return null;

  const cacheKey = `${env.url}|${env.token}`;
  if (cachedAdapter && cachedAdapterKey === cacheKey) {
    return cachedAdapter;
  }

  cachedAdapter = env.url.startsWith('http://')
    ? createHttpMockRedisAdapter(env.url, env.token)
    : createOfficialSdkRedisAdapter(env.url, env.token);
  cachedAdapterKey = cacheKey;
  return cachedAdapter;
}

export function isRedisConfigured(): boolean {
  return getRedisEnv() !== null;
}

/**
 * Enforces an atomic sliding-window rate limit (default 20 req / 60,000 ms per IP)
 * using ZREMRANGEBYSCORE + ZADD + ZCARD + PEXPIRE in an Upstash Redis pipeline.
 */
export async function checkRateLimit(ip: string): Promise<RateLimitResult> {
  const limit = Math.max(1, Number(process.env.RATE_LIMIT_MAX || 20));
  const windowMs = Math.max(1000, Number(process.env.RATE_LIMIT_WINDOW_MS || 60_000));
  const now = Date.now();
  const windowStart = now - windowMs;
  const reset = Math.ceil((now + windowMs) / 1000);
  const windowSeconds = Math.max(1, Math.ceil(windowMs / 1000));

  const adapter = getRedisAdapter();
  if (!adapter) {
    return {
      allowed: true,
      limit,
      remaining: limit,
      reset,
      retryAfter: 0,
    };
  }

  const normalizedIp = (ip || 'unknown').trim() || 'unknown';
  const key = `${RATE_LIMIT_KEY_PREFIX}${normalizedIp}`;
  const member = `${now}:${crypto.randomUUID()}`;

  try {
    const count = await adapter.slidingWindowRateLimit(key, windowStart, now, member, windowMs);
    const allowed = count <= limit;
    const remaining = Math.max(0, limit - count);
    return {
      allowed,
      limit,
      remaining,
      reset,
      retryAfter: allowed ? 0 : windowSeconds,
    };
  } catch (err) {
    console.warn('[redis] checkRateLimit failed, failing open:', err instanceof Error ? err.message : err);
    return {
      allowed: true,
      limit,
      remaining: limit,
      reset,
      retryAfter: 0,
    };
  }
}

export function getContextCacheRedisKey(region: string): string {
  return `${CONTEXT_CACHE_KEY_PREFIX}${region}`;
}

/**
 * Reads the active Gemini Context Cache metadata for a region from Redis.
 * Returns null if missing, expired, or Redis is unavailable.
 */
export async function getActiveContextCache(region: string): Promise<ActiveContextCacheRecord | null> {
  const adapter = getRedisAdapter();
  if (!adapter) return null;

  try {
    const raw = await adapter.getString(getContextCacheRedisKey(region));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<ActiveContextCacheRecord>;
    if (!parsed || typeof parsed.cacheName !== 'string' || !parsed.cacheName) {
      return null;
    }
    if (parsed.expiresAt) {
      const expiresMs = Date.parse(parsed.expiresAt);
      if (Number.isFinite(expiresMs) && expiresMs <= Date.now()) {
        return null;
      }
    }
    return {
      cacheName: parsed.cacheName,
      region: parsed.region || region,
      model: parsed.model || (process.env.GEMINI_MODEL || 'gemini-3-flash-preview'),
      manifestoSha256: parsed.manifestoSha256 || '',
      createdAt: parsed.createdAt || new Date().toISOString(),
      expiresAt: parsed.expiresAt || new Date(Date.now() + 3600_000).toISOString(),
      ttlSeconds: Number(parsed.ttlSeconds || 86_400),
    };
  } catch (err) {
    console.warn(
      `[redis] getActiveContextCache(${region}) failed:`,
      err instanceof Error ? err.message : err
    );
    return null;
  }
}

/**
 * Persists the active Gemini Context Cache record for a region in Redis.
 */
export async function setActiveContextCache(
  region: string,
  record: ActiveContextCacheRecord
): Promise<void> {
  const adapter = getRedisAdapter();
  if (!adapter) return;

  const expiresMs = Date.parse(record.expiresAt);
  const ttlFromExpiry = Number.isFinite(expiresMs)
    ? Math.max(60, Math.ceil((expiresMs - Date.now()) / 1000))
    : Math.max(60, record.ttlSeconds);

  await adapter.setString(getContextCacheRedisKey(region), JSON.stringify(record), ttlFromExpiry);
}

/**
 * Deletes stale v1 context cache keys and legacy Redis semantic cache keys.
 */
export async function clearStaleRedisCacheEntries(): Promise<number> {
  const adapter = getRedisAdapter();
  if (!adapter) return 0;
  try {
    return await adapter.deleteByPrefixes([
      LEGACY_CONTEXT_CACHE_PREFIX,
      CONTEXT_CACHE_KEY_PREFIX,
      SEMANTIC_CACHE_REDIS_PREFIX,
    ]);
  } catch (err) {
    console.warn('[redis] clearStaleRedisCacheEntries failed:', err instanceof Error ? err.message : err);
    return 0;
  }
}
