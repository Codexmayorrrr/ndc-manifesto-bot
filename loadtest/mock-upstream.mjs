#!/usr/bin/env node
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.MOCK_PORT || 4010);
const HOST = process.env.MOCK_HOST || '127.0.0.1';
const TTFT_MIN_MS = Number(process.env.MOCK_TTFT_MIN_MS || 90);
const TTFT_MAX_MS = Number(process.env.MOCK_TTFT_MAX_MS || 180);
const CHUNK_DELAY_MS = Number(process.env.MOCK_CHUNK_DELAY_MS || 25);
const VECTOR_DIM = 64;

const START_TIME = Date.now();

// ---------------------------------------------------------------------------
// Deterministic 64-dim normalized embeddings & cosine similarity
// ---------------------------------------------------------------------------

export function normalizeText(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/['’`]/g, '')
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function embedText(text, dim = VECTOR_DIM) {
  const norm = normalizeText(text);
  const seedKey = norm || '__empty__';
  const vec = new Array(dim);

  // Fill 64 dimensions deterministically using chained SHA-256 digests.
  let block = 0;
  let offset = 0;
  let digest = null;
  let sumSq = 0;

  for (let i = 0; i < dim; i++) {
    if (!digest || offset + 4 > digest.length) {
      digest = crypto.createHash('sha256').update(`${seedKey}#${block++}`).digest();
      offset = 0;
    }
    // Map signed int32 to [-1, 1]
    const val = digest.readInt32BE(offset) / 2147483648;
    offset += 4;
    vec[i] = val;
    sumSq += val * val;
  }

  const mag = Math.sqrt(sumSq) || 1;
  for (let i = 0; i < dim; i++) {
    vec[i] = Number((vec[i] / mag).toFixed(8));
  }
  return vec;
}

export function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length === 0 || b.length === 0) {
    return 0;
  }
  const len = Math.min(a.length, b.length);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = Number(a[i]) || 0;
    const vb = Number(b[i]) || 0;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom <= 0) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

// ---------------------------------------------------------------------------
// State & Metrics
// ---------------------------------------------------------------------------

const stats = {
  redis: { commands: 0, pipelines: 0, evals: 0 },
  vector: { queries: 0, upserts: 0 },
  gemini: {
    embedCalls: 0,
    streamCalls: 0,
    generateCalls: 0,
    cachedContentCalls: 0,
    abortedStreams: 0,
    completedStreams: 0,
    faultsInjected: 0,
    callsByRegion: {},
    errorsByRegion: {},
  },
};

function incMap(obj, key, delta = 1) {
  obj[key] = (obj[key] || 0) + delta;
}

// Fault map: region -> { status: number, remaining: number | null }
// remaining === null means persistent until cleared.
const faultRules = new Map();

// ---------------------------------------------------------------------------
// In-memory Upstash Redis Store (Strings, Hashes, Sorted Sets, TTL, Lua EVAL)
// ---------------------------------------------------------------------------

const redisStore = new Map(); // key -> { type: 'string'|'zset'|'hash', value: any, expireAt: number|null }
const scriptCache = new Map(); // sha1 -> script

function getRedisEntry(key) {
  const entry = redisStore.get(key);
  if (!entry) return null;
  if (entry.expireAt !== null && Date.now() >= entry.expireAt) {
    redisStore.delete(key);
    return null;
  }
  return entry;
}

function parseScoreBound(raw, isMax) {
  const s = String(raw).trim();
  if (s === '-inf') return { value: -Infinity, exclusive: false };
  if (s === '+inf' || s === 'inf') return { value: Infinity, exclusive: false };
  if (s.startsWith('(')) {
    return { value: Number(s.slice(1)), exclusive: true };
  }
  const num = Number(s);
  if (Number.isNaN(num)) {
    return { value: isMax ? Infinity : -Infinity, exclusive: false };
  }
  return { value: num, exclusive: false };
}

function inScoreRange(score, minBound, maxBound) {
  if (minBound.exclusive ? score <= minBound.value : score < minBound.value) return false;
  if (maxBound.exclusive ? score >= maxBound.value : score > maxBound.value) return false;
  return true;
}

class RedisError extends Error {
  constructor(message) {
    super(message);
    this.isRedisError = true;
  }
}

function executeRedisCommand(rawArgs, { fromEval = false } = {}) {
  if (!Array.isArray(rawArgs) || rawArgs.length === 0) {
    throw new RedisError('ERR empty command');
  }
  if (!fromEval) {
    stats.redis.commands += 1;
  }

  const cmd = String(rawArgs[0]).toUpperCase();
  const args = rawArgs.slice(1);

  switch (cmd) {
    case 'PING':
      return args.length > 0 ? String(args[0]) : 'PONG';

    case 'ECHO':
      return args.length > 0 ? String(args[0]) : '';

    case 'TYPE': {
      const entry = getRedisEntry(String(args[0]));
      return entry ? entry.type : 'none';
    }

    case 'GET': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return null;
      if (entry.type !== 'string') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      return entry.value;
    }

    case 'MGET': {
      return args.map((k) => {
        const entry = getRedisEntry(String(k));
        return entry && entry.type === 'string' ? entry.value : null;
      });
    }

    case 'SET': {
      const key = String(args[0]);
      const val = args[1] === null || args[1] === undefined ? '' : String(args[1]);
      const existing = getRedisEntry(key);
      let expireAt = null;
      let nx = false;
      let xx = false;
      let getPrev = false;
      let keepTtl = false;

      for (let i = 2; i < args.length; i++) {
        const opt = String(args[i]).toUpperCase();
        if (opt === 'EX' && i + 1 < args.length) {
          expireAt = Date.now() + Number(args[++i]) * 1000;
        } else if (opt === 'PX' && i + 1 < args.length) {
          expireAt = Date.now() + Number(args[++i]);
        } else if (opt === 'EXAT' && i + 1 < args.length) {
          expireAt = Number(args[++i]) * 1000;
        } else if (opt === 'PXAT' && i + 1 < args.length) {
          expireAt = Number(args[++i]);
        } else if (opt === 'NX') {
          nx = true;
        } else if (opt === 'XX') {
          xx = true;
        } else if (opt === 'GET') {
          getPrev = true;
        } else if (opt === 'KEEPTTL') {
          keepTtl = true;
        }
      }

      const prevValue = existing && existing.type === 'string' ? existing.value : null;
      if (nx && existing) return getPrev ? prevValue : null;
      if (xx && !existing) return getPrev ? null : null;
      if (keepTtl && existing) expireAt = existing.expireAt;

      redisStore.set(key, { type: 'string', value: val, expireAt });
      return getPrev ? prevValue : 'OK';
    }

    case 'SETEX': {
      const key = String(args[0]);
      const sec = Number(args[1]);
      const val = String(args[2] ?? '');
      redisStore.set(key, { type: 'string', value: val, expireAt: Date.now() + sec * 1000 });
      return 'OK';
    }

    case 'PSETEX': {
      const key = String(args[0]);
      const ms = Number(args[1]);
      const val = String(args[2] ?? '');
      redisStore.set(key, { type: 'string', value: val, expireAt: Date.now() + ms });
      return 'OK';
    }

    case 'MSET': {
      for (let i = 0; i + 1 < args.length; i += 2) {
        redisStore.set(String(args[i]), { type: 'string', value: String(args[i + 1] ?? ''), expireAt: null });
      }
      return 'OK';
    }

    case 'DEL':
    case 'UNLINK': {
      let removed = 0;
      for (const k of args) {
        if (getRedisEntry(String(k)) && redisStore.delete(String(k))) removed++;
      }
      return removed;
    }

    case 'EXISTS': {
      let count = 0;
      for (const k of args) {
        if (getRedisEntry(String(k))) count++;
      }
      return count;
    }

    case 'RENAME': {
      const src = String(args[0]);
      const dst = String(args[1]);
      const entry = getRedisEntry(src);
      if (!entry) throw new RedisError('ERR no such key');
      redisStore.delete(src);
      redisStore.set(dst, entry);
      return 'OK';
    }

    case 'INCR':
    case 'DECR':
    case 'INCRBY':
    case 'DECRBY': {
      const key = String(args[0]);
      const delta =
        cmd === 'INCR' ? 1 : cmd === 'DECR' ? -1 : cmd === 'INCRBY' ? Number(args[1]) : -Number(args[1]);
      const existing = getRedisEntry(key);
      let current = 0;
      let expireAt = null;
      if (existing) {
        if (existing.type !== 'string') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
        current = Number(existing.value);
        if (!Number.isInteger(current)) throw new RedisError('ERR value is not an integer or out of range');
        expireAt = existing.expireAt;
      }
      const next = current + delta;
      redisStore.set(key, { type: 'string', value: String(next), expireAt });
      return next;
    }

    case 'EXPIRE':
    case 'PEXPIRE': {
      const key = String(args[0]);
      const entry = getRedisEntry(key);
      if (!entry) return 0;
      const val = Number(args[1]);
      const ms = cmd === 'EXPIRE' ? val * 1000 : val;
      if (ms <= 0) {
        redisStore.delete(key);
        return 1;
      }
      entry.expireAt = Date.now() + ms;
      return 1;
    }

    case 'TTL':
    case 'PTTL': {
      const key = String(args[0]);
      const entry = getRedisEntry(key);
      if (!entry) return -2;
      if (entry.expireAt === null) return -1;
      const remMs = Math.max(0, entry.expireAt - Date.now());
      return cmd === 'TTL' ? Math.ceil(remMs / 1000) : remMs;
    }

    case 'ZADD': {
      const key = String(args[0]);
      let entry = getRedisEntry(key);
      if (!entry) {
        entry = { type: 'zset', value: new Map(), expireAt: null };
        redisStore.set(key, entry);
      } else if (entry.type !== 'zset') {
        throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      }

      let idx = 1;
      let nx = false;
      let xx = false;
      let ch = false;
      while (idx < args.length) {
        const flag = String(args[idx]).toUpperCase();
        if (flag === 'NX') { nx = true; idx++; }
        else if (flag === 'XX') { xx = true; idx++; }
        else if (flag === 'CH') { ch = true; idx++; }
        else if (flag === 'GT' || flag === 'LT') { idx++; }
        else break;
      }

      let added = 0;
      let changed = 0;
      for (; idx + 1 < args.length; idx += 2) {
        const score = Number(args[idx]);
        const member = String(args[idx + 1]);
        const exists = entry.value.has(member);
        if (nx && exists) continue;
        if (xx && !exists) continue;
        if (!exists) {
          entry.value.set(member, score);
          added++;
          changed++;
        } else if (entry.value.get(member) !== score) {
          entry.value.set(member, score);
          changed++;
        }
      }
      return ch ? changed : added;
    }

    case 'ZREMRANGEBYSCORE': {
      const key = String(args[0]);
      const entry = getRedisEntry(key);
      if (!entry) return 0;
      if (entry.type !== 'zset') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      const minBound = parseScoreBound(args[1], false);
      const maxBound = parseScoreBound(args[2], true);
      let removed = 0;
      for (const [member, score] of entry.value.entries()) {
        if (inScoreRange(score, minBound, maxBound)) {
          entry.value.delete(member);
          removed++;
        }
      }
      return removed;
    }

    case 'ZCARD': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return 0;
      if (entry.type !== 'zset') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      return entry.value.size;
    }

    case 'ZCOUNT': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return 0;
      if (entry.type !== 'zset') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      const minBound = parseScoreBound(args[1], false);
      const maxBound = parseScoreBound(args[2], true);
      let count = 0;
      for (const score of entry.value.values()) {
        if (inScoreRange(score, minBound, maxBound)) count++;
      }
      return count;
    }

    case 'ZSCORE': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return null;
      if (entry.type !== 'zset') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      const s = entry.value.get(String(args[1]));
      return s === undefined ? null : String(s);
    }

    case 'ZREM': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return 0;
      if (entry.type !== 'zset') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      let removed = 0;
      for (let i = 1; i < args.length; i++) {
        if (entry.value.delete(String(args[i]))) removed++;
      }
      return removed;
    }

    case 'ZRANGE':
    case 'ZREVRANGE': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return [];
      if (entry.type !== 'zset') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      const sorted = Array.from(entry.value.entries()).sort((a, b) =>
        cmd === 'ZRANGE' ? (a[1] - b[1] || a[0].localeCompare(b[0])) : (b[1] - a[1] || b[0].localeCompare(a[0]))
      );
      const len = sorted.length;
      let start = Number(args[1]);
      let stop = Number(args[2]);
      if (start < 0) start = Math.max(0, len + start);
      if (stop < 0) stop = len + stop;
      const withScores = args.slice(3).some((a) => String(a).toUpperCase() === 'WITHSCORES');
      const slice = start <= stop ? sorted.slice(start, stop + 1) : [];
      if (!withScores) return slice.map(([m]) => m);
      const out = [];
      for (const [m, s] of slice) {
        out.push(m, String(s));
      }
      return out;
    }

    case 'ZRANGEBYSCORE': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return [];
      if (entry.type !== 'zset') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      const minBound = parseScoreBound(args[1], false);
      const maxBound = parseScoreBound(args[2], true);
      const withScores = args.slice(3).some((a) => String(a).toUpperCase() === 'WITHSCORES');
      const items = Array.from(entry.value.entries())
        .filter(([, s]) => inScoreRange(s, minBound, maxBound))
        .sort((a, b) => a[1] - b[1] || a[0].localeCompare(b[0]));
      if (!withScores) return items.map(([m]) => m);
      const out = [];
      for (const [m, s] of items) out.push(m, String(s));
      return out;
    }

    case 'HSET': {
      const key = String(args[0]);
      let entry = getRedisEntry(key);
      if (!entry) {
        entry = { type: 'hash', value: new Map(), expireAt: null };
        redisStore.set(key, entry);
      } else if (entry.type !== 'hash') {
        throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      }
      let added = 0;
      for (let i = 1; i + 1 < args.length; i += 2) {
        const field = String(args[i]);
        if (!entry.value.has(field)) added++;
        entry.value.set(field, String(args[i + 1] ?? ''));
      }
      return added;
    }

    case 'HGET': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return null;
      if (entry.type !== 'hash') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      return entry.value.get(String(args[1])) ?? null;
    }

    case 'HGETALL': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return [];
      if (entry.type !== 'hash') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      const out = [];
      for (const [k, v] of entry.value.entries()) out.push(k, v);
      return out;
    }

    case 'HDEL': {
      const entry = getRedisEntry(String(args[0]));
      if (!entry) return 0;
      if (entry.type !== 'hash') throw new RedisError('WRONGTYPE Operation against a key holding the wrong kind of value');
      let removed = 0;
      for (let i = 1; i < args.length; i++) {
        if (entry.value.delete(String(args[i]))) removed++;
      }
      return removed;
    }

    case 'KEYS': {
      const pattern = String(args[0] || '*');
      const regex = new RegExp('^' + pattern.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.') + '$');
      const result = [];
      for (const key of redisStore.keys()) {
        if (getRedisEntry(key) && regex.test(key)) result.push(key);
      }
      return result;
    }

    case 'FLUSHDB':
    case 'FLUSHALL':
      redisStore.clear();
      return 'OK';

    case 'SCRIPT': {
      const sub = String(args[0] || '').toUpperCase();
      if (sub === 'LOAD') {
        const script = String(args[1] || '');
        const sha = crypto.createHash('sha1').update(script).digest('hex');
        scriptCache.set(sha, script);
        return sha;
      }
      if (sub === 'EXISTS') {
        return args.slice(1).map((sha) => (scriptCache.has(String(sha)) ? 1 : 0));
      }
      if (sub === 'FLUSH') {
        scriptCache.clear();
        return 'OK';
      }
      throw new RedisError(`ERR Unknown SCRIPT subcommand '${sub}'`);
    }

    case 'EVAL': {
      stats.redis.evals += 1;
      const script = String(args[0] || '');
      const numKeys = Number(args[1] || 0);
      const keys = args.slice(2, 2 + numKeys).map(String);
      const argv = args.slice(2 + numKeys).map((v) => (v === null || v === undefined ? '' : String(v)));
      const sha = crypto.createHash('sha1').update(script).digest('hex');
      scriptCache.set(sha, script);
      return evalRedisLua(script, keys, argv);
    }

    case 'EVALSHA': {
      stats.redis.evals += 1;
      const sha = String(args[0] || '');
      const script = scriptCache.get(sha);
      if (!script) {
        throw new RedisError('NOSCRIPT No matching script. Please use EVAL.');
      }
      const numKeys = Number(args[1] || 0);
      const keys = args.slice(2, 2 + numKeys).map(String);
      const argv = args.slice(2 + numKeys).map((v) => (v === null || v === undefined ? '' : String(v)));
      return evalRedisLua(script, keys, argv);
    }

    default:
      throw new RedisError(`ERR unknown command '${cmd}'`);
  }
}

// ---------------------------------------------------------------------------
// Lightweight Redis Lua Subset Interpreter (for rate limiter & atomic scripts)
// ---------------------------------------------------------------------------

function tokenizeLua(src) {
  const tokens = [];
  let i = 0;
  const len = src.length;
  const keywords = new Set([
    'local', 'if', 'then', 'elseif', 'else', 'end', 'for', 'do', 'while',
    'return', 'and', 'or', 'not', 'true', 'false', 'nil', 'function',
  ]);

  while (i < len) {
    const ch = src[i];
    if (/\s/.test(ch)) { i++; continue; }

    // Comments
    if (ch === '-' && src[i + 1] === '-') {
      if (src[i + 2] === '[' && src[i + 3] === '[') {
        const end = src.indexOf(']]', i + 4);
        i = end === -1 ? len : end + 2;
      } else {
        while (i < len && src[i] !== '\n') i++;
      }
      continue;
    }

    // Long string [[ ... ]]
    if (ch === '[' && src[i + 1] === '[') {
      const end = src.indexOf(']]', i + 2);
      const val = end === -1 ? src.slice(i + 2) : src.slice(i + 2, end);
      tokens.push({ type: 'string', value: val });
      i = end === -1 ? len : end + 2;
      continue;
    }

    // Quoted strings
    if (ch === '"' || ch === "'") {
      const quote = ch;
      i++;
      let str = '';
      while (i < len && src[i] !== quote) {
        if (src[i] === '\\' && i + 1 < len) {
          const esc = src[++i];
          if (esc === 'n') str += '\n';
          else if (esc === 't') str += '\t';
          else if (esc === 'r') str += '\r';
          else str += esc;
        } else {
          str += src[i];
        }
        i++;
      }
      i++; // closing quote
      tokens.push({ type: 'string', value: str });
      continue;
    }

    // Numbers
    if (/\d/.test(ch) || (ch === '.' && /\d/.test(src[i + 1] || ''))) {
      let numStr = '';
      while (i < len && /[0-9.eE+-]/.test(src[i])) {
        if ((src[i] === '+' || src[i] === '-') && numStr[numStr.length - 1]?.toLowerCase() !== 'e') break;
        numStr += src[i++];
      }
      tokens.push({ type: 'number', value: Number(numStr) });
      continue;
    }

    // Multi-char operators
    const two = src.slice(i, i + 2);
    if (['==', '~=', '<=', '>=', '..'].includes(two)) {
      tokens.push({ type: 'op', value: two });
      i += 2;
      continue;
    }

    // Single-char punctuation / operators
    if ('+-*/%^#(){}[],;:=.<>'.includes(ch)) {
      tokens.push({ type: 'op', value: ch });
      i++;
      continue;
    }

    // Identifiers & keywords
    if (/[a-zA-Z_]/.test(ch)) {
      let id = '';
      while (i < len && /[a-zA-Z0-9_]/.test(src[i])) id += src[i++];
      if (keywords.has(id)) {
        tokens.push({ type: 'kw', value: id });
      } else {
        tokens.push({ type: 'id', value: id });
      }
      continue;
    }

    i++;
  }

  tokens.push({ type: 'eof', value: '' });
  return tokens;
}

function luaTruthy(v) {
  return v !== null && v !== undefined && v !== false;
}

function toLuaReturn(val) {
  if (val === undefined || val === null || val === false) return null;
  if (val === true) return 1;
  if (Array.isArray(val)) return val.map(toLuaReturn);
  if (typeof val === 'object') {
    // Lua 1-indexed array table converted to JS array
    if (val.__isLuaTable) {
      const out = [];
      let idx = 1;
      while (Object.prototype.hasOwnProperty.call(val.map, String(idx))) {
        out.push(toLuaReturn(val.map[String(idx)]));
        idx++;
      }
      return out;
    }
  }
  return val;
}

function makeLuaTable(arr = []) {
  const map = {};
  for (let i = 0; i < arr.length; i++) {
    map[String(i + 1)] = arr[i];
  }
  return { __isLuaTable: true, map };
}

function evalRedisLua(script, keys, argv) {
  const tokens = tokenizeLua(script);
  let pos = 0;

  const peek = () => tokens[pos] || { type: 'eof', value: '' };
  const consume = () => tokens[pos++];
  const match = (type, value) => {
    const t = peek();
    if (t.type === type && (value === undefined || t.value === value)) {
      pos++;
      return t;
    }
    return null;
  };
  const expect = (type, value) => {
    const t = match(type, value);
    if (!t) throw new RedisError(`ERR Lua parse error near '${peek().value}'`);
    return t;
  };

  function parseBlock(stopKeywords) {
    const stmts = [];
    while (peek().type !== 'eof') {
      if (peek().type === 'kw' && stopKeywords.includes(peek().value)) break;
      if (match('op', ';')) continue;
      stmts.push(parseStatement());
    }
    return stmts;
  }

  function parseStatement() {
    const t = peek();
    if (t.type === 'kw' && t.value === 'local') {
      consume();
      if (match('kw', 'function')) {
        const name = expect('id').value;
        const fn = parseFunctionBody();
        return { type: 'local', names: [name], exprs: [{ type: 'fnval', fn }] };
      }
      const names = [expect('id').value];
      while (match('op', ',')) names.push(expect('id').value);
      const exprs = [];
      if (match('op', '=')) {
        exprs.push(parseExpr());
        while (match('op', ',')) exprs.push(parseExpr());
      }
      return { type: 'local', names, exprs };
    }

    if (t.type === 'kw' && t.value === 'if') {
      consume();
      const branches = [];
      const cond = parseExpr();
      expect('kw', 'then');
      branches.push({ cond, body: parseBlock(['elseif', 'else', 'end']) });
      while (match('kw', 'elseif')) {
        const eCond = parseExpr();
        expect('kw', 'then');
        branches.push({ cond: eCond, body: parseBlock(['elseif', 'else', 'end']) });
      }
      let elseBody = [];
      if (match('kw', 'else')) {
        elseBody = parseBlock(['end']);
      }
      expect('kw', 'end');
      return { type: 'if', branches, elseBody };
    }

    if (t.type === 'kw' && t.value === 'for') {
      consume();
      const varName = expect('id').value;
      expect('op', '=');
      const start = parseExpr();
      expect('op', ',');
      const stop = parseExpr();
      const step = match('op', ',') ? parseExpr() : { type: 'lit', value: 1 };
      expect('kw', 'do');
      const body = parseBlock(['end']);
      expect('kw', 'end');
      return { type: 'fornum', varName, start, stop, step, body };
    }

    if (t.type === 'kw' && t.value === 'while') {
      consume();
      const cond = parseExpr();
      expect('kw', 'do');
      const body = parseBlock(['end']);
      expect('kw', 'end');
      return { type: 'while', cond, body };
    }

    if (t.type === 'kw' && t.value === 'return') {
      consume();
      const exprs = [];
      if (peek().type !== 'eof' && !(peek().type === 'kw' && ['end', 'else', 'elseif'].includes(peek().value)) && !match('op', ';')) {
        exprs.push(parseExpr());
        while (match('op', ',')) exprs.push(parseExpr());
      }
      return { type: 'return', exprs };
    }

    const lhs = parsePrimary();
    if (match('op', '=')) {
      const rhs = parseExpr();
      return { type: 'assign', target: lhs, expr: rhs };
    }
    return { type: 'exprstmt', expr: lhs };
  }

  function parseFunctionBody() {
    expect('op', '(');
    const params = [];
    if (!match('op', ')')) {
      params.push(expect('id').value);
      while (match('op', ',')) params.push(expect('id').value);
      expect('op', ')');
    }
    const body = parseBlock(['end']);
    expect('kw', 'end');
    return { params, body };
  }

  function parseExpr() { return parseOr(); }
  function parseOr() {
    let left = parseAnd();
    while (match('kw', 'or')) left = { type: 'bin', op: 'or', left, right: parseAnd() };
    return left;
  }
  function parseAnd() {
    let left = parseCmp();
    while (match('kw', 'and')) left = { type: 'bin', op: 'and', left, right: parseCmp() };
    return left;
  }
  function parseCmp() {
    let left = parseConcat();
    while (peek().type === 'op' && ['<', '<=', '>', '>=', '==', '~='].includes(peek().value)) {
      const op = consume().value;
      left = { type: 'bin', op, left, right: parseConcat() };
    }
    return left;
  }
  function parseConcat() {
    let left = parseAdd();
    if (match('op', '..')) left = { type: 'bin', op: '..', left, right: parseConcat() };
    return left;
  }
  function parseAdd() {
    let left = parseMul();
    while (peek().type === 'op' && (peek().value === '+' || peek().value === '-')) {
      const op = consume().value;
      left = { type: 'bin', op, left, right: parseMul() };
    }
    return left;
  }
  function parseMul() {
    let left = parseUnary();
    while (peek().type === 'op' && ['*', '/', '%'].includes(peek().value)) {
      const op = consume().value;
      left = { type: 'bin', op, left, right: parseUnary() };
    }
    return left;
  }
  function parseUnary() {
    if (match('kw', 'not')) return { type: 'unary', op: 'not', expr: parseUnary() };
    if (match('op', '-')) return { type: 'unary', op: '-', expr: parseUnary() };
    if (match('op', '#')) return { type: 'unary', op: '#', expr: parseUnary() };
    return parsePrimary();
  }

  function parsePrimary() {
    let node;
    const t = peek();
    if (t.type === 'number' || t.type === 'string') {
      consume();
      node = { type: 'lit', value: t.value };
    } else if (match('kw', 'true')) {
      node = { type: 'lit', value: true };
    } else if (match('kw', 'false')) {
      node = { type: 'lit', value: false };
    } else if (match('kw', 'nil')) {
      node = { type: 'lit', value: null };
    } else if (match('op', '(')) {
      node = parseExpr();
      expect('op', ')');
    } else if (match('op', '{')) {
      const items = [];
      while (!match('op', '}')) {
        if (peek().type === 'id' && tokens[pos + 1]?.value === '=') {
          const k = consume().value;
          consume(); // =
          items.push({ key: k, expr: parseExpr() });
        } else if (match('op', '[')) {
          const keyExpr = parseExpr();
          expect('op', ']');
          expect('op', '=');
          items.push({ keyExpr, expr: parseExpr() });
        } else {
          items.push({ expr: parseExpr() });
        }
        if (!match('op', ',') && !match('op', ';')) {
          expect('op', '}');
          break;
        }
      }
      node = { type: 'table', items };
    } else if (t.type === 'id') {
      consume();
      node = { type: 'var', name: t.value };
    } else {
      throw new RedisError(`ERR unexpected Lua token '${t.value}'`);
    }

    while (true) {
      if (match('op', '.')) {
        const prop = expect('id').value;
        node = { type: 'index', target: node, key: { type: 'lit', value: prop } };
      } else if (match('op', '[')) {
        const key = parseExpr();
        expect('op', ']');
        node = { type: 'index', target: node, key };
      } else if (match('op', '(')) {
        const callArgs = [];
        if (!match('op', ')')) {
          callArgs.push(parseExpr());
          while (match('op', ',')) callArgs.push(parseExpr());
          expect('op', ')');
        }
        node = { type: 'call', callee: node, args: callArgs };
      } else {
        break;
      }
    }
    return node;
  }

  const ast = parseBlock([]);

  // Runtime environment
  const globalScope = {
    KEYS: makeLuaTable(keys),
    ARGV: makeLuaTable(argv),
    tonumber: (v) => {
      if (typeof v === 'number') return v;
      const n = Number(v);
      return Number.isNaN(n) ? null : n;
    },
    tostring: (v) => (v === null || v === undefined ? 'nil' : String(v)),
    type: (v) => {
      if (v === null || v === undefined) return 'nil';
      if (typeof v === 'number') return 'number';
      if (typeof v === 'string') return 'string';
      if (typeof v === 'boolean') return 'boolean';
      if (typeof v === 'function') return 'function';
      return 'table';
    },
    math: {
      __isLuaTable: true,
      map: {
        floor: Math.floor,
        ceil: Math.ceil,
        max: Math.max,
        min: Math.min,
        abs: Math.abs,
        random: (a, b) => {
          if (a === undefined) return Math.random();
          if (b === undefined) return Math.floor(Math.random() * Number(a)) + 1;
          return Math.floor(Math.random() * (Number(b) - Number(a) + 1)) + Number(a);
        },
      },
    },
    cjson: {
      __isLuaTable: true,
      map: {
        encode: (v) => JSON.stringify(toLuaReturn(v)),
        decode: (s) => JSON.parse(String(s)),
      },
    },
    redis: {
      __isLuaTable: true,
      map: {
        call: (...callArgs) => {
          const res = executeRedisCommand(callArgs, { fromEval: true });
          if (res === null) return false;
          if (Array.isArray(res)) return makeLuaTable(res);
          return res;
        },
        pcall: (...callArgs) => {
          try {
            const res = executeRedisCommand(callArgs, { fromEval: true });
            if (res === null) return false;
            if (Array.isArray(res)) return makeLuaTable(res);
            return res;
          } catch (err) {
            return { __isLuaTable: true, map: { err: err.message } };
          }
        },
      },
    },
  };

  function createScope(parent) {
    return { vars: Object.create(null), parent };
  }

  function lookupScope(scope, name) {
    let cur = scope;
    while (cur) {
      if (Object.prototype.hasOwnProperty.call(cur.vars, name)) return cur;
      cur = cur.parent;
    }
    return null;
  }

  function getVar(scope, name) {
    const found = lookupScope(scope, name);
    if (found) return found.vars[name];
    return globalScope[name] ?? null;
  }

  function setVar(scope, name, val) {
    const found = lookupScope(scope, name);
    if (found) found.vars[name] = val;
    else globalScope[name] = val;
  }

  const RETURN_SIGNAL = Symbol('return');

  function execBlock(stmts, scope) {
    for (const stmt of stmts) {
      const res = execStmt(stmt, scope);
      if (res && res.signal === RETURN_SIGNAL) return res;
    }
    return null;
  }

  function execStmt(stmt, scope) {
    switch (stmt.type) {
      case 'local': {
        const vals = stmt.exprs.map((e) => evalExpr(e, scope));
        stmt.names.forEach((name, idx) => {
          scope.vars[name] = vals[idx] !== undefined ? vals[idx] : null;
        });
        return null;
      }
      case 'assign': {
        const val = evalExpr(stmt.expr, scope);
        if (stmt.target.type === 'var') {
          setVar(scope, stmt.target.name, val);
        } else if (stmt.target.type === 'index') {
          const tbl = evalExpr(stmt.target.target, scope);
          const key = evalExpr(stmt.target.key, scope);
          if (tbl && tbl.__isLuaTable) {
            tbl.map[String(key)] = val;
          }
        }
        return null;
      }
      case 'if': {
        for (const br of stmt.branches) {
          if (luaTruthy(evalExpr(br.cond, scope))) {
            return execBlock(br.body, createScope(scope));
          }
        }
        if (stmt.elseBody.length > 0) {
          return execBlock(stmt.elseBody, createScope(scope));
        }
        return null;
      }
      case 'fornum': {
        const start = Number(evalExpr(stmt.start, scope));
        const stop = Number(evalExpr(stmt.stop, scope));
        const step = Number(evalExpr(stmt.step, scope));
        let guard = 0;
        for (let v = start; step > 0 ? v <= stop : v >= stop; v += step) {
          if (++guard > 10000) break;
          const loopScope = createScope(scope);
          loopScope.vars[stmt.varName] = v;
          const res = execBlock(stmt.body, loopScope);
          if (res && res.signal === RETURN_SIGNAL) return res;
        }
        return null;
      }
      case 'while': {
        let guard = 0;
        while (luaTruthy(evalExpr(stmt.cond, scope))) {
          if (++guard > 10000) break;
          const res = execBlock(stmt.body, createScope(scope));
          if (res && res.signal === RETURN_SIGNAL) return res;
        }
        return null;
      }
      case 'return': {
        const vals = stmt.exprs.map((e) => evalExpr(e, scope));
        return { signal: RETURN_SIGNAL, value: vals.length <= 1 ? (vals[0] ?? null) : vals };
      }
      case 'exprstmt':
        evalExpr(stmt.expr, scope);
        return null;
      default:
        return null;
    }
  }

  function evalExpr(expr, scope) {
    switch (expr.type) {
      case 'lit':
        return expr.value;
      case 'var':
        return getVar(scope, expr.name);
      case 'fnval': {
        const { params, body } = expr.fn;
        return (...fnArgs) => {
          const fnScope = createScope(scope);
          params.forEach((p, idx) => { fnScope.vars[p] = fnArgs[idx] ?? null; });
          const res = execBlock(body, fnScope);
          return res && res.signal === RETURN_SIGNAL ? res.value : null;
        };
      }
      case 'table': {
        const map = {};
        let arrayIdx = 1;
        for (const item of expr.items) {
          const val = evalExpr(item.expr, scope);
          if (item.key !== undefined) {
            map[item.key] = val;
          } else if (item.keyExpr !== undefined) {
            map[String(evalExpr(item.keyExpr, scope))] = val;
          } else {
            map[String(arrayIdx++)] = val;
          }
        }
        return { __isLuaTable: true, map };
      }
      case 'index': {
        const target = evalExpr(expr.target, scope);
        const key = evalExpr(expr.key, scope);
        if (target && target.__isLuaTable) {
          return target.map[String(key)] ?? null;
        }
        return null;
      }
      case 'unary': {
        const v = evalExpr(expr.expr, scope);
        if (expr.op === 'not') return !luaTruthy(v);
        if (expr.op === '-') return -Number(v);
        if (expr.op === '#') {
          if (typeof v === 'string') return v.length;
          if (v && v.__isLuaTable) {
            let n = 0;
            while (Object.prototype.hasOwnProperty.call(v.map, String(n + 1))) n++;
            return n;
          }
          return 0;
        }
        return null;
      }
      case 'bin': {
        if (expr.op === 'and') {
          const l = evalExpr(expr.left, scope);
          return luaTruthy(l) ? evalExpr(expr.right, scope) : l;
        }
        if (expr.op === 'or') {
          const l = evalExpr(expr.left, scope);
          return luaTruthy(l) ? l : evalExpr(expr.right, scope);
        }
        const l = evalExpr(expr.left, scope);
        const r = evalExpr(expr.right, scope);
        switch (expr.op) {
          case '+': return Number(l) + Number(r);
          case '-': return Number(l) - Number(r);
          case '*': return Number(l) * Number(r);
          case '/': return Number(l) / Number(r);
          case '%': return Number(l) % Number(r);
          case '..': return String(l ?? '') + String(r ?? '');
          case '==': return l === r;
          case '~=': return l !== r;
          case '<': return Number(l) < Number(r);
          case '<=': return Number(l) <= Number(r);
          case '>': return Number(l) > Number(r);
          case '>=': return Number(l) >= Number(r);
          default: return null;
        }
      }
      case 'call': {
        const fn = evalExpr(expr.callee, scope);
        if (typeof fn !== 'function') {
          throw new RedisError('ERR attempt to call a non-function value');
        }
        const callArgs = expr.args.map((a) => evalExpr(a, scope));
        return fn(...callArgs);
      }
      default:
        return null;
    }
  }

  const rootScope = createScope(null);
  const res = execBlock(ast, rootScope);
  return res && res.signal === RETURN_SIGNAL ? toLuaReturn(res.value) : null;
}

// ---------------------------------------------------------------------------
// In-memory Upstash Vector Store (Pre-seeded from ./data/top_100_faqs.json)
// ---------------------------------------------------------------------------

const vectorStore = new Map(); // id -> { id, vector, metadata, data }
let faqsSeededFromDisk = false;

function resolveFaqsPath() {
  if (process.env.MOCK_FAQS_PATH) {
    return path.resolve(process.env.MOCK_FAQS_PATH);
  }
  const fromCwd = path.resolve(process.cwd(), 'data/top_100_faqs.json');
  if (fs.existsSync(fromCwd)) return fromCwd;
  return path.resolve(__dirname, '../data/top_100_faqs.json');
}

function seedVectorsFromFaqs({ force = false } = {}) {
  if (faqsSeededFromDisk && !force) return 0;
  const faqsPath = resolveFaqsPath();
  if (!fs.existsSync(faqsPath)) {
    return 0;
  }
  try {
    const raw = JSON.parse(fs.readFileSync(faqsPath, 'utf8'));
    const list = Array.isArray(raw) ? raw : (raw.faqs || []);
    let count = 0;
    for (let i = 0; i < list.length; i++) {
      const faq = list[i];
      if (!faq || !faq.question) continue;
      const id = String(faq.id || `faq-${i + 1}`);
      const vector = Array.isArray(faq.vector) && faq.vector.length > 0
        ? faq.vector
        : embedText(faq.question);
      vectorStore.set(id, {
        id,
        vector,
        data: faq.question,
        metadata: {
          ...faq,
          id,
          question: faq.question,
          answer: faq.answer || '',
          citations: faq.citations || [],
        },
      });
      count++;
    }
    faqsSeededFromDisk = true;
    return count;
  } catch (err) {
    console.warn(`[mock-upstream] Failed to parse FAQs at ${faqsPath}: ${err.message}`);
    return 0;
  }
}

function ensureFaqsLoadedIfEmpty() {
  if (vectorStore.size === 0 && !faqsSeededFromDisk) {
    seedVectorsFromFaqs();
  }
}

// ---------------------------------------------------------------------------
// In-memory Gemini / Vertex Context Cache Store
// ---------------------------------------------------------------------------

const cachedContentsStore = new Map(); // shortId -> resource
let cachedContentSeq = 1;

function parseTtlSeconds(ttlStr) {
  if (!ttlStr) return 86400;
  if (typeof ttlStr === 'number') return ttlStr;
  const match = String(ttlStr).match(/^(\d+(?:\.\d+)?)s?$/);
  return match ? Number(match[1]) : 86400;
}

// ---------------------------------------------------------------------------
// HTTP Helpers
// ---------------------------------------------------------------------------

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => {
      if (chunks.length === 0) return resolve(null);
      const text = Buffer.concat(chunks).toString('utf8').trim();
      if (!text) return resolve(null);
      try {
        resolve(JSON.parse(text));
      } catch (err) {
        reject(new Error(`Invalid JSON body: ${err.message}`));
      }
    });
    req.on('error', reject);
  });
}

function sendJson(res, status, data) {
  const payload = JSON.stringify(data);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(payload),
  });
  res.end(payload);
}

function encodeRedisResult(value, useBase64) {
  if (!useBase64) return value;
  if (typeof value === 'string') return Buffer.from(value, 'utf8').toString('base64');
  if (Array.isArray(value)) return value.map((item) => encodeRedisResult(item, true));
  return value;
}

function extractRegion(pathname, headers) {
  const locMatch = pathname.match(/\/locations\/([^/]+)/);
  if (locMatch) return locMatch[1];
  const headerRegion = headers['x-vertex-region'] || headers['x-mock-region'];
  return headerRegion ? String(headerRegion) : 'us-central1';
}

function checkFaultInjection(region, headers) {
  const headerFail = headers['x-mock-fail-region'];
  if (headerFail) {
    const tokens = String(headerFail).split(',').map((s) => s.trim()).filter(Boolean);
    for (const token of tokens) {
      const [r, explicitStatus] = token.split(':');
      if (r === '*' || r === region) {
        const status = Number(explicitStatus || headers['x-mock-fail-status'] || 429);
        return status === 503 ? 503 : 429;
      }
    }
  }

  const rule = faultRules.get(region) || faultRules.get('*');
  if (rule) {
    if (rule.remaining === null) return rule.status;
    if (rule.remaining > 0) {
      rule.remaining -= 1;
      if (rule.remaining <= 0) {
        faultRules.delete(rule.key);
      }
      return rule.status;
    }
  }
  return null;
}

function extractEmbeddingText(body) {
  if (!body) return '';
  if (typeof body.content === 'string') return body.content;
  if (Array.isArray(body.content?.parts)) {
    return body.content.parts.map((p) => p?.text ?? '').join(' ');
  }
  if (typeof body.contents === 'string') return body.contents;
  if (Array.isArray(body.contents)) {
    return body.contents
      .map((c) => (typeof c === 'string' ? c : (c?.parts || []).map((p) => p?.text ?? '').join(' ')))
      .join(' ');
  }
  if (Array.isArray(body.contents?.parts)) {
    return body.contents.parts.map((p) => p?.text ?? '').join(' ');
  }
  if (Array.isArray(body.instances) && body.instances[0]) {
    const inst = body.instances[0];
    return typeof inst === 'string' ? inst : String(inst.content || inst.text || '');
  }
  if (body.text) return String(body.text);
  return '';
}

function extractPromptText(body) {
  if (!body) return '';
  const contents = body.contents;
  if (typeof contents === 'string') return contents;
  if (Array.isArray(contents)) {
    const last = contents[contents.length - 1];
    if (typeof last === 'string') return last;
    if (Array.isArray(last?.parts)) {
      return last.parts.map((p) => p?.text ?? '').join(' ');
    }
  }
  if (Array.isArray(contents?.parts)) {
    return contents.parts.map((p) => p?.text ?? '').join(' ');
  }
  return '';
}

function buildStreamChunks(promptText) {
  const topic = promptText
    ? promptText.replace(/[\r\n]+/g, ' ').slice(0, 80)
    : 'national development priorities';

  const parts = [
    `Based on the NDC 2027-2031 Manifesto regarding "${topic}", `,
    'the administration outlines targeted investments in job creation, ',
    'human capital development, and transparent public governance [Pillar 1, p. 12]. ',
    'Specifically, decentralized financing and regional agricultural hubs ',
    'will anchor implementation across all 36 states and the FCT [Pillar 2, p. 17]. ',
    'Accountability benchmarks will be published quarterly alongside fiscal audits [Pillar 8, p. 45].',
  ];
  return parts;
}

function randomIntBetween(min, max) {
  if (max <= min) return min;
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

// ---------------------------------------------------------------------------
// Route Handlers
// ---------------------------------------------------------------------------

async function handleRedisRequest(req, res, pathname) {
  const useBase64 = String(req.headers['upstash-encoding'] || '').toLowerCase() === 'base64';
  const cleanPath = pathname.replace(/^\/redis(?=\/|$)/, '') || '/';

  if (req.method === 'POST' && (cleanPath === '/' || cleanPath === '')) {
    const body = await readJsonBody(req);
    if (!Array.isArray(body)) {
      return sendJson(res, 400, { error: 'ERR expected JSON command array' });
    }
    try {
      const result = executeRedisCommand(body);
      return sendJson(res, 200, { result: encodeRedisResult(result, useBase64) });
    } catch (err) {
      return sendJson(res, 400, { error: err.message });
    }
  }

  if (req.method === 'POST' && (cleanPath === '/pipeline' || cleanPath === '/multi-exec')) {
    stats.redis.pipelines += 1;
    const body = await readJsonBody(req);
    if (!Array.isArray(body)) {
      return sendJson(res, 400, { error: 'ERR expected JSON array of commands' });
    }
    const results = body.map((cmdArr) => {
      try {
        const result = executeRedisCommand(cmdArr);
        return { result: encodeRedisResult(result, useBase64) };
      } catch (err) {
        return { error: err.message };
      }
    });
    return sendJson(res, 200, results);
  }

  // REST path-style Redis commands (e.g. GET /get/mykey or POST /set/k/v)
  const segments = cleanPath.split('/').filter(Boolean).map(decodeURIComponent);
  if (segments.length >= 1) {
    const body = req.method === 'POST' ? await readJsonBody(req) : null;
    if (body !== null && !Array.isArray(body) && typeof body !== 'object') {
      segments.push(String(body));
    }
    try {
      const result = executeRedisCommand(segments);
      return sendJson(res, 200, { result: encodeRedisResult(result, useBase64) });
    } catch (err) {
      return sendJson(res, 400, { error: err.message });
    }
  }

  return sendJson(res, 404, { error: 'ERR unsupported Redis path' });
}

async function handleVectorRequest(req, res, pathname) {
  ensureFaqsLoadedIfEmpty();
  const cleanPath = pathname.replace(/^\/vector(?=\/|$)/, '') || '/';

  if (cleanPath === '/info') {
    const first = vectorStore.values().next().value;
    const dim = first?.vector?.length || VECTOR_DIM;
    return sendJson(res, 200, {
      result: {
        vectorCount: vectorStore.size,
        pendingVectorCount: 0,
        indexSize: vectorStore.size * dim * 4,
        dimension: dim,
        similarityFunction: 'COSINE',
        namespaces: {
          '': {
            vectorCount: vectorStore.size,
            pendingVectorCount: 0,
          },
        },
      },
    });
  }

  if (cleanPath.startsWith('/query')) {
    stats.vector.queries += 1;
    const body = (await readJsonBody(req)) || {};
    const queryVec = Array.isArray(body.vector)
      ? body.vector
      : body.data
        ? embedText(String(body.data))
        : null;

    if (!queryVec) {
      return sendJson(res, 400, { error: 'vector or data is required for /query' });
    }

    const topK = Math.max(1, Number(body.topK || 10));
    const includeMetadata = Boolean(body.includeMetadata);
    const includeVectors = Boolean(body.includeVectors);
    const includeData = Boolean(body.includeData);

    const qLen = queryVec.length;
    let qNormSq = 0;
    for (let i = 0; i < qLen; i++) {
      const v = Number(queryVec[i]) || 0;
      qNormSq += v * v;
    }
    const qNorm = Math.sqrt(qNormSq) || 1;

    const formatResultItem = (entry, score) => {
      const item = { id: entry.id, score };
      if (includeMetadata && entry.metadata !== undefined) item.metadata = entry.metadata;
      if (includeVectors) item.vector = entry.vector;
      if (includeData && entry.data !== undefined) item.data = entry.data;
      return item;
    };

    if (topK === 1) {
      let bestEntry = null;
      let bestScore = -Infinity;
      for (const entry of vectorStore.values()) {
        const eVec = entry.vector;
        const len = qLen < eVec.length ? qLen : eVec.length;
        let dot = 0;
        let eNorm = entry._norm;
        if (eNorm === undefined) {
          let eSq = 0;
          for (let i = 0; i < eVec.length; i++) eSq += eVec[i] * eVec[i];
          eNorm = Math.sqrt(eSq) || 1;
          entry._norm = eNorm;
        }
        for (let i = 0; i < len; i++) {
          dot += queryVec[i] * eVec[i];
        }
        const score = Math.max(-1, Math.min(1, dot / (qNorm * eNorm)));
        if (score > bestScore) {
          bestScore = score;
          bestEntry = entry;
        }
      }
      return sendJson(res, 200, {
        result: bestEntry ? [formatResultItem(bestEntry, bestScore)] : [],
      });
    }

    const scored = [];
    for (const entry of vectorStore.values()) {
      const score = cosineSimilarity(queryVec, entry.vector);
      scored.push({ entry, score });
    }
    scored.sort((a, b) => b.score - a.score);

    const result = scored.slice(0, topK).map(({ entry, score }) => formatResultItem(entry, score));

    return sendJson(res, 200, { result });
  }

  if (cleanPath.startsWith('/upsert')) {
    stats.vector.upserts += 1;
    const body = await readJsonBody(req);
    const items = Array.isArray(body) ? body : [body];
    for (const item of items) {
      if (!item || !item.id) continue;
      const vec = Array.isArray(item.vector)
        ? item.vector
        : item.data
          ? embedText(String(item.data))
          : embedText(String(item.metadata?.question || item.id));
      vectorStore.set(String(item.id), {
        id: String(item.id),
        vector: vec,
        metadata: item.metadata ?? {},
        data: item.data,
      });
    }
    return sendJson(res, 200, { result: 'Success' });
  }

  if (cleanPath.startsWith('/fetch')) {
    const body = (await readJsonBody(req)) || {};
    const ids = Array.isArray(body.ids) ? body.ids : Array.isArray(body) ? body : [];
    const result = ids.map((id) => {
      const entry = vectorStore.get(String(id));
      if (!entry) return null;
      return {
        id: entry.id,
        vector: body.includeVectors ? entry.vector : undefined,
        metadata: body.includeMetadata !== false ? entry.metadata : undefined,
        data: body.includeData ? entry.data : undefined,
      };
    });
    return sendJson(res, 200, { result });
  }

  if (cleanPath.startsWith('/delete')) {
    const body = await readJsonBody(req);
    const ids = Array.isArray(body) ? body : Array.isArray(body?.ids) ? body.ids : [];
    let deleted = 0;
    for (const id of ids) {
      if (vectorStore.delete(String(id))) deleted++;
    }
    return sendJson(res, 200, { result: { deleted } });
  }

  if (cleanPath.startsWith('/reset')) {
    vectorStore.clear();
    return sendJson(res, 200, { result: 'Success' });
  }

  return sendJson(res, 404, { error: 'Unsupported vector endpoint' });
}

async function handleGeminiRequest(req, res, url) {
  const pathname = url.pathname;
  const region = extractRegion(pathname, req.headers);
  incMap(stats.gemini.callsByRegion, region, 1);

  const injectedStatus = checkFaultInjection(region, req.headers);
  if (injectedStatus !== null) {
    stats.gemini.faultsInjected += 1;
    incMap(stats.gemini.errorsByRegion, region, 1);
    // Drain request body before sending error response cleanly
    await readJsonBody(req).catch(() => null);
    return sendJson(res, injectedStatus, {
      error: {
        code: injectedStatus,
        message: `Injected mock fault (${injectedStatus}) for region ${region}`,
        status: injectedStatus === 429 ? 'RESOURCE_EXHAUSTED' : 'UNAVAILABLE',
      },
    });
  }

  const body = await readJsonBody(req);

  // 1. Embeddings (:embedContent, :batchEmbedContents, :predict)
  if (pathname.endsWith(':embedContent')) {
    stats.gemini.embedCalls += 1;
    const text = extractEmbeddingText(body);
    return sendJson(res, 200, {
      embedding: { values: embedText(text) },
    });
  }

  if (pathname.endsWith(':batchEmbedContents')) {
    stats.gemini.embedCalls += 1;
    const reqs = Array.isArray(body?.requests) ? body.requests : [];
    return sendJson(res, 200, {
      embeddings: reqs.map((r) => ({ values: embedText(extractEmbeddingText(r)) })),
    });
  }

  if (pathname.endsWith(':predict')) {
    stats.gemini.embedCalls += 1;
    const instances = Array.isArray(body?.instances) ? body.instances : [];
    return sendJson(res, 200, {
      predictions: instances.map((inst) => {
        const txt = typeof inst === 'string' ? inst : String(inst?.content || inst?.text || '');
        return {
          embeddings: {
            values: embedText(txt),
            statistics: { truncated: false, token_count: Math.max(1, txt.split(/\s+/).length) },
          },
        };
      }),
    });
  }

  // 2. Context Cache (/cachedContents)
  if (pathname.includes('/cachedContents')) {
    stats.gemini.cachedContentCalls += 1;
    const ccMatch = pathname.match(/\/cachedContents(?:\/([^/]+))?$/);
    const shortId = ccMatch?.[1] || null;
    const now = new Date();

    if (req.method === 'POST' && !shortId) {
      const id = `cc-${Date.now()}-${cachedContentSeq++}`;
      const projMatch = pathname.match(/\/projects\/([^/]+)\/locations\/([^/]+)/);
      const resourceName = projMatch
        ? `projects/${projMatch[1]}/locations/${projMatch[2]}/cachedContents/${id}`
        : `cachedContents/${id}`;
      const ttlSec = parseTtlSeconds(body?.ttl);
      const expireTime = body?.expireTime || new Date(now.getTime() + ttlSec * 1000).toISOString();

      const record = {
        name: resourceName,
        displayName: body?.displayName || 'ndc-manifesto-cache',
        model: body?.model || 'models/gemini-2.5-flash-lite',
        createTime: now.toISOString(),
        updateTime: now.toISOString(),
        expireTime,
        usageMetadata: { totalTokenCount: 42000 },
      };
      cachedContentsStore.set(id, record);
      return sendJson(res, 200, record);
    }

    if (req.method === 'GET' && !shortId) {
      return sendJson(res, 200, { cachedContents: Array.from(cachedContentsStore.values()) });
    }

    if (req.method === 'GET' && shortId) {
      const found = cachedContentsStore.get(shortId);
      if (!found) {
        return sendJson(res, 404, { error: { code: 404, message: 'CachedContent not found', status: 'NOT_FOUND' } });
      }
      return sendJson(res, 200, found);
    }

    if (req.method === 'PATCH' && shortId) {
      const found = cachedContentsStore.get(shortId);
      if (!found) {
        return sendJson(res, 404, { error: { code: 404, message: 'CachedContent not found', status: 'NOT_FOUND' } });
      }
      const ttlSec = parseTtlSeconds(body?.ttl);
      found.updateTime = now.toISOString();
      found.expireTime = body?.expireTime || new Date(now.getTime() + ttlSec * 1000).toISOString();
      return sendJson(res, 200, found);
    }

    if (req.method === 'DELETE' && shortId) {
      cachedContentsStore.delete(shortId);
      return sendJson(res, 200, {});
    }
  }

  // 3. Non-streaming generateContent
  if (pathname.endsWith(':generateContent')) {
    stats.gemini.generateCalls += 1;
    const promptText = extractPromptText(body);
    const fullText = buildStreamChunks(promptText).join('');
    const ttft = randomIntBetween(TTFT_MIN_MS, TTFT_MAX_MS);
    await new Promise((resolve) => setTimeout(resolve, ttft));
    return sendJson(res, 200, {
      candidates: [
        {
          content: { role: 'model', parts: [{ text: fullText }] },
          finishReason: 'STOP',
          index: 0,
        },
      ],
      usageMetadata: {
        promptTokenCount: 1500,
        candidatesTokenCount: 68,
        totalTokenCount: 1568,
      },
    });
  }

  // 4. Streaming generateContent (:streamGenerateContent)
  if (pathname.endsWith(':streamGenerateContent')) {
    stats.gemini.streamCalls += 1;
    const promptText = extractPromptText(body);
    const chunks = buildStreamChunks(promptText);

    const headerTtft = req.headers['x-mock-ttft-ms'];
    const ttftMs = headerTtft !== undefined
      ? Math.max(0, Number(headerTtft))
      : randomIntBetween(TTFT_MIN_MS, TTFT_MAX_MS);

    const headerChunkDelay = req.headers['x-mock-chunk-delay-ms'];
    const chunkDelayMs = headerChunkDelay !== undefined
      ? Math.max(0, Number(headerChunkDelay))
      : CHUNK_DELAY_MS;

    let completed = false;
    let aborted = false;
    const timers = new Set();

    const cleanupTimers = () => {
      for (const t of timers) clearTimeout(t);
      timers.clear();
    };

    const cleanupListeners = () => {
      res.off('close', handleDisconnect);
      if (req.socket) {
        req.socket.off('close', handleDisconnect);
      }
    };

    const handleDisconnect = () => {
      if (completed || aborted) return;
      aborted = true;
      stats.gemini.abortedStreams += 1;
      cleanupTimers();
      cleanupListeners();
    };

    // Listen on both res and socket after request body has finished reading
    res.on('close', handleDisconnect);
    if (req.socket) {
      req.socket.on('close', handleDisconnect);
    }

    const schedule = (fn, delay) => {
      const t = setTimeout(() => {
        timers.delete(t);
        if (!aborted && !completed) fn();
      }, delay);
      timers.add(t);
    };

    schedule(() => {
      if (aborted || res.destroyed) return;
      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        'Connection': 'keep-alive',
        'X-Mock-Region': region,
      });

      let idx = 0;
      const sendNextChunk = () => {
        if (aborted || res.destroyed || res.writableEnded) return;
        const isLast = idx === chunks.length - 1;
        const payload = {
          candidates: [
            {
              content: { role: 'model', parts: [{ text: chunks[idx] }] },
              index: 0,
              ...(isLast ? { finishReason: 'STOP' } : {}),
            },
          ],
          ...(isLast
            ? {
                usageMetadata: {
                  promptTokenCount: 1500,
                  candidatesTokenCount: 68,
                  totalTokenCount: 1568,
                },
              }
            : {}),
        };

        res.write(`data: ${JSON.stringify(payload)}\n\n`);
        idx += 1;

        if (isLast) {
          completed = true;
          stats.gemini.completedStreams += 1;
          cleanupTimers();
          cleanupListeners();
          res.end();
        } else {
          schedule(sendNextChunk, chunkDelayMs);
        }
      };

      sendNextChunk();
    }, ttftMs);

    return;
  }

  return sendJson(res, 404, { error: `Unsupported Gemini/Vertex endpoint: ${pathname}` });
}

async function handleMockControl(req, res, pathname) {
  if (pathname === '/health' || pathname === '/mock/health') {
    return sendJson(res, 200, { ok: true, vectors: vectorStore.size, redisKeys: redisStore.size });
  }

  if (pathname === '/mock/stats') {
    const activeFaults = {};
    for (const [k, v] of faultRules.entries()) {
      activeFaults[k] = { status: v.status, remaining: v.remaining };
    }
    return sendJson(res, 200, {
      uptimeMs: Date.now() - START_TIME,
      redis: { ...stats.redis, keysCount: redisStore.size },
      vector: { ...stats.vector, vectorsCount: vectorStore.size },
      gemini: {
        ...stats.gemini,
        callsByRegion: { ...stats.gemini.callsByRegion },
        errorsByRegion: { ...stats.gemini.errorsByRegion },
      },
      activeFaults,
    });
  }

  if (pathname === '/mock/fault') {
    if (req.method === 'GET') {
      const activeFaults = {};
      for (const [k, v] of faultRules.entries()) {
        activeFaults[k] = { status: v.status, remaining: v.remaining };
      }
      return sendJson(res, 200, { activeFaults });
    }

    if (req.method === 'DELETE') {
      faultRules.clear();
      return sendJson(res, 200, { cleared: true, activeFaults: {} });
    }

    if (req.method === 'POST') {
      const body = (await readJsonBody(req)) || {};
      if (body.reset || body.clear) {
        faultRules.clear();
      }
      if (body.regions && typeof body.regions === 'object') {
        for (const [r, cfg] of Object.entries(body.regions)) {
          const count = cfg?.count === undefined ? null : Number(cfg.count);
          if (count === 0) {
            faultRules.delete(r);
          } else {
            faultRules.set(r, {
              key: r,
              status: Number(cfg?.status || 429),
              remaining: count,
            });
          }
        }
      } else if (body.region) {
        const r = String(body.region);
        const count = body.count === undefined ? null : Number(body.count);
        if (count === 0 || body.active === false) {
          faultRules.delete(r);
        } else {
          faultRules.set(r, {
            key: r,
            status: Number(body.status || 429),
            remaining: count,
          });
        }
      }
      const activeFaults = {};
      for (const [k, v] of faultRules.entries()) {
        activeFaults[k] = { status: v.status, remaining: v.remaining };
      }
      return sendJson(res, 200, { activeFaults });
    }
  }

  if (pathname === '/mock/reset' && req.method === 'POST') {
    const body = (await readJsonBody(req)) || {};
    faultRules.clear();
    stats.redis = { commands: 0, pipelines: 0, evals: 0 };
    stats.vector = { queries: 0, upserts: 0 };
    stats.gemini = {
      embedCalls: 0,
      streamCalls: 0,
      generateCalls: 0,
      cachedContentCalls: 0,
      abortedStreams: 0,
      completedStreams: 0,
      faultsInjected: 0,
      callsByRegion: {},
      errorsByRegion: {},
    };
    if (body.full) {
      redisStore.clear();
      vectorStore.clear();
      cachedContentsStore.clear();
      faqsSeededFromDisk = false;
      seedVectorsFromFaqs({ force: true });
    }
    return sendJson(res, 200, { ok: true });
  }

  if (pathname === '/mock/reload-faqs' && req.method === 'POST') {
    const count = seedVectorsFromFaqs({ force: true });
    return sendJson(res, 200, { ok: true, loaded: count });
  }

  return sendJson(res, 404, { error: 'Not found' });
}

// ---------------------------------------------------------------------------
// Server Router
// ---------------------------------------------------------------------------

const VECTOR_PREFIXES = ['/query', '/upsert', '/info', '/fetch', '/delete', '/reset', '/vector'];
const REDIS_CMD_SET = new Set([
  'ping', 'echo', 'get', 'mget', 'set', 'setex', 'psetex', 'mset', 'del', 'unlink',
  'exists', 'rename', 'incr', 'decr', 'incrby', 'decrby', 'expire', 'pexpire',
  'ttl', 'pttl', 'zadd', 'zremrangebyscore', 'zcard', 'zcount', 'zscore', 'zrem',
  'zrange', 'zrevrange', 'zrangebyscore', 'hset', 'hget', 'hgetall', 'hdel',
  'keys', 'flushdb', 'flushall', 'script', 'eval', 'evalsha', 'type',
]);

function isVectorPath(pathname) {
  return VECTOR_PREFIXES.some((p) => pathname === p || pathname.startsWith(`${p}/`) || pathname.startsWith(`${p}-`));
}

function isGeminiPath(pathname) {
  return (
    pathname.startsWith('/v1/') ||
    pathname.startsWith('/v1beta/') ||
    pathname.startsWith('/v1beta1/') ||
    pathname.startsWith('/v1alpha/') ||
    pathname.includes('/cachedContents') ||
    pathname.includes(':embedContent') ||
    pathname.includes(':batchEmbedContents') ||
    pathname.includes(':streamGenerateContent') ||
    pathname.includes(':generateContent') ||
    pathname.includes(':predict')
  );
}

function isRedisPath(pathname) {
  if (pathname === '/' || pathname === '/pipeline' || pathname === '/multi-exec' || pathname.startsWith('/redis')) {
    return true;
  }
  const firstSeg = pathname.split('/').filter(Boolean)[0]?.toLowerCase();
  return firstSeg ? REDIS_CMD_SET.has(firstSeg) : false;
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
    const pathname = url.pathname;

    if (pathname === '/health' || pathname.startsWith('/mock/')) {
      return await handleMockControl(req, res, pathname);
    }
    if (isGeminiPath(pathname)) {
      return await handleGeminiRequest(req, res, url);
    }
    if (isVectorPath(pathname)) {
      return await handleVectorRequest(req, res, pathname);
    }
    if (isRedisPath(pathname)) {
      return await handleRedisRequest(req, res, pathname);
    }

    return sendJson(res, 404, { error: `Unknown route: ${req.method} ${pathname}` });
  } catch (err) {
    if (!res.headersSent) {
      return sendJson(res, 500, { error: err?.message || 'Internal mock error' });
    }
    res.destroy();
  }
});

// High-concurrency HTTP keep-alive tuning for k6 200-VU spike tests
server.keepAliveTimeout = 65000;
server.headersTimeout = 66000;
server.maxRequestsPerSocket = 0;

const seeded = seedVectorsFromFaqs();
server.listen(PORT, HOST, () => {
  console.log(
    `[mock-upstream] Listening on http://${HOST}:${PORT} (seeded ${seeded} FAQ vectors, dim=${VECTOR_DIM})`
  );
});

process.on('SIGINT', () => {
  server.close(() => process.exit(0));
});
process.on('SIGTERM', () => {
  server.close(() => process.exit(0));
});
