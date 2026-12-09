import fs from 'node:fs';
import path from 'node:path';
import Database from 'better-sqlite3';
import { Pool } from 'pg';

export interface PolicyUnitRecord {
  id: string;
  pillar: string;
  topic: string;
  pages: number[];
  baseline_2026: string;
  proposal: string;
  financing: string;
  first_100_days: string;
  target_2031: string;
  discrepancies: string;
  verbatim_text: string;
  embedding_384: Float32Array;
}

export interface VerifiedQaRecord {
  id: string;
  category: string;
  pillar: string;
  question: string;
  answer: string;
  citations: string[];
  pages: number[];
  embedding_384: Float32Array;
}

export interface Bm25Match {
  id: string;
  rank: number;
  score: number;
}

export interface VectorMatch {
  id: string;
  cosine: number;
}

const STOPWORDS = new Set([
  'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
  'do', 'does', 'did', 'will', 'would', 'should', 'could', 'can', 'may', 'might', 'must',
  'and', 'or', 'but', 'if', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
  'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
  'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there',
  'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
  'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
  'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'their', 'they', 'them',
  'it', 'its', 'you', 'your', 'we', 'our', 'he', 'she', 'his', 'her', 'as', 'per', 'etc',
  'ndc', 'manifesto', 'nigeria', 'nigerian', 'nigerians', 'government', 'plan', 'policy',
  'policies', 'proposal', 'proposals', 'propose', 'commit', 'commitment', 'commitments',
  'target', 'targets', 'does', 'say', 'tell', 'explain', 'detail', 'describe', 'list',
  'wetin', 'dem', 'dey', 'wey', 'abeg', 'una', 'shey', 'abi', 'wan', 'don', 'jare',
]);

/**
 * Expands everyday Nigerian English & Pidgin civic phrases (e.g. "NEPA", "blackout", "fuel price",
 * "garri", "danfo", "japa") into manifesto-native search concepts while stripping Pidgin particles.
 */
export function expandColloquialNigerianQuery(query: string): string {
  let normalized = query
    .replace(/\b(?:up\s+nepa|nepa\s+light|nepa|phcn|tcn)\b/gi, 'electricity power grid megawatts DisCos 10,000 MW')
    .replace(/\b(?:blackouts?|power\s+failures?|no\s+light|steady\s+light|constant\s+light|fix\s+light|give\s+light)\b/gi, 'electricity power grid collapse megawatts')
    .replace(/\b(?:fuel\s+price|pump\s+price|petrol\s+price|filling\s+stations?|fuel\s+subsidy|pms|diesel\s+price)\b/gi, 'petrol fuel pump price refinery subsidy autogas coupon')
    .replace(/\bgarri\b/gi, 'food inflation agriculture farming prices')
    .replace(/\b(?:food\s+cost|food\s+price|market\s+price)\b/gi, 'food inflation agriculture prices')
    .replace(/\b(?:danfo|okada|keke)\b/gi, 'Autogas CNG transport vehicles')
    .replace(/\b(?:japa|brain\s+drain)\b/gi, 'emigration youth jobs doctors skills')
    .replace(/\b(?:governor\s+boys|political\s+thugs)\b/gi, 'state policing safeguards governor abuse')
    .replace(/\bwetin\b/gi, 'what')
    .replace(/\b(?:no\s+go)\b/gi, 'will not')
    .replace(/\b(?:go\s+do|go\s+fit)\b/gi, 'will do')
    .replace(/\b(?:go\s+make|make\s+e)\b/gi, 'will make')
    .replace(/\bgo\b/gi, 'will')
    .replace(/\b(?:dem|una|dey|wey|abeg|shey|abi|jare|wahala)\b/gi, ' ');

  if (/\blight\b/i.test(query) && !/\bweight|tax|touch|rail|nepa|blackout|steady|constant|fix\b/i.test(query)) {
    normalized = `${normalized} electricity power grid megawatts`;
  }
  return normalized.replace(/\s+/g, ' ').trim();
}

export function getDbPath(): string {
  return process.env.NDC_DB_PATH?.trim() || path.join(process.cwd(), 'data', 'ndc_manifesto.db');
}

export function isPostgresMode(): boolean {
  return Boolean(process.env.DATABASE_URL?.trim());
}

export function encodeFloat32Blob(vec: Float32Array | number[]): Buffer {
  const arr = vec instanceof Float32Array ? vec : new Float32Array(vec);
  return Buffer.from(arr.buffer.slice(arr.byteOffset, arr.byteOffset + arr.byteLength));
}

export function decodeFloat32Blob(raw: Buffer | Uint8Array): Float32Array {
  const buf = Buffer.isBuffer(raw) ? raw : Buffer.from(raw);
  const copy = new Uint8Array(buf.byteLength);
  copy.set(buf);
  return new Float32Array(copy.buffer);
}

export function formatPgVector(vec: Float32Array | number[]): string {
  const parts: string[] = [];
  for (let i = 0; i < vec.length; i++) {
    parts.push(Number(vec[i]).toFixed(7));
  }
  return `[${parts.join(',')}]`;
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA <= 0 || normB <= 0) return 0;
  // Most BGE vectors are unit length (~1.0); multiplying avoids fast-path drift on unnormalized inputs
  const sim = dot / (Math.sqrt(normA) * Math.sqrt(normB));
  return Math.max(-1, Math.min(1, sim));
}

export function normalizeExactQuestion(text: string): string {
  return text
    .toLowerCase()
    .replace(/['’`]/g, '')
    .replace(/[^a-z0-9₦$%\s]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function extractSearchTerms(query: string): string[] {
  const cleaned = query
    .toLowerCase()
    .replace(/['’`]/g, '')
    .replace(/[^a-z0-9₦$%\s-]/g, ' ');
  const tokens = cleaned
    .split(/[\s-]+/)
    .map((t) => t.replace(/^[₦$%]+|[₦$%]+$/g, ''))
    .filter((t) => t.length >= 2 && !STOPWORDS.has(t));
  return Array.from(new Set(tokens)).slice(0, 16);
}

export function buildFts5MatchQuery(query: string): string {
  const terms = extractSearchTerms(query);
  if (terms.length === 0) return '';
  return terms.map((t) => `"${t.replace(/"/g, '')}"`).join(' OR ');
}

function parseNumberArray(raw: string | number[]): number[] {
  if (Array.isArray(raw)) return raw.map(Number).filter(Number.isFinite);
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) return parsed.map(Number).filter(Number.isFinite);
  } catch {
    // Fallback comma list
  }
  return String(raw || '')
    .split(/[\s,]+/)
    .map(Number)
    .filter(Number.isFinite);
}

function parseStringArray(raw: string | string[]): string[] {
  if (Array.isArray(raw)) return raw.map(String);
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) return parsed.map(String);
  } catch {
    // Ignore
  }
  return [];
}

// ---------------------------------------------------------------------------
// SQLite Backend (better-sqlite3 + FTS5 + in-memory Float32Array vector scan)
// ---------------------------------------------------------------------------

let sqliteDb: Database.Database | null = null;
let sqlitePathMemo: string | null = null;
let sqliteReadOnlyDb: Database.Database | null = null;
let sqliteReadOnlyPathMemo: string | null = null;

export interface QaFastLookupEntry {
  qa: VerifiedQaRecord;
  normalizedQuestion: string;
  qTerms: string[];
  qaCorpusLower: string;
}

export interface InMemorySqliteIndex {
  dbPath: string;
  mtimeMs: number;
  policyUnits: PolicyUnitRecord[];
  policyUnitById: Map<string, PolicyUnitRecord>;
  verifiedQa: VerifiedQaRecord[];
  verifiedQaById: Map<string, VerifiedQaRecord>;
  qaExactMap: Map<string, VerifiedQaRecord>;
  qaFastEntries: QaFastLookupEntry[];
}

let memoryIndex: InMemorySqliteIndex | null = null;

export function resetDbCaches(): void {
  memoryIndex = null;
  if (sqliteDb) {
    try {
      sqliteDb.close();
    } catch {
      // ignore
    }
    sqliteDb = null;
    sqlitePathMemo = null;
  }
  if (sqliteReadOnlyDb) {
    try {
      sqliteReadOnlyDb.close();
    } catch {
      // ignore
    }
    sqliteReadOnlyDb = null;
    sqliteReadOnlyPathMemo = null;
  }
}

export function openSqliteConnection(customPath?: string): Database.Database {
  const targetPath = customPath || getDbPath();
  if (sqliteDb && sqlitePathMemo === targetPath) {
    return sqliteDb;
  }
  if (sqliteDb) {
    try {
      sqliteDb.close();
    } catch {
      // ignore
    }
  }
  fs.mkdirSync(/* turbopackIgnore: true */ path.dirname(targetPath), { recursive: true });
  const db = new Database(/* turbopackIgnore: true */ targetPath);
  db.pragma('journal_mode = WAL');
  db.pragma('synchronous = NORMAL');
  db.pragma('cache_size = -64000');
  db.pragma('mmap_size = 268435456');
  db.pragma('temp_store = MEMORY');
  sqliteDb = db;
  sqlitePathMemo = targetPath;
  return db;
}

/**
 * Opens SQLite in read-only mode without creating WAL/SHM sidecars,
 * supporting read-only serverless filesystems such as Vercel (/var/task).
 */
export function openSqliteReadOnlyConnection(customPath?: string): Database.Database {
  const targetPath = customPath || getDbPath();
  if (sqliteReadOnlyDb && sqliteReadOnlyPathMemo === targetPath) {
    return sqliteReadOnlyDb;
  }
  if (sqliteReadOnlyDb) {
    try {
      sqliteReadOnlyDb.close();
    } catch {
      // ignore
    }
  }
  if (!fs.existsSync(/* turbopackIgnore: true */ targetPath)) {
    throw new Error(
      `SQLite database not found at ${targetPath}. Run "npx tsx scripts/seed_db.ts" to build the local Hybrid Search database.`
    );
  }
  const db = new Database(/* turbopackIgnore: true */ targetPath, { readonly: true });
  db.pragma('cache_size = -32000');
  db.pragma('temp_store = MEMORY');
  sqliteReadOnlyDb = db;
  sqliteReadOnlyPathMemo = targetPath;
  return db;
}

export function ensureSqliteSchema(db: Database.Database): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS policy_units (
      id TEXT PRIMARY KEY,
      pillar TEXT NOT NULL,
      topic TEXT NOT NULL,
      pages TEXT NOT NULL,
      baseline_2026 TEXT NOT NULL DEFAULT '',
      proposal TEXT NOT NULL DEFAULT '',
      financing TEXT NOT NULL DEFAULT '',
      first_100_days TEXT NOT NULL DEFAULT '',
      target_2031 TEXT NOT NULL DEFAULT '',
      discrepancies TEXT NOT NULL DEFAULT '',
      verbatim_text TEXT NOT NULL,
      embedding_384 BLOB NOT NULL
    );

    CREATE VIRTUAL TABLE IF NOT EXISTS policy_units_fts USING fts5(
      id UNINDEXED,
      pillar,
      topic,
      pages,
      baseline_2026,
      proposal,
      financing,
      first_100_days,
      target_2031,
      discrepancies,
      verbatim_text,
      tokenize = 'porter unicode61'
    );

    CREATE TABLE IF NOT EXISTS verified_qa (
      id TEXT PRIMARY KEY,
      category TEXT NOT NULL,
      pillar TEXT NOT NULL,
      question TEXT NOT NULL,
      answer TEXT NOT NULL,
      citations TEXT NOT NULL,
      pages TEXT NOT NULL,
      embedding_384 BLOB NOT NULL
    );

    CREATE VIRTUAL TABLE IF NOT EXISTS verified_qa_fts USING fts5(
      id UNINDEXED,
      pillar,
      question,
      answer,
      tokenize = 'porter unicode61'
    );
  `);
}

export function getInMemorySqliteIndex(): InMemorySqliteIndex {
  const dbPath = getDbPath();
  if (!fs.existsSync(/* turbopackIgnore: true */ dbPath)) {
    throw new Error(
      `SQLite database not found at ${dbPath}. Run "npx tsx scripts/seed_db.ts" to build the local Hybrid Search database.`
    );
  }
  const stat = fs.statSync(/* turbopackIgnore: true */ dbPath);
  if (memoryIndex && memoryIndex.dbPath === dbPath && memoryIndex.mtimeMs === stat.mtimeMs) {
    return memoryIndex;
  }

  const db = openSqliteReadOnlyConnection(dbPath);

  const rawUnits = db
    .prepare(
      `SELECT id, pillar, topic, pages, baseline_2026, proposal, financing, first_100_days, target_2031, discrepancies, verbatim_text, embedding_384 FROM policy_units`
    )
    .all() as Array<{
    id: string;
    pillar: string;
    topic: string;
    pages: string;
    baseline_2026: string;
    proposal: string;
    financing: string;
    first_100_days: string;
    target_2031: string;
    discrepancies: string;
    verbatim_text: string;
    embedding_384: Buffer;
  }>;

  const policyUnits: PolicyUnitRecord[] = [];
  const policyUnitById = new Map<string, PolicyUnitRecord>();
  for (const row of rawUnits) {
    const rec: PolicyUnitRecord = {
      id: row.id,
      pillar: row.pillar,
      topic: row.topic,
      pages: parseNumberArray(row.pages),
      baseline_2026: row.baseline_2026,
      proposal: row.proposal,
      financing: row.financing,
      first_100_days: row.first_100_days,
      target_2031: row.target_2031,
      discrepancies: row.discrepancies,
      verbatim_text: row.verbatim_text,
      embedding_384: decodeFloat32Blob(row.embedding_384),
    };
    policyUnits.push(rec);
    policyUnitById.set(rec.id, rec);
  }

  const rawQa = db
    .prepare(`SELECT id, category, pillar, question, answer, citations, pages, embedding_384 FROM verified_qa`)
    .all() as Array<{
    id: string;
    category: string;
    pillar: string;
    question: string;
    answer: string;
    citations: string;
    pages: string;
    embedding_384: Buffer;
  }>;

  const verifiedQa: VerifiedQaRecord[] = [];
  const verifiedQaById = new Map<string, VerifiedQaRecord>();
  const qaExactMap = new Map<string, VerifiedQaRecord>();
  const qaFastEntries: QaFastLookupEntry[] = [];
  for (const row of rawQa) {
    const rec: VerifiedQaRecord = {
      id: row.id,
      category: row.category,
      pillar: row.pillar,
      question: row.question,
      answer: row.answer,
      citations: parseStringArray(row.citations),
      pages: parseNumberArray(row.pages),
      embedding_384: decodeFloat32Blob(row.embedding_384),
    };
    verifiedQa.push(rec);
    verifiedQaById.set(rec.id, rec);
    const normQ = normalizeExactQuestion(rec.question);
    if (normQ && !qaExactMap.has(normQ)) {
      qaExactMap.set(normQ, rec);
    }
    qaFastEntries.push({
      qa: rec,
      normalizedQuestion: normQ,
      qTerms: extractSearchTerms(rec.question),
      qaCorpusLower: `${rec.question} ${rec.answer}`.toLowerCase(),
    });
  }

  memoryIndex = {
    dbPath,
    mtimeMs: stat.mtimeMs,
    policyUnits,
    policyUnitById,
    verifiedQa,
    verifiedQaById,
    qaExactMap,
    qaFastEntries,
  };
  return memoryIndex;
}

export function searchPolicyUnitsBm25Sqlite(query: string, limit = 25): Bm25Match[] {
  const ftsQuery = buildFts5MatchQuery(query);
  if (!ftsQuery) return [];
  const db = openSqliteReadOnlyConnection();
  try {
    // Column weights boost topic/discrepancies/proposals above general prose
    const rows = db
      .prepare(
        `SELECT id, bm25(policy_units_fts, 1.5, 3.0, 0.5, 1.5, 2.0, 1.8, 1.8, 1.8, 2.5, 1.0) AS raw_rank
         FROM policy_units_fts
         WHERE policy_units_fts MATCH ?
         ORDER BY raw_rank ASC
         LIMIT ?`
      )
      .all(ftsQuery, limit) as Array<{ id: string; raw_rank: number }>;

    return rows.map((r, idx) => ({
      id: r.id,
      rank: idx + 1,
      score: Math.abs(r.raw_rank),
    }));
  } catch (err) {
    console.warn('[db] policy_units FTS5 query error:', err instanceof Error ? err.message : err);
    return [];
  }
}

export function searchVerifiedQaBm25Sqlite(query: string, limit = 20): Bm25Match[] {
  const ftsQuery = buildFts5MatchQuery(query);
  if (!ftsQuery) return [];
  const db = openSqliteReadOnlyConnection();
  try {
    const rows = db
      .prepare(
        `SELECT id, bm25(verified_qa_fts, 1.2, 3.0, 1.0) AS raw_rank
         FROM verified_qa_fts
         WHERE verified_qa_fts MATCH ?
         ORDER BY raw_rank ASC
         LIMIT ?`
      )
      .all(ftsQuery, limit) as Array<{ id: string; raw_rank: number }>;

    return rows.map((r, idx) => ({
      id: r.id,
      rank: idx + 1,
      score: Math.abs(r.raw_rank),
    }));
  } catch (err) {
    console.warn('[db] verified_qa FTS5 query error:', err instanceof Error ? err.message : err);
    return [];
  }
}

// ---------------------------------------------------------------------------
// Postgres + pgvector Backend (optional, activated when DATABASE_URL is set)
// ---------------------------------------------------------------------------

let pgPool: Pool | null = null;

export function getPgPool(): Pool {
  const connectionString = process.env.DATABASE_URL?.trim();
  if (!connectionString) {
    throw new Error('DATABASE_URL is not configured.');
  }
  if (!pgPool) {
    pgPool = new Pool({
      connectionString,
      max: Number(process.env.PG_POOL_MAX || 20),
      idleTimeoutMillis: 30_000,
    });
  }
  return pgPool;
}

export async function ensurePostgresSchema(pool: Pool): Promise<void> {
  await pool.query(`CREATE EXTENSION IF NOT EXISTS vector;`);

  await pool.query(`
    CREATE TABLE IF NOT EXISTS policy_units (
      id TEXT PRIMARY KEY,
      pillar TEXT NOT NULL,
      topic TEXT NOT NULL,
      pages JSONB NOT NULL,
      baseline_2026 TEXT NOT NULL DEFAULT '',
      proposal TEXT NOT NULL DEFAULT '',
      financing TEXT NOT NULL DEFAULT '',
      first_100_days TEXT NOT NULL DEFAULT '',
      target_2031 TEXT NOT NULL DEFAULT '',
      discrepancies TEXT NOT NULL DEFAULT '',
      verbatim_text TEXT NOT NULL,
      embedding_384 vector(384) NOT NULL,
      tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(pillar,'') || ' ' || coalesce(topic,'') || ' ' || coalesce(baseline_2026,'') || ' ' || coalesce(proposal,'') || ' ' || coalesce(financing,'') || ' ' || coalesce(first_100_days,'') || ' ' || coalesce(target_2031,'') || ' ' || coalesce(discrepancies,'') || ' ' || coalesce(verbatim_text,''))
      ) STORED
    );
  `);
  await pool.query(`CREATE INDEX IF NOT EXISTS policy_units_tsv_idx ON policy_units USING GIN (tsv);`);
  await pool.query(
    `CREATE INDEX IF NOT EXISTS policy_units_vec_idx ON policy_units USING hnsw (embedding_384 vector_cosine_ops);`
  );

  await pool.query(`
    CREATE TABLE IF NOT EXISTS verified_qa (
      id TEXT PRIMARY KEY,
      category TEXT NOT NULL,
      pillar TEXT NOT NULL,
      question TEXT NOT NULL,
      answer TEXT NOT NULL,
      citations JSONB NOT NULL,
      pages JSONB NOT NULL,
      embedding_384 vector(384) NOT NULL,
      tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(pillar,'') || ' ' || coalesce(question,'') || ' ' || coalesce(answer,''))
      ) STORED
    );
  `);
  await pool.query(`CREATE INDEX IF NOT EXISTS verified_qa_tsv_idx ON verified_qa USING GIN (tsv);`);
  await pool.query(
    `CREATE INDEX IF NOT EXISTS verified_qa_vec_idx ON verified_qa USING hnsw (embedding_384 vector_cosine_ops);`
  );
}

export async function searchPostgresHybrid(
  query: string,
  queryVec: Float32Array,
  limitQa = 10,
  limitUnits = 25
): Promise<{
  qaVecMatches: Array<VerifiedQaRecord & { cosine: number; rank: number }>;
  qaBm25Matches: Array<{ id: string; rank: number; score: number }>;
  unitVecMatches: Array<PolicyUnitRecord & { cosine: number; rank: number }>;
  unitBm25Matches: Array<{ id: string; rank: number; score: number }>;
}> {
  const pool = getPgPool();
  const vecStr = formatPgVector(queryVec);
  const termsQuery = extractSearchTerms(query).join(' OR ');

  const qaVecRes = await pool.query(
    `SELECT id, category, pillar, question, answer, citations, pages,
            (1 - (embedding_384 <=> $1::vector)) AS cosine
     FROM verified_qa
     ORDER BY embedding_384 <=> $1::vector ASC
     LIMIT $2`,
    [vecStr, limitQa]
  );

  const unitVecRes = await pool.query(
    `SELECT id, pillar, topic, pages, baseline_2026, proposal, financing, first_100_days, target_2031, discrepancies, verbatim_text,
            (1 - (embedding_384 <=> $1::vector)) AS cosine
     FROM policy_units
     ORDER BY embedding_384 <=> $1::vector ASC
     LIMIT $2`,
    [vecStr, limitUnits]
  );

  const qaBm25Matches: Array<{ id: string; rank: number; score: number }> = [];
  const unitBm25Matches: Array<{ id: string; rank: number; score: number }> = [];

  if (termsQuery) {
    const qaFtsRes = await pool.query(
      `SELECT id, ts_rank_cd(tsv, websearch_to_tsquery('english', $1)) AS rank_score
       FROM verified_qa
       WHERE tsv @@ websearch_to_tsquery('english', $1)
       ORDER BY rank_score DESC
       LIMIT $2`,
      [termsQuery, limitQa]
    );
    qaFtsRes.rows.forEach((r, idx) => {
      qaBm25Matches.push({ id: String(r.id), rank: idx + 1, score: Number(r.rank_score) });
    });

    const unitFtsRes = await pool.query(
      `SELECT id, ts_rank_cd(tsv, websearch_to_tsquery('english', $1)) AS rank_score
       FROM policy_units
       WHERE tsv @@ websearch_to_tsquery('english', $1)
       ORDER BY rank_score DESC
       LIMIT $2`,
      [termsQuery, limitUnits]
    );
    unitFtsRes.rows.forEach((r, idx) => {
      unitBm25Matches.push({ id: String(r.id), rank: idx + 1, score: Number(r.rank_score) });
    });
  }

  return {
    qaVecMatches: qaVecRes.rows.map((r, idx) => ({
      id: String(r.id),
      category: String(r.category),
      pillar: String(r.pillar),
      question: String(r.question),
      answer: String(r.answer),
      citations: parseStringArray(r.citations),
      pages: parseNumberArray(r.pages),
      embedding_384: new Float32Array(0),
      cosine: Number(r.cosine),
      rank: idx + 1,
    })),
    qaBm25Matches,
    unitVecMatches: unitVecRes.rows.map((r, idx) => ({
      id: String(r.id),
      pillar: String(r.pillar),
      topic: String(r.topic),
      pages: parseNumberArray(r.pages),
      baseline_2026: String(r.baseline_2026 || ''),
      proposal: String(r.proposal || ''),
      financing: String(r.financing || ''),
      first_100_days: String(r.first_100_days || ''),
      target_2031: String(r.target_2031 || ''),
      discrepancies: String(r.discrepancies || ''),
      verbatim_text: String(r.verbatim_text || ''),
      embedding_384: new Float32Array(0),
      cosine: Number(r.cosine),
      rank: idx + 1,
    })),
    unitBm25Matches,
  };
}
