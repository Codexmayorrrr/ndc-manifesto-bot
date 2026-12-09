#!/usr/bin/env node
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  encodeFloat32Blob,
  ensurePostgresSchema,
  ensureSqliteSchema,
  extractSearchTerms,
  formatPgVector,
  getDbPath,
  getPgPool,
  isPostgresMode,
  openSqliteConnection,
  resetDbCaches,
} from '../src/lib/db';
import { embedTextsBatch, LOCAL_EMBED_DIMS, LOCAL_EMBED_MODEL_ID } from '../src/lib/embedder';
import {
  buildUiSourcesFromCitations,
  CITATION_REGEX,
  stripInlineBracketCitations,
} from '../src/lib/citations';
import { verifyGroundedResponse } from '../src/lib/grounding-guardrail';
import { getManifestoSectionForPage, parseManifestoPages } from '../src/lib/manifesto-index';

interface RawFaqEntry {
  id: string;
  category?: string;
  pillar?: number | string;
  question: string;
  answer: string;
  citations?: string[];
  pages?: number[];
}

interface PolicyUnitDraft {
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
}

interface VerifiedQaDraft {
  id: string;
  category: string;
  pillar: string;
  question: string;
  answer: string;
  citations: string[];
  pages: number[];
}

const ROOT_DIR = process.cwd();
const MANIFESTO_PATH = path.join(ROOT_DIR, 'data', 'manifesto_clean.md');
const TOP_100_PATH = path.join(ROOT_DIR, 'data', 'top_100_faqs.json');
const SUPPLEMENT_QA_PATH = path.join(ROOT_DIR, 'data', 'verified_qa_supplement.json');

const MIN_CHUNK_CHARS = 380;
const TARGET_MAX_CHUNK_CHARS = 1150;
const HARD_MAX_TABLE_CHARS = 780;

function stripRunningArtifacts(pageText: string): string {
  const cleanedLines: string[] = [];
  for (const rawLine of pageText.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (/^The\s+Obi[–-]Kwankwaso\s+plan\s+for\s+government,\s+2027[–-]2031\b/i.test(trimmed)) {
      continue;
    }
    if (/^(?:\d{1,2}\s+)?Nigeria\s+will\s+be\s+OK(?:\s+\d{1,2})?$/i.test(trimmed)) {
      continue;
    }
    if (/^\*\*\d{1,2}\*\*$/.test(trimmed) || /^\d{1,2}$/.test(trimmed)) {
      continue;
    }
    if (trimmed === '---') {
      continue;
    }
    cleanedLines.push(rawLine);
  }
  return cleanedLines.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

function isHeadingBlock(block: string): boolean {
  const trimmed = block.trim();
  if (!trimmed) return false;
  if (/^#{1,4}\s+/.test(trimmed)) return true;
  if (trimmed.includes('\n')) return false;
  if (trimmed.length > 82) return false;
  if (/^[■\-*|0-9]/.test(trimmed)) return false;
  if (/[.?!:;]$/.test(trimmed) && trimmed.split(/\s+/).length > 7) return false;
  if (/^\*\*\d+\./.test(trimmed)) return false;
  // Title-cased or ALL CAPS subheading lines (e.g., "Upstream and Midstream", "Refine at home, price honestly")
  return /^[A-Z]/.test(trimmed) && !/\b(?:is|are|was|were|will|shall|has|have)\b/i.test(trimmed);
}

function cleanHeadingTitle(block: string): string {
  return block
    .replace(/^#{1,4}\s+/gm, '')
    .replace(/^\*\*|\*\*$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function splitLargeTableBlock(block: string, maxChars = HARD_MAX_TABLE_CHARS): string[] {
  const lines = block.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 4 || !lines[0].trim().startsWith('|')) {
    return [block];
  }
  const header = lines[0];
  const sep = lines[1];
  if (!sep.includes('---')) {
    return [block];
  }
  const prefix = `${header}\n${sep}`;
  const out: string[] = [];
  let currentRows: string[] = [];
  let currentLen = prefix.length;

  for (let i = 2; i < lines.length; i++) {
    const row = lines[i];
    if (currentRows.length > 0 && currentLen + row.length + 1 > maxChars) {
      out.push(`${prefix}\n${currentRows.join('\n')}`);
      currentRows = [];
      currentLen = prefix.length;
    }
    currentRows.push(row);
    currentLen += row.length + 1;
  }
  if (currentRows.length > 0) {
    out.push(`${prefix}\n${currentRows.join('\n')}`);
  }
  return out;
}

function isLeadingContinuation(block: string): boolean {
  const t = block.trim();
  if (!t || t.length > 480) return false;
  if (/^[#■\-*|0-9]/.test(t)) return false;
  return /^[a-z(;,]/.test(t);
}

function filterMatchingSentences(text: string, pattern: RegExp, maxLen = 700): string {
  const candidates = text
    .split(/(?:\r?\n+|(?<=[.!?])\s+)/)
    .map((s) => s.replace(/\s+/g, ' ').trim())
    .filter((s) => s.length >= 20 && !/^#{1,4}\s/.test(s) && !/^\|[\s:-]+\|$/.test(s));

  const picked: string[] = [];
  let len = 0;
  for (const s of candidates) {
    if (!pattern.test(s)) continue;
    if (picked.includes(s)) continue;
    if (len + s.length + 2 > maxLen && picked.length > 0) break;
    picked.push(s);
    len += s.length + 2;
  }
  return picked.join(' | ');
}

function detectDiscrepancies(pages: number[], text: string): string {
  const notes: string[] = [];
  const touchesInterest =
    /interest.{0,35}(?:revenue|35%|30%|54%)|fiscal\s+rule\s*5/i.test(text) ||
    pages.some((p) => p === 22 || p === 25 || p === 69 || p === 70 || p === 71);
  if (touchesInterest && /interest/i.test(text)) {
    notes.push(
      "Interest-to-revenue target discrepancy across sections: Pillar 3 (pp. 22, 23, 25), Financing tables (pp. 70, 71), and the 2031 Scorecard (p. 74) state 'Below 35%' of federal revenue, whereas Fiscal Rule 5 on p. 69 states 'keep interest payments below [30%] of federal revenue by the end of our term' (from a ~54% IMF 2026 baseline, p. 25)."
    );
  }
  if (pages.includes(74) || /2031 scorecard/i.test(text)) {
    notes.push(
      "Scorecard item count note (p. 74): Accompanying prose refers to 'twelve' headline indicators, while '# The 2031 scorecard' table on p. 74 contains 13 numbered rows (1–13)."
    );
  }
  return notes.join(' ');
}

function buildPolicyUnits(pagesMap: Map<number, string>): PolicyUnitDraft[] {
  interface RawUnit {
    pillar: string;
    topic: string;
    pages: number[];
    blocks: string[];
  }

  const units: RawUnit[] = [];
  const pageNums = Array.from(pagesMap.keys()).sort((a, b) => a - b);
  let activeHeading = '';
  let lastPillar = '';

  for (const page of pageNums) {
    const rawPage = pagesMap.get(page) || '';
    const cleaned = stripRunningArtifacts(rawPage);
    if (!cleaned) continue;

    const pillar = getManifestoSectionForPage(page);
    if (pillar !== lastPillar) {
      activeHeading = '';
      lastPillar = pillar;
    }
    const rawBlocks = cleaned
      .split(/\r?\n\r?\n+/)
      .map((b) => b.trim())
      .filter(Boolean)
      .flatMap((b) => (b.startsWith('|') && b.length > HARD_MAX_TABLE_CHARS ? splitLargeTableBlock(b) : [b]));

    if (rawBlocks.length === 0) continue;

    // Attach dangling lowercase page-top continuation sentence cleanly to prior page unit
    let startIdx = 0;
    if (page > 2 && units.length > 0 && isLeadingContinuation(rawBlocks[0])) {
      const prev = units[units.length - 1];
      if (prev.blocks.join('\n\n').length < TARGET_MAX_CHUNK_CHARS + 350) {
        prev.blocks.push(`[p. ${page}] ${rawBlocks[0]}`);
        if (!prev.pages.includes(page)) prev.pages.push(page);
        startIdx = 1;
      }
    }

    let buffer: string[] = [];
    let bufferLen = 0;
    let bufferHeading = '';

    const flush = () => {
      if (buffer.length === 0) return;
      const bodyText = buffer.join('\n\n').trim();
      if (!bodyText) {
        buffer = [];
        bufferLen = 0;
        return;
      }
      const topicHeading = bufferHeading || activeHeading || pillar;
      units.push({
        pillar,
        topic: topicHeading.startsWith(pillar) ? topicHeading : `${pillar} — ${topicHeading}`,
        pages: [page],
        blocks: [`[Page ${page}]\n${bodyText}`],
      });
      buffer = [];
      bufferLen = 0;
      bufferHeading = '';
    };

    for (let i = startIdx; i < rawBlocks.length; i++) {
      const block = rawBlocks[i];
      const headingLike = isHeadingBlock(block);

      if (headingLike) {
        const title = cleanHeadingTitle(block);
        // Skip trivial pillar index numbers like "06", "07", "PILLAR 12" as standalone titles
        const isNumericTag = /^(?:PILLAR\s+)?\d{1,2}\.?$/i.test(title);
        if (!isNumericTag) {
          if (bufferLen >= MIN_CHUNK_CHARS) {
            flush();
          }
          activeHeading = title;
          if (!bufferHeading) bufferHeading = title;
        }
        buffer.push(block);
        bufferLen += block.length + 2;
        continue;
      }

      if (/^\*\*\d{1,2}\.\s+/.test(block.trim()) && bufferLen >= MIN_CHUNK_CHARS) {
        flush();
        const ruleHeading = /^\*\*(\d{1,2}\.\s+[^*]+)\*\*/.exec(block.trim())?.[1] || activeHeading;
        bufferHeading = ruleHeading ? `${activeHeading ? `${activeHeading} — ` : ''}${ruleHeading}` : activeHeading;
      } else if (bufferLen >= MIN_CHUNK_CHARS && bufferLen + block.length > TARGET_MAX_CHUNK_CHARS) {
        flush();
        bufferHeading = activeHeading;
        if (activeHeading && !block.startsWith('|')) {
          buffer.push(`### ${activeHeading}`);
          bufferLen += activeHeading.length + 6;
        }
      }

      buffer.push(block);
      bufferLen += block.length + 2;
    }

    if (buffer.length > 0) {
      const tailText = buffer.join('\n\n').trim();
      const last = units[units.length - 1];
      if (
        tailText.length < 280 &&
        last &&
        last.pages.includes(page) &&
        last.blocks.join('\n\n').length + tailText.length < HARD_MAX_TABLE_CHARS + 200
      ) {
        last.blocks.push(tailText);
      } else {
        flush();
      }
    }
  }

  return units.map((u, idx) => {
    const verbatim = u.blocks.join('\n\n').trim();
    const first100Flag = /first\s*100\s*days/i.test(u.pillar);
    const scorecardFlag = /2031\s*scorecard/i.test(u.pillar);
    const financingFlag = /^Financing/i.test(u.pillar);

    return {
      id: `pu-${String(idx + 1).padStart(3, '0')}`,
      pillar: u.pillar,
      topic: u.topic.slice(0, 140),
      pages: u.pages,
      baseline_2026: filterMatchingSentences(
        verbatim,
        /\b(2025|2026|August 2026|Q3 2026|third quarter|Where we start|IMF|World Bank|PwC|currently|today|What it delivered|baseline)\b/i
      ),
      proposal: filterMatchingSentences(
        verbatim,
        /\b(We will|We shall|Our government|NDC will|What we will do|concession|establish|build|deploy|mandate|reform|ban|enforce|expand|create|subsidy|coupon|autogas|irrigation)\b/i,
        900
      ),
      financing: financingFlag
        ? verbatim.slice(0, 800)
        : filterMatchingSentences(
            verbatim,
            /\b(fund|budget|fiscal|tax|waiver|subsidy|coupon|sav(?:e|ing)|concession|private capital|Service-Wide|intervention|recovered asset|₦|\$|billion|trillion)\b/i
          ),
      first_100_days: first100Flag
        ? verbatim.slice(0, 800)
        : filterMatchingSentences(verbatim, /\b(day one|first month|day 100|100 days)\b/i),
      target_2031: scorecardFlag
        ? verbatim.slice(0, 800)
        : filterMatchingSentences(
            verbatim,
            /\b(2031|2029|End-of-term|scorecard|single digits|Below 35%|below \[30%\]|10,000 MW|3 million barrels|1 million hectares|halved by)\b/i
          ),
      discrepancies: detectDiscrepancies(u.pages, verbatim),
      verbatim_text: verbatim,
    };
  });
}

function normalizeQaPillar(rawPillar: unknown, rawCategory?: string): string {
  if (typeof rawPillar === 'number' && Number.isInteger(rawPillar) && rawPillar >= 1 && rawPillar <= 12) {
    return `Pillar ${rawPillar}`;
  }
  if (typeof rawPillar === 'string' && rawPillar.trim()) {
    return rawPillar.trim();
  }
  if (rawCategory && rawCategory.trim()) {
    return rawCategory.trim();
  }
  return 'General';
}

async function loadAllVerifiedQas(manifestoMarkdown: string): Promise<VerifiedQaDraft[]> {
  const topRaw = JSON.parse(await fs.readFile(TOP_100_PATH, 'utf8')) as { faqs?: RawFaqEntry[] };
  const suppRaw = JSON.parse(await fs.readFile(SUPPLEMENT_QA_PATH, 'utf8')) as {
    faqs?: RawFaqEntry[];
  };

  const combined = [...(topRaw.faqs || []), ...(suppRaw.faqs || [])];
  if (combined.length < 200) {
    throw new Error(`Expected 200+ verified Q&As, found ${combined.length}`);
  }

  const seenQuestions = new Set<string>();
  const verified: VerifiedQaDraft[] = [];

  for (const item of combined) {
    const qKey = item.question.trim().toLowerCase();
    if (!qKey || !item.answer?.trim()) {
      throw new Error(`Invalid QA entry missing question/answer: ${item.id}`);
    }
    if (seenQuestions.has(qKey)) {
      throw new Error(`Duplicate verified QA question detected: ${item.id} (${item.question})`);
    }
    seenQuestions.add(qKey);

    const cleanAnswer = stripInlineBracketCitations(item.answer.trim());
    const uiSources = buildUiSourcesFromCitations(
      item.citations,
      item.pages,
      getManifestoSectionForPage
    );
    const audit = verifyGroundedResponse({
      answer: cleanAnswer,
      manifestoMarkdown,
      uiSources,
      allowedPages: item.pages,
      outOfScope: false,
    });
    if (!audit.grounded) {
      throw new Error(
        `Verified QA grounding check failed on ${item.id}: ${audit.ungroundedClaims.join('; ')}`
      );
    }
    if (CITATION_REGEX.test(cleanAnswer)) {
      throw new Error(`Verified QA ${item.id} still contains inline citation brackets.`);
    }

    const pages =
      Array.isArray(item.pages) && item.pages.length > 0
        ? Array.from(new Set(item.pages.map(Number).filter(Number.isInteger))).sort((a, b) => a - b)
        : audit.citedPages;

    verified.push({
      id: item.id,
      category: item.category?.trim() || normalizeQaPillar(item.pillar),
      pillar: normalizeQaPillar(item.pillar, item.category),
      question: item.question.trim(),
      answer: cleanAnswer,
      citations:
        Array.isArray(item.citations) && item.citations.length > 0
          ? item.citations
          : audit.verifiedCitations.map((c) => c.raw.replace(/^\[|\]$/g, '')),
      pages,
    });
  }

  return verified;
}

async function seedSqlite(
  units: Array<PolicyUnitDraft & { embedding_384: Float32Array }>,
  qas: Array<VerifiedQaDraft & { embedding_384: Float32Array }>
): Promise<string> {
  const dbPath = getDbPath();
  await fs.mkdir(path.dirname(dbPath), { recursive: true });
  const db = openSqliteConnection(dbPath);
  ensureSqliteSchema(db);
  db.exec(`
    CREATE TABLE IF NOT EXISTS db_meta (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );
  `);

  const insertUnit = db.prepare(`
    INSERT INTO policy_units (
      id, pillar, topic, pages, baseline_2026, proposal, financing,
      first_100_days, target_2031, discrepancies, verbatim_text, embedding_384
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  const insertUnitFts = db.prepare(`
    INSERT INTO policy_units_fts (
      id, pillar, topic, pages, baseline_2026, proposal, financing,
      first_100_days, target_2031, discrepancies, verbatim_text
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);

  const insertQa = db.prepare(`
    INSERT INTO verified_qa (
      id, category, pillar, question, answer, citations, pages, embedding_384
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `);

  const insertQaFts = db.prepare(`
    INSERT INTO verified_qa_fts (
      id, pillar, question, answer
    ) VALUES (?, ?, ?, ?)
  `);

  const insertMeta = db.prepare(`
    INSERT OR REPLACE INTO db_meta (key, value) VALUES (?, ?)
  `);

  const txn = db.transaction(() => {
    db.exec('DELETE FROM policy_units; DELETE FROM policy_units_fts; DELETE FROM verified_qa; DELETE FROM verified_qa_fts;');
    for (const u of units) {
      const pagesJson = JSON.stringify(u.pages);
      insertUnit.run(
        u.id,
        u.pillar,
        u.topic,
        pagesJson,
        u.baseline_2026,
        u.proposal,
        u.financing,
        u.first_100_days,
        u.target_2031,
        u.discrepancies,
        u.verbatim_text,
        encodeFloat32Blob(u.embedding_384)
      );
      insertUnitFts.run(
        u.id,
        u.pillar,
        u.topic,
        u.pages.join(' '),
        u.baseline_2026,
        u.proposal,
        u.financing,
        u.first_100_days,
        u.target_2031,
        u.discrepancies,
        u.verbatim_text
      );
    }
    for (const q of qas) {
      insertQa.run(
        q.id,
        q.category,
        q.pillar,
        q.question,
        q.answer,
        JSON.stringify(q.citations),
        JSON.stringify(q.pages),
        encodeFloat32Blob(q.embedding_384)
      );
      insertQaFts.run(q.id, q.pillar, q.question, q.answer);
    }
    insertMeta.run('embed_model', LOCAL_EMBED_MODEL_ID);
    insertMeta.run('embed_dims', String(LOCAL_EMBED_DIMS));
    insertMeta.run('policy_unit_count', String(units.length));
    insertMeta.run('verified_qa_count', String(qas.length));
    insertMeta.run('seeded_at', new Date().toISOString());
  });

  txn();
  db.pragma('wal_checkpoint(TRUNCATE)');
  db.pragma('journal_mode = DELETE');
  db.close();
  resetDbCaches();
  return dbPath;
}

async function seedPostgres(
  units: Array<PolicyUnitDraft & { embedding_384: Float32Array }>,
  qas: Array<VerifiedQaDraft & { embedding_384: Float32Array }>
): Promise<void> {
  const pool = getPgPool();
  await ensurePostgresSchema(pool);
  const client = await pool.connect();

  try {
    await client.query('BEGIN');
    await client.query('TRUNCATE TABLE policy_units, verified_qa;');

    for (const u of units) {
      await client.query(
        `INSERT INTO policy_units (
          id, pillar, topic, pages, baseline_2026, proposal, financing,
          first_100_days, target_2031, discrepancies, verbatim_text, embedding_384
        ) VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8, $9, $10, $11, $12::vector)`,
        [
          u.id,
          u.pillar,
          u.topic,
          JSON.stringify(u.pages),
          u.baseline_2026,
          u.proposal,
          u.financing,
          u.first_100_days,
          u.target_2031,
          u.discrepancies,
          u.verbatim_text,
          formatPgVector(u.embedding_384),
        ]
      );
    }

    for (const q of qas) {
      await client.query(
        `INSERT INTO verified_qa (
          id, category, pillar, question, answer, citations, pages, embedding_384
        ) VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::vector)`,
        [
          q.id,
          q.category,
          q.pillar,
          q.question,
          q.answer,
          JSON.stringify(q.citations),
          JSON.stringify(q.pages),
          formatPgVector(q.embedding_384),
        ]
      );
    }

    await client.query('COMMIT');
  } catch (err) {
    await client.query('ROLLBACK');
    throw err;
  } finally {
    client.release();
    await pool.end();
  }
}

async function main() {
  const t0 = performance.now();
  console.log('[seed_db] Reading manifesto_clean.md & verified Q&A banks...');
  const manifestoMd = await fs.readFile(MANIFESTO_PATH, 'utf8');
  const pagesMap = parseManifestoPages(manifestoMd);
  if (pagesMap.size !== 80) {
    throw new Error(`Expected 80 pages in manifesto_clean.md, parsed ${pagesMap.size}`);
  }

  const unitDrafts = buildPolicyUnits(pagesMap);
  const qaDrafts = await loadAllVerifiedQas(manifestoMd);

  console.log(
    `[seed_db] Parsed ${unitDrafts.length} policy_units across 80 pages & verified ${qaDrafts.length} grounded Q&As (0 ungrounded).`
  );

  // Build concise search texts fitting comfortably within bge-small-en-v1.5 512-token context
  const unitInputs = unitDrafts.map((u) => {
    const keywordHints = extractSearchTerms(`${u.topic} ${u.discrepancies}`).slice(0, 12).join(' ');
    return `${u.topic}\n${keywordHints}\n${u.verbatim_text}`.slice(0, 1650);
  });
  const qaInputs = qaDrafts.map((q) => q.question);

  console.log(`[seed_db] Computing ${LOCAL_EMBED_DIMS}-dim embeddings locally via ${LOCAL_EMBED_MODEL_ID}...`);
  const embedStart = performance.now();
  const unitVecs = await embedTextsBatch(unitInputs, 24);
  const qaVecs = await embedTextsBatch(qaInputs, 32);
  const embedSec = ((performance.now() - embedStart) / 1000).toFixed(2);

  const enrichedUnits = unitDrafts.map((u, idx) => ({ ...u, embedding_384: unitVecs[idx] }));
  const enrichedQas = qaDrafts.map((q, idx) => ({ ...q, embedding_384: qaVecs[idx] }));

  if (isPostgresMode() && process.env.SEED_BOTH !== '1') {
    await seedPostgres(enrichedUnits, enrichedQas);
    console.log('[seed_db] Seeded PostgreSQL + pgvector database successfully.');
  } else {
    const dbPath = await seedSqlite(enrichedUnits, enrichedQas);
    console.log(`[seed_db] Seeded SQLite FTS5 + Float32 database -> ${dbPath}`);
    if (isPostgresMode()) {
      await seedPostgres(enrichedUnits, enrichedQas);
      console.log('[seed_db] Also seeded PostgreSQL + pgvector (SEED_BOTH=1).');
    }
  }

  const avgUnitChars = Math.round(
    enrichedUnits.reduce((sum, u) => sum + u.verbatim_text.length, 0) / Math.max(1, enrichedUnits.length)
  );
  const totalSec = ((performance.now() - t0) / 1000).toFixed(2);
  console.log(
    `[seed_db] Done in ${totalSec}s (embed: ${embedSec}s). policy_units=${enrichedUnits.length} (avg ${avgUnitChars} chars, ~${Math.round(avgUnitChars / 4)} tok/unit), verified_qa=${enrichedQas.length}.`
  );
}

main().catch((err) => {
  console.error('[seed_db] FATAL:', err);
  process.exit(1);
});
