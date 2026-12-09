import {
  cosineSimilarity,
  expandColloquialNigerianQuery,
  extractSearchTerms,
  getInMemorySqliteIndex,
  isPostgresMode,
  searchPolicyUnitsBm25Sqlite,
  searchPostgresHybrid,
  searchVerifiedQaBm25Sqlite,
  type Bm25Match,
  type InMemorySqliteIndex,
  type PolicyUnitRecord,
  type VerifiedQaRecord,
} from './db';
import { embedText, embedTwoTexts, isEmbedderWarmed, warmLocalEmbedder } from './embedder';

export const RRF_K = 60;
export const DEFAULT_VERIFIED_QA_THRESHOLD = 0.9;
export const DEFAULT_POLICY_COSINE_REFUSAL_THRESHOLD = 0.635;
export const DEFAULT_TOP_POLICY_UNITS = 5;

export interface HybridPolicyUnitHit {
  unit: PolicyUnitRecord;
  rrfScore: number;
  cosine: number;
  vectorRank: number | null;
  bm25Rank: number | null;
}

export interface HybridQaHit {
  qa: VerifiedQaRecord;
  rrfScore: number;
  cosine: number;
  vectorRank: number | null;
  bm25Rank: number | null;
}

export interface HybridRetrievalResult {
  query: string;
  backend: 'sqlite' | 'postgres';
  retrievalMode?: 'hybrid-vector-bm25' | 'lexical-fts5-fallback';
  bestQaMatch: HybridQaHit | null;
  bestQaSimilarity: number;
  tier1QaHit: HybridQaHit | null;
  topQaMatches: HybridQaHit[];
  topPolicyUnits: HybridPolicyUnitHit[];
  topPolicySimilarity: number;
  topPolicyRrfScore: number;
  topPolicyBm25Hits: number;
  top3LexicalCoverage: number;
  missingCorpusStems: number;
  estimatedContextTokens: number;
  isOutOfScope: boolean;
  refusalReason?: string;
  timingsMs: {
    embedMs: number;
    searchMs: number;
    totalMs: number;
  };
}

let cachedCorpusMeta: { key: string; textLower: string; substantiveUnits: PolicyUnitRecord[] } | null =
  null;

function getCorpusCache(index: InMemorySqliteIndex) {
  const key = `${index.dbPath}:${index.mtimeMs}`;
  if (cachedCorpusMeta && cachedCorpusMeta.key === key) {
    return cachedCorpusMeta;
  }
  const substantiveUnits = index.policyUnits.filter(
    (u) => !u.pages.every((p) => p === 2 || p === 78 || p === 79)
  );
  const textLower = substantiveUnits
    .map((u) => `${u.pillar} ${u.topic} ${u.verbatim_text}`.toLowerCase())
    .join('\n');
  cachedCorpusMeta = { key, textLower, substantiveUnits };
  return cachedCorpusMeta;
}

/**
 * Strips generic wrapper references to "NDC manifesto" so policy_units vector similarity
 * measures topic overlap rather than adversarial prompt framing.
 */
export function stripManifestoMetaFraming(query: string): string {
  const expanded = expandColloquialNigerianQuery(query);
  const stripped = expanded
    .replace(
      /\b(?:does|what|how|which|will|do|are|is)\s+(?:the\s+)?(?:ndc|obi[–-]kwankwaso|2027[–-]2031|manifesto)\b/gi,
      ' '
    )
    .replace(/\b(?:ndc|2027[–-]2031|manifesto|nigerian?)\b/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return stripped || expanded.trim() || query.trim();
}

export function getVerifiedQaThreshold(): number {
  const parsed = Number(process.env.VERIFIED_QA_THRESHOLD ?? DEFAULT_VERIFIED_QA_THRESHOLD);
  if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 1) {
    return DEFAULT_VERIFIED_QA_THRESHOLD;
  }
  return parsed;
}

export function getPolicyRefusalCosineThreshold(): number {
  const parsed = Number(
    process.env.POLICY_REFUSAL_COSINE_THRESHOLD ?? DEFAULT_POLICY_COSINE_REFUSAL_THRESHOLD
  );
  if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 1) {
    return DEFAULT_POLICY_COSINE_REFUSAL_THRESHOLD;
  }
  return parsed;
}

function fuseRankings<T>(
  vecRanked: Array<{ id: string; item: T; cosine: number; rank: number }>,
  bm25Ranked: Bm25Match[],
  lookupItem: (id: string) => T | undefined,
  computeFallbackCosine: (item: T) => number,
  options: {
    vecWeight: number;
    bm25Weight: number;
    limit: number;
    coordRanks?: Map<string, number>;
    coordWeight?: number;
  }
): Array<{
  item: T;
  rrfScore: number;
  cosine: number;
  vectorRank: number | null;
  bm25Rank: number | null;
}> {
  const acc = new Map<
    string,
    {
      item: T;
      cosine: number;
      vectorRank: number | null;
      bm25Rank: number | null;
      rrfScore: number;
    }
  >();

  for (const entry of vecRanked) {
    const vecContribution = options.vecWeight / (RRF_K + entry.rank);
    const coordRank = options.coordRanks?.get(entry.id);
    const coordBonus =
      coordRank && options.coordWeight ? options.coordWeight / (RRF_K + coordRank) : 0;
    acc.set(entry.id, {
      item: entry.item,
      cosine: entry.cosine,
      vectorRank: entry.rank,
      bm25Rank: null,
      rrfScore: vecContribution + coordBonus,
    });
  }

  for (const b of bm25Ranked) {
    const bm25Contribution = options.bm25Weight / (RRF_K + b.rank);
    const existing = acc.get(b.id);
    if (existing) {
      existing.bm25Rank = b.rank;
      existing.rrfScore += bm25Contribution;
    } else {
      const item = lookupItem(b.id);
      if (!item) continue;
      const coordRank = options.coordRanks?.get(b.id);
      const coordBonus =
        coordRank && options.coordWeight ? options.coordWeight / (RRF_K + coordRank) : 0;
      acc.set(b.id, {
        item,
        cosine: computeFallbackCosine(item),
        vectorRank: null,
        bm25Rank: b.rank,
        rrfScore: bm25Contribution + coordBonus,
      });
    }
  }

  return Array.from(acc.values())
    .sort((a, b) => b.rrfScore - a.rrfScore || b.cosine - a.cosine)
    .slice(0, options.limit);
}

function pickDiverseTopUnits(
  ranked: HybridPolicyUnitHit[],
  limit: number
): HybridPolicyUnitHit[] {
  if (ranked.length <= limit) return ranked;
  const selected: HybridPolicyUnitHit[] = [];
  const selectedIds = new Set<string>();
  const seenPageKeys = new Set<string>();

  for (const hit of ranked) {
    if (selected.length >= limit) break;
    const pageKey = hit.unit.pages.join(',');
    if (!seenPageKeys.has(pageKey)) {
      seenPageKeys.add(pageKey);
      selected.push(hit);
      selectedIds.add(hit.unit.id);
    }
  }

  for (const hit of ranked) {
    if (selected.length >= limit) break;
    if (!selectedIds.has(hit.unit.id)) {
      selected.push(hit);
      selectedIds.add(hit.unit.id);
    }
  }

  return selected;
}

/**
 * Computes query-term overlap ranks across candidate policy units to keep compact multi-facet rows
 * (such as Fiscal Rule 5 [30%] on p. 69 or Energy Coupons on p. 68) inside the top RRF results.
 */
function buildCoordinateRanks(
  candidates: PolicyUnitRecord[],
  terms: string[],
  asksDiscrepancy: boolean
): Map<string, number> {
  if (terms.length === 0) return new Map();
  const scored = candidates
    .map((u) => {
      const hay = `${u.topic} ${u.discrepancies} ${u.verbatim_text}`.toLowerCase();
      let matched = 0;
      for (const t of terms) {
        if (hay.includes(t)) matched++;
      }
      const discBonus = asksDiscrepancy && u.discrepancies.length > 0 ? 1.5 : 0;
      return { id: u.id, score: matched + discBonus };
    })
    .filter((s) => s.score > 0)
    .sort((a, b) => b.score - a.score);

  const ranks = new Map<string, number>();
  scored.forEach((s, idx) => ranks.set(s.id, idx + 1));
  return ranks;
}

/**
 * Estimates prompt tokens occupied by serialized top policy units passed into Tier 3 synthesis.
 */
export function estimatePolicyUnitsTokens(hits: HybridPolicyUnitHit[]): number {
  let chars = 0;
  for (const h of hits) {
    chars +=
      h.unit.topic.length +
      h.unit.pillar.length +
      h.unit.discrepancies.length +
      h.unit.verbatim_text.length +
      96;
  }
  return Math.ceil(chars / 4);
}

export async function warmRetriever(): Promise<{
  backend: 'sqlite' | 'postgres';
  policyUnits: number;
  verifiedQa: number;
  embedderMs: number;
  dbWarmMs: number;
}> {
  const t0 = performance.now();
  const embedStats = await warmLocalEmbedder();
  const t1 = performance.now();

  if (isPostgresMode()) {
    return {
      backend: 'postgres',
      policyUnits: -1,
      verifiedQa: -1,
      embedderMs: embedStats.warmupMs,
      dbWarmMs: Math.round((performance.now() - t1) * 100) / 100,
    };
  }

  const index = getInMemorySqliteIndex();
  getCorpusCache(index);
  const dbWarmMs = Math.round((performance.now() - t1) * 100) / 100;
  return {
    backend: 'sqlite',
    policyUnits: index.policyUnits.length,
    verifiedQa: index.verifiedQa.length,
    embedderMs: isEmbedderWarmed() ? embedStats.warmupMs : Math.round((t1 - t0) * 100) / 100,
    dbWarmMs,
  };
}

function evaluateOutOfScope(params: {
  maxUnitCosine: number;
  bestQaSimilarity: number;
  top3LexicalCoverage: number;
  missingCorpusStems: number;
  termCount: number;
}): { isOutOfScope: boolean; refusalReason?: string } {
  if (params.bestQaSimilarity >= getVerifiedQaThreshold()) {
    return { isOutOfScope: false };
  }
  if (
    params.termCount >= 2 &&
    params.missingCorpusStems >= 2 &&
    params.top3LexicalCoverage < 0.25 &&
    params.maxUnitCosine < 0.72
  ) {
    return {
      isOutOfScope: true,
      refusalReason: `missing_terms=${params.missingCorpusStems}/${params.termCount} cov=${params.top3LexicalCoverage.toFixed(2)} cos=${params.maxUnitCosine.toFixed(4)}`,
    };
  }
  const threshold = getPolicyRefusalCosineThreshold();
  if (params.maxUnitCosine >= threshold) {
    return { isOutOfScope: false };
  }
  const corpusStrong =
    params.termCount > 0 &&
    params.top3LexicalCoverage >= 0.5 &&
    params.missingCorpusStems === 0 &&
    params.maxUnitCosine >= 0.53;

  if (corpusStrong) {
    return { isOutOfScope: false };
  }
  return {
    isOutOfScope: true,
    refusalReason: `unit_cosine=${params.maxUnitCosine.toFixed(4)} < ${threshold} (cov=${params.top3LexicalCoverage.toFixed(2)}, missingStems=${params.missingCorpusStems})`,
  };
}

async function tryEmbedText(text: string): Promise<Float32Array | null> {
  try {
    return await embedText(text);
  } catch (err) {
    console.warn(
      '[retriever] Local BGE embedder unavailable; falling back to FTS5+BM25 lexical search:',
      err instanceof Error ? err.message : String(err)
    );
    return null;
  }
}

async function tryEmbedTwoTexts(
  first: string,
  second: string
): Promise<[Float32Array, Float32Array] | null> {
  try {
    return await embedTwoTexts(first, second);
  } catch (err) {
    console.warn(
      '[retriever] Local BGE embedder unavailable; falling back to FTS5+BM25 lexical search:',
      err instanceof Error ? err.message : String(err)
    );
    return null;
  }
}

function normalizeForExactMatch(text: string): string {
  return text
    .toLowerCase()
    .replace(/['’`]/g, '')
    .replace(/[^a-z0-9₦$%\s]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function scoreQuestionMatchLexical(
  rawQueryNorm: string,
  qTerms: string[],
  candidateQuestion: string,
  bm25Rank: number | null
): number {
  const candNorm = normalizeForExactMatch(candidateQuestion);
  if (!rawQueryNorm || !candNorm) return 0;
  if (rawQueryNorm === candNorm) return 0.995;

  const candTerms = extractSearchTerms(candidateQuestion);
  if (qTerms.length === 0 || candTerms.length === 0) return 0;

  const candSet = new Set(candTerms);
  const qSet = new Set(qTerms);
  let qMatched = 0;
  for (const t of qTerms) {
    if (candSet.has(t) || candNorm.includes(t)) qMatched++;
  }
  let candMatched = 0;
  for (const t of candTerms) {
    if (qSet.has(t) || rawQueryNorm.includes(t)) candMatched++;
  }

  const recall = qMatched / qTerms.length;
  const precision = candMatched / candTerms.length;
  let score = 0.55 * recall + 0.4 * precision;

  let bigramsHit = 0;
  const totalBigrams = Math.max(1, qTerms.length - 1);
  for (let i = 0; i < qTerms.length - 1; i++) {
    if (candNorm.includes(`${qTerms[i]} ${qTerms[i + 1]}`)) bigramsHit++;
  }
  score += 0.05 * (bigramsHit / totalBigrams);
  if (bm25Rank === 1 && recall >= 0.7 && precision >= 0.6) {
    score += 0.04;
  }

  if (recall < 0.8 || precision < 0.7) {
    score = Math.min(score, 0.84);
  }
  return Math.max(0, Math.min(0.99, score));
}

function scoreUnitLexical(
  terms: string[],
  strippedLower: string,
  unit: PolicyUnitRecord,
  asksDiscrepancy: boolean
): number {
  if (terms.length === 0) return 0;
  const hay = `${unit.pillar} ${unit.topic} ${unit.discrepancies} ${unit.verbatim_text}`.toLowerCase();
  const topicLower = unit.topic.toLowerCase();
  let weightMatched = 0;
  let totalWeight = 0;
  for (const t of terms) {
    const w = t.length >= 6 || /\d/.test(t) ? 1.5 : 1.0;
    totalWeight += w;
    if (hay.includes(t)) {
      weightMatched += w;
      if (topicLower.includes(t)) weightMatched += 0.25;
    }
  }
  let base = totalWeight > 0 ? Math.min(1, weightMatched / (totalWeight * 1.15)) : 0;
  for (let i = 0; i < terms.length - 1; i++) {
    if (hay.includes(`${terms[i]} ${terms[i + 1]}`)) {
      base += 0.04;
    }
  }
  if (asksDiscrepancy && unit.discrepancies.length > 0) {
    base += 0.12;
  }
  if (strippedLower && hay.includes(strippedLower)) {
    base += 0.1;
  }
  return Math.min(0.95, Math.max(0, base * 0.88));
}

function retrieveManifestoLexicalFallbackSqlite(params: {
  cleanQuery: string;
  strippedQuery: string;
  terms: string[];
  asksDiscrepancy: boolean;
  asksSources: boolean;
  topUnitsLimit: number;
  topQaLimit: number;
  qaThreshold: number;
  startTotal: number;
  embedMs: number;
}): HybridRetrievalResult {
  const tSearch = performance.now();
  const index = getInMemorySqliteIndex();
  const corpusCache = getCorpusCache(index);
  const rawQueryNorm = normalizeForExactMatch(params.cleanQuery);
  const qTerms = extractSearchTerms(params.cleanQuery);

  const qaBm25Top = searchVerifiedQaBm25Sqlite(params.cleanQuery, 20);
  const qaBm25RankMap = new Map(qaBm25Top.map((b) => [b.id, b.rank]));
  const qaScored = index.verifiedQa
    .map((qa) => ({
      id: qa.id,
      item: qa,
      cosine: scoreQuestionMatchLexical(
        rawQueryNorm,
        qTerms,
        qa.question,
        qaBm25RankMap.get(qa.id) ?? null
      ),
    }))
    .sort((a, b) => b.cosine - a.cosine);

  const qaLexTop = qaScored.slice(0, 20).map((entry, idx) => ({ ...entry, rank: idx + 1 }));
  const fusedQa: HybridQaHit[] = fuseRankings(
    qaLexTop,
    qaBm25Top,
    (id) => index.verifiedQaById.get(id),
    (qa) =>
      scoreQuestionMatchLexical(
        rawQueryNorm,
        qTerms,
        qa.question,
        qaBm25RankMap.get(qa.id) ?? null
      ),
    { vecWeight: 1.0, bm25Weight: 0.85, limit: 20 }
  ).map((h) => ({ qa: h.item, ...h }));

  const maxQaCosine = qaScored[0]?.cosine ?? 0;
  const tier1QaHit = fusedQa.find((h) => h.cosine >= params.qaThreshold) ?? null;

  if (tier1QaHit) {
    const searchMs = Math.round((performance.now() - tSearch) * 100) / 100;
    const totalMs = Math.round((performance.now() - params.startTotal) * 100) / 100;
    return {
      query: params.cleanQuery,
      backend: 'sqlite',
      retrievalMode: 'lexical-fts5-fallback',
      bestQaMatch: tier1QaHit,
      bestQaSimilarity: maxQaCosine,
      tier1QaHit,
      topQaMatches: fusedQa.slice(0, params.topQaLimit),
      topPolicyUnits: [],
      topPolicySimilarity: 0,
      topPolicyRrfScore: 0,
      topPolicyBm25Hits: 0,
      top3LexicalCoverage: 1,
      missingCorpusStems: 0,
      estimatedContextTokens: 0,
      isOutOfScope: false,
      timingsMs: { embedMs: params.embedMs, searchMs, totalMs },
    };
  }

  const candidateUnits = params.asksSources ? index.policyUnits : corpusCache.substantiveUnits;
  const candidateIdSet = new Set(candidateUnits.map((u) => u.id));
  const strippedLower = params.strippedQuery.toLowerCase();

  const unitScored = candidateUnits
    .map((unit) => ({
      id: unit.id,
      item: unit,
      cosine: scoreUnitLexical(params.terms, strippedLower, unit, params.asksDiscrepancy),
    }))
    .sort((a, b) => b.cosine - a.cosine);

  const unitLexTop = unitScored.slice(0, 35).map((entry, idx) => ({ ...entry, rank: idx + 1 }));
  const unitBm25Top = searchPolicyUnitsBm25Sqlite(params.strippedQuery, 35).filter((m) =>
    candidateIdSet.has(m.id)
  );

  const coordPoolMap = new Map<string, PolicyUnitRecord>();
  for (const v of unitLexTop) coordPoolMap.set(v.id, v.item);
  for (const b of unitBm25Top) {
    const rec = index.policyUnitById.get(b.id);
    if (rec && candidateIdSet.has(rec.id)) coordPoolMap.set(rec.id, rec);
  }
  const coordRanks = buildCoordinateRanks(
    Array.from(coordPoolMap.values()),
    params.terms,
    params.asksDiscrepancy
  );

  const fusedUnits: HybridPolicyUnitHit[] = fuseRankings(
    unitLexTop,
    unitBm25Top,
    (id) => (candidateIdSet.has(id) ? index.policyUnitById.get(id) : undefined),
    (unit) => scoreUnitLexical(params.terms, strippedLower, unit, params.asksDiscrepancy),
    {
      vecWeight: 1.0,
      bm25Weight: 1.0,
      coordRanks,
      coordWeight: 0.7,
      limit: Math.max(params.topUnitsLimit * 3, 15),
    }
  ).map((h) => ({ unit: h.item, ...h }));

  const topUnits = pickDiverseTopUnits(fusedUnits, params.topUnitsLimit);
  const top3Text = topUnits
    .slice(0, 3)
    .map((u) => `${u.unit.topic} ${u.unit.verbatim_text}`.toLowerCase())
    .join(' ');
  let inTop3 = 0;
  let missingCorpusStems = 0;
  for (const t of params.terms) {
    if (top3Text.includes(t)) inTop3++;
    if (t.length >= 4 && !corpusCache.textLower.includes(t.slice(0, Math.min(t.length, 6)))) {
      missingCorpusStems++;
    }
  }
  const top3LexicalCoverage = params.terms.length > 0 ? inTop3 / params.terms.length : 0;
  const maxUnitScore = unitScored[0]?.cosine ?? 0;

  const isOutOfScope =
    params.terms.length === 0 ||
    (missingCorpusStems > 0 && top3LexicalCoverage <= 0.5) ||
    (missingCorpusStems > 0 && missingCorpusStems >= Math.ceil(params.terms.length / 2)) ||
    (unitBm25Top.length === 0 && top3LexicalCoverage < 0.35);

  const searchMs = Math.round((performance.now() - tSearch) * 100) / 100;
  const totalMs = Math.round((performance.now() - params.startTotal) * 100) / 100;

  return {
    query: params.cleanQuery,
    backend: 'sqlite',
    retrievalMode: 'lexical-fts5-fallback',
    bestQaMatch: fusedQa[0] ?? null,
    bestQaSimilarity: maxQaCosine,
    tier1QaHit: null,
    topQaMatches: fusedQa.slice(0, params.topQaLimit),
    topPolicyUnits: topUnits,
    topPolicySimilarity: maxUnitScore,
    topPolicyRrfScore: topUnits[0]?.rrfScore ?? 0,
    topPolicyBm25Hits: unitBm25Top.length,
    top3LexicalCoverage,
    missingCorpusStems,
    estimatedContextTokens: estimatePolicyUnitsTokens(topUnits),
    isOutOfScope,
    refusalReason: isOutOfScope
      ? `lexical_fallback_oos (cov=${top3LexicalCoverage.toFixed(2)}, missingStems=${missingCorpusStems}, bm25=${unitBm25Top.length})`
      : undefined,
    timingsMs: { embedMs: params.embedMs, searchMs, totalMs },
  };
}

/**
 * Runs local BGE embedding + Hybrid Search (cosine similarity + FTS5/BM25 via RRF)
 * across verified_qa and policy_units, with automatic FTS5+BM25 lexical fallback if
 * ONNX runtime is unavailable.
 */
export async function retrieveManifestoHybrid(
  query: string,
  options?: { topUnits?: number; topQa?: number; skipUnitsOnTier1?: boolean }
): Promise<HybridRetrievalResult> {
  const startTotal = performance.now();
  const cleanQuery = query.trim();
  const strippedQuery = stripManifestoMetaFraming(cleanQuery);
  const topUnitsLimit = options?.topUnits ?? DEFAULT_TOP_POLICY_UNITS;
  const topQaLimit = options?.topQa ?? 5;
  const qaThreshold = getVerifiedQaThreshold();
  const terms = extractSearchTerms(strippedQuery);
  const asksDiscrepancy =
    /\b(discrepanc|differ|mismatch|contradict|across\s+sections|fiscal\s+rule)\b/i.test(cleanQuery);
  const asksSources = /\b(sources?|bibliography|table\s+of\s+contents)\b/i.test(cleanQuery);

  // Fast-path: when caller can short-circuit directly on verified_qa >= 0.90,
  // embed rawQuery first and avoid stripped-query embedding & policy_units scan on Tier 1 hits.
  if (!isPostgresMode() && options?.skipUnitsOnTier1) {
    const tEmbedFast = performance.now();
    const rawVecFast = await tryEmbedText(cleanQuery);
    const embedFastMs = Math.round((performance.now() - tEmbedFast) * 100) / 100;
    if (!rawVecFast) {
      return retrieveManifestoLexicalFallbackSqlite({
        cleanQuery,
        strippedQuery,
        terms,
        asksDiscrepancy,
        asksSources,
        topUnitsLimit,
        topQaLimit,
        qaThreshold,
        startTotal,
        embedMs: embedFastMs,
      });
    }
    const tSearchFast = performance.now();
    const indexFast = getInMemorySqliteIndex();

    let bestQa: VerifiedQaRecord | null = null;
    let bestCos = -1;
    let overThresholdCount = 0;
    for (const qa of indexFast.verifiedQa) {
      const cos = cosineSimilarity(rawVecFast, qa.embedding_384);
      if (cos >= qaThreshold) overThresholdCount++;
      if (cos > bestCos) {
        bestCos = cos;
        bestQa = qa;
      }
    }

    if (bestQa && bestCos >= qaThreshold) {
      let chosenHit: HybridQaHit;
      let topQaList: HybridQaHit[];
      if (overThresholdCount === 1) {
        chosenHit = {
          qa: bestQa,
          rrfScore: 1 / (RRF_K + 1),
          cosine: bestCos,
          vectorRank: 1,
          bm25Rank: null,
        };
        topQaList = [chosenHit];
      } else {
        const qaScoredFast = indexFast.verifiedQa
          .map((qa) => ({ id: qa.id, item: qa, cosine: cosineSimilarity(rawVecFast, qa.embedding_384) }))
          .sort((a, b) => b.cosine - a.cosine);
        const qaVecTopFast = qaScoredFast.slice(0, 20).map((e, idx) => ({ ...e, rank: idx + 1 }));
        const qaBm25Fast = searchVerifiedQaBm25Sqlite(cleanQuery, 20);
        const fusedFast: HybridQaHit[] = fuseRankings(
          qaVecTopFast,
          qaBm25Fast,
          (id) => indexFast.verifiedQaById.get(id),
          (qa) => cosineSimilarity(rawVecFast, qa.embedding_384),
          { vecWeight: 1.0, bm25Weight: 0.85, limit: 20 }
        ).map((h) => ({ qa: h.item, ...h }));
        chosenHit = fusedFast.find((h) => h.cosine >= qaThreshold) ?? {
          qa: bestQa,
          rrfScore: 1 / (RRF_K + 1),
          cosine: bestCos,
          vectorRank: 1,
          bm25Rank: null,
        };
        topQaList = fusedFast.slice(0, topQaLimit);
      }

      const searchFastMs = Math.round((performance.now() - tSearchFast) * 100) / 100;
      const totalFastMs = Math.round((performance.now() - startTotal) * 100) / 100;
      return {
        query: cleanQuery,
        backend: 'sqlite',
        bestQaMatch: chosenHit,
        bestQaSimilarity: bestCos,
        tier1QaHit: chosenHit,
        topQaMatches: topQaList,
        topPolicyUnits: [],
        topPolicySimilarity: 0,
        topPolicyRrfScore: 0,
        topPolicyBm25Hits: 0,
        top3LexicalCoverage: 1,
        missingCorpusStems: 0,
        estimatedContextTokens: 0,
        isOutOfScope: false,
        timingsMs: { embedMs: embedFastMs, searchMs: searchFastMs, totalMs: totalFastMs },
      };
    }
  }

  const tEmbed = performance.now();
  const twoVecs = await tryEmbedTwoTexts(cleanQuery, strippedQuery);
  const embedMs = Math.round((performance.now() - tEmbed) * 100) / 100;
  if (!twoVecs) {
    if (!isPostgresMode()) {
      return retrieveManifestoLexicalFallbackSqlite({
        cleanQuery,
        strippedQuery,
        terms,
        asksDiscrepancy,
        asksSources,
        topUnitsLimit,
        topQaLimit,
        qaThreshold,
        startTotal,
        embedMs,
      });
    }
    throw new Error('Local BGE embedder unavailable in Postgres vector mode.');
  }
  const [rawQueryVec, policyQueryVec] = twoVecs;

  const tSearch = performance.now();

  if (isPostgresMode()) {
    const pgRes = await searchPostgresHybrid(strippedQuery, policyQueryVec, 20, 30);
    const pgRawQa =
      strippedQuery !== cleanQuery
        ? await searchPostgresHybrid(cleanQuery, rawQueryVec, 20, 1)
        : pgRes;

    const qaLookup = new Map(pgRawQa.qaVecMatches.map((q) => [q.id, q as VerifiedQaRecord]));
    const unitPool = pgRes.unitVecMatches.filter(
      (u) => asksSources || !u.pages.every((p) => p === 2 || p === 78 || p === 79)
    );
    const unitLookup = new Map(unitPool.map((u) => [u.id, u as PolicyUnitRecord]));
    const coordRanks = buildCoordinateRanks(unitPool, terms, asksDiscrepancy);

    const fusedQa: HybridQaHit[] = fuseRankings(
      pgRawQa.qaVecMatches.map((m) => ({ id: m.id, item: m, cosine: m.cosine, rank: m.rank })),
      pgRawQa.qaBm25Matches,
      (id) => qaLookup.get(id),
      () => 0,
      { vecWeight: 1.0, bm25Weight: 0.85, limit: 20 }
    ).map((h) => ({ qa: h.item, ...h }));

    const fusedUnits: HybridPolicyUnitHit[] = fuseRankings(
      unitPool.map((m, idx) => ({ id: m.id, item: m, cosine: m.cosine, rank: idx + 1 })),
      pgRes.unitBm25Matches,
      (id) => unitLookup.get(id),
      () => 0,
      {
        vecWeight: 1.0,
        bm25Weight: 1.0,
        coordRanks,
        coordWeight: 0.7,
        limit: Math.max(topUnitsLimit * 3, 15),
      }
    ).map((h) => ({ unit: h.item, ...h }));

    const maxQaCosine = pgRawQa.qaVecMatches[0]?.cosine ?? 0;
    const maxUnitCosine = unitPool[0]?.cosine ?? 0;
    const tier1QaHit = fusedQa.find((h) => h.cosine >= qaThreshold) ?? null;
    const topUnits = pickDiverseTopUnits(fusedUnits, topUnitsLimit);

    const top3Text = topUnits
      .slice(0, 3)
      .map((u) => `${u.unit.topic} ${u.unit.verbatim_text}`.toLowerCase())
      .join(' ');
    const inTop3 = terms.filter((t) => top3Text.includes(t)).length;
    const top3LexicalCoverage = terms.length > 0 ? inTop3 / terms.length : 0;

    const oos = evaluateOutOfScope({
      maxUnitCosine,
      bestQaSimilarity: maxQaCosine,
      top3LexicalCoverage,
      missingCorpusStems: terms.length - inTop3,
      termCount: terms.length,
    });

    const searchMs = Math.round((performance.now() - tSearch) * 100) / 100;
    const totalMs = Math.round((performance.now() - startTotal) * 100) / 100;

    return {
      query: cleanQuery,
      backend: 'postgres',
      bestQaMatch: tier1QaHit ?? fusedQa[0] ?? null,
      bestQaSimilarity: maxQaCosine,
      tier1QaHit,
      topQaMatches: fusedQa.slice(0, topQaLimit),
      topPolicyUnits: topUnits,
      topPolicySimilarity: maxUnitCosine,
      topPolicyRrfScore: topUnits[0]?.rrfScore ?? 0,
      topPolicyBm25Hits: pgRes.unitBm25Matches.length,
      top3LexicalCoverage,
      missingCorpusStems: terms.length - inTop3,
      estimatedContextTokens: estimatePolicyUnitsTokens(topUnits),
      isOutOfScope: oos.isOutOfScope,
      refusalReason: oos.refusalReason,
      timingsMs: { embedMs, searchMs, totalMs },
    };
  }

  // SQLite + in-memory Float32Array vector scan + FTS5 BM25
  const index = getInMemorySqliteIndex();
  const corpusCache = getCorpusCache(index);

  const qaScored = index.verifiedQa
    .map((qa) => ({ id: qa.id, item: qa, cosine: cosineSimilarity(rawQueryVec, qa.embedding_384) }))
    .sort((a, b) => b.cosine - a.cosine);

  const qaVecTop = qaScored.slice(0, 20).map((entry, idx) => ({ ...entry, rank: idx + 1 }));
  const qaBm25Top = searchVerifiedQaBm25Sqlite(cleanQuery, 20);

  const fusedQa: HybridQaHit[] = fuseRankings(
    qaVecTop,
    qaBm25Top,
    (id) => index.verifiedQaById.get(id),
    (qa) => cosineSimilarity(rawQueryVec, qa.embedding_384),
    { vecWeight: 1.0, bm25Weight: 0.85, limit: 20 }
  ).map((h) => ({ qa: h.item, ...h }));

  const candidateUnits = asksSources ? index.policyUnits : corpusCache.substantiveUnits;
  const candidateIdSet = new Set(candidateUnits.map((u) => u.id));

  const unitScored = candidateUnits
    .map((unit) => ({
      id: unit.id,
      item: unit,
      cosine: cosineSimilarity(policyQueryVec, unit.embedding_384),
    }))
    .sort((a, b) => b.cosine - a.cosine);

  const unitVecTop = unitScored.slice(0, 35).map((entry, idx) => ({ ...entry, rank: idx + 1 }));
  const unitBm25Top = searchPolicyUnitsBm25Sqlite(strippedQuery, 35).filter((m) =>
    candidateIdSet.has(m.id)
  );

  // Build coordinate pool across vector & BM25 candidates
  const coordPoolMap = new Map<string, PolicyUnitRecord>();
  for (const v of unitVecTop) coordPoolMap.set(v.id, v.item);
  for (const b of unitBm25Top) {
    const rec = index.policyUnitById.get(b.id);
    if (rec && candidateIdSet.has(rec.id)) coordPoolMap.set(rec.id, rec);
  }
  const coordRanks = buildCoordinateRanks(Array.from(coordPoolMap.values()), terms, asksDiscrepancy);

  const fusedUnits: HybridPolicyUnitHit[] = fuseRankings(
    unitVecTop,
    unitBm25Top,
    (id) => (candidateIdSet.has(id) ? index.policyUnitById.get(id) : undefined),
    (unit) => cosineSimilarity(policyQueryVec, unit.embedding_384),
    {
      vecWeight: 1.0,
      bm25Weight: 1.0,
      coordRanks,
      coordWeight: 0.7,
      limit: Math.max(topUnitsLimit * 3, 15),
    }
  ).map((h) => ({ unit: h.item, ...h }));

  const maxQaCosine = qaScored[0]?.cosine ?? 0;
  const maxUnitCosine = unitScored[0]?.cosine ?? 0;
  const tier1QaHit = fusedQa.find((h) => h.cosine >= qaThreshold) ?? null;
  const topUnits = pickDiverseTopUnits(fusedUnits, topUnitsLimit);

  const top3Text = topUnits
    .slice(0, 3)
    .map((u) => `${u.unit.topic} ${u.unit.verbatim_text}`.toLowerCase())
    .join(' ');
  let inTop3 = 0;
  let missingCorpusStems = 0;
  for (const t of terms) {
    if (top3Text.includes(t)) inTop3++;
    if (t.length >= 4 && !corpusCache.textLower.includes(t.slice(0, Math.min(t.length, 6)))) {
      missingCorpusStems++;
    }
  }
  const top3LexicalCoverage = terms.length > 0 ? inTop3 / terms.length : 0;

  const oos = evaluateOutOfScope({
    maxUnitCosine,
    bestQaSimilarity: maxQaCosine,
    top3LexicalCoverage,
    missingCorpusStems,
    termCount: terms.length,
  });

  const searchMs = Math.round((performance.now() - tSearch) * 100) / 100;
  const totalMs = Math.round((performance.now() - startTotal) * 100) / 100;

  return {
    query: cleanQuery,
    backend: 'sqlite',
    bestQaMatch: tier1QaHit ?? fusedQa[0] ?? null,
    bestQaSimilarity: maxQaCosine,
    tier1QaHit,
    topQaMatches: fusedQa.slice(0, topQaLimit),
    topPolicyUnits: topUnits,
    topPolicySimilarity: maxUnitCosine,
    topPolicyRrfScore: topUnits[0]?.rrfScore ?? 0,
    topPolicyBm25Hits: unitBm25Top.length,
    top3LexicalCoverage,
    missingCorpusStems,
    estimatedContextTokens: estimatePolicyUnitsTokens(topUnits),
    isOutOfScope: oos.isOutOfScope,
    refusalReason: oos.refusalReason,
    timingsMs: { embedMs, searchMs, totalMs },
  };
}
