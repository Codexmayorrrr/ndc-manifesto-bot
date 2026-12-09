import {
  buildUiSourcesFromCitations,
  expandCitationPages,
  extractCitations,
  normalizeUiSources,
  type ParsedCitation,
  type UiSource,
} from './citations';
import { parseManifestoPages } from './manifesto-index';

export type FactCategory =
  | '2026_baseline'
  | 'apc_record'
  | 'ndc_proposal'
  | 'financing'
  | 'first_100_days'
  | '2031_target';

export interface ExtractedManifestoFact {
  category: FactCategory;
  quote: string;
  page: number;
  section: string;
}

export interface ClaimAuditEntry {
  claim: string;
  source_quote: string;
  page: number;
  section: string;
  category?: FactCategory;
}

export interface StructuredManifestoResponse {
  extracted_facts: ExtractedManifestoFact[];
  out_of_scope: boolean;
  contradictions_or_discrepancies?: string;
  synthesized_answer: string;
}

export interface StructuredSynthesizerOutput {
  answer_markdown: string;
  claims_audit: ClaimAuditEntry[];
  ui_sources: UiSource[];
  out_of_scope: boolean;
}

export interface UnverifiedFactQuote {
  page: number;
  quote: string;
  reason: string;
}

export interface GroundingAuditResult {
  grounded: boolean;
  outOfScope: boolean;
  citedPages: number[];
  invalidPages: number[];
  ungroundedClaims: string[];
  verifiedCitations: ParsedCitation[];
  uiSources: UiSource[];
  verifiedFactCount: number;
  unverifiedFactQuotes: UnverifiedFactQuote[];
  warnings: string[];
}

function normalizeForMatch(text: string): string {
  return text
    .toLowerCase()
    .replace(/[’‘`']/g, "'")
    .replace(/[“”]/g, '"')
    .replace(/[–—−]/g, '-')
    .replace(/[*_|~>#\[\]()]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function extractNumericTokens(text: string): string[] {
  const matches = text.match(/\d[\d,.]*/g) ?? [];
  return matches
    .map((m) => m.replace(/[,.]+$/, '').replace(/,/g, ''))
    .filter((m) => m.length > 0);
}

function extractLexicalTokens(text: string): string[] {
  const norm = normalizeForMatch(text).replace(/[^a-z0-9\s]/g, ' ');
  return norm.split(/\s+/).filter((t) => t.length >= 4);
}

function doesQuoteMatchPage(
  quote: string,
  pageText: string
): { ok: boolean; reason?: string } {
  const normQuote = normalizeForMatch(quote);
  const normPage = normalizeForMatch(pageText);

  if (!normQuote || !normPage) {
    return { ok: false, reason: 'Empty quote or missing page text.' };
  }

  // Exact normalized substring fast-path
  if (normPage.includes(normQuote)) {
    return { ok: true };
  }

  // Verify numeric tokens in the quote actually appear as distinct numbers on the cited page
  const quoteNumbers = extractNumericTokens(quote);
  const pageNumberSet = new Set(extractNumericTokens(pageText));
  if (quoteNumbers.length > 0) {
    const missingNums = quoteNumbers.filter((n) => !pageNumberSet.has(n));
    if (missingNums.length > 0) {
      return {
        ok: false,
        reason: `Cited page lacks number(s): ${missingNums.slice(0, 4).join(', ')}`,
      };
    }
  }

  // Check lexical token overlap (excluding very common stopwords)
  const quoteWords = Array.from(new Set(extractLexicalTokens(quote)));
  if (quoteWords.length === 0) {
    return { ok: quoteNumbers.length > 0 };
  }

  const pageWordSet = new Set(extractLexicalTokens(pageText));
  let matched = 0;
  for (const w of quoteWords) {
    if (pageWordSet.has(w)) matched++;
  }
  const ratio = matched / quoteWords.length;
  if (ratio < 0.45) {
    return {
      ok: false,
      reason: `Low lexical match (${Math.round(ratio * 100)}%) on cited page`,
    };
  }

  return { ok: true };
}

function collectAllCitedPages(answer: string): number[] {
  const seen = new Set<number>();

  // 1. Canonical [Section, p. X] / [Section, pp. X-Y] citations
  for (const cit of extractCitations(answer)) {
    for (const p of expandCitationPages(cit.page)) {
      seen.add(p);
    }
  }

  // 2. Catch any non-canonical [p. X] or [Page X] references so out-of-range page hallucinations cannot slip past
  const bracketRegex = /\[([^\]\n]+)\]/g;
  for (const bm of answer.matchAll(bracketRegex)) {
    const inner = bm[1];
    if (!/\b(?:pp?\.|Page)\s*\d+/i.test(inner)) continue;
    for (const pm of inner.matchAll(/\b(?:pp?\.|Page)\s*(\d{1,4})(?:\s*[-–]\s*(\d{1,4}))?/gi)) {
      const start = Number(pm[1]);
      const end = pm[2] ? Number(pm[2]) : start;
      if (Number.isInteger(start) && Number.isInteger(end) && end >= start && end - start <= 25) {
        for (let p = start; p <= end; p++) seen.add(p);
      } else if (Number.isInteger(start)) {
        seen.add(start);
      }
    }
  }

  return Array.from(seen).sort((a, b) => a - b);
}

function findUncitedSubstantiveClaims(answer: string): string[] {
  const ungrounded: string[] = [];
  const lines = answer.split(/\r?\n/);

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;
    // Skip headings, horizontal dividers, table separator rows, and non-numeric lead-in lines ending in ":"
    if (/^(#{1,4}\s+|---+$|\|\s*:?---)/.test(line)) continue;

    const cleanBody = line.replace(/^([-*•]|\d+\.)\s+/, '').trim();
    if (cleanBody.length < 30) continue;
    if (line.endsWith(':') && !/\d|%|\b₦|\$/.test(cleanBody)) continue;

    // Require an inline citation on substantive bullet/table rows or multi-word policy/stat claims
    const isBulletOrRow = /^([-*•]|\d+\.|\|)\s*/.test(line);
    const hasCitation =
      /\[[^\]\n]+,\s*pp?\.\s*\d+(?:\s*[-–]\s*\d+|\s*,\s*\d+)*(?:\s*;\s*[^\]\n]+,\s*pp?\.\s*\d+(?:\s*[-–]\s*\d+|\s*,\s*\d+)*)*\]/i.test(
        line
      );
    const containsPolicyOrStat =
      /\d|%|\b(billion|million|trillion|hectare|megawatt|mw|naira|₦|\$|will\s+[a-z]+|concession|subsidy|coupon|refiner|interest|deficit|target)\b/i.test(
        cleanBody
      );

    if (!hasCitation && (isBulletOrRow || containsPolicyOrStat)) {
      // Allow brief non-claim disclaimers such as "Note on discrepancies..." if inline narrative below cites pages
      if (/^(note|summary|discrepancy|context|based on|here is|below is)\b/i.test(cleanBody) && !/\d/.test(cleanBody)) {
        continue;
      }
      ungrounded.push(cleanBody.slice(0, 140));
    }
  }

  return ungrounded;
}

const NUMBER_WORD_EQUIVALENTS: Record<string, string[]> = {
  '0': ['zero', 'none'],
  '1': ['one', 'single', 'first', 'a', 'an'],
  '2': ['two', 'second', 'twice', 'half'],
  '3': ['three', 'third'],
  '4': ['four', 'fourth', 'quarter'],
  '5': ['five', 'fifth'],
  '6': ['six', 'sixth'],
  '7': ['seven', 'seventh'],
  '8': ['eight', 'eighth'],
  '9': ['nine', 'ninth'],
  '10': ['ten', 'tenth'],
  '11': ['eleven'],
  '12': ['twelve', 'dozen'],
  '16': ['sixteen'],
  '25': ['twenty-five', 'quarter'],
  '94': ['ninety-four'],
  '500000': ['half a million', '500 thousand'],
};

function stripNonStatProseNumbers(text: string): string {
  return text
    .replace(/\[[^\]\n]+,\s*pp?\.\s*\d+[^\]]*\]/gi, ' ')
    .replace(/^\s*\d+\.\s+/gm, ' ')
    .replace(/(^|\s)\(\d{1,2}\)(?=\s|$|[.,;:])/g, ' ')
    .replace(/\bPillar\s+\d{1,2}\b/gi, 'Pillar')
    .replace(/\bFiscal\s+Rule\s+\d{1,2}\b/gi, 'Fiscal Rule')
    .replace(/\bRule\s+\d{1,2}\b/gi, 'Rule')
    .replace(/\bFirst\s+100\s+Days\b/gi, 'First Days')
    .replace(/\bDay\s+100\b/gi, 'Day')
    .replace(/\b2027\s*[–-]\s*2031\b/g, 'term');
}

function findUnverifiedProseNumbers(
  answer: string,
  referenceCorpus: string
): string[] {
  const cleanedProse = stripNonStatProseNumbers(answer);
  const proseNumbers = Array.from(new Set(extractNumericTokens(cleanedProse)));
  if (proseNumbers.length === 0) return [];

  const refNumSet = new Set(extractNumericTokens(referenceCorpus));
  const refLower = normalizeForMatch(referenceCorpus);
  const missing: string[] = [];

  for (const num of proseNumbers) {
    if (refNumSet.has(num)) continue;
    const wordForms = NUMBER_WORD_EQUIVALENTS[num];
    if (
      wordForms &&
      wordForms.some((w) =>
        w.includes(' ')
          ? refLower.includes(w)
          : new RegExp(`\\b${w.replace(/-/g, '[\\s-]')}\\b`, 'i').test(refLower)
      )
    ) {
      continue;
    }
    // Check ordinal suffix or scorecard "12" <-> "13" mention cleanly ONLY for manifesto digits
    if (num === '100' && /\bfirst\s+100\s+days\b/i.test(answer)) continue;
    missing.push(num);
  }

  return missing;
}

/**
 * Server-side grounding guardrail verifying:
 * 1. Every cited page in `claims_audit`, `ui_sources`, and inline brackets exists in 1..80.
 * 2. Every `claims_audit` / `extracted_facts` quote matches its cited page text (and claim numbers align).
 * 3. Numeric parity across `answer_markdown` holds against cited/retrieved DB pages WITHOUT rejecting
 *    clean conversational prose that omits inline `[Pillar X, p. Y]` brackets.
 */
export function verifyGroundedResponse(params: {
  answer: string;
  manifestoMarkdown: string;
  extractedFacts?: ExtractedManifestoFact[];
  claimsAudit?: ClaimAuditEntry[];
  uiSources?: Array<UiSource | { section?: string; pages?: number[]; page?: number }>;
  allowedPages?: number[];
  requireInlineCitations?: boolean;
  outOfScope?: boolean;
}): GroundingAuditResult {
  const answer = (params.answer || '').trim();
  const outOfScope = Boolean(params.outOfScope);
  const pagesMap = parseManifestoPages(params.manifestoMarkdown);

  const combinedFacts: ClaimAuditEntry[] = [
    ...(params.claimsAudit ?? []),
    ...(params.extractedFacts ?? []).map((f) => ({
      claim: f.quote,
      source_quote: f.quote,
      page: f.page,
      section: f.section,
      category: f.category,
    })),
  ];

  const inlineCitedPages = collectAllCitedPages(answer);
  const pageSet = new Set<number>(inlineCitedPages);
  for (const f of combinedFacts) {
    const p = Number(f.page);
    if (Number.isInteger(p)) pageSet.add(p);
  }
  const normalizedUiSources = normalizeUiSources(
    params.uiSources,
    [
      ...extractCitations(answer),
      ...combinedFacts
        .filter((f) => Number.isInteger(Number(f.page)) && Number(f.page) >= 1 && Number(f.page) <= 80)
        .map((f) => `${f.section || 'Manifesto'}, p. ${f.page}`),
    ],
    undefined
  );

  for (const rawSrc of params.uiSources ?? []) {
    if (!rawSrc || typeof rawSrc !== 'object') continue;
    const rawPages = Array.isArray((rawSrc as { pages?: unknown }).pages)
      ? (rawSrc as { pages: unknown[] }).pages
      : typeof (rawSrc as { page?: unknown }).page === 'number'
        ? [(rawSrc as { page: number }).page]
        : [];
    for (const rp of rawPages) {
      const p = Number(rp);
      if (Number.isInteger(p)) pageSet.add(p);
    }
  }

  const citedPages = Array.from(pageSet).sort((a, b) => a - b);
  const invalidPages: number[] = [];
  const validCitations: ParsedCitation[] = [];
  const ungroundedClaims: string[] = [];
  const unverifiedFactQuotes: UnverifiedFactQuote[] = [];
  const warnings: string[] = [];
  const allowedSet =
    params.allowedPages && params.allowedPages.length > 0 ? new Set(params.allowedPages) : null;

  for (const p of citedPages) {
    if (!pagesMap.has(p)) {
      invalidPages.push(p);
      ungroundedClaims.push(`Invalid cited page reference: p. ${p} (outside 1..80).`);
    } else if (allowedSet && !allowedSet.has(p)) {
      warnings.push(`Cited p. ${p} outside retrieved policy unit set.`);
    }
  }

  for (const cit of extractCitations(answer)) {
    const pages = expandCitationPages(cit.page);
    if (pages.length > 0 && pages.every((p) => pagesMap.has(p))) {
      validCitations.push(cit);
    }
  }

  let verifiedFactCount = 0;
  for (const fact of combinedFacts) {
    const page = Number(fact.page);
    const pageText = pagesMap.get(page);
    if (!pageText) {
      unverifiedFactQuotes.push({
        page,
        quote: fact.source_quote,
        reason: `Page ${page} does not exist in manifesto_clean.md.`,
      });
      ungroundedClaims.push(`Claim audit references missing page ${page}.`);
      continue;
    }

    const directMatch = doesQuoteMatchPage(fact.source_quote, pageText);
    const prevTail = (pagesMap.get(page - 1) ?? '').slice(-300);
    const nextHead = (pagesMap.get(page + 1) ?? '').slice(0, 300);
    const adjacentSeam = [prevTail, pageText, nextHead].join('\n');
    const adjMatch = directMatch.ok ? directMatch : doesQuoteMatchPage(fact.source_quote, adjacentSeam);

    if (adjMatch.ok) {
      // Check numeric parity between structured claim and cited page/seam
      if (fact.claim && fact.claim !== fact.source_quote) {
        const missingClaimNums = findUnverifiedProseNumbers(fact.claim, `${fact.source_quote}\n${adjacentSeam}`);
        if (missingClaimNums.length > 0) {
          unverifiedFactQuotes.push({
            page,
            quote: fact.claim,
            reason: `Claim number(s) ${missingClaimNums.join(', ')} absent from cited p. ${page}.`,
          });
          ungroundedClaims.push(
            `Claim number(s) ${missingClaimNums.join(', ')} not verified on p. ${page}.`
          );
          continue;
        }
      }
      verifiedFactCount++;
      if (!directMatch.ok) {
        warnings.push(`Fact quote on p. ${page} spans page boundary seam.`);
      }
    } else {
      unverifiedFactQuotes.push({
        page,
        quote: fact.source_quote,
        reason: directMatch.reason || 'Quote not verified against cited page.',
      });
      ungroundedClaims.push(`Unverified quote on p. ${page}: ${directMatch.reason}`);
    }
  }

  const validSourcePages = citedPages.filter((p) => pagesMap.has(p));

  if (!outOfScope) {
    if (validSourcePages.length === 0) {
      ungroundedClaims.push('In-scope answer contains zero verified manifesto sources (pages 1..80).');
    } else {
      // Numeric parity check across answer_markdown prose against all verified cited/retrieved pages
      const parityPages = new Set<number>(validSourcePages);
      for (const ap of params.allowedPages ?? []) {
        if (pagesMap.has(ap)) parityPages.add(ap);
      }
      const referenceCorpus = [
        ...Array.from(parityPages).map((p) => pagesMap.get(p) ?? ''),
        ...combinedFacts.map((f) => f.source_quote),
      ].join('\n');
      const unverifiedNums = findUnverifiedProseNumbers(answer, referenceCorpus);
      if (unverifiedNums.length > 0) {
        ungroundedClaims.push(
          `Prose figure(s) ${unverifiedNums.slice(0, 5).join(', ')} not found on cited manifesto pages.`
        );
      }

      if (params.requireInlineCitations === true) {
        if (validCitations.length === 0) {
          ungroundedClaims.push('In-scope answer contains zero verified [Pillar/Section, p. X] citations.');
        } else {
          const uncited = findUncitedSubstantiveClaims(answer);
          for (const claim of uncited) {
            ungroundedClaims.push(`Missing citation on claim: "${claim}"`);
          }
        }
      }
    }
  }

  const grounded =
    invalidPages.length === 0 &&
    unverifiedFactQuotes.length === 0 &&
    ungroundedClaims.length === 0;

  return {
    grounded,
    outOfScope,
    citedPages,
    invalidPages,
    ungroundedClaims,
    verifiedCitations: validCitations,
    uiSources: outOfScope ? [] : normalizedUiSources,
    verifiedFactCount,
    unverifiedFactQuotes,
    warnings,
  };
}
