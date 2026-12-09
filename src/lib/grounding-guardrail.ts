import { expandCitationPages, extractCitations, type ParsedCitation } from './citations';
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

export interface StructuredManifestoResponse {
  extracted_facts: ExtractedManifestoFact[];
  out_of_scope: boolean;
  contradictions_or_discrepancies?: string;
  synthesized_answer: string;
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

/**
 * Server-side grounding guardrail verifying:
 * 1. Every cited page number exists in the parsed 80-page manifesto document.
 * 2. Every Stage-1 extracted verbatim fact quote matches its cited page text.
 * 3. Every substantive in-scope claim includes an inline [Pillar/Section, p. X] citation.
 */
export function verifyGroundedResponse(params: {
  answer: string;
  manifestoMarkdown: string;
  extractedFacts?: ExtractedManifestoFact[];
  outOfScope?: boolean;
}): GroundingAuditResult {
  const answer = (params.answer || '').trim();
  const outOfScope = Boolean(params.outOfScope);
  const pagesMap = parseManifestoPages(params.manifestoMarkdown);

  const citedPages = collectAllCitedPages(answer);
  const invalidPages: number[] = [];
  const validCitations: ParsedCitation[] = [];
  const ungroundedClaims: string[] = [];
  const unverifiedFactQuotes: UnverifiedFactQuote[] = [];
  const warnings: string[] = [];

  for (const p of citedPages) {
    if (!pagesMap.has(p)) {
      invalidPages.push(p);
      ungroundedClaims.push(`Invalid cited page reference: p. ${p} (outside 1..80).`);
    }
  }

  for (const cit of extractCitations(answer)) {
    const pages = expandCitationPages(cit.page);
    if (pages.length > 0 && pages.every((p) => pagesMap.has(p))) {
      validCitations.push(cit);
    }
  }

  let verifiedFactCount = 0;
  for (const fact of params.extractedFacts ?? []) {
    const page = Number(fact.page);
    const pageText = pagesMap.get(page);
    if (!pageText) {
      unverifiedFactQuotes.push({
        page,
        quote: fact.quote,
        reason: `Page ${page} does not exist in manifesto_clean.md.`,
      });
      ungroundedClaims.push(`Extracted fact references missing page ${page}.`);
      continue;
    }

    const directMatch = doesQuoteMatchPage(fact.quote, pageText);
    if (directMatch.ok) {
      verifiedFactCount++;
      continue;
    }

    // Allow tight page-break seam (+/-300 chars) only when a sentence wraps across a physical PDF break
    const prevTail = (pagesMap.get(page - 1) ?? '').slice(-300);
    const nextHead = (pagesMap.get(page + 1) ?? '').slice(0, 300);
    const adjacentSeam = [prevTail, pageText, nextHead].join('\n');
    const adjMatch = doesQuoteMatchPage(fact.quote, adjacentSeam);
    if (adjMatch.ok) {
      verifiedFactCount++;
      warnings.push(`Fact quote on p. ${page} spans page boundary seam.`);
    } else {
      unverifiedFactQuotes.push({
        page,
        quote: fact.quote,
        reason: directMatch.reason || 'Quote not verified against cited page.',
      });
      ungroundedClaims.push(`Unverified quote on p. ${page}: ${directMatch.reason}`);
    }
  }

  if (!outOfScope) {
    if (validCitations.length === 0) {
      ungroundedClaims.push('In-scope answer contains zero verified [Pillar/Section, p. X] citations.');
    } else {
      const uncited = findUncitedSubstantiveClaims(answer);
      for (const claim of uncited) {
        ungroundedClaims.push(`Missing citation on claim: "${claim}"`);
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
    verifiedFactCount,
    unverifiedFactQuotes,
    warnings,
  };
}
