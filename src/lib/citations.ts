export interface ParsedCitation {
  raw: string;
  section: string;
  page: string;
}

export interface UiSource {
  section: string;
  pages: number[];
  label: string;
}

/**
 * Matches inline manifesto citations including single, range, comma-separated, and semicolon-separated lists:
 * [Pillar 1, p. 12], [Pillar 5, pp. 33-36], [Financing, pp. 70, 71],
 * [Pillar 3, p. 25; Financing, p. 69], etc.
 */
export const CITATION_REGEX =
  /\[([^\]\n]+,\s*pp?\.\s*\d+(?:\s*[-–]\s*\d+|\s*,\s*\d+)*(?:\s*;\s*[^\]\n]+,\s*pp?\.\s*\d+(?:\s*[-–]\s*\d+|\s*,\s*\d+)*)*)\]/gi;

/**
 * Extracts unique structured citations from a manifesto response string,
 * splitting semicolon-separated entries inside a single bracket group.
 */
export function extractCitations(text: string): ParsedCitation[] {
  if (!text) return [];
  const seen = new Set<string>();
  const results: ParsedCitation[] = [];

  for (const match of text.matchAll(CITATION_REGEX)) {
    const inner = match[1];
    const parts = inner.split(/\s*;\s*/);
    for (const part of parts) {
      const m = /^([^\]\n,]{2,64})\s*,\s*(pp?\.\s*\d+(?:\s*[-–]\s*\d+|\s*,\s*\d+)*)$/i.exec(part.trim());
      if (!m) continue;
      const section = m[1].replace(/\s+/g, ' ').trim();
      const page = m[2].replace(/\s+/g, ' ').trim();
      const raw = `[${section}, ${page}]`;
      const key = `${section.toLowerCase()}::${page.toLowerCase()}`;
      if (!seen.has(key)) {
        seen.add(key);
        results.push({ raw, section, page });
      }
    }
  }

  return results;
}

/**
 * Normalizes citations coming from either string arrays (e.g. ["Pillar 1, p. 12"])
 * or structured ParsedCitation objects, falling back to extracting from text.
 */
export function normalizeCitations(
  rawCitations: unknown,
  fallbackText?: string
): ParsedCitation[] {
  if (Array.isArray(rawCitations) && rawCitations.length > 0) {
    const seen = new Set<string>();
    const normalized: ParsedCitation[] = [];

    for (const entry of rawCitations) {
      if (typeof entry === 'string' && entry.trim()) {
        const clean = entry.trim().replace(/^\[|\]$/g, '');
        const raw = `[${clean}]`;
        const commaIdx = clean.lastIndexOf(',');
        const section = commaIdx > -1 ? clean.slice(0, commaIdx).trim() : clean;
        const page = commaIdx > -1 ? clean.slice(commaIdx + 1).trim() : '';
        const key = raw.toLowerCase();
        if (!seen.has(key)) {
          seen.add(key);
          normalized.push({ raw, section, page });
        }
      } else if (entry && typeof entry === 'object') {
        const obj = entry as Partial<ParsedCitation>;
        const raw =
          typeof obj.raw === 'string' && obj.raw.trim()
            ? obj.raw.trim()
            : obj.section && obj.page
              ? `[${obj.section}, ${obj.page}]`
              : '';
        if (raw && !seen.has(raw.toLowerCase())) {
          seen.add(raw.toLowerCase());
          normalized.push({
            raw,
            section: typeof obj.section === 'string' ? obj.section : '',
            page: typeof obj.page === 'string' ? obj.page : '',
          });
        }
      }
    }

    if (normalized.length > 0) return normalized;
  }

  return fallbackText ? extractCitations(fallbackText) : [];
}

/**
 * Extracts the first integer page number (1..80) from a citation string or page label.
 */
export function parseCitationPageNumber(rawOrPage: string): number | null {
  const match = /\bpp?\.\s*(\d{1,3})\b/i.exec(rawOrPage) ?? /\b(\d{1,3})\b/.exec(rawOrPage);
  if (!match) return null;
  const page = Number(match[1]);
  if (!Number.isInteger(page) || page < 1 || page > 80) return null;
  return page;
}

/**
 * Expands any single page (`p. 18`), page range (`pp. 33-36`), or comma list (`pp. 70, 71`)
 * into all integer page numbers referenced.
 */
export function expandCitationPages(rawOrPage: string): number[] {
  const seen = new Set<number>();
  const body = rawOrPage.replace(/^pp?\.\s*/i, '');
  for (const segment of body.split(/\s*,\s*/)) {
    const rangeMatch = /^(\d{1,3})(?:\s*[-–]\s*(\d{1,3}))?$/.exec(segment.trim());
    if (!rangeMatch) continue;
    const start = Number(rangeMatch[1]);
    const end = rangeMatch[2] ? Number(rangeMatch[2]) : start;
    if (Number.isInteger(start) && Number.isInteger(end) && end >= start && end - start <= 25) {
      for (let p = start; p <= end; p++) seen.add(p);
    } else if (Number.isInteger(start)) {
      seen.add(start);
    }
  }
  return Array.from(seen).sort((a, b) => a - b);
}

/**
 * Formats integer pages `[33, 34, 35]` -> `"pp. 33–35"`, `[18]` -> `"p. 18"`, `[22, 23, 25]` -> `"pp. 22–23, 25"`.
 */
export function formatPageRangeLabel(pages: number[]): string {
  const unique = Array.from(new Set(pages.filter((p) => Number.isInteger(p) && p >= 1 && p <= 80))).sort(
    (a, b) => a - b
  );
  if (unique.length === 0) return '';
  if (unique.length === 1) return `p. ${unique[0]}`;

  const segments: string[] = [];
  let start = unique[0];
  let prev = unique[0];
  for (let i = 1; i < unique.length; i++) {
    const cur = unique[i];
    if (cur === prev + 1) {
      prev = cur;
      continue;
    }
    segments.push(start === prev ? `${start}` : `${start}–${prev}`);
    start = cur;
    prev = cur;
  }
  segments.push(start === prev ? `${start}` : `${start}–${prev}`);
  return `pp. ${segments.join(', ')}`;
}

export function normalizeSectionLabel(rawSection: string): string {
  const clean = rawSection.replace(/^\[|\]$/g, '').trim();
  if (!clean) return 'Manifesto';
  const pillarMatch = /^Pillar\s*(\d{1,2})\b/i.exec(clean);
  if (pillarMatch) return `Pillar ${Number(pillarMatch[1])}`;
  if (/financing|fiscal\s+rule/i.test(clean)) return 'Financing';
  if (/first\s+100\s+days/i.test(clean)) return 'First 100 Days';
  if (/scorecard/i.test(clean)) return '2031 Scorecard';
  if (/past\s+record/i.test(clean)) return 'Past Record';
  if (/state\s+of\s+the\s+nation/i.test(clean)) return 'State of the Nation';
  if (/foreword|introduction|executive\s+summary|preamble/i.test(clean)) return 'Introduction';
  return clean.split(':')[0].split('—')[0].trim() || 'Manifesto';
}

/**
 * Groups cited sections and integer pages into compact clickable UI source pills
 * such as `{ section: "Pillar 5", pages: [33, 34, 35], label: "Pillar 5 · pp. 33–35" }`.
 */
export function buildUiSourcesFromCitations(
  rawCitations: Array<ParsedCitation | string> | undefined,
  fallbackPages?: number[],
  resolveSectionForPage?: (page: number) => string
): UiSource[] {
  const sectionPages = new Map<string, Set<number>>();
  const sectionOrder: string[] = [];

  const add = (sectionRaw: string, pageNum: number) => {
    if (!Number.isInteger(pageNum) || pageNum < 1 || pageNum > 80) return;
    const section = normalizeSectionLabel(sectionRaw);
    let set = sectionPages.get(section);
    if (!set) {
      set = new Set<number>();
      sectionPages.set(section, set);
      sectionOrder.push(section);
    }
    set.add(pageNum);
  };

  for (const entry of normalizeCitations(rawCitations)) {
    const expanded = expandCitationPages(entry.page || entry.raw);
    const sec = entry.section || (expanded[0] && resolveSectionForPage ? resolveSectionForPage(expanded[0]) : '');
    for (const p of expanded) {
      add(sec || (resolveSectionForPage ? resolveSectionForPage(p) : 'Manifesto'), p);
    }
  }

  if (sectionOrder.length === 0 && Array.isArray(fallbackPages)) {
    for (const p of fallbackPages) {
      add(resolveSectionForPage ? resolveSectionForPage(p) : 'Manifesto', p);
    }
  }

  return sectionOrder
    .map((section) => {
      const pages = Array.from(sectionPages.get(section) ?? []).sort((a, b) => a - b);
      const range = formatPageRangeLabel(pages);
      return {
        section,
        pages,
        label: range ? `${section} · ${range}` : section,
      };
    })
    .filter((u) => u.pages.length > 0);
}

/**
 * Normalizes pre-built UiSource objects and removes invalid pages outside 1..80.
 */
export function normalizeUiSources(
  rawSources: unknown,
  fallbackCitations?: Array<ParsedCitation | string>,
  fallbackPages?: number[],
  resolveSectionForPage?: (page: number) => string
): UiSource[] {
  if (Array.isArray(rawSources) && rawSources.length > 0) {
    const merged = new Map<string, Set<number>>();
    const order: string[] = [];
    for (const item of rawSources) {
      if (!item || typeof item !== 'object') continue;
      const obj = item as { section?: unknown; pages?: unknown; page?: unknown };
      const section = normalizeSectionLabel(typeof obj.section === 'string' ? obj.section : '');
      const pagesRaw = Array.isArray(obj.pages)
        ? obj.pages
        : typeof obj.page === 'number'
          ? [obj.page]
          : [];
      const valid = pagesRaw.map(Number).filter((p) => Number.isInteger(p) && p >= 1 && p <= 80);
      if (valid.length === 0) continue;
      let set = merged.get(section);
      if (!set) {
        set = new Set<number>();
        merged.set(section, set);
        order.push(section);
      }
      for (const p of valid) set.add(p);
    }
    if (order.length > 0) {
      return order.map((section) => {
        const pages = Array.from(merged.get(section) ?? []).sort((a, b) => a - b);
        return {
          section,
          pages,
          label: `${section} · ${formatPageRangeLabel(pages)}`,
        };
      });
    }
  }
  return buildUiSourcesFromCitations(fallbackCitations, fallbackPages, resolveSectionForPage);
}

/**
 * Converts compact `UiSource[]` pills into `ParsedCitation[]` entries for drawer navigation.
 */
export function uiSourcesToParsedCitations(sources: UiSource[]): ParsedCitation[] {
  const out: ParsedCitation[] = [];
  const seen = new Set<string>();
  for (const src of sources) {
    for (const p of src.pages) {
      const pageLabel = `p. ${p}`;
      const raw = `[${src.section}, ${pageLabel}]`;
      const key = raw.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        out.push({ raw, section: src.section, page: pageLabel });
      }
    }
  }
  return out;
}

/**
 * Removes inline `[Pillar X, p. Y]` citation tags from conversational prose while preserving
 * non-citation brackets like `[30%]` and keeping punctuation and whitespace natural.
 */
export function stripInlineBracketCitations(text: string): string {
  if (!text) return '';
  return text
    .replace(CITATION_REGEX, '')
    .replace(/\s+\[\s*(?:pp?\.|Page)\s*\d+[^\]]*\]/gi, '')
    .replace(/\[\s*(?:pp?\.|Page)\s*\d+[^\]]*\]/gi, '')
    .replace(/[ \t]+([.,;:!?])/g, '$1')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\n[ \t]+/g, '\n')
    .trim();
}
