export interface ParsedCitation {
  raw: string;
  section: string;
  page: string;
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
