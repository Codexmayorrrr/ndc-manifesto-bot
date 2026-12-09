'use client';

import React from 'react';
import { CITATION_REGEX, parseCitationPageNumber } from '@/lib/citations';

export interface CitationSelection {
  raw: string;
  page: number;
}

interface MarkdownWithCitationsProps {
  content: string;
  onSelectCitation?: (selection: CitationSelection) => void;
  compact?: boolean;
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim();
  const stripped = trimmed.replace(/^\|/, '').replace(/\|$/, '');
  return stripped.split('|').map((cell) => cell.trim());
}

function isTableSeparatorLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('|')) return false;
  const cells = splitTableRow(trimmed);
  return cells.length >= 2 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function isNumericCell(value: string): boolean {
  const clean = value.replace(/[₦$%,.\s+-]/g, '');
  return clean.length > 0 && /^\d+$/.test(clean);
}

/**
 * Renders inline formatting (**bold**, *italic*, `code`) and clickable [Pillar X, p. Y] citation links.
 */
function renderInlineNodes(
  text: string,
  keyPrefix: string,
  onSelectCitation?: (selection: CitationSelection) => void
): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const tokenRegex = new RegExp(
    `(${CITATION_REGEX.source}|\\*\\*[^*]+\\*\\*|\\*[^*]+\\*|\\\`[^\`]+\\\`)`,
    'gi'
  );

  let lastIndex = 0;
  let matchIndex = 0;

  for (const match of text.matchAll(tokenRegex)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      nodes.push(text.slice(lastIndex, start));
    }

    const token = match[0];
    const key = `${keyPrefix}-${matchIndex++}`;

    if (new RegExp(`^${CITATION_REGEX.source}$`, 'i').test(token)) {
      const page = parseCitationPageNumber(token);
      if (onSelectCitation && page !== null) {
        nodes.push(
          <button
            key={key}
            type="button"
            onClick={() => onSelectCitation({ raw: token, page })}
            aria-label={`Open page ${page} for ${token.slice(1, -1)}`}
            className="citation-link press-feedback cursor-pointer"
          >
            {token}
          </button>
        );
      } else {
        nodes.push(
          <span key={key} className="citation-link">
            {token}
          </span>
        );
      }
    } else if (token.startsWith('**') && token.endsWith('**')) {
      nodes.push(
        <strong key={key} className="font-semibold text-[var(--ink-primary)]">
          {renderInlineNodes(token.slice(2, -2), `${key}-b`, onSelectCitation)}
        </strong>
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(
        <em key={key} className="italic">
          {renderInlineNodes(token.slice(1, -1), `${key}-i`, onSelectCitation)}
        </em>
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(
        <code
          key={key}
          className="rounded-md bg-[var(--bg-surface-muted)] px-1.5 py-0.5 font-[family-name:var(--font-mono)] text-[0.875em] text-[var(--ink-primary)]"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else {
      nodes.push(token);
    }

    lastIndex = start + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

export function MarkdownWithCitations({
  content,
  onSelectCitation,
  compact = false,
}: MarkdownWithCitationsProps) {
  if (!content) return null;

  const lines = content.replace(/\r\n/g, '\n').split('\n');
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    if (/^---+$/.test(trimmed)) {
      blocks.push(<hr key={`hr-${blockKey++}`} className="my-4 border-[var(--border-subtle)]" />);
      i++;
      continue;
    }

    if (
      trimmed.includes('|') &&
      i + 1 < lines.length &&
      isTableSeparatorLine(lines[i + 1])
    ) {
      const headers = splitTableRow(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length) {
        const rowTrimmed = lines[i].trim();
        if (!rowTrimmed || !rowTrimmed.includes('|') || /^---+$/.test(rowTrimmed)) {
          break;
        }
        rows.push(splitTableRow(rowTrimmed));
        i++;
      }

      const key = `tbl-${blockKey++}`;
      blocks.push(
        <div
          key={key}
          className="my-4 overflow-x-auto rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]"
        >
          <table className="w-full border-collapse text-start text-sm">
            <thead>
              <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-surface-muted)]">
                {headers.map((header, hIdx) => (
                  <th
                    key={`${key}-h-${hIdx}`}
                    scope="col"
                    className="px-3.5 py-2.5 text-start text-xs font-semibold uppercase tracking-wide text-[var(--ink-secondary)]"
                  >
                    {renderInlineNodes(header, `${key}-h-${hIdx}`, onSelectCitation)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-subtle)]">
              {rows.map((row, rIdx) => (
                <tr key={`${key}-r-${rIdx}`} className="align-top">
                  {headers.map((_, cIdx) => {
                    const cell = row[cIdx] ?? '';
                    const numeric = isNumericCell(cell);
                    return (
                      <td
                        key={`${key}-r-${rIdx}-c-${cIdx}`}
                        className={`px-3.5 py-2.5 leading-snug text-[var(--ink-primary)] ${
                          numeric ? 'tabular-nums font-medium' : ''
                        }`}
                      >
                        {renderInlineNodes(cell, `${key}-r-${rIdx}-c-${cIdx}`, onSelectCitation)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    const headingMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const headingText = headingMatch[2];
      const key = `h-${blockKey++}`;
      if (level === 1) {
        blocks.push(
          <h2
            key={key}
            className="mt-5 mb-2 font-editorial text-xl font-bold leading-snug tracking-tight text-[var(--ink-primary)] first:mt-0 [text-wrap:balance]"
          >
            {renderInlineNodes(headingText, key, onSelectCitation)}
          </h2>
        );
      } else if (level === 2) {
        blocks.push(
          <h3
            key={key}
            className="mt-4 mb-1.5 text-base font-semibold leading-snug text-[var(--ink-primary)] first:mt-0 [text-wrap:balance]"
          >
            {renderInlineNodes(headingText, key, onSelectCitation)}
          </h3>
        );
      } else {
        blocks.push(
          <h4
            key={key}
            className="mt-3.5 mb-1 text-sm font-semibold uppercase tracking-wide text-[var(--ink-secondary)] first:mt-0"
          >
            {renderInlineNodes(headingText, key, onSelectCitation)}
          </h4>
        );
      }
      i++;
      continue;
    }

    if (trimmed.startsWith('> ')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('> ')) {
        quoteLines.push(lines[i].trim().slice(2));
        i++;
      }
      const key = `bq-${blockKey++}`;
      blocks.push(
        <blockquote
          key={key}
          className="my-3 border-s-2 border-[var(--accent-solid)] bg-[var(--bg-surface-muted)] px-4 py-2.5 text-[0.95rem] leading-[1.6] text-[var(--ink-secondary)]"
        >
          {renderInlineNodes(quoteLines.join(' '), key, onSelectCitation)}
        </blockquote>
      );
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*]\s+/, ''));
        i++;
      }
      const key = `ul-${blockKey++}`;
      blocks.push(
        <ul key={key} className="my-3 space-y-2 ps-5 list-disc marker:text-[var(--ink-muted)]">
          {items.map((item, idx) => (
            <li key={`${key}-li-${idx}`} className="leading-[1.65] text-[var(--ink-primary)]">
              {renderInlineNodes(item, `${key}-li-${idx}`, onSelectCitation)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
        i++;
      }
      const key = `ol-${blockKey++}`;
      blocks.push(
        <ol
          key={key}
          className="my-3 space-y-2 ps-5 list-decimal marker:font-semibold marker:text-[var(--ink-secondary)]"
        >
          {items.map((item, idx) => (
            <li key={`${key}-li-${idx}`} className="leading-[1.65] text-[var(--ink-primary)]">
              {renderInlineNodes(item, `${key}-li-${idx}`, onSelectCitation)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    const paragraphLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^(#{1,3})\s+/.test(lines[i].trim()) &&
      !lines[i].trim().startsWith('> ') &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !/^---+$/.test(lines[i].trim()) &&
      !(
        lines[i].trim().includes('|') &&
        i + 1 < lines.length &&
        isTableSeparatorLine(lines[i + 1])
      )
    ) {
      paragraphLines.push(lines[i].trim());
      i++;
    }
    const key = `p-${blockKey++}`;
    blocks.push(
      <p key={key} className="my-2.5 leading-[1.65] text-[var(--ink-primary)] first:mt-0 last:mb-0">
        {renderInlineNodes(paragraphLines.join(' '), key, onSelectCitation)}
      </p>
    );
  }

  return (
    <div
      className={`max-w-[68ch] break-words [overflow-wrap:anywhere] text-start ${
        compact ? 'text-[15px]' : 'text-base'
      }`}
    >
      {blocks}
    </div>
  );
}
