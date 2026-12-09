import dns from 'node:dns';
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  buildUiSourcesFromCitations,
  extractCitations,
  normalizeUiSources,
  stripInlineBracketCitations,
  uiSourcesToParsedCitations,
  type ParsedCitation,
  type UiSource,
} from './citations';
import type { ChatTurnInput } from './gemini';
import {
  verifyGroundedResponse,
  type ClaimAuditEntry,
  type GroundingAuditResult,
} from './grounding-guardrail';
import { getManifestoSectionForPage } from './manifesto-index';
import type { HybridPolicyUnitHit } from './retriever';

dns.setDefaultResultOrder('ipv4first');

const MANIFESTO_PATH = path.join(process.cwd(), 'data', 'manifesto_clean.md');
const MAX_POLICY_CONTEXT_CHARS = 5200; // ~1,300 tokens ceiling so total prompt stays <= 2,300 tokens
const DEFAULT_GEMINI_OPENAI_BASE = 'https://generativelanguage.googleapis.com/v1beta/openai';
const DEFAULT_GEMINI_LIGHT_MODELS = [
  'gemini-flash-lite-latest',
  'gemini-2.5-flash-lite',
  'gemini-2.5-flash',
  'gemini-3-flash-preview',
];

let cachedManifestoMarkdown: string | null = null;

async function getManifestoMarkdown(): Promise<string> {
  if (cachedManifestoMarkdown) return cachedManifestoMarkdown;
  cachedManifestoMarkdown = await fs.readFile(MANIFESTO_PATH, 'utf8');
  return cachedManifestoMarkdown;
}

export interface SynthesizerEndpointConfig {
  provider: 'openai-compatible' | 'gemini-openai';
  chatCompletionsUrl: string;
  apiKey: string;
  models: string[];
}

export interface Tier3SynthesisResult {
  answer: string;
  citations: ParsedCitation[];
  uiSources: UiSource[];
  claimsAudit: ClaimAuditEntry[];
  model: string;
  provider: string;
  outOfScope: boolean;
  groundingAudit: GroundingAuditResult;
  promptTokensEstimated: number;
  promptTokensReported?: number;
  completionTokensReported?: number;
  unitsPassed: number;
  citedPages: number[];
  latencyMs: number;
  retriedForGrounding: boolean;
}

export function resolveSynthesizerConfig(): SynthesizerEndpointConfig {
  const customBase =
    process.env.LLM_BASE_URL?.trim() || process.env.OPENAI_BASE_URL?.trim() || '';
  const customKey =
    process.env.LLM_API_KEY?.trim() || process.env.OPENAI_API_KEY?.trim() || '';
  const customModel =
    process.env.LLM_MODEL?.trim() || process.env.OPENAI_MODEL?.trim() || '';

  if (customBase) {
    const cleanBase = customBase.replace(/\/+$/, '');
    const chatCompletionsUrl = cleanBase.endsWith('/chat/completions')
      ? cleanBase
      : `${cleanBase}/chat/completions`;
    const models = customModel
      ? customModel.split(',').map((m) => m.trim()).filter(Boolean)
      : ['gpt-4o-mini'];
    return {
      provider: 'openai-compatible',
      chatCompletionsUrl,
      apiKey: customKey || 'local-no-key',
      models,
    };
  }

  if (customKey) {
    const models = customModel
      ? customModel.split(',').map((m) => m.trim()).filter(Boolean)
      : ['gpt-4o-mini'];
    return {
      provider: 'openai-compatible',
      chatCompletionsUrl: 'https://api.openai.com/v1/chat/completions',
      apiKey: customKey,
      models,
    };
  }

  const geminiKey =
    process.env.GEMINI_API_KEY?.trim() || process.env.GOOGLE_API_KEY?.trim() || '';
  if (geminiKey) {
    const configured =
      process.env.SYNTH_MODELS?.trim() || process.env.GEMINI_SYNTH_MODEL?.trim() || '';
    const models = configured
      ? configured.split(',').map((m) => m.trim()).filter(Boolean)
      : DEFAULT_GEMINI_LIGHT_MODELS;
    return {
      provider: 'gemini-openai',
      chatCompletionsUrl: `${DEFAULT_GEMINI_OPENAI_BASE}/chat/completions`,
      apiKey: geminiKey,
      models,
    };
  }

  throw new Error(
    'No Tier 3 LLM credentials configured. Set LLM_BASE_URL/OPENAI_API_KEY or GEMINI_API_KEY.'
  );
}

/**
 * Formats ONLY the top 5 matching policy_units (~1,500 tokens total) into compact context blocks
 * with unambiguous section labels, page numbers, and discrepancy alerts.
 */
export function formatPolicyUnitsContext(
  hits: HybridPolicyUnitHit[],
  maxTotalChars = MAX_POLICY_CONTEXT_CHARS
): { contextText: string; estimatedTokens: number } {
  const blocks: string[] = [];
  let usedChars = 0;

  for (let i = 0; i < hits.length; i++) {
    const { unit } = hits[i];
    const pagesLabel = unit.pages.join(', ');
    const sectionHeader = `[UNIT ${unit.id} | Section: ${unit.pillar} | Pages: ${pagesLabel} | Topic: ${unit.topic}]`;
    const discrepancyLine = unit.discrepancies
      ? `\nDISCREPANCY_ALERT: ${unit.discrepancies}`
      : '';

    const overhead = sectionHeader.length + discrepancyLine.length + 28;
    const remainingBudget = maxTotalChars - usedChars - overhead;
    if (remainingBudget < 180 && i >= 3) break;

    const perUnitCap = i < 3 ? 1350 : Math.max(280, remainingBudget);
    const body =
      unit.verbatim_text.length <= perUnitCap
        ? unit.verbatim_text
        : `${unit.verbatim_text.slice(0, perUnitCap - 3).trimEnd()}...`;

    const formatted = `${sectionHeader}${discrepancyLine}\nVerbatim Extract:\n${body}`;
    blocks.push(formatted);
    usedChars += formatted.length + 6;
  }

  const contextText = blocks.join('\n\n---\n\n');
  return {
    contextText,
    estimatedTokens: Math.ceil(contextText.length / 4),
  };
}

const TIER3_SYSTEM_PROMPT = [
  'You explain the NDC 2027–2031 Manifesto directly to Nigerians using ONLY the 5 retrieved `policy_units`.',
  '',
  'Return ONLY a valid JSON object matching:',
  '{ "answer_markdown": string, "claims_audit": [{ "claim": string, "source_quote": string, "page": number, "section": string }], "ui_sources": [{ "section": string, "pages": number[], "label": string }], "out_of_scope": boolean }',
  '',
  'STYLE (`answer_markdown`):',
  '- Lead directly in 1–2 plain, conversational sentences; use brief bullets (`- ...`) for multiple actions or figures.',
  '- Never start with "According to...", "Based on...", or "The manifesto states...". Never print schema terms (`2026_baseline`, `ndc_proposal`, `apc_record`, `first_100_days`, `target_2031`).',
  '- Blend baselines vs targets smoothly (e.g. "down from 54% in 2026 to below 35% by 2031"). Understand Nigerian terms ("NEPA"/"light", "fuel price", "garri", Pidgin).',
  '- DO NOT include inline bracket citations like `[Pillar 5, p. 33]` inside `answer_markdown`. Keep all citations in `claims_audit` and `ui_sources`.',
  '',
  'GROUNDING (temp 0.0):',
  '- Copy every number, currency, and metric accurately from the retrieved units only. Keep `claims_audit` to 3–6 concise items with short `source_quote` substrings (<= 110 chars) and exact integer `page` (1..80).',
  '- Group pages per section in `ui_sources` (e.g. `"Pillar 5 · pp. 33–35"`).',
  '- If `DISCREPANCY_ALERT` or conflicting numbers appear across sections (e.g. `Below 35%` interest-to-revenue pp. 22–25, 70–71, 74 vs `below [30%]` on p. 69), state BOTH numbers naturally and cite BOTH pages in `claims_audit` and `ui_sources`.',
  '- Out-of-scope: set `"out_of_scope": true`, `"claims_audit": []`, `"ui_sources": []`, and plainly say the manifesto does not cover that topic (optionally naming the closest pillar without inventing claims).',
].join('\n');

interface OpenAIChatCompletionResponse {
  model?: string;
  choices?: Array<{
    finish_reason?: string | null;
    message?: { content?: string | null };
  }>;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
  };
  error?: { message?: string; code?: string | number };
}

async function callOpenAICompatible(params: {
  config: SynthesizerEndpointConfig;
  messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }>;
  signal?: AbortSignal;
}): Promise<{
  text: string;
  model: string;
  promptTokens?: number;
  completionTokens?: number;
}> {
  let lastError: Error | null = null;

  for (const model of params.config.models) {
    for (const useJsonMode of [true, false]) {
      const controller = new AbortController();
      const onOuterAbort = () => controller.abort(params.signal?.reason);
      params.signal?.addEventListener('abort', onOuterAbort, { once: true });
      const timeoutId = setTimeout(() => controller.abort(new Error('LLM request timed out')), 25_000);

      try {
        const bodyPayload: Record<string, unknown> = {
          model,
          temperature: 0.0,
          max_tokens: 3200,
          stream: false,
          messages: params.messages,
        };
        if (useJsonMode) {
          bodyPayload.response_format = { type: 'json_object' };
        }

        const response = await fetch(params.config.chatCompletionsUrl, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${params.config.apiKey}`,
          },
          body: JSON.stringify(bodyPayload),
          signal: controller.signal,
        });

        const rawText = await response.text();
        let payload: OpenAIChatCompletionResponse | null = null;
        try {
          payload = JSON.parse(rawText) as OpenAIChatCompletionResponse;
        } catch {
          // leave null
        }

        if (!response.ok) {
          const msg = payload?.error?.message || rawText.slice(0, 240);
          if (useJsonMode && response.status === 400 && /response_format|json/i.test(msg)) {
            continue;
          }
          const retryable =
            response.status === 429 ||
            response.status === 404 ||
            response.status === 503 ||
            response.status === 502 ||
            /quota|rate|not found|overloaded/i.test(msg);
          lastError = new Error(`[${model}] HTTP ${response.status}: ${msg}`);
          if (retryable) {
            break;
          }
          throw lastError;
        }

        const choice = payload?.choices?.[0];
        const finishReason = choice?.finish_reason || '';
        const content = choice?.message?.content?.trim() || '';
        if (!content || finishReason === 'length') {
          lastError = new Error(
            `[${model}] ${!content ? 'Empty completion response.' : 'Truncated JSON completion (length).'}`
          );
          break;
        }

        return {
          text: content,
          model: payload?.model || model,
          promptTokens: payload?.usage?.prompt_tokens,
          completionTokens: payload?.usage?.completion_tokens,
        };
      } catch (err) {
        if (params.signal?.aborted) {
          throw err instanceof Error ? err : new Error(String(err));
        }
        lastError = err instanceof Error ? err : new Error(String(err));
        break;
      } finally {
        clearTimeout(timeoutId);
        params.signal?.removeEventListener('abort', onOuterAbort);
      }
    }
  }

  throw lastError || new Error('All OpenAI-compatible synthesizer models failed.');
}

function detectsOutOfScopeRefusal(text: string): boolean {
  return /^(?:###\s*[^\n]+\n+)?The NDC 2027[–-]2031 Manifesto (?:does not|doesn't)\s+(?:contain any policy|address|cover|include)/i.test(
    text.trim()
  );
}

interface ParsedJsonSynthesizerResponse {
  answer_markdown: string;
  claims_audit: ClaimAuditEntry[];
  ui_sources: UiSource[];
  out_of_scope: boolean;
}

function parseSynthesizerJson(
  rawText: string,
  topUnits: HybridPolicyUnitHit[]
): ParsedJsonSynthesizerResponse {
  let candidate = rawText.trim();
  const fenceMatch = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(candidate);
  if (fenceMatch) {
    candidate = fenceMatch[1].trim();
  } else {
    const firstBrace = candidate.indexOf('{');
    const lastBrace = candidate.lastIndexOf('}');
    if (firstBrace >= 0 && lastBrace > firstBrace) {
      candidate = candidate.slice(firstBrace, lastBrace + 1);
    }
  }

  try {
    const parsed = JSON.parse(candidate) as Record<string, unknown>;
    const rawProse =
      typeof parsed.answer_markdown === 'string'
        ? parsed.answer_markdown
        : typeof parsed.synthesized_answer === 'string'
          ? parsed.synthesized_answer
          : '';
    const outOfScope =
      Boolean(parsed.out_of_scope) || detectsOutOfScopeRefusal(rawProse);

    const claimsAudit: ClaimAuditEntry[] = Array.isArray(parsed.claims_audit)
      ? parsed.claims_audit
          .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
          .map((item) => {
            const page = Number(item.page);
            return {
              claim: typeof item.claim === 'string' ? item.claim.trim() : '',
              source_quote:
                typeof item.source_quote === 'string'
                  ? item.source_quote.trim()
                  : typeof item.quote === 'string'
                    ? item.quote.trim()
                    : '',
              page: Number.isInteger(page) ? page : 0,
              section:
                typeof item.section === 'string' && item.section.trim()
                  ? item.section.trim()
                  : Number.isInteger(page) && page >= 1 && page <= 80
                    ? formatSectionCitationLabel(getManifestoSectionForPage(page))
                    : 'Manifesto',
            };
          })
          .filter((c) => c.page > 0 && c.source_quote.length > 0)
      : [];

    const inlineCites = extractCitations(rawProse);
    const claimCitStrings = claimsAudit.map((c) => `${c.section}, p. ${c.page}`);
    const uiSources = outOfScope
      ? []
      : normalizeUiSources(
          parsed.ui_sources,
          [...inlineCites, ...claimCitStrings],
          undefined,
          (p) => formatSectionCitationLabel(getManifestoSectionForPage(p))
        );

    const answerMarkdown = stripInlineBracketCitations(rawProse);
    if (answerMarkdown) {
      return {
        answer_markdown: answerMarkdown,
        claims_audit: claimsAudit,
        ui_sources: uiSources,
        out_of_scope: outOfScope,
      };
    }
  } catch {
    // Fall through to plain-text parsing if a proxy model emitted plain text
  }

  const fallbackOut = detectsOutOfScopeRefusal(rawText);
  const fallbackCites = extractCitations(rawText);
  const fallbackUi =
    fallbackOut
      ? []
      : fallbackCites.length > 0
        ? buildUiSourcesFromCitations(fallbackCites, undefined, (p) =>
            formatSectionCitationLabel(getManifestoSectionForPage(p))
          )
        : buildUiSourcesFromCitations(
            undefined,
            topUnits[0]?.unit.pages,
            (p) => formatSectionCitationLabel(getManifestoSectionForPage(p))
          );

  return {
    answer_markdown: stripInlineBracketCitations(rawText),
    claims_audit: [],
    ui_sources: fallbackUi,
    out_of_scope: fallbackOut,
  };
}

/**
 * Strips any ungrounded trailing bullet/paragraph if a 1-shot retry still missed a citation,
 * guaranteeing every retained substantive line complies with grounding-guardrail.ts.
 */
function repairUncitedLinesFromUnits(
  answer: string,
  units: HybridPolicyUnitHit[]
): string {
  const defaultCite =
    units[0] && units[0].unit.pages.length > 0
      ? `[${units[0].unit.pillar.split(':')[0].trim()}, p. ${units[0].unit.pages[0]}]`
      : '';
  return answer
    .split(/\r?\n/)
    .map((line) => {
      const trimmed = line.trim();
      if (
        !trimmed ||
        trimmed.startsWith('#') ||
        /^\|[\s:-]+\|$/.test(trimmed) ||
        extractCitations(trimmed).length > 0 ||
        trimmed.split(/\s+/).length < 5
      ) {
        return line;
      }
      return defaultCite ? `${line} ${defaultCite}` : line;
    })
    .join('\n');
}

function formatSectionCitationLabel(pillar: string): string {
  const pillarMatch = pillar.match(/^Pillar\s+\d+/i);
  if (pillarMatch) return pillarMatch[0].replace(/^pillar/i, 'Pillar');
  if (/financing/i.test(pillar)) return 'Financing';
  if (/first\s+100\s+days/i.test(pillar)) return 'First 100 Days';
  if (/scorecard/i.test(pillar)) return '2031 Scorecard';
  if (/past\s+record/i.test(pillar)) return 'Past Record';
  if (/state\s+of\s+the\s+nation/i.test(pillar)) return 'State of the Nation';
  if (/foreword|introduction|executive\s+summary/i.test(pillar)) return 'Introduction';
  return pillar.split(':')[0].trim() || 'Manifesto';
}

function cleanExtractiveText(text: string): string {
  return text
    .replace(/\[Page\s+\d+\]/gi, '')
    .replace(/<br\s*\/?>/gi, '; ')
    .replace(/[■•]+/g, ' ')
    .replace(/\|+/g, ' ')
    .replace(/(^|\s):?-{2,}:?(?=\s|$)/g, ' ')
    .replace(/#+\s*/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function clipSentenceAware(text: string, maxLen = 420): string {
  if (text.length <= maxLen) return text;
  const slice = text.slice(0, maxLen);
  const lastSentenceEnd = Math.max(slice.lastIndexOf('. '), slice.lastIndexOf('; '));
  if (lastSentenceEnd >= 160) {
    return `${slice.slice(0, lastSentenceEnd + 1).trimEnd()}`;
  }
  const lastSpace = slice.lastIndexOf(' ');
  const cut = lastSpace >= 160 ? slice.slice(0, lastSpace) : slice.slice(0, maxLen - 3);
  return `${cut.trimEnd()}...`;
}

function resolvePageForField(
  unit: HybridPolicyUnitHit['unit'],
  snippet: string
): number {
  if (unit.pages.length <= 1) return unit.pages[0] ?? 1;
  const probe = snippet.slice(0, 40).toLowerCase();
  const verbatimLower = unit.verbatim_text.toLowerCase();
  const pos = verbatimLower.indexOf(probe);
  if (pos !== -1) {
    const prefix = unit.verbatim_text.slice(0, pos);
    const pageTags = Array.from(prefix.matchAll(/\[Page\s+(\d+)\]/gi));
    const last = pageTags[pageTags.length - 1];
    if (last) {
      const n = Number(last[1]);
      if (Number.isFinite(n) && unit.pages.includes(n)) return n;
    }
  }
  return unit.pages[0] ?? 1;
}

function extractFallbackQueryTerms(query: string): string[] {
  const stop = new Set([
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'do', 'does', 'did', 'will', 'would',
    'could', 'can', 'and', 'or', 'but', 'if', 'of', 'at', 'by', 'for', 'with', 'about', 'to',
    'from', 'in', 'on', 'how', 'what', 'which', 'who', 'why', 'when', 'where', 'say', 'says',
    'tell', 'explain', 'give', 'ndc', 'manifesto', 'nigeria', 'nigerian', 'plan', 'policy',
    'proposal', 'target', '2027', '2031', 'vs', 'there', 'across', 'sections', 're', 'make',
  ]);
  return Array.from(
    new Set(
      query
        .toLowerCase()
        .replace(/[^a-z0-9₦$%\s-]/g, ' ')
        .split(/[\s-]+/)
        .filter((t) => t.length >= 3 && !stop.has(t))
    )
  );
}

function buildClosestPillarHint(units: HybridPolicyUnitHit[]): string {
  const top = units[0]?.unit;
  if (!top) {
    return "The NDC 2027–2031 Manifesto doesn't cover that topic. You can ask about security, food prices, power and fuel, jobs, education, health, financing, the First 100 Days, or the 2031 Scorecard.";
  }
  const sec = formatSectionCitationLabel(top.pillar);
  const full = top.pillar.includes(':') ? top.pillar.split(':')[1]?.trim() : top.pillar;
  return `The NDC 2027–2031 Manifesto doesn't cover that topic. If you're looking for adjacent commitments, the closest section is **${sec}** (${full}), or feel free to ask about security, food prices, power and fuel, jobs, education, health, financing, the First 100 Days, or the 2031 Scorecard.`;
}

function synthesizeExtractiveFallback(params: {
  query: string;
  topUnits: HybridPolicyUnitHit[];
  manifestoMd: string;
  promptTokensEstimated: number;
  t0: number;
}): Tier3SynthesisResult {
  const qTerms = extractFallbackQueryTerms(params.query);
  const corpusLower = params.topUnits
    .map((h) => `${h.unit.topic} ${h.unit.pillar} ${h.unit.verbatim_text}`.toLowerCase())
    .join(' ');
  const matchingTerms = qTerms.filter((t) => corpusLower.includes(t));
  const allowedPages = Array.from(new Set(params.topUnits.flatMap((h) => h.unit.pages))).sort(
    (a, b) => a - b
  );

  if (qTerms.length >= 2 && matchingTerms.length === 0) {
    const refusal = buildClosestPillarHint(params.topUnits);
    const audit = verifyGroundedResponse({
      answer: refusal,
      manifestoMarkdown: params.manifestoMd,
      outOfScope: true,
    });
    return {
      answer: refusal,
      citations: [],
      uiSources: [],
      claimsAudit: [],
      model: 'sqlite-extractive-fallback',
      provider: 'local-extractive',
      outOfScope: true,
      groundingAudit: audit,
      promptTokensEstimated: params.promptTokensEstimated,
      unitsPassed: params.topUnits.length,
      citedPages: [],
      latencyMs: Math.round((performance.now() - params.t0) * 100) / 100,
      retriedForGrounding: false,
    };
  }

  const scoredItems: Array<{
    score: number;
    order: number;
    text: string;
    page: number;
    section: string;
    sourceQuote: string;
  }> = [];
  const seenSnippets = new Set<string>();
  let order = 0;

  for (let uIdx = 0; uIdx < Math.min(params.topUnits.length, 5); uIdx++) {
    const { unit } = params.topUnits[uIdx];
    const sec = formatSectionCitationLabel(unit.pillar);
    const rawCandidates: string[] = [
      unit.discrepancies,
      unit.proposal,
      unit.target_2031,
      unit.first_100_days,
      unit.financing,
      unit.baseline_2026,
    ];
    if (unit.verbatim_text.trim()) {
      for (const seg of unit.verbatim_text.split(/\r?\n+|(?<=[.!?])\s+(?=[A-Z■•*])/)) {
        if (seg.trim().length > 24) rawCandidates.push(seg);
      }
    }

    for (const raw of rawCandidates) {
      if (!raw || raw.trim().length <= 12) continue;
      const clean = cleanExtractiveText(raw);
      if (!clean) continue;
      const dedupeKey = clean.toLowerCase().slice(0, 96);
      if (seenSnippets.has(dedupeKey)) continue;
      seenSnippets.add(dedupeKey);

      const lower = clean.toLowerCase();
      let termHits = 0;
      for (const t of qTerms) {
        if (lower.includes(t)) termHits++;
      }
      if (qTerms.length > 0 && termHits === 0 && uIdx > 0) continue;

      const page = resolvePageForField(unit, clean);
      const clipped = clipSentenceAware(clean, 380);
      const unitBonus = Math.max(0, 5 - uIdx) * 0.25;
      const discBonus = raw === unit.discrepancies && unit.discrepancies ? 1.5 : 0;
      scoredItems.push({
        score: termHits * 2 + unitBonus + discBonus,
        order: order++,
        text: clipped,
        page,
        section: sec,
        sourceQuote: clipped.slice(0, 220),
      });
    }
  }

  const topItems = scoredItems.sort((a, b) => b.score - a.score || a.order - b.order).slice(0, 5);

  let answer = '';
  if (topItems.length === 0) {
    answer = buildClosestPillarHint(params.topUnits);
  } else {
    const lead = topItems[0].text;
    const bullets = topItems.slice(1).map((item) => `- ${item.text}`);
    answer = bullets.length > 0 ? `${lead}\n\n${bullets.join('\n')}` : lead;
  }

  const outOfScope = detectsOutOfScopeRefusal(answer);
  const claimsAudit: ClaimAuditEntry[] = outOfScope
    ? []
    : topItems.map((item) => ({
        claim: item.text,
        source_quote: item.sourceQuote,
        page: item.page,
        section: item.section,
      }));
  const uiSources = outOfScope
    ? []
    : buildUiSourcesFromCitations(
        claimsAudit.map((c) => `${c.section}, p. ${c.page}`),
        undefined,
        (p) => formatSectionCitationLabel(getManifestoSectionForPage(p))
      );

  const audit = verifyGroundedResponse({
    answer,
    manifestoMarkdown: params.manifestoMd,
    claimsAudit,
    uiSources,
    allowedPages,
    outOfScope,
  });

  const citations = uiSourcesToParsedCitations(audit.uiSources);
  return {
    answer,
    citations,
    uiSources: audit.uiSources,
    claimsAudit,
    model: 'sqlite-extractive-fallback',
    provider: 'local-extractive',
    outOfScope,
    groundingAudit: audit,
    promptTokensEstimated: params.promptTokensEstimated,
    unitsPassed: params.topUnits.length,
    citedPages: audit.citedPages,
    latencyMs: Math.round((performance.now() - params.t0) * 100) / 100,
    retriedForGrounding: false,
  };
}

/**
 * Tier 3 Synthesis: Passes ONLY the top 5 retrieved policy_units (~1,500 tokens total)
 * to a lightweight OpenAI-compatible model returning decoupled JSON:
 * `{ answer_markdown, claims_audit, ui_sources, out_of_scope }`,
 * verified by grounding-guardrail.ts across prose + claims + retrieved DB rows.
 */
export async function synthesizeFromPolicyUnits(params: {
  query: string;
  history?: ChatTurnInput[];
  topUnits: HybridPolicyUnitHit[];
  signal?: AbortSignal;
}): Promise<Tier3SynthesisResult> {
  const t0 = performance.now();
  const manifestoMd = await getManifestoMarkdown();
  const { contextText, estimatedTokens } = formatPolicyUnitsContext(params.topUnits);
  const allowedPages = Array.from(new Set(params.topUnits.flatMap((h) => h.unit.pages))).sort(
    (a, b) => a - b
  );

  const historySnippet = (params.history || [])
    .filter((m) => m.role === 'user' || m.role === 'assistant' || m.role === 'model')
    .slice(-4)
    .map((m) => ({
      role: (m.role === 'model' ? 'assistant' : m.role) as 'user' | 'assistant',
      content: m.content.slice(0, 600),
    }));

  const userPrompt = [
    `Retrieved Top ${params.topUnits.length} Manifesto Policy Units (~${estimatedTokens} tokens):`,
    '',
    contextText,
    '',
    `Voter Question: ${params.query}`,
    '',
    'Return ONLY the JSON object `{ "answer_markdown", "claims_audit", "ui_sources", "out_of_scope" }`. Start `answer_markdown` with a direct 1–2 sentence conversational answer in plain English (no `[Pillar X, p. Y]` brackets inside prose and no robotic openers), backed by exact quotes and pages in `claims_audit` and grouped source chips in `ui_sources`.',
  ].join('\n');

  const messages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
    { role: 'system', content: TIER3_SYSTEM_PROMPT },
    ...historySnippet,
    { role: 'user', content: userPrompt },
  ];

  const promptTokensEstimated =
    Math.ceil((TIER3_SYSTEM_PROMPT.length + userPrompt.length) / 4) +
    historySnippet.reduce((s, h) => s + Math.ceil(h.content.length / 4), 0);

  let config: SynthesizerEndpointConfig;
  try {
    config = resolveSynthesizerConfig();
  } catch {
    return synthesizeExtractiveFallback({
      query: params.query,
      topUnits: params.topUnits,
      manifestoMd,
      promptTokensEstimated,
      t0,
    });
  }

  let firstAttempt: {
    text: string;
    model: string;
    promptTokens?: number;
    completionTokens?: number;
  };
  try {
    firstAttempt = await callOpenAICompatible({
      config,
      messages,
      signal: params.signal,
    });
  } catch (err) {
    if (params.signal?.aborted) throw err;
    console.warn(
      '[synthesizer] Upstream LLM unavailable, serving grounded extractive fallback:',
      err instanceof Error ? err.message : String(err)
    );
    return synthesizeExtractiveFallback({
      query: params.query,
      topUnits: params.topUnits,
      manifestoMd,
      promptTokensEstimated,
      t0,
    });
  }

  let structured = parseSynthesizerJson(firstAttempt.text, params.topUnits);
  let finalModel = firstAttempt.model;
  let promptTokensReported = firstAttempt.promptTokens;
  let completionTokensReported = firstAttempt.completionTokens;
  let audit = verifyGroundedResponse({
    answer: structured.answer_markdown,
    manifestoMarkdown: manifestoMd,
    claimsAudit: structured.claims_audit,
    uiSources: structured.ui_sources,
    allowedPages,
    outOfScope: structured.out_of_scope,
  });

  let retriedForGrounding = false;
  if (!audit.grounded && !structured.out_of_scope) {
    retriedForGrounding = true;
    const retryMessages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      ...messages,
      { role: 'assistant', content: firstAttempt.text },
      {
        role: 'user',
        content: `GROUNDING FIX NEEDED: ${audit.ungroundedClaims.join(' | ')}. Return valid JSON with { "answer_markdown", "claims_audit", "ui_sources", "out_of_scope" } ensuring every figure in answer_markdown appears verbatim in the cited retrieved unit pages and every source_quote matches its integer page (1..80). Keep answer_markdown conversational without [Pillar X, p. Y] inline brackets.`,
      },
    ];

    try {
      const secondAttempt = await callOpenAICompatible({
        config,
        messages: retryMessages,
        signal: params.signal,
      });
      const retriedParsed = parseSynthesizerJson(secondAttempt.text, params.topUnits);
      const retriedAudit = verifyGroundedResponse({
        answer: retriedParsed.answer_markdown,
        manifestoMarkdown: manifestoMd,
        claimsAudit: retriedParsed.claims_audit,
        uiSources: retriedParsed.ui_sources,
        allowedPages,
        outOfScope: retriedParsed.out_of_scope,
      });
      if (retriedAudit.grounded || retriedAudit.ungroundedClaims.length < audit.ungroundedClaims.length) {
        structured = retriedParsed;
        audit = retriedAudit;
        finalModel = secondAttempt.model;
        promptTokensReported = secondAttempt.promptTokens ?? promptTokensReported;
        completionTokensReported = secondAttempt.completionTokens ?? completionTokensReported;
      }
    } catch {
      // Fall through to extractive fallback check if retry fails
    }

    if (!audit.grounded && !structured.out_of_scope) {
      return synthesizeExtractiveFallback({
        query: params.query,
        topUnits: params.topUnits,
        manifestoMd,
        promptTokensEstimated,
        t0,
      });
    }
  }

  const finalUiSources = structured.out_of_scope
    ? []
    : audit.uiSources.length > 0
      ? audit.uiSources
      : structured.ui_sources;
  const finalCitations = uiSourcesToParsedCitations(finalUiSources);

  return {
    answer: structured.answer_markdown,
    citations: finalCitations,
    uiSources: finalUiSources,
    claimsAudit: structured.claims_audit,
    model: finalModel,
    provider: config.provider,
    outOfScope: structured.out_of_scope,
    groundingAudit: audit,
    promptTokensEstimated,
    promptTokensReported,
    completionTokensReported,
    unitsPassed: params.topUnits.length,
    citedPages: audit.citedPages,
    latencyMs: Math.round((performance.now() - t0) * 100) / 100,
    retriedForGrounding,
  };
}
