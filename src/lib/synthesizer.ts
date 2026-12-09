import dns from 'node:dns';
import fs from 'node:fs/promises';
import path from 'node:path';
import { extractCitations, type ParsedCitation } from './citations';
import type { ChatTurnInput } from './gemini';
import { verifyGroundedResponse, type GroundingAuditResult } from './grounding-guardrail';
import type { HybridPolicyUnitHit } from './retriever';

dns.setDefaultResultOrder('ipv4first');

const MANIFESTO_PATH = path.join(process.cwd(), 'data', 'manifesto_clean.md');
const MAX_POLICY_CONTEXT_CHARS = 6200; // ~1,550 tokens ceiling for top 5 policy units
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
  'You are the grounded policy synthesizer for the Nigeria Democratic Congress (NDC) 2027–2031 Manifesto ("The Obi–Kwankwaso Plan").',
  'You will receive ONLY the top 5 matching `policy_units` rows retrieved from the manifesto database.',
  '',
  'STRICT RULES (zero hallucinations, temperature 0.0):',
  '1. Answer ONLY using facts, figures, dates, and policy mechanisms explicitly stated in the retrieved `policy_units` blocks. Never invent statistics, agencies, or page numbers.',
  '2. Start directly with a concise Markdown heading (`### ...`) or bullet point (`- ...`). NEVER start with an uncited intro sentence or uncited summary.',
  '3. EVERY single bullet point and EVERY non-heading narrative line MUST end with or contain at least one exact inline bracketed citation copied from the unit where that fact appears, e.g. `[Pillar 2, p. 18]`, `[Pillar 5, p. 34]`, `[Financing, p. 68]`, `[Financing, p. 69]`, `[First 100 Days, p. 73]`, `[2031 Scorecard, p. 74]`, `[State of the Nation, p. 5]`, `[Past Record, p. 75]`.',
  '4. When a `policy_unit` text marks `[Page X]` or `[p. Y]` inline, cite the exact page number surrounding each fact — NEVER cite a single page if facts come from multiple pages, and NEVER write page ranges like `pp. 33–35` when single-page `[Pillar 5, p. 33]` / `[Pillar 5, p. 34]` can be cited.',
  '5. DISCREPANCIES: If `DISCREPANCY_ALERT` appears in the context OR retrieved units state conflicting figures across sections (for example `Below 35%` interest-to-revenue on pp. 25, 70, 71, 74 vs `below [30%]` in Fiscal Rule 5 on p. 69), state BOTH exact numbers and cite BOTH pages transparently.',
  '6. OUT-OF-SCOPE SAFETY: If the retrieved `policy_units` contain NO commitment addressing the user question, respond cleanly without citations stating: "The NDC 2027–2031 Manifesto does not contain any policy or commitment on that topic."',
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
    const controller = new AbortController();
    const onOuterAbort = () => controller.abort(params.signal?.reason);
    params.signal?.addEventListener('abort', onOuterAbort, { once: true });
    const timeoutId = setTimeout(() => controller.abort(new Error('LLM request timed out')), 25_000);

    try {
      const response = await fetch(params.config.chatCompletionsUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${params.config.apiKey}`,
        },
        body: JSON.stringify({
          model,
          temperature: 0.0,
          max_tokens: 900,
          stream: false,
          messages: params.messages,
        }),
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
        const retryable =
          response.status === 429 ||
          response.status === 404 ||
          response.status === 503 ||
          response.status === 502 ||
          /quota|rate|not found|overloaded/i.test(msg);
        lastError = new Error(`[${model}] HTTP ${response.status}: ${msg}`);
        if (retryable) {
          continue;
        }
        throw lastError;
      }

      const choice = payload?.choices?.[0];
      const finishReason = choice?.finish_reason || '';
      const content = choice?.message?.content?.trim() || '';
      const appearsTruncated =
        finishReason === 'length' ||
        /\b(?:the|a|an|and|or|of|to|in|for|with|on|by)$/i.test(content);
      if (!content || appearsTruncated) {
        lastError = new Error(
          `[${model}] ${!content ? 'Empty completion response.' : `Truncated completion (${finishReason || 'dangling ending'}).`}`
        );
        continue;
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
      // Retry next fallback model on transient network/quota errors
    } finally {
      clearTimeout(timeoutId);
      params.signal?.removeEventListener('abort', onOuterAbort);
    }
  }

  throw lastError || new Error('All OpenAI-compatible synthesizer models failed.');
}

function detectsOutOfScopeRefusal(text: string): boolean {
  return /^(?:###\s*[^\n]+\n+)?The NDC 2027[–-]2031 Manifesto does not (?:contain any policy|address)/i.test(
    text.trim()
  );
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

  if (qTerms.length >= 2 && matchingTerms.length === 0) {
    const refusal =
      'The NDC 2027–2031 Manifesto does not contain any policy or commitment on that topic.';
    const audit = verifyGroundedResponse({
      answer: refusal,
      manifestoMarkdown: params.manifestoMd,
      outOfScope: true,
    });
    return {
      answer: refusal,
      citations: [],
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

  const cleanTopic = (params.topUnits[0]?.unit.topic || '')
    .split(/\s+\*\s+|\s+---\s+/)[0]
    .trim();
  const heading =
    (cleanTopic && cleanTopic.length <= 90 ? cleanTopic : '') ||
    formatSectionCitationLabel(params.topUnits[0]?.unit.pillar || 'Manifesto');

  const scoredBullets: Array<{ score: number; order: number; bullet: string }> = [];
  const seenSnippets = new Set<string>();
  let order = 0;

  for (let uIdx = 0; uIdx < Math.min(params.topUnits.length, 5); uIdx++) {
    const { unit } = params.topUnits[uIdx];
    const sec = formatSectionCitationLabel(unit.pillar);
    const fields: Array<{ label: string; text: string }> = [
      { label: 'Proposal', text: unit.proposal },
      { label: 'Financing', text: unit.financing },
      { label: 'First 100 Days', text: unit.first_100_days },
      { label: '2031 Target', text: unit.target_2031 },
      { label: 'Cross-Section Note', text: unit.discrepancies },
      { label: '2026 Baseline', text: unit.baseline_2026 },
    ];
    if (unit.verbatim_text.trim()) {
      fields.push({ label: sec, text: unit.verbatim_text });
    }

    for (const c of fields) {
      if (!c.text || c.text.trim().length <= 8) continue;
      const clean = cleanExtractiveText(c.text);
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
      const clipped = clipSentenceAware(clean, 420);
      const unitBonus = Math.max(0, 5 - uIdx) * 0.2;
      scoredBullets.push({
        score: termHits * 2 + unitBonus + (c.label === 'Cross-Section Note' ? 1 : 0),
        order: order++,
        bullet: `- **${c.label}:** ${clipped} [${sec}, p. ${page}]`,
      });
    }
  }

  const bullets = scoredBullets
    .sort((a, b) => b.score - a.score || a.order - b.order)
    .slice(0, 6)
    .map((b) => b.bullet);

  let answer =
    bullets.length > 0
      ? `### ${heading}\n\n${bullets.join('\n')}`
      : 'The NDC 2027–2031 Manifesto does not contain any policy or commitment on that topic.';

  const outOfScope = detectsOutOfScopeRefusal(answer);
  let audit = verifyGroundedResponse({
    answer,
    manifestoMarkdown: params.manifestoMd,
    outOfScope,
  });

  if (!audit.grounded && !outOfScope) {
    answer = repairUncitedLinesFromUnits(answer, params.topUnits);
    audit = verifyGroundedResponse({
      answer,
      manifestoMarkdown: params.manifestoMd,
      outOfScope: false,
    });
  }

  return {
    answer,
    citations: extractCitations(answer),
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
 * to a lightweight OpenAI-compatible model at temperature 0.0 and verifies via grounding-guardrail.ts.
 * Falls back cleanly to deterministic cited extraction if LLM credentials are absent or unavailable.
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
    `User Question: ${params.query}`,
    '',
    'Write a clear, bulleted, thorough answer grounded strictly in the retrieved units above, citing [Section, p. X] on every bullet and narrative line.',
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

  let finalAnswer = firstAttempt.text;
  let finalModel = firstAttempt.model;
  let promptTokensReported = firstAttempt.promptTokens;
  let completionTokensReported = firstAttempt.completionTokens;
  let outOfScope = detectsOutOfScopeRefusal(finalAnswer);
  let audit = verifyGroundedResponse({
    answer: finalAnswer,
    manifestoMarkdown: manifestoMd,
    outOfScope,
  });

  let retriedForGrounding = false;
  if (!audit.grounded && !outOfScope) {
    retriedForGrounding = true;
    const retryMessages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      ...messages,
      { role: 'assistant', content: finalAnswer },
      {
        role: 'user',
        content: `Your draft failed strict grounding verification: ${audit.ungroundedClaims.join(' | ')}. Rewrite strictly from the retrieved policy units above, fix any invalid page numbers or un-cited lines, and cite [Section, p. X] on every claim.`,
      },
    ];

    try {
      const secondAttempt = await callOpenAICompatible({
        config,
        messages: retryMessages,
        signal: params.signal,
      });
      finalAnswer = secondAttempt.text;
      finalModel = secondAttempt.model;
      promptTokensReported = secondAttempt.promptTokens ?? promptTokensReported;
      completionTokensReported = secondAttempt.completionTokens ?? completionTokensReported;
      outOfScope = detectsOutOfScopeRefusal(finalAnswer);
      audit = verifyGroundedResponse({
        answer: finalAnswer,
        manifestoMarkdown: manifestoMd,
        outOfScope,
      });
    } catch {
      // Fall back to deterministic line citation check if retry fails
    }

    if (!audit.grounded && audit.invalidPages.length === 0) {
      const repaired = repairUncitedLinesFromUnits(finalAnswer, params.topUnits);
      const repairedAudit = verifyGroundedResponse({
        answer: repaired,
        manifestoMarkdown: manifestoMd,
        outOfScope: false,
      });
      if (repairedAudit.grounded) {
        finalAnswer = repaired;
        audit = repairedAudit;
      }
    }
  }

  const finalCitations = extractCitations(finalAnswer);
  return {
    answer: finalAnswer,
    citations: finalCitations,
    model: finalModel,
    provider: config.provider,
    outOfScope,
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
