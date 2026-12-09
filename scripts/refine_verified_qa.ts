#!/usr/bin/env node
import dns from 'node:dns';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {
  buildUiSourcesFromCitations,
  CITATION_REGEX,
  stripInlineBracketCitations,
} from '../src/lib/citations';
import { verifyGroundedResponse } from '../src/lib/grounding-guardrail';
import { getManifestoSectionForPage } from '../src/lib/manifesto-index';

dns.setDefaultResultOrder('ipv4first');

interface FaqEntry {
  id: string;
  category: string;
  pillar: number | string | null;
  question: string;
  answer: string;
  citations: string[];
  pages: number[];
}

interface FaqFile {
  source?: string;
  total?: number;
  generated_at?: string;
  faqs: FaqEntry[];
}

const ROOT_DIR = process.cwd();
const MANIFESTO_PATH = path.join(ROOT_DIR, 'data', 'manifesto_clean.md');
const TOP_100_PATH = path.join(ROOT_DIR, 'data', 'top_100_faqs.json');
const SUPPLEMENT_PATH = path.join(ROOT_DIR, 'data', 'verified_qa_supplement.json');

const ROBOTIC_OPENERS =
  /^(?:according to the (?:manifesto|document|obi[–-]kwankwaso plan|provided text)|based on the (?:manifesto|document|provided)|the manifesto states that|here is what the manifesto)/i;
const SCHEMA_LEAKS =
  /\b(?:2026_baseline|apc_record|ndc_proposal|first_100_days|target_2031|claims_audit|ui_sources|answer_markdown|policy_units|verified_qa)\b/i;

async function loadEnvFiles() {
  for (const candidate of [
    path.join(os.homedir(), '.env'),
    path.join(ROOT_DIR, '.env'),
    path.join(ROOT_DIR, '.env.local'),
  ]) {
    try {
      const content = await fs.readFile(candidate, 'utf8');
      for (const rawLine of content.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line || line.startsWith('#')) continue;
        const eq = line.indexOf('=');
        if (eq === -1) continue;
        const key = line.slice(0, eq).trim();
        const val = line.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '');
        if (key && !process.env[key]) process.env[key] = val;
      }
    } catch {
      // Optional env file
    }
  }
}

function deterministicNaturalRewrite(rawAnswer: string): string {
  let clean = stripInlineBracketCitations(rawAnswer);
  clean = clean
    .replace(/^###\s+[^\n]+\n+/gm, '')
    .replace(/^\s*[*•-]\s*\*\*[^*:\n]+:\*\*\s*/gm, '- ')
    .replace(
      /^\s*(?:[-*•]\s*)?According to Debt Management Office \(DMO\) figures cited in the manifesto,\s*/i,
      'Debt Management Office (DMO) figures cited in the plan show that '
    )
    .replace(
      /^\s*(?:[-*•]\s*)?ActionAid Nigeria figures cited in the manifesto show\s*/i,
      'ActionAid Nigeria figures show '
    )
    .replace(/^\s*(?:[-*•]\s*)?(?:According to|Based on) the (?:manifesto|document|text),?\s*/i, '')
    .replace(/\r?\n{3,}/g, '\n\n')
    .trim();

  // Convert single leading "* ..." bullet (from qa-105..qa-225 one-liners) into plain conversational paragraph
  const lines = clean.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length === 1 && /^[-*•]\s+/.test(lines[0])) {
    clean = lines[0].replace(/^[-*•]\s+/, '').trim();
  } else {
    clean = clean.replace(/^\*\s+/gm, '- ');
  }
  return clean;
}

function extractCriticalNums(text: string): string[] {
  const clean = stripInlineBracketCitations(text);
  const nums = clean.match(/\d[\d,.]*/g) ?? [];
  return Array.from(
    new Set(
      nums
        .map((n) => n.replace(/[,.]+$/, '').replace(/,/g, ''))
        .filter((n) => n.length > 0 && !/^(?:2027|2031)$/.test(n))
    )
  );
}

function preservesCriticalNumbers(originalText: string, candidateText: string): boolean {
  const origNums = extractCriticalNums(originalText);
  const candSet = new Set(extractCriticalNums(candidateText));
  const candLower = candidateText.toLowerCase();
  const words: Record<string, string> = {
    '1': 'one',
    '2': 'two',
    '3': 'three',
    '4': 'four',
    '5': 'five',
    '6': 'six',
    '7': 'seven',
    '8': 'eight',
    '9': 'nine',
    '10': 'ten',
    '11': 'eleven',
    '12': 'twelve',
  };
  for (const n of origNums) {
    if (candSet.has(n)) continue;
    const w = words[n];
    if (w && new RegExp(`\\b${w}\\b`, 'i').test(candLower)) continue;
    return false;
  }
  return true;
}

async function rewriteBatchWithGemini(
  batch: FaqEntry[],
  apiKey: string
): Promise<Map<string, string>> {
  const prompt = [
    'Rewrite each pre-verified Nigerian policy Q&A answer below into clean, conversational plain English while keeping 100% factual and numeric parity.',
    '',
    'RULES:',
    '1. Open directly in 1–2 sentences answering the question cleanly. Use `- ...` bullets only for multi-point lists.',
    '2. REMOVE ALL inline bracket citations such as `[Pillar 1, p. 13]`, `[Financing, p. 69]`, `[State of the Nation, pp. 4–6]`.',
    '3. REMOVE `###` Markdown title headers, `**Label:**` bullet prefixes, and robotic openers ("According to the manifesto", "cited in the manifesto", "Based on the text").',
    '4. KEEP EVERY SINGLE number, currency (₦, $), percentage, year, date, agency name, and discrepancy verbatim (including both 35% and [30%] / 30% where present, or 12 indicators vs 13 Scorecard rows).',
    '5. NEVER invent new facts and NEVER expose schema words like `2026_baseline` or `ndc_proposal`.',
    '',
    'Return ONLY valid JSON: `{ "items": [{ "id": "...", "answer": "..." }] }`.',
    '',
    'INPUT:',
    JSON.stringify(
      batch.map((b) => ({ id: b.id, question: b.question, answer: b.answer })),
      null,
      2
    ),
  ].join('\n');

  const models = ['gemini-flash-lite-latest', 'gemini-2.5-flash'];
  for (const model of models) {
    try {
      const res = await fetch(
        'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
          },
          signal: AbortSignal.timeout(25_000),
          body: JSON.stringify({
            model,
            temperature: 0.0,
            max_tokens: 4096,
            response_format: { type: 'json_object' },
            messages: [
              {
                role: 'system',
                content:
                  'You are a plain-English civic editor. Return ONLY JSON `{ "items": [{ "id": string, "answer": string }] }`.',
              },
              { role: 'user', content: prompt },
            ],
          }),
        }
      );
      if (!res.ok) continue;
      const json = (await res.json()) as {
        choices?: Array<{ message?: { content?: string | null } }>;
      };
      const raw = json.choices?.[0]?.message?.content?.trim() || '';
      if (!raw) continue;
      const parsed = JSON.parse(raw) as { items?: Array<{ id?: string; answer?: string }> };
      const map = new Map<string, string>();
      for (const item of parsed.items ?? []) {
        if (typeof item.id === 'string' && typeof item.answer === 'string' && item.answer.trim()) {
          map.set(item.id, stripInlineBracketCitations(item.answer.trim()));
        }
      }
      if (map.size > 0) return map;
    } catch {
      // try next model
    }
  }
  return new Map();
}

const COMPANION_CITATION_PATCHES: Record<
  string,
  { citations: string[]; pages: number[] }
> = {
  'faq-013': { citations: ['State of the Nation, p. 4', 'Pillar 2, p. 19'], pages: [4, 19] },
  'faq-085': { citations: ['First 100 Days, pp. 72-73'], pages: [72, 73] },
  'qa-173': { citations: ['Pillar 3, p. 23', 'Pillar 4, p. 27', 'Pillar 4, p. 29'], pages: [23, 27, 29] },
  'qa-187': {
    citations: ['Pillar 3, p. 25', 'Financing, pp. 68-71', '2031 Scorecard, p. 74'],
    pages: [25, 68, 69, 70, 71, 74],
  },
};

async function refineList(
  entries: FaqEntry[],
  manifestoMd: string,
  apiKey: string
): Promise<{ refined: FaqEntry[]; llmCount: number; fallbackCount: number }> {
  const patchedEntries = entries.map((entry) => {
    const patch = COMPANION_CITATION_PATCHES[entry.id];
    return patch ? { ...entry, citations: patch.citations, pages: patch.pages } : entry;
  });

  const rewrittenMap = new Map<string, string>();
  const batchSize = 10;
  const batches: FaqEntry[][] = [];
  for (let i = 0; i < patchedEntries.length; i += batchSize) {
    batches.push(patchedEntries.slice(i, i + batchSize));
  }

  let cursor = 0;
  let doneBatches = 0;
  const workers = Array.from({ length: 4 }, async () => {
    while (cursor < batches.length) {
      const idx = cursor++;
      const batch = batches[idx];
      if (apiKey) {
        const out = await rewriteBatchWithGemini(batch, apiKey);
        for (const [k, v] of out) rewrittenMap.set(k, v);
      }
      doneBatches++;
      console.log(`[refine_verified_qa] Batch ${doneBatches}/${batches.length} complete`);
    }
  });
  await Promise.all(workers);

  let llmCount = 0;
  let fallbackCount = 0;
  const refined: FaqEntry[] = [];

  for (const item of patchedEntries) {
    const uiSources = buildUiSourcesFromCitations(
      item.citations,
      item.pages,
      getManifestoSectionForPage
    );

    const llmCand = rewrittenMap.get(item.id);
    let finalAnswer: string | null = null;

    if (
      llmCand &&
      !CITATION_REGEX.test(llmCand) &&
      !ROBOTIC_OPENERS.test(llmCand) &&
      !SCHEMA_LEAKS.test(llmCand) &&
      preservesCriticalNumbers(item.answer, llmCand)
    ) {
      const audit = verifyGroundedResponse({
        answer: llmCand,
        manifestoMarkdown: manifestoMd,
        uiSources,
        allowedPages: item.pages,
        outOfScope: false,
      });
      if (audit.grounded) {
        finalAnswer = llmCand;
        llmCount++;
      }
    }

    if (!finalAnswer) {
      finalAnswer = deterministicNaturalRewrite(item.answer);
      const detAudit = verifyGroundedResponse({
        answer: finalAnswer,
        manifestoMarkdown: manifestoMd,
        uiSources,
        allowedPages: item.pages,
        outOfScope: false,
      });
      if (!detAudit.grounded) {
        throw new Error(
          `Refinement grounding check failed for ${item.id}: ${detAudit.ungroundedClaims.join('; ')}`
        );
      }
      fallbackCount++;
    }

    refined.push({
      ...item,
      answer: finalAnswer,
    });
  }

  return { refined, llmCount, fallbackCount };
}

async function main() {
  await loadEnvFiles();
  const apiKey = process.env.GEMINI_API_KEY?.trim() || process.env.GOOGLE_API_KEY?.trim() || '';
  const manifestoMd = await fs.readFile(MANIFESTO_PATH, 'utf8');
  const topFile = JSON.parse(await fs.readFile(TOP_100_PATH, 'utf8')) as FaqFile;
  const suppFile = JSON.parse(await fs.readFile(SUPPLEMENT_PATH, 'utf8')) as FaqFile;

  console.log(
    `[refine_verified_qa] Refining ${topFile.faqs.length} top FAQs + ${suppFile.faqs.length} supplemental QAs (apiKey=${Boolean(apiKey)})...`
  );

  const topRes = await refineList(topFile.faqs, manifestoMd, apiKey);
  const suppRes = await refineList(suppFile.faqs, manifestoMd, apiKey);

  await fs.writeFile(
    TOP_100_PATH,
    `${JSON.stringify({ ...topFile, faqs: topRes.refined }, null, 2)}\n`,
    'utf8'
  );
  await fs.writeFile(
    SUPPLEMENT_PATH,
    `${JSON.stringify({ ...suppFile, faqs: suppRes.refined }, null, 2)}\n`,
    'utf8'
  );

  console.log(
    `[refine_verified_qa] Done! top_100 (llm=${topRes.llmCount}, det=${topRes.fallbackCount}), supplement (llm=${suppRes.llmCount}, det=${suppRes.fallbackCount}).`
  );
}

main().catch((err) => {
  console.error('[refine_verified_qa] FATAL:', err);
  process.exit(1);
});
