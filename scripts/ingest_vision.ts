#!/usr/bin/env node
import { execFile } from 'node:child_process';
import dns from 'node:dns';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { GoogleGenAI, ThinkingLevel } from '@google/genai';
import { PDFDocument } from 'pdf-lib';
import { CROSS_SECTION_TOC } from '../src/lib/manifesto-index';

const execFileAsync = promisify(execFile);

dns.setDefaultResultOrder('ipv4first');

const ROOT_DIR = path.resolve(__dirname, '..');
const PDF_PATH = path.join(ROOT_DIR, 'data', 'NDC_Manifesto_2027-2031.pdf');
const OUTPUT_PATH = path.join(ROOT_DIR, 'data', 'manifesto_clean.md');
const CACHE_DIR = path.join(ROOT_DIR, 'data', '.vision_cache');
const TMP_IMG_DIR = path.join(ROOT_DIR, 'data', '.tmp_pages');
const CHUNK_SIZE = 5;
const DEFAULT_CONCURRENCY = 1;

async function loadEnvFiles(): Promise<void> {
  const candidates = [
    path.join(os.homedir(), '.env'),
    path.join(ROOT_DIR, '.env'),
    path.join(ROOT_DIR, '.env.local'),
  ];
  for (const filePath of candidates) {
    try {
      const content = await fs.readFile(filePath, 'utf8');
      for (const rawLine of content.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (!line || line.startsWith('#')) continue;
        const eq = line.indexOf('=');
        if (eq === -1) continue;
        const key = line.slice(0, eq).trim();
        const val = line.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '');
        if (key && !process.env[key]) {
          process.env[key] = val;
        }
      }
    } catch {
      // Optional env file
    }
  }
}

interface ModelCandidate {
  model: string;
  thinkingLevel?: ThinkingLevel;
}

function getModelCandidates(): ModelCandidate[] {
  const explicit = process.env.GEMINI_VISION_MODEL?.trim();
  if (explicit) {
    return [{ model: explicit, thinkingLevel: ThinkingLevel.LOW }];
  }
  return [
    { model: 'gemini-3-flash-preview', thinkingLevel: ThinkingLevel.LOW },
    { model: 'gemini-3.7-flash', thinkingLevel: ThinkingLevel.LOW },
    { model: 'gemini-3.5-flash', thinkingLevel: ThinkingLevel.MINIMAL },
    { model: 'gemini-3.6-flash', thinkingLevel: ThinkingLevel.LOW },
    { model: 'gemini-3.5-flash-lite' },
  ];
}

function buildTranscriptionPrompt(startPage: number, endPage: number): string {
  const pageList = Array.from(
    { length: endPage - startPage + 1 },
    (_, i) => startPage + i
  );
  const expectedHeaders = pageList.map((p) => `## [PAGE ${p}]`).join(', ');

  return [
    `You are transcribing PDF pages ${startPage} through ${endPage} (in 1-based physical PDF page order) of the Nigeria Democratic Congress (NDC) 2027–2031 Manifesto into clean, faithful GitHub-Flavored Markdown.`,
    '',
    'CRITICAL TRANSCRIPTION RULES:',
    `1. Output EVERY page in range ${startPage}..${endPage} sequentially using exact top-level page headers: ${expectedHeaders}. Never skip, combine, or renumber a page.`,
    '2. STRICT COLUMN READING ORDER: Many pages use a two-column layout or sidebar stat callouts. You MUST transcribe the ENTIRE left column from top to bottom BEFORE transcribing the right column from top to bottom. Never merge or splice lines horizontally across columns.',
    '3. TABLES IN STRICT GITHUB-FLAVORED MARKDOWN: Transcribe every table (including two-column or multi-column tables, KPI scorecards, budget allocations, and contingency matrices) as valid GFM Markdown tables (`| Col 1 | Col 2 |` followed by `| --- | --- |`). Do not flatten tables into fragmented bullets.',
    '4. VISUAL CHARTS & CALLOUTS: If a page has a bar chart or stat callout boxes (e.g., Page 5 debt/budget charts and KPI callouts, Page 71 trajectory bar chart), transcribe every visible label, metric, source, and percentage into a clean GFM Markdown table or clear structured section.',
    '5. VERBATIM FIDELITY: Preserve every exact number, currency symbol (₦, $), percentage, year, legal citation, footnote, and bracketed figure such as `[30%]`, `[1%]`, or `[two]` verbatim. Do NOT paraphrase, summarize, omit sentences, or invent anything.',
    '6. DECORATIVE ELEMENTS: Omit decorative background watermarks or repeated stylized corner page-number art (like giant `01 / 12` drop-shadows), while preserving real headings such as `### PILLAR 1: Security and national unity`.',
    `7. Output ONLY the Markdown transcription starting directly with \`## [PAGE ${startPage}]\` and separated cleanly between pages with \`---\`. No preamble or wrapping code fences.`,
  ].join('\n');
}

function normalizePageHeaders(raw: string, startPage: number, endPage: number): Map<number, string> {
  const cleaned = raw
    .replace(/^```(?:markdown|md)?\s*\n/i, '')
    .replace(/\n```\s*$/i, '')
    .trim();

  const headerRegex = /^(?:#{1,3}\s*)?\[(?:PAGE|Page)\s+(\d+)\]\s*$/gm;
  const matches: Array<{ page: number; start: number; headerEnd: number }> = [];
  for (const m of cleaned.matchAll(headerRegex)) {
    const p = Number(m[1]);
    if (p >= startPage && p <= endPage) {
      const idx = m.index ?? 0;
      matches.push({ page: p, start: idx, headerEnd: idx + m[0].length });
    }
  }

  const result = new Map<number, string>();
  for (let i = 0; i < matches.length; i++) {
    const curr = matches[i];
    const next = matches[i + 1];
    const body = cleaned
      .slice(curr.headerEnd, next ? next.start : cleaned.length)
      .replace(/^\s*---\s*$/gm, '')
      .trim();
    result.set(curr.page, body);
  }
  return result;
}

async function tryRenderAllPagesJpeg(totalPages: number): Promise<boolean> {
  try {
    await fs.mkdir(TMP_IMG_DIR, { recursive: true });
    let allPresent = true;
    for (let p = 1; p <= totalPages; p++) {
      try {
        await fs.access(path.join(TMP_IMG_DIR, `page_${String(p).padStart(3, '0')}.jpg`));
      } catch {
        allPresent = false;
        break;
      }
    }
    if (allPresent) return true;

    const pyCode = [
      'import os, sys, pymupdf',
      'pdf_path, out_dir = sys.argv[1], sys.argv[2]',
      'os.makedirs(out_dir, exist_ok=True)',
      'doc = pymupdf.open(pdf_path)',
      'for i, page in enumerate(doc, start=1):',
      '    out = os.path.join(out_dir, f"page_{i:03d}.jpg")',
      '    if not os.path.exists(out):',
      '        page.get_pixmap(dpi=180).save(out, jpg_quality=90)',
      'print(f"rendered {len(doc)} pages")',
    ].join('\n');

    await execFileAsync('python', ['-c', pyCode, PDF_PATH, TMP_IMG_DIR], { timeout: 120000 });
    return true;
  } catch (err) {
    console.warn(
      `[ingest_vision] Python PyMuPDF page renderer unavailable (${err instanceof Error ? err.message : String(err)}); falling back to PDF chunk upload.`
    );
    return false;
  }
}

async function createSubPdf(srcDoc: PDFDocument, zeroBasedIndices: number[]): Promise<Uint8Array> {
  const chunkDoc = await PDFDocument.create();
  const copied = await chunkDoc.copyPages(srcDoc, zeroBasedIndices);
  for (const page of copied) {
    chunkDoc.addPage(page);
  }
  return chunkDoc.save();
}

type ContentPart = { text: string } | { inlineData: { mimeType: string; data: string } };

async function buildChunkParts(
  srcDoc: PDFDocument,
  useRenderedImages: boolean,
  startPage: number,
  endPage: number
): Promise<ContentPart[]> {
  const parts: ContentPart[] = [];
  if (useRenderedImages) {
    for (let p = startPage; p <= endPage; p++) {
      const imgPath = path.join(TMP_IMG_DIR, `page_${String(p).padStart(3, '0')}.jpg`);
      const buf = await fs.readFile(imgPath);
      parts.push({ text: `--- PDF PAGE ${p} ---` });
      parts.push({ inlineData: { mimeType: 'image/jpeg', data: buf.toString('base64') } });
    }
  } else {
    const indices = Array.from({ length: endPage - startPage + 1 }, (_, i) => startPage - 1 + i);
    const chunkBytes = await createSubPdf(srcDoc, indices);
    parts.push({ inlineData: { mimeType: 'application/pdf', data: Buffer.from(chunkBytes).toString('base64') } });
  }
  parts.push({ text: buildTranscriptionPrompt(startPage, endPage) });
  return parts;
}

async function callGeminiWithRetry(
  ai: GoogleGenAI,
  candidates: ModelCandidate[],
  parts: ContentPart[],
  startPage: number,
  endPage: number
): Promise<string> {
  const exhaustedDailyModels = new Set<string>();
  const maxAttempts = 10;

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const activeCandidates = candidates.filter((c) => !exhaustedDailyModels.has(c.model));
    if (activeCandidates.length === 0) {
      throw new Error(`All configured vision models exceeded daily quota on pages ${startPage}-${endPage}`);
    }
    const candidate = activeCandidates[attempt % activeCandidates.length];
    try {
      const stream = await ai.models.generateContentStream({
        model: candidate.model,
        contents: [{ role: 'user', parts }],
        config: {
          temperature: 0.0,
          maxOutputTokens: 16384,
          ...(candidate.thinkingLevel ? { thinkingConfig: { thinkingLevel: candidate.thinkingLevel } } : {}),
          abortSignal: AbortSignal.timeout(120000),
        },
      });
      let text = '';
      for await (const chunk of stream) {
        if (chunk.text) text += chunk.text;
      }
      text = text.trim();
      if (!text) {
        throw new Error(`Empty response for pages ${startPage}-${endPage}`);
      }
      return text;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const isDailyQuota = /GenerateRequestsPerDay|PerDayPerProjectPerModel/i.test(msg);
      if (isDailyQuota) {
        exhaustedDailyModels.add(candidate.model);
        console.warn(
          `[ingest_vision] ${candidate.model} daily quota exhausted; switching to next model candidate.`
        );
        continue;
      }
      const retryable = /429|500|502|503|504|RESOURCE_EXHAUSTED|UNAVAILABLE|fetch failed|ETIMEDOUT|ECONNRESET|ENOTFOUND|aborted/i.test(
        msg
      );
      if (!retryable || attempt === maxAttempts - 1) {
        throw err;
      }
      const retryMatch = msg.match(/(?:retryDelay["']?\s*:\s*["']?|retry\s+in\s+)(\d+(?:\.\d+)?)s/i);
      const parsedDelayMs = retryMatch ? Math.ceil(Number(retryMatch[1]) * 1000) + 1200 : 0;
      const expDelayMs = Math.min(20000, 2000 * Math.pow(2, Math.min(attempt, 3))) + Math.floor(Math.random() * 800);
      const delayMs = Math.max(parsedDelayMs, expDelayMs);
      console.warn(
        `[ingest_vision] pages ${startPage}-${endPage} (${candidate.model}) attempt ${attempt + 1} failed (${msg.replace(/\s+/g, ' ').slice(0, 180)}); retrying in ${delayMs}ms`
      );
      await new Promise((r) => setTimeout(r, delayMs));
    }
  }
  throw new Error(`Exhausted retries for pages ${startPage}-${endPage}`);
}

async function transcribeChunkWithFallback(
  ai: GoogleGenAI,
  candidates: ModelCandidate[],
  srcDoc: PDFDocument,
  useRenderedImages: boolean,
  startPage: number,
  endPage: number
): Promise<Map<number, string>> {
  const cacheFile = path.join(CACHE_DIR, `chunk_${startPage}_${endPage}.json`);
  try {
    const cachedRaw = await fs.readFile(cacheFile, 'utf8');
    const cachedObj = JSON.parse(cachedRaw) as Record<string, string>;
    const cachedMap = new Map<number, string>();
    for (let p = startPage; p <= endPage; p++) {
      const val = cachedObj[String(p)];
      if (typeof val === 'string' && (p === 1 || val.trim().length > 0)) {
        cachedMap.set(p, val);
      }
    }
    if (cachedMap.size === endPage - startPage + 1) {
      return cachedMap;
    }
  } catch {
    // Cache miss
  }

  const parts = await buildChunkParts(srcDoc, useRenderedImages, startPage, endPage);
  const raw = await callGeminiWithRetry(ai, candidates, parts, startPage, endPage);
  const parsed = normalizePageHeaders(raw, startPage, endPage);

  for (let p = startPage; p <= endPage; p++) {
    if (!parsed.has(p) || (p > 1 && !(parsed.get(p) || '').trim())) {
      console.warn(`[ingest_vision] Re-transcribing missing/empty single page ${p}...`);
      const singleParts = await buildChunkParts(srcDoc, useRenderedImages, p, p);
      const singleRaw = await callGeminiWithRetry(ai, candidates, singleParts, p, p);
      const singleParsed = normalizePageHeaders(singleRaw, p, p);
      const body =
        singleParsed.get(p) ??
        singleRaw.replace(/^(?:#{1,3}\s*)?\[(?:PAGE|Page)\s+\d+\]\s*/im, '').trim();
      parsed.set(p, body);
    }
  }

  await fs.mkdir(CACHE_DIR, { recursive: true });
  const serialized: Record<string, string> = {};
  for (const [p, text] of parsed.entries()) {
    serialized[String(p)] = text;
  }
  await fs.writeFile(cacheFile, JSON.stringify(serialized, null, 2), 'utf8');

  return parsed;
}

async function runPool<T>(
  items: T[],
  concurrency: number,
  worker: (item: T) => Promise<void>
): Promise<void> {
  let cursor = 0;
  const runners = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (true) {
      const idx = cursor++;
      if (idx >= items.length) break;
      await worker(items[idx]);
    }
  });
  await Promise.all(runners);
}

function verifyTargetPages(pageMap: Map<number, string>): void {
  const criticalPages = [4, 5, 6, 18, 33, 34, 35, 36, 68, 69, 70, 71, 74];
  for (const p of criticalPages) {
    const content = pageMap.get(p);
    if (!content || content.trim().length < 50) {
      throw new Error(`Critical verification failed: Page ${p} is missing or too short.`);
    }
  }

  const p18 = pageMap.get(18) || '';
  if (!/3,050/.test(p18) || !/20,000/.test(p18)) {
    throw new Error('Verification failed on Page 18: missing Mambilla 3,050 MW or 20,000 hectares.');
  }

  const p25 = pageMap.get(25) || '';
  if (!/35%/.test(p25)) {
    throw new Error('Verification failed on Page 25: missing 35% interest-to-revenue ceiling.');
  }

  const p69 = pageMap.get(69) || '';
  if (!/\[?30%\]?/.test(p69)) {
    throw new Error('Verification failed on Page 69: missing [30%] interest-to-revenue target.');
  }

  const p74 = pageMap.get(74) || '';
  if (!/\|/.test(p74) || !/---/.test(p74)) {
    throw new Error('Verification failed on Page 74: 2031 scorecard table is not in GFM table format.');
  }

  const p6 = pageMap.get(6) || '';
  if (!/\|/.test(p6) || !/---/.test(p6)) {
    throw new Error('Verification failed on Page 6: household table is not in GFM table format.');
  }
}

async function main() {
  await loadEnvFiles();

  const apiKey = process.env.GEMINI_API_KEY?.trim() || process.env.GOOGLE_API_KEY?.trim();
  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is required in environment or .env.local to run multimodal PDF vision ingestion.'
    );
  }

  const candidates = getModelCandidates();
  const pdfBytes = await fs.readFile(PDF_PATH);
  const srcDoc = await PDFDocument.load(pdfBytes);
  const totalPages = srcDoc.getPageCount();
  const concurrency = Math.max(1, Number(process.env.INGEST_CONCURRENCY || DEFAULT_CONCURRENCY));

  const useRenderedImages = await tryRenderAllPagesJpeg(totalPages);

  console.log(
    `[ingest_vision] Loaded ${path.basename(PDF_PATH)} (${totalPages} pages). Splitting into ${CHUNK_SIZE}-page chunks using ${candidates[0].model} (mode=${useRenderedImages ? '180dpi-jpeg' : 'pdf-chunk'}, concurrency=${concurrency})...`
  );

  const chunks: Array<{ startPage: number; endPage: number }> = [];
  for (let start = 1; start <= totalPages; start += CHUNK_SIZE) {
    chunks.push({ startPage: start, endPage: Math.min(totalPages, start + CHUNK_SIZE - 1) });
  }

  const allPages = new Map<number, string>();
  const startTime = Date.now();
  const ai = new GoogleGenAI({ vertexai: false, apiKey, apiVersion: 'v1beta' });

  await runPool(chunks, concurrency, async ({ startPage, endPage }) => {
    const t0 = Date.now();
    const chunkPages = await transcribeChunkWithFallback(
      ai,
      candidates,
      srcDoc,
      useRenderedImages,
      startPage,
      endPage
    );
    for (const [p, text] of chunkPages.entries()) {
      allPages.set(p, text);
    }
    console.log(
      `[ingest_vision] Ready pages ${startPage}-${endPage} (${chunkPages.size} pages) in ${Date.now() - t0}ms`
    );
  });

  if (allPages.size !== totalPages) {
    throw new Error(`Expected ${totalPages} pages, got ${allPages.size}`);
  }

  verifyTargetPages(allPages);

  const sections: string[] = [
    '# Nigeria Democratic Congress (NDC) Manifesto 2027–2031: The Obi–Kwankwaso Plan for Government',
    '',
    CROSS_SECTION_TOC,
    '',
  ];

  for (let p = 1; p <= totalPages; p++) {
    sections.push('---', '', `## [PAGE ${p}]`, '', (allPages.get(p) || '').trim(), '');
  }

  const output = sections.join('\n').replace(/\r\n/g, '\n');
  await fs.writeFile(OUTPUT_PATH, output, 'utf8');

  console.log(
    `[ingest_vision] Done in ${((Date.now() - startTime) / 1000).toFixed(1)}s! Wrote ${totalPages} pages (${output.length} chars) to ${OUTPUT_PATH}`
  );
}

main().catch((err) => {
  console.error('[ingest_vision] FATAL:', err);
  process.exit(1);
});
