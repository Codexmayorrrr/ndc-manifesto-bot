import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export const LOCAL_EMBED_MODEL_ID = 'Xenova/bge-small-en-v1.5';
export const LOCAL_EMBED_DIMS = 384;
const MAX_EMBED_CACHE_ENTRIES = 4096;

interface FeatureTensorLike {
  data: Float32Array | number[] | ArrayLike<number>;
  dims?: number[];
}

type FeatureExtractor = (
  texts: string | string[],
  options: { pooling: 'cls' | 'mean' | 'none'; normalize: boolean }
) => Promise<FeatureTensorLike>;

interface TransformersModuleLike {
  env: {
    cacheDir?: string;
    localModelPath?: string;
    useFSCache?: boolean;
    allowLocalModels?: boolean;
    allowRemoteModels?: boolean;
  };
  pipeline: (
    task: 'feature-extraction',
    model: string,
    options?: { dtype?: string; device?: string; local_files_only?: boolean }
  ) => Promise<FeatureExtractor>;
}

let extractorPromise: Promise<FeatureExtractor> | null = null;
let warmedUp = false;
const queryCache = new Map<string, Float32Array>();
const inFlightSingle = new Map<string, Promise<Float32Array>>();
const inFlightTwo = new Map<string, Promise<[Float32Array, Float32Array]>>();
let onnxRunQueue: Promise<void> = Promise.resolve();

function serializeOnnxCall<T>(task: () => Promise<T>): Promise<T> {
  const run = onnxRunQueue.then(task, task);
  onnxRunQueue = run.then(
    () => undefined,
    () => undefined
  );
  return run;
}

let lastEmbedderError: string | null = null;
let lastEmbedderFailedAt = 0;
const EMBEDDER_RETRY_COOLDOWN_MS = 120_000;

async function loadTransformersModule(): Promise<TransformersModuleLike> {
  const mod = (await import('@huggingface/transformers')) as unknown as Partial<TransformersModuleLike> & {
    default?: Partial<TransformersModuleLike>;
  };
  const resolved = typeof mod?.pipeline === 'function' ? mod : mod?.default;
  if (!resolved || typeof resolved.pipeline !== 'function') {
    throw new Error('@huggingface/transformers loaded without pipeline export.');
  }
  return resolved as TransformersModuleLike;
}

export function getLastEmbedderError(): string | null {
  return lastEmbedderError;
}

function normalizeCacheKey(text: string): string {
  return text.trim().replace(/\s+/g, ' ');
}

function l2Normalize(vec: Float32Array): Float32Array {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  if (normSq <= 0) return vec;
  const invNorm = 1 / Math.sqrt(normSq);
  // Skip copy when already unit-normalized within float32 tolerance
  if (Math.abs(invNorm - 1) < 1e-4) return vec;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] * invNorm;
  }
  return out;
}

function resolveCacheConfig(): { cacheDir: string; localFilesOnly: boolean } {
  const configured = process.env.HF_HUB_CACHE?.trim() || process.env.TRANSFORMERS_CACHE?.trim();
  const forceOffline =
    process.env.HF_OFFLINE === '1' || process.env.TRANSFORMERS_OFFLINE === '1';

  if (configured) {
    return { cacheDir: configured, localFilesOnly: forceOffline };
  }

  const repoCacheDir = path.join(/* turbopackIgnore: true */ process.cwd(), 'data', '.hf_cache');
  const modelSubdir = path.join(repoCacheDir, 'Xenova', 'bge-small-en-v1.5');
  if (fs.existsSync(modelSubdir)) {
    return { cacheDir: repoCacheDir, localFilesOnly: forceOffline };
  }

  // On read-only serverless deployments (e.g. Vercel /var/task), use /tmp for writable cache
  if (process.env.VERCEL || process.env.AWS_LAMBDA_FUNCTION_NAME) {
    return {
      cacheDir: path.join(os.tmpdir(), 'ndc_hf_cache'),
      localFilesOnly: forceOffline,
    };
  }

  return { cacheDir: repoCacheDir, localFilesOnly: forceOffline };
}

function rememberCachedEmbedding(key: string, vec: Float32Array): void {
  if (queryCache.has(key)) {
    queryCache.delete(key);
  }
  queryCache.set(key, vec);
  if (queryCache.size > MAX_EMBED_CACHE_ENTRIES) {
    const oldest = queryCache.keys().next().value;
    if (oldest !== undefined) {
      queryCache.delete(oldest);
    }
  }
}

async function getExtractor(): Promise<FeatureExtractor> {
  if (extractorPromise) return extractorPromise;

  extractorPromise = (async () => {
    if (lastEmbedderError && Date.now() - lastEmbedderFailedAt < EMBEDDER_RETRY_COOLDOWN_MS) {
      throw new Error(lastEmbedderError);
    }

    let transformers: TransformersModuleLike;
    try {
      transformers = await loadTransformersModule();
    } catch (err) {
      lastEmbedderError = err instanceof Error ? err.message : String(err);
      throw err;
    }
    const { cacheDir, localFilesOnly } = resolveCacheConfig();
    try {
      fs.mkdirSync(cacheDir, { recursive: true });
    } catch {
      // Read-only bundled cache directory is valid when model files already exist
    }

    transformers.env.cacheDir = cacheDir;
    transformers.env.localModelPath = cacheDir;
    transformers.env.useFSCache = true;
    transformers.env.allowLocalModels = true;
    if (localFilesOnly) {
      transformers.env.allowRemoteModels = false;
    }

    const isServerless = Boolean(process.env.VERCEL || process.env.AWS_LAMBDA_FUNCTION_NAME);
    const pipelinePromise = transformers.pipeline('feature-extraction', LOCAL_EMBED_MODEL_ID, {
      dtype: 'q8',
      device: 'cpu',
      local_files_only: localFilesOnly,
    });

    let extractor: FeatureExtractor;
    if (isServerless && !localFilesOnly) {
      let timer: ReturnType<typeof setTimeout> | null = null;
      try {
        extractor = await Promise.race([
          pipelinePromise,
          new Promise<never>((_, reject) => {
            timer = setTimeout(
              () => reject(new Error('Local BGE model cold load timed out after 10000ms.')),
              10_000
            );
          }),
        ]);
      } finally {
        if (timer) clearTimeout(timer);
      }
    } else {
      extractor = await pipelinePromise;
    }

    lastEmbedderError = null;
    lastEmbedderFailedAt = 0;
    return extractor;
  })().catch((err) => {
    lastEmbedderError = err instanceof Error ? err.message : String(err);
    lastEmbedderFailedAt = Date.now();
    extractorPromise = null;
    throw err;
  });

  return extractorPromise;
}

function extractBatchVectors(tensor: FeatureTensorLike, count: number): Float32Array[] {
  const raw = tensor.data;
  const dims = tensor.dims;
  const hiddenSize = dims && dims.length >= 2 ? dims[dims.length - 1] : LOCAL_EMBED_DIMS;
  const source = raw instanceof Float32Array ? raw : Float32Array.from(raw);

  const vectors: Float32Array[] = [];
  for (let i = 0; i < count; i++) {
    const start = i * hiddenSize;
    const end = Math.min(start + hiddenSize, source.length);
    const slice = source.slice(start, end);
    vectors.push(l2Normalize(slice));
  }
  return vectors;
}

/**
 * Generates an L2-normalized 384-dim embedding using local Xenova/bge-small-en-v1.5 (q8).
 * Includes an in-memory LRU cache (4096 entries) and single-flight deduplication.
 */
export async function embedText(text: string): Promise<Float32Array> {
  const key = normalizeCacheKey(text);
  if (!key) {
    return new Float32Array(LOCAL_EMBED_DIMS);
  }

  const cached = queryCache.get(key);
  if (cached) {
    // Refresh recency in Map-backed LRU
    queryCache.delete(key);
    queryCache.set(key, cached);
    return cached;
  }

  const pending = inFlightSingle.get(key);
  if (pending) {
    return pending;
  }

  const job = (async () => {
    const extractor = await getExtractor();
    const tensor = await serializeOnnxCall(() =>
      extractor(key, { pooling: 'cls', normalize: true })
    );
    const [vec] = extractBatchVectors(tensor, 1);
    warmedUp = true;
    rememberCachedEmbedding(key, vec);
    return vec;
  })().finally(() => {
    inFlightSingle.delete(key);
  });

  inFlightSingle.set(key, job);
  return job;
}

/**
 * Embeds two related query variants in a single ONNX batch forward pass when uncached.
 */
export async function embedTwoTexts(a: string, b: string): Promise<[Float32Array, Float32Array]> {
  const keyA = normalizeCacheKey(a);
  const keyB = normalizeCacheKey(b);
  if (!keyB || keyA === keyB) {
    const vec = await embedText(keyA);
    return [vec, vec];
  }

  const cachedA = queryCache.get(keyA);
  const cachedB = queryCache.get(keyB);
  if (cachedA && cachedB) {
    return [cachedA, cachedB];
  }
  if (cachedA && !cachedB) {
    return [cachedA, await embedText(keyB)];
  }
  if (!cachedA && cachedB) {
    return [await embedText(keyA), cachedB];
  }

  const pairKey = `${keyA}\u0000${keyB}`;
  const pending = inFlightTwo.get(pairKey);
  if (pending) {
    return pending;
  }

  const job = (async (): Promise<[Float32Array, Float32Array]> => {
    const extractor = await getExtractor();
    const tensor = await serializeOnnxCall(() =>
      extractor([keyA, keyB], { pooling: 'cls', normalize: true })
    );
    const [vecA, vecB] = extractBatchVectors(tensor, 2);
    warmedUp = true;
    rememberCachedEmbedding(keyA, vecA);
    rememberCachedEmbedding(keyB, vecB);
    return [vecA, vecB];
  })().finally(() => {
    inFlightTwo.delete(pairKey);
  });

  inFlightTwo.set(pairKey, job);
  return job;
}

/**
 * Generates normalized 384-dim embeddings in batches for database seeding, calibration, and multi-clause retrieval.
 */
export async function embedTextsBatch(texts: string[], batchSize = 32): Promise<Float32Array[]> {
  if (texts.length === 0) return [];
  const results: Float32Array[] = new Array(texts.length);
  const missingIndices: number[] = [];
  const missingTexts: string[] = [];

  for (let i = 0; i < texts.length; i++) {
    const norm = normalizeCacheKey(texts[i]) || ' ';
    const cached = queryCache.get(norm);
    if (cached) {
      results[i] = cached;
    } else {
      missingIndices.push(i);
      missingTexts.push(norm);
    }
  }

  if (missingTexts.length === 0) {
    return results;
  }

  const extractor = await getExtractor();
  for (let offset = 0; offset < missingTexts.length; offset += batchSize) {
    const sliceTexts = missingTexts.slice(offset, offset + batchSize);
    const tensor = await serializeOnnxCall(() =>
      extractor(sliceTexts, { pooling: 'cls', normalize: true })
    );
    const vecs = extractBatchVectors(tensor, sliceTexts.length);
    for (let i = 0; i < vecs.length; i++) {
      const targetIdx = missingIndices[offset + i];
      results[targetIdx] = vecs[i];
      rememberCachedEmbedding(sliceTexts[i], vecs[i]);
    }
  }

  warmedUp = true;
  return results;
}

/**
 * Pre-loads the local ONNX bge-small-en-v1.5 pipeline and runs one throwaway vector inference.
 */
export async function warmLocalEmbedder(): Promise<{
  model: string;
  dims: number;
  warmupMs: number;
  error?: string;
}> {
  const t0 = performance.now();
  try {
    const vec = await embedText('Nigeria Democratic Congress 2027-2031 Manifesto');
    const warmupMs = Math.round((performance.now() - t0) * 100) / 100;
    warmedUp = vec.length === LOCAL_EMBED_DIMS;
    lastEmbedderError = null;
    return {
      model: LOCAL_EMBED_MODEL_ID,
      dims: vec.length,
      warmupMs,
    };
  } catch (err) {
    warmedUp = false;
    lastEmbedderError = err instanceof Error ? err.message : String(err);
    const warmupMs = Math.round((performance.now() - t0) * 100) / 100;
    return {
      model: LOCAL_EMBED_MODEL_ID,
      dims: 0,
      warmupMs,
      error: lastEmbedderError,
    };
  }
}

export function isEmbedderWarmed(): boolean {
  return warmedUp;
}

export function getEmbedCacheSize(): number {
  return queryCache.size;
}
