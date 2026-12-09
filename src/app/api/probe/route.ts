import { getInMemorySqliteIndex, isPostgresMode } from '@/lib/db';
import { getLastEmbedderError, isEmbedderWarmed, warmLocalEmbedder } from '@/lib/embedder';
import { retrieveManifestoHybrid } from '@/lib/retriever';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET() {
  const t0 = performance.now();
  let dbReady = false;
  let policyUnits = 0;
  let verifiedQa = 0;
  let dbError: string | null = null;

  if (!isPostgresMode()) {
    try {
      const idx = getInMemorySqliteIndex();
      dbReady = true;
      policyUnits = idx.policyUnits.length;
      verifiedQa = idx.verifiedQa.length;
    } catch (err) {
      dbError = err instanceof Error ? err.message : String(err);
    }
  } else {
    dbReady = true;
  }

  const warmStats = await warmLocalEmbedder();
  let retrievalSample: Record<string, unknown> | null = null;
  let retrievalError: string | null = null;

  try {
    const res = await retrieveManifestoHybrid(
      'How will the NDC make state policing work without governors abusing it?',
      { skipUnitsOnTier1: true }
    );
    retrievalSample = {
      backend: res.backend,
      retrievalMode: res.retrievalMode ?? 'hybrid-vector-bm25',
      tier1QaHit: res.tier1QaHit?.qa.id ?? null,
      bestQaSimilarity: Math.round(res.bestQaSimilarity * 10000) / 10000,
      timingsMs: res.timingsMs,
    };
  } catch (err) {
    retrievalError = err instanceof Error ? err.message : String(err);
  }

  const hasLlmCredentials = Boolean(
    process.env.LLM_BASE_URL?.trim() ||
      process.env.OPENAI_BASE_URL?.trim() ||
      process.env.OPENAI_API_KEY?.trim() ||
      process.env.GEMINI_API_KEY?.trim() ||
      process.env.GOOGLE_API_KEY?.trim()
  );

  return Response.json(
    {
      ok: dbReady && !retrievalError,
      dbReady,
      dbError,
      policyUnits,
      verifiedQa,
      embedderWarmed: isEmbedderWarmed(),
      embedderError: getLastEmbedderError(),
      warmStats,
      hasLlmCredentials,
      retrievalSample,
      retrievalError,
      probeMs: Math.round((performance.now() - t0) * 100) / 100,
    },
    { status: 200, headers: { 'Cache-Control': 'no-store' } }
  );
}
