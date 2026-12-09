import { NextRequest } from 'next/server';
import { handleManifestoPageRequest } from '@/lib/chat-service';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET(request: NextRequest) {
  const result = await handleManifestoPageRequest(request.nextUrl.searchParams);
  return Response.json(result.body, {
    status: result.status,
    headers: result.headers,
  });
}
