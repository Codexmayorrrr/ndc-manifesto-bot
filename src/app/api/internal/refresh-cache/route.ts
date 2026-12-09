import { NextRequest } from 'next/server';
import { handleRefreshCacheRequest } from '@/lib/chat-service';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function POST(request: NextRequest) {
  let body: unknown;
  try {
    const contentType = request.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      body = await request.json();
    }
  } catch {
    // Ignore empty or non-JSON body
  }

  const result = await handleRefreshCacheRequest({
    getHeader: (name) => request.headers.get(name),
    forceQuery: request.nextUrl.searchParams.get('force') === 'true',
    body,
  });

  return Response.json(result.body, {
    status: result.status,
    headers: result.headers,
  });
}
