import { handleHealthRequest } from '@/lib/chat-service';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET() {
  const result = await handleHealthRequest();
  return Response.json(result.body, {
    status: result.status,
    headers: result.headers,
  });
}
