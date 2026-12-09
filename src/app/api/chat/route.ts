import { NextRequest } from 'next/server';
import { handleChatPipeline } from '@/lib/chat-service';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 60;

export async function POST(request: NextRequest) {
  let rawBody: unknown;
  let parseError = false;
  try {
    rawBody = await request.json();
  } catch {
    parseError = true;
  }

  const outcome = await handleChatPipeline({
    getHeader: (name) => request.headers.get(name),
    rawBody,
    parseError,
    signal: request.signal,
  });

  if (outcome.kind === 'json') {
    return Response.json(outcome.body, {
      status: outcome.status,
      headers: outcome.headers,
    });
  }

  if (outcome.kind === 'sse-buffer') {
    return new Response(outcome.ssePayload, {
      status: outcome.status,
      headers: outcome.headers,
    });
  }

  const encoder = new TextEncoder();
  let closed = false;

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      await outcome.runStream(
        (chunk) => {
          if (!closed) {
            controller.enqueue(encoder.encode(chunk));
          }
        },
        () => {
          if (!closed) {
            closed = true;
            controller.close();
          }
        },
        () => closed
      );
    },
    cancel() {
      closed = true;
      outcome.cancel();
    },
  });

  return new Response(stream, {
    status: outcome.status,
    headers: outcome.headers,
  });
}
