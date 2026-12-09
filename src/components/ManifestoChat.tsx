'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  BookOpen,
  Check,
  Copy,
  Moon,
  RotateCcw,
  SquarePen,
  Sun,
} from 'lucide-react';
import {
  buildUiSourcesFromCitations,
  extractCitations,
  normalizeUiSources,
  parseCitationPageNumber,
  uiSourcesToParsedCitations,
  type ParsedCitation,
  type UiSource,
} from '@/lib/citations';
import { Composer } from './Composer';
import { EvidenceDrawer, type ActiveEvidenceState } from './EvidenceDrawer';
import { MarkdownWithCitations, type CitationSelection } from './MarkdownWithCitations';

interface FaqItem {
  id: string;
  question: string;
  section: string;
  category: string;
}

interface TurnTelemetry {
  cache?: 'HIT' | 'MISS' | 'BYPASS';
  region?: string;
  ttftMs?: number;
  totalMs?: number;
  score?: number;
}

interface ChatMessageItem {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  telemetry?: TurnTelemetry;
  citations?: ParsedCitation[];
  uiSources?: UiSource[];
  stopped?: boolean;
  error?: string;
  failedQuery?: string;
}

const DEFAULT_STARTERS: FaqItem[] = [
  {
    id: 'starter-1',
    section: 'Pillar 1',
    category: 'Pillar 1',
    question: 'How will the plan handle security and state policing?',
  },
  {
    id: 'starter-2',
    section: 'Pillar 2',
    category: 'Pillar 2',
    question: 'How will food prices and inflation be brought down?',
  },
  {
    id: 'starter-3',
    section: 'Pillar 5',
    category: 'Pillar 5',
    question: 'What is the target for reliable electricity by 2031?',
  },
  {
    id: 'starter-4',
    section: 'First 100 Days',
    category: 'First 100 Days',
    question: 'What happens in the first 100 days?',
  },
];

function CivicCrestIcon({ className = '' }: { className?: string }) {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      focusable="false"
      className={`shrink-0 ${className}`}
    >
      <rect x="3" y="4" width="18" height="16" rx="3" stroke="currentColor" strokeWidth="1.75" />
      <path d="M8.5 4V20M15.5 4V20" stroke="currentColor" strokeWidth="1.4" opacity="0.45" />
      <path d="M12 8.5V15.5M9.5 11.5H14.5" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
    </svg>
  );
}

function countUniqueCitedPages(citations: ParsedCitation[]): number {
  const pages = new Set<number>();
  for (const cite of citations) {
    const p = parseCitationPageNumber(cite.page || cite.raw);
    if (p !== null) pages.add(p);
  }
  return pages.size || citations.length;
}

export function ManifestoChat() {
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [input, setInput] = useState('');
  const [starters, setStarters] = useState<FaqItem[]>(DEFAULT_STARTERS);
  const [isStreaming, setIsStreaming] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');
  const [errorBanner, setErrorBanner] = useState<{ message: string; retryQuery?: string } | null>(
    null
  );
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [viewportWidth, setViewportWidth] = useState<number>(1280);
  const [evidence, setEvidence] = useState<ActiveEvidenceState | null>(null);
  const [isDark, setIsDark] = useState(false);
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  const abortControllerRef = useRef<AbortController | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const workspaceRef = useRef<HTMLDivElement | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const isOverlayEvidence = viewportWidth < 1120;

  useEffect(() => {
    const syncViewport = () => setViewportWidth(window.innerWidth);
    syncViewport();
    window.addEventListener('resize', syncViewport);
    setIsDark(document.documentElement.classList.contains('dark'));
    return () => {
      window.removeEventListener('resize', syncViewport);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    };
  }, []);

  // Load 4 concise questions across distinct sections from the FAQ bank
  useEffect(() => {
    let active = true;
    fetch('/api/faqs?limit=100')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { faqs?: FaqItem[] } | null) => {
        if (!active || !data?.faqs || data.faqs.length === 0) return;
        const picked: FaqItem[] = [];
        const seen = new Set<string>();
        const targetSections = ['Pillar 1', 'Pillar 2', 'Pillar 5', 'First 100 Days'];
        for (const item of data.faqs) {
          if (
            targetSections.includes(item.section) &&
            !seen.has(item.section) &&
            item.question.length <= 82
          ) {
            seen.add(item.section);
            picked.push(item);
          }
          if (picked.length >= 4) break;
        }
        if (picked.length === 4) {
          setStarters(picked);
        }
      })
      .catch(() => {
        // Keep built-in defaults
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const el = workspaceRef.current;
    if (!el) return;
    el.inert = isOverlayEvidence && Boolean(evidence);
  }, [isOverlayEvidence, evidence]);

  const handleScroll = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowScrollBottom(distanceFromBottom > 160);
  }, []);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = 'smooth') => {
    messagesEndRef.current?.scrollIntoView({ behavior, block: 'end' });
  }, []);

  useEffect(() => {
    if (messages.length > 0) {
      scrollToBottom('smooth');
    }
  }, [messages.length, isStreaming, scrollToBottom]);

  // Switch theme colors immediately while letting the Sun/Moon icon crossfade smoothly
  const toggleTheme = useCallback(() => {
    const root = document.documentElement;
    root.classList.add('theme-switching');
    void document.body.offsetHeight;

    const nextDark = !root.classList.contains('dark');
    root.classList.toggle('dark', nextDark);
    setIsDark(nextDark);
    const barColor = nextDark ? '#141416' : '#ffffff';
    document.querySelectorAll('meta[name="theme-color"]').forEach((meta) => {
      meta.setAttribute('content', barColor);
    });
    try {
      localStorage.setItem('ndc-theme', nextDark ? 'dark' : 'light');
    } catch {
      // Ignore storage error in restricted browsing
    }

    requestAnimationFrame(() => {
      requestAnimationFrame(() => root.classList.remove('theme-switching'));
    });
  }, []);

  const stopGenerating = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsStreaming(false);
    setStatusMessage('Answer stopped.');
    textareaRef.current?.focus();
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && isStreaming) {
        event.preventDefault();
        stopGenerating();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isStreaming, stopGenerating]);

  const openCitationEvidence = useCallback(
    (selection: CitationSelection, turnCitations?: ParsedCitation[]) => {
      const citationsList =
        turnCitations && turnCitations.length > 0
          ? turnCitations
          : [{ raw: selection.raw, section: '', page: `p. ${selection.page}` }];
      setEvidence({
        page: selection.page,
        citations: citationsList,
      });
    },
    []
  );

  const openTurnSources = useCallback((turnCitations: ParsedCitation[]) => {
    if (!turnCitations.length) return;
    const firstPage = parseCitationPageNumber(turnCitations[0].page || turnCitations[0].raw) ?? 1;
    setEvidence({
      page: firstPage,
      citations: turnCitations,
    });
  }, []);

  const openSourcePill = useCallback(
    (source: UiSource, turnCitations?: ParsedCitation[], turnUiSources?: UiSource[]) => {
      const targetPage = source.pages[0] ?? 1;
      const expandedFromUi =
        turnUiSources && turnUiSources.length > 0
          ? uiSourcesToParsedCitations(turnUiSources)
          : uiSourcesToParsedCitations([source]);
      const citationsList =
        expandedFromUi.length > 0
          ? expandedFromUi
          : turnCitations && turnCitations.length > 0
            ? turnCitations
            : [{ raw: `[${source.section}, p. ${targetPage}]`, section: source.section, page: `p. ${targetPage}` }];
      setEvidence({
        page: targetPage,
        citations: citationsList,
      });
    },
    []
  );

  const runChatRequest = useCallback(
    async (historyToSend: ChatMessageItem[], assistantId: string, queryText: string) => {
      setIsStreaming(true);
      setStatusMessage('Checking the manifesto…');

      const controller = new AbortController();
      abortControllerRef.current = controller;

      const updateAssistant = (updater: (msg: ChatMessageItem) => ChatMessageItem) => {
        setMessages((prev) => prev.map((m) => (m.id === assistantId ? updater(m) : m)));
      };

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: historyToSend.map((m) => ({ role: m.role, content: m.content })),
          }),
          signal: controller.signal,
        });

        if (!res.ok) {
          let errText = 'Unable to load an answer. Check your connection and try again.';
          try {
            const errJson = (await res.json()) as { error?: string; retryAfter?: number };
            if (res.status === 429) {
              const secs = Math.max(1, Number(errJson.retryAfter || 60));
              errText = `Too many questions right now. Wait ${secs} ${secs === 1 ? 'second' : 'seconds'} and try again.`;
            } else if (errJson.error) {
              errText = errJson.error;
            }
          } catch {
            // Keep calm fallback
          }
          setErrorBanner({ message: errText, retryQuery: queryText });
          updateAssistant((m) => ({ ...m, error: errText, failedQuery: queryText }));
          setStatusMessage(errText);
          return;
        }

        const headerCache = res.headers.get('X-Cache') as TurnTelemetry['cache'] | null;
        const headerRegion = res.headers.get('X-Region') || undefined;
        const headerTtft = Number(res.headers.get('X-TTFT-Ms') || 0) || undefined;

        updateAssistant((m) => ({
          ...m,
          telemetry: {
            cache: headerCache ?? undefined,
            region: headerRegion,
            ttftMs: headerTtft,
          },
        }));

        const reader = res.body?.getReader();
        if (!reader) {
          throw new Error('Unable to read the answer. Try asking again.');
        }

        const decoder = new TextDecoder('utf-8');
        let buffer = '';
        let accumulatedText = '';

        const processFrame = (frame: string) => {
          const lines = frame.split(/\r?\n/);
          let eventName = 'message';
          const dataLines: string[] = [];
          for (const line of lines) {
            if (line.startsWith('event:')) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith('data:')) {
              dataLines.push(line.slice(5).trim());
            }
          }
          if (dataLines.length === 0) return;

          let payload: Record<string, unknown>;
          try {
            payload = JSON.parse(dataLines.join('\n')) as Record<string, unknown>;
          } catch {
            return;
          }

          if (eventName === 'meta') {
            const metaCitations = Array.isArray(payload.citations)
              ? (payload.citations as ParsedCitation[])
              : [];
            const metaUiSources = Array.isArray(payload.uiSources)
              ? normalizeUiSources(payload.uiSources, metaCitations)
              : undefined;
            updateAssistant((m) => ({
              ...m,
              citations: metaCitations.length > 0 ? metaCitations : m.citations,
              uiSources: metaUiSources && metaUiSources.length > 0 ? metaUiSources : m.uiSources,
              telemetry: {
                cache: (payload.cache as TurnTelemetry['cache']) ?? m.telemetry?.cache,
                region: (payload.region as string) ?? m.telemetry?.region,
                ttftMs:
                  typeof payload.ttftMs === 'number' ? payload.ttftMs : m.telemetry?.ttftMs,
                score: typeof payload.score === 'number' ? payload.score : undefined,
              },
            }));
          } else if (eventName === 'delta') {
            const deltaText = typeof payload.text === 'string' ? payload.text : '';
            if (deltaText) {
              accumulatedText += deltaText;
              updateAssistant((m) => ({ ...m, content: accumulatedText }));
            }
          } else if (eventName === 'done') {
            const rawCitations = Array.isArray(payload.citations)
              ? (payload.citations as ParsedCitation[])
              : extractCitations(accumulatedText);
            const citedPages = Array.isArray(payload.citedPages)
              ? payload.citedPages.map(Number).filter(Number.isInteger)
              : undefined;
            const uiSources = normalizeUiSources(payload.uiSources, rawCitations, citedPages);
            const citations =
              rawCitations.length > 0 ? rawCitations : uiSourcesToParsedCitations(uiSources);
            updateAssistant((m) => ({
              ...m,
              content: accumulatedText,
              citations,
              uiSources,
              telemetry: {
                cache: (payload.cache as TurnTelemetry['cache']) ?? m.telemetry?.cache,
                region: (payload.region as string) ?? m.telemetry?.region,
                ttftMs:
                  typeof payload.ttftMs === 'number' ? payload.ttftMs : m.telemetry?.ttftMs,
                totalMs: typeof payload.totalMs === 'number' ? payload.totalMs : undefined,
                score: m.telemetry?.score,
              },
            }));
            setStatusMessage('Answer complete.');
          } else if (eventName === 'error') {
            const errMsg =
              typeof payload.message === 'string'
                ? payload.message
                : 'Unable to finish the answer. Try asking again.';
            setErrorBanner({ message: errMsg, retryQuery: queryText });
            updateAssistant((m) => ({ ...m, error: errMsg, failedQuery: queryText }));
            setStatusMessage(errMsg);
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split(/\r?\n\r?\n/);
          buffer = frames.pop() ?? '';
          for (const frame of frames) {
            if (frame.trim()) processFrame(frame);
          }
        }

        if (buffer.trim()) {
          processFrame(buffer);
        }
      } catch (err) {
        if (err instanceof Error && err.name === 'AbortError') {
          updateAssistant((m) => ({
            ...m,
            stopped: true,
            citations: extractCitations(m.content),
          }));
          return;
        }

        const msg =
          err instanceof Error && err.message
            ? err.message
            : 'Unable to load an answer. Check your connection and try again.';
        setErrorBanner({ message: msg, retryQuery: queryText });
        updateAssistant((m) => ({ ...m, error: msg, failedQuery: queryText }));
        setStatusMessage(msg);
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        setIsStreaming(false);
      }
    },
    []
  );

  const submitQuery = useCallback(
    async (rawText: string) => {
      const trimmed = rawText.trim();
      if (!trimmed || isStreaming) return;

      setErrorBanner(null);

      const userMsg: ChatMessageItem = {
        id: `u-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        role: 'user',
        content: trimmed,
      };
      const assistantId = `a-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const assistantPlaceholder: ChatMessageItem = {
        id: assistantId,
        role: 'assistant',
        content: '',
      };

      const nextHistory = [...messages.filter((m) => !m.error), userMsg];
      setMessages([...nextHistory, assistantPlaceholder]);
      setInput('');

      await runChatRequest(nextHistory, assistantId, trimmed);
    },
    [isStreaming, messages, runChatRequest]
  );

  const handleRetryFailedTurn = useCallback(
    async (failedAssistantId: string, queryText: string) => {
      if (isStreaming) return;
      setErrorBanner(null);

      const idx = messages.findIndex((m) => m.id === failedAssistantId);
      const historyUpToPrompt =
        idx > 0
          ? messages.slice(0, idx).filter((m) => !m.error)
          : [
              ...messages.filter((m) => !m.error),
              {
                id: `u-${Date.now()}`,
                role: 'user' as const,
                content: queryText,
              },
            ];

      const freshAssistantId = `a-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setMessages([
        ...historyUpToPrompt,
        { id: freshAssistantId, role: 'assistant', content: '' },
      ]);

      await runChatRequest(historyUpToPrompt, freshAssistantId, queryText);
    },
    [isStreaming, messages, runChatRequest]
  );

  const handleNewChat = useCallback(() => {
    if (isStreaming) {
      stopGenerating();
    }
    setMessages([]);
    setEvidence(null);
    setErrorBanner(null);
    setStatusMessage('Started a new chat.');
    textareaRef.current?.focus();
  }, [isStreaming, stopGenerating]);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setStatusMessage('Copied answer.');
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => {
        setCopiedId((curr) => (curr === id ? null : curr));
      }, 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const hasConversation = messages.length > 0;

  const latestCitations = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      const cites = messages[i]?.citations;
      if (cites && cites.length > 0) return cites;
    }
    return [];
  }, [messages]);

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      {/* Main Workspace */}
      <div ref={workspaceRef} className="flex min-w-0 flex-1 flex-col">
        {/* Minimal Top Header */}
        <header className="sticky top-0 z-20 flex h-[calc(3.5rem+env(safe-area-inset-top,0px))] shrink-0 items-center justify-between gap-3 bg-[var(--bg-canvas)]/90 pt-[env(safe-area-inset-top,0px)] ps-[max(1rem,env(safe-area-inset-left,0px))] pe-[max(1rem,env(safe-area-inset-right,0px))] backdrop-blur-md sm:ps-[max(1.5rem,env(safe-area-inset-left,0px))] sm:pe-[max(1.5rem,env(safe-area-inset-right,0px))]">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--accent-solid)] text-[var(--accent-fg)]">
              <CivicCrestIcon className="h-4 w-4" />
            </div>
            <span translate="no" className="truncate font-editorial text-base font-bold tracking-tight">
              NDC Manifesto
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {latestCitations.length > 0 && (
              <button
                type="button"
                onClick={() =>
                  evidence ? setEvidence(null) : openTurnSources(latestCitations)
                }
                aria-expanded={Boolean(evidence)}
                className="press-feedback surface-card surface-card-interactive inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl ps-3.5 pe-3 text-xs font-semibold text-[var(--ink-primary)] tabular-nums"
              >
                <BookOpen
                  className="h-3.5 w-3.5 text-[var(--ink-secondary)]"
                  strokeWidth={2}
                  aria-hidden="true"
                />
                <span>
                  {evidence ? 'Hide sources' : `Show sources (${latestCitations.length})`}
                </span>
              </button>
            )}

            {hasConversation && (
              <button
                type="button"
                onClick={handleNewChat}
                aria-label="New chat"
                className="press-feedback btn-ghost-surface inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-xl ps-3 pe-3.5 text-xs font-medium text-[var(--ink-secondary)]"
              >
                <SquarePen className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
                <span className="hidden sm:inline">New chat</span>
              </button>
            )}

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              className="press-feedback btn-ghost-surface inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-xl text-[var(--ink-secondary)]"
            >
              <span className="relative flex h-4 w-4 items-center justify-center">
                <Sun
                  className={`icon-crossfade absolute h-4 w-4 ${
                    isDark ? 'scale-100 opacity-100 blur-0' : 'scale-90 opacity-0 blur-[2px]'
                  }`}
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
                <Moon
                  className={`icon-crossfade h-4 w-4 ${
                    isDark ? 'scale-90 opacity-0 blur-[2px]' : 'scale-100 opacity-100 blur-0'
                  }`}
                  strokeWidth={1.75}
                  aria-hidden="true"
                />
              </span>
            </button>
          </div>
        </header>

        {/* Polite Screen-Reader Status Region */}
        <div role="status" aria-live="polite" className="sr-only">
          {statusMessage}
        </div>

        {/* Main Scrolling Region */}
        <main
          id="main-content"
          ref={scrollContainerRef}
          onScroll={handleScroll}
          className="relative flex flex-1 flex-col overflow-y-auto overscroll-contain"
        >
          {!hasConversation ? (
            /* Centered Onboarding State (my-auto avoids top clipping when virtual keyboard shrinks height) */
            <div className="my-auto mx-auto flex w-full max-w-[720px] flex-col py-8 ps-[max(1rem,env(safe-area-inset-left,0px))] pe-[max(1rem,env(safe-area-inset-right,0px))] pb-[calc(2rem+env(safe-area-inset-bottom,0px))] sm:ps-[max(1.5rem,env(safe-area-inset-left,0px))] sm:pe-[max(1.5rem,env(safe-area-inset-right,0px))]">
              <div className="mb-7 text-center">
                <h1 className="font-editorial text-2xl font-bold leading-[1.15] tracking-tight text-[var(--ink-primary)] sm:text-[32px] [text-wrap:balance]">
                  Ask about the NDC 2027–2031 Manifesto
                </h1>
                <p className="mx-auto mt-2.5 max-w-[46ch] text-[15px] leading-relaxed text-[var(--ink-secondary)] [text-wrap:pretty]">
                  Answers come directly from the 80-page plan, with page citations you can check.
                </p>
              </div>

              <Composer
                value={input}
                onChange={setInput}
                onSubmit={() => void submitQuery(input)}
                onStop={stopGenerating}
                isStreaming={isStreaming}
                textareaRef={textareaRef}
                autoFocus
                hero
              />

              {/* 4 Starter Prompts */}
              <div className="mt-6 grid gap-3 sm:grid-cols-2">
                {starters.map((faq) => (
                  <button
                    key={faq.id}
                    type="button"
                    onClick={() => void submitQuery(faq.question)}
                    className="press-card starter-card-enter surface-card surface-card-interactive flex min-h-16 cursor-pointer items-center rounded-2xl px-4 py-3.5 text-start"
                  >
                    <span className="text-sm font-medium leading-snug text-[var(--ink-primary)]">
                      {faq.question}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            /* Editorial Conversation Stream */
            <div className="mx-auto w-full max-w-[720px] flex-1 pt-4 pb-10 ps-[max(1rem,env(safe-area-inset-left,0px))] pe-[max(1rem,env(safe-area-inset-right,0px))] sm:ps-[max(1.5rem,env(safe-area-inset-left,0px))] sm:pe-[max(1.5rem,env(safe-area-inset-right,0px))]">
              <div className="space-y-8" aria-label="Conversation">
                {messages.map((msg, idx) => {
                  const isLastAssistant =
                    msg.role === 'assistant' && idx === messages.length - 1;
                  const activeStreamingTurn = isLastAssistant && isStreaming;

                  if (msg.role === 'user') {
                    return (
                      <div key={msg.id} className="flex justify-end">
                        <div className="max-w-[85%] rounded-2xl rounded-ee-md bg-[var(--bg-user-bubble)] px-4 py-3 text-base leading-relaxed text-[var(--ink-primary)] sm:max-w-[75%]">
                          <p className="whitespace-pre-wrap break-words text-start">{msg.content}</p>
                        </div>
                      </div>
                    );
                  }

                  const turnCitations = msg.citations ?? [];
                  const turnUiSources =
                    msg.uiSources && msg.uiSources.length > 0
                      ? msg.uiSources
                      : turnCitations.length > 0
                        ? buildUiSourcesFromCitations(turnCitations)
                        : [];
                  const citedPageCount = countUniqueCitedPages(
                    turnCitations.length > 0 ? turnCitations : uiSourcesToParsedCitations(turnUiSources)
                  );

                  return (
                    <article
                      key={msg.id}
                      aria-label="Answer"
                      className="flex items-start gap-3.5"
                    >
                      <div
                        className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[var(--accent-solid)] text-[var(--accent-fg)]"
                        aria-hidden="true"
                      >
                        <CivicCrestIcon className="h-3.5 w-3.5" />
                      </div>

                      <div className="min-w-0 flex-1 space-y-3">
                        {msg.error && !msg.content ? (
                          <div
                            role="alert"
                            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--danger-border)] bg-[var(--danger-soft)] p-3.5 text-sm text-[var(--danger-text)]"
                          >
                            <div className="flex min-w-0 items-start gap-2.5">
                              <AlertCircle
                                className="mt-0.5 h-4 w-4 shrink-0"
                                strokeWidth={2}
                                aria-hidden="true"
                              />
                              <span>{msg.error}</span>
                            </div>
                            {msg.failedQuery && (
                              <button
                                type="button"
                                onClick={() =>
                                  void handleRetryFailedTurn(msg.id, msg.failedQuery!)
                                }
                                className="press-feedback inline-flex min-h-8 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--danger-border)] bg-[var(--bg-surface)] px-3 py-1 text-xs font-semibold text-[var(--ink-primary)]"
                              >
                                <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
                                <span>Try again</span>
                              </button>
                            )}
                          </div>
                        ) : msg.content ? (
                          <MarkdownWithCitations
                            content={msg.content}
                            onSelectCitation={(sel) => openCitationEvidence(sel, turnCitations)}
                          />
                        ) : (
                          <div className="flex items-center gap-2.5 py-1 text-sm text-[var(--ink-muted)]">
                            <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-[var(--accent-solid)]" />
                            <span>Checking the manifesto…</span>
                          </div>
                        )}

                        {activeStreamingTurn && msg.content && (
                          <div className="flex items-center gap-2 text-xs text-[var(--ink-muted)]">
                            <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--accent-solid)]" />
                            <span>Writing answer…</span>
                          </div>
                        )}

                        {/* Compact Source Pills from ui_sources */}
                        {msg.content && !activeStreamingTurn && turnUiSources.length > 0 && (
                          <div
                            className="flex flex-wrap items-center gap-1.5 pt-1"
                            role="group"
                            aria-label="Verified manifesto sources"
                          >
                            {turnUiSources.map((src) => {
                              const isCurrent =
                                evidence !== null && src.pages.includes(evidence.page);
                              return (
                                <button
                                  key={src.label}
                                  type="button"
                                  onClick={() => openSourcePill(src, turnCitations, turnUiSources)}
                                  aria-label={`Open ${src.label} in source reader`}
                                  aria-pressed={isCurrent}
                                  className={`press-feedback inline-flex min-h-8 cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium tabular-nums transition-colors ${
                                    isCurrent
                                      ? 'border-[var(--accent-solid)] bg-[var(--accent-solid)] text-[var(--accent-fg)]'
                                      : 'border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] text-[var(--ink-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--ink-primary)]'
                                  }`}
                                >
                                  <BookOpen
                                    className="h-3 w-3 shrink-0 opacity-75"
                                    strokeWidth={1.75}
                                    aria-hidden="true"
                                  />
                                  <span>{src.label}</span>
                                </button>
                              );
                            })}
                          </div>
                        )}

                        {/* Quiet Action Footer */}
                        {msg.content && !activeStreamingTurn && (
                          <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                            <div className="flex flex-wrap items-center gap-3">
                              <button
                                type="button"
                                onClick={() => void handleCopy(msg.id, msg.content)}
                                aria-label="Copy answer"
                                className="press-feedback btn-ghost-surface inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-lg ps-2 pe-2.5 text-xs font-medium text-[var(--ink-secondary)]"
                              >
                                <span className="relative flex h-3.5 w-3.5 items-center justify-center">
                                  <Check
                                    className={`icon-crossfade absolute h-3.5 w-3.5 text-[var(--ink-primary)] ${
                                      copiedId === msg.id
                                        ? 'scale-100 opacity-100 blur-0'
                                        : 'scale-90 opacity-0 blur-[2px]'
                                    }`}
                                    strokeWidth={2}
                                    aria-hidden="true"
                                  />
                                  <Copy
                                    className={`icon-crossfade h-3.5 w-3.5 ${
                                      copiedId === msg.id
                                        ? 'scale-90 opacity-0 blur-[2px]'
                                        : 'scale-100 opacity-100 blur-0'
                                    }`}
                                    strokeWidth={1.5}
                                    aria-hidden="true"
                                  />
                                </span>
                                <span>{copiedId === msg.id ? 'Copied' : 'Copy'}</span>
                              </button>

                              {msg.stopped && (
                                <span className="text-xs font-medium text-[var(--ink-muted)]">
                                  Stopped
                                </span>
                              )}
                            </div>

                            {citedPageCount > 0 && (
                              <span className="text-xs text-[var(--ink-muted)] tabular-nums">
                                {citedPageCount} {citedPageCount === 1 ? 'page cited' : 'pages cited'}
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    </article>
                  );
                })}
                <div ref={messagesEndRef} />
              </div>
            </div>
          )}

          {/* Error Banner */}
          {errorBanner && (
            <div className="mx-auto w-full max-w-[720px] pb-3 ps-[max(1rem,env(safe-area-inset-left,0px))] pe-[max(1rem,env(safe-area-inset-right,0px))] sm:ps-[max(1.5rem,env(safe-area-inset-left,0px))] sm:pe-[max(1.5rem,env(safe-area-inset-right,0px))]">
              <div
                role="alert"
                className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--danger-border)] bg-[var(--danger-soft)] px-4 py-2.5 text-sm text-[var(--danger-text)]"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <AlertCircle className="h-4 w-4 shrink-0" strokeWidth={2} aria-hidden="true" />
                  <span>{errorBanner.message}</span>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setErrorBanner(null)}
                    className="press-feedback min-h-8 cursor-pointer rounded-md px-2 text-xs font-semibold underline underline-offset-2"
                  >
                    Dismiss
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Sticky Bottom Composer */}
          {hasConversation && (
            <div className="sticky bottom-0 z-10 mt-auto bg-gradient-to-t from-[var(--bg-canvas)] via-[var(--bg-canvas)]/95 to-transparent pt-6 pb-[calc(12px+env(safe-area-inset-bottom,0px))]">
              <div className="relative mx-auto w-full max-w-[720px] ps-[max(1rem,env(safe-area-inset-left,0px))] pe-[max(1rem,env(safe-area-inset-right,0px))] sm:ps-[max(1.5rem,env(safe-area-inset-left,0px))] sm:pe-[max(1.5rem,env(safe-area-inset-right,0px))]">
                {showScrollBottom && (
                  <button
                    type="button"
                    onClick={() => scrollToBottom('smooth')}
                    aria-label="Scroll to latest answer"
                    className="floating-scroll-btn surface-card surface-card-interactive absolute -top-12 left-1/2 -translate-x-1/2 inline-flex h-9 w-9 cursor-pointer items-center justify-center rounded-full text-[var(--ink-primary)]"
                  >
                    <ArrowDown className="h-4 w-4" strokeWidth={2} aria-hidden="true" />
                  </button>
                )}

                <Composer
                  value={input}
                  onChange={setInput}
                  onSubmit={() => void submitQuery(input)}
                  onStop={stopGenerating}
                  isStreaming={isStreaming}
                  textareaRef={textareaRef}
                />

                <p className="mt-2 text-center text-xs text-[var(--ink-muted)]">
                  Press Enter to send · Shift+Enter for a new line{isStreaming ? ' · Esc to stop' : ''}
                </p>
              </div>
            </div>
          )}
        </main>
      </div>

      {/* Right Manifesto Source Panel */}
      <EvidenceDrawer
        evidence={evidence}
        onChangePage={(page) =>
          setEvidence((curr) => (curr ? { ...curr, page } : { page, citations: [] }))
        }
        onClose={() => setEvidence(null)}
        isOverlayViewport={isOverlayEvidence}
      />
    </div>
  );
}
