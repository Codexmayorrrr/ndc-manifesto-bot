'use client';

import React, { useEffect, useRef, useState } from 'react';
import { BookOpen, ChevronLeft, ChevronRight, RotateCcw, X } from 'lucide-react';
import { parseCitationPageNumber, type ParsedCitation } from '@/lib/citations';
import { MarkdownWithCitations } from './MarkdownWithCitations';

export interface ActiveEvidenceState {
  page: number;
  citations: ParsedCitation[];
}

interface PageResponse {
  page: number;
  section: string;
  markdown: string;
}

interface EvidenceDrawerProps {
  evidence: ActiveEvidenceState | null;
  onChangePage: (page: number) => void;
  onClose: () => void;
  isOverlayViewport: boolean;
}

export function EvidenceDrawer({
  evidence,
  onChangePage,
  onClose,
  isOverlayViewport,
}: EvidenceDrawerProps) {
  const [data, setData] = useState<PageResponse | null>(null);
  const [showSkeleton, setShowSkeleton] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  const pageCacheRef = useRef<Map<number, PageResponse>>(new Map());
  const closeRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);

  useEffect(() => {
    if (evidence && !wasOpenRef.current) {
      wasOpenRef.current = true;
      previousFocusRef.current =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      if (isOverlayViewport) {
        closeRef.current?.focus();
      }
    } else if (!evidence && wasOpenRef.current) {
      wasOpenRef.current = false;
      previousFocusRef.current?.focus();
      previousFocusRef.current = null;
    }
  }, [evidence, isOverlayViewport]);

  useEffect(() => {
    if (!evidence) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [evidence, onClose]);

  useEffect(() => {
    if (!evidence) return;
    const cached = reloadTick === 0 ? pageCacheRef.current.get(evidence.page) : undefined;
    if (cached) {
      setData(cached);
      setShowSkeleton(false);
      setError(null);
      return;
    }

    const controller = new AbortController();
    setError(null);
    // Avoid flashing loading skeletons when local page requests complete in under 120ms
    const skeletonTimer = setTimeout(() => setShowSkeleton(true), 120);

    fetch(`/api/manifesto?page=${evidence.page}`, { signal: controller.signal })
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(
            `Unable to load page ${evidence.page}. Check your connection and try again.`
          );
        }
        return (await res.json()) as PageResponse;
      })
      .then((payload) => {
        pageCacheRef.current.set(evidence.page, payload);
        clearTimeout(skeletonTimer);
        setData(payload);
        setShowSkeleton(false);
      })
      .catch((err) => {
        clearTimeout(skeletonTimer);
        if (err instanceof Error && err.name === 'AbortError') return;
        setError(
          err instanceof Error
            ? err.message
            : `Unable to load page ${evidence.page}. Check your connection and try again.`
        );
        setShowSkeleton(false);
      });

    return () => {
      clearTimeout(skeletonTimer);
      controller.abort();
    };
  }, [evidence, reloadTick]);

  if (!evidence) return null;

  const panelContent = (
    <div className="flex h-full flex-col border-s border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--ink-primary)] overscroll-contain">
      {/* Header */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-4 pt-[calc(0.75rem+env(safe-area-inset-top,0px))] pb-3 pe-[max(1rem,env(safe-area-inset-right,0px))]">
        <div className="flex min-w-0 items-center gap-2">
          <BookOpen
            className="h-4 w-4 shrink-0 text-[var(--ink-secondary)]"
            strokeWidth={1.75}
            aria-hidden="true"
          />
          <div className="min-w-0">
            <h2 className="truncate text-sm font-semibold text-[var(--ink-primary)] tabular-nums">
              Page {evidence.page}
            </h2>
            {data?.section && (
              <p className="truncate text-xs text-[var(--ink-muted)]">{data.section}</p>
            )}
          </div>
        </div>

        <button
          ref={closeRef}
          type="button"
          onClick={onClose}
          aria-label="Close source panel"
          className="press-feedback btn-ghost-surface inline-flex h-10 w-10 shrink-0 cursor-pointer items-center justify-center rounded-xl text-[var(--ink-secondary)]"
        >
          <X className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>

      {/* Cited pages list */}
      {evidence.citations.length > 0 && (
        <div className="border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-4 py-2.5">
          <p className="mb-1 text-xs font-medium text-[var(--ink-muted)]">Cited pages</p>
          <div className="flex flex-wrap gap-3">
            {evidence.citations.map((cite) => {
              const citePage = parseCitationPageNumber(cite.page || cite.raw);
              const isSelected = citePage === evidence.page;
              return (
                <button
                  key={cite.raw}
                  type="button"
                  disabled={citePage === null}
                  onClick={() => {
                    if (citePage !== null) onChangePage(citePage);
                  }}
                  aria-pressed={isSelected}
                  className={`press-feedback btn-ghost-surface cursor-pointer rounded-md px-1.5 py-0.5 font-[family-name:var(--font-mono)] text-xs tabular-nums ${
                    isSelected
                      ? 'bg-[var(--bg-surface-muted)] font-semibold text-[var(--ink-primary)] underline underline-offset-4'
                      : 'text-[var(--ink-secondary)] underline decoration-dotted underline-offset-4'
                  }`}
                >
                  {cite.raw}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Page Content */}
      <div className="flex-1 overflow-y-auto overscroll-contain px-5 py-4 pe-[max(1.25rem,env(safe-area-inset-right,0px))]">
        {showSkeleton ? (
          <div className="space-y-3 py-4" aria-busy="true">
            <div className="h-4 w-2/3 animate-pulse rounded bg-[var(--bg-surface-muted)]" />
            <div className="h-3.5 w-full animate-pulse rounded bg-[var(--bg-surface-muted)]" />
            <div className="h-3.5 w-11/12 animate-pulse rounded bg-[var(--bg-surface-muted)]" />
            <div className="h-3.5 w-4/5 animate-pulse rounded bg-[var(--bg-surface-muted)]" />
          </div>
        ) : error ? (
          <div
            role="alert"
            className="space-y-3 rounded-xl border border-[var(--danger-border)] bg-[var(--danger-soft)] p-3.5 text-sm text-[var(--danger-text)]"
          >
            <p>{error}</p>
            <button
              type="button"
              onClick={() => setReloadTick((n) => n + 1)}
              className="press-feedback inline-flex min-h-8 cursor-pointer items-center gap-1.5 rounded-lg border border-[var(--danger-border)] bg-[var(--bg-surface)] px-3 py-1 text-xs font-semibold text-[var(--ink-primary)]"
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>Try again</span>
            </button>
          </div>
        ) : data ? (
          <MarkdownWithCitations content={data.markdown} compact />
        ) : null}
      </div>

      {/* Footer Navigation */}
      <div className="flex items-center justify-between border-t border-[var(--border-subtle)] px-4 pt-2.5 pb-[calc(0.625rem+env(safe-area-inset-bottom,0px))] pe-[max(1rem,env(safe-area-inset-right,0px))]">
        <button
          type="button"
          disabled={evidence.page <= 1}
          onClick={() => onChangePage(Math.max(1, evidence.page - 1))}
          className="press-feedback btn-ghost-surface inline-flex min-h-9 cursor-pointer items-center gap-1 rounded-lg ps-2.5 pe-3 text-xs font-medium text-[var(--ink-secondary)] disabled:cursor-default disabled:opacity-40"
        >
          <ChevronLeft className="h-4 w-4 rtl:rotate-180" strokeWidth={1.75} aria-hidden="true" />
          <span>Previous</span>
        </button>

        <span className="font-[family-name:var(--font-mono)] text-xs text-[var(--ink-muted)] tabular-nums">
          Page {evidence.page} of 80
        </span>

        <button
          type="button"
          disabled={evidence.page >= 80}
          onClick={() => onChangePage(Math.min(80, evidence.page + 1))}
          className="press-feedback btn-ghost-surface inline-flex min-h-9 cursor-pointer items-center gap-1 rounded-lg ps-3 pe-2.5 text-xs font-medium text-[var(--ink-secondary)] disabled:cursor-default disabled:opacity-40"
        >
          <span>Next</span>
          <ChevronRight className="h-4 w-4 rtl:rotate-180" strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>
    </div>
  );

  if (isOverlayViewport) {
    return (
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`Source page ${evidence.page}`}
        className="fixed inset-0 z-50 flex justify-end"
      >
        <div
          className="drawer-backdrop fixed inset-0 bg-black/40 backdrop-blur-[1px]"
          onClick={onClose}
          aria-hidden="true"
        />
        <div className="drawer-panel-mobile relative z-10 h-full w-full max-w-[420px]">
          {panelContent}
        </div>
      </div>
    );
  }

  return (
    <aside
      aria-label={`Source page ${evidence.page}`}
      className="drawer-panel-desktop sticky top-0 h-dvh w-[380px] shrink-0 xl:w-[420px]"
    >
      {panelContent}
    </aside>
  );
}
