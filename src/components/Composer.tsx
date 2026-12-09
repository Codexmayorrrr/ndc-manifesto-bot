'use client';

import React, { useEffect } from 'react';
import { ArrowUp, Square } from 'lucide-react';

interface ComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  isStreaming: boolean;
  textareaRef: React.RefObject<HTMLTextAreaElement | null>;
  autoFocus?: boolean;
  hero?: boolean;
}

export function Composer({
  value,
  onChange,
  onSubmit,
  onStop,
  isStreaming,
  textareaRef,
  autoFocus = false,
  hero = false,
}: ComposerProps) {
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value, textareaRef]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming && value.trim()) {
        onSubmit();
      }
    }
  };

  const hasText = Boolean(value.trim());

  const handleSubmitTrigger = () => {
    if (isStreaming) return;
    if (!hasText) {
      textareaRef.current?.focus();
      return;
    }
    onSubmit();
  };

  const handleContainerClick = (e: React.MouseEvent<HTMLFormElement>) => {
    const target = e.target as HTMLElement | null;
    if (target && (target.closest('button') || target === textareaRef.current)) {
      return;
    }
    textareaRef.current?.focus();
  };

  return (
    <form
      onClick={handleContainerClick}
      onSubmit={(e) => {
        e.preventDefault();
        handleSubmitTrigger();
      }}
      /* Concentric border radius: 24px outer = 12px inner button radius + 12px padding (p-3) */
      className="composer-shell cursor-text rounded-[24px] p-3"
    >
      <label htmlFor="manifesto-query" className="sr-only">
        Ask about the NDC 2027–2031 Manifesto
      </label>
      <textarea
        ref={textareaRef}
        id="manifesto-query"
        name="query"
        rows={hero ? 2 : 1}
        autoFocus={autoFocus}
        enterKeyHint="send"
        autoCapitalize="sentences"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={
          hero
            ? 'Ask about security, food prices, power, or health…'
            : 'Ask a follow-up question…'
        }
        className="max-h-[180px] min-h-11 w-full resize-none bg-transparent px-1.5 py-1.5 text-base leading-relaxed text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none sm:text-[15px]"
      />

      <div className="mt-1 flex items-center justify-end gap-2">
        {isStreaming ? (
          <button
            type="button"
            onClick={onStop}
            aria-label="Stop generating"
            className="press-feedback btn-danger-surface inline-flex h-10 cursor-pointer items-center gap-2 rounded-xl ps-3.5 pe-4 text-xs font-semibold"
          >
            <Square className="h-3 w-3 fill-current" aria-hidden="true" />
            <span>Stop</span>
          </button>
        ) : (
          <button
            type="submit"
            aria-disabled={!hasText || undefined}
            aria-label="Send question"
            onClick={(e) => {
              if (!hasText) {
                e.preventDefault();
                textareaRef.current?.focus();
              }
            }}
            className={`press-feedback btn-accent-surface inline-flex h-10 w-10 items-center justify-center rounded-xl ${
              hasText ? 'cursor-pointer' : 'cursor-default opacity-35'
            }`}
          >
            <ArrowUp className="h-4.5 w-4.5" strokeWidth={2.2} aria-hidden="true" />
          </button>
        )}
      </div>
    </form>
  );
}
