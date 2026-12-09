#!/usr/bin/env node
/**
 * Unified eval runner executing accuracy, decoupled schema grounding,
 * conversational voice / zero-schema-leak verification, and Pidgin/dialect coverage.
 */
import path from 'node:path';

async function main() {
  if (!process.env.EVAL_OUTPUT_JSON) {
    process.env.EVAL_OUTPUT_JSON = path.resolve(__dirname, 'latest_eval_results.json');
  }
  await import('./accuracy_test');
}

main().catch((err) => {
  console.error('[eval/run_evals] FATAL:', err);
  process.exit(1);
});
