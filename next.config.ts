import type { NextConfig } from 'next';

const nextConfig: NextConfig = {
  ...(process.env.DOCKER_BUILD === '1' ? { output: 'standalone' as const } : {}),
  poweredByHeader: false,
  reactStrictMode: true,
  serverExternalPackages: [
    'better-sqlite3',
    '@huggingface/transformers',
    'onnxruntime-node',
    'pg',
  ],
  outputFileTracingIncludes: {
    '/api/**': [
      './data/ndc_manifesto.db',
      './data/manifesto_clean.md',
      './data/top_100_faqs.json',
      './data/verified_qa_supplement.json',
    ],
    '/api/chat': [
      './node_modules/@huggingface/transformers/**/*',
      './node_modules/@huggingface/tokenizers/**/*',
      './node_modules/@huggingface/jinja/**/*',
      './node_modules/onnxruntime-node/bin/napi-v6/linux/x64/**/*',
      './node_modules/onnxruntime-node/dist/**/*',
      './node_modules/onnxruntime-node/lib/**/*',
      './node_modules/onnxruntime-node/package.json',
      './node_modules/onnxruntime-common/**/*',
    ],
    '/api/probe': [
      './node_modules/@huggingface/transformers/**/*',
      './node_modules/@huggingface/tokenizers/**/*',
      './node_modules/@huggingface/jinja/**/*',
      './node_modules/onnxruntime-node/bin/napi-v6/linux/x64/**/*',
      './node_modules/onnxruntime-node/dist/**/*',
      './node_modules/onnxruntime-node/lib/**/*',
      './node_modules/onnxruntime-node/package.json',
      './node_modules/onnxruntime-common/**/*',
    ],
  },
  outputFileTracingExcludes: {
    '/api/**': [
      './node_modules/onnxruntime-web/**/*',
      './node_modules/sharp/**/*',
      './node_modules/@img/**/*',
      './node_modules/onnxruntime-node/bin/napi-v6/darwin/**/*',
      './node_modules/onnxruntime-node/bin/napi-v6/win32/**/*',
      './node_modules/onnxruntime-node/bin/napi-v6/linux/arm64/**/*',
      './node_modules/onnxruntime-node/bin/napi-v3/**/*',
      './node_modules/better-sqlite3/prebuilds/darwin-*.node',
      './node_modules/better-sqlite3/prebuilds/win32-*.node',
      './node_modules/better-sqlite3/prebuilds/linux-arm64.node',
      './node_modules/better-sqlite3/prebuilds/linuxmusl-arm64.node',
      './data/NDC_Manifesto_2027-2031.pdf',
      './data/.vision_cache/**/*',
      './data/.tmp_pages/**/*',
      './data/.hf_cache/**/*',
    ],
  },
};

export default nextConfig;
