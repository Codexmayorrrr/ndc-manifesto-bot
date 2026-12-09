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
      './node_modules/@huggingface/transformers/**/*',
      './node_modules/onnxruntime-node/**/*',
      './node_modules/onnxruntime-common/**/*',
      './data/ndc_manifesto.db',
      './data/manifesto_clean.md',
      './data/top_100_faqs.json',
      './data/verified_qa_supplement.json',
    ],
  },
  outputFileTracingExcludes: {
    '/api/**': [
      './node_modules/onnxruntime-node/bin/napi-v6/darwin/**/*',
      './node_modules/onnxruntime-node/bin/napi-v6/win32/**/*',
      './node_modules/onnxruntime-node/bin/napi-v6/linux/arm64/**/*',
      './node_modules/onnxruntime-node/bin/napi-v3/**/*',
      './data/NDC_Manifesto_2027-2031.pdf',
      './data/.vision_cache/**/*',
      './data/.tmp_pages/**/*',
      './data/.hf_cache/**/*',
    ],
  },
};

export default nextConfig;
