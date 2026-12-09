import http from 'k6/http';
import { check, sleep } from 'k6';
import { SharedArray } from 'k6/data';
import { Trend, Rate } from 'k6/metrics';

const BASE_URL = __ENV.BASE_URL || 'http://127.0.0.1:8080';

const faqs = new SharedArray('top_100_faqs', function () {
  const parsed = JSON.parse(open('../data/top_100_faqs.json'));
  const list = Array.isArray(parsed) ? parsed : (parsed.faqs || []);
  return list.filter((item) => item && typeof item.question === 'string' && item.question.trim().length > 0);
});

const NOVEL_TOPICS = [
  'How does the manifesto regulate offshore fisheries licensing and cold-chain storage',
  'What targeted incentives support solar micro-grids for rural clinics',
  'How will municipal solid waste recycling cooperatives be financed',
  'What timeline applies to railway freight corridor rehabilitation to the north',
  'How does the policy protect artisanal gold miners during mercury phase-out',
  'What governance safeguards cover sovereign green bond disbursements',
  'How will technical colleges align curricula with electric vehicle assembly',
  'What support exists for cold-storage hubs serving tomato and yam farmers',
];

export const cache_hit_duration = new Trend('cache_hit_duration', true);
export const cache_miss_ttft = new Trend('cache_miss_ttft', true);
export const error_rate = new Rate('error_rate');

export const options = {
  stages: [
    { duration: '15s', target: 50 },
    { duration: '20s', target: 200 },
    { duration: '30s', target: 200 },
    { duration: '15s', target: 0 },
  ],
  thresholds: {
    cache_hit_duration: ['p(95)<300'],
    cache_miss_ttft: ['p(95)<2500'],
    http_req_failed: ['rate<0.005'],
    error_rate: ['rate<0.005'],
  },
};

function getHeader(headers, name) {
  if (!headers) return '';
  const target = name.toLowerCase();
  for (const key of Object.keys(headers)) {
    if (key.toLowerCase() === target) {
      return String(headers[key] || '');
    }
  }
  return '';
}

export default function () {
  const isFaq = faqs.length > 0 && Math.random() < 0.75;
  let question;

  if (isFaq) {
    const idx = Math.floor(Math.random() * faqs.length);
    question = faqs[idx].question;
  } else {
    const topic = NOVEL_TOPICS[(__VU + __ITER) % NOVEL_TOPICS.length];
    question = `${topic} in constituency ${__VU}-${__ITER}?`;
  }

  // Unique simulated voter IP per VU and iteration to avoid hitting the 20 req/min per-IP limit
  const voterIp = `10.${__VU}.${(__ITER % 250) + 1}.${((__ITER >> 8) % 250) + 1}`;

  const payload = JSON.stringify({
    messages: [{ role: 'user', content: question }],
  });

  const params = {
    headers: {
      'Content-Type': 'application/json',
      'X-Forwarded-For': voterIp,
    },
    tags: {
      query_type: isFaq ? 'faq' : 'novel',
    },
    timeout: '30s',
  };

  const res = http.post(`${BASE_URL}/api/chat`, payload, params);
  const xCache = getHeader(res.headers, 'X-Cache').trim().toUpperCase();

  if (res.status === 200) {
    if (xCache === 'HIT') {
      cache_hit_duration.add(res.timings.duration);
    } else if (xCache === 'MISS') {
      cache_miss_ttft.add(res.timings.waiting);
    }
  }

  const ok = check(res, {
    'status is 200': (r) => r.status === 200,
    'has X-Cache HIT or MISS': () => xCache === 'HIT' || xCache === 'MISS',
    'body is non-empty': (r) => Boolean(r.body && r.body.length > 0),
  });

  error_rate.add(!ok);
  sleep(0.2);
}
