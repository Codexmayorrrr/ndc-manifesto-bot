export const CROSS_SECTION_TOC = [
  '## Cross-Section Table of Contents & Topic Map',
  '',
  'NOTE: Use this structural map ONLY to locate the relevant page range (`pp. X–Y`), then read the verbatim text inside those `## [PAGE X]` sections below. NEVER cite Page 2 (Contents) or this navigator as a source for policies or statistics.',
  '',
  '| Section / Topic | Pages | Topics Covered |',
  '| --- | --- | --- |',
  '| **Cover & Contents** | pp. 1–2 | Title (*The Obi–Kwankwaso Plan for Government, 2027–2031*) and navigation table |',
  '| **Foreword** | p. 3 | Peter Obi & Rabiu Musa Kwankwaso joint covenant and rationale for governance |',
  '| **State of the Nation (2026 Baselines & APC Record)** | pp. 4–7 | Public debt trend, 2026 budget allocations, poverty, electricity access, grid output, out-of-school children, kidnappings, interest share of revenue, maternal mortality, inflation, exchange rate, and household indicators |',
  '| **What We Believe & Judgement Standard** | pp. 8–10 | Ten governing convictions and quarterly measurement pledge |',
  '| **Pillar 1: Security & National Unity** | pp. 11–15 | National Security Council leadership, police internal security mandate, state police safeguards, police expansion & community vetting, VIP escort ban, forest guards, specialised mobile police command, safe schools, 112 dispatch centres |',
  '| **Pillar 2: Food & the Cost of Living** | pp. 16–20 | Mambilla Hydroelectric Dam resumption, electricity & irrigation potential, existing & medium earth dams (p. 18), Bank of Agriculture recapitalisation, LGA tractor hiring units, digital farmer register, dry-season irrigation target, economic trees, fertiliser & urea |',
  '| **Pillar 3: Stable Economy & Honest Public Finance** | pp. 21–25 | Inflation goal, CBN price stability, Nigeria Revenue Service, debt service target (p. 25), tax-to-GDP target, deficit limit, capped tax waivers |',
  '| **Pillar 4: Industry, Enterprise & Jobs (Consumption to Production)** | pp. 26–29 | Zonal SEZs & industrial clusters, MSME finance & young founders fund, manufacturing share of GDP, non-oil export goals, skills & apprenticeship |',
  '| **Pillar 5: Power, Fuel, Oil & Gas** | pp. 30–36 | Grid power capacity & zero-collapse goal, customer metering, domestic cost-reflective fuel pricing & pump tax cuts (pp. 33–34), Autogas CNG/LPG conversion fund & subsidy/energy coupons (pp. 33–35), open competitive concessions for the four state refineries & PIA crude obligation (p. 34), oil production capacity, Kolmani oil/gas fields, NNPC commercial accounts, PIA host communities (p. 35), KPI table (p. 36) |',
  '| **Pillar 6: Education** | pp. 37–40 | Out-of-school children reduction, school meals, classrooms, teacher pay/training, federal education share |',
  '| **Pillar 7: Infrastructure, Water, Housing & Connectivity** | pp. 41–44 | Federal roads, rail freight corridors, ports, urban water, social housing, flood control |',
  '| **Pillar 8: Good Governance, Federalism & a Vote That Counts** | pp. 45–48 | Mandatory electronic transmission of results, direct local council funding, Office of Special Counsel, separating Attorney-General from Minister of Justice, Federal Audit Service & Whistleblower Protection |',
  '| **Pillar 9: Nigeria in the World, Diaspora & Blue Economy** | pp. 49–51 | Trade & regional diplomacy, diaspora remittances/bonds, maritime & blue economy |',
  '| **Pillar 10: Health** | pp. 52–56 | Federal health budget targets, NHIA coverage for poorest households, ward primary health centres, maternal mortality reduction, disease control |',
  '| **Pillar 11: Technology, Digital Economy & Open State** | pp. 57–61 | Asset declarations, end-to-end digital procurement, Startup Act portal, fibre broadband, national AI capability & shared compute, copyright/creative economy |',
  '| **Pillar 12: Fairness, Inequality & Social Justice** | pp. 62–64 | Publicly verified social register, direct transfers to poorest households, women, youth, PWDs, pension arrears |',
  '| **Financing: How We Will Pay For It** | pp. 65–71 | Ten financing sources (pp. 65–67); commitment-to-funding table including energy coupons & pump-tax cuts (p. 68); 11 fiscal rules including interest-to-revenue rule and audited subsidy-savings account (p. 69); contingency scenarios & 2031 fiscal trajectory (pp. 70–71) |',
  '| **The First 100 Days** | pp. 72–73 | Immediate Day 1 & Day 100 actions: asset disclosures, VIP escort ban, open contracting, project audits, gas-for-power bottlenecks, open bidding for state refinery concessions & published fuel import licences (p. 73), reform bills, mobile police command, first budget, social register |',
  '| **The 2031 Scorecard** | p. 74 | End-of-term measurable deliverables mapped back to Pillars 1–12 |',
  '| **Past Record: The Record — We Have Done This Before** | pp. 75–76 | Governance track records of Peter Obi in Anambra (2006–2014) and Rabiu Musa Kwankwaso in Kano (1999–2003, 2011–2015) across public money, transparency, education, health & enterprise, and national service |',
  '| **Our Covenant with Nigerians & Sources** | pp. 77–80 | Closing pledge and statistical source citations |',
].join('\n');

export function parseManifestoPages(markdown: string): Map<number, string> {
  const pages = new Map<number, string>();
  const markerRegex = /^## \[(?:PAGE|Page) (\d+)\]\s*$/gm;
  const markers: Array<{ page: number; start: number; headerEnd: number }> = [];

  for (const match of markdown.matchAll(markerRegex)) {
    const idx = match.index ?? 0;
    markers.push({
      page: Number(match[1]),
      start: idx,
      headerEnd: idx + match[0].length,
    });
  }

  for (let i = 0; i < markers.length; i++) {
    const curr = markers[i];
    const next = markers[i + 1];
    const sliceEnd = next ? next.start : markdown.length;
    const content = markdown
      .slice(curr.headerEnd, sliceEnd)
      .replace(/^\s*---\s*$/gm, '')
      .trim();
    pages.set(curr.page, content);
  }

  return pages;
}

export function getManifestoSectionForPage(page: number): string {
  if (page <= 2) return 'Contents';
  if (page === 3) return 'Foreword';
  if (page <= 7) return 'State of the nation';
  if (page <= 9) return 'What we believe';
  if (page === 10) return 'How we ask to be judged';
  if (page <= 15) return 'Pillar 1: Security and national unity';
  if (page <= 20) return 'Pillar 2: Food and the cost of living';
  if (page <= 25) return 'Pillar 3: Stable economy and honest public finance';
  if (page <= 29) return 'Pillar 4: From consumption to production';
  if (page <= 36) return 'Pillar 5: Power, fuel, oil and gas';
  if (page <= 40) return 'Pillar 6: Education';
  if (page <= 44) return 'Pillar 7: Infrastructure, water and housing';
  if (page <= 48) return 'Pillar 8: Good governance and accountability';
  if (page <= 51) return 'Pillar 9: Nigeria in the world and blue economy';
  if (page <= 56) return 'Pillar 10: Health';
  if (page <= 61) return 'Pillar 11: Technology and the digital economy';
  if (page <= 64) return 'Pillar 12: Fairness, inequality and social justice';
  if (page <= 71) return 'Financing: How we will pay for it';
  if (page <= 73) return 'The first 100 days';
  if (page === 74) return 'The 2031 scorecard';
  if (page <= 76) return 'Past record: The record — we have done this before';
  return 'Covenant & sources';
}
