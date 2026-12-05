/**
 * render.ts - HTML for table rows, shared by the server-rendered fallback and
 * the live client updates so both always show the same thing.
 * Styles live in AnomalyTable.astro / RetrofitPlan.astro under :global().
 */
import { formatInr, formatMonths, type Anomaly, type EngineResults, type PlanRow, type Priority, type Severity } from './engine';

export const esc = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

export const severityBadge = (s: Severity) =>
  `<span class="badge-pill js-sev js-sev-${s.toLowerCase()}">${s}</span>`;

export const priorityBadge = (p: Priority) =>
  `<span class="badge-pill js-prio js-prio-${p.slice(0, 2).toLowerCase()}">${esc(p)}</span>`;

const notEconomicTag = (flag: boolean) =>
  flag ? `<span class="js-not-economic" title="No product in this class has a positive lifetime NPV at these inputs">not economic</span>` : '';

export function anomalyRowHtml(a: Anomaly): string {
  return `
<tr class="anomaly-row${a.inPlan ? '' : ' js-out-of-plan'}" data-id="${a.id}" data-severity="${a.severity}">
  <td><strong class="text-mono">#${a.planRank}</strong></td>
  <td>
    <div class="js-code-cell">
      <span class="js-sev-bar js-sev-bar-${a.severity.toLowerCase()}"></span>
      <div>
        <strong class="text-mono">${esc(a.code)}</strong>
        <span class="js-sub text-faint">${esc(a.facadeOrientation)} · ${esc(a.floorLevel)}</span>
      </div>
    </div>
  </td>
  <td><span class="js-defect">${esc(a.category)}</span></td>
  <td><span class="text-mono">${a.areaM2.toFixed(0)} m²</span></td>
  <td>
    <div class="js-u-cell text-mono">
      <span class="js-u-spec">${a.specifiedU}</span><span class="js-u-arrow">➔</span><span class="js-u-deg">${a.degradedU}</span>
      <span class="js-sub text-muted">(Δ ${a.deltaU.toFixed(2)})</span>
    </div>
  </td>
  <td><strong class="text-mono js-heat">${a.heatGainKw.toFixed(2)} kW</strong></td>
  <td>${severityBadge(a.severity)}</td>
  <td><span class="text-mono">${formatInr(a.annualWasteInr)}</span></td>
  <td>
    <div class="js-product-cell">
      <span class="js-product-name" title="${esc(a.chosen.productName)}">${esc(a.chosen.productName)}</span>
      <span class="js-sub text-muted">saves ${formatInr(a.chosen.inrSaved)}/yr · ${a.alternatives.length} options compared</span>
    </div>
  </td>
  <td><span class="text-mono">${formatInr(a.chosen.capex)}</span></td>
  <td><span class="text-mono js-payback">${formatMonths(a.chosen.paybackMonths)} mo</span></td>
  <td>${priorityBadge(a.priority)}${notEconomicTag(a.notEconomic)}</td>
  <td><button class="btn-pill-soft btn-inspect" data-id="${a.id}">Inspect ↗</button></td>
</tr>`;
}

/** Anomaly rows in plan-rank order. */
export function anomalyRowsHtml(r: EngineResults): string {
  return [...r.anomalies].sort((a, b) => a.planRank - b.planRank).map(anomalyRowHtml).join('');
}

export function planRowHtml(row: PlanRow): string {
  const cum = (v: number | null) => (v === null ? '—' : formatInr(v));
  return `
<tr class="${row.inPlan ? '' : 'js-out-of-plan'}" data-id="${row.id}">
  <td><strong class="text-mono">#${row.rank}</strong></td>
  <td><strong class="text-mono">${esc(row.code)}</strong><span class="js-sub text-muted">${esc(row.defectType)}</span></td>
  <td><span class="js-product-name" title="${esc(row.product)}">${esc(row.product)}</span><span class="js-sub text-muted">${esc(row.brand)}</span></td>
  <td class="text-mono">${formatInr(row.capex)}</td>
  <td class="text-mono">${formatInr(row.inrSaved)}</td>
  <td class="text-mono">${formatMonths(row.paybackMonths)} mo</td>
  <td>${priorityBadge(row.priority)}${notEconomicTag(row.notEconomic)}</td>
  <td>${severityBadge(row.severity)}</td>
  <td class="text-mono">${cum(row.cumulativeCapex)}</td>
  <td class="text-mono">${cum(row.cumulativeSavings)}</td>
  <td>${row.inPlan ? '<span class="js-in">In plan</span>' : '<span class="js-out">Over budget</span>'}</td>
</tr>`;
}

export function planTotalsHtml(r: EngineResults): string {
  return `
<tr class="js-total-row">
  <td colspan="3"><strong>Plan total (${r.inPlanCount} of ${r.plan.length} defects)</strong></td>
  <td class="text-mono"><strong>${formatInr(r.totalRetrofitCostInr)}</strong></td>
  <td class="text-mono"><strong>${formatInr(r.totalAnnualSavingsInr)}</strong></td>
  <td class="text-mono"><strong>${formatMonths(r.simplePaybackMonths)} mo</strong></td>
  <td colspan="5" class="text-mono">5-yr NPV <strong>${formatInr(r.fiveYearNpvInr)}</strong> · CO₂ ${r.totalCarbonReductionTons.toFixed(1)} t/yr</td>
</tr>`;
}
