/**
 * engine.ts - live physics, finance and retrofit-decision engine for the dashboard.
 *
 * This file MIRRORS joulescan_physics.py (repo root). Constants, formulas and
 * decision rules must stay identical; if you change one side, change the other.
 *
 *   dT  = T_surface - T_inside                      (°C)
 *   dU  = U_measured - U_specified                  (W/m²K)
 *   Q   = dU × Area × dT / 1000                     (kW, sensible)
 *   Q_latent = dU × Area × (3.01/1.23) × dW / 1000  (kW, air leaks only)
 *   kWh = Q × cooling_hours / COP
 *   Solar saved (kWh thermal/yr): glass A × I × f × dSHGC,
 *     cool roof A × I × f × d_alpha × U / 17, f = min(1, hours / 4380)
 *   Rs  = kWh × tariff,  CO2 = kWh × 0.72 / 1000    (t/yr)
 *
 * Retrofit decision (Part C of JOULESCAN_CONTEXT_AND_FIXES.md):
 *   C3  evaluate every catalog product for the defect's class
 *   C4  choose the shortest payback among products with lifetime NPV > 0
 *       (tie-break: higher lifetime NPV); if none, take the shortest payback
 *       and flag notEconomic
 *   C5  priority from the chosen product's payback; severity from Q
 *   C6  building plan: rank by payback, cumulative capex/savings, totals,
 *       optional budget
 *
 * bake_predictions.py parses DEFAULT_BUILDING_PARAMS below: keep it a plain literal.
 */
import { ANOMALY_INPUTS, type AnomalyInput } from '../data/anomalies';
import { RETROFIT_DATABASE, type RetrofitProduct } from '../data/retrofits';

// ── Constants (D0 decisions) ─────────────────────────────────────────────────
export const GRID_EMISSION_FACTOR = 0.72;   // kg CO2/kWh (CEA)
export const NPV_SHORT_YEARS = 5;
export const POST_U_FLOOR_FRACTION = 0.9;   // a retrofit cannot beat 90% of design U
export const P1_MAX_MONTHS = 12;            // P1 < 12 months
export const P2_MAX_MONTHS = 24;            // P2 12-24, P3 > 24
export const SEVERITY_HIGH_MIN_KW = 6;      // High >= 6 kW
export const SEVERITY_MEDIUM_MIN_KW = 2.5;  // Medium 2.5-6, Low < 2.5
export const BASE_FACADE_AREA_SQFT = 60000; // hotspot areas are surveyed on a 60,000 sq ft façade

// Unit conversions for catalog prices not quoted per m² (see joulescan_physics.py)
export const JOINT_M_PER_M2 = 2.3;          // running metres of joint per m² of window
export const JOINT_M_PER_CARTRIDGE = 12;    // one 600 ml cartridge ≈ 12 m of joint
export const M2_PER_DOOR_SET = 4;           // one door set ≈ 4 m² of opening
export const SLAB_EDGE_M_PER_M2 = 3.3;      // slab-edge thermal bridge metres per m²

// Solar gain (see joulescan_physics.py). Annual irradiance, kWh/m²/yr, Mumbai.
export const SOLAR_IRRADIANCE_KWH_M2_YR: Record<string, number> = {
  North: 450,
  East: 950,
  South: 1050,
  West: 950,
  Roof: 1950,
  Entrance: 850,
};
export const SOLAR_IRRADIANCE_DEFAULT = 850;
export const DAYLIGHT_HOURS = 4380;         // sun-hours per year
export const EXTERIOR_FILM_COEFF = 17;      // W/m²K, ASHRAE summer h_o
export const SOLAR_MODE_BY_CLASS: Record<string, 'shgc' | 'absorptance'> = {
  'Glazing Degradation': 'shgc',
  'Uninsulated Roof': 'absorptance',
};

// Latent (humidity) load of air leaks
export const AIR_SENSIBLE_FACTOR = 1.23;    // W per L/s per K
export const AIR_LATENT_FACTOR = 3.01;      // W per L/s per g/kg
export const LATENT_CLASSES = ['Air Infiltration', 'Window Seal'];
export const DEFAULT_HUMIDITY_DELTA = 8;    // g/kg, Mumbai

/** City presets: humidity delta (g/kg) and solar scale vs Mumbai. */
export const CLIMATES: Record<string, { humidityDelta: number; solarScale: number }> = {
  'Mumbai': { humidityDelta: 8.0, solarScale: 1.0 },
  'Chennai': { humidityDelta: 8.5, solarScale: 1.05 },
  'Kolkata': { humidityDelta: 8.0, solarScale: 0.95 },
  'Delhi NCR': { humidityDelta: 5.0, solarScale: 0.97 },
  'Ahmedabad': { humidityDelta: 4.5, solarScale: 1.05 },
  'Pune': { humidityDelta: 4.5, solarScale: 1.0 },
  'Hyderabad': { humidityDelta: 4.0, solarScale: 1.05 },
  'Bengaluru': { humidityDelta: 3.0, solarScale: 1.0 },
};

export const DEFECT_CLASSES = [
  'Window Seal',
  'Thermal Bridge',
  'Air Infiltration',
  'Insulation Gap',
  'Glazing Degradation',
  'Moisture Ingress',
  'Uninsulated Roof',
] as const;

export type Priority = 'P1 (<12 mo)' | 'P2 (12-24 mo)' | 'P3 (>24 mo)';
export type Severity = 'High' | 'Medium' | 'Low';

export interface BuildingParams {
  facadeAreaSqFt: number;       // scales hotspot areas (base 60,000 sq ft)
  glazingType: string;
  chillerCop: number;
  coolingHours: number;
  tInside: number;              // BMS setpoint, °C
  tOutside: number;
  deltaT: number;               // T_surface - T_inside applied to every hotspot, °C
  electricityTariff: number;    // Rs/kWh
  tariffEscalationRate: number; // per year
  discountRate: number;         // per year
  accessOverhead: number;       // on material + labour
  humidityDelta: number;        // g/kg, outdoor - indoor over cooling hours
  solarScale: number;           // city irradiance vs Mumbai
  budgetInr: number | null;     // optional plan budget
}

export const DEFAULT_BUILDING_PARAMS: BuildingParams = {
  facadeAreaSqFt: 60000,
  glazingType: 'Double Glazed (Untreated)',
  chillerCop: 3.5,
  coolingHours: 3000,
  tInside: 23,
  tOutside: 42,
  deltaT: 19,
  electricityTariff: 11.0,
  tariffEscalationRate: 0.05,
  discountRate: 0.08,
  accessOverhead: 0.25,
  humidityDelta: 8.0,
  solarScale: 1.0,
  budgetInr: null
};

// ── Core physics ─────────────────────────────────────────────────────────────
export const heatGainKw = (dU: number, area: number, dT: number) => (dU * area * dT) / 1000;
export const latentHeatGainKw = (dU: number, area: number, dW: number) =>
  (dU * area * (AIR_LATENT_FACTOR / AIR_SENSIBLE_FACTOR) * Math.max(0, dW)) / 1000;
export const solarIrradiance = (orientation: string, scale: number) =>
  (SOLAR_IRRADIANCE_KWH_M2_YR[orientation] ?? SOLAR_IRRADIANCE_DEFAULT) * scale;
export const solarFraction = (hours: number) => Math.min(1, hours / DAYLIGHT_HOURS);

/** Annual heat (kWh thermal) a solar-control product keeps out. */
export function solarHeatSavedKwh(
  mode: 'shgc' | 'absorptance' | undefined, improvement: number, area: number,
  irradiance: number, hours: number, uRoof: number
): number {
  if (mode === undefined || improvement <= 0) return 0;
  const base = area * irradiance * solarFraction(hours) * improvement;
  return mode === 'shgc' ? base : (base * uRoof) / EXTERIOR_FILM_COEFF;
}

export const annualKwh = (qKw: number, hours: number, cop: number) => (qKw * hours) / cop;
export const co2Tonnes = (kwh: number) => (kwh * GRID_EMISSION_FACTOR) / 1000;
export const paybackMonths = (capex: number, savings: number) =>
  savings > 0 ? (capex / savings) * 12 : Infinity;

/** NPV = -capex + Σ_{t=1..years} savings × (1+esc)^(t-1) / (1+disc)^t */
export function npv(capex: number, savings: number, years: number, esc: number, disc: number): number {
  let total = -capex;
  for (let t = 1; t <= years; t++) {
    total += (savings * Math.pow(1 + esc, t - 1)) / Math.pow(1 + disc, t);
  }
  return total;
}

export function priorityFromPayback(months: number): Priority {
  if (months < P1_MAX_MONTHS) return 'P1 (<12 mo)';
  if (months <= P2_MAX_MONTHS) return 'P2 (12-24 mo)';
  return 'P3 (>24 mo)';
}

export function severityFromHeatGain(qKw: number): Severity {
  if (qKw >= SEVERITY_HIGH_MIN_KW) return 'High';
  if (qKw >= SEVERITY_MEDIUM_MIN_KW) return 'Medium';
  return 'Low';
}

// ── Catalog cost per m² of defect ────────────────────────────────────────────
type PriceUnit = 'm2' | 'm' | 'cartridge' | 'door_set';

function parsePrice(text: string): { value: number; unit: PriceUnit } {
  const m = text.match(/₹\s*([\d,]+(?:\.\d+)?)\s*\/\s*(.+)/);
  if (!m) throw new Error(`Cannot parse catalog price: ${text}`);
  const value = parseFloat(m[1].replace(/,/g, ''));
  const u = m[2].toLowerCase();
  let unit: PriceUnit;
  if (u.includes('m²') || u.includes('m2')) unit = 'm2';
  else if (u.includes('door')) unit = 'door_set';
  else if (u.includes('cartridge') || u.includes('sausage') || u.includes('tube')) unit = 'cartridge';
  else if (u.includes('meter') || u.includes('metre')) unit = 'm';
  else throw new Error(`Unknown catalog price unit: ${text}`);
  return { value, unit };
}

function unitsPerM2(unit: PriceUnit, defectClass: string): number {
  const linear = defectClass === 'Thermal Bridge' ? SLAB_EDGE_M_PER_M2 : JOINT_M_PER_M2;
  switch (unit) {
    case 'm2': return 1;
    case 'm': return linear;
    case 'cartridge': return linear / JOINT_M_PER_CARTRIDGE;
    case 'door_set': return 1 / M2_PER_DOOR_SET;
  }
}

/** Material + labour in Rs per m² of defect area (before access overhead). */
export function productCostPerM2(p: RetrofitProduct): number {
  const mat = parsePrice(p.materialCostPerUnit);
  const lab = parsePrice(p.laborCostPerUnit);
  const cls = p.applicableAnomalyCategory;
  return mat.value * unitsPerM2(mat.unit, cls) + lab.value * unitsPerM2(lab.unit, cls);
}

// ── Decision types ───────────────────────────────────────────────────────────
export interface DefectInput {
  id: string;
  defectType: string;
  areaM2: number;
  uSpecified: number;
  uMeasured: number;
  deltaT: number;
  coolingHours: number;
  cop: number;
  tariff: number;
  orientation: string;
  humidityDelta: number;
  solarScale: number;
}

export interface ProductEvaluation {
  productId: string;
  productName: string;
  brand: string;
  category: string;
  costPerM2: number;
  uPost: number;
  qSavedKw: number;          // conduction (sensible)
  latentSavedKw: number;     // humidity load of leaks
  solarHeatSavedKwh: number; // thermal kWh/yr of sun kept out
  kwhSaved: number;
  inrSaved: number;
  capex: number;
  paybackMonths: number;   // Infinity if nothing is saved
  npv5: number;
  npvLife: number;
  lifeYears: number;
  co2SavedT: number;
  economic: boolean;       // lifetime NPV > 0
}

export interface Anomaly extends AnomalyInput {
  // C2: the leak
  deltaU: number;
  heatGainKw: number;        // sensible + latent
  sensibleKw: number;
  latentKw: number;
  annualWasteKwh: number;
  annualWasteInr: number;
  co2WasteT: number;
  severity: Severity;
  // C3-C5: decision
  chosen: ProductEvaluation;
  alternatives: ProductEvaluation[];  // all candidates, best first
  notEconomic: boolean;
  priority: Priority;
  planRank: number;
  inPlan: boolean;
  // convenience copies of the chosen product's numbers
  retrofitProductName: string;
  retrofitBrand: string;
  retrofitCostInr: number;
  annualSavingsKwh: number;
  annualSavingsInr: number;
  simplePaybackMonths: number;
  npv5YrInr: number;
  npvLifeInr: number;
  carbonReductionTonsPerYear: number;
}

export interface PlanRow {
  rank: number;
  id: string;
  code: string;
  defectType: string;
  product: string;
  brand: string;
  capex: number;
  inrSaved: number;
  kwhSaved: number;
  co2SavedT: number;
  paybackMonths: number;
  priority: Priority;
  severity: Severity;
  notEconomic: boolean;
  inPlan: boolean;
  cumulativeCapex: number | null;
  cumulativeSavings: number | null;
}

export interface EngineResults {
  anomalies: Anomaly[];        // anomalies.ts order
  plan: PlanRow[];             // ranked by payback
  budgetInr: number | null;
  inPlanCount: number;
  outOfPlanCount: number;
  totalHeatGainKw: number;     // all hotspots
  totalAnnualWasteKwh: number; // all hotspots, before retrofit
  totalAnnualWasteInr: number;
  // plan totals (funded defects only)
  totalRetrofitCostInr: number;
  totalAnnualSavingsInr: number;
  totalAnnualKwhSaved: number;
  simplePaybackMonths: number; // Infinity if nothing is saved
  fiveYearNpvInr: number;
  totalCarbonReductionTons: number;
  fiveYearCashFlow: {
    year: number;
    cashflow: number;      // nominal, escalated
    cumulative: number;    // nominal
    discounted: number;    // cumulative discounted (year 5 = 5-yr NPV)
    tariff: number;
  }[];
  fiveYearNetSavingsInr: number; // nominal cumulative after year 5
  breakevenMonths: number | null; // nominal cumulative crosses zero (with escalation)
}

// ── C3: evaluate every product ───────────────────────────────────────────────
export function evaluateProduct(
  d: DefectInput, p: RetrofitProduct, accessOverhead: number, esc: number, disc: number
): ProductEvaluation {
  const uPost = Math.max(POST_U_FLOOR_FRACTION * d.uSpecified, d.uMeasured - p.averageUValueDelta);
  const duSaved = Math.max(0, d.uMeasured - uPost);
  const qSaved = heatGainKw(duSaved, d.areaM2, d.deltaT);
  const latentSaved = LATENT_CLASSES.includes(d.defectType)
    ? latentHeatGainKw(duSaved, d.areaM2, d.humidityDelta) : 0;
  const solarSaved = solarHeatSavedKwh(
    SOLAR_MODE_BY_CLASS[d.defectType], p.shgcImprovement, d.areaM2,
    solarIrradiance(d.orientation, d.solarScale), d.coolingHours, uPost
  );
  const kwhSaved = annualKwh(qSaved + latentSaved, d.coolingHours, d.cop) + solarSaved / d.cop;
  const inrSaved = kwhSaved * d.tariff;
  const costPerM2 = productCostPerM2(p);
  const capex = costPerM2 * d.areaM2 * (1 + accessOverhead);
  const npvLife = npv(capex, inrSaved, p.expectedLifeYears, esc, disc);
  return {
    productId: p.id,
    productName: p.name,
    brand: p.brand,
    category: p.category,
    costPerM2,
    uPost,
    qSavedKw: qSaved,
    latentSavedKw: latentSaved,
    solarHeatSavedKwh: solarSaved,
    kwhSaved,
    inrSaved,
    capex,
    paybackMonths: paybackMonths(capex, inrSaved),
    npv5: npv(capex, inrSaved, NPV_SHORT_YEARS, esc, disc),
    npvLife,
    lifeYears: p.expectedLifeYears,
    co2SavedT: co2Tonnes(kwhSaved),
    economic: npvLife > 0,
  };
}

export function evaluateProducts(
  d: DefectInput, accessOverhead: number, esc: number, disc: number
): ProductEvaluation[] {
  if (!(DEFECT_CLASSES as readonly string[]).includes(d.defectType)) {
    throw new Error(`Unknown defect type "${d.defectType}". Valid types: ${DEFECT_CLASSES.join(', ')}`);
  }
  const candidates = RETROFIT_DATABASE.filter(p => p.applicableAnomalyCategory === d.defectType);
  return candidates
    .map(p => evaluateProduct(d, p, accessOverhead, esc, disc))
    .sort((a, b) => (a.paybackMonths - b.paybackMonths) || (b.npvLife - a.npvLife));
}

/** Where a product's electricity saving comes from, as text (kWh/yr per source). */
export function savingsBreakdownText(e: ProductEvaluation, hours: number, cop: number): string {
  const parts: string[] = [];
  const add = (label: string, kwh: number) => { if (kwh > 0.5) parts.push(`${label} ${Math.round(kwh).toLocaleString('en-IN')}`); };
  add('heat leak', annualKwh(e.qSavedKw, hours, cop));
  add('humid air', annualKwh(e.latentSavedKw, hours, cop));
  add('sun', e.solarHeatSavedKwh / cop);
  return parts.length ? `${parts.join(' + ')} kWh/yr` : '—';
}

// ── C4: choose ───────────────────────────────────────────────────────────────
export function chooseProduct(ranked: ProductEvaluation[]): { chosen: ProductEvaluation; notEconomic: boolean } {
  const economic = ranked.filter(e => e.economic);
  return economic.length > 0
    ? { chosen: economic[0], notEconomic: false }
    : { chosen: ranked[0], notEconomic: true };
}

// ── C6: building plan ────────────────────────────────────────────────────────
export function buildingPlan(anoms: Anomaly[], budget: number | null): PlanRow[] {
  const order = [...anoms].sort(
    (a, b) => (a.chosen.paybackMonths - b.chosen.paybackMonths) || (b.chosen.inrSaved - a.chosen.inrSaved)
  );
  let cumCapex = 0;
  let cumSavings = 0;
  let exhausted = false;
  return order.map((a, i) => {
    let inPlan = true;
    if (budget !== null && (exhausted || cumCapex + a.chosen.capex > budget)) {
      inPlan = false;
      exhausted = true;
    }
    if (inPlan) {
      cumCapex += a.chosen.capex;
      cumSavings += a.chosen.inrSaved;
    }
    return {
      rank: i + 1,
      id: a.id,
      code: a.code,
      defectType: a.category,
      product: a.chosen.productName,
      brand: a.chosen.brand,
      capex: a.chosen.capex,
      inrSaved: a.chosen.inrSaved,
      kwhSaved: a.chosen.kwhSaved,
      co2SavedT: a.chosen.co2SavedT,
      paybackMonths: a.chosen.paybackMonths,
      priority: a.priority,
      severity: a.severity,
      notEconomic: a.notEconomic,
      inPlan,
      cumulativeCapex: inPlan ? cumCapex : null,
      cumulativeSavings: inPlan ? cumSavings : null,
    };
  });
}

// ── Full engine run ──────────────────────────────────────────────────────────
export function calculateEngine(params: BuildingParams): EngineResults {
  const scaleFactor = params.facadeAreaSqFt / BASE_FACADE_AREA_SQFT;
  const esc = params.tariffEscalationRate;
  const disc = params.discountRate;

  const anomalies: Anomaly[] = ANOMALY_INPUTS.map(input => {
    const d: DefectInput = {
      id: input.id,
      defectType: input.category,
      areaM2: input.areaM2 * scaleFactor,
      uSpecified: input.specifiedU,
      uMeasured: input.degradedU,
      deltaT: params.deltaT,
      coolingHours: params.coolingHours,
      cop: params.chillerCop,
      tariff: params.electricityTariff,
      orientation: input.facadeOrientation,
      humidityDelta: params.humidityDelta,
      solarScale: params.solarScale,
    };
    // C2
    const deltaU = d.uMeasured - d.uSpecified;
    const sensible = heatGainKw(deltaU, d.areaM2, d.deltaT);
    const latent = LATENT_CLASSES.includes(d.defectType) ? latentHeatGainKw(deltaU, d.areaM2, d.humidityDelta) : 0;
    const q = sensible + latent;
    const wasteKwh = annualKwh(q, d.coolingHours, d.cop);
    // C3-C5
    const ranked = evaluateProducts(d, params.accessOverhead, esc, disc);
    const { chosen, notEconomic } = chooseProduct(ranked);
    return {
      ...input,
      areaM2: d.areaM2,
      deltaT: d.deltaT,
      deltaU,
      heatGainKw: q,
      sensibleKw: sensible,
      latentKw: latent,
      annualWasteKwh: wasteKwh,
      annualWasteInr: wasteKwh * d.tariff,
      co2WasteT: co2Tonnes(wasteKwh),
      severity: severityFromHeatGain(q),
      chosen,
      alternatives: ranked,
      notEconomic,
      priority: priorityFromPayback(chosen.paybackMonths),
      planRank: 0,
      inPlan: true,
      retrofitProductName: chosen.productName,
      retrofitBrand: chosen.brand,
      retrofitCostInr: chosen.capex,
      annualSavingsKwh: chosen.kwhSaved,
      annualSavingsInr: chosen.inrSaved,
      simplePaybackMonths: chosen.paybackMonths,
      npv5YrInr: chosen.npv5,
      npvLifeInr: chosen.npvLife,
      carbonReductionTonsPerYear: chosen.co2SavedT,
    };
  });

  const plan = buildingPlan(anomalies, params.budgetInr);
  for (const row of plan) {
    const a = anomalies.find(x => x.id === row.id)!;
    a.planRank = row.rank;
    a.inPlan = row.inPlan;
  }

  const funded = plan.filter(r => r.inPlan);
  const capex = funded.reduce((s, r) => s + r.capex, 0);
  const savings = funded.reduce((s, r) => s + r.inrSaved, 0);

  // 5-year cash flow on the funded plan (tariff escalates, NPV discounts)
  const fiveYearCashFlow: EngineResults['fiveYearCashFlow'] = [
    { year: 0, cashflow: -capex, cumulative: -capex, discounted: -capex, tariff: params.electricityTariff },
  ];
  let cumulative = -capex;
  let discounted = -capex;
  let breakevenMonths: number | null = capex === 0 ? 0 : null;
  for (let year = 1; year <= NPV_SHORT_YEARS; year++) {
    const growth = Math.pow(1 + esc, year - 1);
    const cash = savings * growth;
    if (breakevenMonths === null && cumulative + cash >= 0 && cash > 0) {
      breakevenMonths = (year - 1 + -cumulative / cash) * 12;
    }
    cumulative += cash;
    discounted += cash / Math.pow(1 + disc, year);
    fiveYearCashFlow.push({
      year,
      cashflow: cash,
      cumulative,
      discounted,
      tariff: params.electricityTariff * growth,
    });
  }

  return {
    anomalies,
    plan,
    budgetInr: params.budgetInr,
    inPlanCount: funded.length,
    outOfPlanCount: plan.length - funded.length,
    totalHeatGainKw: anomalies.reduce((s, a) => s + a.heatGainKw, 0),
    totalAnnualWasteKwh: anomalies.reduce((s, a) => s + a.annualWasteKwh, 0),
    totalAnnualWasteInr: anomalies.reduce((s, a) => s + a.annualWasteInr, 0),
    totalRetrofitCostInr: capex,
    totalAnnualSavingsInr: savings,
    totalAnnualKwhSaved: funded.reduce((s, r) => s + r.kwhSaved, 0),
    simplePaybackMonths: paybackMonths(capex, savings),
    fiveYearNpvInr: npv(capex, savings, NPV_SHORT_YEARS, esc, disc),
    totalCarbonReductionTons: funded.reduce((s, r) => s + r.co2SavedT, 0),
    fiveYearCashFlow,
    fiveYearNetSavingsInr: cumulative,
    breakevenMonths,
  };
}

/** Results at the default building parameters (used for server-rendered fallbacks). */
export const INITIAL_RESULTS: EngineResults = calculateEngine(DEFAULT_BUILDING_PARAMS);
export const INITIAL_ANOMALIES: Anomaly[] = INITIAL_RESULTS.anomalies;

// ── Formatting helpers ───────────────────────────────────────────────────────
/** Format currency in Indian Lakhs / Crores */
export function formatInr(val: number): string {
  if (!isFinite(val)) return '—';
  const sign = val < 0 ? '-' : '';
  const abs = Math.abs(val);
  if (abs >= 10000000) return `${sign}₹${(abs / 10000000).toFixed(2)} Cr`;
  if (abs >= 100000) return `${sign}₹${(abs / 100000).toFixed(2)}L`;
  return `${sign}₹${Math.round(abs).toLocaleString('en-IN')}`;
}

export function formatMonths(m: number): string {
  return isFinite(m) ? m.toFixed(1) : '∞';
}

export const lakhs = (v: number, digits = 1) => (v / 100000).toFixed(digits);

// ── Exporters ────────────────────────────────────────────────────────────────
const r2 = (v: number) => Math.round(v * 100) / 100;

/**
 * Clean Data Exporter for Python
 */
export function generatePythonScript(params: BuildingParams, anomalies: Anomaly[]): string {
  return `# JouleScan Layer 2 Retrofit Intelligence Engine
# Exported dashboard state. Numbers follow joulescan_physics.py (rule-based).
import pandas as pd

building_specs = {
    "facade_area_sqft": ${params.facadeAreaSqFt},
    "chiller_cop": ${params.chillerCop},
    "cooling_hours_annual": ${params.coolingHours},
    "t_inside_setpoint_c": ${params.tInside},
    "delta_t_c": ${params.deltaT},
    "tariff_inr_per_kwh": ${params.electricityTariff},
    "tariff_escalation_rate": ${params.tariffEscalationRate},
    "discount_rate": ${params.discountRate},
    "access_overhead": ${params.accessOverhead},
    "grid_emission_factor_kg_per_kwh": ${GRID_EMISSION_FACTOR}
}

anomalies_data = [
${anomalies.map(a => `    {
        "id": "${a.id}",
        "category": "${a.category}",
        "orientation": "${a.facadeOrientation}",
        "floor": "${a.floorLevel}",
        "area_m2": ${r2(a.areaM2)},
        "u_spec": ${a.specifiedU},
        "u_measured": ${a.degradedU},
        "delta_u": ${r2(a.deltaU)},
        "delta_t": ${a.deltaT},
        "heat_gain_kw": ${r2(a.heatGainKw)},
        "severity": "${a.severity}",
        "retrofit_product": ${JSON.stringify(a.retrofitProductName)},
        "retrofit_cost_inr": ${Math.round(a.retrofitCostInr)},
        "annual_savings_inr": ${Math.round(a.annualSavingsInr)},
        "payback_months": ${isFinite(a.simplePaybackMonths) ? r2(a.simplePaybackMonths) : 'float("inf")'},
        "priority": "${a.priority}",
        "plan_rank": ${a.planRank}
    }`).join(',\n')}
]

df = pd.DataFrame(anomalies_data).sort_values("plan_rank")
print("--- JOULESCAN RETROFIT PLAN ---")
print(df[["plan_rank", "id", "category", "heat_gain_kw", "retrofit_cost_inr", "annual_savings_inr", "payback_months", "priority"]])

total_capex = df["retrofit_cost_inr"].sum()
total_savings_y1 = df["annual_savings_inr"].sum()
print(f"\\nTotal Retrofit Cost: ₹{total_capex:,.0f}")
print(f"Annual Energy Savings: ₹{total_savings_y1:,.0f}")
print(f"Simple Payback Period: {total_capex / total_savings_y1 * 12:.1f} months")
`;
}

/**
 * Clean Data Exporter for GNU Octave / MATLAB
 */
export function generateOctaveScript(params: BuildingParams, anomalies: Anomaly[]): string {
  const areas = anomalies.map(a => r2(a.areaM2)).join('; ');
  const deltaUs = anomalies.map(a => r2(a.deltaU)).join('; ');
  const deltaUsaved = anomalies.map(a => r2(a.degradedU - a.chosen.uPost)).join('; ');
  const capex = anomalies.map(a => Math.round(a.retrofitCostInr)).join('; ');

  return `% JouleScan Layer 2 Retrofit Intelligence Engine
% Exported dashboard state. Numbers follow joulescan_physics.py (rule-based).
clear; clc;

COP_chiller = ${params.chillerCop};
cooling_hours = ${params.coolingHours};
delta_T = ${params.deltaT};
tariff_base = ${params.electricityTariff};
escalation_rate = ${params.tariffEscalationRate};
discount_rate = ${params.discountRate};

% Hotspot vectors [${anomalies.map(a => a.id).join(', ')}]
A = [${areas}];              % m^2
delta_U = [${deltaUs}];      % W/m^2K, measured - specified
delta_U_saved = [${deltaUsaved}]; % W/m^2K, measured - post-retrofit (chosen product)
Capex = [${capex}];          % INR, chosen product incl. access overhead

Q_kw = (delta_U .* A .* delta_T) ./ 1000;
Q_saved_kw = (delta_U_saved .* A .* delta_T) ./ 1000;
Annual_kWh_saved = (Q_saved_kw ./ COP_chiller) * cooling_hours;

Years = 1:5;
Savings = sum(Annual_kWh_saved) * tariff_base * (1 + escalation_rate).^(Years - 1);
Total_Capex = sum(Capex);
NPV5 = -Total_Capex + sum(Savings ./ (1 + discount_rate).^Years);

fprintf('Total envelope heat gain: %.2f kW\\n', sum(Q_kw));
fprintf('Total Retrofit Capex: INR %.2f Lakhs\\n', Total_Capex / 1e5);
fprintf('Year 1 Savings: INR %.2f Lakhs\\n', Savings(1) / 1e5);
fprintf('Simple Payback: %.1f Months\\n', (Total_Capex / Savings(1)) * 12);
fprintf('5-Year NPV: INR %.2f Lakhs\\n', NPV5 / 1e5);
`;
}
