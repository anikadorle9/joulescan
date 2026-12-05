/**
 * engine.ts - live physics, finance and retrofit-decision engine for the dashboard.
 *
 * This file MIRRORS joulescan_physics.py (repo root). Constants, formulas and
 * decision rules must stay identical; if you change one side, change the other.
 *
 *   Climate from the Mumbai TMYx weather summary (data/weather_mumbai.json),
 *   for the chosen schedule (office / 24x7) and indoor setpoint:
 *   dT  = degree-hours / hours (air for glass and leaks, sol-air for walls/roof)
 *   dU  = U_measured - U_specified                  (W/m²K)
 *   Q   = dU × Area × dT / 1000                     (kW, sensible)
 *   Q_latent = dU × Area × (3.01/1.23) × dW / 1000  (kW, air leaks only)
 *   kWh = Q × cooling_hours / COP
 *   Solar saved (kWh thermal/yr): glass A × I × dSHGC, cool roof A × I × d_alpha × U / 17,
 *     I = irradiance on the surface during cooled hours (weather file)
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
import WEATHER from '../data/weather_mumbai.json';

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

// Access, package and uncertainty (see joulescan_physics.py)
export const ACCESS_OVERHEAD = 0.25;        // facade work (rope access / scaffold)
export const LOW_ACCESS_OVERHEAD = 0.05;    // roof and ground-level entrance
export const LOW_ACCESS_ORIENTATIONS = ['Roof', 'Entrance'];
export const PACKAGE_MAX_MONTHS = 36;       // recommended package: payback <= 3 years
export const SAVINGS_UNCERTAINTY = 0.2;     // ± band on annual savings

// Electricity tariffs: marginal Rs per kWh saved (energy + wheeling), see joulescan_physics.py.
// Billed per kVAh (≈ kWh near unity power factor). FAC (nil in MSEDCL's Mar-2025 filing) and duty not added.
export const TARIFFS: Record<string, { label: string; rate: number; source: string }> = {
  msedcl_ht2: { label: 'MSEDCL HT II Commercial (Navi Mumbai, Thane, Pune)', rate: 14.53, source: 'MERC Case 75 of 2025, FY 2026-27: energy 13.72 + wheeling 0.81' },
  msedcl_lt2c: { label: 'MSEDCL LT II(C) Commercial > 50 kW', rate: 16.42, source: 'MERC Case 75 of 2025, FY 2026-27: energy 14.89 + wheeling 1.52' },
  aeml_ht2: { label: 'Adani Electricity Mumbai HT II Commercial (Mumbai city)', rate: 6.54, source: 'MERC Case 211 of 2024, Table 6-53, FY 2026-27: energy 5.97 + wheeling 0.57' },
};
export const DEFAULT_UTILITY = 'msedcl_ht2';

// Climate (weather file) and schedules
export type Schedule = 'office' | '24x7';
export const DEFAULT_SCHEDULE: Schedule = 'office';
export const DEFAULT_SETPOINT = 24;
export const SETPOINT_MIN = 22;
export const SETPOINT_MAX = 26;
export const FACADES = ['North', 'East', 'South', 'West'];
export const AIR_TEMPERATURE_CLASSES = ['Window Seal', 'Air Infiltration', 'Glazing Degradation'];

// Solar gain
export const DAYLIGHT_HOURS = 4380;         // fallback only (hand-built defects)
export const EXTERIOR_FILM_COEFF = 17;      // W/m²K, ASHRAE summer h_o
export const SOLAR_MODE_BY_CLASS: Record<string, 'shgc' | 'absorptance'> = {
  'Glazing Degradation': 'shgc',
  'Uninsulated Roof': 'absorptance',
};

// Latent (humidity) load of air leaks
export const AIR_SENSIBLE_FACTOR = 1.23;    // W per L/s per K
export const AIR_LATENT_FACTOR = 3.01;      // W per L/s per g/kg
export const LATENT_CLASSES = ['Air Infiltration', 'Window Seal'];
export const DEFAULT_HUMIDITY_DELTA = 8.4;  // g/kg, hand-built defects only

/** City presets relative to Mumbai's weather file (others approximate). */
export const CLIMATES: Record<string, { humidityScale: number; solarScale: number }> = {
  'Mumbai': { humidityScale: 1.0, solarScale: 1.0 },
  'Chennai': { humidityScale: 1.06, solarScale: 1.05 },
  'Kolkata': { humidityScale: 1.0, solarScale: 0.95 },
  'Delhi NCR': { humidityScale: 0.63, solarScale: 0.97 },
  'Ahmedabad': { humidityScale: 0.56, solarScale: 1.05 },
  'Pune': { humidityScale: 0.56, solarScale: 1.0 },
  'Hyderabad': { humidityScale: 0.5, solarScale: 1.05 },
  'Bengaluru': { humidityScale: 0.38, solarScale: 1.0 },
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
  chillerCop: number;           // system COP (chiller + pumps + tower + AHU fans)
  schedule: Schedule;           // cooling schedule (weather file)
  tInside: number;              // indoor setpoint, °C (22-26)
  utility: string;              // key of TARIFFS, or 'custom'
  electricityTariff: number;    // Rs/kWh, marginal (energy + wheeling)
  tariffEscalationRate: number; // per year
  discountRate: number;         // per year
  accessOverhead: number;       // facade work, on material + labour (roof / entrance: 5%)
  humidityScale: number;        // city humidity vs Mumbai
  solarScale: number;           // city irradiance vs Mumbai
  budgetInr: number | null;     // optional plan budget
}

export const DEFAULT_BUILDING_PARAMS: BuildingParams = {
  facadeAreaSqFt: 60000,
  glazingType: 'Double Glazed (Untreated)',
  chillerCop: 2.8,
  schedule: 'office',
  tInside: 24,
  utility: 'msedcl_ht2',
  electricityTariff: 14.53,
  tariffEscalationRate: 0.05,
  discountRate: 0.08,
  accessOverhead: 0.25,
  humidityScale: 1.0,
  solarScale: 1.0,
  budgetInr: null
};

// ── Core physics ─────────────────────────────────────────────────────────────
export const heatGainKw = (dU: number, area: number, dT: number) => (dU * area * dT) / 1000;
export const latentHeatGainKw = (dU: number, area: number, dW: number) =>
  (dU * area * (AIR_LATENT_FACTOR / AIR_SENSIBLE_FACTOR) * Math.max(0, dW)) / 1000;
/** Annual heat (kWh thermal) a solar-control product keeps out (I = kWh/m² in cooled hours). */
export function solarHeatSavedKwh(
  mode: 'shgc' | 'absorptance' | undefined, improvement: number, area: number,
  irradiance: number, uRoof: number
): number {
  if (mode === undefined || improvement <= 0) return 0;
  const base = area * irradiance * improvement;
  return mode === 'shgc' ? base : (base * uRoof) / EXTERIOR_FILM_COEFF;
}

export const accessOverheadFor = (orientation: string, facadeOverhead: number) =>
  LOW_ACCESS_ORIENTATIONS.includes(orientation) ? LOW_ACCESS_OVERHEAD : facadeOverhead;

// ── Drone scan: forward model and inverse U estimate (see joulescan_physics.py) ─
export const STEFAN_BOLTZMANN = 5.670374419e-8;
export const SCAN_EMISSIVITY = 0.9;
export const R_SE = 0.04;                   // m²K/W, ISO 6946
export const CAMERA_NOISE_K = 0.3;
export const DETECTION_FACTOR = 3;
export const MIN_SCAN_DELTA_T = 10;         // K (ASTM C1060 / ISO 6781)
export const MAX_SCAN_WIND = 4;             // m/s
export const MIN_HOURS_AFTER_SUNSET = 3;
export const SUN_LOADED_ORIENTATIONS = ['West', 'South', 'Roof'];
export const WET_RAIN_MM_3H = 0.5;
export const MAX_U_REL_SIGMA = 0.2;

export const convectiveCoeff = (wind: number) => 4 + 4 * Math.max(0, wind);
export const skyViewFactor = (orientation: string) => (orientation === 'Roof' ? 1 : 0.5);
export const innerConductance = (u: number) => 1 / (1 / u - R_SE);

export function outerSurfaceHeatFlux(tS: number, tOut: number, tSky: number, wind: number, fSky: number, eps = SCAN_EMISSIVITY): number {
  const env4 = fSky * Math.pow(tSky + 273.15, 4) + (1 - fSky) * Math.pow(tOut + 273.15, 4);
  return convectiveCoeff(wind) * (tOut - tS) + eps * STEFAN_BOLTZMANN * (env4 - Math.pow(tS + 273.15, 4));
}

export function forwardSurfaceTemperature(u: number, tIn: number, tOut: number, tSky: number, wind: number, fSky: number, eps = SCAN_EMISSIVITY): number {
  const k = innerConductance(u);
  let lo = Math.min(tIn, tOut, tSky) - 5;
  let hi = Math.max(tIn, tOut, tSky) + 5;
  for (let i = 0; i < 100; i++) {
    const mid = 0.5 * (lo + hi);
    const resid = outerSurfaceHeatFlux(mid, tOut, tSky, wind, fSky, eps) - k * (mid - tIn);
    if (resid > 0) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

export interface ScanWarning { code: string; message: string }

export function scanWarnings(
  tIn: number, tOut: number, wind: number, orientation: string, hoursAfterSunset: number | null,
  wet: boolean, contrastK: number, noise = CAMERA_NOISE_K
): ScanWarning[] {
  const w: ScanWarning[] = [];
  if (Math.abs(tIn - tOut) < MIN_SCAN_DELTA_T) {
    w.push({ code: 'small_delta_t', message: `|T_in - T_out| = ${Math.abs(tIn - tOut).toFixed(1)} K is below ${MIN_SCAN_DELTA_T} K (ASTM C1060 / ISO 6781): U estimate is less certain` });
  }
  if (wind > MAX_SCAN_WIND) {
    w.push({ code: 'high_wind', message: `Wind ${wind.toFixed(1)} m/s is above ${MAX_SCAN_WIND} m/s: convection masks the defect` });
  }
  if (SUN_LOADED_ORIENTATIONS.includes(orientation) && hoursAfterSunset !== null && hoursAfterSunset < MIN_HOURS_AFTER_SUNSET) {
    w.push({ code: 'too_soon_after_sunset', message: `Only ${hoursAfterSunset.toFixed(1)} h after sunset on a ${orientation.toLowerCase()} surface: stored solar heat is still leaving` });
  }
  if (wet) {
    w.push({ code: 'wet_surface', message: 'Rain or condensation: a wet surface cools by evaporation and its emissivity changes' });
  }
  if (Math.abs(contrastK) < DETECTION_FACTOR * noise) {
    w.push({ code: 'undetectable', message: `Defect-to-sound contrast ${Math.abs(contrastK).toFixed(2)} K is below ${DETECTION_FACTOR} x camera noise (${(DETECTION_FACTOR * noise).toFixed(1)} K)` });
  }
  return w;
}

export function scanConfidence(warnings: ScanWarning[]): 'high' | 'medium' | 'low' {
  const codes = new Set(warnings.map(x => x.code));
  if (['undetectable', 'wet_surface', 'high_wind', 'too_soon_after_sunset', 'weak_heat_flow'].some(c => codes.has(c))) return 'low';
  if (codes.has('small_delta_t')) return 'medium';
  return 'high';
}

export interface ScanEstimate {
  uEstimate: number | null;      // conductance-ratio method (used)
  uEstimateSigma: number | null; // 1 sigma from camera noise
  uRatio: number | null;         // flux ratio U_spec × q_d / q_s
  uRatioCorrected: number | null;
  uAbsolute: number | null;      // q_d / (T_out - T_in), cross-check
  qDefect: number;
  qSound: number;
  contrastK: number;
  spot: 'cold' | 'warm';
  heatFlow: 'inward' | 'outward';
  warnings: ScanWarning[];
  confidence: 'high' | 'medium' | 'low';
}

export function estimateUFromScan(
  uSpecified: number, tDefect: number, tSound: number, tIn: number, tOut: number, tSky: number,
  wind: number, orientation: string, hoursAfterSunset: number | null = null, wet = false,
  noise = CAMERA_NOISE_K, eps = SCAN_EMISSIVITY
): ScanEstimate {
  const fSky = skyViewFactor(orientation);
  const flux = (ts: number) => outerSurfaceHeatFlux(ts, tOut, tSky, wind, fSky, eps);
  const ratio = (td: number, ts: number): number | null => {
    const qs = flux(ts);
    return Math.abs(qs) < 1e-6 ? null : (uSpecified * flux(td)) / qs;
  };
  const corrected = (td: number, ts: number): number | null => {
    if (Math.abs(td - tIn) < 0.05 || Math.abs(ts - tIn) < 0.05) return null;
    const kD = flux(td) / (td - tIn);
    const kS = flux(ts) / (ts - tIn);
    if (kS <= 0 || kD <= 0) return null;
    const kDef = (innerConductance(uSpecified) * kD) / kS;
    return 1 / (1 / kDef + R_SE);
  };
  const qD = flux(tDefect);
  const qS = flux(tSound);
  const uRatio = ratio(tDefect, tSound);
  const uCorr = corrected(tDefect, tSound);
  const uEst = uCorr !== null ? uCorr : uRatio;
  const estFn = uCorr !== null ? corrected : ratio;
  const uAbs = Math.abs(tOut - tIn) > 0.5 ? qD / (tOut - tIn) : null;
  let sigma: number | null = null;
  if (uEst !== null) {
    const parts: number[] = [];
    for (const [dd, ds] of [[noise, 0], [0, noise]]) {
      const r = estFn(tDefect + dd, tSound + ds);
      if (r !== null) parts.push(r - uEst);
    }
    sigma = parts.length ? Math.sqrt(parts.reduce((a, x) => a + x * x, 0)) : null;
  }
  const contrast = tDefect - tSound;
  const warnings = scanWarnings(tIn, tOut, wind, orientation, hoursAfterSunset, wet, contrast, noise);
  const rel = uEst === null || sigma === null || uEst <= 0 ? null : sigma / uEst;
  if (rel === null || rel > MAX_U_REL_SIGMA) {
    const pct = rel === null ? 'undefined' : `+/-${Math.round(rel * 100)}%`;
    warnings.push({ code: 'weak_heat_flow', message: `U estimate ${pct} from camera noise alone: too little heat flows through the sound wall at these conditions (average more pixels or frames, or scan on a cooler night)` });
  }
  return {
    uEstimate: uEst, uEstimateSigma: sigma, uRatio, uRatioCorrected: uCorr, uAbsolute: uAbs,
    qDefect: qD, qSound: qS, contrastK: contrast,
    spot: contrast < 0 ? 'cold' : 'warm', heatFlow: qS > 0 ? 'inward' : 'outward',
    warnings, confidence: scanConfidence(warnings),
  };
}

// ── Weather ──────────────────────────────────────────────────────────────────
type WeatherSetpoint = { degreeHours: Record<string, number>; excessHumidityGh: number };
type WeatherSchedule = { label: string; hours: number; solarKwhM2: Record<string, number>; setpoints: Record<string, WeatherSetpoint> };
const WEATHER_SCHEDULES = (WEATHER as unknown as { schedules: Record<string, WeatherSchedule> }).schedules;
export const WEATHER_SOURCE = (WEATHER as unknown as { source: { station: string; dataset: string; credit: string } }).source;
export const SCHEDULE_LABELS: Record<Schedule, string> = {
  office: WEATHER_SCHEDULES.office.label,
  '24x7': WEATHER_SCHEDULES['24x7'].label,
};

function setpointValue(sched: WeatherSchedule, setpoint: number, get: (x: WeatherSetpoint) => number): number {
  const sp = Math.min(SETPOINT_MAX, Math.max(SETPOINT_MIN, setpoint));
  const lo = Math.floor(sp);
  const hi = Math.min(SETPOINT_MAX, lo + 1);
  const vLo = get(sched.setpoints[String(lo)]);
  if (hi === lo) return vLo;
  const vHi = get(sched.setpoints[String(hi)]);
  return vLo + (vHi - vLo) * (sp - lo);
}

export function surfaceKey(defectType: string, orientation: string): string {
  if (AIR_TEMPERATURE_CLASSES.includes(defectType)) return 'air';
  if (orientation === 'Roof' || defectType === 'Uninsulated Roof') return 'Roof';
  return FACADES.includes(orientation) ? orientation : 'air';
}

function surfaceSolar(sched: WeatherSchedule, orientation: string): number {
  const sol = sched.solarKwhM2;
  if (orientation in sol) return sol[orientation];
  return FACADES.reduce((s, f) => s + sol[f], 0) / FACADES.length;
}

export interface DefectClimate { deltaT: number; coolingHours: number; humidityDelta: number; solarIrradiance: number }

export function defectClimate(
  defectType: string, orientation: string, schedule: Schedule, setpoint: number,
  humidityScale: number, solarScale: number
): DefectClimate {
  const sched = WEATHER_SCHEDULES[schedule];
  if (!sched) throw new Error(`Unknown schedule "${schedule}"`);
  const hours = sched.hours;
  const key = surfaceKey(defectType, orientation);
  const dh = setpointValue(sched, setpoint, x => x.degreeHours[key]);
  const gh = setpointValue(sched, setpoint, x => x.excessHumidityGh);
  return {
    deltaT: dh / hours,
    coolingHours: hours,
    humidityDelta: (gh / hours) * humidityScale,
    solarIrradiance: surfaceSolar(sched, orientation) * solarScale,
  };
}

export const annualKwh = (qKw: number, hours: number, cop: number) => (qKw * hours) / cop;
export const co2Tonnes = (kwh: number) => (kwh * GRID_EMISSION_FACTOR) / 1000;
export const paybackMonths = (capex: number, savings: number) =>
  savings > 0 ? (capex / savings) * 12 : Infinity;
/** [low, high] payback months if savings are ± SAVINGS_UNCERTAINTY. */
export const paybackBand = (capex: number, savings: number): [number, number] => [
  paybackMonths(capex, savings * (1 + SAVINGS_UNCERTAINTY)),
  paybackMonths(capex, savings * (1 - SAVINGS_UNCERTAINTY)),
];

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
  solarIrradiance: number;   // kWh/m² on the surface in cooled hours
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
  accessOverhead: number;
  paybackMonths: number;   // Infinity if nothing is saved
  npv5: number;
  npvLife: number;
  lifeYears: number;
  co2SavedT: number;
  economic: boolean;       // lifetime NPV > 0
}

export interface Anomaly extends AnomalyInput {
  scanResult: ScanEstimate;  // U from the drone scan (ratio method) + flight warnings
  // climate from the weather file (deltaT from AnomalyInput stays the drone scan-time ΔT)
  effectiveDeltaT: number;   // degree-hours / hours for this surface, °C
  coolingHours: number;      // hours in the schedule
  humidityDelta: number;     // mean excess humidity, g/kg
  solarIrradiance: number;   // kWh/m² on the surface in cooled hours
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
  inPackage: boolean;
  paybackLow: number;        // savings +20%
  paybackHigh: number;       // savings -20%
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
  paybackLow: number;
  paybackHigh: number;
  priority: Priority;
  priorityRange: Priority[];  // priorities across the ± band
  severity: Severity;
  notEconomic: boolean;
  inPlan: boolean;
  inPackage: boolean;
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
  // headline: recommended package (funded defects with payback <= PACKAGE_MAX_MONTHS)
  packageCount: number;
  totalRetrofitCostInr: number;
  totalAnnualSavingsInr: number;
  totalAnnualKwhSaved: number;
  simplePaybackMonths: number; // Infinity if nothing is saved
  paybackLowMonths: number;
  paybackHighMonths: number;
  fiveYearNpvInr: number;
  totalCarbonReductionTons: number;
  // every funded defect
  allTotals: { count: number; capex: number; savings: number; paybackMonths: number; fiveYearNpvInr: number; co2T: number };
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
    SOLAR_MODE_BY_CLASS[d.defectType], p.shgcImprovement, d.areaM2, d.solarIrradiance, uPost
  );
  const kwhSaved = annualKwh(qSaved + latentSaved, d.coolingHours, d.cop) + solarSaved / d.cop;
  const inrSaved = kwhSaved * d.tariff;
  const costPerM2 = productCostPerM2(p);
  const overhead = accessOverheadFor(d.orientation, accessOverhead);
  const capex = costPerM2 * d.areaM2 * (1 + overhead);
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
    accessOverhead: overhead,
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
    const [low, high] = paybackBand(a.chosen.capex, a.chosen.inrSaved);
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
      paybackLow: low,
      paybackHigh: high,
      priority: a.priority,
      priorityRange: [...new Set([priorityFromPayback(low), priorityFromPayback(high)])].sort(),
      severity: a.severity,
      notEconomic: a.notEconomic,
      inPlan,
      inPackage: inPlan && a.chosen.paybackMonths <= PACKAGE_MAX_MONTHS,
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
    const clim = defectClimate(
      input.category, input.facadeOrientation, params.schedule, params.tInside,
      params.humidityScale, params.solarScale
    );
    const d: DefectInput = {
      id: input.id,
      defectType: input.category,
      areaM2: input.areaM2 * scaleFactor,
      uSpecified: input.specifiedU,
      uMeasured: input.degradedU,
      deltaT: clim.deltaT,
      coolingHours: clim.coolingHours,
      cop: params.chillerCop,
      tariff: params.electricityTariff,
      orientation: input.facadeOrientation,
      humidityDelta: clim.humidityDelta,
      solarIrradiance: clim.solarIrradiance,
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
    const sc = input.scan;
    const scanResult = estimateUFromScan(
      input.specifiedU, sc.tSurfaceDefect, sc.tSurfaceSound, sc.tInside, sc.tOutside, sc.tSky,
      sc.windMs, input.facadeOrientation, sc.hoursAfterSunset, sc.wet
    );
    return {
      ...input,
      scanResult,
      areaM2: d.areaM2,
      effectiveDeltaT: d.deltaT,
      coolingHours: d.coolingHours,
      humidityDelta: d.humidityDelta,
      solarIrradiance: d.solarIrradiance,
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
      inPackage: false,
      paybackLow: paybackBand(chosen.capex, chosen.inrSaved)[0],
      paybackHigh: paybackBand(chosen.capex, chosen.inrSaved)[1],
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
    a.inPackage = row.inPackage;
  }

  const funded = plan.filter(r => r.inPlan);
  const pkg = plan.filter(r => r.inPackage);
  const capex = pkg.reduce((s, r) => s + r.capex, 0);
  const savings = pkg.reduce((s, r) => s + r.inrSaved, 0);
  const allCapex = funded.reduce((s, r) => s + r.capex, 0);
  const allSavings = funded.reduce((s, r) => s + r.inrSaved, 0);
  const [pbLow, pbHigh] = paybackBand(capex, savings);

  // 5-year cash flow on the recommended package (tariff escalates, NPV discounts)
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
    packageCount: pkg.length,
    totalRetrofitCostInr: capex,
    totalAnnualSavingsInr: savings,
    totalAnnualKwhSaved: pkg.reduce((s, r) => s + r.kwhSaved, 0),
    simplePaybackMonths: paybackMonths(capex, savings),
    paybackLowMonths: pbLow,
    paybackHighMonths: pbHigh,
    fiveYearNpvInr: npv(capex, savings, NPV_SHORT_YEARS, esc, disc),
    totalCarbonReductionTons: pkg.reduce((s, r) => s + r.co2SavedT, 0),
    allTotals: {
      count: funded.length,
      capex: allCapex,
      savings: allSavings,
      paybackMonths: paybackMonths(allCapex, allSavings),
      fiveYearNpvInr: npv(allCapex, allSavings, NPV_SHORT_YEARS, esc, disc),
      co2T: funded.reduce((s, r) => s + r.co2SavedT, 0),
    },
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
    "schedule": "${params.schedule}",
    "t_inside_setpoint_c": ${params.tInside},
    "weather": ${JSON.stringify(WEATHER_SOURCE.station + ' ' + WEATHER_SOURCE.dataset)},
    "tariff_inr_per_kwh": ${params.electricityTariff},
    "tariff_escalation_rate": ${params.tariffEscalationRate},
    "discount_rate": ${params.discountRate},
    "facade_access_overhead": ${params.accessOverhead},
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
        "effective_delta_t": ${r2(a.effectiveDeltaT)},
        "cooling_hours": ${a.coolingHours},
        "heat_gain_kw": ${r2(a.heatGainKw)},
        "severity": "${a.severity}",
        "retrofit_product": ${JSON.stringify(a.retrofitProductName)},
        "retrofit_cost_inr": ${Math.round(a.retrofitCostInr)},
        "annual_savings_inr": ${Math.round(a.annualSavingsInr)},
        "payback_months": ${isFinite(a.simplePaybackMonths) ? r2(a.simplePaybackMonths) : 'float("inf")'},
        "priority": "${a.priority}",
        "plan_rank": ${a.planRank},
        "in_package": ${a.inPackage ? 'True' : 'False'}
    }`).join(',\n')}
]

df = pd.DataFrame(anomalies_data).sort_values("plan_rank")
print("--- JOULESCAN RETROFIT PLAN ---")
print(df[["plan_rank", "id", "category", "heat_gain_kw", "retrofit_cost_inr", "annual_savings_inr", "payback_months", "priority"]])

pkg = df[df["in_package"]]
total_capex = pkg["retrofit_cost_inr"].sum()
total_savings_y1 = pkg["annual_savings_inr"].sum()
print(f"\\nRecommended package: {len(pkg)} of {len(df)} defects (payback <= ${PACKAGE_MAX_MONTHS} months)")
print(f"Total Retrofit Cost: ₹{total_capex:,.0f}")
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
  const deltaTs = anomalies.map(a => r2(a.effectiveDeltaT)).join('; ');
  const kwhSaved = anomalies.map(a => Math.round(a.chosen.kwhSaved)).join('; ');
  const capex = anomalies.map(a => Math.round(a.retrofitCostInr)).join('; ');
  const inPkg = anomalies.map(a => (a.inPackage ? 1 : 0)).join('; ');

  return `% JouleScan Layer 2 Retrofit Intelligence Engine
% Exported dashboard state. Numbers follow joulescan_physics.py (rule-based).
clear; clc;

% Schedule: ${params.schedule}, setpoint ${params.tInside} C, weather ${WEATHER_SOURCE.station} ${WEATHER_SOURCE.dataset}
tariff_base = ${params.electricityTariff};
escalation_rate = ${params.tariffEscalationRate};
discount_rate = ${params.discountRate};

% Hotspot vectors [${anomalies.map(a => a.id).join(', ')}]
A = [${areas}];              % m^2
delta_U = [${deltaUs}];      % W/m^2K, measured - specified
delta_T = [${deltaTs}];      % C, effective (degree-hours / hours, weather file)
kWh_saved = [${kwhSaved}];   % kWh/yr, chosen product (conduction + humid air + sun)
Capex = [${capex}];          % INR, chosen product incl. access overhead
In_package = logical([${inPkg}]); % payback <= ${PACKAGE_MAX_MONTHS} months

Q_sensible_kw = (delta_U .* A .* delta_T) ./ 1000;

Years = 1:5;
Savings = sum(kWh_saved(In_package)) * tariff_base * (1 + escalation_rate).^(Years - 1);
Total_Capex = sum(Capex(In_package));
NPV5 = -Total_Capex + sum(Savings ./ (1 + discount_rate).^Years);

fprintf('Sensible envelope heat gain (all hotspots): %.2f kW\\n', sum(Q_sensible_kw));
fprintf('Recommended package: %d of %d defects\\n', sum(In_package), numel(In_package));
fprintf('Total Retrofit Capex: INR %.2f Lakhs\\n', Total_Capex / 1e5);
fprintf('Year 1 Savings: INR %.2f Lakhs\\n', Savings(1) / 1e5);
fprintf('Simple Payback: %.1f Months\\n', (Total_Capex / Savings(1)) * 12);
fprintf('5-Year NPV: INR %.2f Lakhs\\n', NPV5 / 1e5);
`;
}
