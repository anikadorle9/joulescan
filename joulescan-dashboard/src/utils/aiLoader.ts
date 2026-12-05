/**
 * aiLoader.ts
 * Loads /ai_predictions.json written by bake_predictions.py.
 *
 * The dashboard's displayed numbers come from utils/engine.ts (which mirrors
 * joulescan_physics.py). This file only provides model metadata (honest
 * metrics of the ML surrogates) and the baked ML estimates for reference.
 */

export interface ClassifierInfo {
  accuracy: number;
  majority_baseline_accuracy: number;
  majority_class: string;
  macro_f1: number;
  cv_macro_f1: number;
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>;
}

export interface ModelInfo {
  trained_on: string;
  n_rows: number;
  n_test: number;
  features: string[];
  priority: ClassifierInfo;
  severity: ClassifierInfo;
  regression_r2: Record<string, number>;
  regression_mean_r2: number;
}

export interface AIAlternative {
  productId: string;
  product: string;
  capexInr: number;
  annualSavingsInr: number;
  paybackMonths: number | null;
  npv5YrInr: number;
  npvLifeInr: number;
  economic: boolean;
}

export interface AIPrediction {
  id: string;
  code: string;
  category: string;
  priority: string;
  severity: string;
  notEconomic: boolean;
  areaM2: number;
  deltaU: number;
  heatGainKw: number;
  annualEnergyWasteKwh: number;
  annualWasteInr: number;
  annualEnergySavedKwh: number;
  annualSavingsInr: number;
  paybackMonths: number | null;
  npv5YrInr: number;
  npvLifeInr: number;
  co2eReductionT: number;
  retrofitProductId: string;
  retrofitProduct: string;
  retrofitBrand: string;
  retrofitCostInr: number;
  costPerM2: number;
  postRetrofitU: number;
  lifespan: number;
  alternatives: AIAlternative[];
  ml_estimates: Record<string, string | number | null>;
}

export interface AIPortfolio {
  scope: string;
  packageDefects: number;
  paybackLowMonths: number | null;
  paybackHighMonths: number | null;
  allDefects: { count: number; capexInr: number; annualSavingsInr: number; simplePaybackMonths: number | null; npv5YrInr: number; co2eReductionTPerYear: number };
  totalRetrofitCapexInr: number;
  annualSavingsInr: number;
  annualKwhSaved: number;
  simplePaybackMonths: number | null;
  npv5YrInr: number;
  co2eReductionTPerYear: number;
  totalHeatGainKw: number;
}

export interface AIPlanRow {
  rank: number;
  id: string;
  defectType: string;
  product: string;
  capexInr: number;
  annualSavingsInr: number;
  paybackMonths: number | null;
  paybackLowMonths: number | null;
  paybackHighMonths: number | null;
  priority: string;
  priorityRange: string[];
  severity: string;
  notEconomic: boolean;
  inPackage: boolean;
  cumulativeCapexInr: number | null;
  cumulativeSavingsInr: number | null;
}

export interface SensitivityPoint {
  schedule: string;
  setpoint: number;
  effectiveDeltaT: number;
  tariff: number;
  area: number;
  heatGainKw: number;
  annualSavingsInr: number;
  retrofitCostInr: number;
  paybackMonths: number | null;
  npv5YrInr: number;
  priority: string;
  severity: string;
  retrofitProduct: string;
  mlPriority: string;
}

export interface AssumptionRow {
  item: string;
  value: string;
  source: string;
}

export interface AIPayload {
  generated_at: string;
  source_of_truth: string;
  model_info: ModelInfo;
  assumptions: Record<string, unknown>;
  assumptions_table: AssumptionRow[];
  building: Record<string, unknown>;
  portfolio: AIPortfolio;
  retrofit_plan: AIPlanRow[];
  anomaly_predictions: Record<string, AIPrediction>;
  sensitivity_grid: SensitivityPoint[];
}

let _cache: AIPayload | null = null;

export async function loadAIPredictions(): Promise<AIPayload | null> {
  if (_cache) return _cache;
  try {
    const res = await fetch('/ai_predictions.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    _cache = (await res.json()) as AIPayload;
    return _cache;
  } catch (e) {
    console.warn('[JouleScan] ai_predictions.json not found — model metrics unavailable.', e);
    return null;
  }
}

/**
 * Nearest sensitivity-grid point for a schedule, setpoint, tariff and area
 * (Euclidean distance on normalized axes within the schedule).
 */
export function getSensitivityPrediction(
  grid: SensitivityPoint[],
  schedule: string,
  setpoint: number,
  tariff: number,
  area: number
): SensitivityPoint | null {
  const pts = (grid ?? []).filter(p => p.schedule === schedule);
  if (pts.length === 0) return null;
  const norm = (v: number, min: number, max: number) => (v - min) / (max - min);
  let best = pts[0];
  let bestDist = Infinity;
  for (const pt of pts) {
    const d = Math.hypot(
      norm(pt.setpoint, 22, 26) - norm(setpoint, 22, 26),
      norm(pt.tariff, 8, 16) - norm(tariff, 8, 16),
      norm(pt.area, 50, 500) - norm(area, 50, 500)
    );
    if (d < bestDist) { bestDist = d; best = pt; }
  }
  return best;
}
