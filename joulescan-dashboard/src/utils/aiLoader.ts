/**
 * aiLoader.ts
 * Loads the pre-baked JouleScan ML predictions from /ai_predictions.json
 * and provides helpers for merging ML outputs into anomaly objects + sensitivity lookups.
 */

export interface AIPrediction {
  id: string;
  code: string;
  priority: string;
  severity: string;
  heatGainKw: number;
  annualEnergyKwh: number;
  annualSavingsInr: number;
  paybackMonths: number;
  npv5YrInr: number;
  co2eReductionT: number;
  retrofitProduct: string;
  retrofitBrand: string;
  retrofitCostInr: number;
  costPerM2: number;
  lifespan: number;
}

export interface SensitivityPoint {
  deltaT: number;
  tariff: number;
  area: number;
  heatGainKw: number;
  annualSavingsInr: number;
  paybackMonths: number;
  npv5YrInr: number;
}

export interface AIPortfolio {
  totalRetrofitCapexInr: number;
  annualSavingsInr: number;
  simplePaybackMonths: number;
  npv5YrInr: number;
  co2eReductionTPerYear: number;
}

export interface AIPayload {
  generated_at: string;
  model_info: {
    priority_accuracy: number;
    severity_accuracy: number;
    regression_mean_r2: number;
  };
  portfolio: AIPortfolio;
  anomaly_predictions: Record<string, AIPrediction>;
  sensitivity_grid: SensitivityPoint[];
}

let _cache: AIPayload | null = null;

export async function loadAIPredictions(): Promise<AIPayload | null> {
  if (_cache) return _cache;
  try {
    const res = await fetch('/ai_predictions.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    _cache = await res.json() as AIPayload;
    return _cache;
  } catch (e) {
    console.warn('[JouleScan] ai_predictions.json not found — using hardcoded fallback.', e);
    return null;
  }
}

/**
 * Find nearest sensitivity grid point for given ΔT, tariff, area.
 * Uses Euclidean distance on normalized axes.
 */
export function getSensitivityPrediction(
  grid: SensitivityPoint[],
  deltaT: number,
  tariff: number,
  area: number
): SensitivityPoint | null {
  if (!grid || grid.length === 0) return null;

  // Normalize ranges: ΔT 5-25, tariff 8-16, area 50-500
  const norm = (v: number, min: number, max: number) => (v - min) / (max - min);
  const nDT = norm(deltaT, 5, 25);
  const nTR = norm(tariff, 8, 16);
  const nAR = norm(area, 50, 500);

  let bestDist = Infinity;
  let best: SensitivityPoint = grid[0];

  for (const pt of grid) {
    const d = Math.sqrt(
      (norm(pt.deltaT, 5, 25) - nDT) ** 2 +
      (norm(pt.tariff, 8, 16) - nTR) ** 2 +
      (norm(pt.area,   50, 500) - nAR) ** 2
    );
    if (d < bestDist) { bestDist = d; best = pt; }
  }

  return best;
}

/**
 * Scale portfolio KPIs linearly when building params change.
 * (tariff and area scaling relative to the baked defaults)
 */
export function scalePortfolio(
  base: AIPortfolio,
  tariff: number,
  escalationRate: number,
  facadeAreaSqFt: number
): AIPortfolio {
  const tariffRatio  = tariff / 11.0;          // default baked at ₹11
  const areaRatio    = facadeAreaSqFt / 60000;  // default baked at 60k sqft

  const annualSavings = base.annualSavingsInr * tariffRatio * areaRatio;
  const capex         = base.totalRetrofitCapexInr * areaRatio;
  const payback       = capex > 0 && annualSavings > 0
                          ? (capex / annualSavings) * 12 : base.simplePaybackMonths;

  // 5-yr NPV with dynamic escalation
  let npv = -capex;
  for (let yr = 1; yr <= 5; yr++) {
    npv += annualSavings * Math.pow(1 + escalationRate, yr - 1);
  }

  return {
    totalRetrofitCapexInr:  Math.round(capex),
    annualSavingsInr:       Math.round(annualSavings),
    simplePaybackMonths:    Math.round(payback * 10) / 10,
    npv5YrInr:              Math.round(npv),
    co2eReductionTPerYear:  Math.round(base.co2eReductionTPerYear * areaRatio * 10) / 10,
  };
}
