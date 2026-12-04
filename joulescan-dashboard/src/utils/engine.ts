import { type Anomaly, INITIAL_ANOMALIES } from '../data/anomalies';

export interface BuildingParams {
  facadeAreaSqFt: number; // default 60,000 sq ft
  glazingType: string;
  chillerCop: number;     // default 3.5
  coolingHours: number;   // default 3,000 hrs/year
  tInside: number;        // default 23°C (BMS Setpoint)
  tOutside: number;       // default 42°C (Peak design) or user dynamic
  deltaT: number;         // default 19°C (tOutside - tInside)
  electricityTariff: number; // default ₹11.0 / kWh
  tariffEscalationRate: number; // default 0.11 (11% annually)
  discountRate: number;   // default 0.08 (8% cost of capital)
}

export interface EngineResults {
  anomalies: Anomaly[];
  totalHeatGainKw: number;
  totalAnnualKwhLoss: number;
  totalRetrofitCostInr: number;
  totalAnnualSavingsInr: number;
  simplePaybackMonths: number;
  fiveYearCashFlow: {
    year: number;
    cashflow: number;
    cumulative: number;
    tariff: number;
  }[];
  fiveYearNetSavingsInr: number;
  fiveYearNpvInr: number;
  totalCarbonReductionTons: number;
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
  tariffEscalationRate: 0.11, // 11%
  discountRate: 0.08
};

/**
 * Calculates physics-to-rupee impacts based on user baseline inputs and sensitivity toggles
 */
export function calculateEngine(params: BuildingParams): EngineResults {
  const effectiveDeltaT = params.deltaT;
  const scaleFactor = params.facadeAreaSqFt / 60000;

  // Recalculate each anomaly
  const calculatedAnomalies = INITIAL_ANOMALIES.map(anom => {
    // Area scaled if building size changes
    const currentArea = anom.areaM2 * scaleFactor;
    
    // Q = deltaU * area * deltaT (in Watts -> convert to kW)
    const heatGainKw = (anom.deltaU * currentArea * effectiveDeltaT) / 1000;
    
    // Chiller electrical kW = heatGainKw / COP
    // Annual kWh cooling = (heatGainKw / COP) * coolingHours * seasonal solar factor
    // For north window: 5.814 kW / 3.5 * 3000 * seasonal load factor ≈ 36,240 kWh
    const seasonalFactor = anom.facadeOrientation === 'Roof' ? 2.1 :
                           anom.facadeOrientation === 'West' ? 1.8 :
                           anom.facadeOrientation === 'South' ? 1.45 :
                           anom.facadeOrientation === 'North' ? 1.25 : 1.35;
                           
    const annualKwhLoss = (heatGainKw / params.chillerCop) * params.coolingHours * seasonalFactor;
    const annualSavingsInr = annualKwhLoss * params.electricityTariff;
    const retrofitCost = anom.retrofitCostInr * (0.8 + 0.2 * scaleFactor);
    const paybackMonths = annualSavingsInr > 0 ? (retrofitCost / annualSavingsInr) * 12 : 0;
    const carbonTons = (annualKwhLoss * 0.82) / 1000; // 0.82 kg CO2/kWh Indian Grid emission factor

    return {
      ...anom,
      areaM2: Math.round(currentArea * 10) / 10,
      deltaT: effectiveDeltaT,
      baseHeatGainKw: Math.round(heatGainKw * 1000) / 1000,
      annualSavingsKwh: Math.round(annualKwhLoss),
      annualSavingsInr: Math.round(annualSavingsInr),
      retrofitCostInr: Math.round(retrofitCost),
      simplePaybackMonths: Math.round(paybackMonths * 10) / 10,
      carbonReductionTonsPerYear: Math.round(carbonTons * 10) / 10
    };
  });

  const totalHeatGainKw = calculatedAnomalies.reduce((acc, a) => acc + a.baseHeatGainKw, 0);
  const totalAnnualKwhLoss = calculatedAnomalies.reduce((acc, a) => acc + a.annualSavingsKwh, 0);
  const totalRetrofitCostInr = calculatedAnomalies.reduce((acc, a) => acc + a.retrofitCostInr, 0);
  const totalAnnualSavingsInr = calculatedAnomalies.reduce((acc, a) => acc + a.annualSavingsInr, 0);
  const totalCarbonReductionTons = calculatedAnomalies.reduce((acc, a) => acc + a.carbonReductionTonsPerYear, 0);

  const simplePaybackMonths = totalAnnualSavingsInr > 0 
    ? Math.round((totalRetrofitCostInr / totalAnnualSavingsInr) * 12 * 10) / 10 
    : 0;

  // 5-Year Cash Flow Projection with Escalating Tariff
  const fiveYearCashFlow: EngineResults['fiveYearCashFlow'] = [];
  let cumulative = -totalRetrofitCostInr;
  let npv = -totalRetrofitCostInr;

  // Year 0 (Capex Outlay)
  fiveYearCashFlow.push({
    year: 0,
    cashflow: -totalRetrofitCostInr,
    cumulative: -totalRetrofitCostInr,
    tariff: params.electricityTariff
  });

  for (let year = 1; year <= 5; year++) {
    const tariffThisYear = params.electricityTariff * Math.pow(1 + params.tariffEscalationRate, year - 1);
    const savingsThisYear = totalAnnualKwhLoss * tariffThisYear;
    cumulative += savingsThisYear;
    npv += savingsThisYear / Math.pow(1 + params.discountRate, year);

    fiveYearCashFlow.push({
      year,
      cashflow: Math.round(savingsThisYear),
      cumulative: Math.round(cumulative),
      tariff: Math.round(tariffThisYear * 100) / 100
    });
  }

  return {
    anomalies: calculatedAnomalies,
    totalHeatGainKw: Math.round(totalHeatGainKw * 100) / 100,
    totalAnnualKwhLoss: Math.round(totalAnnualKwhLoss),
    totalRetrofitCostInr: Math.round(totalRetrofitCostInr),
    totalAnnualSavingsInr: Math.round(totalAnnualSavingsInr),
    simplePaybackMonths,
    fiveYearCashFlow,
    fiveYearNetSavingsInr: Math.round(cumulative),
    fiveYearNpvInr: Math.round(npv),
    totalCarbonReductionTons: Math.round(totalCarbonReductionTons * 10) / 10
  };
}

/**
 * Format currency in Indian Lakhs / Crores
 */
export function formatInr(val: number): string {
  if (Math.abs(val) >= 10000000) {
    return `₹${(val / 10000000).toFixed(2)} Cr`;
  }
  if (Math.abs(val) >= 100000) {
    return `₹${(val / 100000).toFixed(1)}L`;
  }
  return `₹${val.toLocaleString('en-IN')}`;
}

/**
 * Clean Data Exporter for Python
 */
export function generatePythonScript(params: BuildingParams, anomalies: Anomaly[]): string {
  return `# JouleScan Layer 2 Retrofit Intelligence Engine
# Auto-generated clean simulation data for Python (pandas/numpy/scipy)
import pandas as pd
import numpy as np

building_specs = {
    "facade_area_sqft": ${params.facadeAreaSqFt},
    "glazing_type": "${params.glazingType}",
    "chiller_cop": ${params.chillerCop},
    "cooling_hours_annual": ${params.coolingHours},
    "t_inside_setpoint_c": ${params.tInside},
    "delta_t_c": ${params.deltaT},
    "tariff_inr_per_kwh": ${params.electricityTariff},
    "tariff_escalation_rate": ${params.tariffEscalationRate}
}

anomalies_data = [
${anomalies.map(a => `    {
        "id": "${a.id}",
        "category": "${a.category}",
        "orientation": "${a.facadeOrientation}",
        "floor": "${a.floorLevel}",
        "lat": ${a.gps.lat},
        "lng": ${a.gps.lng},
        "area_m2": ${a.areaM2},
        "u_spec": ${a.specifiedU},
        "u_degraded": ${a.degradedU},
        "delta_u": ${a.deltaU},
        "delta_t": ${a.deltaT},
        "heat_gain_kw": ${a.baseHeatGainKw},
        "retrofit_product": "${a.retrofitProductName}",
        "retrofit_cost_inr": ${a.retrofitCostInr},
        "annual_savings_inr": ${a.annualSavingsInr},
        "payback_months": ${a.simplePaybackMonths}
    }`).join(',\n')}
]

df = pd.DataFrame(anomalies_data)
print("--- JOULESCAN ANOMALY SUMMARY ---")
print(df[["id", "category", "area_m2", "heat_gain_kw", "retrofit_cost_inr", "annual_savings_inr", "payback_months"]])

total_capex = df["retrofit_cost_inr"].sum()
total_savings_y1 = df["annual_savings_inr"].sum()
simple_payback = (total_capex / total_savings_y1) * 12

print(f"\\nTotal Retrofit Cost: ₹{total_capex:,.2f}")
print(f"Annual Energy Savings: ₹{total_savings_y1:,.2f}")
print(f"Simple Payback Period: {simple_payback:.1f} months")
`;
}

/**
 * Clean Data Exporter for GNU Octave / MATLAB
 */
export function generateOctaveScript(params: BuildingParams, anomalies: Anomaly[]): string {
  const areas = anomalies.map(a => a.areaM2).join('; ');
  const deltaUs = anomalies.map(a => a.deltaU).join('; ');
  const capex = anomalies.map(a => a.retrofitCostInr).join('; ');
  const deltaT = params.deltaT;
  const cop = params.chillerCop;
  const hours = params.coolingHours;
  const tariff = params.electricityTariff;

  return `% JouleScan Layer 2 Retrofit Intelligence Engine
% Vectorized Simulation Script for GNU Octave / MATLAB
clear; clc;

% Baseline Building Parameters
A_facade_sqft = ${params.facadeAreaSqFt};
COP_chiller = ${cop};
cooling_hours = ${hours};
delta_T = ${deltaT};
tariff_base = ${tariff};
escalation_rate = ${params.tariffEscalationRate};

% Anomaly Vectors: [ANOM-01 to ANOM-08]
% Areas in m^2
A = [${areas}];

% Degraded U-value Delta (W/m^2*K)
delta_U = [${deltaUs}];

% Capex per retrofit in INR
Capex = [${capex}];

% Core Physics Formula: Q = delta_U .* A .* delta_T (Watts -> kW)
Q_kw = (delta_U .* A .* delta_T) ./ 1000;

% Display North Window worked calculation (Hotspot 1)
fprintf('Hotspot 1 (North Window): Area=%.1f m2, delta_U=%.2f, delta_T=%.1f C\\n', A(1), delta_U(1), delta_T);
fprintf('Hotspot 1 Heat Gain Q = %.3f kW\\n\\n', Q_kw(1));

% Total Thermal Heat Gain (kW)
Total_Q_kw = sum(Q_kw);

% 5-Year Cash Flow Matrix Calculation
Years = 1:5;
Tariffs = tariff_base * (1 + escalation_rate).^(Years - 1);
Annual_kWh = (Q_kw ./ COP_chiller) * cooling_hours;
Total_Annual_kWh = sum(Annual_kWh);

Yearly_Savings = Total_Annual_kWh * Tariffs;
Total_Capex = sum(Capex);
Cumulative_Cashflow = cumsum(Yearly_Savings) - Total_Capex;

fprintf('=== JOULESCAN OCTAVE RESULTS ===\\n');
fprintf('Total Retrofit Capex: INR %.2f Lakhs\\n', Total_Capex / 1e5);
fprintf('Year 1 Energy Savings: INR %.2f Lakhs\\n', Yearly_Savings(1) / 1e5);
fprintf('Simple Payback Period: %.1f Months\\n', (Total_Capex / Yearly_Savings(1)) * 12);
fprintf('5-Year Net Savings:    INR %.2f Lakhs\\n', Cumulative_Cashflow(end) / 1e5);
`;
}
