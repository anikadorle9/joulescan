export interface Anomaly {
  id: string;
  code: string;
  title: string;
  category: string;
  severity: 'Critical' | 'High' | 'Medium' | 'Low';
  severityScore: number;
  facadeOrientation: 'North' | 'South' | 'East' | 'West' | 'Roof' | 'Entrance';
  floorLevel: string;
  gps: {
    lat: number;
    lng: number;
    elevationM: number;
  };
  // 3D coordinates for Three.js model
  model3D: {
    x: number;
    y: number;
    z: number;
  };
  areaM2: number;
  specifiedU: number;    // W/m²·K
  degradedU: number;     // W/m²·K
  deltaT: number;        // °C (default 19°C)
  deltaU: number;        // W/m²·K (degradedU - specifiedU)
  baseHeatGainKw: number; // Q = deltaU * area * deltaT / 1000
  matchedRetrofitId: string;
  retrofitProductName: string;
  retrofitBrand: string;
  retrofitCostInr: number;
  annualSavingsKwh: number;
  annualSavingsInr: number;
  simplePaybackMonths: number;
  carbonReductionTonsPerYear: number;
  description: string;
}

export const INITIAL_ANOMALIES: Anomaly[] = [
  {
    id: "ANOM-01",
    code: "HOTSPOT-N79",
    title: "North Vision Window Perimeter Seal Breakdown",
    category: "Window Seal",
    severity: "Critical",
    severityScore: 94,
    facadeOrientation: "North",
    floorLevel: "Floors 7–9",
    gps: { lat: 19.13342, lng: 72.91331, elevationM: 32.5 },
    model3D: { x: 0, y: 7.5, z: 5.1 },
    areaM2: 180,
    specifiedU: 2.8,
    degradedU: 4.5,
    deltaT: 19,
    deltaU: 1.7,
    baseHeatGainKw: 5.814, // 1.7 * 180 * 19 = 5,814 W = 5.814 kW
    matchedRetrofitId: "RET-01",
    retrofitProductName: "DOWSIL™ 795 Structural Glazing Sealant + Heavy EPDM Extrusions",
    retrofitBrand: "Dow Corning / DuPont India",
    retrofitCostInr: 420000,
    annualSavingsKwh: 36240,
    annualSavingsInr: 398640,
    simplePaybackMonths: 12.6,
    carbonReductionTonsPerYear: 29.7,
    description: "Desiccant saturation and failed perimeter elastomeric silicone seals allow direct moisture and ambient sensible heat convection into double-glazed perimeter cavity."
  },
  {
    id: "ANOM-02",
    code: "HOTSPOT-W56",
    title: "Cantilever Floor Slab Structural Thermal Bridge",
    category: "Thermal Bridge",
    severity: "High",
    severityScore: 86,
    facadeOrientation: "West",
    floorLevel: "Floors 5–6",
    gps: { lat: 19.13378, lng: 72.91365, elevationM: 22.0 },
    model3D: { x: -5.1, y: 5.5, z: 0 },
    areaM2: 120,
    specifiedU: 0.6,
    degradedU: 3.0,
    deltaT: 19,
    deltaU: 2.4,
    baseHeatGainKw: 5.472, // 2.4 * 120 * 19 = 5,472 W
    matchedRetrofitId: "RET-02",
    retrofitProductName: "Spaceloft® Aerogel Structural Thermal Break Blanket (10mm)",
    retrofitBrand: "Aspen Aerogels India",
    retrofitCostInr: 540000,
    annualSavingsKwh: 34100,
    annualSavingsInr: 375100,
    simplePaybackMonths: 17.3,
    carbonReductionTonsPerYear: 28.0,
    description: "Continuous reinforced concrete floor slab cantilever penetrates exterior façade envelope with zero thermal break, conducting severe western afternoon solar radiation directly into ceiling plenum."
  },
  {
    id: "ANOM-03",
    code: "HOTSPOT-E01",
    title: "Ground Atrium Curtain Wall & Sliding Door Infiltration",
    category: "Air Infiltration",
    severity: "Critical",
    severityScore: 91,
    facadeOrientation: "Entrance",
    floorLevel: "Ground Floor",
    gps: { lat: 19.13295, lng: 72.91305, elevationM: 2.5 },
    model3D: { x: 0, y: 1.2, z: 5.2 },
    areaM2: 95,
    specifiedU: 1.5,
    degradedU: 4.2,
    deltaT: 19,
    deltaU: 2.7,
    baseHeatGainKw: 4.873, // 2.7 * 95 * 19 = 4,873.5 W
    matchedRetrofitId: "RET-03",
    retrofitProductName: "EnerSEAL Pro Automated Air Infiltration Curtains & Brush Seals",
    retrofitBrand: "Tremco CPG India",
    retrofitCostInr: 310000,
    annualSavingsKwh: 30370,
    annualSavingsInr: 334070,
    simplePaybackMonths: 11.1,
    carbonReductionTonsPerYear: 24.9,
    description: "Positive pressure differential in lobby forces continuous escape of conditioned air through degraded automatic sliding door perimeters and unsealed mullion bottom plates."
  },
  {
    id: "ANOM-04",
    code: "HOTSPOT-S34",
    title: "South Spandrel Panel Insulation Discontinuity",
    category: "Insulation Gap",
    severity: "High",
    severityScore: 82,
    facadeOrientation: "South",
    floorLevel: "Floors 3–4",
    gps: { lat: 19.13280, lng: 72.91345, elevationM: 14.5 },
    model3D: { x: 0, y: 3.8, z: -5.1 },
    areaM2: 210,
    specifiedU: 0.8,
    degradedU: 2.1,
    deltaT: 19,
    deltaU: 1.3,
    baseHeatGainKw: 5.187, // 1.3 * 210 * 19 = 5,187 W
    matchedRetrofitId: "RET-04",
    retrofitProductName: "Conrock 60 High-Density Non-Combustible Mineral Wool Board",
    retrofitBrand: "ROXUL ROCKWOOL India",
    retrofitCostInr: 480000,
    annualSavingsKwh: 32330,
    annualSavingsInr: 355630,
    simplePaybackMonths: 16.2,
    carbonReductionTonsPerYear: 26.5,
    description: "Mineral wool batts behind decorative ACP panels have slumped due to humidity, leaving 35% of spandrel backing uninsulated against harsh southern solar exposure."
  },
  {
    id: "ANOM-05",
    code: "HOTSPOT-W89",
    title: "West Vision Glazing Solar Coating Depletion & SHGC Rise",
    category: "Glazing Degradation",
    severity: "Critical",
    severityScore: 96,
    facadeOrientation: "West",
    floorLevel: "Floors 8–10",
    gps: { lat: 19.13360, lng: 72.91315, elevationM: 36.0 },
    model3D: { x: -5.1, y: 8.8, z: 0 },
    areaM2: 320,
    specifiedU: 2.2,
    degradedU: 3.45,
    deltaT: 19,
    deltaU: 1.25,
    baseHeatGainKw: 7.600, // 1.25 * 320 * 19 = 7,600 W
    matchedRetrofitId: "RET-05",
    retrofitProductName: "3M™ Sun Control Prestige 70 Optical Multi-Layer Solar Film",
    retrofitBrand: "3M India Commercial Solutions",
    retrofitCostInr: 680000,
    annualSavingsKwh: 47360,
    annualSavingsInr: 520960,
    simplePaybackMonths: 15.7,
    carbonReductionTonsPerYear: 38.8,
    description: "Surface pyrolytic coating weathered by particulate abrasion and UV radiation; Solar Heat Gain Coefficient (SHGC) climbed from specified 0.28 to measured 0.52."
  },
  {
    id: "ANOM-06",
    code: "HOTSPOT-E78",
    title: "East Parapet Thermal Joint Moisture Ingress",
    category: "Moisture Ingress",
    severity: "Medium",
    severityScore: 68,
    facadeOrientation: "East",
    floorLevel: "Floor 10 / Parapet",
    gps: { lat: 19.13402, lng: 72.91380, elevationM: 40.0 },
    model3D: { x: 5.1, y: 10.2, z: 0 },
    areaM2: 65,
    specifiedU: 1.2,
    degradedU: 2.9,
    deltaT: 19,
    deltaU: 1.7,
    baseHeatGainKw: 2.099, // 1.7 * 65 * 19 = 2,099.5 W
    matchedRetrofitId: "RET-06",
    retrofitProductName: "SikaTop® Seal-107 Elastic Cementitious Polymer Coating",
    retrofitBrand: "Sika India Pvt Ltd",
    retrofitCostInr: 180000,
    annualSavingsKwh: 13080,
    annualSavingsInr: 143880,
    simplePaybackMonths: 15.0,
    carbonReductionTonsPerYear: 10.7,
    description: "Thermal movement cracked parapet masonry joints; water retention creates an evaporative thermal anomaly during early morning followed by high afternoon thermal conductance."
  },
  {
    id: "ANOM-07",
    code: "HOTSPOT-ROOF",
    title: "Terrace RCC Slab Uninsulated High-Solar Radiator",
    category: "Uninsulated Roof",
    severity: "Critical",
    severityScore: 92,
    facadeOrientation: "Roof",
    floorLevel: "Terrace Slab",
    gps: { lat: 19.13350, lng: 72.91350, elevationM: 42.0 },
    model3D: { x: 0, y: 11.2, z: 0 },
    areaM2: 550,
    specifiedU: 0.9,
    degradedU: 1.8,
    deltaT: 19,
    deltaU: 0.9,
    baseHeatGainKw: 9.405, // 0.9 * 550 * 19 = 9,405 W
    matchedRetrofitId: "RET-07",
    retrofitProductName: "Dr. Fixit Newcoat Cool High-SRI (>105) Elastomeric Thermal Shield",
    retrofitBrand: "Pidilite Industries / Dr. Fixit",
    retrofitCostInr: 450000,
    annualSavingsKwh: 58600,
    annualSavingsInr: 644600,
    simplePaybackMonths: 8.4,
    carbonReductionTonsPerYear: 48.0,
    description: "Exposed flat concrete terrace with dark weathering patina. Solar reflectance dropped to <0.22, causing concrete core to soak 65°C daytime heat and discharge into 10th-floor chiller coils through midnight."
  },
  {
    id: "ANOM-08",
    code: "HOTSPOT-NE3",
    title: "North-East Structural Column & Mullion Anchor Thermal Bridge",
    category: "Thermal Bridge",
    severity: "Low",
    severityScore: 54,
    facadeOrientation: "East",
    floorLevel: "Floor 3 Corner",
    gps: { lat: 19.13318, lng: 72.91392, elevationM: 11.0 },
    model3D: { x: 5.1, y: 3.2, z: 5.1 },
    areaM2: 45,
    specifiedU: 1.1,
    degradedU: 2.8,
    deltaT: 19,
    deltaU: 1.7,
    baseHeatGainKw: 1.453, // 1.7 * 45 * 19 = 1,453.5 W
    matchedRetrofitId: "RET-08",
    retrofitProductName: "Armaflex® Class O Elastomeric Thermal Decoupling Tape",
    retrofitBrand: "Armacell India",
    retrofitCostInr: 180000,
    annualSavingsKwh: 9050,
    annualSavingsInr: 99550,
    simplePaybackMonths: 21.7,
    carbonReductionTonsPerYear: 7.4,
    description: "Mild thermal bridge at secondary structural bracket attachment points on the corner column junction."
  }
];

// Baseline Totals
// Total Retrofit Cost: 4.2 + 5.4 + 3.1 + 4.8 + 6.8 + 1.8 + 4.5 + 1.8 = 32.4 Lakhs (₹32,40,000)
// Total Annual Energy Savings: 3.98 + 3.75 + 3.34 + 3.55 + 5.21 + 1.44 + 6.45 + 0.99 ≈ ₹20,20,000 (₹20.2 Lakhs)
// Simple Payback: 32.4 / 20.2 = 1.604 yrs = 19.25 Months (≈ 19 Months)
// 5-Year Cumulative Net Savings: ~₹77.0 Lakhs (accounting for 11% tariff escalation)
