/**
 * anomalies.ts - the 8 hotspots found by the drone scan (pilot simulation of an
 * IT-park office tower in the Airoli-Ghansoli corridor, Navi Mumbai: MSEDCL supply area).
 *
 * INPUTS ONLY. Every derived number (heat gain, kWh, Rs, chosen product,
 * capex, payback, priority, severity, CO2) is computed by utils/engine.ts,
 * which mirrors joulescan_physics.py. bake_predictions.py parses this file,
 * so keep entries as plain literals (no expressions).
 *
 * deltaT is the scan-time ΔT; the dashboard applies the building-level ΔT
 * from the controls panel to every hotspot.
 */

export type FacadeOrientation = 'North' | 'South' | 'East' | 'West' | 'Roof' | 'Entrance';

export interface AnomalyInput {
  id: string;
  code: string;
  title: string;
  category: string;      // one of the 7 defect classes in engine.ts DEFECT_CLASSES
  facadeOrientation: FacadeOrientation;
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
  specifiedU: number;    // W/m²·K (design)
  degradedU: number;     // W/m²·K (measured / drone-estimated)
  deltaT: number;        // °C at scan time
  description: string;
}

export const ANOMALY_INPUTS: AnomalyInput[] = [
  {
    id: "ANOM-01",
    code: "HOTSPOT-N79",
    title: "North Vision Window Perimeter Seal Breakdown",
    category: "Window Seal",
    facadeOrientation: "North",
    floorLevel: "Floors 7–9",
    gps: { lat: 19.15502, lng: 72.99901, elevationM: 32.5 },
    model3D: { x: 0, y: 7.5, z: 5.1 },
    areaM2: 180,
    specifiedU: 2.8,
    degradedU: 4.5,
    deltaT: 19,
    description: "Desiccant saturation and failed perimeter elastomeric silicone seals allow direct moisture and ambient sensible heat convection into double-glazed perimeter cavity."
  },
  {
    id: "ANOM-02",
    code: "HOTSPOT-W56",
    title: "Cantilever Floor Slab Structural Thermal Bridge",
    category: "Thermal Bridge",
    facadeOrientation: "West",
    floorLevel: "Floors 5–6",
    gps: { lat: 19.15538, lng: 72.99935, elevationM: 22.0 },
    model3D: { x: -5.1, y: 5.5, z: 0 },
    areaM2: 120,
    specifiedU: 0.6,
    degradedU: 3.0,
    deltaT: 19,
    description: "Continuous reinforced concrete floor slab cantilever penetrates exterior façade envelope with zero thermal break, conducting severe western afternoon solar radiation directly into ceiling plenum."
  },
  {
    id: "ANOM-03",
    code: "HOTSPOT-E01",
    title: "Ground Atrium Curtain Wall & Sliding Door Infiltration",
    category: "Air Infiltration",
    facadeOrientation: "Entrance",
    floorLevel: "Ground Floor",
    gps: { lat: 19.15455, lng: 72.99875, elevationM: 2.5 },
    model3D: { x: 0, y: 1.2, z: 5.2 },
    areaM2: 95,
    specifiedU: 1.5,
    degradedU: 4.2,
    deltaT: 19,
    description: "Positive pressure differential in lobby forces continuous escape of conditioned air through degraded automatic sliding door perimeters and unsealed mullion bottom plates."
  },
  {
    id: "ANOM-04",
    code: "HOTSPOT-S34",
    title: "South Spandrel Panel Insulation Discontinuity",
    category: "Insulation Gap",
    facadeOrientation: "South",
    floorLevel: "Floors 3–4",
    gps: { lat: 19.15440, lng: 72.99915, elevationM: 14.5 },
    model3D: { x: 0, y: 3.8, z: -5.1 },
    areaM2: 210,
    specifiedU: 0.8,
    degradedU: 2.1,
    deltaT: 19,
    description: "Mineral wool batts behind decorative ACP panels have slumped due to humidity, leaving 35% of spandrel backing uninsulated against harsh southern solar exposure."
  },
  {
    id: "ANOM-05",
    code: "HOTSPOT-W89",
    title: "West Vision Glazing Solar Coating Depletion & SHGC Rise",
    category: "Glazing Degradation",
    facadeOrientation: "West",
    floorLevel: "Floors 8–10",
    gps: { lat: 19.15520, lng: 72.99885, elevationM: 36.0 },
    model3D: { x: -5.1, y: 8.8, z: 0 },
    areaM2: 320,
    specifiedU: 2.2,
    degradedU: 3.45,
    deltaT: 19,
    description: "Surface pyrolytic coating weathered by particulate abrasion and UV radiation; Solar Heat Gain Coefficient (SHGC) climbed from specified 0.28 to measured 0.52."
  },
  {
    id: "ANOM-06",
    code: "HOTSPOT-E78",
    title: "East Parapet Thermal Joint Moisture Ingress",
    category: "Moisture Ingress",
    facadeOrientation: "East",
    floorLevel: "Floor 10 / Parapet",
    gps: { lat: 19.15562, lng: 72.99950, elevationM: 40.0 },
    model3D: { x: 5.1, y: 10.2, z: 0 },
    areaM2: 65,
    specifiedU: 1.2,
    degradedU: 2.9,
    deltaT: 19,
    description: "Thermal movement cracked parapet masonry joints; water retention creates an evaporative thermal anomaly during early morning followed by high afternoon thermal conductance."
  },
  {
    id: "ANOM-07",
    code: "HOTSPOT-ROOF",
    title: "Terrace RCC Slab Uninsulated High-Solar Radiator",
    category: "Uninsulated Roof",
    facadeOrientation: "Roof",
    floorLevel: "Terrace Slab",
    gps: { lat: 19.15510, lng: 72.99920, elevationM: 42.0 },
    model3D: { x: 0, y: 11.2, z: 0 },
    areaM2: 550,
    specifiedU: 0.9,
    degradedU: 1.8,
    deltaT: 19,
    description: "Exposed flat concrete terrace with dark weathering patina. Solar reflectance dropped to <0.22, causing concrete core to soak 65°C daytime heat and discharge into 10th-floor chiller coils through midnight."
  },
  {
    id: "ANOM-08",
    code: "HOTSPOT-NE3",
    title: "North-East Structural Column & Mullion Anchor Thermal Bridge",
    category: "Thermal Bridge",
    facadeOrientation: "East",
    floorLevel: "Floor 3 Corner",
    gps: { lat: 19.15478, lng: 72.99962, elevationM: 11.0 },
    model3D: { x: 5.1, y: 3.2, z: 5.1 },
    areaM2: 45,
    specifiedU: 1.1,
    degradedU: 2.8,
    deltaT: 19,
    description: "Mild thermal bridge at secondary structural bracket attachment points on the corner column junction."
  }
];
