/**
 * anomalies.ts - the 8 hotspots found by the drone scan (pilot simulation of an
 * IT-park office tower in the Airoli-Ghansoli corridor, Navi Mumbai: MSEDCL supply area).
 *
 * INPUTS ONLY. Every derived number (heat gain, kWh, Rs, chosen product,
 * capex, payback, priority, severity, CO2) is computed by utils/engine.ts,
 * which mirrors joulescan_physics.py. bake_predictions.py parses this file,
 * so keep entries as plain literals (no expressions).
 *
 * scan: the drone readings for the defect patch and a sound patch of the same
 * wall on the pilot scan night (Mumbai TMYx, 15 Jan 02:00-03:00: 15.8 C
 * outdoors, calm, sky -0.8 C, 8.2 h after sunset; building held at 24 C).
 * They follow from degradedU / specifiedU through the outer-surface energy
 * balance (joulescan_physics.forward_surface_temperature); a test checks it.
 */

export type FacadeOrientation = 'North' | 'South' | 'East' | 'West' | 'Roof' | 'Entrance';

export interface ScanReading {
  tInside: number;          // °C, indoor during the scan (BMS)
  tOutside: number;         // °C, outdoor air
  tSky: number;             // °C, sky temperature (EPW horizontal infrared)
  windMs: number;           // m/s
  hoursAfterSunset: number;
  wet: boolean;
  tSurfaceDefect: number;   // °C, radiometric, defect patch
  tSurfaceSound: number;    // °C, radiometric, sound patch of the same wall
}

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
  scan: ScanReading;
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 16.32, tSurfaceSound: 14.84 },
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 15.03, tSurfaceSound: 12.37 },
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 16.08, tSurfaceSound: 13.47 },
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 14.13, tSurfaceSound: 12.63 },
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 15.44, tSurfaceSound: 14.23 },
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 14.93, tSurfaceSound: 13.12 },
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 10.30, tSurfaceSound: 8.85 },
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
    scan: { tInside: 24.0, tOutside: 15.8, tSky: -0.79, windMs: 0.0, hoursAfterSunset: 8.2, wet: false, tSurfaceDefect: 14.84, tSurfaceSound: 13.00 },
    description: "Mild thermal bridge at secondary structural bracket attachment points on the corner column junction."
  }
];
