/**
 * state.ts - one shared building-parameter store for the whole page.
 *
 * Every component reads the same EngineResults from calculateEngine(), so the
 * KPI cards, controls panel, anomaly table, retrofit plan and cash-flow chart
 * can never disagree. Components subscribe with onEngineUpdate(); inputs call
 * setParams(). The store lives on window so that every bundled script shares it.
 */
import {
  DEFAULT_BUILDING_PARAMS,
  calculateEngine,
  type BuildingParams,
  type EngineResults,
} from './engine';

export interface EngineState {
  params: BuildingParams;
  results: EngineResults;
}

const KEY = '__joulescanState';
const EVENT = 'engineUpdated';

function store(): EngineState {
  const w = window as any;
  if (!w[KEY]) {
    const params = { ...DEFAULT_BUILDING_PARAMS };
    w[KEY] = { params, results: calculateEngine(params) } as EngineState;
  }
  return w[KEY] as EngineState;
}

export function getState(): EngineState {
  return store();
}

export function setParams(partial: Partial<BuildingParams>): void {
  const s = store();
  s.params = { ...s.params, ...partial };
  s.results = calculateEngine(s.params);
  window.dispatchEvent(new CustomEvent(EVENT, { detail: s }));
}

export function resetParams(): void {
  setParams({ ...DEFAULT_BUILDING_PARAMS });
}

/** Calls cb now with the current state and again after every change. */
export function onEngineUpdate(cb: (s: EngineState) => void): void {
  window.addEventListener(EVENT, (e: Event) => cb((e as CustomEvent<EngineState>).detail));
  cb(store());
}

export function findAnomaly(id: string) {
  return store().results.anomalies.find(a => a.id === id);
}
