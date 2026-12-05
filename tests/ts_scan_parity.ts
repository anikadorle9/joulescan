// Prints the TypeScript scan estimates for the cases in tests/test_ts_parity.py (JSON on stdin).
import { estimateUFromScan, forwardSurfaceTemperature, skyViewFactor } from '../joulescan-dashboard/src/utils/engine';

let input = '';
process.stdin.on('data', d => (input += d));
process.stdin.on('end', () => {
  const cases = JSON.parse(input) as any[];
  const out = cases.map(c => {
    const f = skyViewFactor(c.orientation);
    const ts = forwardSurfaceTemperature(c.uSpec, c.tIn, c.tOut, c.tSky, c.wind, f);
    const td = forwardSurfaceTemperature(c.uMeas, c.tIn, c.tOut, c.tSky, c.wind, f);
    const e = estimateUFromScan(c.uSpec, td, ts, c.tIn, c.tOut, c.tSky, c.wind, c.orientation, c.hrs, c.wet);
    return { ts, td, u: e.uEstimate, sigma: e.uEstimateSigma, ratio: e.uRatio, abs: e.uAbsolute, spot: e.spot,
             codes: e.warnings.map(w => w.code), confidence: e.confidence };
  });
  process.stdout.write(JSON.stringify(out));
});
