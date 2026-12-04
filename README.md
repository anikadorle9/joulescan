# JouleScan — Building Envelope ML Engine & Retrofit Intelligence Dashboard

**JouleScan** (*"Your Joules, Our Responsibility"*) combines building-envelope thermal anomaly modeling with an interactive 3D digital-twin dashboard for commercial buildings.

Live Dashboard: https://joulescan-dashboard.pages.dev/

## Repository Structure

```text
.
├── joulescan_inference.py                 # Scikit-learn training & inference pipeline
├── bake_predictions.py                    # Generates pre-baked ML predictions & sensitivity grid
├── JouleScan_Synthetic_AI_Training_Data.xlsx  # Training dataset & retrofit product catalog
├── requirements.txt                       # Python dependencies for ML pipeline
└── joulescan-dashboard/                   # Astro + TypeScript + Three.js web dashboard
    ├── public/
    │   └── ai_predictions.json            # Pre-baked ML outputs consumed by the dashboard
    └── src/
        ├── components/                    # 3D thermal viewer, KPI cards, charts, modals, tables
        ├── data/                          # Anomaly hotspots & retrofit catalog data
        ├── pages/                         # Dashboard entrypoint (index.astro)
        ├── styles/                        # Dashboard styling (mobbin.css)
        └── utils/                         # ML prediction loader (aiLoader.ts) & physics engine
```

## 1. ML Model & Prediction Pipeline

- **`joulescan_inference.py`**: Trains `RandomForestClassifier` models for `Retrofit_Priority` and `Severity`, plus a `MultiOutputRegressor(GradientBoostingRegressor)` predicting `Extra_Heat_Gain_kW`, `Annual_Energy_Waste_kWh`, `Annual_Savings_INR`, `Payback_Period_Months`, `NPV_5Yr_INR`, and `BRSR_CO2e_Reduction_t_yr`, paired with retrofit product recommendations from `JouleScan_Synthetic_AI_Training_Data.xlsx`.
- **`bake_predictions.py`**: Runs `joulescan_inference.py` against the 8 facility anomaly hotspots and a 200-point sensitivity grid ($\Delta T \times \text{tariff} \times \text{area}$) and writes `joulescan-dashboard/public/ai_predictions.json`.

### Run the ML Pipeline

```bash
pip install -r requirements.txt
python joulescan_inference.py
python bake_predictions.py
```

## 2. Interactive SaaS Dashboard (`joulescan-dashboard/`)

Built with Astro, TypeScript, and Three.js, configured for Cloudflare Pages (`wrangler.toml`).

### Run Locally

```bash
cd joulescan-dashboard
npm install
npm run dev
```

### Build for Production

```bash
cd joulescan-dashboard
npm run build
```
