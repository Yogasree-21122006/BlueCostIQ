# 🏗️ ConstructML — Intelligent Construction Intelligence System

## Tech Stack
- **Backend**: Flask + scikit-learn
- **ML Models**: Random Forest, Gradient Boosting, Anomaly Detection
- **AI Photo Analysis**: Claude AI (Anthropic)
- **Maps**: Leaflet + OpenStreetMap (free, no API key needed)
- **Weather**: Open-Meteo API (free, no API key needed)
- **PDF**: ReportLab
- **Frontend**: Vanilla JS + Chart.js

---

## ⚡ Quick Setup (VS Code)

### Step 1 — Install Python packages
```bash
pip install -r requirements.txt
```

### Step 2 — Add your Claude API key
Edit `.env` file:
```
ANTHROPIC_API_KEY=your_actual_api_key_here
```
Get your key from: https://console.anthropic.com/

### Step 3 — Train ML Models (run ONCE)
```bash
python train_models.py
```
This creates 5 trained models in the `/models/` folder.

### Step 4 — Start the Flask server
```bash
python app.py
```
Open your browser: **http://localhost:5000**

---

## 📱 Features

| Feature | Description | ML Type |
|---|---|---|
| Cost Prediction | Total cost estimation | Random Forest Regression |
| Risk Analysis | Project risk level | Gradient Boosting Classification |
| Duration Predict | Days to complete | Gradient Boosting Regression |
| Wastage Tracker | Anomaly detection | Z-Score / StandardScaler |
| Cash Flow Risk | Financial risk alert | Gradient Boosting Classification |
| AI Photo Analysis | Land + building photos → estimate | Claude AI Vision |
| GPS Map | Address → map via OpenStreetMap | Nominatim API |
| Weather Risk | 7-day rain forecast → delay cost | Open-Meteo API |
| What-If Simulator | Scenario impact analysis | Formula-based |
| Stage Timeline | Phase-wise schedule | Ratio-based |
| Compare Projects | Side-by-side ML comparison | ML Prediction |
| PDF Report | Professional PDF download | ReportLab |

---

## 📁 Project Structure
```
construction_ml/
├── app.py                  ← Flask main server
├── train_models.py         ← Train all ML models
├── requirements.txt
├── .env                    ← API keys
├── data/
│   ├── construction_estimates.csv
│   └── project_management.csv
├── models/                 ← Auto-created after training
│   ├── cost_model.pkl
│   ├── risk_model.pkl
│   ├── duration_model.pkl
│   ├── cashflow_model.pkl
│   └── wastage_scaler.pkl
├── templates/
│   └── index.html          ← Full frontend
├── static/uploads/         ← Uploaded photos
└── utils/
    ├── helpers.py          ← Weather, GPS, wastage, timeline
    └── pdf_report.py       ← PDF generator
```

---

## 📊 Datasets Used
- **construction_estimates.csv** — Kaggle construction estimation data
- **project_management.csv** — Task-level project management data

---

## 🔮 API Endpoints
| Endpoint | Method | Description |
|---|---|---|
| `/api/predict_cost` | POST | ML cost prediction |
| `/api/predict_risk` | POST | Risk classification |
| `/api/predict_duration` | POST | Duration regression |
| `/api/cashflow_risk` | POST | Cash flow risk |
| `/api/wastage` | POST | Wastage anomaly |
| `/api/weather` | POST | Weather risk |
| `/api/geocode` | POST | Address → GPS |
| `/api/what_if` | POST | Scenario simulation |
| `/api/timeline` | POST | Stage timeline |
| `/api/analyze_photos` | POST | Claude AI photo analysis |
| `/api/generate_report` | POST | PDF report |

---

## 💡 Tips
- For AI photo analysis, make sure your `ANTHROPIC_API_KEY` is set in `.env`
- Weather and GPS work automatically with no API key
- Re-run `train_models.py` if you add more data to the CSV files
