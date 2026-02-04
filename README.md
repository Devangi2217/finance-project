# Credit Fraud Detection (API + UI)

This project provides:
- Real-time scoring via `/predict`
- Batch scoring via `/predict/batch`
- A simple UI dashboard at `/`

## 1) Create a virtual environment (optional)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2) Install dependencies
```powershell
pip install -r requirements.txt
```

## 3) Train the model
```powershell
python .\scripts\train.py --data "C:\Users\miral\Desktop\FINACE-PROJECT\creditcard.csv"
```

This will create:
- `models/model.joblib`
- `models/metadata.json`

## 4) Start the API + UI
```powershell
uvicorn app.main:app --reload --port 8000
```

Open:
- UI: `http://localhost:8000`
- API health: `http://localhost:8000/health`

## Visualizations

### Dashboard charts
Use the **Visualization** section in the UI:
1. Upload `fraud_scores.csv`
2. Click **Render Charts**

### Generate charts via Python
```powershell
python .\scripts\visualize.py --data "C:\Users\miral\Downloads\fraud_scores.csv"
```
Outputs go to `C:\Users\miral\Desktop\FINACE-PROJECT\fraud-detection\outputs`.

## API Usage

### Real-time scoring
```bash
curl -X POST "http://localhost:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"features\": {\"Time\": 0, \"V1\": 0, \"V2\": 0, \"V3\": 0, \"V4\": 0, \"V5\": 0, \"V6\": 0, \"V7\": 0, \"V8\": 0, \"V9\": 0, \"V10\": 0, \"V11\": 0, \"V12\": 0, \"V13\": 0, \"V14\": 0, \"V15\": 0, \"V16\": 0, \"V17\": 0, \"V18\": 0, \"V19\": 0, \"V20\": 0, \"V21\": 0, \"V22\": 0, \"V23\": 0, \"V24\": 0, \"V25\": 0, \"V26\": 0, \"V27\": 0, \"V28\": 0, \"Amount\": 0}}"
```

### Batch scoring
```bash
curl -X POST "http://localhost:8000/predict/batch" ^
  -F "file=@creditcard.csv"
```
