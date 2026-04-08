# 🚇 TransitAI — Public Transport Prediction System

An AI-powered public transport prediction and route suggestion platform built with Python (Flask) and HTML/CSS/JS.

---

## 🎯 Features

- **AI Predictions**: Random Forest + Gradient Boosting models (~90%+ accuracy)
- **Live Dashboard**: Real-time route status, traffic charts, on-time metrics
- **Route Finder**: AI-powered route suggestion ranked by on-time probability
- **Quick Predict**: Instant prediction for any single route
- **Login System**: Role-based access (admin / operator / viewer)
- **Dark Green + Blue Theme**: Professional transit UI

---

## 🚀 Quick Start (VS Code)

### Step 1 — Install Python dependencies

Open a terminal in VS Code (`Ctrl+` ` `) and run:

```bash
pip install flask scikit-learn numpy pandas
```

Or using the requirements file:

```bash
pip install -r requirements.txt
```

### Step 2 — Run the server

```bash
python app.py
```

You'll see output like:
```
TransitAI — Public Transport Prediction System
Training AI models (first run may take ~30 seconds)…
✅ Models ready!
🚀 Server running at: http://127.0.0.1:5000
```

### Step 3 — Open in browser

Go to: **http://127.0.0.1:5000**

---

## 🔑 Demo Login Credentials

| Username   | Password   | Role     |
|------------|------------|----------|
| `admin`    | `admin123` | Admin    |
| `operator` | `ops456`   | Operator |
| `viewer`   | `view789`  | Viewer   |

---

## 📁 Project Structure

```
transit_ai/
├── app.py              ← Flask backend + API routes
├── model.py            ← ML models (RandomForest + GradientBoosting)
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── templates/
    ├── base.html       ← Shared layout (sidebar, navbar)
    ├── login.html      ← Login page
    ├── dashboard.html  ← Live dashboard with charts
    └── route_finder.html ← Route finder & AI suggester
```

---

## 🤖 AI Model Details

### Models Used
| Model | Algorithm | Purpose |
|-------|-----------|---------|
| Classifier | Random Forest (200 trees) | On-time probability |
| Delay Regressor | Gradient Boosting (150 est.) | Expected delay in minutes |
| Crowd Regressor | Gradient Boosting (100 est.) | Crowd density (0–4) |

### Training Data
- 50,000 synthetic samples generated with realistic patterns
- Features: Hour, Minute, Day of Week, Month, Route ID, Peak Hour flag, Weekend flag, Night flag, Traffic Level (0-4), Weather Index (0-4)
- Train/Test split: 80/20

### Accuracy
The Random Forest classifier typically achieves **~90–92%** accuracy on test data by leveraging:
- Peak hour patterns (7-9 AM, 5-7 PM)
- Weekend vs weekday differences  
- Weather impact coefficients
- Traffic level correlations

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Predict single route |
| POST | `/api/suggest-route` | AI route suggestions |
| GET | `/api/dashboard-stats` | Live dashboard data |
| GET | `/api/routes` | All routes + stops |
| GET | `/api/live-traffic` | Hourly traffic data |

### Example: Predict a route
```json
POST /api/predict
{
  "route_id": "R001",
  "hour": 8,
  "minute": 30,
  "day_of_week": 0,
  "month": 4,
  "traffic_level": 4,
  "weather_idx": 0
}
```

Response:
```json
{
  "on_time_probability": 62.5,
  "delay_minutes": 8.3,
  "total_time_minutes": 36.3,
  "crowd_level": 3.2,
  "crowd_label": "High",
  "status": "Likely Delayed",
  "confidence": 87.4
}
```

---

## ⚙️ VS Code Tips

1. Install the **Python extension** for VS Code
2. Use `Ctrl+Shift+P → Python: Select Interpreter` to pick your Python env
3. The integrated terminal (`Ctrl+` ` `) is perfect for running `python app.py`
4. Use **Live Preview** or just open the browser at `localhost:5000`

---

## 🔧 Customization

### Add more routes
Edit the `ROUTES` dict in `model.py`:
```python
ROUTES["R007"] = {
  "name": "New Route", "type": "Bus",
  "stops": ["Stop A", "Stop B", "Stop C"],
  "base_time": 30, "color": "#ff6d00"
}
```

### Add users
Edit `USERS` dict in `app.py`:
```python
USERS["newuser"] = {"password": "pass123", "name": "New User", "role": "viewer", "avatar": "NU"}
```
