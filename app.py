"""
TransitAI — Flask Backend
Run: python app.py
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from functools import wraps
from datetime import datetime, timedelta
import random, math, os, json
from model import get_predictor, ROUTES, WEATHER_CONDITIONS, TRAFFIC_LEVELS

app = Flask(__name__)
app.secret_key = "transitai_secret_2024_xK9#pQ2"
app.permanent_session_lifetime = timedelta(hours=8)

# ── Demo users ─────────────────────────────────────────────────────────────────
USERS = {
    "admin":    {"password": "admin123",  "name": "Admin User",     "role": "admin",    "avatar": "AU"},
    "operator": {"password": "ops456",    "name": "Transit Ops",    "role": "operator", "avatar": "TO"},
    "viewer":   {"password": "view789",   "name": "City Planner",   "role": "viewer",   "avatar": "CP"},
}

# ── Auth decorator ─────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

def api_login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

# ── Helpers ────────────────────────────────────────────────────────────────────
def get_traffic_level():
    now = datetime.now()
    h = now.hour
    if 7 <= h <= 9 or 17 <= h <= 19:
        return random.randint(3, 4)
    elif 22 <= h or h <= 5:
        return random.randint(0, 1)
    return random.randint(1, 3)

def get_weather_idx():
    return random.choices([0,1,2,3,4], weights=[40,25,20,10,5])[0]

def generate_live_stats():
    now = datetime.now()
    traffic = get_traffic_level()
    weather_idx = get_weather_idx()
    pred = get_predictor()

    routes_data = []
    total_on_time = 0
    total_delayed = 0
    total_passengers = 0

    for rid, info in ROUTES.items():
        p = pred.predict(now.hour, now.minute, now.weekday(),
                         now.month, rid, traffic, weather_idx)
        passengers = random.randint(50, 800)
        total_passengers += passengers
        if p["status"] == "On Time":
            total_on_time += 1
        else:
            total_delayed += 1

        routes_data.append({
            "id":           rid,
            "name":         info["name"],
            "type":         info["type"],
            "stops":        info["stops"],
            "color":        info["color"],
            "passengers":   passengers,
            **p,
        })

    total_routes = len(ROUTES)
    on_time_pct  = round((total_on_time / total_routes) * 100, 1)

    hourly_traffic = []
    for h in range(24):
        if 7 <= h <= 9 or 17 <= h <= 19:
            val = random.randint(75, 95)
        elif 22 <= h or h <= 5:
            val = random.randint(5, 20)
        elif 10 <= h <= 16:
            val = random.randint(35, 65)
        else:
            val = random.randint(20, 45)
        hourly_traffic.append(val)

    return {
        "timestamp":        now.strftime("%Y-%m-%d %H:%M:%S"),
        "routes":           routes_data,
        "summary": {
            "total_routes":     total_routes,
            "on_time":          total_on_time,
            "delayed":          total_delayed,
            "on_time_pct":      on_time_pct,
            "total_passengers": total_passengers,
            "traffic_level":    traffic,
            "traffic_label":    TRAFFIC_LEVELS[traffic],
            "weather_idx":      weather_idx,
            "weather_label":    WEATHER_CONDITIONS[weather_idx],
            "model_accuracy":   get_predictor().accuracy,
        },
        "hourly_traffic":   hourly_traffic,
    }

# ── Page routes ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        user = USERS.get(username)
        if user and user["password"] == password:
            session.permanent = True
            session["user"] = username
            session["name"] = user["name"]
            session["role"] = user["role"]
            session["avatar"] = user["avatar"]
            return redirect(url_for("dashboard"))
        error = "Invalid username or password"
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html",
                           user=session["name"],
                           role=session["role"],
                           avatar=session["avatar"])

@app.route("/routes")
@login_required
def route_finder():
    return render_template("route_finder.html",
                           user=session["name"],
                           role=session["role"],
                           avatar=session["avatar"],
                           routes=ROUTES)

# ── API endpoints ──────────────────────────────────────────────────────────────
@app.route("/api/dashboard-stats")
@api_login_required
def api_dashboard_stats():
    return jsonify(generate_live_stats())

@app.route("/api/predict", methods=["POST"])
@api_login_required
def api_predict():
    data = request.get_json()
    now  = datetime.now()

    hour        = int(data.get("hour",        now.hour))
    minute      = int(data.get("minute",      now.minute))
    day_of_week = int(data.get("day_of_week", now.weekday()))
    month       = int(data.get("month",       now.month))
    route_id    = data.get("route_id", "R001")
    traffic     = int(data.get("traffic_level", get_traffic_level()))
    weather     = int(data.get("weather_idx",   get_weather_idx()))

    pred = get_predictor().predict(hour, minute, day_of_week, month,
                                   route_id, traffic, weather)
    route_info = ROUTES.get(route_id, {})
    pred["route_name"] = route_info.get("name", "")
    pred["route_type"] = route_info.get("type", "")
    pred["stops"]      = route_info.get("stops", [])
    return jsonify(pred)

@app.route("/api/suggest-route", methods=["POST"])
@api_login_required
def api_suggest_route():
    data = request.get_json()
    now  = datetime.now()

    from_stop   = data.get("from_stop",   "")
    to_stop     = data.get("to_stop",     "")
    hour        = int(data.get("hour",        now.hour))
    minute      = int(data.get("minute",      now.minute))
    day_of_week = int(data.get("day_of_week", now.weekday()))
    month       = int(data.get("month",       now.month))
    traffic     = int(data.get("traffic_level", get_traffic_level()))
    weather     = int(data.get("weather_idx",   get_weather_idx()))

    suggestions = get_predictor().suggest_best_route(
        from_stop, to_stop, hour, minute, day_of_week, month, traffic, weather
    )
    return jsonify({
        "from_stop":     from_stop,
        "to_stop":       to_stop,
        "suggestions":   suggestions,
        "traffic_level": traffic,
        "traffic_label": TRAFFIC_LEVELS[traffic],
        "weather_label": WEATHER_CONDITIONS[weather],
        "timestamp":     now.strftime("%H:%M"),
    })

@app.route("/api/routes")
@api_login_required
def api_routes():
    stops = set()
    for info in ROUTES.values():
        stops.update(info["stops"])
    return jsonify({
        "routes": [{"id": rid, **info} for rid, info in ROUTES.items()],
        "stops":  sorted(list(stops)),
    })

@app.route("/api/live-traffic")
@api_login_required
def api_live_traffic():
    now = datetime.now()
    data = []
    for h in range(24):
        if 7 <= h <= 9 or 17 <= h <= 19:
            v = random.randint(70, 95)
        elif h >= 22 or h <= 5:
            v = random.randint(5, 18)
        elif 10 <= h <= 16:
            v = random.randint(35, 65)
        else:
            v = random.randint(20, 45)
        data.append({"hour": h, "load": v})
    return jsonify({"current_hour": now.hour, "traffic": data,
                    "current_load": get_traffic_level()})

# ── Startup ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  TransitAI — Public Transport Prediction System")
    print("=" * 60)
    print("  Training AI models (first run may take ~30 seconds)…")
    get_predictor()   # warm-up
    print("  ✅ Models ready!")
    print()
    print("  🚀 Server running at: http://127.0.0.1:5000")
    print()
    print("  Demo login credentials:")
    for u, info in USERS.items():
        print(f"    {u:10s} / {info['password']:10s}  ({info['role']})")
    print("=" * 60)
    app.run(debug=True, port=5000)
