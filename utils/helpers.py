"""
Utility helpers for the construction ML system.
"""
import requests
import json
import os
import base64
import joblib
import numpy as np
from datetime import datetime


# ──────────────────────────────────────────────────────
# WEATHER
# ──────────────────────────────────────────────────────
def get_weather(lat, lon):
    """Fetch weather from Open-Meteo (free, no API key)."""
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&daily=precipitation_sum,temperature_2m_max,windspeed_10m_max"
            f"&forecast_days=7&timezone=auto"
        )
        r = requests.get(url, timeout=8)
        data = r.json()
        daily = data.get('daily', {})

        days = []
        for i in range(7):
            rain = daily.get('precipitation_sum', [0]*7)[i] or 0
            temp = daily.get('temperature_2m_max', [30]*7)[i] or 30
            wind = daily.get('windspeed_10m_max', [10]*7)[i] or 10
            date = daily.get('time', ['?']*7)[i]
            days.append({
                'date': date,
                'rain_mm': round(rain, 1),
                'temp_c': round(temp, 1),
                'wind_kmh': round(wind, 1),
            })

        rain_days   = sum(1 for d in days if d['rain_mm'] > 5)
        total_rain  = sum(d['rain_mm'] for d in days)
        delay_days  = rain_days  # 1 delay day per heavy rain day
        extra_cost  = delay_days * 12000  # ₹12,000 per delay day

        return {
            'success': True,
            'daily': days,
            'rain_days_7': rain_days,
            'total_rain_mm': round(total_rain, 1),
            'predicted_delay_days': delay_days,
            'weather_extra_cost': extra_cost,
            'warning': f"⚠️ {rain_days} rainy days predicted → ~{delay_days} delay days → ₹{extra_cost:,} extra cost" if rain_days else "✅ Clear weather forecast — no weather delays expected"
        }
    except Exception as e:
        return {'success': False, 'error': str(e), 'warning': 'Weather data unavailable', 'predicted_delay_days': 0, 'weather_extra_cost': 0}


# ──────────────────────────────────────────────────────
# GEOCODING via Nominatim (OpenStreetMap)
# ──────────────────────────────────────────────────────
def geocode_address(address):
    """Convert address string → lat/lon + place info."""
    try:
        url = "https://nominatim.openstreetmap.org/search"
        params = {'q': address, 'format': 'json', 'limit': 1, 'addressdetails': 1}
        headers = {'User-Agent': 'ConstructionMLApp/1.0'}
        r = requests.get(url, params=params, headers=headers, timeout=8)
        results = r.json()
        if not results:
            return {'success': False, 'error': 'Address not found'}
        res = results[0]
        addr = res.get('address', {})
        return {
            'success': True,
            'lat': float(res['lat']),
            'lon': float(res['lon']),
            'display_name': res.get('display_name', address),
            'city':    addr.get('city') or addr.get('town') or addr.get('village', ''),
            'state':   addr.get('state', ''),
            'country': addr.get('country', ''),
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


# ──────────────────────────────────────────────────────
# WASTAGE ANALYSIS
# ──────────────────────────────────────────────────────
def analyze_wastage(cement_ordered, cement_used, sand_ordered, sand_used,
                    labor_total_hrs, labor_idle_hrs, equipment_total_hrs, equipment_idle_hrs):
    try:
        cement_waste_pct    = round(((cement_ordered - cement_used) / max(cement_ordered, 1)) * 100, 2)
        sand_waste_pct      = round(((sand_ordered - sand_used) / max(sand_ordered, 1)) * 100, 2)
        labor_idle_pct      = round((labor_idle_hrs / max(labor_total_hrs, 1)) * 100, 2)
        equip_idle_pct      = round((equipment_idle_hrs / max(equipment_total_hrs, 1)) * 100, 2)

        scaler_path = os.path.join(os.path.dirname(__file__), 'models', 'wastage_scaler.pkl')
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            values = np.array([[cement_waste_pct, sand_waste_pct, labor_idle_pct, equip_idle_pct]])
            scaled = scaler.transform(values)[0]
            anomaly_score = float(np.mean(np.abs(scaled)))
            is_anomaly = anomaly_score > 1.5
        else:
            anomaly_score = 0
            is_anomaly = cement_waste_pct > 15 or sand_waste_pct > 18 or labor_idle_pct > 22

        alerts = []
        if cement_waste_pct > 12: alerts.append(f"🚨 Cement wastage {cement_waste_pct}% is HIGH (normal <10%)")
        if sand_waste_pct   > 15: alerts.append(f"🚨 Sand wastage {sand_waste_pct}% is HIGH (normal <12%)")
        if labor_idle_pct   > 18: alerts.append(f"⚠️ Labour idle time {labor_idle_pct}% — consider reallocation")
        if equip_idle_pct   > 20: alerts.append(f"⚠️ Equipment idle {equip_idle_pct}% — consider returning rented units")

        return {
            'cement_waste_pct':  cement_waste_pct,
            'sand_waste_pct':    sand_waste_pct,
            'labor_idle_pct':    labor_idle_pct,
            'equip_idle_pct':    equip_idle_pct,
            'anomaly_score':     round(anomaly_score, 3),
            'is_anomaly':        is_anomaly,
            'alerts':            alerts,
            'status':            'ANOMALY DETECTED' if is_anomaly else 'NORMAL'
        }
    except Exception as e:
        return {'error': str(e)}


# ──────────────────────────────────────────────────────
# CONSTRUCTION STAGE TIMELINE
# ──────────────────────────────────────────────────────
STAGE_TEMPLATES = [
    {'stage': 'Site Preparation',   'labor_ratio': 0.06, 'material_ratio': 0.04, 'color': '#f59e0b'},
    {'stage': 'Foundation',          'labor_ratio': 0.15, 'material_ratio': 0.18, 'color': '#ef4444'},
    {'stage': 'Superstructure',      'labor_ratio': 0.25, 'material_ratio': 0.30, 'color': '#8b5cf6'},
    {'stage': 'Masonry / Walls',     'labor_ratio': 0.18, 'material_ratio': 0.20, 'color': '#3b82f6'},
    {'stage': 'Roofing',             'labor_ratio': 0.10, 'material_ratio': 0.12, 'color': '#06b6d4'},
    {'stage': 'Plastering & Finish', 'labor_ratio': 0.12, 'material_ratio': 0.08, 'color': '#10b981'},
    {'stage': 'Electrical & Plumbing','labor_ratio': 0.08, 'material_ratio': 0.05, 'color': '#f97316'},
    {'stage': 'Final Finishing',     'labor_ratio': 0.06, 'material_ratio': 0.03, 'color': '#84cc16'},
]

def generate_stage_timeline(total_duration_days, total_cost, start_date_str=None):
    from datetime import timedelta
    try:
        start = datetime.strptime(start_date_str, '%Y-%m-%d') if start_date_str else datetime.today()
    except Exception:
        start = datetime.today()

    timeline = []
    current = start
    for s in STAGE_TEMPLATES:
        days = max(1, round(total_duration_days * s['labor_ratio'] * 4))
        cost = round(total_cost * (s['material_ratio'] + s['labor_ratio']) / 2)
        end  = current + timedelta(days=days)
        timeline.append({
            'stage':      s['stage'],
            'start_date': current.strftime('%d %b %Y'),
            'end_date':   end.strftime('%d %b %Y'),
            'duration_days': days,
            'estimated_cost': cost,
            'color': s['color'],
        })
        current = end + timedelta(days=1)

    return timeline


# ──────────────────────────────────────────────────────
# WHAT-IF SIMULATOR
# ──────────────────────────────────────────────────────
def simulate_what_if(base_material, base_labor, base_duration,
                     cement_price_change_pct=0, labor_absent_count=0,
                     delay_days=0, material_price_change_pct=0):
    cement_impact   = base_material * (cement_price_change_pct / 100) * 0.35  # cement ≈35% of materials
    material_impact = base_material * (material_price_change_pct / 100)
    labor_loss      = labor_absent_count * 800 * base_duration * 0.1  # ₹800/day estimate
    delay_cost      = delay_days * 12000

    new_material = base_material + cement_impact + material_impact
    new_total    = new_material + base_labor + labor_loss + delay_cost
    base_total   = base_material + base_labor

    return {
        'base_total':       round(base_total),
        'new_total':        round(new_total),
        'difference':       round(new_total - base_total),
        'pct_change':       round(((new_total - base_total) / max(base_total, 1)) * 100, 2),
        'breakdown': {
            'cement_impact':    round(cement_impact),
            'material_impact':  round(material_impact),
            'labor_loss':       round(labor_loss),
            'delay_cost':       round(delay_cost),
        }
    }
