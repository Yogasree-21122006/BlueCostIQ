"""
Intelligent Construction Cost Estimation & Financial Risk Prediction
Flask + scikit-learn Backend
"""

import os, json, base64, io
from flask import Flask, request, jsonify, send_file, render_template
from werkzeug.utils import secure_filename
import joblib
import numpy as np
from dotenv import load_dotenv

load_dotenv()

from utils.helpers import (
    get_weather, geocode_address, analyze_wastage,
    generate_stage_timeline, simulate_what_if
)
from utils.pdf_report import generate_pdf_report

# ── App Setup ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(__file__)
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODELS_DIR = os.path.join(BASE_DIR, 'models')
ALLOWED    = {'png', 'jpg', 'jpeg', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED

# ── Load ML Models ─────────────────────────────────────────────────────────────
def load_model(name):
    path = os.path.join(MODELS_DIR, name)
    return joblib.load(path) if os.path.exists(path) else None

cost_model      = load_model('cost_model.pkl')
policy_encoder  = load_model('policy_encoder.pkl')
risk_model      = load_model('risk_model.pkl')
start_encoder   = load_model('start_encoder.pkl')
risk_encoder    = load_model('risk_encoder.pkl')
duration_model  = load_model('duration_model.pkl')
cashflow_model  = load_model('cashflow_model.pkl')


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict_cost', methods=['POST'])
def predict_cost():
    try:
        d = request.get_json()
        material_cost = float(d['material_cost'])
        labor_cost    = float(d['labor_cost'])
        profit_rate   = float(d['profit_rate'])
        discount      = float(d['discount'])
        policy        = d.get('policy', 'Standard')

        if cost_model and policy_encoder:
            pol_enc = policy_encoder.transform([policy])[0] if policy in policy_encoder.classes_ else 0
            X = np.array([[material_cost, labor_cost, profit_rate, discount, pol_enc]])
            predicted = float(cost_model.predict(X)[0])
        else:
            predicted = (material_cost + labor_cost) * (1 + profit_rate) * (1 + discount)

        return jsonify({'success': True, 'predicted_cost': round(predicted, 2)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/predict_risk', methods=['POST'])
def predict_risk():
    try:
        d = request.get_json()
        duration    = float(d.get('duration_days', 30))
        labor       = float(d.get('labor_required', 10))
        equipment   = float(d.get('equipment_units', 2))
        mat_cost    = float(d.get('material_cost', 100000))
        res_score   = float(d.get('resource_score', 0.5))
        site_score  = float(d.get('site_score', 0.5))
        deps        = float(d.get('dependency_count', 1))
        start_c     = d.get('start_constraint', 'Flexible')

        if risk_model and start_encoder and risk_encoder:
            sc = start_encoder.transform([start_c])[0] if start_c in start_encoder.classes_ else 0
            X  = np.array([[duration, labor, equipment, mat_cost, res_score, site_score, deps, sc]])
            pred_idx   = int(risk_model.predict(X)[0])
            risk_label = risk_encoder.inverse_transform([pred_idx])[0]
            proba      = risk_model.predict_proba(X)[0]
            confidence = round(float(np.max(proba)) * 100, 1)
        else:
            risk_label = 'Medium'
            confidence = 70.0

        return jsonify({
            'success': True,
            'risk_level': risk_label,
            'confidence_pct': confidence
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/predict_duration', methods=['POST'])
def predict_duration():
    try:
        d = request.get_json()
        labor      = float(d.get('labor_required', 10))
        equipment  = float(d.get('equipment_units', 2))
        mat_cost   = float(d.get('material_cost', 100000))
        res_score  = float(d.get('resource_score', 0.5))
        site_score = float(d.get('site_score', 0.5))
        deps       = float(d.get('dependency_count', 1))
        start_c    = d.get('start_constraint', 'Flexible')

        if duration_model and start_encoder:
            sc   = start_encoder.transform([start_c])[0] if start_c in start_encoder.classes_ else 0
            X    = np.array([[labor, equipment, mat_cost, res_score, site_score, deps, sc]])
            days = max(1, int(round(float(duration_model.predict(X)[0]))))
        else:
            days = max(30, int(mat_cost / 10000))

        return jsonify({'success': True, 'predicted_duration_days': days})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/cashflow_risk', methods=['POST'])
def cashflow_risk():
    try:
        d = request.get_json()
        opening      = float(d.get('opening_balance', 500000))
        incoming     = float(d.get('incoming_cash', 200000))
        outgoing     = float(d.get('outgoing_cash', 300000))
        vendor_delay = float(d.get('vendor_delay_days', 0))
        client_delay = float(d.get('client_delay_days', 0))

        closing = opening + incoming - outgoing

        if cashflow_model:
            X    = np.array([[opening, incoming, outgoing, vendor_delay, client_delay]])
            risk = int(cashflow_model.predict(X)[0])
            proba = round(float(cashflow_model.predict_proba(X)[0][1]) * 100, 1)
        else:
            risk  = 1 if closing < 100000 else 0
            proba = 80.0 if risk else 20.0

        return jsonify({
            'success': True,
            'risk': bool(risk),
            'risk_probability_pct': proba,
            'closing_balance': round(closing),
            'alert': '🚨 High cash flow risk detected!' if risk else '✅ Cash flow looks stable'
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/wastage', methods=['POST'])
def wastage():
    try:
        d = request.get_json()
        result = analyze_wastage(
            float(d.get('cement_ordered', 100)),  float(d.get('cement_used', 90)),
            float(d.get('sand_ordered', 10)),      float(d.get('sand_used', 9)),
            float(d.get('labor_total_hrs', 80)),   float(d.get('labor_idle_hrs', 10)),
            float(d.get('equip_total_hrs', 40)),   float(d.get('equip_idle_hrs', 8))
        )
        result['success'] = True
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/weather', methods=['POST'])
def weather():
    try:
        d    = request.get_json()
        lat  = float(d['lat'])
        lon  = float(d['lon'])
        result = get_weather(lat, lon)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/geocode', methods=['POST'])
def geocode():
    try:
        d       = request.get_json()
        address = d.get('address', '')
        result  = geocode_address(address)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/what_if', methods=['POST'])
def what_if():
    try:
        d = request.get_json()
        result = simulate_what_if(
            base_material            = float(d.get('material_cost', 500000)),
            base_labor               = float(d.get('labor_cost', 300000)),
            base_duration            = float(d.get('duration_days', 60)),
            cement_price_change_pct  = float(d.get('cement_change_pct', 0)),
            labor_absent_count       = float(d.get('absent_workers', 0)),
            delay_days               = float(d.get('delay_days', 0)),
            material_price_change_pct= float(d.get('material_change_pct', 0)),
        )
        result['success'] = True
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/timeline', methods=['POST'])
def timeline():
    try:
        d          = request.get_json()
        total_days = int(d.get('total_days', 120))
        total_cost = float(d.get('total_cost', 1000000))
        start_date = d.get('start_date', '')
        tl = generate_stage_timeline(total_days, total_cost, start_date)
        return jsonify({'success': True, 'timeline': tl})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/analyze_photos', methods=['POST'])
def analyze_photos():
    try:
        import ollama
        import re

        land_file     = request.files.get('land_photo')
        building_file = request.files.get('building_photo')
        address       = request.form.get('address', '')

        if not land_file and not building_file:
            return jsonify({'success': False, 'error': 'No photos uploaded'}), 400

        images = []

        if land_file and allowed_file(land_file.filename):
            images.append(land_file.read())

        if building_file and allowed_file(building_file.filename):
            images.append(building_file.read())

        # 🧠 STEP 1: STRONG AI PROMPT
        prompt = f"""
You are a highly experienced civil engineer and construction planner.

Analyze the given building image carefully and estimate as realistically as possible.

STRICTLY provide output in the following structured format:

floors: <number>
type: <residential/commercial>
complexity: <low/medium/high>
style: <modern/basic/luxury>

estimated_area_sqft: <number>
construction_time_days: <number>
labour_required: <number of workers>

materials:
cement_bags: <number>
steel_kg: <number>
bricks: <number>

cost_estimation:
cost_per_sqft: <number>
total_cost: <number>

risk_level: <low/medium/high>

Important Instructions:
- Base your estimation on typical real-world construction standards
- Do NOT give explanations
- Do NOT give paragraphs
- ONLY give values in this exact format
- If unsure, give best approximate realistic values

Now analyze the image.
"""

        response = ollama.chat(
            model='moondream',
            messages=[{
                'role': 'user',
                'content': prompt,
                'images': images
            }]
        )

        ai_output = response['message']['content']

        # 🧠 STEP 2: PARSE AI OUTPUT (VERY IMPORTANT)
        floors = 1
        b_type = "Residential"
        complexity = "medium"
        style = "basic"

        try:
            floors_match = re.search(r'floors:\s*(\d+)', ai_output, re.I)
            type_match = re.search(r'type:\s*(\w+)', ai_output, re.I)
            complexity_match = re.search(r'complexity:\s*(\w+)', ai_output, re.I)
            style_match = re.search(r'style:\s*(\w+)', ai_output, re.I)

            if floors_match:
                floors = int(floors_match.group(1))

            if type_match:
                b_type = type_match.group(1)

            if complexity_match:
                complexity = complexity_match.group(1).lower()

            if style_match:
                style = style_match.group(1)

        except:
            pass  # fallback default

        # 🧠 STEP 3: AREA (TEMP FIX – can upgrade later with map)
        area = 1200  # still default but used properly with AI

        # 📍 STEP 4: LOCATION-BASED COST
        if "Chennai" in address:
            base_rate = 1800
        else:
            base_rate = 1400

        # 🧠 STEP 5: COMPLEXITY BASED RATE
        if complexity == "low":
            rate = base_rate * 0.9
        elif complexity == "high":
            rate = base_rate * 1.4
        else:
            rate = base_rate

        total_cost = area * floors * rate

        material_cost = total_cost * 0.6
        labour_cost   = total_cost * 0.4

        # 📦 MATERIALS (NOW MULTIPLIED BY FLOORS)
        cement_bags = int(area * 0.4 * floors)
        steel_kg    = int(area * 4 * floors)
        bricks      = int(area * 8 * floors)

        # ⏱️ DURATION (REALISTIC)
        days_required = int((area * floors) / 8)

        # ⚠️ RISK
        if total_cost > 3000000:
            risk_level = "High"
        elif total_cost < 1500000:
            risk_level = "Low"
        else:
            risk_level = "Medium"

        # 🧠 FINAL OUTPUT
        final_result = {
            "ai_analysis": ai_output,

            "building_plan": {
                "area_sqft": area,
                "floors": floors,
                "type": b_type,
                "style": style,
                "complexity": complexity
            },

            "materials": {
                "cement_bags": cement_bags,
                "steel_kg": steel_kg,
                "bricks": bricks
            },

            "cost": {
                "rate_per_sqft": int(rate),
                "material_cost": round(material_cost),
                "labour_cost": round(labour_cost),
                "total_cost": round(total_cost)
            },

            "duration": {
                "days": days_required,
                "months": round(days_required / 30, 1)
            },

            "risk": {
                "level": risk_level,
                "reasons": [
                    "Weather delay",
                    "Material price fluctuation",
                    "Labor shortage"
                ]
            },

            "suggestions": [
                "Use local materials to reduce cost",
                "Plan construction during dry season",
                "Hire experienced labor"
            ]
        }

        return jsonify({'success': True, 'data': final_result})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    if not cost_model:
        print("⚠️  Models not found. Run: python train_models.py")
    app.run(debug=True, port=5000)
