"""
Train and save all ML models for construction project.
Run this once before starting Flask server.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score
import joblib
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
DATA_DIR   = os.path.join(os.path.dirname(__file__), 'data')

os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# 1. COST ESTIMATION MODEL
# ─────────────────────────────────────────────
def train_cost_model():
    df = pd.read_csv(os.path.join(DATA_DIR, 'construction_estimates.csv'))

    le = LabelEncoder()
    df['Policy_Encoded'] = le.fit_transform(df['Policy_Reason'])

    features = ['Material_Cost', 'Labor_Cost', 'Profit_Rate', 'Discount_or_Markup', 'Policy_Encoded']
    X = df[features]
    y = df['Total_Estimate']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    score = r2_score(y_test, model.predict(X_test))
    print(f"✅ Cost Model R² = {score:.4f}")

    joblib.dump(model, os.path.join(MODELS_DIR, 'cost_model.pkl'))
    joblib.dump(le,    os.path.join(MODELS_DIR, 'policy_encoder.pkl'))
    print("   Saved: cost_model.pkl + policy_encoder.pkl")


# ─────────────────────────────────────────────
# 2. RISK CLASSIFICATION MODEL
# ─────────────────────────────────────────────
def train_risk_model():
    df = pd.read_csv(os.path.join(DATA_DIR, 'project_management.csv'))

    le_start = LabelEncoder()
    le_risk  = LabelEncoder()

    df['Start_Encoded'] = le_start.fit_transform(df['Start_Constraint'])
    df['Risk_Encoded']  = le_risk.fit_transform(df['Risk_Level'])

    features = ['Task_Duration_Days', 'Labor_Required', 'Equipment_Units',
                'Material_Cost_USD', 'Resource_Constraint_Score',
                'Site_Constraint_Score', 'Dependency_Count', 'Start_Encoded']
    X = df[features]
    y = df['Risk_Encoded']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    score = accuracy_score(y_test, model.predict(X_test))
    print(f"✅ Risk Model Accuracy = {score:.4f}")

    joblib.dump(model,    os.path.join(MODELS_DIR, 'risk_model.pkl'))
    joblib.dump(le_start, os.path.join(MODELS_DIR, 'start_encoder.pkl'))
    joblib.dump(le_risk,  os.path.join(MODELS_DIR, 'risk_encoder.pkl'))
    print("   Saved: risk_model.pkl + encoders")


# ─────────────────────────────────────────────
# 3. DURATION PREDICTION MODEL
# ─────────────────────────────────────────────
def train_duration_model():
    df = pd.read_csv(os.path.join(DATA_DIR, 'project_management.csv'))

    le_start = joblib.load(os.path.join(MODELS_DIR, 'start_encoder.pkl'))
    df['Start_Encoded'] = le_start.transform(df['Start_Constraint'])

    features = ['Labor_Required', 'Equipment_Units', 'Material_Cost_USD',
                'Resource_Constraint_Score', 'Site_Constraint_Score',
                'Dependency_Count', 'Start_Encoded']
    X = df[features]
    y = df['Task_Duration_Days']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    score = r2_score(y_test, model.predict(X_test))
    print(f"✅ Duration Model R² = {score:.4f}")

    joblib.dump(model, os.path.join(MODELS_DIR, 'duration_model.pkl'))
    print("   Saved: duration_model.pkl")


# ─────────────────────────────────────────────
# 4. WASTAGE ANOMALY SCALER
# ─────────────────────────────────────────────
def train_wastage_scaler():
    # Synthetic data representing normal wastage ratios
    np.random.seed(42)
    n = 200
    data = pd.DataFrame({
        'cement_wastage_pct': np.random.normal(8, 2, n),
        'sand_wastage_pct':   np.random.normal(10, 3, n),
        'labor_idle_pct':     np.random.normal(12, 4, n),
        'equipment_idle_pct': np.random.normal(15, 5, n),
    })
    data = data.clip(lower=0)

    scaler = StandardScaler()
    scaler.fit(data)

    joblib.dump(scaler, os.path.join(MODELS_DIR, 'wastage_scaler.pkl'))
    print("✅ Wastage scaler saved")


# ─────────────────────────────────────────────
# 5. CASH FLOW RISK MODEL
# ─────────────────────────────────────────────
def train_cashflow_model():
    np.random.seed(42)
    n = 300
    opening   = np.random.uniform(100000, 2000000, n)
    incoming  = np.random.uniform(50000,  500000, n)
    outgoing  = np.random.uniform(80000,  600000, n)
    vendor_delay = np.random.randint(0, 30, n)
    client_delay = np.random.randint(0, 45, n)

    closing = opening + incoming - outgoing
    risk = ((closing < 100000) | (vendor_delay > 14) | (client_delay > 21)).astype(int)

    df = pd.DataFrame({
        'opening_balance': opening,
        'incoming_cash':   incoming,
        'outgoing_cash':   outgoing,
        'vendor_delay_days': vendor_delay,
        'client_delay_days': client_delay,
        'cash_risk': risk
    })

    features = ['opening_balance', 'incoming_cash', 'outgoing_cash',
                'vendor_delay_days', 'client_delay_days']
    X = df[features]
    y = df['cash_risk']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    score = accuracy_score(y_test, model.predict(X_test))
    print(f"✅ Cash Flow Model Accuracy = {score:.4f}")

    joblib.dump(model, os.path.join(MODELS_DIR, 'cashflow_model.pkl'))
    print("   Saved: cashflow_model.pkl")


if __name__ == '__main__':
    print("\n🏗️  Training all ML models...\n")
    train_cost_model()
    train_risk_model()
    train_duration_model()
    train_wastage_scaler()
    train_cashflow_model()
    print("\n✅ All models trained and saved to /models/\n")
