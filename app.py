"""Standalone Streamlit app for HuggingFace Spaces / Streamlit Cloud deployment.

Loads the model directly (no FastAPI dependency) so it runs as a
single-process Streamlit Space. The estimate updates live as inputs change
(debounced via result caching + Streamlit's rerun coalescing) and supports a
dark (ink + green) / light (ink + gold) theme.

Usage (local):
    streamlit run app.py

HF Spaces: auto-detected via sdk: streamlit in README frontmatter.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import streamlit as st

# ---------------------------------------------------------------------------
# Load model + preprocessor (cached)
# ---------------------------------------------------------------------------


@st.cache_resource
def load_model():
    root = Path(__file__).resolve().parent
    with open(root / "models" / "best_model.joblib", "rb") as f:
        artifact = pickle.load(f)
    with open(root / "data" / "processed" / "preprocessor.joblib", "rb") as f:
        preprocessor = pickle.load(f)
    return artifact, preprocessor


artifact, preprocessor = load_model()
model = artifact["model"]
feature_cols = artifact["feature_columns"]


@st.cache_resource
def load_comparison_models():
    root = Path(__file__).resolve().parent
    models = {}
    for key in ["lgbm", "xgb_pricing", "lgbm_pricing", "baseline_real"]:
        path = root / "models" / f"{key}_model.joblib"
        if path.exists():
            with open(path, "rb") as f:
                models[key] = pickle.load(f)
    cat_path = root / "models" / "category_prices.json"
    cat_prices = {}
    if cat_path.exists():
        with open(cat_path) as f:
            cat_prices = json.load(f)
    return models, cat_prices


comparison_models, category_prices_data = load_comparison_models()
CATEGORY_PRICES = category_prices_data.get("category_prices", {})
GLOBAL_PRICE = category_prices_data.get("global_price", 73.0)

# Category median order values (from modeling dataset)
CATEGORY_MEDIANS = {
    "electronics": 38, "computers": 1251, "housewares": 88,
    "health_beauty": 104, "watches_gifts": 159, "sports_leisure": 111,
    "toys": 104, "furniture_decor": 105, "telephony": 45, "auto": 111,
}

# ROI evidence (from investigation on 97,584 orders)
N_ORDERS = 97_584
ROI_DATA = {
    "loyalty_upgrade": {
        "label": "Loyalty Tier Upgrade",
        "evidence": "2.5× spread: bronze R$82 → platinum R$202",
        "per_order": 76,
        "basis": "bronze → gold median uplift",
    },
    "email_channel": {
        "label": "Email Channel Investment",
        "evidence": "Email +64% vs Google organic",
        "per_order": 57,
        "basis": "email vs google median premium",
    },
    "cart_upsell": {
        "label": "Real-Time Cart Upsell",
        "evidence": "Cart additions = #3 feature (corr 0.58)",
        "per_order": 63,
        "basis": "marginal R$ per extra cart item",
    },
    "desktop_opt": {
        "label": "Desktop Experience",
        "evidence": "Desktop +7% median value",
        "per_order": 7,
        "basis": "7% of median order value",
    },
}


@st.cache_resource
def get_explainer():
    return shap.TreeExplainer(model)


# ---------------------------------------------------------------------------
# Prediction (cached — acts as the debounce for live updates)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Estimating order value…", max_entries=512)
def compute_prediction(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
):
    scaler = preprocessor["scaler"]
    numerical_cols = preprocessor["numerical_cols"]
    target_encoding = preprocessor.get("target_encoding", {})
    target_global_mean = preprocessor.get("target_global_mean", 0.0)
    onehot_cols = preprocessor.get("onehot_cols", [])

    tier_map = {"bronze": 1, "silver": 2, "gold": 3, "platinum": 4}
    row = {
        "monthly_income": monthly_income, "household_size": household_size,
        "loyalty_tier": loyalty_tier, "gender": gender,
        "education_level": education, "preferred_device": preferred_device,
        "age": age, "device_type": device_type,
        "traffic_source": traffic_source, "traffic_medium": traffic_medium,
        "is_logged_in": float(is_logged_in),
        "coupon_applied": float(coupon_applied),
        "discount_amount_pct": discount_pct,
        "session_duration_min": session_duration,
        "item_count": item_count, "total_cart_qty": total_cart_qty,
        "n_product_views": n_product_views, "n_searches": n_searches,
        "primary_category": primary_category,
        "browser": "chrome", "operating_system": "android",
        "landing_page": "/", "ip_country": "BR", "ip_region": "SP",
        "marital_status": "single", "registration_channel": "organic",
        "is_marketing_opt_in": 1.0, "payment_type": "credit_card",
        "payment_installments": 1, "review_score": 4.0,
        "n_events": n_product_views + n_searches + 3,
        "n_add_to_cart": max(1, total_cart_qty // 2),
        "avg_scroll": 40, "avg_page_duration": 30,
        "purchase_hour": 14, "purchase_dow": 2,
        "loyalty_numeric": tier_map.get(loyalty_tier, 1),
        "log_income": np.log1p(monthly_income),
        "customer_order_count": 1,
        "cart_conversion": item_count / max(total_cart_qty, 1),
        "engagement_rate": n_product_views / max(n_product_views + n_searches + 3, 1),
        "search_intensity": n_searches / max(n_product_views + n_searches + 3, 1),
        "items_per_minute": item_count / max(session_duration, 0.1),
        "n_categories": 1, "n_payments": 1,
    }
    row["income_x_loyalty"] = monthly_income * row["loyalty_numeric"]
    for col, te_map in target_encoding.items():
        row[f"{col}_te"] = te_map.get(row.get(col, ""), target_global_mean)

    df = pd.DataFrame([row])
    oh_present = [c for c in onehot_cols if c in df.columns]
    if oh_present:
        df = pd.concat([df, pd.get_dummies(df[oh_present], dtype=np.float32)], axis=1)

    num_frame = pd.DataFrame(0.0, index=df.index, columns=numerical_cols)
    for c in numerical_cols:
        if c in df.columns:
            num_frame[c] = df[c]
    scaled = pd.DataFrame(
        scaler.transform(num_frame.fillna(0.0)), index=df.index, columns=numerical_cols,
    )
    for c in numerical_cols:
        df[c] = scaled[c]

    missing = {c: 0.0 for c in feature_cols if c not in df.columns}
    if missing:
        df = pd.concat([df, pd.DataFrame(missing, index=df.index)], axis=1)
    X = df[feature_cols]

    y_log = float(model.predict(X)[0])
    y_brl = float(np.expm1(y_log))
    residual_std = 0.35
    lower = float(np.expm1(y_log - 1.28 * residual_std))
    upper = float(np.expm1(y_log + 1.28 * residual_std))

    explainer = get_explainer()
    shap_values = explainer.shap_values(X)
    base_log = float(explainer.expected_value)
    avg_brl = float(np.expm1(base_log))
    delta_pct = (y_brl - avg_brl) / avg_brl * 100 if avg_brl else None

    ti = int(np.argmax(np.abs(shap_values[0])))
    top_driver = X.columns[ti]
    top_dir = "pushes value up" if shap_values[0][ti] > 0 else "pushes value down"

    order = np.argsort(np.abs(shap_values[0]))[::-1]
    factors = [(X.columns[i], float(shap_values[0][i]))
               for i in order[:10] if abs(float(shap_values[0][i])) >= 1e-4]

    return {
        "y_brl": y_brl, "lower": lower, "upper": upper,
        "avg_brl": avg_brl, "delta_pct": delta_pct,
        "top_driver": top_driver, "top_dir": top_dir, "factors": factors,
    }


@st.cache_data(show_spinner=False, max_entries=256)
def predict_all_models(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
):
    """Run all comparison models on the same input and return predictions."""
    # Build the full feature row (same as compute_prediction)
    scaler = preprocessor["scaler"]
    numerical_cols = preprocessor["numerical_cols"]
    target_encoding = preprocessor.get("target_encoding", {})
    target_global_mean = preprocessor.get("target_global_mean", 0.0)
    onehot_cols = preprocessor.get("onehot_cols", [])

    tier_map = {"bronze": 1, "silver": 2, "gold": 3, "platinum": 4}
    row = {
        "monthly_income": monthly_income, "household_size": household_size,
        "loyalty_tier": loyalty_tier, "gender": gender,
        "education_level": education, "preferred_device": preferred_device,
        "age": age, "device_type": device_type,
        "traffic_source": traffic_source, "traffic_medium": traffic_medium,
        "is_logged_in": float(is_logged_in),
        "coupon_applied": float(coupon_applied),
        "discount_amount_pct": discount_pct,
        "session_duration_min": session_duration,
        "item_count": item_count, "total_cart_qty": total_cart_qty,
        "n_product_views": n_product_views, "n_searches": n_searches,
        "primary_category": primary_category,
        "browser": "chrome", "operating_system": "android",
        "landing_page": "/", "ip_country": "BR", "ip_region": "SP",
        "marital_status": "single", "registration_channel": "organic",
        "is_marketing_opt_in": 1.0, "payment_type": "credit_card",
        "payment_installments": 1, "review_score": 4.0,
        "n_events": n_product_views + n_searches + 3,
        "n_add_to_cart": max(1, total_cart_qty // 2),
        "avg_scroll": 40, "avg_page_duration": 30,
        "purchase_hour": 14, "purchase_dow": 2,
        "loyalty_numeric": tier_map.get(loyalty_tier, 1),
        "log_income": np.log1p(monthly_income),
        "customer_order_count": 1,
        "cart_conversion": item_count / max(total_cart_qty, 1),
        "engagement_rate": n_product_views / max(n_product_views + n_searches + 3, 1),
        "search_intensity": n_searches / max(n_product_views + n_searches + 3, 1),
        "items_per_minute": item_count / max(session_duration, 0.1),
        "n_categories": 1, "n_payments": 1,
    }
    row["income_x_loyalty"] = monthly_income * row["loyalty_numeric"]
    for col, te_map in target_encoding.items():
        row[f"{col}_te"] = te_map.get(row.get(col, ""), target_global_mean)

    df = pd.DataFrame([row])
    oh_present = [c for c in onehot_cols if c in df.columns]
    if oh_present:
        df = pd.concat([df, pd.get_dummies(df[oh_present], dtype=np.float32)], axis=1)

    num_frame = pd.DataFrame(0.0, index=df.index, columns=numerical_cols)
    for c in numerical_cols:
        if c in df.columns:
            num_frame[c] = df[c]
    scaled = pd.DataFrame(
        scaler.transform(num_frame.fillna(0.0)), index=df.index, columns=numerical_cols,
    )
    for c in numerical_cols:
        df[c] = scaled[c]

    missing = {c: 0.0 for c in feature_cols if c not in df.columns}
    if missing:
        df = pd.concat([df, pd.DataFrame(missing, index=df.index)], axis=1)

    results = {}

    # Main XGBoost (deployed)
    results["xgb_full"] = float(np.expm1(model.predict(df[feature_cols])[0]))

    # Baseline (real Olist only)
    if "baseline_real" in comparison_models:
        bl = comparison_models["baseline_real"]
        bl_cols = bl["feature_columns"]
        bl_missing = {c: 0.0 for c in bl_cols if c not in df.columns}
        bl_df = pd.concat([df, pd.DataFrame(bl_missing, index=df.index)], axis=1) if bl_missing else df
        results["baseline"] = float(np.expm1(bl["model"].predict(bl_df[bl_cols])[0]))

    # LightGBM (full)
    if "lgbm" in comparison_models:
        lg = comparison_models["lgbm"]
        lg_cols = lg["feature_columns"]
        lg_missing = {c: 0.0 for c in lg_cols if c not in df.columns}
        lg_df = pd.concat([df, pd.DataFrame(lg_missing, index=df.index)], axis=1) if lg_missing else df
        results["lgbm"] = float(np.expm1(lg["model"].predict(lg_df[lg_cols])[0]))

    # Pricing models — approximate product pricing from category + item_count
    cat_price = CATEGORY_PRICES.get(primary_category, GLOBAL_PRICE)
    prod_sum = item_count * cat_price
    pricing_feats = {
        "prod_price_sum": prod_sum,
        "prod_price_max": cat_price * 1.5,
        "prod_price_mean": cat_price,
        "prod_price_sum_log": np.log1p(prod_sum),
    }
    df_p = pd.concat([df, pd.DataFrame([pricing_feats])], axis=1)

    for key, label in [("xgb_pricing", "xgb_pricing"), ("lgbm_pricing", "lgbm_pricing")]:
        if key in comparison_models:
            pm = comparison_models[key]
            pm_cols = pm["feature_columns"]
            pm_missing = {c: 0.0 for c in pm_cols if c not in df_p.columns}
            pm_df = pd.concat([df_p, pd.DataFrame(pm_missing, index=df_p.index)], axis=1) if pm_missing else df_p
            results[label] = float(np.expm1(pm["model"].predict(pm_df[pm_cols])[0]))

    return results


# ---------------------------------------------------------------------------
# Theme palettes
# ---------------------------------------------------------------------------

LIGHT_VARS = """
    --bg:#FBFAF7; --dot:#E9E4D9;
    --surface:#FFFFFF; --surface2:#F3EFE6; --row-hover:#FBF4E6;
    --text:#201D19; --muted:#5F594E; --faint:#8E877A; --line:#E2DCCF;
    --accent:#C8102E; --accent-hover:#E02640; --accent-deep:#8E0B20;
    --ticker-bg:#171310; --top-rule:#E8A33D; --number:#F5C05A;
    --number-glow:rgba(245,192,90,.28); --ticker-label:#A2977F; --ticker-text:#F7F3EA;
    --pos:#0E8A4C; --neg:#C8102E; --pos-bg:#DCF3E5; --neg-bg:#FBE2E6;
    --neu-bg:#EFEAE0; --neu:#5F594E;
    --delta-pos:#3FCB7E; --delta-neg:#FF6B7A;
    --sb-bg:#171310; --sb-text:#F7F3EA; --sb-label:#C7BDA9;
    --sb-widget-bg:#241E17; --sb-widget-border:#3D3427; --sb-thumb:#E8A33D;
    --sb-header-border:#352C21; --sb-tick:#8E8471;
"""

DARK_VARS = """
    --bg:#0C100D; --dot:#18211A;
    --surface:#141B16; --surface2:#1B241D; --row-hover:#1D2821;
    --text:#E4ECE6; --muted:#9FB0A4; --faint:#6E7F73; --line:#24302A;
    --accent:#2FB673; --accent-hover:#3ED089; --accent-deep:#1B7A4C;
    --ticker-bg:#111814; --top-rule:#34D399; --number:#4ADE80;
    --number-glow:rgba(74,222,128,.32); --ticker-label:#7C8F82; --ticker-text:#E4ECE6;
    --pos:#4ADE80; --neg:#F87171; --pos-bg:#12291C; --neg-bg:#2B1517;
    --neu-bg:#1B241D; --neu:#9FB0A4;
    --delta-pos:#4ADE80; --delta-neg:#F87171;
    --sb-bg:#0A0E0B; --sb-text:#E4ECE6; --sb-label:#8FA396;
    --sb-widget-bg:#141B17; --sb-widget-border:#26322A; --sb-thumb:#34D399;
    --sb-header-border:#223027; --sb-tick:#5F7266;
"""

MAIN_CSS = """
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700;9..144,900&family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    [data-testid="stSidebarDeployButton"],
    .st-emotion-cache-1wbqy5l,
    button[kind="headerNoPadding"] { display: none !important; }

    [data-testid="stAppViewContainer"] {
        background-color: var(--bg);
        background-image: radial-gradient(var(--dot) 1px, transparent 1px);
        background-size: 26px 26px;
    }
    .block-container { padding-top: clamp(.6rem, 2vw, 1.2rem); padding-bottom: 0; max-width: 1180px; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: var(--sb-bg); }
    [data-testid="stSidebar"] > div:first-child { background: var(--sb-bg) !important; }
    [data-testid="stSidebar"] h2 {
        color: var(--sb-text) !important; font-family: 'Fraunces', serif !important;
        font-weight: 700 !important; font-size: 1.02rem !important;
        border-bottom: 1px solid var(--sb-header-border); padding-bottom: .45rem; margin-top: 1.1rem;
    }
    [data-testid="stSidebar"] label {
        color: var(--sb-label) !important; font-family: 'IBM Plex Mono', monospace !important;
        font-size: .7rem !important; text-transform: uppercase; letter-spacing: .09em;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: var(--sb-widget-bg) !important; border-color: var(--sb-widget-border) !important; border-radius: 6px;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div * { color: var(--sb-text) !important; }
    [data-testid="stSidebar"] [data-baseweb="slider"] > div > div { background: var(--sb-widget-border) !important; }
    [data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
        background: var(--sb-thumb) !important; border-color: var(--sb-thumb) !important;
    }
    [data-testid="stSidebar"] [data-baseweb="checkbox"] {
        background: var(--sb-widget-bg) !important; border-color: var(--sb-widget-border) !important;
    }
    [data-testid="stSidebar"] [data-baseweb="checkbox"][aria-checked="true"] {
        background: var(--accent) !important; border-color: var(--accent) !important;
    }
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
    [data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] { color: var(--sb-tick) !important; }

    /* Header */
    .ov-overline { font: 700 .68rem 'IBM Plex Mono', monospace; text-transform: uppercase;
                   letter-spacing: .24em; color: var(--accent); margin-bottom: .4rem; }
    h1 { font-family: 'Fraunces', serif !important; font-weight: 900 !important;
         font-size: clamp(1.6rem, 3.4vw, 2.5rem) !important; letter-spacing: -.02em;
         color: var(--text) !important; margin-bottom: .15rem !important; }
    [data-testid="stCaptionContainer"] { color: var(--muted) !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        font: 600 .8rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .1em; padding: .5rem 1.2rem; border-radius: 6px 6px 0 0;
        color: var(--muted); background: transparent; border: 1px solid transparent;
        border-bottom: 2px solid var(--line);
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important; border-bottom-color: var(--accent) !important;
        background: var(--surface);
    }

    /* Ticker */
    .ov-quote {
        display: flex; align-items: stretch; flex-wrap: wrap;
        background: var(--ticker-bg); border: 1px solid var(--line); border-top: 3px solid var(--top-rule);
        border-radius: 10px; margin: .7rem 0 .9rem 0; overflow: hidden;
        box-shadow: 0 10px 24px rgba(0,0,0,.18);
        animation: ov-rise .4s cubic-bezier(.22,1,.36,1);
    }
    @keyframes ov-rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
    .ov-quote-main { padding: .9rem 1.3rem; flex: 1 1 240px; min-width: 0; }
    .ov-quote-label { font: 700 .6rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .16em; color: var(--ticker-label); }
    .ov-quote-value { font: 900 clamp(2rem, 5vw, 3.4rem)/1 'Fraunces', serif; color: var(--number);
        letter-spacing: -.02em; font-variant-numeric: tabular-nums; margin: .25rem 0 .2rem 0;
        text-shadow: 0 0 22px var(--number-glow); }
    .ov-quote-ci { font: 500 .76rem 'IBM Plex Sans', sans-serif; color: var(--ticker-label); }
    .ov-quote-divider { width: 1px; background: var(--line); margin: .8rem 0; }
    .ov-quote-stat { padding: .9rem 1.3rem; display: flex; flex-direction: column;
        justify-content: center; flex: 1 1 155px; min-width: 0; }
    .ov-stat-label { font: 700 .58rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .13em; color: var(--ticker-label); }
    .ov-stat-value { font: 600 clamp(1.05rem, 2vw, 1.35rem)/1.2 'IBM Plex Mono', monospace;
        color: var(--ticker-text); margin-top: .3rem; font-variant-numeric: tabular-nums; }
    .ov-stat-value.pos { color: var(--delta-pos); }
    .ov-stat-value.neg { color: var(--delta-neg); }
    .ov-stat-driver { font: 600 1.02rem/1.3 'IBM Plex Mono', monospace; color: var(--ticker-text);
        margin-top: .4rem; overflow-wrap: anywhere; }
    .ov-stat-sub { font: 400 .74rem 'IBM Plex Sans', sans-serif; color: var(--ticker-label); margin-top: .22rem; }

    /* Section label */
    .ov-section { display: flex; align-items: center; gap: .7rem;
        font: 700 .68rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .18em; color: var(--text); margin: .35rem 0 .5rem 0; }
    .ov-section::before { content: ""; width: 20px; height: 3px; background: var(--accent); }
    .ov-section::after { content: ""; flex: 1; height: 1px; background: var(--line); }

    /* SHAP bars */
    .wf { display: flex; flex-direction: column; gap: .35rem; background: var(--surface);
        border: 1px solid var(--line); border-radius: 8px; padding: .7rem .9rem; }
    .wf-row { display: grid; grid-template-columns: minmax(90px, 1.2fr) 2.4fr auto;
        align-items: center; gap: .6rem; }
    .wf-name { font: 600 .68rem 'IBM Plex Mono', monospace; color: var(--text);
        text-align: right; overflow-wrap: anywhere; }
    .wf-track { position: relative; height: 13px; background: var(--surface2); border-radius: 3px; }
    .wf-track::before { content: ""; position: absolute; left: 50%; top: -2px; bottom: -2px;
        width: 1px; background: var(--line); }
    .wf-fill { position: absolute; top: 2px; bottom: 2px; border-radius: 2px; transition: width .2s ease; }
    .wf-fill.pos { background: var(--pos); }
    .wf-fill.neg { background: var(--neg); }
    .wf-val { font: 600 .74rem 'IBM Plex Mono', monospace; min-width: 54px; text-align: right;
        font-variant-numeric: tabular-nums; }
    .wf-val.pos { color: var(--pos); }
    .wf-val.neg { color: var(--neg); }
    @media (max-width: 560px) {
        .wf-row { grid-template-columns: minmax(70px, 1fr) 2fr auto; gap: .5rem; }
        .wf-name { font-size: .66rem; }
    }

    /* Recommendations + ROI */
    .ov-recs { display: flex; flex-direction: column; gap: .55rem; }
    .ov-rec { display: flex; align-items: flex-start; gap: .85rem; background: var(--surface);
        border: 1px solid var(--line); border-left: 3px solid var(--accent); border-radius: 7px;
        padding: .62rem .95rem; transition: transform .13s ease, box-shadow .13s ease; }
    .ov-rec:hover { transform: translateX(4px); box-shadow: 0 4px 12px rgba(0,0,0,.12); }
    .ov-rec-tag { font: 700 .58rem 'IBM Plex Mono', monospace; letter-spacing: .13em;
        padding: .22rem .5rem; border-radius: 4px; white-space: nowrap; margin-top: 2px; }
    .tag-pos { background: var(--pos-bg); color: var(--pos); }
    .tag-neg { background: var(--neg-bg); color: var(--neg); }
    .tag-neu { background: var(--neu-bg); color: var(--neu); }
    .ov-rec-body { flex: 1; }
    .ov-rec-text { font: 400 .82rem/1.5 'IBM Plex Sans', sans-serif; color: var(--text); }
    .ov-rec-evidence { font: 500 .72rem/1.4 'IBM Plex Mono', monospace; color: var(--muted); margin-top: .2rem; }
    .ov-rec-roi { font: 700 .78rem 'IBM Plex Mono', monospace; color: var(--pos); margin-top: .25rem; }

    /* ROI summary bar */
    .roi-bar-wrap { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
        padding: 1rem 1.1rem; margin-top: .6rem; }
    .roi-bar-row { display: grid; grid-template-columns: minmax(120px, 1.4fr) 3fr auto;
        align-items: center; gap: .6rem; margin-bottom: .45rem; }
    .roi-bar-label { font: 600 .72rem 'IBM Plex Mono', monospace; color: var(--text); text-align: right; }
    .roi-bar-track { height: 18px; background: var(--surface2); border-radius: 4px; position: relative; }
    .roi-bar-fill { height: 100%; border-radius: 4px; background: var(--accent); transition: width .3s ease; }
    .roi-bar-val { font: 700 .74rem 'IBM Plex Mono', monospace; color: var(--pos); min-width: 80px; text-align: right; }

    /* Comparison cards */
    .cmp-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    @media (max-width: 720px) { .cmp-grid { grid-template-columns: 1fr; } }
    .cmp-card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
        padding: 1.1rem 1.3rem; }
    .cmp-card-title { font: 700 .7rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .15em; color: var(--muted); margin-bottom: .6rem; }
    .cmp-value { font: 900 2.2rem/1 'Fraunces', serif; color: var(--number);
        font-variant-numeric: tabular-nums; }
    .cmp-sub { font: 400 .78rem 'IBM Plex Sans', sans-serif; color: var(--muted); margin-top: .3rem; }
    .cmp-delta { display: inline-block; font: 700 .85rem 'IBM Plex Mono', monospace;
        padding: .3rem .7rem; border-radius: 6px; margin-top: .8rem; }
    .cmp-delta.pos { background: var(--pos-bg); color: var(--pos); }
    .cmp-delta.neg { background: var(--neg-bg); color: var(--neg); }

    /* Model card */
    .mc { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
        padding: 1.2rem 1.4rem; }
    .mc-title { font: 700 .9rem 'Fraunces', serif; color: var(--text); margin-bottom: .6rem; }
    .mc-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .8rem; }
    .mc-item { text-align: center; }
    .mc-num { font: 700 1.4rem 'IBM Plex Mono', monospace; color: var(--accent); }
    .mc-label { font: 500 .68rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .1em; color: var(--muted); margin-top: .15rem; }
    .mc-note { font: 400 .78rem/1.6 'IBM Plex Sans', sans-serif; color: var(--muted);
        margin-top: .8rem; border-top: 1px solid var(--line); padding-top: .7rem; }

    /* Model comparison */
    .mdl-table { width: 100%; border-collapse: collapse; font: 400 .78rem 'IBM Plex Sans', sans-serif;
        background: var(--surface); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
    .mdl-table th { font: 700 .62rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .12em; color: var(--muted); text-align: left; padding: .55rem .7rem;
        border-bottom: 2px solid var(--text); background: var(--surface2); }
    .mdl-table td { padding: .5rem .7rem; border-bottom: 1px solid var(--line);
        font-variant-numeric: tabular-nums; color: var(--text); }
    .mdl-table th.num, .mdl-table td.num { text-align: right; font-family: 'IBM Plex Mono', monospace; }
    .mdl-table td:first-child { font-weight: 600; }
    .mdl-table tbody tr { transition: background .13s ease; }
    .mdl-table tbody tr:hover { background: var(--row-hover); }
    .mdl-table tr.highlight { background: var(--pos-bg); }
    .mdl-table tr.highlight td { font-weight: 700; }
    .mdl-table .best { color: var(--pos); font-weight: 700; }
    .mdl-live { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .7rem;
        margin-top: .8rem; }
    .mdl-live-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
        padding: .7rem .9rem; text-align: center; }
    .mdl-live-name { font: 600 .62rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .1em; color: var(--muted); margin-bottom: .3rem; }
    .mdl-live-val { font: 700 1.3rem 'IBM Plex Mono', monospace; color: var(--text);
        font-variant-numeric: tabular-nums; }
    .mdl-live-val.accent { color: var(--accent); }
    .mdl-lift { display: inline-block; font: 700 .8rem 'IBM Plex Mono', monospace;
        padding: .35rem .8rem; border-radius: 6px; background: var(--pos-bg); color: var(--pos);
        margin-top: .6rem; }
    @media (max-width: 600px) {
        .mdl-table { font-size: .68rem; }
        .mdl-table th, .mdl-table td { padding: .4rem .45rem; }
        .mdl-live { grid-template-columns: 1fr 1fr; }
    }

    /* Expander */
    [data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--line);
        border-radius: 10px; color: var(--text); }
    [data-testid="stExpander"] summary { color: var(--text) !important; }
    [data-testid="stExpander"] svg { fill: var(--muted) !important; }

    /* Footer */
    .ov-footer { font: 600 .64rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .18em; color: var(--faint); border-top: 2px solid var(--line);
        margin-top: 2.1rem; padding-top: .85rem; }

    @media (max-width: 720px) {
        .ov-quote { flex-direction: column; }
        .ov-quote-divider { width: auto; height: 1px; margin: 0 1.4rem; }
        .ov-quote-main, .ov-quote-stat { padding: 1rem 1.3rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        * { animation: none !important; transition: none !important; }
    }
"""

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Order Value Predictor", page_icon="🛒", layout="wide")

dark = st.sidebar.toggle("Dark mode", value=True, help="Ink + green theme")
st.markdown(
    f"<style>:root {{ {DARK_VARS if dark else LIGHT_VARS} }}</style>",
    unsafe_allow_html=True,
)
st.markdown(f"<style>{MAIN_CSS}</style>", unsafe_allow_html=True)

st.markdown(
    '<div class="ov-overline">Revenue analytics · Brazilian e-commerce</div>',
    unsafe_allow_html=True,
)
st.title("Order Value Predictor")
st.caption(
    f"{artifact['model_name']} · R² {artifact['metrics']['R2_log']:.2f} on log-target · "
    f"{len(feature_cols)} features · updates live as you adjust inputs"
)

# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------

st.sidebar.header("Customer Profile")
monthly_income = st.sidebar.slider("Monthly Income (BRL)", 500, 50000, 3000, 500)
household_size = st.sidebar.slider("Household Size", 1, 10, 3)
loyalty_tier = st.sidebar.selectbox("Loyalty Tier", ["bronze", "silver", "gold", "platinum"])
gender = st.sidebar.selectbox("Gender", ["male", "female", "other"])
education = st.sidebar.selectbox("Education", ["high_school", "bachelor", "master", "phd", "none"])
preferred_device = st.sidebar.selectbox("Preferred Device", ["mobile", "desktop", "tablet"])
age = st.sidebar.slider("Age", 15, 70, 30)

st.sidebar.header("Session Context")
device_type = st.sidebar.selectbox("Current Device", ["mobile", "desktop", "tablet"], key="dev")
traffic_source = st.sidebar.selectbox("Traffic Source", ["google", "direct", "facebook", "instagram", "email"])
traffic_medium = st.sidebar.selectbox("Traffic Medium", ["organic", "cpc", "direct", "social", "email"])
is_logged_in = st.sidebar.checkbox("Logged In", value=True)
coupon_applied = st.sidebar.checkbox("Coupon Applied", value=False)
discount_pct = st.sidebar.slider("Discount %", 0.0, 25.0, 0.0, 1.0) if coupon_applied else 0.0
session_duration = st.sidebar.slider("Session Duration (min)", 0.5, 60.0, 5.0, 0.5)

st.sidebar.header("Cart & Behavior")
item_count = st.sidebar.slider("Items in Cart", 1, 20, 2)
total_cart_qty = st.sidebar.slider("Total Cart Additions", 1, 30, max(2, item_count))
n_product_views = st.sidebar.slider("Product Views", 0, 50, 5)
n_searches = st.sidebar.slider("Searches", 0, 20, 2)
primary_category = st.sidebar.selectbox(
    "Primary Category",
    ["electronics", "computers", "housewares", "health_beauty", "watches_gifts",
     "sports_leisure", "toys", "furniture_decor", "telephony", "auto"],
)

# ---------------------------------------------------------------------------
# Compute prediction (live, cached)
# ---------------------------------------------------------------------------

result = compute_prediction(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
)

y_brl = result["y_brl"]
lower, upper = result["lower"], result["upper"]
avg_brl = result["avg_brl"]
delta_pct = result["delta_pct"]

# Category context
cat_median = CATEGORY_MEDIANS.get(primary_category, avg_brl)
cat_ratio = y_brl / cat_median if cat_median else 1.0

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_estimate, tab_compare, tab_models, tab_about = st.tabs(
    ["Estimate", "Compare", "Models", "About the model"]
)

# ═══════════════════════════════════════════════════════════════
# TAB 1: ESTIMATE
# ═══════════════════════════════════════════════════════════════
with tab_estimate:
    delta_cls = "pos" if (delta_pct or 0) >= 0 else "neg"
    delta_txt = f"{delta_pct:+.0f}%" if delta_pct is not None else "—"
    avg_txt = f"avg R$ {avg_brl:,.0f}" if avg_brl else "&nbsp;"
    cat_cls = "pos" if cat_ratio >= 1 else "neg"
    cat_txt = f"{cat_ratio:.1f}× median"

    st.markdown(
        f"""
        <div class="ov-quote">
          <div class="ov-quote-main">
            <div class="ov-quote-label">Predicted order value</div>
            <div class="ov-quote-value">R$ {y_brl:,.0f}</div>
            <div class="ov-quote-ci">80% confidence · R$ {lower:,.0f} – R$ {upper:,.0f}</div>
          </div>
          <div class="ov-quote-divider"></div>
          <div class="ov-quote-stat">
            <div class="ov-stat-label">vs. average order</div>
            <div class="ov-stat-value {delta_cls}">{delta_txt}</div>
            <div class="ov-stat-sub">{avg_txt}</div>
          </div>
          <div class="ov-quote-divider"></div>
          <div class="ov-quote-stat">
            <div class="ov-stat-label">vs. {primary_category} median</div>
            <div class="ov-stat-value {cat_cls}">{cat_txt}</div>
            <div class="ov-stat-sub">median R$ {cat_median:,.0f}</div>
          </div>
          <div class="ov-quote-divider"></div>
          <div class="ov-quote-stat">
            <div class="ov-stat-label">strongest driver</div>
            <div class="ov-stat-driver">{result['top_driver']}</div>
            <div class="ov-stat-sub">{result['top_dir']}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # SHAP breakdown
    st.markdown('<div class="ov-section">Contribution breakdown · SHAP</div>', unsafe_allow_html=True)
    factors = result["factors"]
    max_abs = max((abs(sv) for _, sv in factors), default=1.0) or 1.0
    bars_html = []
    for name, sv in factors:
        half = abs(sv) / max_abs * 50
        cls = "pos" if sv > 0 else "neg"
        style = (f"left:50%;width:{half:.1f}%" if sv > 0
                 else f"left:{50 - half:.1f}%;width:{half:.1f}%")
        bars_html.append(
            f'<div class="wf-row"><div class="wf-name">{name}</div>'
            f'<div class="wf-track"><div class="wf-fill {cls}" style="{style}"></div></div>'
            f'<div class="wf-val {cls}">{sv:+.3f}</div></div>'
        )
    st.markdown(f'<div class="wf">{"".join(bars_html)}</div>', unsafe_allow_html=True)
    st.caption(
        "Additive SHAP decomposition in log(1+R$) space — bars to the right raise the "
        "estimate, bars to the left lower it, relative to the average order."
    )

    # Recommendations with ROI
    st.markdown('<div class="ov-section">Recommended actions & ROI</div>', unsafe_allow_html=True)
    adoption = st.slider(
        "Assumed adoption rate", 1, 20, 5, 1,
        help="What % of eligible orders would this recommendation reach?",
    )

    recs = []
    if loyalty_tier in ("bronze", "silver"):
        r = ROI_DATA["loyalty_upgrade"]
        impact = N_ORDERS * (adoption / 100) * r["per_order"]
        recs.append(("LOYALTY", "pos",
                     f"Upgrade incentive: push {loyalty_tier} → next tier.",
                     r["evidence"], f"+R$ {impact:,.0f}"))
    elif loyalty_tier in ("gold", "platinum"):
        recs.append(("LOYALTY", "pos", "Priority support + exclusive offers.",
                     "2.5× bronze→platinum (R$82→R$202)", ""))
    if traffic_source == "google":
        r = ROI_DATA["email_channel"]
        impact = N_ORDERS * (adoption / 100) * r["per_order"]
        recs.append(("CHANNEL", "pos", "Shift budget toward email (higher intent).",
                     r["evidence"], f"+R$ {impact:,.0f}"))
    if device_type == "mobile" and primary_category in ("computers", "electronics"):
        r = ROI_DATA["desktop_opt"]
        impact = N_ORDERS * (adoption / 100) * r["per_order"]
        recs.append(("DESKTOP", "neu", "Desktop nudge for comparison-heavy categories.",
                     r["evidence"], f"+R$ {impact:,.0f}"))
    if item_count <= 2 and n_product_views < 5:
        r = ROI_DATA["cart_upsell"]
        impact = N_ORDERS * (adoption / 100) * r["per_order"]
        recs.append(("UPSELL", "neg", "'Customers also purchased' — low-engagement session.",
                     r["evidence"], f"+R$ {impact:,.0f}"))
    if monthly_income > 5000 and loyalty_tier in ("gold", "platinum"):
        recs.append(("PERSONALIZE", "pos", "Premium recommendations for this segment.",
                     "#1 feature (14%): income × loyalty", ""))
    if coupon_applied:
        recs.append(("COUPON", "neu", f"{discount_pct:.0f}% discount factored in.", "", ""))
    if y_brl > 200:
        recs.append(("HIGH VALUE", "pos", "Premium shipping / bundle discount.", "", ""))
    elif y_brl < 50:
        recs.append(("LOW VALUE", "neg", "Cart upsell / free-shipping nudge.", "", ""))

    rec_col, roi_col = st.columns([1.2, 1])
    with rec_col:
        if recs:
            rec_html = ""
            for tag, tone, text, evidence, roi in recs:
                ev = f'<div class="ov-rec-evidence">{evidence}</div>' if evidence else ""
                ro = f'<div class="ov-rec-roi">{roi}</div>' if roi else ""
                rec_html += (
                    f'<div class="ov-rec"><span class="ov-rec-tag tag-{tone}">{tag}</span>'
                    f'<div class="ov-rec-body"><div class="ov-rec-text">{text}</div>{ev}{ro}</div></div>'
                )
            st.markdown(f'<div class="ov-recs">{rec_html}</div>', unsafe_allow_html=True)
        else:
            st.caption("No specific recommendations triggered for this profile.")

    with roi_col:
        roi_items = [(r["label"], N_ORDERS * (adoption / 100) * r["per_order"])
                     for r in ROI_DATA.values()]
        roi_items.sort(key=lambda x: x[1], reverse=True)
        max_roi = roi_items[0][1] if roi_items else 1
        roi_html = ""
        for label, val in roi_items:
            pct = val / max_roi * 100
            roi_html += (
                f'<div class="roi-bar-row">'
                f'<div class="roi-bar-label">{label}</div>'
                f'<div class="roi-bar-track"><div class="roi-bar-fill" style="width:{pct:.0f}%"></div></div>'
                f'<div class="roi-bar-val">+R$ {val:,.0f}</div></div>'
            )
        st.markdown(
            f'<div class="roi-bar-wrap">'
            f'<div style="font:700 .62rem \'IBM Plex Mono\',monospace;text-transform:uppercase;'
            f'letter-spacing:.12em;color:var(--muted);margin-bottom:.5rem">'
            f'Revenue at {adoption}% adoption · {N_ORDERS:,} orders</div>'
            f'{roi_html}</div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "Per-cohort estimates (97,584 orders). Correlational upper bounds — confirm with A/B testing."
    )

# ═══════════════════════════════════════════════════════════════
# TAB 2: COMPARE
# ═══════════════════════════════════════════════════════════════
with tab_compare:
    st.markdown('<div class="ov-section">Scenario comparison</div>', unsafe_allow_html=True)
    st.caption(
        "Scenario A uses your sidebar inputs. Adjust Scenario B to see how the prediction changes. "
        "The report's headline example: bronze/mobile/1-item → R$83 vs platinum/desktop/5-item → R$520 (6.3×)."
    )

    col_a, col_b = st.columns(2)
    with col_b:
        st.markdown("**Scenario B**")
        b_income = st.slider("Monthly Income (BRL)", 500, 50000, 15000, 500, key="b_inc")
        b_tier = st.selectbox("Loyalty Tier", ["bronze", "silver", "gold", "platinum"],
                              index=3, key="b_tier")
        b_device = st.selectbox("Device", ["mobile", "desktop", "tablet"], index=1, key="b_dev")
        b_items = st.slider("Items in Cart", 1, 20, 5, key="b_items")
        b_views = st.slider("Product Views", 0, 50, 15, key="b_views")
        b_source = st.selectbox("Traffic Source",
                                ["google", "direct", "facebook", "instagram", "email"],
                                index=4, key="b_src")
        b_category = st.selectbox(
            "Category",
            ["electronics", "computers", "housewares", "health_beauty", "watches_gifts",
             "sports_leisure", "toys", "furniture_decor", "telephony", "auto"],
            index=1, key="b_cat")

    result_b = compute_prediction(
        b_income, 3, b_tier, "male", "bachelor", b_device, 30,
        b_device, b_source, "organic", True, False, 0.0, 8.0,
        b_items, max(b_items, 3), b_views, 3, b_category,
    )

    y_a, y_b = y_brl, result_b["y_brl"]
    diff = y_b - y_a
    ratio = y_b / y_a if y_a else 1.0
    diff_cls = "pos" if diff >= 0 else "neg"

    st.markdown(
        f"""
        <div class="cmp-grid">
          <div class="cmp-card">
            <div class="cmp-card-title">Scenario A · your inputs</div>
            <div class="cmp-value">R$ {y_a:,.0f}</div>
            <div class="cmp-sub">{loyalty_tier} · {device_type} · {item_count} item(s) · {primary_category}</div>
          </div>
          <div class="cmp-card">
            <div class="cmp-card-title">Scenario B</div>
            <div class="cmp-value">R$ {y_b:,.0f}</div>
            <div class="cmp-sub">{b_tier} · {b_device} · {b_items} item(s) · {b_category}</div>
          </div>
        </div>
        <div style="text-align:center;margin-top:.8rem">
          <span class="cmp-delta {diff_cls}">
            {'+' if diff >= 0 else ''}R$ {diff:,.0f} · {ratio:.1f}× {'higher' if diff >= 0 else 'lower'}
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ═══════════════════════════════════════════════════════════════
# TAB 3: MODELS
# ═══════════════════════════════════════════════════════════════
with tab_models:
    st.markdown('<div class="ov-section">Model comparison</div>', unsafe_allow_html=True)
    st.caption(
        "All models trained on the same time-based split (train < Apr 2018, test ≥ Apr 2018). "
        "The baseline uses only real Olist features (89); the full models add synthetic "
        "behavioural features (182 total). Pricing models add product-level price estimates."
    )

    # Static comparison table (test-set metrics from training)
    model_rows = [
        ("XGBoost — real Olist only (baseline)", "baseline_real", 89, False),
        ("XGBoost — full (deployed)", "best", 182, True),
        ("LightGBM — full", "lgbm", 182, False),
        ("XGBoost + product pricing", "xgb_pricing", 186, False),
        ("LightGBM + product pricing", "lgbm_pricing", 186, False),
    ]
    # Collect metrics (defensive — normalize key names across artifacts)
    def _m(art, *keys):
        """Get metric value trying multiple key names."""
        m = art.get("metrics", {})
        for k in keys:
            if k in m:
                return m[k]
        return None

    all_artifacts = {"best": artifact}
    all_artifacts.update(comparison_models)

    table_html = (
        '<table class="mdl-table"><thead><tr>'
        '<th>Model</th><th class="num">Features</th><th class="num">R²</th>'
        '<th class="num">MAE</th><th class="num">WAPE</th><th class="num">MedAPE</th>'
        '</tr></thead><tbody>'
    )
    best_mae = 999.0
    for _, k, _, _ in model_rows:
        art = all_artifacts.get(k)
        if art:
            v = _m(art, "MAE", "MAE_BRL")
            if v is not None:
                best_mae = min(best_mae, v)
    for name, key, n_feat, is_deployed in model_rows:
        art = all_artifacts.get(key)
        if not art:
            continue
        r2 = _m(art, "R2_log")
        mae = _m(art, "MAE", "MAE_BRL")
        wape = _m(art, "WAPE", "WAPE_%")
        medape = _m(art, "MedAPE", "MedAPE_%")
        if r2 is None or mae is None:
            continue
        cls = ' class="highlight"' if is_deployed else ""
        mae_cls = ' class="best"' if abs(mae - best_mae) < 0.01 else ""
        table_html += (
            f'<tr{cls}><td>{name}</td><td class="num">{n_feat}</td>'
            f'<td class="num">{r2:.3f}</td>'
            f'<td class="num"{mae_cls}>R$ {mae:.0f}</td>'
            f'<td class="num">{wape:.1f}%</td>'
            f'<td class="num">{medape:.1f}%</td></tr>'
        )
    table_html += "</tbody></table>"
    st.markdown(table_html, unsafe_allow_html=True)

    # Baseline lift callout
    bl_art = all_artifacts.get("baseline_real")
    fu_art = all_artifacts.get("best")
    if bl_art and fu_art:
        bl_r2 = _m(bl_art, "R2_log")
        bl_mae = _m(bl_art, "MAE", "MAE_BRL")
        fu_r2 = _m(fu_art, "R2_log")
        fu_mae = _m(fu_art, "MAE", "MAE_BRL")
        if bl_r2 and bl_mae and fu_r2 and fu_mae:
            r2_lift = (fu_r2 - bl_r2) / bl_r2 * 100
            mae_drop = bl_mae - fu_mae
            mae_pct = mae_drop / bl_mae * 100
            st.markdown(
                f'<div style="text-align:center;margin:.8rem 0">'
                f'<span class="mdl-lift">Synthetic data lift: +{r2_lift:.0f}% R² · '
                f'−R$ {mae_drop:.0f} MAE (−{mae_pct:.0f}%)</span></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Interpretation: assuming real-world clickstream data behaves with these "
                "correlation properties, our pipeline processes it to achieve this lift "
                "over a real-data-only baseline."
            )

    # Live predictions from all models
    st.markdown('<div class="ov-section">Live predictions · your inputs</div>', unsafe_allow_html=True)
    live = predict_all_models(
        monthly_income, household_size, loyalty_tier, gender, education,
        preferred_device, age, device_type, traffic_source, traffic_medium,
        is_logged_in, coupon_applied, discount_pct, session_duration,
        item_count, total_cart_qty, n_product_views, n_searches, primary_category,
    )
    live_cards = [
        ("Baseline (real only)", live.get("baseline"), False),
        ("XGBoost (deployed)", live.get("xgb_full"), True),
        ("LightGBM", live.get("lgbm"), False),
        ("XGB + Pricing", live.get("xgb_pricing"), False),
        ("LGBM + Pricing", live.get("lgbm_pricing"), False),
    ]
    cards_html = '<div class="mdl-live">'
    for label, val, is_main in live_cards:
        if val is None:
            continue
        val_cls = "mdl-live-val accent" if is_main else "mdl-live-val"
        cards_html += (
            f'<div class="mdl-live-card"><div class="mdl-live-name">{label}</div>'
            f'<div class="{val_cls}">R$ {val:,.0f}</div></div>'
        )
    cards_html += "</div>"
    st.markdown(cards_html, unsafe_allow_html=True)

    # Delta from baseline
    if live.get("baseline") and live.get("xgb_full"):
        delta = live["xgb_full"] - live["baseline"]
        delta_pct = delta / live["baseline"] * 100 if live["baseline"] else 0
        st.markdown(
            f'<div style="text-align:center;margin-top:.6rem">'
            f'<span class="cmp-delta {"pos" if delta >= 0 else "neg"}">'
            f'{"+" if delta >= 0 else ""}R$ {delta:,.0f} vs baseline ({delta_pct:+.0f}%)'
            f'</span></div>',
            unsafe_allow_html=True,
        )

# ═══════════════════════════════════════════════════════════════
# TAB 4: ABOUT THE MODEL
# ═══════════════════════════════════════════════════════════════
with tab_about:
    st.markdown('<div class="ov-section">Model card</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="mc">
          <div class="mc-title">{artifact['model_name']} · L1 loss · {len(feature_cols)} features</div>
          <div class="mc-grid">
            <div class="mc-item"><div class="mc-num">0.79</div><div class="mc-label">R² (variance explained)</div></div>
            <div class="mc-item"><div class="mc-num">R$ 48</div><div class="mc-label">MAE (avg error)</div></div>
            <div class="mc-item"><div class="mc-num">29%</div><div class="mc-label">WAPE (weighted % error)</div></div>
            <div class="mc-item"><div class="mc-num">22%</div><div class="mc-label">MedAPE (typical % error)</div></div>
            <div class="mc-item"><div class="mc-num">65,124</div><div class="mc-label">Training orders</div></div>
            <div class="mc-item"><div class="mc-num">32,460</div><div class="mc-label">Test orders (held-out)</div></div>
          </div>
          <div class="mc-note">
            <strong>Split:</strong> time-based — trained on orders before Apr 2018, tested on orders after.
            No temporal leakage.<br><br>
            <strong>Key finding:</strong> 13 of the top 20 most important features are synthetic behavioural
            features (session duration, cart additions, traffic source, loyalty tier). The single most
            important feature is <code>income × loyalty</code> (14% importance).<br><br>
            <strong>What it can't do:</strong> behavioural data is synthetic (value-conditioned), not observed
            from real clickstream. The model under-predicts very high-value orders (top quartile accounts for
            ~64% of total error). Product-level pricing is absent — within a single category, order values
            span 5–9×.<br><br>
            <strong>Confidence interval:</strong> 80% CI shown in the estimate, derived from residual
            std = 0.35 in log-space. Half of all test predictions land within 22% of the true value.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="ov-footer">Predicting Customer Order Value · Business Analytics · Group 13</div>',
    unsafe_allow_html=True,
)
