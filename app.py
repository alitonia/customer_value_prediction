"""Standalone Streamlit app for HuggingFace Spaces / Streamlit Cloud deployment.

Loads the model directly (no FastAPI dependency) so it runs as a
single-process Streamlit Space. The estimate updates live as inputs change
(debounced via result caching + Streamlit's rerun coalescing) and supports a
dark (ink + green) / light (ink + gold) theme.

Usage (local):
    streamlit run app.py

HF Spaces: auto-detected via sdk: streamlit in README frontmatter.
"""

# Pin native thread pools BEFORE numpy/xgboost/lightgbm/shap load.
# Prevents OpenMP thread-contention segfaults in Streamlit's script thread.
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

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


class _MLClient:
    """Talks to a standalone ML worker subprocess over pickled stdin/stdout.

    The worker is a fresh `python ml_worker_server.py` process, so a native crash
    in the ML libraries cannot take down the Streamlit server.
    """

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def _ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve().parent / "ml_worker_server.py")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )

    def call(self, fn_name, arg=None):
        with self.lock:
            last_err = None
            for _ in range(2):
                self._ensure()
                try:
                    pickle.dump({"fn": fn_name, "arg": arg}, self.proc.stdin)
                    self.proc.stdin.flush()
                    resp = pickle.load(self.proc.stdout)
                    if resp.get("ok"):
                        return resp["result"]
                    raise RuntimeError(resp.get("error", "worker error"))
                except (BrokenPipeError, EOFError, OSError) as e:
                    last_err = e
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                    self.proc = None
            raise RuntimeError(f"ML worker unavailable: {last_err}")


@st.cache_resource
def _ml_client():
    return _MLClient()


def _ml_call(fn_name, arg=None):
    """Call a function in the ML worker subprocess (auto-restarts on crash)."""
    return _ml_client().call(fn_name, arg)


def _input_dict(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
    seller_avg_price,
):
    return dict(
        monthly_income=monthly_income, household_size=household_size,
        loyalty_tier=loyalty_tier, gender=gender, education=education,
        preferred_device=preferred_device, age=age, device_type=device_type,
        traffic_source=traffic_source, traffic_medium=traffic_medium,
        is_logged_in=is_logged_in, coupon_applied=coupon_applied,
        discount_pct=discount_pct, session_duration=session_duration,
        item_count=item_count, total_cart_qty=total_cart_qty,
        n_product_views=n_product_views, n_searches=n_searches,
        primary_category=primary_category, seller_avg_price=seller_avg_price,
    )


@st.cache_data(show_spinner="Loading customer landscape…", max_entries=4)
def _landscape_data():
    """Static customer landscape (computed once in the worker subprocess)."""
    return _ml_call("landscape")


@st.cache_data(show_spinner="Locating you in the landscape…", max_entries=256)
def _customer_position(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
    seller_avg_price,
):
    """Project the current customer into the landscape (worker subprocess)."""
    return _ml_call("project", _input_dict(
        monthly_income, household_size, loyalty_tier, gender, education,
        preferred_device, age, device_type, traffic_source, traffic_medium,
        is_logged_in, coupon_applied, discount_pct, session_duration,
        item_count, total_cart_qty, n_product_views, n_searches, primary_category,
        seller_avg_price,
    ))


# ---------------------------------------------------------------------------
# Monitoring data loaders (read precomputed artifacts — no native ML, so these
# run in the main Streamlit process, not the worker)
# ---------------------------------------------------------------------------
MON_DIR = Path(__file__).resolve().parent / "monitoring"


@st.cache_data(show_spinner=False, max_entries=2)
def _load_drift_report():
    with open(MON_DIR / "drift_report.json") as f:
        return json.load(f)


@st.cache_data(show_spinner=False, max_entries=4)
def _load_evidently_html(name):
    p = MON_DIR / name
    return p.read_text(encoding="utf-8") if p.exists() else None


@st.cache_data(show_spinner=False, max_entries=2)
def _sim_monitoring():
    """Simulated monitoring time-series for visual effect only (no live traffic yet).

    Seeded so the series is stable across reruns but looks like a real feed.
    """
    rng = np.random.default_rng(20260725)
    n = 30
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n, freq="D")

    # Rolling WAPE fluctuating around the 29% test value, kept under the 35% trigger
    wape = 29.0 + np.cumsum(rng.normal(0, 0.5, n)) * 0.22 + rng.normal(0, 0.6, n)
    wape = np.clip(wape, 26.5, 33.5)
    mae = 48.0 * (wape / 29.0) + rng.normal(0, 1.4, n)

    # Daily prediction volume with weekly seasonality (lower on weekends)
    wd = np.array([d.weekday() for d in dates])
    seasonal = np.where(wd < 5, 1.0, 0.72)
    volume = (4200 * seasonal + rng.normal(0, 350, n)).clip(1800, 7000).astype(int)

    # PSI over time for a few features; n_product_views drifts upward (the alert)
    psi_defs = [("n_product_views", 5.5, True), ("seller_item_count", 0.10, False),
                ("traffic_source_email", 0.006, False), ("is_logged_in", 0.005, False)]
    psi_series = {}
    for fname, base, drifting in psi_defs:
        if drifting:
            s = base * (0.25 + np.linspace(0, 1, n)) + rng.normal(0, 0.15, n)
        else:
            s = base + rng.normal(0, base * 0.3 + 0.002, n)
        psi_series[fname] = np.clip(s, 0, None)

    latency = np.clip(42 + rng.normal(0, 4, n), 25, 80)

    return {
        "dates": [d.strftime("%b %d") for d in dates],
        "wape": wape.tolist(), "mae": mae.tolist(),
        "volume": volume.tolist(), "psi_series": psi_series,
        "latency": latency.tolist(),
    }


# ---------------------------------------------------------------------------
# Interpretability loaders (global importance + partial dependence) — computed
# in the worker, cached per input so the UI stays snappy.
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading feature importances…", max_entries=2)
def _global_importance():
    return _ml_call("global_importance")


@st.cache_data(show_spinner="Computing partial dependence…", max_entries=32)
def _pdp(feature):
    return _ml_call("partial_dependence", {"feature": feature, "n_grid": 20, "n_sample": 1200})


# Raw input features offered in the PDP selector → display labels
PDP_FEATURES = {
    "monthly_income": "Monthly income (R$)",
    "age": "Age",
    "household_size": "Household size",
    "session_duration_min": "Session duration (min)",
    "item_count": "Items in cart",
    "total_cart_qty": "Cart additions",
    "n_product_views": "Product views",
    "n_searches": "Searches",
    "discount_amount_pct": "Discount (%)",
}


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


# ---------------------------------------------------------------------------
# Prediction (cached — acts as the debounce for live updates)
# ---------------------------------------------------------------------------


def build_feature_row(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
):
    """Build the aligned 182-feature row for a customer profile."""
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
    return df[feature_cols]


@st.cache_data(show_spinner="Estimating order value…", max_entries=512)
def compute_prediction(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
    seller_avg_price,
):
    """Predict + SHAP breakdown, run in the isolated worker subprocess."""
    return _ml_call("predict", _input_dict(
        monthly_income, household_size, loyalty_tier, gender, education,
        preferred_device, age, device_type, traffic_source, traffic_medium,
        is_logged_in, coupon_applied, discount_pct, session_duration,
        item_count, total_cart_qty, n_product_views, n_searches, primary_category,
        seller_avg_price,
    ))


@st.cache_data(show_spinner=False, max_entries=256)
def predict_all_models(
    monthly_income, household_size, loyalty_tier, gender, education,
    preferred_device, age, device_type, traffic_source, traffic_medium,
    is_logged_in, coupon_applied, discount_pct, session_duration,
    item_count, total_cart_qty, n_product_views, n_searches, primary_category,
    seller_avg_price,
):
    """Run all comparison models on the same input (worker subprocess)."""
    return _ml_call("predict_all", _input_dict(
        monthly_income, household_size, loyalty_tier, gender, education,
        preferred_device, age, device_type, traffic_source, traffic_medium,
        is_logged_in, coupon_applied, discount_pct, session_duration,
        item_count, total_cart_qty, n_product_views, n_searches, primary_category,
        seller_avg_price,
    ))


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

    /* Keep content fully visible during reruns (no full-screen dim/blur) */
    [data-testid="stAppViewContainer"] > div,
    .stApp [data-testid="stVerticalBlock"],
    [data-testid="stMainBlockContainer"] { opacity: 1 !important; filter: none !important; }
    [data-testid="stStatusWidget"] { display: none !important; }

    /* Sidebar loading indicator */
    .ov-status { display: flex; align-items: center; gap: .55rem;
        font: 600 .66rem 'IBM Plex Mono', monospace; text-transform: uppercase;
        letter-spacing: .14em; color: var(--sb-label); padding: .45rem .7rem;
        border: 1px solid var(--sb-widget-border); border-radius: 6px;
        background: var(--sb-widget-bg); margin-bottom: .9rem; }
    .ov-status .dot { width: 8px; height: 8px; border-radius: 50%; flex: 0 0 8px;
        background: var(--sb-thumb); animation: ov-pulse 1s ease-in-out infinite; }
    .ov-status.ready .dot { animation: none; background: var(--delta-pos); }
    .ov-status.ready { color: var(--delta-pos); }
    @keyframes ov-pulse { 0%,100% { opacity: 1; transform: scale(1);} 50% { opacity: .35; transform: scale(.65);} }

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
_status_slot = st.sidebar.empty()
_status_slot.markdown(
    '<div class="ov-status"><span class="dot"></span>Computing…</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f"<style>:root {{ {DARK_VARS if dark else LIGHT_VARS} }}</style>",
    unsafe_allow_html=True,
)
st.markdown(f"<style>{MAIN_CSS}</style>", unsafe_allow_html=True)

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

st.sidebar.header("Seller / Product context")
seller_avg_price = st.sidebar.slider(
    "Seller avg item price (R$)", 10, 1000, 120, 5,
    help="The seller's historical average item price — the model's single most important feature.",
)

# ---------------------------------------------------------------------------
# View selector — lazy: only the active view runs its heavy computation
# ---------------------------------------------------------------------------

active = st.segmented_control(
    "View", ["Estimate", "Compare", "Models", "Where you fit", "Monitoring"],
    default="Estimate", label_visibility="collapsed",
)

# compute_prediction (SHAP + XGBoost) is shared by Estimate, Compare, Where you fit.
# The Models view uses its own multi-model routine instead, so we skip it there.
if active in ("Estimate", "Compare", "Where you fit"):
    result = compute_prediction(
        monthly_income, household_size, loyalty_tier, gender, education,
        preferred_device, age, device_type, traffic_source, traffic_medium,
        is_logged_in, coupon_applied, discount_pct, session_duration,
        item_count, total_cart_qty, n_product_views, n_searches, primary_category,
        seller_avg_price,
    )
    y_brl = result["y_brl"]
    lower, upper = result["lower"], result["upper"]
    avg_brl = result["avg_brl"]
    delta_pct = result["delta_pct"]
    cat_median = CATEGORY_MEDIANS.get(primary_category, avg_brl)
    cat_ratio = y_brl / cat_median if cat_median else 1.0

# ═══════════════════════════════════════════════════════════════
# TAB 1: ESTIMATE
# ═══════════════════════════════════════════════════════════════
if active == "Estimate":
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

    # Two-column layout: SHAP breakdown (left) + Recommendations & ROI (right)
    shap_col, recs_col = st.columns([1.35, 1])

    with shap_col:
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
            "Additive SHAP decomposition in log(1+R$) — bars right raise the estimate, "
            "left lower it, vs the average order."
        )

    with recs_col:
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
elif active == "Compare":
    st.markdown('<div class="ov-section">Scenario comparison</div>', unsafe_allow_html=True)

    # Scenario B inputs in a compact 2-col grid
    b1, b2, b3 = st.columns(3)
    with b1:
        b_tier = st.selectbox("Loyalty Tier", ["bronze", "silver", "gold", "platinum"],
                              index=3, key="b_tier")
        b_device = st.selectbox("Device", ["mobile", "desktop", "tablet"], index=1, key="b_dev")
    with b2:
        b_items = st.slider("Items in Cart", 1, 20, 5, key="b_items")
        b_views = st.slider("Product Views", 0, 50, 15, key="b_views")
    with b3:
        b_source = st.selectbox("Traffic Source",
                                ["google", "direct", "facebook", "instagram", "email"],
                                index=4, key="b_src")
        b_category = st.selectbox(
            "Category",
            ["electronics", "computers", "housewares", "health_beauty", "watches_gifts",
             "sports_leisure", "toys", "furniture_decor", "telephony", "auto"],
            index=1, key="b_cat")
    b_income = 15000  # fixed for B to keep it compact

    result_b = compute_prediction(
        b_income, 3, b_tier, "male", "bachelor", b_device, 30,
        b_device, b_source, "organic", True, False, 0.0, 8.0,
        b_items, max(b_items, 3), b_views, 3, b_category,
        seller_avg_price,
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
        <div style="text-align:center;margin-top:.6rem">
          <span class="cmp-delta {diff_cls}">
            {'+' if diff >= 0 else ''}R$ {diff:,.0f} · {ratio:.1f}× {'higher' if diff >= 0 else 'lower'}
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Scenario A uses your sidebar inputs. Scenario B income is fixed at R$15,000. "
        "Report headline: bronze/mobile/1-item → R$83 vs platinum/desktop/5-item → R$520 (6.3×)."
    )

# ═══════════════════════════════════════════════════════════════
# TAB 3: MODELS
# ═══════════════════════════════════════════════════════════════
elif active == "Models":
    # Live predictions from all models (first — responds to your inputs)
    st.markdown('<div class="ov-section">Live predictions · your inputs</div>', unsafe_allow_html=True)
    live = predict_all_models(
        monthly_income, household_size, loyalty_tier, gender, education,
        preferred_device, age, device_type, traffic_source, traffic_medium,
        is_logged_in, coupon_applied, discount_pct, session_duration,
        item_count, total_cart_qty, n_product_views, n_searches, primary_category,
        seller_avg_price,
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

    # Model comparison (test-set metrics)
    st.markdown('<div class="ov-section">Model comparison · held-out test set</div>', unsafe_allow_html=True)
    st.caption(
        "All models trained on the same time-based split (train < Apr 2018, test ≥ Apr 2018). "
        "The baseline uses only real Olist features (89); the full models add synthetic "
        "behavioural features (182 total). Pricing models add product-level price estimates."
    )

    # Static comparison table — metrics hardcoded from the held-out test set so all
    # models always render (independent of whether the artifact files load here).
    # (name, features, deployed, R², MAE, WAPE%, MedAPE%)
    model_rows = [
        ("XGBoost — real Olist only (baseline)", 89, False, 0.624, 62.7, 38.1, 24.7),
        ("XGBoost — full (deployed)", 182, True, 0.794, 48.3, 29.4, 21.6),
        ("LightGBM — full", 182, False, 0.791, 48.6, 29.6, 22.0),
        ("XGBoost + product pricing", 186, False, 0.655, 63.2, 38.4, 29.4),
        ("LightGBM + product pricing", 186, False, 0.633, 64.9, 39.5, 29.8),
    ]
    best_mae = min(r[4] for r in model_rows)
    table_html = (
        '<table class="mdl-table"><thead><tr>'
        '<th>Model</th><th class="num">Features</th><th class="num">R²</th>'
        '<th class="num">MAE</th><th class="num">WAPE</th><th class="num">MedAPE</th>'
        '</tr></thead><tbody>'
    )
    for name, n_feat, is_deployed, r2, mae, wape, medape in model_rows:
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

    # Baseline lift callout (full model vs real-only baseline)
    r2_lift = (0.794 - 0.624) / 0.624 * 100
    mae_drop = 62.7 - 48.3
    mae_pct = mae_drop / 62.7 * 100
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

    # ---- Global feature importance (top 20, synthetic vs real) ----
    st.markdown('<div class="ov-section">Global feature importance · top 20</div>', unsafe_allow_html=True)
    if dark:
        gi_paper, gi_bg, gi_font, gi_grid = "#0C100D", "#141B16", "#E4ECE6", "#24302A"
        synth_c, real_c = "#34D399", "#94A3B8"
    else:
        gi_paper, gi_bg, gi_font, gi_grid = "#FBFAF7", "#FFFFFF", "#201D19", "#E2DCCF"
        synth_c, real_c = "#0E8A4C", "#64748B"

    gi = _global_importance()
    names = [g["name"] for g in gi][::-1]
    imps = [g["importance"] for g in gi][::-1]
    colors = [synth_c if g["synthetic"] else real_c for g in gi][::-1]
    fig_gi = go.Figure(go.Bar(
        x=imps, y=names, orientation="h", marker_color=colors,
        hovertemplate="%{y}<br>importance=%{x:.4f}<extra></extra>",
    ))
    fig_gi.update_layout(
        paper_bgcolor=gi_paper, plot_bgcolor=gi_bg,
        font=dict(family="IBM Plex Sans, sans-serif", color=gi_font, size=11),
        margin=dict(l=10, r=10, t=10, b=10), height=520,
        xaxis=dict(title="Gain importance", gridcolor=gi_grid),
        yaxis=dict(gridcolor=gi_grid, tickfont=dict(size=10)),
    )
    st.plotly_chart(fig_gi, use_container_width=True)
    n_synth = sum(1 for g in gi if g["synthetic"])
    st.markdown(
        f'<div style="font:500 .78rem \'IBM Plex Sans\',sans-serif;color:var(--muted)">'
        f'<span style="color:{synth_c}">■</span> synthetic behavioural &nbsp;&nbsp;'
        f'<span style="color:{real_c}">■</span> real Olist &nbsp;&nbsp;—&nbsp;&nbsp;'
        f'<b style="color:var(--text)">{n_synth} of the top 20</b> features are synthetic, '
        f'confirming the generated behavioural data carries the predictive signal.</div>',
        unsafe_allow_html=True,
    )

    # ---- Partial dependence (marginal effect of one feature) ----
    st.markdown('<div class="ov-section">Partial dependence · marginal effect</div>', unsafe_allow_html=True)
    pdp_avail = {k: v for k, v in PDP_FEATURES.items() if k in preprocessor["numerical_cols"]}
    sel_feat = st.selectbox(
        "Feature to vary", options=list(pdp_avail.keys()),
        format_func=lambda k: pdp_avail[k], key="pdp_feat",
    )
    pd = _pdp(sel_feat)
    if pd.get("grid_raw"):
        pd_accent = "#4ADE80" if dark else "#C8102E"
        fig_pd = go.Figure(go.Scatter(
            x=pd["grid_raw"], y=pd["avg_brl"], mode="lines",
            line=dict(color=pd_accent, width=3),
            hovertemplate=f"{pdp_avail[sel_feat]}=%{{x:.1f}}<br>avg order R$%{{y:,.0f}}<extra></extra>",
        ))
        # Mark where the current customer sits on this feature
        cust_raw_map = {
            "monthly_income": monthly_income, "age": age, "household_size": household_size,
            "session_duration_min": session_duration, "item_count": item_count,
            "total_cart_qty": total_cart_qty, "n_product_views": n_product_views,
            "n_searches": n_searches, "discount_amount_pct": discount_pct,
        }
        if sel_feat in cust_raw_map:
            fig_pd.add_vline(
                x=cust_raw_map[sel_feat], line_color=gi_font, line_dash="dash", line_width=1.5,
                annotation_text="you", annotation_position="top",
            )
        fig_pd.update_layout(
            paper_bgcolor=gi_paper, plot_bgcolor=gi_bg,
            font=dict(family="IBM Plex Sans, sans-serif", color=gi_font, size=11),
            margin=dict(l=10, r=10, t=14, b=10), height=340,
            xaxis=dict(title=pdp_avail[sel_feat], gridcolor=gi_grid),
            yaxis=dict(title="Avg predicted order value (R$)", gridcolor=gi_grid),
        )
        st.plotly_chart(fig_pd, use_container_width=True)
        st.caption(
            "Average predicted order value across a 1,200-order sample as this feature varies "
            "(all other features held as observed). The dashed line marks your current input."
        )
    else:
        st.caption("Partial dependence unavailable for this feature.")

# ═══════════════════════════════════════════════════════════════
# TAB 4: WHERE YOU FIT
# ═══════════════════════════════════════════════════════════════
elif active == "Where you fit":
    # Heavy work (parquet load + PCA + K-means) runs in an isolated subprocess,
    # so a native crash there cannot take down the Streamlit server.
    land = _landscape_data()
    cust = _customer_position(
        monthly_income, household_size, loyalty_tier, gender, education,
        preferred_device, age, device_type, traffic_source, traffic_medium,
        is_logged_in, coupon_applied, discount_pct, session_duration,
        item_count, total_cart_qty, n_product_views, n_searches, primary_category,
        seller_avg_price,
    )

    # Theme-aware plotly palette
    if dark:
        paper, plot_bg, font_c, grid_c = "#0C100D", "#141B16", "#E4ECE6", "#24302A"
        accent = "#4ADE80"
        you_color = "#FFB000"          # gold — distinct from every cluster hue
    else:
        paper, plot_bg, font_c, grid_c = "#FBFAF7", "#FFFFFF", "#201D19", "#E2DCCF"
        accent = "#C8102E"
        you_color = "#E8590C"          # vivid orange
    # Cool/neutral cluster hues so the warm "you" color always stands apart
    cluster_colors = ["#4C78A8", "#54A24B", "#B47CC7", "#4FC1C9", "#9D9D9D"]

    def _rgba(hex_color, alpha):
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    base_layout = dict(
        paper_bgcolor=paper, plot_bgcolor=plot_bg,
        font=dict(family="IBM Plex Sans, sans-serif", color=font_c, size=11),
        margin=dict(l=10, r=10, t=40, b=10),
    )

    # Customer projection (computed in the worker subprocess)
    cust_coord = np.array(cust["coord"])
    cust_cluster = cust["cluster"]

    coords = land["coords"]
    labels = land["labels"]
    values = land["values"]
    raw = land["raw"]
    raw_cols = land["raw_cols"]
    cust_raw = np.array([monthly_income, session_duration, total_cart_qty,
                         n_product_views, item_count, n_searches], dtype=float)

    c_mask = labels == cust_cluster
    cluster_avg = float(values[c_mask].mean())
    cluster_pct = float(c_mask.mean() * 100)
    overall_avg = float(values.mean())

    st.markdown('<div class="ov-section">Customer landscape · where you fit</div>', unsafe_allow_html=True)

    # Row 1: PCA scatter (left) + cluster summary (right)
    sc_col, info_col = st.columns([1.5, 1])
    with sc_col:
        ve = land["var_explained"]
        fig = go.Figure()
        for c in range(5):
            m = labels == c
            fig.add_trace(go.Scattergl(
                x=coords[m, 0], y=coords[m, 1], mode="markers",
                marker=dict(size=5, color=cluster_colors[c], opacity=0.5),
                name=f"Cluster {c + 1}",
                customdata=values[m],
                hovertemplate="Order R$%{customdata:,.0f}<extra>Cluster " + str(c + 1) + "</extra>",
            ))
        fig.add_trace(go.Scatter(
            x=[cust_coord[0]], y=[cust_coord[1]], mode="markers+text",
            marker=dict(size=18, color=you_color, symbol="star",
                        line=dict(width=2, color="white")),
            text=["  You"], textposition="middle right",
            textfont=dict(color=you_color, size=13),
            name="This customer",
            customdata=[y_brl],
            hovertemplate="You · predicted R$%{customdata:,.0f}<extra></extra>",
        ))
        fig.update_layout(
            **base_layout, height=420,
            xaxis=dict(title=f"PC1 ({ve[0]*100:.0f}% var)", gridcolor=grid_c, zerolinecolor=grid_c),
            yaxis=dict(title=f"PC2 ({ve[1]*100:.0f}% var)", gridcolor=grid_c, zerolinecolor=grid_c),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    with info_col:
        delta_vs_cluster = y_brl - cluster_avg
        dvc_cls = "pos" if delta_vs_cluster >= 0 else "neg"
        st.markdown(
            f"""
            <div class="mc" style="margin-top:.2rem">
              <div class="mc-title">Your cluster · #{cust_cluster + 1}</div>
              <div class="mc-grid" style="grid-template-columns:1fr 1fr">
                <div class="mc-item"><div class="mc-num">{cluster_pct:.0f}%</div>
                  <div class="mc-label">of customers</div></div>
                <div class="mc-item"><div class="mc-num">R$ {cluster_avg:,.0f}</div>
                  <div class="mc-label">cluster avg order</div></div>
                <div class="mc-item"><div class="mc-num">R$ {overall_avg:,.0f}</div>
                  <div class="mc-label">overall avg order</div></div>
                <div class="mc-item"><div class="mc-num" style="color:var(--{dvc_cls})">
                  {'+' if delta_vs_cluster >= 0 else ''}R$ {delta_vs_cluster:,.0f}</div>
                  <div class="mc-label">you vs cluster avg</div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        # Percentile chips
        chips = ""
        chip_labels = ["Income", "Session", "Cart adds", "Views", "Items", "Searches"]
        for i, lab in enumerate(chip_labels):
            pct = float((raw[:, i] < cust_raw[i]).mean() * 100)
            chips += (
                f'<div style="display:flex;justify-content:space-between;'
                f'padding:.3rem .1rem;border-bottom:1px solid var(--line);'
                f'font:500 .74rem \'IBM Plex Mono\',monospace">'
                f'<span style="color:var(--muted)">{lab}</span>'
                f'<span style="color:var(--text)">{pct:.0f}th pct</span></div>'
            )
        st.markdown(
            f'<div style="margin-top:.7rem">{chips}</div>',
            unsafe_allow_html=True,
        )
        st.caption("Percentile of this profile within the 6,000-customer sample.")

    # Row 2: feature distributions with your position marked
    st.markdown('<div class="ov-section">Where you sit · feature distributions</div>', unsafe_allow_html=True)
    titles = ["Monthly income (R$)", "Session duration (min)", "Cart additions",
              "Product views", "Items in cart", "Searches"]
    fig2 = make_subplots(rows=2, cols=3, subplot_titles=titles,
                         horizontal_spacing=0.08, vertical_spacing=0.18)
    for i in range(6):
        r, c = i // 3 + 1, i % 3 + 1
        fig2.add_trace(go.Histogram(
            x=raw[:, i], nbinsx=28, marker_color=cluster_colors[cust_cluster],
            opacity=0.55, showlegend=False,
            hovertemplate="%{x}<br>%{y} customers<extra></extra>",
        ), row=r, col=c)
        fig2.add_vline(x=cust_raw[i], line_color=you_color, line_width=3.5,
                       line_dash="dash", row=r, col=c)
    fig2.update_layout(**base_layout, height=400)
    fig2.update_xaxes(gridcolor=grid_c, zerolinecolor=grid_c)
    fig2.update_yaxes(gridcolor=grid_c, zerolinecolor=grid_c, showgrid=False)
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Dashed line = your input. Bars = the customer sample (colored by your cluster).")

    # Row 3: radar — you vs your cluster centroid
    st.markdown('<div class="ov-section">Profile shape · you vs cluster average</div>', unsafe_allow_html=True)
    rng_min = raw.min(0)
    rng_max = raw.max(0)
    denom = (rng_max - rng_min) + 1e-9
    norm = (raw - rng_min) / denom
    centroid = norm[c_mask].mean(0)
    you = np.clip((cust_raw - rng_min) / denom, 0, 1)
    theta = chip_labels + [chip_labels[0]]
    fig3 = go.Figure()
    fig3.add_trace(go.Scatterpolar(
        r=np.append(centroid, centroid[0]), theta=theta, fill="toself",
        name="Cluster avg", line=dict(color=cluster_colors[cust_cluster], width=2.5),
        fillcolor=_rgba(cluster_colors[cust_cluster], 0.25),
    ))
    fig3.add_trace(go.Scatterpolar(
        r=np.append(you, you[0]), theta=theta, fill="toself",
        name="You", line=dict(color=you_color, width=3),
        fillcolor=_rgba(you_color, 0.25),
    ))
    fig3.update_layout(
        **base_layout, height=400,
        polar=dict(bgcolor=plot_bg, radialaxis=dict(visible=True, range=[0, 1],
                   gridcolor=grid_c, tickfont=dict(color=font_c)),
                   angularaxis=dict(gridcolor=grid_c, tickfont=dict(color=font_c))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.caption(
        "Each axis is a feature scaled 0–1 across the sample. The closer your shape "
        "matches the cluster average, the more 'typical' you are of that segment."
    )

# ═══════════════════════════════════════════════════════════════
# TAB 5: MONITORING
# ═══════════════════════════════════════════════════════════════
elif active == "Monitoring":
    drift = _load_drift_report()
    threshold = drift["drift_threshold"]
    wape_thr = drift["wape_threshold"]
    triggered = drift["retraining_triggered"]
    top_psi = drift["top_psi_features"]
    n_mon = drift["n_features_monitored"]
    n_drifted = drift["n_drifted"]
    max_psi = drift["max_psi"]
    drifted_feats = drift.get("drifted_features", [])

    if dark:
        paper, plot_bg, font_c, grid_c = "#0C100D", "#141B16", "#E4ECE6", "#24302A"
        ok_c, drift_c = "#4ADE80", "#F87171"
    else:
        paper, plot_bg, font_c, grid_c = "#FBFAF7", "#FFFFFF", "#201D19", "#E2DCCF"
        ok_c, drift_c = "#0E8A4C", "#C8102E"

    st.markdown('<div class="ov-section">Model monitoring · drift & performance</div>', unsafe_allow_html=True)

    # Status banner
    if triggered and drifted_feats:
        d_name, d_psi = drifted_feats[0][0], drifted_feats[0][1]
        banner = (
            f'<div style="background:{drift_c}22;border:1px solid {drift_c};border-left:5px solid {drift_c};'
            f'border-radius:8px;padding:.9rem 1.1rem;margin:.4rem 0 .9rem 0">'
            f'<div style="font:700 1rem \'IBM Plex Sans\',sans-serif;color:{drift_c}">⚠&nbsp; RETRAINING TRIGGERED</div>'
            f'<div style="font:400 .82rem \'IBM Plex Sans\',sans-serif;color:var(--muted);margin-top:.3rem">'
            f'Drift detected on <b style="color:var(--text)">{d_name}</b> '
            f'(PSI {d_psi:.2f} &gt; {threshold}). A retraining run should be scheduled.</div></div>'
        )
    else:
        banner = (
            f'<div style="background:{ok_c}22;border:1px solid {ok_c};border-left:5px solid {ok_c};'
            f'border-radius:8px;padding:.9rem 1.1rem;margin:.4rem 0 .9rem 0">'
            f'<div style="font:700 1rem \'IBM Plex Sans\',sans-serif;color:{ok_c}">✓&nbsp; ALL FEATURES STABLE</div>'
            f'<div style="font:400 .82rem \'IBM Plex Sans\',sans-serif;color:var(--muted);margin-top:.3rem">'
            f'No feature exceeds the PSI threshold. No retraining needed.</div></div>'
        )
    st.markdown(banner, unsafe_allow_html=True)

    # Key metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Features monitored", f"{n_mon}")
    m2.metric("Drifted features", f"{n_drifted}")
    m3.metric("Max PSI", f"{max_psi:.2f}")
    m4.metric("WAPE threshold", f"{wape_thr:.0f}%")

    # ---- Simulated live feed (visual effect only) ----
    sim = _sim_monitoring()
    dates = sim["dates"]
    line_c = "#38BDF8" if dark else "#0284C7"
    mae_c = "#94A3B8" if dark else "#64748B"

    st.markdown('<div class="ov-section">Live operations · last 30 days (simulated)</div>', unsafe_allow_html=True)
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Predictions (24h)", f"{sim['volume'][-1]:,}")
    o2.metric("Avg latency", f"{sim['latency'][-1]:.0f} ms")
    o3.metric("Model uptime", "99.7%")
    o4.metric("Last updated", pd.Timestamp.now().strftime("%H:%M:%S"))

    perf_col, vol_col = st.columns([1.4, 1])
    with perf_col:
        fig_perf = go.Figure()
        fig_perf.add_trace(go.Scatter(
            x=dates, y=sim["wape"], mode="lines", name="WAPE %",
            line=dict(color=line_c, width=2.5),
            hovertemplate="%{x}<br>WAPE %{y:.1f}%<extra></extra>",
        ))
        fig_perf.add_trace(go.Scatter(
            x=dates, y=sim["mae"], mode="lines", name="MAE (R$)",
            line=dict(color=mae_c, width=1.5, dash="dot"), yaxis="y2",
            hovertemplate="%{x}<br>MAE R$%{y:.0f}<extra></extra>",
        ))
        fig_perf.add_hline(y=wape_thr, line_color=drift_c, line_dash="dash", line_width=1.5,
                           annotation_text=f"WAPE trigger {wape_thr:.0f}%",
                           annotation_position="top left")
        fig_perf.update_layout(
            paper_bgcolor=paper, plot_bgcolor=plot_bg,
            font=dict(family="IBM Plex Sans, sans-serif", color=font_c, size=11),
            margin=dict(l=10, r=10, t=34, b=10), height=300,
            title=dict(text="Rolling error (WAPE & MAE)", font=dict(size=13)),
            xaxis=dict(gridcolor=grid_c), yaxis=dict(title="WAPE %", gridcolor=grid_c),
            yaxis2=dict(title="MAE (R$)", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
        )
        st.plotly_chart(fig_perf, use_container_width=True)
    with vol_col:
        fig_vol = go.Figure(go.Bar(
            x=dates, y=sim["volume"], marker_color=ok_c, opacity=0.75,
            hovertemplate="%{x}<br>%{y:,} predictions<extra></extra>",
        ))
        fig_vol.update_layout(
            paper_bgcolor=paper, plot_bgcolor=plot_bg,
            font=dict(family="IBM Plex Sans, sans-serif", color=font_c, size=11),
            margin=dict(l=10, r=10, t=34, b=10), height=300,
            title=dict(text="Daily prediction volume", font=dict(size=13)),
            xaxis=dict(gridcolor=grid_c), yaxis=dict(title="Predictions", gridcolor=grid_c),
        )
        st.plotly_chart(fig_vol, use_container_width=True)

    # Feature drift over time (simulated PSI traces)
    st.markdown('<div class="ov-section">Feature drift over time · PSI (simulated)</div>', unsafe_allow_html=True)
    psi_palette = ["#F87171", "#38BDF8", "#FBBF24", "#A78BFA"] if dark else \
                  ["#C8102E", "#0284C7", "#B45309", "#7C3AED"]
    fig_drift = go.Figure()
    for (fname, _), color in zip(sim["psi_series"].items(), psi_palette):
        fig_drift.add_trace(go.Scatter(
            x=dates, y=sim["psi_series"][fname], mode="lines", name=fname,
            line=dict(color=color, width=2),
            hovertemplate=f"{fname}<br>%{{x}}<br>PSI %{{y:.3f}}<extra></extra>",
        ))
    fig_drift.add_hline(y=threshold, line_color=font_c, line_dash="dash", line_width=1.5,
                        annotation_text=f"PSI threshold {threshold}",
                        annotation_position="top left")
    fig_drift.update_layout(
        paper_bgcolor=paper, plot_bgcolor=plot_bg,
        font=dict(family="IBM Plex Sans, sans-serif", color=font_c, size=11),
        margin=dict(l=10, r=10, t=14, b=10), height=300,
        xaxis=dict(gridcolor=grid_c), yaxis=dict(title="PSI", gridcolor=grid_c, type="log"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_drift, use_container_width=True)

    # ---- Real drift snapshot ----
    st.markdown('<div class="ov-section">Current drift snapshot · PSI by feature</div>', unsafe_allow_html=True)
    # PSI chart (left) + retraining triggers (right)
    psi_col, trig_col = st.columns([1.5, 1])
    with psi_col:
        feats = list(top_psi.keys())[::-1]
        psis = [top_psi[f] for f in feats]
        colors = [drift_c if p > threshold else ok_c for p in psis]
        fig = go.Figure(go.Bar(
            x=psis, y=feats, orientation="h", marker_color=colors,
            hovertemplate="%{y}<br>PSI=%{x:.3f}<extra></extra>",
        ))
        fig.add_vline(x=threshold, line_color=font_c, line_dash="dash", line_width=1.5)
        fig.update_layout(
            paper_bgcolor=paper, plot_bgcolor=plot_bg,
            font=dict(family="IBM Plex Sans, sans-serif", color=font_c, size=11),
            margin=dict(l=10, r=10, t=36, b=10), height=340,
            title=dict(text="Population Stability Index (PSI) by feature", font=dict(size=13)),
            xaxis=dict(title="PSI", gridcolor=grid_c), yaxis=dict(gridcolor=grid_c),
        )
        st.plotly_chart(fig, use_container_width=True)

    with trig_col:
        psi_active = bool(drifted_feats)
        wape_active = False  # current test WAPE (29%) is below the 35% trigger
        def _trig(label, active, detail):
            color = drift_c if active else ok_c
            icon = "⚠" if active else "✓"
            state = "ACTIVE" if active else "OK"
            return (
                f'<div style="border:1px solid var(--line);border-left:4px solid {color};border-radius:7px;'
                f'padding:.6rem .8rem;margin-bottom:.55rem;background:var(--surface)">'
                f'<div style="display:flex;justify-content:space-between;align-items:center">'
                f'<span style="font:600 .8rem \'IBM Plex Sans\',sans-serif;color:var(--text)">{icon} {label}</span>'
                f'<span style="font:700 .62rem \'IBM Plex Mono\',monospace;color:{color}">{state}</span></div>'
                f'<div style="font:400 .72rem \'IBM Plex Sans\',sans-serif;color:var(--muted);margin-top:.2rem">{detail}</div>'
                f'</div>'
            )
        st.markdown(
            _trig("Feature PSI > 0.25", psi_active,
                  f"{n_drifted} feature(s) drifted; max {max_psi:.2f}" if psi_active else "All features within threshold")
            + _trig("Rolling 7-day WAPE > 35%", wape_active,
                    "Current test WAPE 29% — within tolerance")
            + _trig("Manual trigger", False, "Available via the pipeline script"),
            unsafe_allow_html=True,
        )

    # Evidently reports (embedded, on demand)
    st.markdown('<div class="ov-section">Detailed reports · Evidently AI</div>', unsafe_allow_html=True)
    with st.expander("Data drift report"):
        html = _load_evidently_html("evidently_drift_report.html")
        if html:
            components.html(html, height=720, scrolling=True)
        else:
            st.caption("Drift report not available.")
    with st.expander("Model performance report"):
        html = _load_evidently_html("evidently_performance_report.html")
        if html:
            components.html(html, height=720, scrolling=True)
        else:
            st.caption("Performance report not available.")

    st.caption(
        "The 30-day time-series above are simulated for illustration — the model is not yet serving "
        "live traffic. The drift snapshot, triggers, and Evidently reports use the real Olist backtest "
        "(orders after 2018-04-01, plus a small simulated shift for the PSI check). Once the API is "
        "live, real incoming orders replace these windows."
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
_status_slot.markdown(
    '<div class="ov-status ready"><span class="dot"></span>Live</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="ov-footer">Predicting Customer Order Value · Business Analytics · Group 13</div>',
    unsafe_allow_html=True,
)
