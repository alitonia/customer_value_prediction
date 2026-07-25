"""Subprocess worker for heavy ML — isolates native libraries from Streamlit.

Runs in a persistent 'spawn' subprocess. A native crash here (e.g. a segfault in
sklearn/xgboost/shap) cannot take down the Streamlit server; the worker is simply
recreated on the next call.
"""
import os

# Pin native thread pools before numpy/sklearn load (avoid OpenMP contention).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
_S = {}


def _init():
    if _S:
        return
    with open(ROOT / "data" / "processed" / "preprocessor.joblib", "rb") as f:
        _S["pre"] = pickle.load(f)
    with open(ROOT / "models" / "best_model.joblib", "rb") as f:
        _S["art"] = pickle.load(f)
    # Comparison models
    comp = {}
    for k in ["lgbm", "xgb_pricing", "lgbm_pricing", "baseline_real"]:
        p = ROOT / "models" / f"{k}_model.joblib"
        if p.exists():
            with open(p, "rb") as f:
                comp[k] = pickle.load(f)
    _S["comp"] = comp
    # Category prices (for the pricing models)
    cp_path = ROOT / "models" / "category_prices.json"
    cp = {}
    if cp_path.exists():
        with open(cp_path) as f:
            cp = json.load(f)
    _S["cat_prices"] = cp.get("category_prices", {})
    _S["global_price"] = cp.get("global_price", 73.0)
    # SHAP explainer
    import shap
    _S["explainer"] = shap.TreeExplainer(_S["art"]["model"])


def _build_row(a):
    """Build the aligned 182-feature row from an input dict `a`."""
    pre = _S["pre"]
    feature_cols = _S["art"]["feature_columns"]
    scaler = pre["scaler"]
    numerical_cols = pre["numerical_cols"]
    target_encoding = pre.get("target_encoding", {})
    target_global_mean = pre.get("target_global_mean", 0.0)
    onehot_cols = pre.get("onehot_cols", [])

    tier_map = {"bronze": 1, "silver": 2, "gold": 3, "platinum": 4}
    mi = a["monthly_income"]
    pv = a["n_product_views"]
    ns = a["n_searches"]
    sd = a["session_duration"]
    ic = a["item_count"]
    tc = a["total_cart_qty"]
    row = {
        "monthly_income": mi, "household_size": a["household_size"],
        "loyalty_tier": a["loyalty_tier"], "gender": a["gender"],
        "education_level": a["education"], "preferred_device": a["preferred_device"],
        "age": a["age"], "device_type": a["device_type"],
        "traffic_source": a["traffic_source"], "traffic_medium": a["traffic_medium"],
        "is_logged_in": float(a["is_logged_in"]),
        "coupon_applied": float(a["coupon_applied"]),
        "discount_amount_pct": a["discount_pct"],
        "session_duration_min": sd,
        "item_count": ic, "total_cart_qty": tc,
        "n_product_views": pv, "n_searches": ns,
        "primary_category": a["primary_category"],
        "seller_avg_price": a.get("seller_avg_price", 121.42),
        "browser": "chrome", "operating_system": "android",
        "landing_page": "/", "ip_country": "BR", "ip_region": "SP",
        "marital_status": "single", "registration_channel": "organic",
        "is_marketing_opt_in": 1.0, "payment_type": "credit_card",
        "payment_installments": 1, "review_score": 4.0,
        "n_events": pv + ns + 3,
        "n_add_to_cart": max(1, tc // 2),
        "avg_scroll": 40, "avg_page_duration": 30,
        "purchase_hour": 14, "purchase_dow": 2,
        "loyalty_numeric": tier_map.get(a["loyalty_tier"], 1),
        "log_income": np.log1p(mi),
        "customer_order_count": 1,
        "cart_conversion": ic / max(tc, 1),
        "engagement_rate": pv / max(pv + ns + 3, 1),
        "search_intensity": ns / max(pv + ns + 3, 1),
        "items_per_minute": ic / max(sd, 0.1),
        "n_categories": 1, "n_payments": 1,
    }
    row["income_x_loyalty"] = mi * row["loyalty_numeric"]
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


def predict(a):
    """Predict order value + SHAP breakdown for a customer (input dict `a`)."""
    _init()
    X = _build_row(a)
    model = _S["art"]["model"]
    y_log = float(model.predict(X)[0])
    y_brl = float(np.expm1(y_log))
    residual_std = 0.35
    lower = float(np.expm1(y_log - 1.28 * residual_std))
    upper = float(np.expm1(y_log + 1.28 * residual_std))

    explainer = _S["explainer"]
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


def predict_all(a):
    """Run all comparison models on the same input; return a dict of predictions."""
    _init()
    df = _build_row(a)
    feature_cols = _S["art"]["feature_columns"]
    model = _S["art"]["model"]
    comp = _S["comp"]

    results = {"xgb_full": float(np.expm1(model.predict(df[feature_cols])[0]))}

    if "baseline_real" in comp:
        bl = comp["baseline_real"]
        bl_cols = bl["feature_columns"]
        bl_missing = {c: 0.0 for c in bl_cols if c not in df.columns}
        bl_df = pd.concat([df, pd.DataFrame(bl_missing, index=df.index)], axis=1) if bl_missing else df
        results["baseline"] = float(np.expm1(bl["model"].predict(bl_df[bl_cols])[0]))

    if "lgbm" in comp:
        lg = comp["lgbm"]
        lg_cols = lg["feature_columns"]
        lg_missing = {c: 0.0 for c in lg_cols if c not in df.columns}
        lg_df = pd.concat([df, pd.DataFrame(lg_missing, index=df.index)], axis=1) if lg_missing else df
        results["lgbm"] = float(np.expm1(lg["model"].predict(lg_df[lg_cols])[0]))

    cat_price = _S["cat_prices"].get(a["primary_category"], _S["global_price"])
    prod_sum = a["item_count"] * cat_price
    pricing_feats = {
        "prod_price_sum": prod_sum,
        "prod_price_max": cat_price * 1.5,
        "prod_price_mean": cat_price,
        "prod_price_sum_log": np.log1p(prod_sum),
    }
    df_p = pd.concat([df, pd.DataFrame([pricing_feats])], axis=1)
    for key in ["xgb_pricing", "lgbm_pricing"]:
        if key in comp:
            pm = comp[key]
            pm_cols = pm["feature_columns"]
            pm_missing = {c: 0.0 for c in pm_cols if c not in df_p.columns}
            pm_df = pd.concat([df_p, pd.DataFrame(pm_missing, index=df_p.index)], axis=1) if pm_missing else df_p
            results[key] = float(np.expm1(pm["model"].predict(pm_df[pm_cols])[0]))

    return results


def landscape(_unused=None):
    """Compute (once) and return the static customer landscape arrays."""
    _init()
    if "land" not in _S:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA

        feats = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
        target = pd.read_parquet(ROOT / "data" / "processed" / "target.parquet")["target_log"]
        md = pd.read_parquet(ROOT / "data" / "processed" / "modeling_dataset.parquet")

        num = _S["pre"]["numerical_cols"]
        pca_cols = [c for c in num if c in feats.columns]
        X = feats[pca_cols].fillna(0.0).values
        y = np.expm1(target.values)

        rng = np.random.default_rng(42)
        n = min(6000, len(X))
        idx = rng.choice(len(X), n, replace=False)
        Xs, ys = X[idx], y[idx]

        raw_cols = ["monthly_income", "session_duration_min", "total_cart_qty",
                    "n_product_views", "item_count", "n_searches"]
        raw = md[raw_cols].iloc[idx].reset_index(drop=True).values

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(Xs)
        km = KMeans(n_clusters=5, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)

        _S["land"] = {
            "pca": pca, "kmeans": km, "pca_cols": pca_cols,
            "coords": coords, "values": ys, "labels": labels,
            "raw": raw, "raw_cols": raw_cols,
            "var_explained": np.asarray(pca.explained_variance_ratio_),
        }
    L = _S["land"]
    return {
        "coords": L["coords"], "values": L["values"], "labels": L["labels"],
        "raw": L["raw"], "raw_cols": L["raw_cols"], "var_explained": L["var_explained"],
    }


def project(a):
    """Project a customer (input dict) into the landscape: PCA coord + cluster."""
    _init()
    landscape()
    L = _S["land"]
    X = _build_row(a)
    vec = X[L["pca_cols"]].fillna(0.0).values
    coord = L["pca"].transform(vec)[0]
    cluster = int(L["kmeans"].predict(vec)[0])
    return {"coord": [float(coord[0]), float(coord[1])], "cluster": cluster}


# Features derived from the REAL Olist data (vs the synthetic behavioural data).
_REAL_PREFIXES = (
    "primary_category", "seller_", "cat_avg_price", "cat_order_count",
    "cat_std_price", "cust_seller_distance", "geolocation", "regional_price",
    "payment_", "review_score", "delivery_days", "purchase_", "is_weekend",
)


def _is_synthetic(name):
    if name == "item_count":
        return False
    return not any(name.startswith(p) for p in _REAL_PREFIXES)


def global_importance(_unused=None):
    """Top-20 global feature importances (gain), labelled synthetic vs real."""
    _init()
    model = _S["art"]["model"]
    fc = list(_S["art"]["feature_columns"])
    imp = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(imp)[::-1][:20]
    return [
        {"name": fc[i], "importance": float(imp[i]), "synthetic": _is_synthetic(fc[i])}
        for i in order
    ]


def partial_dependence(req):
    """Partial dependence of the predicted order value on one numerical feature.

    req = {"feature": name, "n_grid": int, "n_sample": int}
    Returns {"feature", "grid_raw": [...], "avg_brl": [...]} — the grid is in the
    feature's raw units (inverse-scaled) and avg_brl is the mean predicted order
    value (R$) across the sample at each grid point.
    """
    _init()
    feature = req["feature"]
    n_grid = int(req.get("n_grid", 20))
    n_sample = int(req.get("n_sample", 1200))

    if "pdp_sample" not in _S:
        feats = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
        fc = list(_S["art"]["feature_columns"])
        X = feats.reindex(columns=fc, fill_value=0.0)
        rng = np.random.default_rng(7)
        idx = rng.choice(len(X), min(n_sample, len(X)), replace=False)
        _S["pdp_sample"] = X.iloc[idx].reset_index(drop=True)
    Xs = _S["pdp_sample"]

    model = _S["art"]["model"]
    numerical_cols = list(_S["pre"]["numerical_cols"])
    scaler = _S["pre"]["scaler"]
    cols = list(Xs.columns)
    if feature not in numerical_cols or feature not in cols:
        return {"feature": feature, "grid_raw": [], "avg_brl": []}

    col = Xs[feature].to_numpy(dtype=float)
    lo, hi = float(np.nanmin(col)), float(np.nanmax(col))
    grid_scaled = np.linspace(lo, hi, n_grid)

    fi = numerical_cols.index(feature)
    grid_raw = (grid_scaled * float(scaler.scale_[fi]) + float(scaler.mean_[fi])).tolist()

    base = Xs.to_numpy(dtype=float)
    ci = cols.index(feature)
    avg_brl = []
    for gv in grid_scaled:
        Xm = base.copy()
        Xm[:, ci] = gv
        avg_brl.append(float(np.expm1(model.predict(Xm)).mean()))

    return {"feature": feature, "grid_raw": grid_raw, "avg_brl": avg_brl}
