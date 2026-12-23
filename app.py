
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from google import genai
from google.genai import types

st.set_page_config(page_title="Manager's AI Assistant", page_icon="📊", layout="wide")

DATA_FILE = Path(__file__).resolve().parent / "superstoreSales.csv"
DATA_URL = "https://raw.githubusercontent.com/curran/data/gh-pages/superstoreSales/superstoreSales.csv"
# Google sometimes overloads one model (HTTP 503), so the app can try several, newest first.
AUTO = "Auto (try several models)"
FALLBACK_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
                   "gemini-2.5-flash"]


# ============================================================================
# 1. DATA PIPELINE (Task 2): load -> clean
# ============================================================================
def load_data() -> pd.DataFrame:
    """Pipeline step 1: read the raw CSV (local copy if present, otherwise download it)."""
    source = DATA_FILE if DATA_FILE.exists() else DATA_URL
    return pd.read_csv(source, encoding="latin-1")


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Pipeline step 2: clean the data and add new columns."""
    df = raw.drop_duplicates().copy()
    df["Region"] = df["Region"].str.strip().replace({"Prarie": "Prairie"})   # fix a typo in the dataset

    # Dates are stored as text (month/day/year)
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%m/%d/%Y")

    # The only missing values are in Product Base Margin: fill them with the median
    df["Product Base Margin"] = df["Product Base Margin"].fillna(df["Product Base Margin"].median())

    # New columns used by the analysis and by the ML models
    df["Order Year"] = df["Order Date"].dt.year
    df["Order Month"] = df["Order Date"].dt.month
    df["Ship Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df["Profit Margin %"] = 100 * df["Profit"] / df["Sales"]
    df["Profitable"] = (df["Profit"] > 0).astype(int)
    return df


@st.cache_data(show_spinner="Loading and cleaning the data...")
def data_pipeline() -> pd.DataFrame:
    """Full pipeline: load -> clean (cached, so it runs once)."""
    return clean_data(load_data())


try:
    DF = data_pipeline()
except Exception as error:   # e.g. no local CSV and no internet
    st.error(f"Could not load the dataset: {error}\n\nPut superstoreSales.csv next to app.py and try again.")
    st.stop()

REGIONS = list(DF.groupby("Region")["Sales"].sum().sort_values(ascending=False).index)
CATEGORIES = sorted(DF["Product Category"].unique())
SEGMENTS = sorted(DF["Customer Segment"].unique())
SHIP_MODES = sorted(DF["Ship Mode"].unique())
YEARS = sorted(DF["Order Year"].unique().tolist())


def region_table(df: pd.DataFrame) -> pd.DataFrame:
    """Sales, profit, share of total sales (%) and profit margin (%) for every region."""
    t = df.groupby("Region").agg(Order_Lines=("Row ID", "count"), Sales=("Sales", "sum"),
                                 Profit=("Profit", "sum"), Avg_Discount=("Discount", "mean"))
    t = t.sort_values("Sales", ascending=False)
    t["Sales Share %"] = 100 * t["Sales"] / t["Sales"].sum()
    t["Profit Margin %"] = 100 * t["Profit"] / t["Sales"]
    return t


# ============================================================================
# 2. CHARTS (matplotlib figures, used by the dashboard AND by the chatbot tools)
# ============================================================================
BLUE, GREEN, ORANGE, PURPLE = "#2a6fdb", "#1baa8a", "#e07b39", "#7b52c9"


def _new_fig(width=7.0, height=4.0):
    fig = Figure(figsize=(width, height))
    ax = fig.subplots()
    ax.margins(y=0.12)   # headroom so bar labels are not cut off
    return fig, ax


def _tilt(ax):
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")


def _grouped_bars(ax, labels, series: dict, colors):
    x = np.arange(len(labels))
    width = 0.8 / len(series)
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar(x - 0.4 + width * (i + 0.5), values, width, label=name, color=colors[i])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.margins(y=0.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()


def fig_sales_by_region(df):
    t = region_table(df)
    fig, ax = _new_fig()
    bars = ax.bar(t.index, t["Sales"] / 1e6, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_title("Total sales by region")
    ax.set_ylabel("Sales (millions)")
    _tilt(ax)
    fig.tight_layout()
    return fig


def fig_region_share(df):
    share = region_table(df)["Sales Share %"].sort_values()
    fig, ax = _new_fig()
    bars = ax.barh(share.index, share.values, color=GREEN)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xlim(0, share.max() * 1.15)
    ax.set_title("Share of total sales by region (%)")
    ax.set_xlabel("% of total sales")
    fig.tight_layout()
    return fig


def fig_profit_margin(df):
    margin = region_table(df)["Profit Margin %"]
    fig, ax = _new_fig()
    bars = ax.bar(margin.index, margin.values, color=ORANGE)
    ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_title("Profit margin by region (%)")
    ax.set_ylabel("Profit / Sales (%)")
    _tilt(ax)
    fig.tight_layout()
    return fig


def fig_monthly_trend(df):
    monthly = df.groupby(df["Order Date"].dt.to_period("M"))["Sales"].sum()
    fig, ax = _new_fig()
    ax.plot(monthly.index.to_timestamp(), monthly.values / 1e3, color=PURPLE)
    ax.set_title("Monthly sales trend")
    ax.set_ylabel("Sales (thousands)")
    fig.tight_layout()
    return fig


def fig_category(df, where="all regions"):
    t = df.groupby("Product Category")[["Sales", "Profit"]].sum().sort_values("Sales", ascending=False)
    fig, ax = _new_fig()
    _grouped_bars(ax, list(t.index), {"Sales": t["Sales"] / 1e6, "Profit": t["Profit"] / 1e6}, [BLUE, ORANGE])
    ax.set_title(f"Sales and profit by product category ({where})")
    ax.set_ylabel("Millions")
    fig.tight_layout()
    return fig


def fig_compare(df, a, b):
    t = region_table(df).reindex([a, b]).fillna(0)
    fig = Figure(figsize=(10, 4))
    left, right = fig.subplots(1, 2)
    _grouped_bars(left, ["Sales (millions)", "Profit (millions)"],
                  {r: [t.loc[r, "Sales"] / 1e6, t.loc[r, "Profit"] / 1e6] for r in (a, b)}, [BLUE, ORANGE])
    left.set_title(f"{a} vs {b}: money")
    _grouped_bars(right, ["Share of total sales (%)", "Profit margin (%)"],
                  {r: [t.loc[r, "Sales Share %"], t.loc[r, "Profit Margin %"]] for r in (a, b)}, [BLUE, ORANGE])
    right.set_title(f"{a} vs {b}: percentages")
    fig.tight_layout()
    return fig


def fig_yearly(df, where="all regions"):
    yearly = df.groupby("Order Year")["Sales"].sum() / 1e6
    fig, ax = _new_fig()
    bars = ax.bar(yearly.index.astype(str), yearly.values, color=PURPLE)
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set_title(f"Yearly sales ({where})")
    ax.set_ylabel("Sales (millions)")
    fig.tight_layout()
    return fig


def fig_months(df, year, where="all regions"):
    monthly = df[df["Order Year"] == year].groupby("Order Month")["Sales"].sum() / 1e3
    fig, ax = _new_fig()
    ax.plot(monthly.index, monthly.values, marker="o", color=PURPLE)
    ax.set_xticks(range(1, 13))
    ax.set_title(f"Monthly sales in {year} ({where})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales (thousands)")
    fig.tight_layout()
    return fig


# ============================================================================
# 3. MACHINE LEARNING (Task 2): a classifier and a regressor
# ============================================================================
FEATURES_NUM = ["Order Quantity", "Unit Price", "Discount", "Shipping Cost", "Product Base Margin"]
FEATURES_CAT = ["Region", "Product Category", "Customer Segment", "Ship Mode", "Product Container",
                "Order Priority"]
FEATURES = FEATURES_NUM + FEATURES_CAT


def _make_pipeline(model):
    """Preprocessing (scale numbers, one-hot encode text columns) + model, in one sklearn Pipeline."""
    prep = ColumnTransformer([("num", StandardScaler(), FEATURES_NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT)])
    return Pipeline([("prep", prep), ("model", model)])


@st.cache_resource(show_spinner="Training the machine learning models...")
def train_models() -> dict:

    df = data_pipeline()

    # Split data by Order ID to prevent data leakage
    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_idx, test_idx = next(
        cv.split(
            df[FEATURES],
            df["Profitable"],
            groups=df["Order ID"]
        )
    )

    X_train = df.iloc[train_idx][FEATURES]
    X_test = df.iloc[test_idx][FEATURES]

    yc_train = df.iloc[train_idx]["Profitable"]
    yc_test = df.iloc[test_idx]["Profitable"]

    yr_train = df.iloc[train_idx]["Profit"]
    yr_test = df.iloc[test_idx]["Profit"]

    # Baseline classification model
    base_clf = _make_pipeline(
        LogisticRegression(max_iter=1000)
    ).fit(X_train, yc_train)

    # Random Forest classification
    clf = _make_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
    ).fit(X_train, yc_train)

    # Baseline regression model
    base_reg = _make_pipeline(
        LinearRegression()
    ).fit(X_train, yr_train)

    # Random Forest regression
    reg = _make_pipeline(
        RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
    ).fit(X_train, yr_train)

    # Predictions
    pred_c = clf.predict(X_test)
    pred_r = reg.predict(X_test)

    names = [
        n.split("__", 1)[1]
        for n in clf.named_steps["prep"].get_feature_names_out()
    ]
    
    return {
        "clf": clf,
        "reg": reg,

        "yc_test": yc_test,
        "pred_c": pred_c,

        "yr_test": yr_test,
        "pred_r": pred_r,

        "n_train": len(X_train),
        "n_test": len(X_test),

        "acc": accuracy_score(yc_test, pred_c),

        "base_acc": accuracy_score(
            yc_test,
            base_clf.predict(X_test)
        ),

        "r2": r2_score(yr_test, pred_r),

        "base_r2": r2_score(
            yr_test,
            base_reg.predict(X_test)
        ),

        "mae": mean_absolute_error(yr_test, pred_r),

        "base_mae": mean_absolute_error(
            yr_test,
            base_reg.predict(X_test)
        ),

        "report": pd.DataFrame(
            classification_report(
                yc_test,
                pred_c,
                target_names=["Not profitable", "Profitable"],
                output_dict=True
            )
        ).T.drop("accuracy").round(3),

        "importance": pd.Series(
            clf.named_steps["model"].feature_importances_,
            index=names
        ).nlargest(10),

        "train_orders": df.iloc[train_idx]["Order ID"].nunique(),
        "test_orders": df.iloc[test_idx]["Order ID"].nunique()
    }


def predict_order(region, category, segment, ship_mode, quantity, unit_price, discount, shipping_cost,
                  container=None, priority=None) -> dict:
    """Run both models on one new order. `discount` is a fraction (0.10 = 10%)."""
    models = train_models()
    row = pd.DataFrame([{
        "Order Quantity": quantity, "Unit Price": unit_price, "Discount": discount,
        "Shipping Cost": shipping_cost, "Product Base Margin": DF["Product Base Margin"].median(),
        "Region": region, "Product Category": category, "Customer Segment": segment, "Ship Mode": ship_mode,
        # not asked from the manager: use the most common value in the data
        "Product Container": container or DF["Product Container"].mode()[0],
        "Order Priority": priority or DF["Order Priority"].mode()[0],
    }])[FEATURES]
    probability = float(models["clf"].predict_proba(row)[0][1])
    return {"predicted_profitable": probability >= 0.5,
            "probability_profitable": round(probability, 3),
            "estimated_profit": round(float(models["reg"].predict(row)[0]), 2)}


# ============================================================================
# 4. ASSISTANT TOOLS (Task 3): Python functions the chatbot can call (function calling)
# Gemini reads each function's name, type hints and docstring, decides when to call it, the code runs,
# and Gemini explains the result. Charts are collected and shown under the chatbot's answer.
# ============================================================================
def _log(tool_name):
    """Remember which tool ran (shown as a caption under the answer)."""
    st.session_state.setdefault("_tools_used", []).append(tool_name)


def _emit(fig):
    """Collect a chart so the chat page can show it under the answer."""
    st.session_state.setdefault("_charts", []).append(fig)


def _match(value, options):
    """Match text to a valid option, ignoring case and spaces."""
    text = str(value).strip().lower()
    return next((o for o in options if o.lower() == text), None)


def _bad(name, value, options):
    return {"error": f"Unknown {name} '{value}'. Valid values: {', '.join(options)}"}


def _plain(table: pd.DataFrame) -> dict:
    """DataFrame -> plain JSON-safe dict (what the model receives back)."""
    return json.loads(table.round(2).to_json(orient="index"))


def get_region_summary() -> dict:
    """Show total sales, profit, profit margin and each region's percentage share of total sales for ALL
    regions, with a chart. Use this for questions about sales by region, regional sales percentages,
    or which region sells / earns the most."""
    _log("get_region_summary")
    _emit(fig_region_share(DF))
    return _plain(region_table(DF)[["Sales", "Profit", "Sales Share %", "Profit Margin %"]])


def compare_regions(region_a: str, region_b: str) -> dict:
    """Compare two regions on sales, profit, share of total sales, profit margin, average discount and
    number of order lines, with a chart. Use this when the manager wants two regions compared."""
    _log("compare_regions")
    a, b = _match(region_a, REGIONS), _match(region_b, REGIONS)
    if a is None:
        return _bad("region", region_a, REGIONS)
    if b is None:
        return _bad("region", region_b, REGIONS)
    _emit(fig_compare(DF, a, b))
    return _plain(region_table(DF).loc[[a, b]])


def top_product_categories(region: str = "") -> dict:
    """Show sales and profit by product category, for one region or for all regions when region is empty,
    with a chart. Use this for questions about which product categories sell or earn the most."""
    _log("top_product_categories")
    data, where = DF, "all regions"
    if region:
        matched = _match(region, REGIONS)
        if matched is None:
            return _bad("region", region, REGIONS)
        data, where = DF[DF["Region"] == matched], matched
    _emit(fig_category(data, where))
    return _plain(data.groupby("Product Category")[["Sales", "Profit"]].sum().sort_values("Sales", ascending=False))


def sales_trend(year: int = 0, region: str = "") -> dict:
    """Show how sales changed over time, with a chart. year=0 gives total sales per year (2009-2012); a
    specific year such as 2011 gives sales per month. region is optional (empty means all regions)."""
    _log("sales_trend")
    data, where = DF, "all regions"
    if region:
        matched = _match(region, REGIONS)
        if matched is None:
            return _bad("region", region, REGIONS)
        data, where = DF[DF["Region"] == matched], matched
    if year:
        if year not in YEARS:
            return {"error": f"No data for {year}. Years available: {YEARS}"}
        _emit(fig_months(data, year, where))
        series = data[data["Order Year"] == year].groupby("Order Month")["Sales"].sum()
    else:
        _emit(fig_yearly(data, where))
        series = data.groupby("Order Year")["Sales"].sum()
    return {str(k): round(float(v), 2) for k, v in series.items()}


def predict_order_outcome(region: str, product_category: str, customer_segment: str, ship_mode: str,
                          order_quantity: int, unit_price: float, discount_percent: float,
                          shipping_cost: float) -> dict:
    """Use the machine learning models to classify whether a new order will be profitable and to predict its
    profit. discount_percent is in percent (10 means 10%). Ask the manager for any missing detail first."""
    _log("predict_order_outcome")
    checks = [("region", region, REGIONS), ("product category", product_category, CATEGORIES),
              ("customer segment", customer_segment, SEGMENTS), ("ship mode", ship_mode, SHIP_MODES)]
    values = []
    for name, value, options in checks:
        matched = _match(value, options)
        if matched is None:
            return _bad(name, value, options)
        values.append(matched)

    result = predict_order(*values, order_quantity, unit_price, discount_percent / 100, shipping_cost)
    models = train_models()
    result["model_quality"] = (f"classifier accuracy {models['acc']:.0%}, profit model R2 {models['r2']:.2f} "
                               "on held-out test data")
    if discount_percent > 25 or order_quantity > 50 or unit_price > 7000:
        result["note"] = "Inputs are outside the range seen in the training data, so treat this as unreliable."
    return result


TOOLS = [get_region_summary, compare_regions, top_product_categories, sales_trend, predict_order_outcome]


# ============================================================================
# 5. CHATBOT (Task 1): Gemini API, conversation memory, friendly errors
# ============================================================================
SYSTEM_PROMPT = (
    "You are an AI assistant for a business manager. Chat naturally and politely in English, like a helpful "
    "colleague, and keep answers concise. You have tools to analyse the Superstore sales data (regions, product "
    "categories, trends) and to predict whether a new order will be profitable. ALWAYS use a tool when the manager "
    "asks about sales, regions, categories, trends, comparisons or predictions, and never invent numbers. After a "
    "tool runs, explain the result in plain language with the key figures (the chart is shown automatically). "
    f"Regions: {', '.join(REGIONS)}. Product categories: {', '.join(CATEGORIES)}. "
    f"Customer segments: {', '.join(SEGMENTS)}. Ship modes: {', '.join(SHIP_MODES)}. Data covers "
    f"{YEARS[0]}-{YEARS[-1]}. If a prediction needs details the manager has not given, ask for them. If a "
    "question is outside what the tools can do, say so honestly."
)


def resolve_api_key():
    """Find the Gemini key without asking again: secrets file -> environment variable. Returns (key, source)."""
    try:
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:   # no secrets file exists
        key = ""
    if key:
        return key, "secrets file"
    for variable in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(variable, "").strip():
            return os.environ[variable].strip(), "environment variable"
    return "", ""


def make_client(api_key: str):
    """Gemini client with a timeout, so a bad call can never hang forever."""
    try:
        options = types.HttpOptions(timeout=30_000, retry_options=types.HttpRetryOptions(attempts=2))
    except AttributeError:   # older google-genai versions have no retry option
        options = types.HttpOptions(timeout=30_000)
    return genai.Client(api_key=api_key, http_options=options)


def models_to_try(choice: str) -> list:
    """Auto = every model in order; otherwise only the model the user picked."""
    return FALLBACK_MODELS if choice == AUTO else [choice]


def error_brief(error: Exception) -> str:
    """Short technical tag such as 'HTTP 503 UNAVAILABLE' (useful when reporting a problem)."""
    code = getattr(error, "code", None)
    status = getattr(error, "status", None) or type(error).__name__
    return f"HTTP {code} {status}" if code else str(status)


def explain_error(error: Exception, model: str = "") -> str:
    """Turn an API error into a short, helpful message."""
    code, text = getattr(error, "code", None), str(error)
    low = text.lower()
    if "api key" in low or "api_key" in low or code == 401:
        message = "The API key was not accepted. Check that you pasted the whole key (from aistudio.google.com/apikey)."
    elif code == 429 or "resource_exhausted" in low or "quota" in low:
        message = f"Rate limit or daily quota reached for '{model}'. Wait a minute, or choose another model."
    elif code == 404 or "not found" in low:
        message = f"The model '{model}' was not found for your key."
    elif code == 403:
        message = f"Access to '{model}' was denied for your key."
    elif "timed out" in low or "timeout" in low:
        message = f"The request to '{model}' timed out. Check your internet connection and try again."
    elif code in (500, 503, 504) or "unavailable" in low or "overloaded" in low:
        message = f"Google's servers are overloaded for '{model}' right now (common on the free tier)."
    else:
        message = f"Something went wrong ({type(error).__name__}): {text[:300]}"
    return f"{message} [{error_brief(error)}]"


def should_try_next_model(error: Exception) -> bool:
    """True for problems that another model may avoid (busy, quota, not found); False for a bad key."""
    code, low = getattr(error, "code", None), str(error).lower()
    if "api key" in low or "api_key" in low or code == 401:
        return False
    return code in (403, 404, 429, 500, 503, 504) or any(
        word in low for word in ("unavailable", "overloaded", "not found", "timed out", "timeout", "resource_exhausted"))


def test_connection(api_key: str, choice: str):
    """Send one tiny request per model until one works. Returns (ok, list of result lines)."""
    client = make_client(api_key)
    lines = []
    for model in models_to_try(choice):
        try:
            client.models.generate_content(model=model, contents="Reply with the single word: ready")
            lines.append(f"✅ {model} works.")
            return True, lines
        except Exception as error:
            lines.append(f"❌ {model}: {explain_error(error, model)}")
            if not should_try_next_model(error):
                return False, lines
    try:   # listing models needs no generation capacity, so it shows whether the key itself is fine
        names = [m.name.replace("models/", "") for m in client.models.list() if "flash" in m.name][:10]
        lines.append("ℹ️ Your key itself works (it can list models), so the problem is on Google's side. "
                     "Models your key can see: " + ", ".join(names))
    except Exception as error:
        lines.append(f"ℹ️ Listing models failed too: {explain_error(error)}")
    return False, lines


def run_turn(api_key: str, choice: str, prompt: str):
    """Send one message, trying the next model if one is busy. The conversation memory is kept as plain text
    in session_state, so it survives switching models. Returns (answer, charts, tools used, model used)."""
    history = st.session_state.setdefault("history", [])
    client = make_client(api_key)
    error, model = None, choice
    for model in models_to_try(choice):
        st.session_state["_charts"], st.session_state["_tools_used"] = [], []
        try:
            chat = client.chats.create(
                model=model, history=list(history),
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, tools=TOOLS))
            answer = chat.send_message(prompt).text or "(The model returned no text. Please rephrase the question.)"
            history.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
            history.append(types.Content(role="model", parts=[types.Part(text=answer)]))
            return answer, st.session_state.pop("_charts"), st.session_state.pop("_tools_used"), model
        except Exception as caught:
            error = caught
            if not should_try_next_model(caught):
                break
    st.session_state["_charts"], st.session_state["_tools_used"] = [], []
    return "⚠️ " + explain_error(error, model), [], [], None


# ============================================================================
# 6. PAGES
# ============================================================================
EXAMPLE_QUESTIONS = [
    "Hi! What can you do for me?",
    "Show me how sales are split across the regions in percentages.",
    "Compare West and Ontario for me.",
    "Which product categories sell best in Quebec?",
    "How did our sales change year by year?",
    "Will an order be profitable? Region Ontario, Technology, Corporate customer, Express Air, quantity 20, "
    "unit price 150, discount 10%, shipping cost 25. Also estimate the profit.",
]


def show_text(text: str):
    st.markdown(text.replace("$", "\\$"))   # stop Streamlit turning $...$ into maths


def page_overview():
    st.title("📊 Manager's AI Assistant")
    st.write("An MVP assistant that chats in English, analyses sales data and predicts order profitability.")
    st.markdown(
        "- **Dashboard**: sales by region, sales percentages, trends and region comparisons (filters included).\n"
        "- **ML Models**: a classifier (is an order profitable?) and a regressor (how much profit?), with "
        "test results and a prediction form.\n"
        "- **AI Assistant**: a Gemini chatbot that calls the analysis and ML code through function calling.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Order lines", f"{len(DF):,}")
    c2.metric("Regions", DF["Region"].nunique())
    c3.metric("Product categories", DF["Product Category"].nunique())
    c4.metric("Period", f"{YEARS[0]} - {YEARS[-1]}")
    st.caption("Data: Superstore Sales, https://github.com/curran/data/tree/gh-pages/superstoreSales")
    st.subheader("Data preview (after the cleaning pipeline)")
    preview = DF.drop(columns=["Profitable"]).head(10).copy()
    for column in ("Order Date", "Ship Date"):
        preview[column] = preview[column].dt.date
    st.dataframe(preview)


def page_dashboard():
    st.title("Sales dashboard")
    c1, c2, c3 = st.columns(3)
    years = c1.multiselect("Year", YEARS, default=YEARS)
    categories = c2.multiselect("Product category", CATEGORIES, default=CATEGORIES)
    segments = c3.multiselect("Customer segment", SEGMENTS, default=SEGMENTS)
    d = DF[DF["Order Year"].isin(years) & DF["Product Category"].isin(categories)
           & DF["Customer Segment"].isin(segments)]
    if d.empty:
        st.warning("No data for this combination of filters.")
        return

    k = st.columns(5)
    k[0].metric("Total sales", f"{d['Sales'].sum():,.0f}")
    k[1].metric("Total profit", f"{d['Profit'].sum():,.0f}")
    k[2].metric("Profit margin", f"{100 * d['Profit'].sum() / d['Sales'].sum():.1f}%")
    k[3].metric("Order lines", f"{len(d):,}")
    k[4].metric("Average discount", f"{100 * d['Discount'].mean():.1f}%")

    left, right = st.columns(2)
    left.pyplot(fig_sales_by_region(d))
    right.pyplot(fig_region_share(d))
    left.pyplot(fig_profit_margin(d))
    right.pyplot(fig_monthly_trend(d))
    left.pyplot(fig_category(d))
    right.pyplot(fig_yearly(d))

    st.subheader("Region table")
    st.dataframe(region_table(d).round(2))

    st.subheader("Compare two regions")
    ca, cb = st.columns(2)
    a = ca.selectbox("Region A", REGIONS, index=0)
    b = cb.selectbox("Region B", REGIONS, index=1)
    if a == b:
        st.info("Pick two different regions.")
    else:
        st.pyplot(fig_compare(d, a, b))


def page_models():
    m = train_models()
    st.title("Machine learning models")
    st.write(f"Both models learn from **{m['n_train']:,}** orders and are tested on **{m['n_test']:,}** orders "
             "they have never seen. A Random Forest is compared with a simple baseline.")

    st.subheader("Model 1: classification - is an order profitable?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Random Forest accuracy", f"{m['acc']:.1%}", f"{m['acc'] - m['base_acc']:+.1%} vs baseline")
    c2.metric("Baseline (Logistic Regression)", f"{m['base_acc']:.1%}")
    c3.metric("Test orders", f"{m['n_test']:,}")
    left, right = st.columns(2)
    fig, ax = _new_fig(5, 4)
    ConfusionMatrixDisplay.from_predictions(m["yc_test"], m["pred_c"], display_labels=["Not profitable", "Profitable"],
                                            ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (test data)")
    fig.tight_layout()
    left.pyplot(fig)
    fig, ax = _new_fig(5, 4)
    ax.barh(m["importance"].index[::-1], m["importance"].values[::-1], color=GREEN)
    ax.set_title("Top 10 features")
    fig.tight_layout()
    right.pyplot(fig)
    st.dataframe(m["report"])

    st.subheader("Model 2: prediction - how much profit will an order make?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Random Forest R2", f"{m['r2']:.2f}", f"{m['r2'] - m['base_r2']:+.2f} vs baseline")
    c2.metric("Average error (MAE)", f"{m['mae']:,.0f}", f"{m['mae'] - m['base_mae']:+,.0f} vs baseline",
              delta_color="inverse")
    c3.metric("Baseline (Linear Regression) R2", f"{m['base_r2']:.2f}")
    fig, ax = _new_fig(7, 4.5)
    ax.scatter(m["yr_test"], m["pred_r"], s=8, alpha=0.4, color=BLUE)
    low, high = float(m["yr_test"].min()), float(m["yr_test"].max())
    ax.plot([low, high], [low, high], "r--", label="perfect prediction")
    ax.set_title("Predicted vs actual profit (test data)")
    ax.set_xlabel("Actual profit")
    ax.set_ylabel("Predicted profit")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Try the models on a new order")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        region = c1.selectbox("Region", REGIONS)
        category = c2.selectbox("Product category", CATEGORIES)
        segment = c3.selectbox("Customer segment", SEGMENTS)
        ship_mode = c1.selectbox("Ship mode", SHIP_MODES)
        quantity = c2.number_input("Order quantity", 1, 100, 20)
        unit_price = c3.number_input("Unit price", 0.5, 7000.0, 150.0)
        discount = c1.number_input("Discount (%)", 0.0, 30.0, 10.0)
        shipping = c2.number_input("Shipping cost", 0.0, 200.0, 25.0)
        submitted = st.form_submit_button("Predict")
    if submitted:
        r = predict_order(region, category, segment, ship_mode, quantity, unit_price, discount / 100, shipping)
        (st.success if r["predicted_profitable"] else st.warning)(
            f"Predicted: {'PROFITABLE' if r['predicted_profitable'] else 'NOT profitable'} "
            f"(probability of profit {r['probability_profitable']:.0%}). "
            f"Estimated profit: {r['estimated_profit']:,.2f}")


def caption(tools: list, model: str) -> str:
    """Small line under an answer: which tools ran and which model answered."""
    return ("🔧 Tools used: " + ", ".join(tools) + "  |  " if tools else "") + f"Model: {model}"


def page_assistant(api_key: str, choice: str):
    st.title("AI Assistant")
    st.session_state.setdefault("messages", [])
    if not api_key:
        st.info("Add your Gemini API key in the sidebar (free at aistudio.google.com/apikey) to chat. "
                "The Dashboard and ML Models pages work without a key.")
        return
    queued = None
    with st.expander("Example questions", expanded=not st.session_state.messages):
        for question in EXAMPLE_QUESTIONS:
            if st.button(question, key=question):
                queued = question

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            show_text(message["content"])
            for fig in message.get("charts", []):
                st.pyplot(fig)
            if message.get("model"):
                st.caption(caption(message["tools"], message["model"]))

    prompt = st.chat_input("Ask about sales, regions, trends or predictions...") or queued
    if prompt:
        with st.chat_message("user"):
            show_text(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, charts, tools, model = run_turn(api_key, choice, prompt)
            show_text(answer)
            for fig in charts:
                st.pyplot(fig)
            if model:
                st.caption(caption(tools, model))
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append({"role": "assistant", "content": answer, "charts": charts,
                                          "tools": tools, "model": model})


# ============================================================================
# 7. MAIN: sidebar (navigation + API key) and page routing
# ============================================================================
def main():
    st.sidebar.title("📊 Manager's AI Assistant")
    page = st.sidebar.radio("Page", ["Overview", "Dashboard", "ML Models", "AI Assistant"])

    st.sidebar.divider()
    st.sidebar.subheader("Gemini API")
    configured_key, source = resolve_api_key()
    typed_key = st.sidebar.text_input("API key", type="password", placeholder="Paste a Gemini API key",
                                      help="Optional if a key is already set in .streamlit/secrets.toml or the "
                                           "GEMINI_API_KEY environment variable. Typing a key here overrides it.")
    api_key = typed_key.strip() or configured_key
    if typed_key.strip():
        st.sidebar.success("Key entered. Use 'Test connection' to check it.")
    elif configured_key:
        st.sidebar.success(f"Key found ({source}). Use 'Test connection' to check it.")
    else:
        st.sidebar.warning("No key yet.")
    choice = st.sidebar.selectbox("Model", [AUTO] + FALLBACK_MODELS,
                                  help="Auto tries the next model when Google reports one as overloaded.")

    if st.sidebar.button("Test connection"):
        if not api_key:
            st.sidebar.error("Add an API key first.")
        else:
            with st.sidebar:
                with st.spinner("Testing..."):
                    ok, lines = test_connection(api_key, choice)
            (st.sidebar.success if ok else st.sidebar.error)("\n\n".join(lines))
    if st.sidebar.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.history = []

    if page == "Overview":
        page_overview()
    elif page == "Dashboard":
        page_dashboard()
    elif page == "ML Models":
        page_models()
    else:
        page_assistant(api_key, choice)


main()
