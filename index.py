"""
Data Analysis Studio – colourful, interactive dashboard (Streamlit + Plotly)
===========================================================================
Upload a CSV / Excel file (or use the built-in sample) and explore it with
high-contrast KPI cards, switchable palettes, dark / light charts, data cleaning,
search + pandas-query filters, forecasting, pivots, segment comparison, outlier
hunting, k-means clustering, animated & 3D explorers, insights and Excel / HTML exports.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import io
import math
import re
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- #
# Configuration & colour palettes
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Data Analysis Studio", page_icon="📊", layout="wide")

MAX_CATEGORY_LEVELS = 200   # text columns with more unique values are treated as free text / IDs
MAX_FILTER_LEVELS = 100     # only offer multiselect filters up to this many unique values
FREQUENCIES = {"Daily": "D", "Weekly": "W", "Monthly": "MS", "Quarterly": "QS", "Yearly": "YS"}
AGGREGATIONS = ["sum", "mean", "median", "min", "max", "count"]
KPI_AGGS = {"Average": "mean", "Sum": "sum", "Median": "median", "Max": "max", "Min": "min"}

# colors: qualitative cycle · cont: continuous scale · div: (negative, positive) ends of the
# diverging heat-map scale · accent: UI chrome colour (tabs, borders) readable on light & dark pages.
PALETTES = {
    "⚡ Neon Contrast": {
        "colors": ["#00E5FF", "#FF2E93", "#FFD60A", "#9D6BFF", "#00F5A0", "#FF7A33", "#4D9DFF", "#C6FF00"],
        "cont": ["#240046", "#7B2CBF", "#FF2E93", "#FFD60A"],
        "div": ("#00E5FF", "#FF2E93"), "accent": "#7C4DFF"},
    "🌅 Sunset": {
        "colors": ["#FF6B6B", "#FFA94D", "#FFD43B", "#B197FC", "#F783AC", "#4DABF7", "#38D9A9", "#FF8787"],
        "cont": ["#3B0A45", "#B5179E", "#FF6B6B", "#FFD43B"],
        "div": ("#4DABF7", "#FF6B6B"), "accent": "#F76707"},
    "🌊 Ocean vs Coral": {
        "colors": ["#22D3EE", "#F43F5E", "#818CF8", "#F59E0B", "#2DD4BF", "#38BDF8", "#FACC15", "#A78BFA"],
        "cont": ["#0B132B", "#1C6E8C", "#22D3EE", "#FACC15"],
        "div": ("#38BDF8", "#F43F5E"), "accent": "#0EA5E9"},
    "🌿 Forest & Fire": {
        "colors": ["#34D399", "#FB923C", "#A3E635", "#F43F5E", "#FBBF24", "#60A5FA", "#E879F9", "#2DD4BF"],
        "cont": ["#052E16", "#16A34A", "#A3E635", "#FB923C"],
        "div": ("#2DD4BF", "#FB923C"), "accent": "#10B981"},
}
DEFAULT_PALETTE = "⚡ Neon Contrast"


def theme() -> dict:
    """Current colour theme, built from the sidebar selections."""
    p = PALETTES[st.session_state.get("palette_name", DEFAULT_PALETTE)]
    dark = st.session_state.get("chart_style", "Dark") == "Dark"
    neutral = "#1F2937" if dark else "#F3F4F6"
    return {
        **p,
        "dark": dark,
        "template": "plotly_dark" if dark else "plotly_white",
        "bg": "#111827" if dark else "#FFFFFF",
        "fg": "#F3F4F6" if dark else "#1F2937",
        "grid": "#2B3445" if dark else "#E5E7EB",
        "div_scale": [[0, p["div"][0]], [0.5, neutral], [1, p["div"][1]]],
    }


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply the active colour theme to any Plotly figure."""
    T = theme()
    fig.update_layout(
        template=T["template"], paper_bgcolor=T["bg"], plot_bgcolor=T["bg"],
        font=dict(color=T["fg"]), colorway=T["colors"], margin=dict(l=12, r=12, t=36, b=12),
        hoverlabel=dict(bgcolor="#000000" if T["dark"] else "#FFFFFF", font_color=T["fg"]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    fig.update_yaxes(gridcolor=T["grid"], zerolinecolor=T["grid"])
    if height:
        fig.update_layout(height=height)
    return fig


def show(fig: go.Figure, height: int | None = None) -> None:
    """Style and render a Plotly figure (theme=None keeps our colours intact)."""
    st.plotly_chart(style_fig(fig, height), width="stretch", theme=None,
                    config={"displaylogo": False})


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def fmt_num(x) -> str:
    """Human-friendly number formatting (1.2K, 3.4M, ...)."""
    if x is None or pd.isna(x):
        return "–"
    ax = abs(x)
    for div, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if ax >= div:
            return f"{x / div:,.2f}{suffix}"
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}"


def corr_label(r: float) -> str:
    """Verbal strength of a correlation coefficient."""
    a = abs(r)
    if a >= 0.7:
        return "strong"
    if a >= 0.4:
        return "moderate"
    if a >= 0.2:
        return "weak"
    return "negligible"


def make_unique(columns) -> list[str]:
    """Strip names and de-duplicate them so Plotly / pandas never choke."""
    seen, result = {}, []
    for c in map(lambda v: str(v).strip(), columns):
        if c in seen:
            seen[c] += 1
            result.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            result.append(c)
    return result


# --------------------------------------------------------------------------- #
# Data loading (cached)
# --------------------------------------------------------------------------- #
def _parse_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns that clearly contain dates into datetime64."""
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        sample = s.dropna().astype(str).head(200)
        if sample.empty:
            continue
        # Skip pure numbers, and require digits so month names etc. stay categorical.
        if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.5:
            continue
        if sample.str.contains(r"\d").mean() < 0.9:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.9:
                df[col] = pd.to_datetime(s, errors="coerce", format="mixed")
    return df


@st.cache_data(show_spinner=False)
def list_excel_sheets(file_bytes: bytes) -> list[str]:
    """Return sheet names of an Excel workbook."""
    return pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names


@st.cache_data(show_spinner="Loading data…")
def load_data(file_bytes: bytes, filename: str, sheet: str | None = None) -> pd.DataFrame:
    """Read a CSV / Excel upload into a cleaned DataFrame (raises ValueError on problems)."""
    name = filename.lower()
    if name.endswith((".csv", ".txt")):
        df = None
        for encoding in ("utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("Could not decode the CSV file (tried UTF-8 and Latin-1).")
    elif name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet or 0)
    else:
        raise ValueError("Unsupported file format. Please upload a .csv, .xlsx or .xls file.")

    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty or df.shape[1] == 0:
        raise ValueError("The file contains no usable data.")
    df.columns = make_unique(df.columns)
    df = _parse_datetime_columns(df)
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def make_sample_data() -> pd.DataFrame:
    """Synthetic retail-sales dataset used when nothing is uploaded."""
    rng = np.random.default_rng(42)
    n = 1500
    days = rng.integers(0, 730, n)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(days, unit="D")
    units = rng.integers(1, 20, n)
    unit_price = rng.lognormal(3.5, 0.6, n).round(2)
    discount = rng.choice([0, 0.05, 0.10, 0.20], n)
    growth = 1 + days / 730 * 0.5                       # revenue grows over time
    revenue = (units * unit_price * (1 - discount) * growth).round(2)
    spike = rng.choice(n, 8, replace=False)             # a few outliers
    revenue[spike] *= 8
    cost = (revenue * rng.uniform(0.5, 0.85, n)).round(2)

    df = pd.DataFrame({
        "Order Date": dates,
        "Region": rng.choice(["North", "South", "East", "West"], n, p=[.3, .25, .25, .2]),
        "Category": rng.choice(["Electronics", "Furniture", "Clothing", "Groceries", "Sports"], n),
        "Channel": rng.choice(["Online", "Retail", "Wholesale"], n, p=[.5, .35, .15]),
        "Units": units,
        "Unit Price": unit_price,
        "Discount": discount,
        "Revenue": revenue,
        "Cost": cost,
        "Profit": (revenue - cost).round(2),
    })
    df.loc[rng.choice(n, 45, replace=False), "Discount"] = np.nan   # missing values
    df.loc[rng.choice(n, 20, replace=False), "Region"] = None
    return df.sort_values("Order Date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Column profiling (cached)
# --------------------------------------------------------------------------- #
def _is_year_column(s: pd.Series, name: str) -> bool:
    """True for integer-like columns named 'year'/'yr' with plausible values."""
    if not any(k in name.lower() for k in ("year", "yr")):
        return False
    s = s.dropna()
    if s.empty or not (pd.api.types.is_integer_dtype(s) or (s % 1 == 0).all()):
        return False
    return 1000 <= s.min() and s.max() <= 3000


@st.cache_data(show_spinner=False)
def detect_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify columns into numeric / categorical / datetime / year roles."""
    datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    year_cols = [c for c in numeric_cols if _is_year_column(df[c], c)]
    categorical = [
        c for c in df.columns
        if c not in datetime_cols and c not in numeric_cols
        and 1 <= df[c].nunique(dropna=True) <= MAX_CATEGORY_LEVELS
    ]
    return {
        "numeric": numeric_cols,
        "measures": [c for c in numeric_cols if c not in year_cols],  # numeric minus year-like
        "categorical": categorical,
        "datetime": datetime_cols,
        "year": year_cols,
        "time": datetime_cols + year_cols,                           # usable as a trend axis
    }


# --------------------------------------------------------------------------- #
# Sidebar: data source + filters
# --------------------------------------------------------------------------- #
def sidebar_data_source() -> tuple[pd.DataFrame, str]:
    """Upload widget with graceful fallback to the sample dataset."""
    st.sidebar.header("📁 Data")
    uploaded = st.sidebar.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded is None:
        st.sidebar.info("No file uploaded – showing the built-in sample dataset.")
        return make_sample_data(), "Sample retail-sales dataset"

    try:
        raw, sheet = uploaded.getvalue(), None
        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            sheets = list_excel_sheets(raw)
            sheet = st.sidebar.selectbox("Sheet", sheets) if len(sheets) > 1 else sheets[0]
        return load_data(raw, uploaded.name, sheet), uploaded.name
    except Exception as exc:  # noqa: BLE001 – show any parsing problem to the user
        st.sidebar.error(f"Could not read **{uploaded.name}**: {exc}")
        st.sidebar.warning("Falling back to the sample dataset.")
        return make_sample_data(), "Sample retail-sales dataset"


CLEAN_MISSING = ["Keep as is", "Drop rows with missing values", "Fill numeric with mean",
                 "Fill numeric with median", "Fill numeric with 0", "Fill categorical with mode",
                 "Fill all (median + mode)"]
CLEAN_OUTLIERS = ["Keep as is", "Remove outlier rows (IQR)", "Cap outliers (IQR)"]


@st.cache_data(show_spinner=False)
def clean_data(df: pd.DataFrame, drop_dupes: bool, missing: str, outliers: str,
               measures: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Apply the chosen cleaning steps and return (cleaned frame, human-readable log)."""
    out, log = df.copy(), []
    if drop_dupes:
        n = int(out.duplicated().sum())
        if n:
            out = out.drop_duplicates()
            log.append(f"Dropped {n:,} duplicate rows")
    num = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c]) and not pd.api.types.is_bool_dtype(out[c])]
    txt = [c for c in out.columns if c not in num and not pd.api.types.is_datetime64_any_dtype(out[c])]

    if missing == "Drop rows with missing values":
        before = len(out)
        out = out.dropna()
        log.append(f"Dropped {before - len(out):,} rows with missing values")
    if missing.startswith("Fill numeric") or missing == "Fill all (median + mode)":
        how = "mean" if "mean" in missing else "zero" if missing.endswith("0") else "median"
        for c in num:
            k = int(out[c].isna().sum())
            if k:
                out[c] = out[c].fillna(0 if how == "zero" else getattr(out[c], how)())
                log.append(f"Filled {k:,} missing in '{c}' ({how})")
    if missing in ("Fill categorical with mode", "Fill all (median + mode)"):
        for c in txt:
            mode, k = out[c].mode(dropna=True), int(out[c].isna().sum())
            if k and len(mode):
                out[c] = out[c].fillna(mode.iloc[0])
                log.append(f"Filled {k:,} missing in '{c}' (mode '{mode.iloc[0]}')")

    if outliers != "Keep as is":
        bad = pd.Series(False, index=out.index)
        for m in [m for m in measures if m in out.columns]:
            s = out[m]
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            if not iqr or pd.isna(iqr):
                continue
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            flagged = (s < lo) | (s > hi)
            if outliers.startswith("Cap"):
                if flagged.sum():
                    out[m] = s.clip(lo, hi)
                    log.append(f"Capped {int(flagged.sum()):,} outliers in '{m}'")
            else:
                bad |= flagged
        if outliers.startswith("Remove"):
            log.append(f"Removed {int(bad.sum()):,} outlier rows")
            out = out[~bad]
    return out.reset_index(drop=True), log


def sidebar_cleaning(df: pd.DataFrame, cols: dict[str, list[str]]) -> tuple[pd.DataFrame, list[str]]:
    """Optional cleaning step applied before filters."""
    with st.sidebar.expander("🧹 Data cleaning", expanded=False):
        dupes = st.checkbox("Drop duplicate rows", False, key="clean_dupes")
        missing = st.selectbox("Missing values", CLEAN_MISSING, key="clean_missing")
        outl = st.selectbox("Outliers", CLEAN_OUTLIERS, key="clean_outliers")
    if not dupes and missing == CLEAN_MISSING[0] and outl == CLEAN_OUTLIERS[0]:
        return df, []
    cleaned, log = clean_data(df, dupes, missing, outl, cols["measures"])
    if cleaned.empty:
        st.sidebar.error("Cleaning would remove every row – using the raw data instead.")
        return df, []
    return cleaned, log


def reset_filters() -> None:
    """Callback: drop every filter widget state so each control returns to its default."""
    for key in list(st.session_state.keys()):
        if key.startswith(("cat_", "num_", "date_", "flt_")):
            del st.session_state[key]


def sidebar_appearance() -> None:
    """Palette + chart-style pickers."""
    with st.sidebar.expander("🎨 Appearance", expanded=True):
        name = st.selectbox("Colour palette", list(PALETTES), key="palette_name")
        st.radio("Chart style", ["Dark", "Light"], horizontal=True, key="chart_style")
        swatches = "".join(f'<span style="display:inline-block;width:26px;height:16px;border-radius:4px;'
                           f'margin-right:4px;background:{c}"></span>' for c in PALETTES[name]["colors"])
        st.markdown(swatches, unsafe_allow_html=True)


def sidebar_filters(df: pd.DataFrame, cols: dict[str, list[str]]) -> pd.DataFrame:
    """Render categorical / numeric / date filters and return the filtered frame."""
    st.sidebar.header("🔎 Filters")
    st.sidebar.button("↺ Reset all filters", on_click=reset_filters, key="reset_btn")
    mask = pd.Series(True, index=df.index)

    # --- Text search + advanced pandas query --------------------------------
    with st.sidebar.expander("🔍 Search & query", expanded=False):
        term = st.text_input("Search text columns", key="flt_search", placeholder="e.g. USA")
        expr = st.text_area("Advanced query (pandas)", key="flt_query", height=70,
                            placeholder="`Col name` > 10 and Region == 'North'")
    if term:
        hit = pd.Series(False, index=df.index)
        for c in df.columns:
            if c not in cols["numeric"] and c not in cols["datetime"]:
                hit |= df[c].astype(str).where(df[c].notna(), "").str.contains(term, case=False, regex=False)
        mask &= hit
    if expr.strip():
        try:
            mask &= df.index.isin(df.query(expr, engine="python").index)
        except Exception as exc:  # noqa: BLE001 – show query problems to the user
            st.sidebar.error(f"Query error: {exc}")

    # --- Categorical filters -------------------------------------------------
    filterable = [c for c in cols["categorical"] if df[c].nunique(dropna=True) <= MAX_FILTER_LEVELS]
    if filterable:
        with st.sidebar.expander("Categorical", expanded=True):
            for col in filterable[:8]:
                options = sorted(df[col].dropna().astype(str).unique())
                chosen = st.multiselect(col, options, default=options, key=f"cat_{col}")
                if len(chosen) != len(options):
                    mask &= df[col].astype(str).isin(chosen)

    # --- Numeric range filters ----------------------------------------------
    if cols["numeric"]:
        with st.sidebar.expander("Numeric ranges", expanded=True):
            default_cols = (cols["year"] + cols["measures"])[:2]
            selected = st.multiselect("Columns to filter", cols["numeric"], default=default_cols,
                                      key="num_filter_cols")
            for col in selected:
                s = df[col].dropna()
                if s.empty or s.min() == s.max():
                    st.caption(f"{col}: constant / empty – nothing to filter.")
                    continue
                if pd.api.types.is_integer_dtype(df[col]):
                    lo, hi = int(s.min()), int(s.max())
                    value = st.slider(col, lo, hi, (lo, hi), key=f"num_{col}")
                else:
                    lo, hi = float(s.min()), float(s.max())
                    value = st.slider(col, lo, hi, (lo, hi), step=(hi - lo) / 200,
                                      format="%.4g", key=f"num_{col}")
                if value != (lo, hi):
                    mask &= df[col].between(value[0], value[1])

    # --- Date range filters --------------------------------------------------
    if cols["datetime"]:
        with st.sidebar.expander("Date range", expanded=True):
            for col in cols["datetime"][:2]:
                s = df[col].dropna()
                if s.empty or s.min().date() == s.max().date():
                    continue
                dmin, dmax = s.min().date(), s.max().date()
                value = st.date_input(col, (dmin, dmax), min_value=dmin, max_value=dmax,
                                      key=f"date_{col}")
                if isinstance(value, (tuple, list)) and len(value) == 2 and tuple(value) != (dmin, dmax):
                    start = pd.Timestamp(value[0])
                    end = pd.Timestamp(value[1]) + pd.Timedelta(days=1)
                    mask &= (df[col] >= start) & (df[col] < end)

    return df.loc[mask]


# --------------------------------------------------------------------------- #
# Heavy computations (cached)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def compute_correlation(df_num: pd.DataFrame, method: str) -> pd.DataFrame:
    """Correlation matrix for the given numeric frame."""
    return df_num.corr(method=method)


@st.cache_data(show_spinner=False)
def flag_outliers(df_num: pd.DataFrame, method: str, thr: float) -> pd.DataFrame:
    """Boolean frame marking outliers per column (Z-score or IQR multiplier)."""
    flags = pd.DataFrame(False, index=df_num.index, columns=df_num.columns)
    for c in df_num.columns:
        s = df_num[c]
        if method == "Z-score":
            sd = s.std()
            if sd and not pd.isna(sd):
                flags[c] = (s - s.mean()).abs() / sd > thr
        else:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr and not pd.isna(iqr):
                flags[c] = (s < q1 - thr * iqr) | (s > q3 + thr * iqr)
    return flags


@st.cache_data(show_spinner=False)
def run_kmeans(X: np.ndarray, k: int, n_init: int = 5, seed: int = 42):
    """Plain-numpy k-means (k-means++ init). Returns (inertia, labels, centers)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = ((X[:, None, :] - np.array(centers)[None]) ** 2).sum(2).min(1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1 / len(X))
            centers.append(X[rng.choice(len(X), p=p)])
        centers = np.array(centers)
        for _ in range(100):
            labels = ((X[:, None, :] - centers[None]) ** 2).sum(2).argmin(1)
            new = np.array([X[labels == j].mean(0) if (labels == j).any() else centers[j] for j in range(k)])
            if np.allclose(new, centers):
                break
            centers = new
        inertia = float(((X - centers[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, labels, centers)
    return best


@st.cache_data(show_spinner=False)
def pca_2d(X: np.ndarray):
    """Project standardised data on its first two principal components."""
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    return X @ vt[:2].T, (s ** 2 / (s ** 2).sum())[:2]


@st.cache_data(show_spinner=False)
def generate_insights(df: pd.DataFrame, measures: list[str], categorical: list[str],
                      datetime_cols: list[str], year_cols: list[str]) -> list[tuple[str, str]]:
    """Return a list of (level, message) insights; level ∈ {info, success, warning}."""
    out: list[tuple[str, str]] = []
    n = len(df)
    out.append(("info", f"The current selection contains **{n:,} rows** and **{df.shape[1]} columns**."))
    if n < 30:
        out.append(("warning", "Fewer than 30 rows are selected – statistics may be unreliable."))

    # Missing data
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        out.append(("success", "No missing values in the selected data."))
    else:
        worst = ", ".join(f"**{c}** ({v / n:.1%})" for c, v in missing.head(3).items())
        level = "warning" if (missing / n).max() > 0.05 else "info"
        out.append((level, f"{len(missing)} column(s) contain missing values; most affected: {worst}."))
    dupes = int(df.duplicated().sum())
    if dupes:
        out.append(("warning", f"{dupes:,} fully duplicated row(s) detected."))

    # Top category
    cat = next((c for c in categorical if 2 <= df[c].nunique() <= 50), None)
    if cat is not None and n:
        counts = df[cat].value_counts()
        out.append(("info", f"Most frequent **{cat}**: **{counts.index[0]}** "
                            f"({counts.iloc[0]:,} rows, {counts.iloc[0] / counts.sum():.1%} of non-missing)."))
        if measures:
            m = measures[0]
            means = df.groupby(cat)[m].mean().dropna()
            if len(means) > 1:
                out.append(("info", f"Highest average **{m}** by {cat}: **{means.idxmax()}** "
                                    f"({fmt_num(means.max())}); lowest: **{means.idxmin()}** ({fmt_num(means.min())})."))

    # Correlations
    if len(measures) >= 2:
        corr = df[measures].corr()
        pairs = [(abs(corr.iloc[i, j]), corr.iloc[i, j], measures[i], measures[j])
                 for i in range(len(measures)) for j in range(i + 1, len(measures))
                 if pd.notna(corr.iloc[i, j])]
        for _, r, a, b in sorted(pairs, reverse=True)[:3]:
            direction = "positive" if r > 0 else "negative"
            out.append(("info", f"**{a}** vs **{b}**: {corr_label(r)} {direction} correlation (r = {r:.2f})."))

    # Outliers (IQR rule)
    flagged = []
    for m in measures:
        s = df[m].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        k = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if k:
            flagged.append((k, m, k / len(s)))
    if flagged:
        text = ", ".join(f"**{m}** ({k:,} rows, {p:.1%})" for k, m, p in sorted(flagged, reverse=True)[:3])
        out.append(("warning", f"Potential outliers (1.5×IQR rule) in: {text}."))
    elif measures:
        out.append(("success", "No outliers flagged by the 1.5×IQR rule."))

    # Trends over time
    time_col = (datetime_cols or year_cols or [None])[0]
    if time_col and measures:
        if time_col in datetime_cols:
            tmp = df[[time_col] + measures].dropna(subset=[time_col])
            grouped = tmp.groupby(tmp[time_col].dt.to_period("M").dt.to_timestamp())[measures].mean()
            x = (grouped.index - grouped.index.min()).days / 365.25   # years
        else:
            grouped = df.groupby(time_col)[measures].mean()
            x = grouped.index.to_numpy(dtype=float)
        trends = []
        if len(grouped) >= 4:
            for m in measures[:8]:
                y = grouped[m].to_numpy(dtype=float)
                ok = ~np.isnan(y)
                if ok.sum() >= 4 and np.nanstd(y) > 0:
                    r = np.corrcoef(np.asarray(x)[ok], y[ok])[0, 1]
                    slope = np.polyfit(np.asarray(x)[ok], y[ok], 1)[0]
                    trends.append((abs(r), r, m, slope, np.nanmean(y)))
        strong = [t for t in sorted(trends, reverse=True) if t[0] >= 0.5][:3]
        if strong:
            for _, r, m, slope, mean in strong:
                pct = f" (~{slope / mean:+.1%} of the mean per year)" if mean else ""
                word = "upward" if slope > 0 else "downward"
                out.append(("info", f"**{m}** shows a {word} trend over **{time_col}**: "
                                    f"{slope:+,.3g} per year{pct}, r = {r:.2f}."))
        elif trends:
            out.append(("info", f"No strong linear trend (|r| ≥ 0.5) found in numeric columns over **{time_col}**."))
    return out


# --------------------------------------------------------------------------- #
# Styling helpers (CSS + HTML cards)
# --------------------------------------------------------------------------- #
CSS = """
<style>
.hero{background:linear-gradient(120deg,#0b1020 0%,#1b1464 55%,__ACCENT__ 170%);color:#fff;
      padding:1.4rem 1.6rem;border-radius:18px;margin-bottom:1rem;
      box-shadow:0 8px 28px rgba(0,0,0,.28);}
.hero-title{font-size:2rem;font-weight:800;letter-spacing:.3px;}
.hero-sub{opacity:.85;margin:.15rem 0 .8rem 0;}
.chip{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.28);
      color:#fff;padding:.18rem .7rem;border-radius:999px;margin:0 .4rem .3rem 0;font-size:.82rem;}
.kpi{background:linear-gradient(145deg,#0f172a,#1e293b);border-left:6px solid var(--accent);
     border-radius:14px;padding:.85rem 1rem;color:#fff;margin-bottom:.6rem;
     box-shadow:0 4px 14px rgba(0,0,0,.25);transition:transform .15s ease, box-shadow .15s ease;}
.kpi:hover{transform:translateY(-3px);box-shadow:0 0 18px var(--accent);}
.kpi-label{color:var(--accent);font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.6px;
           white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.kpi-value{font-size:1.75rem;font-weight:800;line-height:1.25;}
.kpi-sub{color:#cbd5e1;font-size:.75rem;}
.kpi-bar{height:5px;background:rgba(255,255,255,.15);border-radius:4px;margin-top:.5rem;overflow:hidden;}
.kpi-bar span{display:block;height:100%;background:var(--accent);border-radius:4px;}
.sec{margin:.2rem 0 .6rem 0;}
.sec-title{font-size:1.15rem;font-weight:700;border-left:6px solid __ACCENT__;padding-left:.6rem;}
.sec-sub{opacity:.7;font-size:.82rem;padding-left:.95rem;}
.insight{background:#111827;color:#F3F4F6;border-left:6px solid var(--lvl);border-radius:12px;
         padding:.8rem 1rem;margin-bottom:.7rem;box-shadow:0 3px 10px rgba(0,0,0,.2);}
.insight b{color:var(--lvl);}
div[data-testid="stMetric"]{background:rgba(128,128,128,.10);border-left:5px solid __ACCENT__;
         padding:.6rem .9rem;border-radius:12px;}
button[role="tab"][aria-selected="true"]{color:__ACCENT__ !important;font-weight:700;}
.stTabs [data-baseweb="tab-highlight"]{background-color:__ACCENT__ !important;height:3px;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS.replace("__ACCENT__", theme()["accent"]), unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    """Coloured section heading."""
    sub = f'<div class="sec-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="sec"><div class="sec-title">{html.escape(title)}</div>{sub}</div>',
                unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str, pos: float | None, accent: str) -> str:
    """HTML for one dark KPI card with an accent colour and a mini position bar."""
    bar = (f'<div class="kpi-bar"><span style="width:{max(0, min(1, pos)) * 100:.0f}%"></span></div>'
           if pos is not None else "")
    return (f'<div class="kpi" style="--accent:{accent}"><div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div><div class="kpi-sub">{html.escape(sub)}</div>'
            f'{bar}</div>')


INSIGHT_STYLE = {"info": ("#38BDF8", "💡"), "success": ("#34D399", "✅"), "warning": ("#FBBF24", "⚠️")}


def insight_card(level: str, text: str) -> str:
    """HTML for one insight card (markdown **bold** → <b>)."""
    color, icon = INSIGHT_STYLE.get(level, INSIGHT_STYLE["info"])
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))
    return f'<div class="insight" style="--lvl:{color}">{icon}&nbsp; {body}</div>'


def scaled_size(s: pd.Series) -> pd.Series:
    """Scale a numeric series to a positive 0.05–1.05 range for bubble sizes."""
    rng = s.max() - s.min()
    out = (s - s.min()) / rng if rng else s * 0 + 0.5
    return out.fillna(0).clip(lower=0) + 0.05


# --------------------------------------------------------------------------- #
# UI sections
# --------------------------------------------------------------------------- #
def render_hero(source: str, full_df: pd.DataFrame, cols: dict[str, list[str]]) -> None:
    chips = [f"📁 {source}", f"🧮 {len(full_df):,} rows", f"🧱 {full_df.shape[1]} columns",
             f"🔢 {len(cols['numeric'])} numeric", f"🏷️ {len(cols['categorical'])} categorical"]
    if cols["time"]:
        chips.append(f"🕒 time axis: {cols['time'][0]}")
    chip_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    st.markdown(f'<div class="hero"><div class="hero-title">📊 Data Analysis Studio</div>'
                f'<div class="hero-sub">Slice, explore and understand your data in seconds.</div>'
                f'{chip_html}</div>', unsafe_allow_html=True)


def render_kpis(df: pd.DataFrame, total_rows: int, measures: list[str]) -> None:
    """Colourful KPI cards with a switchable statistic."""
    T = theme()
    section("Key metrics", "Pick the columns and the statistic – the bar shows where the mean sits between min and max.")
    chosen: list[str] = []
    agg_label = "Average"
    if measures:
        c1, c2 = st.columns([3, 2])
        chosen = c1.multiselect("Numeric columns for KPI cards", measures, default=measures[:4], key="kpi_cols")
        agg_label = c2.radio("Statistic", list(KPI_AGGS), horizontal=True, key="kpi_agg")

    cards = [kpi_card("Rows (filtered)", f"{len(df):,}", f"{len(df) / total_rows:.0%} of {total_rows:,} rows",
                      len(df) / total_rows, T["colors"][0])]
    for i, col in enumerate(chosen):
        s = df[col]
        value = getattr(s, KPI_AGGS[agg_label])()
        lo, hi, mean = s.min(), s.max(), s.mean()
        pos = (mean - lo) / (hi - lo) if pd.notna(mean) and hi > lo else 0.5
        cards.append(kpi_card(f"{agg_label} · {col}", fmt_num(value),
                              f"Min {fmt_num(lo)} · Max {fmt_num(hi)} · n={s.count():,}", pos,
                              T["colors"][(i + 1) % len(T["colors"])]))
    for start in range(0, len(cards), 5):                       # rows of up to 5 cards
        row = st.columns(5)
        for slot, card in zip(row, cards[start:start + 5]):
            slot.markdown(card, unsafe_allow_html=True)

    if chosen:
        with st.expander("Detailed KPI table"):
            summary = df[chosen].agg(["count", "sum", "mean", "median", "min", "max"]).T
            st.dataframe(summary.style.format("{:,.2f}"), width="stretch")
    elif not measures:
        st.info("No numeric columns found – KPI cards are limited to the row count.")


def render_overview(df: pd.DataFrame, full: pd.DataFrame, cols: dict[str, list[str]]) -> None:
    """Shape, column types, missing values and a data preview."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (filtered / total)", f"{len(df):,} / {len(full):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    def role(c: str) -> str:
        if c in cols["datetime"]:
            return "datetime"
        if c in cols["year"]:
            return "numeric (year)"
        if c in cols["numeric"]:
            return "numeric"
        return "categorical" if c in cols["categorical"] else "text / other"

    profile = pd.DataFrame({
        "Column": df.columns,
        "Dtype": [str(t) for t in df.dtypes],
        "Role": [role(c) for c in df.columns],
        "Non-null": df.notna().sum().values,
        "Missing": df.isna().sum().values,
        "Missing %": (df.isna().mean() * 100).round(2).values,
        "Unique": df.nunique().values,
    })
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            section("Column types & missing values")
            st.dataframe(profile, hide_index=True, width="stretch", column_config={
                "Missing %": st.column_config.ProgressColumn("Missing %", format="%.1f%%",
                                                             min_value=0, max_value=100)})
    with right:
        with st.container(border=True):
            section("Missing values by column")
            miss = profile[profile["Missing"] > 0]
            if miss.empty:
                st.success("No missing values 🎉")
            else:
                fig = px.bar(miss, x="Missing", y="Column", orientation="h", text="Missing %",
                             color="Missing", color_continuous_scale=theme()["cont"])
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
                show(fig, height=320)

    section("Data preview")
    n_rows = st.slider("Rows to preview", 5, min(100, max(len(df), 6)), min(10, len(df)), key="preview_n")
    st.dataframe(df.head(n_rows), width="stretch")
    if cols["measures"]:
        with st.expander("Descriptive statistics"):
            st.dataframe(df[cols["measures"]].describe().T, width="stretch")
    render_column_profiler(df, cols)


def chart_histogram(df, cols) -> None:
    T = theme()
    with st.container(border=True):
        section("Distribution", "Histogram with marginal plot and mean / median markers.")
        if not cols["measures"]:
            st.info("No numeric columns available for a histogram.")
            return
        c1, c2 = st.columns(2)
        x = c1.selectbox("Column", cols["measures"], key="hist_x")
        bins = c2.slider("Bins", 5, 100, 30, key="hist_bins")
        c3, c4 = st.columns(2)
        marginal = c3.radio("Marginal", ["box", "violin", "rug", "none"], horizontal=True, key="hist_marg")
        scale = c4.radio("Scale", ["Count", "Percent", "Density"], horizontal=True, key="hist_scale")
        color_opts = ["None"] + [c for c in cols["categorical"] if df[c].nunique() <= 10]
        c5, c6 = st.columns(2)
        color = c5.selectbox("Color by", color_opts, key="hist_color")
        lines = c6.toggle("Show mean / median lines", True, key="hist_lines")
        s = df[x].dropna()
        if s.empty:
            st.info(f"'{x}' has no values in the current selection.")
            return
        fig = px.histogram(df, x=x, nbins=bins, color=None if color == "None" else color,
                           marginal=None if marginal == "none" else marginal,
                           histnorm={"Count": None, "Percent": "percent", "Density": "probability density"}[scale],
                           barmode="overlay", opacity=0.85, color_discrete_sequence=T["colors"])
        if lines:
            fig.add_vline(x=s.mean(), line_dash="dash", line_width=3, line_color=T["colors"][1])
            fig.add_vline(x=s.median(), line_dash="dot", line_width=3, line_color=T["colors"][2])
        show(fig)
        st.caption(f"Mean (dashed) {fmt_num(s.mean())} · Median (dotted) {fmt_num(s.median())} · "
                   f"Std {fmt_num(s.std())} · Skew {s.skew():.2f}")


def chart_bar(df, cols) -> None:
    T = theme()
    with st.container(border=True):
        section("Category comparison", "Switch between bars, a treemap and a donut.")
        if not cols["categorical"]:
            st.info("No categorical columns available for this chart.")
            return
        view = st.radio("View", ["Bar", "Treemap", "Donut"], horizontal=True, key="bar_view")
        c1, c2 = st.columns(2)
        cat = c1.selectbox("Category", cols["categorical"], key="bar_cat")
        metric = c2.selectbox("Metric", ["Row count"] + cols["measures"], key="bar_metric")
        c3, c4 = st.columns(2)
        agg = c3.selectbox("Aggregation", AGGREGATIONS, index=1, key="bar_agg", disabled=metric == "Row count")
        top_n = c4.slider("Top N", 3, 50, 10, key="bar_top")
        if metric == "Row count":
            data, label = df[cat].value_counts().head(top_n), "Row count"
        else:
            data = df.groupby(cat)[metric].agg(agg).dropna().sort_values(ascending=False).head(top_n)
            label = f"{agg.title()} of {metric}"
        if data.empty:
            st.info("Nothing to plot for this combination.")
            return
        plot_df = data.rename(label).reset_index()
        plot_df.columns = [cat, label]
        plot_df[cat] = plot_df[cat].astype(str)
        if view != "Bar" and (plot_df[label] <= 0).any():
            st.caption("⚠️ Treemap / donut need positive values – showing bars instead.")
            view = "Bar"
        if view == "Bar":
            fig = px.bar(plot_df, x=label, y=cat, orientation="h", color=label,
                         color_continuous_scale=T["cont"], text_auto=".3s")
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        elif view == "Treemap":
            fig = px.treemap(plot_df, path=[cat], values=label, color=label, color_continuous_scale=T["cont"])
            fig.update_traces(textinfo="label+value")
        else:
            fig = px.pie(plot_df, names=cat, values=label, hole=0.55, color_discrete_sequence=T["colors"])
        show(fig)


def chart_trend(df, cols) -> None:
    T = theme()
    with st.container(border=True):
        section("Trend over time", "Zoom with the range slider, smooth with a rolling mean, split by category.")
        if not cols["time"] or not cols["measures"]:
            st.info("A time-series chart needs a date (or year) column and at least one numeric column.")
            return
        c1, c2, c3, c4 = st.columns(4)
        time_col = c1.selectbox("Time column", cols["time"], key="trend_time")
        y = c2.selectbox("Value", cols["measures"], key="trend_y")
        agg = c3.selectbox("Aggregation", AGGREGATIONS, index=1, key="trend_agg")
        group_opts = ["None"] + [c for c in cols["categorical"] if 2 <= df[c].nunique() <= 8]
        group = c4.selectbox("Split by", group_opts, key="trend_group")
        c5, c6, c7 = st.columns(3)
        kind = c5.radio("Style", ["Line", "Area"], horizontal=True, key="trend_kind")
        window = c6.slider("Smoothing (rolling window)", 1, 12, 1, key="trend_win")
        c8, c9 = st.columns(2)
        forecast = c8.toggle("Forecast (linear trend + 95% band)", False, key="trend_fc")
        horizon = c9.slider("Forecast periods", 1, 24, 6, key="trend_h", disabled=not forecast)
        is_dt = time_col in cols["datetime"]
        if is_dt:
            freq = c7.select_slider("Granularity", list(FREQUENCIES), value="Monthly", key="trend_freq")
            keys = [pd.Grouper(key=time_col, freq=FREQUENCIES[freq])]
        else:
            keys = [time_col]
        if group != "None":
            keys.append(group)
        trend = df.dropna(subset=[time_col]).groupby(keys)[y].agg(agg).reset_index()
        if trend.empty:
            st.info("No data to plot for this selection.")
            return
        if window > 1:
            if group != "None":
                trend[y] = trend.groupby(group)[y].transform(lambda s: s.rolling(window, min_periods=1).mean())
            else:
                trend[y] = trend[y].rolling(window, min_periods=1).mean()
        plot = px.area if kind == "Area" else px.line
        kwargs = {"markers": True} if kind == "Line" else {}
        fig = plot(trend, x=time_col, y=y, color=None if group == "None" else group,
                   color_discrete_sequence=T["colors"], **kwargs)
        fig.update_layout(yaxis_title=f"{agg.title()} of {y}" + (f" ({window}-pt rolling mean)" if window > 1 else ""),
                          hovermode="x unified")
        if forecast:
            fit = trend.dropna(subset=[y])
            if group != "None":
                st.caption("Forecast works on a single series – set 'Split by' to None.")
            elif len(fit) < 4:
                st.caption("Need at least 4 points to forecast.")
            else:
                if is_dt:
                    t0 = fit[time_col].min()
                    t = (fit[time_col] - t0).dt.days.to_numpy(float)
                    future = pd.date_range(fit[time_col].max(), periods=horizon + 1, freq=FREQUENCIES[freq])[1:]
                    tf = np.asarray((future - t0).days, dtype=float)
                else:
                    t = fit[time_col].to_numpy(float)
                    future = np.arange(t.max() + 1, t.max() + horizon + 1)
                    tf = future.astype(float)
                vals = fit[y].to_numpy(float)
                slope, icpt = np.polyfit(t, vals, 1)
                band = 1.96 * (vals - (slope * t + icpt)).std(ddof=2)
                yhat = slope * tf + icpt
                fig.add_trace(go.Scatter(x=future, y=yhat + band, mode="lines", line=dict(width=0),
                                         showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=future, y=yhat - band, mode="lines", line=dict(width=0), fill="tonexty",
                                         fillcolor="rgba(128,128,128,0.28)", name="95% band", hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=future, y=yhat, mode="lines+markers", name="Forecast",
                                         line=dict(color=T["colors"][1], dash="dash", width=3)))
                st.caption(f"Linear trend: {slope * (365.25 if is_dt else 1):+,.3g} per year · "
                           f"±{fmt_num(band)} (95%) · simple extrapolation, not a guarantee.")
        if is_dt:
            fig.update_xaxes(rangeslider_visible=True, rangeselector=dict(
                bgcolor=T["grid"], buttons=[dict(count=6, label="6m", step="month", stepmode="backward"),
                                            dict(count=1, label="1y", step="year", stepmode="backward"),
                                            dict(step="all", label="All")]))
        show(fig)


def chart_heatmap(df, cols) -> None:
    T = theme()
    with st.container(border=True):
        section("Correlation heatmap", "Hide weak relationships with the threshold slider.")
        if len(cols["measures"]) < 2:
            st.info("At least two numeric columns are needed for a correlation heatmap.")
            return
        chosen = st.multiselect("Columns", cols["measures"], default=cols["measures"][:10], key="heat_cols")
        c1, c2, c3 = st.columns(3)
        method = c1.selectbox("Method", ["pearson", "spearman", "kendall"], key="heat_method")
        thr = c2.slider("Hide |r| below", 0.0, 1.0, 0.0, 0.05, key="heat_thr")
        tri = c3.toggle("Lower triangle only", False, key="heat_tri")
        if len(chosen) < 2:
            st.info("Select at least two columns.")
            return
        corr = compute_correlation(df[chosen], method)
        z = corr.to_numpy(dtype=float)
        mask = np.isnan(z) | (np.abs(z) < thr)
        if tri:
            mask |= np.triu(np.ones_like(z, dtype=bool), k=1)
        text = np.where(mask, "", np.vectorize(lambda v: f"{v:.2f}")(np.nan_to_num(z)))
        fig = go.Figure(go.Heatmap(z=np.where(mask, np.nan, z), x=chosen, y=chosen, text=text,
                                   texttemplate="%{text}", colorscale=T["div_scale"], zmin=-1, zmax=1,
                                   xgap=3, ygap=3, hoverongaps=False, colorbar=dict(title="r")))
        fig.update_yaxes(autorange="reversed")
        show(fig, height=max(380, 42 * len(chosen)))


def chart_scatter(df, cols) -> None:
    T = theme()
    with st.container(border=True):
        section("Relationship explorer", "Bubble size, colour, marginals, log axes and a fitted trend line.")
        if len(cols["measures"]) < 2:
            st.info("At least two numeric columns are needed for a scatter plot.")
            return
        c1, c2, c3, c4 = st.columns(4)
        x = c1.selectbox("X axis", cols["measures"], key="sc_x")
        y = c2.selectbox("Y axis", cols["measures"], index=1, key="sc_y")
        color_opts = ["None"] + [c for c in cols["categorical"] if df[c].nunique() <= 12]
        color = c3.selectbox("Color by", color_opts, key="sc_color")
        size = c4.selectbox("Bubble size", ["None"] + cols["measures"], key="sc_size")
        c5, c6, c7, c8 = st.columns(4)
        marginal = c5.selectbox("Marginals", ["none", "histogram", "box", "violin"], key="sc_marg")
        log_x = c6.toggle("Log X", False, key="sc_logx")
        log_y = c7.toggle("Log Y", False, key="sc_logy")
        trend = c8.toggle("Trend line", True, key="sc_trend")

        plot_df = df.dropna(subset=[x, y]).copy()
        if plot_df.empty:
            st.info("No complete (x, y) pairs in the current selection.")
            return
        if len(plot_df) > 20_000:
            st.caption("Showing a random sample of 20,000 points for performance.")
            plot_df = plot_df.sample(20_000, random_state=0)
        if size != "None":
            plot_df["_size"] = scaled_size(plot_df[size])
        mg = None if marginal == "none" else marginal
        fig = px.scatter(plot_df, x=x, y=y, color=None if color == "None" else color,
                         size="_size" if size != "None" else None, size_max=26, opacity=0.75,
                         marginal_x=mg, marginal_y=mg, log_x=log_x, log_y=log_y,
                         color_discrete_sequence=T["colors"], hover_data=[size] if size != "None" else None)
        if trend and len(plot_df) >= 3 and plot_df[x].std() > 0:
            slope, intercept = np.polyfit(plot_df[x], plot_df[y], 1)
            r = np.corrcoef(plot_df[x], plot_df[y])[0, 1]
            xs = np.array([plot_df[x].min(), plot_df[x].max()])
            fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines",
                                     line=dict(color=T["fg"], width=3, dash="dash"),
                                     name=f"Trend (r = {r:.2f}, R² = {r ** 2:.2f})",
                                     xaxis=fig.data[0].xaxis, yaxis=fig.data[0].yaxis))
        show(fig, height=520)


def chart_category_distribution(df, cols) -> None:
    T = theme()
    with st.container(border=True):
        section("Distribution by category", "Compare spreads and outliers across groups.")
        if not cols["categorical"] or not cols["measures"]:
            st.info("This chart needs at least one categorical and one numeric column.")
            return
        c1, c2, c3 = st.columns(3)
        cat = c1.selectbox("Group", cols["categorical"], key="dist_cat")
        m = c2.selectbox("Measure", cols["measures"], key="dist_m")
        kind = c3.radio("Chart", ["Box", "Violin", "Strip"], horizontal=True, key="dist_kind")
        top = df[cat].value_counts().head(12).index
        d = df[df[cat].isin(top)].dropna(subset=[m]).copy()
        d[cat] = d[cat].astype(str)
        if d.empty:
            st.info("No data to plot.")
            return
        common = dict(x=cat, y=m, color=cat, color_discrete_sequence=T["colors"])
        if kind == "Box":
            fig = px.box(d, points="outliers", **common)
        elif kind == "Violin":
            fig = px.violin(d, box=True, points=False, **common)
        else:
            fig = px.strip(d, **common)
        fig.update_layout(showlegend=False)
        show(fig)
        st.caption("Showing the 12 most frequent groups." if df[cat].nunique() > 12 else "")


def render_visualizations(df: pd.DataFrame, cols: dict[str, list[str]]) -> None:
    """Arrange all charts."""
    left, right = st.columns(2)
    with left:
        chart_histogram(df, cols)
    with right:
        chart_bar(df, cols)
    chart_trend(df, cols)
    left, right = st.columns(2)
    with left:
        chart_heatmap(df, cols)
    with right:
        chart_scatter(df, cols)
    chart_category_distribution(df, cols)


def render_explorer(df: pd.DataFrame, cols: dict[str, list[str]]) -> None:
    """Animated bubbles, parallel coordinates and a 3D scatter."""
    T = theme()
    measures = cols["measures"]
    mode = st.radio("Explorer mode", ["🎬 Animated bubbles", "🧭 Parallel coordinates", "🧊 3D scatter"],
                    horizontal=True, key="explorer_mode")
    with st.container(border=True):
        if mode.startswith("🎬"):
            section("Animated bubbles", "Press ▶ to watch the data evolve frame by frame.")
            if len(measures) < 2 or not cols["time"]:
                st.info("Needs two numeric columns and a date / year column.")
                return
            c1, c2, c3, c4 = st.columns(4)
            frame_src = c1.selectbox("Frame (time)", cols["time"], key="anim_frame")
            x = c2.selectbox("X axis", measures, key="anim_x")
            y = c3.selectbox("Y axis", measures, index=1, key="anim_y")
            size = c4.selectbox("Bubble size", ["None"] + measures, key="anim_size")
            c5, c6 = st.columns(2)
            color_opts = ["None"] + [c for c in cols["categorical"] if df[c].nunique() <= 30]
            color = c5.selectbox("Color by", color_opts, key="anim_color")
            speed = c6.slider("Frame duration (ms)", 100, 1500, 500, 50, key="anim_speed")
            d = df.dropna(subset=[x, y, frame_src]).copy()
            if frame_src in cols["datetime"]:
                d["_frame"] = d[frame_src].dt.year
            else:
                d["_frame"] = d[frame_src]
            if d.empty or d["_frame"].nunique() < 2:
                st.info("Need at least two distinct time frames to animate.")
                return
            if d["_frame"].nunique() > 80:
                st.info("Too many distinct frames (>80) to animate smoothly. Filter the time range first.")
                return
            d = d.sort_values("_frame")
            if size != "None":
                d["_size"] = scaled_size(d[size])
            pad_x, pad_y = (d[x].max() - d[x].min()) * 0.05, (d[y].max() - d[y].min()) * 0.05
            fig = px.scatter(d, x=x, y=y, animation_frame="_frame", color=None if color == "None" else color,
                             size="_size" if size != "None" else None, size_max=34, opacity=0.8,
                             range_x=[d[x].min() - pad_x, d[x].max() + pad_x],
                             range_y=[d[y].min() - pad_y, d[y].max() + pad_y],
                             color_discrete_sequence=T["colors"],
                             labels={"_frame": str(frame_src) if frame_src not in cols["datetime"] else f"{frame_src} (year)"})
            if fig.layout.updatemenus:
                fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = speed
            show(fig, height=560)

        elif mode.startswith("🧭"):
            section("Parallel coordinates", "Drag along any axis to brush a range and isolate rows.")
            if len(measures) < 3:
                st.info("Needs at least three numeric columns.")
                return
            chosen = st.multiselect("Axes", measures, default=measures[:6], key="par_axes")
            color = st.selectbox("Colour lines by", measures, key="par_color")
            dims = list(dict.fromkeys(chosen + [color]))
            d = df[dims].dropna()
            if len(chosen) < 2 or d.empty:
                st.info("Select at least two axes with data.")
                return
            if len(d) > 5000:
                d = d.sample(5000, random_state=0)
            show(px.parallel_coordinates(d, dimensions=chosen, color=color,
                                         color_continuous_scale=T["cont"]), height=520)

        else:
            section("3D scatter", "Rotate, zoom and hover to explore three variables at once.")
            if len(measures) < 3:
                st.info("Needs at least three numeric columns.")
                return
            c1, c2, c3, c4 = st.columns(4)
            x = c1.selectbox("X", measures, key="d3_x")
            y = c2.selectbox("Y", measures, index=1, key="d3_y")
            z = c3.selectbox("Z", measures, index=2, key="d3_z")
            color = c4.selectbox("Colour by", ["None"] + cols["categorical"][:5] + measures, key="d3_color")
            d = df.dropna(subset=[x, y, z]).copy()
            if d.empty:
                st.info("No complete rows for these axes.")
                return
            if len(d) > 5000:
                d = d.sample(5000, random_state=0)
            kwargs = {}
            if color != "None":
                kwargs["color"] = color
                if color in measures:
                    kwargs["color_continuous_scale"] = T["cont"]
                else:
                    kwargs["color_discrete_sequence"] = T["colors"]
            else:
                kwargs["color_discrete_sequence"] = T["colors"]
            fig = px.scatter_3d(d, x=x, y=y, z=z, opacity=0.8, **kwargs)
            fig.update_traces(marker=dict(size=4))
            show(fig, height=620)


def render_column_profiler(df: pd.DataFrame, cols: dict[str, list[str]]) -> None:
    """Deep-dive into a single column."""
    T = theme()
    with st.container(border=True):
        section("Column profiler", "Pick any column for a quick deep-dive.")
        col = st.selectbox("Column", list(df.columns), key="prof_col")
        s = df[col]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Type", str(s.dtype))
        c2.metric("Missing", f"{int(s.isna().sum()):,} ({s.isna().mean():.1%})")
        c3.metric("Unique", f"{s.nunique():,}")
        if col in cols["numeric"]:
            c4.metric("Mean", fmt_num(s.mean()))
            left, right = st.columns(2)
            stats = s.describe(percentiles=[.05, .25, .5, .75, .95]).to_frame("value")
            stats.loc["skew"], stats.loc["kurtosis"] = s.skew(), s.kurt()
            left.dataframe(stats.style.format("{:,.3f}"), width="stretch")
            with right:
                if s.notna().any():
                    show(px.histogram(df[[col]].dropna(), x=col, nbins=30, marginal="box",
                                      color_discrete_sequence=T["colors"]), height=330)
        elif col in cols["datetime"]:
            c4.metric("Span", f"{(s.max() - s.min()).days:,} days" if s.notna().any() else "–")
            per = s.dropna().dt.to_period("M").value_counts().sort_index()
            if not per.empty:
                show(px.bar(x=per.index.to_timestamp(), y=per.values, labels={"x": col, "y": "Records"},
                            color_discrete_sequence=T["colors"]), height=300)
        else:
            mode = s.mode(dropna=True)
            c4.metric("Most common", str(mode.iloc[0])[:18] if len(mode) else "–")
            vc = s.value_counts().head(10).rename_axis(col).reset_index(name="Rows")
            vc[col] = vc[col].astype(str)
            if not vc.empty:
                fig = px.bar(vc, x="Rows", y=col, orientation="h", color="Rows", color_continuous_scale=T["cont"])
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
                show(fig, height=330)


def render_pivot(df, cols) -> None:
    cats = cols["categorical"]
    if not cats or not cols["measures"]:
        st.info("Pivot tables need at least one categorical and one numeric column.")
        return
    T = theme()
    c1, c2, c3, c4 = st.columns(4)
    rows = c1.multiselect("Rows", cats, default=cats[:1], key="pv_rows")
    colsel = c2.selectbox("Columns", ["None"] + cats, key="pv_cols")
    val = c3.selectbox("Values", cols["measures"], key="pv_val")
    agg = c4.selectbox("Aggregation", AGGREGATIONS, index=1, key="pv_agg")
    margins = st.toggle("Show totals", False, key="pv_margins")
    if not rows:
        st.info("Choose at least one row field.")
        return
    if colsel in rows:
        st.warning("The column field must differ from the row fields.")
        return
    if colsel == "None":
        tbl = df.groupby(rows)[val].agg(agg).to_frame(f"{agg} of {val}")
    else:
        tbl = pd.pivot_table(df, index=rows, columns=colsel, values=val, aggfunc=agg,
                             margins=margins, margins_name="Total")
    st.dataframe(tbl, width="stretch", height=320)
    st.download_button("⬇️ Download pivot (CSV)", tbl.reset_index().to_csv(index=False).encode("utf-8"),
                       file_name="pivot.csv", mime="text/csv", key="dl_pivot")
    if colsel != "None" and tbl.shape[0] > 1:
        h = tbl.head(40).copy()
        h.index = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in h.index]
        h.columns = [str(c) for c in h.columns]
        show(px.imshow(h, text_auto=".2s", aspect="auto", color_continuous_scale=T["cont"]),
             height=max(320, 34 * len(h)))


def render_compare(df, cols) -> None:
    cats = [c for c in cols["categorical"] if 2 <= df[c].nunique() <= 50]
    if not cats or not cols["measures"]:
        st.info("Segment comparison needs a categorical column (2–50 values) and numeric columns.")
        return
    T = theme()
    c1, c2, c3 = st.columns(3)
    cat = c1.selectbox("Segment column", cats, key="cmp_cat")
    levels = sorted(df[cat].dropna().astype(str).unique())
    a = c2.selectbox("Segment A", levels, key="cmp_a")
    b = c3.selectbox("Segment B", levels, index=min(1, len(levels) - 1), key="cmp_b")
    if a == b:
        st.info("Pick two different segments.")
        return
    key = df[cat].astype(str)
    grp_a, grp_b = df[key == a], df[key == b]
    rows = []
    for m in cols["measures"]:
        xa, xb = grp_a[m].dropna(), grp_b[m].dropna()
        if len(xa) < 2 or len(xb) < 2:
            continue
        ma, mb = xa.mean(), xb.mean()
        se = math.sqrt(xa.var() / len(xa) + xb.var() / len(xb))
        t = (ma - mb) / se if se > 0 else 0.0
        p = math.erfc(abs(t) / math.sqrt(2))           # normal approximation of Welch's t-test
        rows.append({"Measure": m, f"Mean {a}": ma, f"Mean {b}": mb, "Diff (A−B)": ma - mb,
                     "% diff": (ma - mb) / abs(mb) * 100 if mb else np.nan, "t-stat": t,
                     "p (approx)": p, "Significant": "✅" if p < 0.05 else "—"})
    if not rows:
        st.info("Not enough data in these segments (need ≥2 rows each).")
        return
    res = pd.DataFrame(rows)
    fmt = {c: "{:,.3f}" for c in res.columns if res[c].dtype.kind == "f"}
    fmt["p (approx)"] = "{:.4f}"
    st.dataframe(res.style.format(fmt), hide_index=True, width="stretch")
    plot = res.dropna(subset=["% diff"]).copy()
    plot["Higher in"] = np.where(plot["% diff"] > 0, f"{a} higher", f"{b} higher")
    fig = px.bar(plot.sort_values("% diff"), x="% diff", y="Measure", orientation="h", color="Higher in",
                 color_discrete_map={f"{a} higher": T["div"][1], f"{b} higher": T["div"][0]})
    show(fig, height=max(300, 40 * len(plot)))
    st.caption("p-values use a normal approximation of Welch's t-test – a quick screen, not a formal study.")


def render_outliers(df, cols) -> None:
    if not cols["measures"]:
        st.info("No numeric columns to scan.")
        return
    T = theme()
    c1, c2, c3 = st.columns([2, 1, 1])
    sel = c1.multiselect("Columns", cols["measures"], default=cols["measures"][:8], key="ol_cols")
    method = c2.radio("Method", ["IQR", "Z-score"], horizontal=True, key="ol_method")
    if method == "IQR":
        thr = c3.slider("IQR multiplier", 1.0, 4.0, 1.5, 0.1, key="ol_thr_iqr")
    else:
        thr = c3.slider("Z-score threshold", 1.5, 5.0, 3.0, 0.1, key="ol_thr_z")
    if not sel:
        st.info("Select at least one column.")
        return
    flags = flag_outliers(df[sel], method, thr)
    any_row = flags.any(axis=1)
    m1, m2 = st.columns(2)
    m1.metric("Rows with an outlier", f"{int(any_row.sum()):,}", f"{any_row.mean():.1%} of rows", delta_color="off")
    m2.metric("Outlier cells", f"{int(flags.to_numpy().sum()):,}")
    if not any_row.any():
        st.success("No outliers flagged with these settings 🎉")
        return
    counts = flags.sum().rename("Outliers").reset_index().rename(columns={"index": "Column"})
    fig = px.bar(counts, x="Column", y="Outliers", color="Outliers", color_continuous_scale=T["cont"])
    fig.update_layout(coloraxis_showscale=False)
    show(fig, height=300)
    out = df.loc[any_row].copy()
    out.insert(0, "Flagged in", flags.loc[out.index].apply(lambda r: ", ".join(r.index[r]), axis=1))
    st.dataframe(out.head(500), width="stretch", height=300)
    st.download_button("⬇️ Download outlier rows (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="outliers.csv", mime="text/csv", key="dl_outliers")


def render_clusters(df, cols) -> None:
    measures = cols["measures"]
    if len(measures) < 2:
        st.info("Clustering needs at least two numeric columns.")
        return
    T = theme()
    c1, c2 = st.columns([3, 1])
    feats = c1.multiselect("Features", measures, default=measures[:4], key="cl_feats")
    k = c2.slider("Clusters (k)", 2, 8, 3, key="cl_k")
    d = df[feats].dropna() if feats else df[[]]
    if len(feats) < 2 or len(d) < k * 5:
        st.info("Select at least two features and make sure there are enough complete rows.")
        return
    if len(d) > 20_000:
        st.caption("Using a random sample of 20,000 rows for speed.")
        d = d.sample(20_000, random_state=0)
    sd = d.std(ddof=0).replace(0, 1)
    X = ((d - d.mean()) / sd).to_numpy(float)
    inertia, labels, _ = run_kmeans(X, k)
    pcs, expl = pca_2d(X)
    d = d.assign(Cluster=[f"Cluster {i + 1}" for i in labels])
    order = sorted(d["Cluster"].unique())

    left, right = st.columns(2)
    with left:
        plot = pd.DataFrame({"PC1": pcs[:, 0], "PC2": pcs[:, 1], "Cluster": d["Cluster"].values})
        fig = px.scatter(plot, x="PC1", y="PC2", color="Cluster", category_orders={"Cluster": order},
                         color_discrete_sequence=T["colors"], opacity=0.8,
                         labels={"PC1": f"PC1 ({expl[0]:.0%} of variance)", "PC2": f"PC2 ({expl[1]:.0%})"})
        show(fig, height=420)
    with right:
        prof = d.groupby("Cluster")[feats].mean()
        z = (prof - d[feats].mean()) / sd
        show(px.imshow(z, text_auto=".2f", aspect="auto", zmin=-2, zmax=2, color_continuous_scale=T["div_scale"],
                       title="What defines each cluster (z-score vs overall mean)"), height=420)
    summary = prof.copy()
    summary.insert(0, "Share", d["Cluster"].value_counts(normalize=True).reindex(summary.index))
    summary.insert(0, "Rows", d["Cluster"].value_counts().reindex(summary.index))
    st.dataframe(summary.style.format({"Share": "{:.1%}", "Rows": "{:,}", **{f: "{:,.2f}" for f in feats}}),
                 width="stretch")
    if st.toggle("Show elbow chart (helps choose k)", False, key="cl_elbow"):
        ks = list(range(1, 9))
        inert = [run_kmeans(X, kk, n_init=2)[0] for kk in ks]
        show(px.line(x=ks, y=inert, markers=True, labels={"x": "k", "y": "Inertia"},
                     color_discrete_sequence=T["colors"]), height=300)
    st.download_button("⬇️ Download rows with cluster labels (CSV)", d.to_csv(index=False).encode("utf-8"),
                       file_name="clusters.csv", mime="text/csv", key="dl_clusters")


def render_analysis(df: pd.DataFrame, cols: dict[str, list[str]]) -> None:
    """Advanced analysis tools as nested tabs."""
    t1, t2, t3, t4 = st.tabs(["🧮 Pivot table", "⚖️ Compare segments", "🎯 Outlier hunter", "🧬 Clusters"])
    with t1:
        render_pivot(df, cols)
    with t2:
        render_compare(df, cols)
    with t3:
        render_outliers(df, cols)
    with t4:
        render_clusters(df, cols)


def insights_to_text(items: list[tuple[str, str]]) -> str:
    return "\n".join("- " + t.replace("**", "") for _, t in items)


def render_insights(df: pd.DataFrame, cols: dict[str, list[str]]) -> None:
    """Automatically generated findings as colour-coded cards."""
    section("Automated insights", "Blue = finding · green = all good · amber = needs attention.")
    items = generate_insights(df, cols["measures"], cols["categorical"], cols["datetime"], cols["year"])
    left, right = st.columns(2)
    for i, (level, text) in enumerate(items):
        (left if i % 2 == 0 else right).markdown(insight_card(level, text), unsafe_allow_html=True)
    st.caption("Insights are descriptive and recalculated for the current filter selection; "
               "correlation is not causation.")
    st.download_button("⬇️ Download insights (.txt)", insights_to_text(items), file_name="insights.txt",
                       mime="text/plain", key="dl_insights")


@st.cache_data(show_spinner=False)
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a frame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False)
def to_excel_bytes(df: pd.DataFrame, measures: list[str], insights: list[tuple[str, str]]) -> bytes:
    """Workbook with the data, a summary-statistics sheet and the insights."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Data", index=False)
        if measures:
            df[measures].describe().T.to_excel(writer, sheet_name="Summary")
        pd.DataFrame({"Insight": [t.replace("**", "") for _, t in insights]}).to_excel(
            writer, sheet_name="Insights", index=False)
    return buf.getvalue()


def build_html_report(df: pd.DataFrame, cols: dict[str, list[str]], insights, source: str) -> bytes:
    """Self-contained HTML report (Plotly JS loaded from a CDN)."""
    T, m = theme(), cols["measures"]
    figs: list[tuple[str, go.Figure]] = []
    if m:
        figs.append((f"Distribution of {m[0]}", px.histogram(df, x=m[0], nbins=30, marginal="box",
                                                           color_discrete_sequence=T["colors"])))
    cat = next((c for c in cols["categorical"] if 2 <= df[c].nunique() <= 30), None)
    if cat:
        vc = df[cat].value_counts().head(10).rename_axis(cat).reset_index(name="Rows")
        vc[cat] = vc[cat].astype(str)
        fig = px.bar(vc, x="Rows", y=cat, orientation="h", color="Rows", color_continuous_scale=T["cont"])
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        figs.append((f"Top values of {cat}", fig))
    if len(m) >= 2:
        figs.append(("Correlation matrix", px.imshow(df[m[:10]].corr(), text_auto=".2f", zmin=-1, zmax=1,
                                                      color_continuous_scale=T["div_scale"])))
    if cols["time"] and m:
        tc = cols["time"][0]
        grouped = (df.groupby(pd.Grouper(key=tc, freq="MS")) if tc in cols["datetime"] else df.groupby(tc))[m[0]]
        figs.append((f"{m[0]} over {tc}", px.line(grouped.mean().reset_index(), x=tc, y=m[0], markers=True,
                                                  color_discrete_sequence=T["colors"])))
    parts = [f"<html><head><meta charset='utf-8'><title>Data report</title><style>"
             "body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1F2937}"
             "h1{background:linear-gradient(120deg,#0b1020,#1b1464);color:#fff;padding:1rem 1.4rem;border-radius:14px}"
             "li{margin:.35rem 0}table{border-collapse:collapse;font-size:.85rem}"
             "td,th{border:1px solid #d1d5db;padding:.3rem .6rem;text-align:right}th{background:#f3f4f6}"
             f"</style></head><body><h1>📊 Data report</h1><p>Source: <b>{html.escape(source)}</b> · "
             f"{len(df):,} rows × {df.shape[1]} columns (current filters applied)</p><h2>Key findings</h2><ul>"]
    for _, text in insights:
        parts.append("<li>" + re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text)) + "</li>")
    parts.append("</ul>")
    if m:
        parts.append("<h2>Summary statistics</h2>" + df[m].describe().T.round(3).to_html())
    for i, (title, fig) in enumerate(figs):
        style_fig(fig, 460)
        parts.append(f"<h2>{html.escape(title)}</h2>" +
                     fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    parts.append("</body></html>")
    return "".join(parts).encode("utf-8")


def render_export(df: pd.DataFrame, cols: dict[str, list[str]], source: str) -> None:
    """CSV / Excel / HTML-report downloads for the filtered data."""
    section("Export", f"{len(df):,} rows × {df.shape[1]} columns (current filters applied).")
    items = generate_insights(df, cols["measures"], cols["categorical"], cols["datetime"], cols["year"])
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Filtered data (CSV)", to_csv_bytes(df), file_name="filtered_data.csv",
                       mime="text/csv", type="primary", key="dl_csv")
    with c2:
        if st.button("📗 Prepare Excel workbook", key="make_xlsx"):
            if len(df) > 1_000_000:
                st.warning("Too many rows for an Excel sheet – use CSV instead.")
            else:
                st.session_state["xlsx"] = (len(df), to_excel_bytes(df, cols["measures"], items))
        if "xlsx" in st.session_state:
            n, data = st.session_state["xlsx"]
            st.download_button(f"⬇️ Download Excel ({n:,} rows)", data, file_name="analysis.xlsx", key="dl_xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with c3:
        if st.button("📄 Build HTML report", key="make_report"):
            with st.spinner("Rendering charts…"):
                st.session_state["report"] = (len(df), build_html_report(df, cols, items, source))
        if "report" in st.session_state:
            n, data = st.session_state["report"]
            st.download_button(f"⬇️ Download report ({n:,} rows)", data, file_name="report.html",
                               mime="text/html", key="dl_report")
    st.dataframe(df, width="stretch", height=400)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    sidebar_appearance()
    inject_css()

    raw_df, source = sidebar_data_source()
    raw_cols = detect_columns(raw_df)
    full_df, clean_log = sidebar_cleaning(raw_df, raw_cols)
    cols = detect_columns(full_df)
    render_hero(source, full_df, cols)
    if clean_log:
        with st.expander(f"🧹 Cleaning applied ({len(clean_log)} step{'s' if len(clean_log) != 1 else ''})"):
            for line in clean_log:
                st.write("• " + line)

    tag = f"{source}|{raw_df.shape}"                      # celebrate each newly loaded dataset once
    if st.session_state.get("_loaded_tag") != tag:
        st.session_state["_loaded_tag"] = tag
        st.toast(f"Loaded {source}", icon="🎉")

    df = sidebar_filters(full_df, cols)
    if df.empty:
        st.warning("No rows match the current filters. Please widen or reset them in the sidebar.")
        st.stop()

    render_kpis(df, len(full_df), cols["measures"])

    tab_overview, tab_viz, tab_explore, tab_analysis, tab_insights, tab_export = st.tabs(
        ["📋 Overview", "📈 Visualizations", "🚀 Explorer", "🔬 Analysis", "💡 Insights", "⬇️ Export"])
    with tab_overview:
        render_overview(df, full_df, cols)
    with tab_viz:
        render_visualizations(df, cols)
    with tab_explore:
        render_explorer(df, cols)
    with tab_analysis:
        render_analysis(df, cols)
    with tab_insights:
        render_insights(df, cols)
    with tab_export:
        render_export(df, cols, source)


if __name__ == "__main__":
    main()
