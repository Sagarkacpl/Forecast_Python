# Shivam_Test2.py
# Streamlit app for hotel room revenue forecasting with Prophet
# Updates:
# - Your prior heading changes and removals
# - Prophet Graphs (room-wise, metric-wise)
# - Fix: compute_holdout_detail present
# - Removed Monthly ADR calibration strength slider (calibration fixed to 1.0)
# - NEW: Component Charts (Trend / Holidays / Weekly / Yearly) under Prophet Graphs

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from io import BytesIO
from prophet import Prophet
import matplotlib.pyplot as plt

# -----------------------
# Config / Inventory map
# -----------------------
ROOM_CAPACITY = {
    "1 King Bed": 83,
    "2 Twin Beds": 16,
    "1 King Skyline View": 28,
    "2 Twin Skyline View": 7,
    "1 King Lagoon View": 34,
    "2 Twin Lagoon View": 8,
    "1 King Lagoon Beach": 11,
    "2 Twin Lagoon Beach": 2,
    "Park Suite": 12,
    "Park Terrace Suite": 10,
    "Park Executive Suite": 8,
    "Lagoon Beach Suite": 2,
    "Presidential Suite": 1,
    "Royal Suite": 1,
}
FORECAST_YEAR = 2026

# Miami FIFA-2026 matches (±1 day window)
MIAMI_MATCH_DATES = pd.to_datetime([
    "2026-06-15",
    "2026-06-21",
    "2026-06-24",
    "2026-06-27",
    "2026-07-03",
    "2026-07-11",
    "2026-07-18",
])
FIFA_WINDOW_DAYS = 1

# Accuracy styling threshold (85%)
ACCURACY_GREEN_THRESHOLD = 85.0

# -----------------------
# Helpers: cleaning & utils
# -----------------------
def normalize_occ(x):
    if pd.isna(x): return np.nan
    try:
        v = float(x)
    except:
        return np.nan
    if v > 1.5:
        v = v / 100.0
    return float(np.clip(v, 0.0, 1.0))

def clean_currency(series: pd.Series) -> pd.Series:
    s = (series.astype(str)
         .str.replace(r"[^\d\.\-]", "", regex=True)
         .replace("", np.nan))
    return pd.to_numeric(s, errors="coerce")

def make_future(year=FORECAST_YEAR) -> pd.DataFrame:
    return pd.DataFrame({"ds": pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")})

def mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = (y_true != 0) & np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]; y_pred = y_pred[mask]
    if len(y_true) == 0: return np.nan
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0

def winsorize_adr(df_room, p_low=0.01, p_high=0.99):
    a = df_room["adr"].dropna().values
    if len(a) < 20:
        return df_room
    lo, hi = np.quantile(a, [p_low, p_high])
    df_room["adr"] = df_room["adr"].clip(lower=lo, upper=hi)
    return df_room

def calibrate_monthly_adr(forecast_daily_room, hist_room, ref_years=(2023, 2024), blend=1.0):
    h = hist_room.copy()
    h["y"] = h["adr"]
    h["m"] = h["ds"].dt.month
    if not set(ref_years).issubset(set(h["ds"].dt.year.unique())):
        ref_mask = h["y"].notna()
    else:
        ref_mask = h["ds"].dt.year.isin(ref_years) & h["y"].notna()
    hist_m = h.loc[ref_mask].groupby("m")["y"].mean()

    f = forecast_daily_room.copy()
    f["m"] = f["ds"].dt.month
    fc_m = f.groupby("m")["adr_pred"].mean()
    scale = (hist_m / fc_m).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    f["adr_pred"] = f.apply(lambda r: r["adr_pred"] * (1.0 + (scale.get(r["m"], 1.0) - 1.0) * blend), axis=1)
    return f

# -----------------------
# Load history
# -----------------------
def read_historic_file(upload):
    if upload is None: return None
    try:
        df = pd.read_excel(upload, sheet_name="Historic Data")
    except Exception:
        df = pd.read_excel(upload)
    df.columns = [str(c).strip() for c in df.columns]

    if "Date" in df.columns:
        df["ds"] = pd.to_datetime(df["Date"])
    elif "Month" in df.columns:
        df["ds"] = pd.to_datetime(df["Month"])
    else:
        raise ValueError("Expected a 'Date' or 'Month' column.")

    occ_col = "OCC" if "OCC" in df.columns else ("Occ" if "Occ" in df.columns else None)
    adr_col = "Average Daily Rate" if "Average Daily Rate" in df.columns else ("ADR" if "ADR" in df.columns else None)
    if occ_col is None or adr_col is None:
        raise ValueError("Required: 'OCC' and 'Average Daily Rate' (or 'ADR').")

    df["occ"] = df[occ_col].apply(normalize_occ)
    df["adr"] = clean_currency(df[adr_col])
    df["Room Type"] = df["Room Type"].astype(str).str.strip()
    df = df.dropna(subset=["ds", "occ", "adr", "Room Type"]).sort_values(["Room Type", "ds"])
    df["ds"] = pd.to_datetime(df["ds"])
    return df[["Room Type", "ds", "occ", "adr"]]

# -----------------------
# Prophet models
# -----------------------
def train_prophet_occ(df_room):
    d = df_room[["ds", "occ"]].dropna().copy()
    d["cap"] = 1.0; d["floor"] = 0.0
    d = d.rename(columns={"occ": "y"})
    m = Prophet(
        growth="logistic",
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        seasonality_mode="multiplicative"
    )
    m.add_country_holidays(country_name="US")
    m.fit(d[["ds", "y", "cap", "floor"]])
    return m

def train_prophet_adr(df_room):
    d = df_room[["ds", "adr"]].dropna().copy()
    d["adr"] = d["adr"].replace(0, np.nan)
    d = d.dropna()
    d["y"] = np.log(d["adr"])
    m = Prophet(
        growth="linear",
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        seasonality_mode="multiplicative"
    )
    m.add_country_holidays(country_name="US")
    m.fit(d[["ds", "y"]])
    return m

def evaluate_holdout(df_room, model_occ, model_adr):
    end_train = pd.Timestamp("2024-12-31")
    end_holdout = pd.Timestamp("2025-06-30")
    fut = pd.DataFrame({"ds": pd.date_range(end_train + pd.Timedelta(days=1), end_holdout, freq="D")})
    occ_future = fut.copy(); occ_future["cap"]=1.0; occ_future["floor"]=0.0
    occ_fc = model_occ.predict(occ_future)
    occ_pred = occ_fc[["ds","yhat"]].rename(columns={"yhat":"occ_pred"})
    adr_fc = model_adr.predict(fut)
    adr_pred_df = pd.DataFrame({"ds": fut["ds"], "adr_pred": np.exp(adr_fc["yhat"].values)})
    actual = df_room[(df_room["ds"]>=fut["ds"].min())&(df_room["ds"]<=fut["ds"].max())][["ds","occ","adr"]]
    merged = actual.merge(occ_pred, on="ds", how="left").merge(adr_pred_df, on="ds", how="left")
    return mape(merged["occ"], merged["occ_pred"]), mape(merged["adr"], merged["adr_pred"])

def forecast_room(room, df_room, calib_blend=1.0):
    df_room = winsorize_adr(df_room)
    m_occ = train_prophet_occ(df_room)
    m_adr = train_prophet_adr(df_room)
    try:
        occ_mape, adr_mape = evaluate_holdout(df_room, m_occ, m_adr)
    except Exception:
        occ_mape, adr_mape = (np.nan, np.nan)
    fut = make_future(FORECAST_YEAR)
    f_occ = m_occ.predict(fut.assign(cap=1.0, floor=0.0))
    f_adr = m_adr.predict(fut)
    f_daily = pd.DataFrame({
        "ds": pd.to_datetime(fut["ds"]),
        "occ_pred": f_occ["yhat"].clip(0,1),
        "adr_pred": np.exp(f_adr["yhat"]),
    })
    f_daily["room_type"] = room
    f_daily["cap"] = ROOM_CAPACITY.get(room, 0)
    f_daily = calibrate_monthly_adr(f_daily, df_room, ref_years=(2023, 2024), blend=calib_blend)
    return f_daily, occ_mape, adr_mape, m_occ, m_adr

# -----------------------
# Qatar 2022 ADR uplift parser
# -----------------------
def parse_qatar_combined_avg(upload, start_date="2022-11-20"):
    if upload is None:
        return None

    df = pd.read_excel(upload, header=0)
    def pick_cols(_df):
        cols = [str(c).strip().lower() for c in _df.columns]
        def find_col(name_like):
            for i, c in enumerate(cols):
                if c == name_like: return _df.columns[i]
            for i, c in enumerate(cols):
                if name_like in c: return _df.columns[i]
            return None

        date_col = find_col("date")
        my_col = find_col("% chg adr my prop")
        cs_col = find_col("% chg adr comp set")

        if date_col is None or my_col is None or cs_col is None:
            if len(_df.columns) >= 17:
                date_col = _df.columns[0]
                my_col   = _df.columns[15]
                cs_col   = _df.columns[16]
            else:
                raise KeyError("Could not locate Date / % Chg ADR My Prop / % Chg ADR Comp Set (need columns A, P, Q).")
        return date_col, my_col, cs_col

    date_col, my_col, cs_col = pick_cols(df)
    df = df[[date_col, my_col, cs_col]].copy()
    df.columns = ["Date", "My", "Comp"]

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    df = df[df["Date"] >= pd.Timestamp(start_date)]

    def to_num(s):
        return pd.to_numeric(
            s.astype(str).str.replace("%","", regex=False).str.replace(",","", regex=False),
            errors="coerce"
        )

    my = to_num(df["My"])
    cs = to_num(df["Comp"])
    combined = pd.concat([my, cs], ignore_index=True).dropna()

    if combined.empty:
        raise ValueError("No valid % change values found in columns P/Q after 20-Nov-2022.")

    med_abs = np.nanmedian(np.abs(combined))
    ratios_mode = med_abs > 1.5

    if ratios_mode:
        avg_raw = float(np.nanmean(combined))
        avg_pct = avg_raw * 100.0
        factor  = 1.0 + avg_raw
    else:
        avg_raw = float(np.nanmean(combined))
        avg_pct = avg_raw
        factor  = 1.0 + (avg_raw / 100.0)

    return avg_pct, factor

# -----------------------
# FIFA impact application
# -----------------------
def make_fifa_mask(dates: pd.Series, match_dates: pd.Series, window_days: int = 1):
    dates = pd.to_datetime(dates)
    mask = pd.Series(False, index=dates.index)
    for md in match_dates:
        md = pd.Timestamp(md)
        lo = md - pd.Timedelta(days=window_days)
        hi = md + pd.Timedelta(days=window_days)
        mask |= (dates >= lo) & (dates <= hi)
    return mask

def apply_fifa_impact(daily_df, adr_factor: float, match_dates=MIAMI_MATCH_DATES, window_days=FIFA_WINDOW_DAYS):
    out = daily_df.copy()
    out["ds"] = pd.to_datetime(out["ds"])
    mask = make_fifa_mask(out["ds"], match_dates, window_days)
    out.loc[mask, "occ_pred"] = 1.0
    out.loc[mask, "adr_pred"] = out.loc[mask, "adr_pred"] * adr_factor
    return out, mask

# -----------------------
# Aggregations & formatting
# -----------------------
def aggregate_monthly(forecast_daily):
    forecast_daily["ds"] = pd.to_datetime(forecast_daily["ds"])
    forecast_daily["Year"] = forecast_daily["ds"].dt.year
    forecast_daily["MonthNum"] = forecast_daily["ds"].dt.month
    rows=[]
    for (room,y,m), sub in forecast_daily.groupby(["room_type","Year","MonthNum"]):
        cap = int(sub["cap"].iloc[0]); days=sub.shape[0]
        room_days = cap * days
        occ_nights = float(np.sum(cap * sub["occ_pred"]))
        revenue = float(np.sum(cap * sub["occ_pred"] * sub["adr_pred"]))
        occ_pct = occ_nights/room_days if room_days>0 else np.nan
        eff_adr = revenue/occ_nights if occ_nights>0 else np.nan
        rows.append({
            "Room type": room, "Total Room Number": cap, "Year": y, "MonthNum": m,
            "Occupancy %": round(occ_pct*100.0,2),
            "Effective ADR": None if np.isnan(eff_adr) else round(eff_adr,2),
            "Revenue": round(revenue,2),
        })
    return pd.DataFrame(rows)

def aggregate_monthly_hotel_level(forecast_daily):
    forecast_daily["ds"] = pd.to_datetime(forecast_daily["ds"])
    forecast_daily["Year"] = forecast_daily["ds"].dt.year
    forecast_daily["MonthNum"] = forecast_daily["ds"].dt.month
    rows=[]
    for (y,m), sub in forecast_daily.groupby(["Year","MonthNum"]):
        room_days = int(np.sum(sub["cap"])) * sub["ds"].nunique()
        occ_nights = float(np.sum(sub["cap"] * sub["occ_pred"]))
        revenue = float(np.sum(sub["cap"] * sub["occ_pred"] * sub["adr_pred"]))
        occ_pct = occ_nights/room_days if room_days>0 else np.nan
        eff_adr = revenue/occ_nights if occ_nights>0 else np.nan
        rows.append({"Year":y,"MonthNum":m,
                     "Hotel OCC %": round(occ_pct*100.0,2),
                     "Hotel ADR": None if np.isnan(eff_adr) else round(eff_adr,2)})
    return pd.DataFrame(rows)

def build_monthly_output(monthly_2026):
    month_labels = [datetime(FORECAST_YEAR,m,1).strftime("%b 26") for m in range(1,13)]
    monthly_2026 = monthly_2026.sort_values(["Room type","MonthNum"])
    occ_p = monthly_2026.pivot(index=["Room type","Total Room Number"], columns="MonthNum", values="Occupancy %")
    adr_p = monthly_2026.pivot(index=["Room type","Total Room Number"], columns="MonthNum", values="Effective ADR")
    rev_p = monthly_2026.pivot(index=["Room type","Total Room Number"], columns="MonthNum", values="Revenue")
    final = pd.DataFrame(index=occ_p.index).reset_index()
    final.columns = ["Room type","Total Room Number"]
    for m in range(1,13):
        lbl = month_labels[m-1]
        final[f"Occ% {lbl}"] = occ_p[m].values
        final[f"ADR {lbl}"] = adr_p[m].values
        final[f"Revenue {lbl}"] = rev_p[m].values
    total = {"Room type":"TOTAL","Total Room Number": sum(ROOM_CAPACITY.values())}
    for m in range(1,13):
        lbl = month_labels[m-1]
        total[f"Revenue {lbl}"] = pd.to_numeric(final[f"Revenue {lbl}"], errors="coerce").sum(skipna=True)
    final = pd.concat([final, pd.DataFrame([total])], ignore_index=True)
    return final

def write_excel(monthly_wide, daily_2026_uplift, monthly_all_uplift, metrics_df,
                fifa_info_df=None, fifa_impacted_table=None, fifa_monthly_delta=None):
    out = BytesIO()
    with pd.ExcelWriter(out, engine="xlsxwriter") as writer:
        monthly_wide.to_excel(writer, sheet_name="Monthly Forecast 2026", index=False)
        daily_2026_uplift.to_excel(writer, sheet_name="Daily Forecast 2026 (uplift)", index=False)
        monthly_all_uplift.to_excel(writer, sheet_name="Monthly (all years, uplift)", index=False)
        metrics_df.to_excel(writer, sheet_name="Accuracy 2025H1", index=False)
        if fifa_info_df is not None:
            fifa_info_df.to_excel(writer, sheet_name="FIFA Impact Params", index=False)
        if fifa_impacted_table is not None:
            fifa_impacted_table.to_excel(writer, sheet_name="FIFA Impacted Days", index=False)
        if fifa_monthly_delta is not None:
            fifa_monthly_delta.to_excel(writer, sheet_name="FIFA Monthly Impact", index=False)
    return out.getvalue()

# -----------------------
# Holdout detail
# -----------------------
def compute_holdout_detail(df_room, m_occ, m_adr, start="2025-01-01", end="2025-06-30"):
    start = pd.Timestamp(start); end = pd.Timestamp(end)
    fut = pd.DataFrame({"ds": pd.date_range(start, end, freq="D")})
    occ_future = fut.copy()
    occ_future["cap"] = 1.0
    occ_future["floor"] = 0.0
    occ_fc = m_occ.predict(occ_future)
    adr_fc = m_adr.predict(fut)
    occ_pred = occ_fc[["ds","yhat"]].rename(columns={"yhat":"occ_pred"})
    adr_pred = pd.DataFrame({"ds": fut["ds"], "adr_pred": np.exp(adr_fc["yhat"].values)})
    actual = df_room[(df_room["ds"]>=start)&(df_room["ds"]<=end)][["ds","occ","adr"]]
    merged = (fut.merge(actual, on="ds", how="left")
                 .merge(occ_pred, on="ds", how="left")
                 .merge(adr_pred, on="ds", how="left"))
    return merged

# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="Hotel Room Revenue Forecast", layout="wide")
st.title("🏨 Hotel Room Revenue Forecast")

upl = st.file_uploader("Upload your historic Excel (e.g., Historic Data of Company.xlsx or Daily Company Historic_Data.xlsx)", type=["xlsx"])
upl_qatar = st.file_uploader("Upload Qatar 2022 Data.xlsx (Date + % Chg ADR My Prop + % Chg ADR Comp Set)", type=["xlsx"])

# --------- Parse Qatar uplift ----------
fifa_avg_pct = None
fifa_factor = None
if upl_qatar:
    try:
        fifa_avg_pct, fifa_factor = parse_qatar_combined_avg(upl_qatar, start_date="2022-11-20")
    except Exception as e:
        st.warning(f"Could not parse Qatar 2022 file: {e}")

if upl:
    try:
        hist = read_historic_file(upl)
    except Exception as e:
        st.error(f"Could not read history file: {e}")
        st.stop()

    # Renamed as requested
    st.subheader("Preview of History Data")
    st.dataframe(hist.head(20), use_container_width=True)

    # --- Train models per room type ---
    st.subheader("Training models per Room Type")
    progress = st.progress(0)
    status = st.empty()

    rooms = [r for r in hist["Room Type"].unique() if r in ROOM_CAPACITY]
    skipped = [r for r in hist["Room Type"].unique() if r not in ROOM_CAPACITY]

    daily_forecasts = []
    metrics = []
    model_cache = {}
    holdout_details = {}
    total_rooms = max(len(rooms),1)

    calib_blend_fixed = 1.0  # slider removed; fixed to 1.0

    for i, room in enumerate(rooms, start=1):
        df_room = hist[hist["Room Type"]==room][["ds","occ","adr"]].dropna()
        if df_room.empty:
            metrics.append({"Room type": room, "OCC MAPE 2025H1": np.nan, "ADR MAPE 2025H1": np.nan})
            progress.progress(i/total_rooms); status.write(f"Skipped: {room}")
            continue
        f_daily, occ_mape, adr_mape, m_occ, m_adr = forecast_room(room, df_room, calib_blend=calib_blend_fixed)
        daily_forecasts.append(f_daily)
        metrics.append({"Room type": room, "OCC MAPE 2025H1": occ_mape, "ADR MAPE 2025H1": adr_mape})
        model_cache[room] = (m_occ, m_adr, df_room)
        holdout_details[room] = compute_holdout_detail(df_room, m_occ, m_adr, start="2025-01-01", end="2025-06-30")
        progress.progress(i/total_rooms); status.write(f"Training: {room} ({i}/{len(rooms)})")

    status.write("✅ Training complete")

    if skipped:
        st.info(f"Skipped (no capacity mapping): {', '.join(skipped)}")

    if len(daily_forecasts)==0:
        st.error("No room types could be modeled. Please check your data.")
        st.stop()

    # Baseline (no FIFA)
    baseline_daily = pd.concat(daily_forecasts, ignore_index=True)
    baseline_daily["ds"] = pd.to_datetime(baseline_daily["ds"])

    # --------- Metrics (Accuracy @ 85%) ---------
    metrics_df = pd.DataFrame(metrics)
    metrics_df["OCC Accuracy %"] = 100.0 - metrics_df["OCC MAPE 2025H1"]
    metrics_df["ADR Accuracy %"] = 100.0 - metrics_df["ADR MAPE 2025H1"]
    metrics_df = metrics_df[["Room type","OCC Accuracy %","OCC MAPE 2025H1","ADR Accuracy %","ADR MAPE 2025H1"]]

    # ---------- Apply FIFA uplift if factor available ----------
    fifa_info_df = None
    fifa_impacted_table = None
    monthly_delta_df = None

    uplift_daily = baseline_daily.copy()
    if fifa_factor is not None:
        fifa_info_df = pd.DataFrame([{
            "Average % Change (Qatar ’22+ since 20-Nov-2022)": f"{fifa_avg_pct:.2f}%",
            "ADR Factor Used": f"×{fifa_factor:.3f}",
            "Match window": "Match day ±1 day",
            "Miami matches": ", ".join([d.strftime("%Y-%m-%d") for d in MIAMI_MATCH_DATES]),
        }])

        uplift_daily, _ = apply_fifa_impact(
            uplift_daily, adr_factor=fifa_factor,
            match_dates=MIAMI_MATCH_DATES, window_days=FIFA_WINDOW_DAYS
        )

        st.subheader("🏆 FIFA Impact on ADR")
        c1, c2 = st.columns(2)
        c1.metric("Average % Change (Qatar ’22+)", f"{fifa_avg_pct:.2f}%")
        c2.metric("ADR Factor Used", f"×{fifa_factor:.3f}")
        st.write("Miami match dates:", ", ".join([d.strftime("%d %b %Y") for d in MIAMI_MATCH_DATES]))

        # ----------------- ADDED SECTION: FIFA-Impacted Dates — Detail -----------------
        # Build a table for match day ±1 in Miami with OCC forced to 100% and ADR uplifted.
        impacted_mask = make_fifa_mask(uplift_daily["ds"], MIAMI_MATCH_DATES, FIFA_WINDOW_DAYS)
        fifa_days = uplift_daily.loc[impacted_mask].copy()

        if not fifa_days.empty:
            # Ensure the intended effect is applied explicitly (without changing any other code paths)
            fifa_days["occ_pred"] = 1.0  # 100% occupancy
            fifa_days["adr_pred"] = fifa_days["adr_pred"]  # already uplifted by apply_fifa_impact

            fifa_days["Date"] = fifa_days["ds"].dt.strftime("%Y-%m-%d")
            fifa_days["OCC"] = (fifa_days["occ_pred"] * 100).map(lambda v: f"{v:.2f}%")
            fifa_days["ADR"] = fifa_days["adr_pred"].map(lambda v: f"${v:,.2f}")
            fifa_days["Revenue"] = (fifa_days["cap"] * fifa_days["occ_pred"] * fifa_days["adr_pred"])\
                .map(lambda v: f"${v:,.2f}")

            fifa_impacted_table = (fifa_days
                                   .rename(columns={"room_type": "Room Type"})
                                   [["Date", "Room Type", "OCC", "ADR", "Revenue"]]
                                   .sort_values(["Date", "Room Type"])
                                   .reset_index(drop=True))

            st.subheader("📑 FIFA-Impacted Dates — Detail")
            st.dataframe(fifa_impacted_table, use_container_width=True)
        # --------------------------- END ADDED SECTION ---------------------------

        # Hotel-level monthly delta (color rules applied)
        base_hotel = aggregate_monthly_hotel_level(baseline_daily)
        uplift_hotel = aggregate_monthly_hotel_level(uplift_daily)
        base_26 = base_hotel[base_hotel["Year"]==FORECAST_YEAR].set_index("MonthNum")
        up_26 = uplift_hotel[uplift_hotel["Year"]==FORECAST_YEAR].set_index("MonthNum")
        monthly_delta_df = pd.DataFrame({
            "MonthNum": list(range(1,13)),
            "Month": [datetime(FORECAST_YEAR,m,1).strftime("%b") for m in range(1,13)],
            "%Δ OCC": ((up_26["Hotel OCC %"] - base_26["Hotel OCC %"]) / base_26["Hotel OCC %"] * 100.0).round(2),
            "%Δ ADR": ((up_26["Hotel ADR"] - base_26["Hotel ADR"]) / base_26["Hotel ADR"] * 100.0).round(2),
        })
        monthly_delta_df = monthly_delta_df[~((monthly_delta_df["%Δ OCC"]==0.00) & (monthly_delta_df["%Δ ADR"]==0.00))]
        st.subheader("📊 Monthly FIFA Impact vs Baseline (Hotel-level)")

        def _color_pos_green(v):
            try:
                return "color: green;" if float(v) > 0 else "color: red;"
            except:
                return ""

        st.dataframe(
            monthly_delta_df[["Month","%Δ OCC","%Δ ADR"]]
                .style.format({"%Δ OCC":"{:.2f}%","%Δ ADR":"{:.2f}%"})
                .applymap(_color_pos_green, subset=["%Δ OCC","%Δ ADR"]),
            use_container_width=True
        )
    else:
        st.warning("Qatar-2022 file not parsed — FIFA uplift not applied (baseline only).")
        uplift_daily = baseline_daily

    # Aggregate to monthly and show wide table (uplifted)
    monthly_all_uplift = aggregate_monthly(uplift_daily)
    monthly_2026_uplift = monthly_all_uplift[monthly_all_uplift["Year"]==FORECAST_YEAR].copy()
    monthly_wide = build_monthly_output(monthly_2026_uplift)

    st.subheader("📅 Monthly Forecast (Jan–Dec 2026) — With FIFA Impact")
    st.caption("Revenue shown with U.S. formatting; a TOTAL row sums revenue across room types.")
    df_disp = monthly_wide.copy()
    for col in df_disp.columns:
        if isinstance(col,str) and col.startswith("Revenue "):
            df_disp[col] = df_disp[col].apply(lambda v: f"${float(v):,.2f}" if pd.notna(v) else v)
    st.dataframe(df_disp, use_container_width=True)

    # Accuracy table (threshold 85%)
    st.subheader("🔍 2025 H1 Accuracy")
    st.caption(f"Accuracy % = 100 − MAPE. ≥{ACCURACY_GREEN_THRESHOLD:.0f}% shown in green; below in red.")
    accuracy_styler = (
        metrics_df.style
        .format({"OCC Accuracy %":"{:.2f}%", "OCC MAPE 2025H1":"{:.2f}%",
                 "ADR Accuracy %":"{:.2f}%", "ADR MAPE 2025H1":"{:.2f}%"})
        .applymap(
            lambda v: "color: green;" if pd.notna(v) and float(v)>=ACCURACY_GREEN_THRESHOLD else "color: red;",
            subset=["OCC Accuracy %","ADR Accuracy %"]
        )
    )
    st.dataframe(accuracy_styler, use_container_width=True)

    # -----------------------
    # Jan–Jun 2025: Forecast vs Actual (per room)
    # -----------------------
    st.subheader("📒 Jan–Jun 2025 — Forecast vs Actual")
    room_holdout_sel = st.selectbox("Select Room (Holdout table)", rooms, index=0, key="room_holdout_sel")
    hd = holdout_details.get(room_holdout_sel)
    if hd is not None and len(hd):
        hd_disp = (hd.assign(
                    **{
                        "OCC Actual %": (hd["occ"]*100).round(2),
                        "OCC Pred %": (hd["occ_pred"]*100).round(2),
                        "ADR Actual $": hd["adr"].map(lambda v: f"${v:,.2f}" if pd.notna(v) else ""),
                        "ADR Pred $": hd["adr_pred"].map(lambda v: f"${v:,.2f}" if pd.notna(v) else "")
                    })
                   [["ds","OCC Actual %","OCC Pred %","ADR Actual $","ADR Pred $"]]
                   .rename(columns={"ds":"Date"}))
        st.dataframe(hd_disp.assign(Date=hd_disp["Date"].dt.strftime("%Y-%m-%d")), use_container_width=True)
    else:
        st.info("No holdout detail available for this room.")

    # =========================
    # 📈 Prophet Graphs (room-wise, metric-wise)
    # =========================
    st.subheader("📈 Prophet Graphs")
    cpg1, cpg2 = st.columns(2)
    room_pg = cpg1.selectbox("Room Type", rooms, index=0, key="pg_room")
    metric_pg = cpg2.selectbox("Metric", ["Occupancy", "ADR"], index=0, key="pg_metric")

    # Helper: component plots (Occupancy on original scale, ADR seasonal comps as %)
    def plot_occ_components(model_occ, df_hist):
        # Full timeline
        start_dt = pd.to_datetime(df_hist["ds"].min())
        end_dt = pd.Timestamp(f"{FORECAST_YEAR}-12-31")
        fut = pd.DataFrame({"ds": pd.date_range(start_dt, end_dt, freq="D")})
        fut2 = fut.copy(); fut2["cap"] = 1.0; fut2["floor"] = 0.0
        fc = model_occ.predict(fut2)

        # TREND
        fig1, ax1 = plt.subplots(figsize=(11,3.5))
        ax1.plot(fc["ds"], fc["trend"], linewidth=2)
        ax1.axhline(1.0, linestyle="--", linewidth=1)
        ax1.axhline(0.0, linestyle="--", linewidth=1)
        ax1.set_ylabel("trend")
        st.pyplot(fig1, use_container_width=True)

        # HOLIDAYS (% around 0)
        fig2, ax2 = plt.subplots(figsize=(11,3.5))
        ax2.plot(fc["ds"], fc["holidays"]*100.0, linewidth=1.8)
        ax2.set_ylabel("holidays")
        ax2.set_ylim(fc["holidays"].min()*120, fc["holidays"].max()*120)
        ax2.yaxis.set_major_formatter(lambda x, pos: f"{x:.0f}%")
        st.pyplot(fig2, use_container_width=True)

        # WEEKLY pattern by day of week
        week_days = pd.date_range("2024-01-01", periods=7, freq="D")
        pred_w = model_occ.predict(pd.DataFrame({"ds": week_days, "cap":[1]*7, "floor":[0]*7}))
        fig3, ax3 = plt.subplots(figsize=(11,3.5))
        ax3.plot(week_days.day_name(), pred_w["weekly"]*100.0, linewidth=2)
        ax3.set_xlabel("Day of week")
        ax3.set_ylabel("weekly")
        ax3.yaxis.set_major_formatter(lambda x, pos: f"{x:.0f}%")
        st.pyplot(fig3, use_container_width=True)

        # YEARLY pattern across one year
        year_days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
        pred_y = model_occ.predict(pd.DataFrame({"ds": year_days, "cap":[1]*len(year_days), "floor":[0]*len(year_days)}))
        fig4, ax4 = plt.subplots(figsize=(11,3.5))
        ax4.plot(year_days, pred_y["yearly"]*100.0, linewidth=2)
        ax4.set_xlabel("Day of year")
        ax4.set_ylabel("yearly")
        ax4.yaxis.set_major_formatter(lambda x, pos: f"{x:.0f}%")
        st.pyplot(fig4, use_container_width=True)

    def plot_adr_components(model_adr, df_hist):
        # Full timeline
        start_dt = pd.to_datetime(df_hist["ds"].min())
        end_dt = pd.Timestamp(f"{FORECAST_YEAR}-12-31")
        fut = pd.DataFrame({"ds": pd.date_range(start_dt, end_dt, freq="D")})
        fc = model_adr.predict(fut)

        # TREND in $
        fig1, ax1 = plt.subplots(figsize=(11,3.5))
        ax1.plot(fc["ds"], np.exp(fc["trend"]), linewidth=2)
        ax1.set_ylabel("trend ($)")
        st.pyplot(fig1, use_container_width=True)

        # HOLIDAYS / WEEKLY / YEARLY as % impact = (exp(component) - 1)*100
        def comp_pct(series): return (np.exp(series) - 1.0) * 100.0

        fig2, ax2 = plt.subplots(figsize=(11,3.5))
        ax2.plot(fc["ds"], comp_pct(fc["holidays"]), linewidth=1.8)
        ax2.set_ylabel("holidays")
        ax2.yaxis.set_major_formatter(lambda x, pos: f"{x:.0f}%")
        st.pyplot(fig2, use_container_width=True)

        week_days = pd.date_range("2024-01-01", periods=7, freq="D")
        pred_w = model_adr.predict(pd.DataFrame({"ds": week_days}))
        fig3, ax3 = plt.subplots(figsize=(11,3.5))
        ax3.plot(week_days.day_name(), comp_pct(pred_w["weekly"]), linewidth=2)
        ax3.set_xlabel("Day of week")
        ax3.set_ylabel("weekly")
        ax3.yaxis.set_major_formatter(lambda x, pos: f"{x:.0f}%")
        st.pyplot(fig3, use_container_width=True)

        year_days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
        pred_y = model_adr.predict(pd.DataFrame({"ds": year_days}))
        fig4, ax4 = plt.subplots(figsize=(11,3.5))
        ax4.plot(year_days, comp_pct(pred_y["yearly"]), linewidth=2)
        ax4.set_xlabel("Day of year")
        ax4.set_ylabel("yearly")
        ax4.yaxis.set_major_formatter(lambda x, pos: f"{x:.0f}%")
        st.pyplot(fig4, use_container_width=True)

    if room_pg in model_cache:
        m_occ, m_adr, df_room_hist = model_cache[room_pg]
        # MAIN forecast chart
        start_dt = pd.to_datetime(df_room_hist["ds"].min())
        end_dt = pd.Timestamp(f"{FORECAST_YEAR}-12-31")
        fut = pd.DataFrame({"ds": pd.date_range(start_dt, end_dt, freq="D")})

        if metric_pg == "Occupancy":
            fut_occ = fut.copy()
            fut_occ["cap"] = 1.0
            fut_occ["floor"] = 0.0
            fc = m_occ.predict(fut_occ)
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(fc["ds"], fc["yhat"], linewidth=2)
            ax.fill_between(fc["ds"], fc["yhat_lower"], fc["yhat_upper"], alpha=0.2)
            ax.scatter(df_room_hist["ds"], df_room_hist["occ"], s=10, c="k", alpha=0.8)
            ax.axhline(1.0, linestyle="--", linewidth=1)
            ax.set_ylabel("y")
            ax.set_title(f"{room_pg} — Occupancy")
            st.pyplot(fig, use_container_width=True)

            st.markdown("#### Components — Occupancy")
            plot_occ_components(m_occ, df_room_hist)

        else:
            fc = m_adr.predict(fut)
            yhat = np.exp(fc["yhat"])
            ylo = np.exp(fc["yhat_lower"])
            yhi = np.exp(fc["yhat_upper"])
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(fc["ds"], yhat, linewidth=2)
            ax.fill_between(fc["ds"], ylo, yhi, alpha=0.2)
            ax.scatter(df_room_hist["ds"], df_room_hist["adr"], s=10, c="k", alpha=0.8)
            ax.set_ylabel("y")
            ax.set_title(f"{room_pg} — ADR ($)")
            st.pyplot(fig, use_container_width=True)

            st.markdown("#### Components — ADR")
            plot_adr_components(m_adr, df_room_hist)
    else:
        st.info("Train models first to view Prophet graphs.")

    # =========================
    # One-day Component Explainer (keep exact heading)
    # =========================
    with st.expander("One-day Component Explainer (y(t)=g(t)+h(t)+s(t)+eₜ)"):
        st.caption("Pick a room, a date, and a metric to see Prophet’s components and the real-time calculation.")

        c1, c2, c3 = st.columns(3)
        room_ex = c1.selectbox("Room", rooms, index=0, key="expl_room")
        metric_ex = c2.selectbox("Metric", ["Occupancy","ADR"], index=0, key="expl_metric")
        default_dt = pd.Timestamp(f"{FORECAST_YEAR}-06-15")
        date_ex = c3.date_input("Date", value=default_dt, format="YYYY-MM-DD", key="expl_date")

        if room_ex in model_cache:
            m_occ, m_adr, df_room_hist = model_cache[room_ex]
            target_day = pd.Timestamp(date_ex)

            if metric_ex == "Occupancy":
                fut = pd.DataFrame({"ds": [target_day], "cap":[1.0], "floor":[0.0]})
                pred = m_occ.predict(fut).iloc[0]
                trend = float(pred.get("trend", np.nan))
                yearly = float(pred.get("yearly", 0.0))
                weekly = float(pred.get("weekly", 0.0))
                holidays = float(pred.get("holidays", 0.0))
                add_terms = float(pred.get("additive_terms", 0.0))
                mult_terms = float(pred.get("multiplicative_terms", 0.0))
                yhat = float(pred.get("yhat", np.nan))
                left = (trend + add_terms) * (1.0 + mult_terms)

                st.markdown("#### Occupancy decomposition (fraction)")
                comp_df = pd.DataFrame({
                    "Component": ["trend g(t)", "yearly s_y(t)", "weekly s_w(t)", "holidays h(t)",
                                  "additive_terms", "multiplicative_terms", "yhat (forecast)"],
                    "Value": [trend, yearly, weekly, holidays, add_terms, mult_terms, yhat]
                })
                st.dataframe(comp_df, use_container_width=True)
                st.write(f"**Check:** (trend + additive_terms) × (1 + multiplicative_terms) = **{left:.6f}**")
                st.write(f"Prophet yhat = **{yhat:.6f}**  → **{yhat*100:.2f}% OCC**")

                if pd.Timestamp("2025-01-01") <= target_day <= pd.Timestamp("2025-06-30"):
                    act = df_room_hist.loc[df_room_hist["ds"]==target_day, "occ"]
                    if not act.empty:
                        e_t = float(act.iloc[0] - yhat)
                        st.write(f"**Error term eₜ (actual − forecast)** = {e_t:.6f} "
                                 f"(= {float(act.iloc[0])*100:.2f}% − {yhat*100:.2f}%)")

            else:  # ADR
                fut = pd.DataFrame({"ds": [target_day]})
                pred = m_adr.predict(fut).iloc[0]
                trend_log = float(pred.get("trend", np.nan))
                yearly_log = float(pred.get("yearly", 0.0))
                weekly_log = float(pred.get("weekly", 0.0))
                holidays_log = float(pred.get("holidays", 0.0))
                add_terms_log = float(pred.get("additive_terms", 0.0))
                mult_terms = float(pred.get("multiplicative_terms", 0.0))
                yhat_log = float(pred.get("yhat", np.nan))

                adr_hat = float(np.exp(yhat_log))
                adr_base = float(np.exp(trend_log))
                comp_df = pd.DataFrame({
                    "Component": ["trend g(t) [log$]", "yearly s_y(t) [log$]", "weekly s_w(t) [log$]",
                                  "holidays h(t) [log$]", "additive_terms [log$]",
                                  "multiplicative_terms (×)", "yhat [log$]", "yhat ($)"],
                    "Value": [trend_log, yearly_log, weekly_log, holidays_log,
                              add_terms_log, mult_terms, yhat_log, adr_hat]
                })
                st.markdown("#### ADR decomposition (log-scale model, $ shown)")
                st.dataframe(comp_df, use_container_width=True)
                st.write(f"Baseline from trend: **${adr_base:,.2f}**  |  Forecast ADR(ŷ): **${adr_hat:,.2f}**")

                if pd.Timestamp("2025-01-01") <= target_day <= pd.Timestamp("2025-06-30"):
                    act = df_room_hist.loc[df_room_hist["ds"]==target_day, "adr"]
                    if not act.empty and pd.notna(act.iloc[0]):
                        e_t = float(act.iloc[0] - adr_hat)
                        st.write(f"**Error term eₜ (actual − forecast)** = ${e_t:,.2f} "
                                 f"(= ${float(act.iloc[0]):,.2f} − ${adr_hat:,.2f})")

        else:
            st.info("Train models first, then open this explainer.")

    # Download Excel
    xlsx_bytes = write_excel(
        monthly_wide, uplift_daily, monthly_all_uplift, metrics_df,
        fifa_info_df=fifa_info_df, fifa_impacted_table=None,  # leaving export unchanged as requested
        fifa_monthly_delta=None if monthly_delta_df is None else monthly_delta_df[["MonthNum","Month","%Δ OCC","%Δ ADR"]]
    )
    st.download_button(
        "📥 Download Forecast (Excel)",
        data=xlsx_bytes,
        file_name="Hotel_Forecast_2026_Miami_FIFA.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

else:
    st.info("Upload your historic Excel to begin.")
