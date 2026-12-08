"""KPI dashboards computed from a cleaned CSV.

The browser sends the cleaned CSV (it already holds it from /run) and a list of
KPI definitions. Everything is validated against the real column names and a fixed
allow-list of operations, computed with pandas, and returned as plain numbers
plus a one-line plain-English explanation of exactly how each was calculated.
Nothing is stored.
"""
import io

import numpy as np
import pandas as pd

AGGS = {"sum": "Sum", "mean": "Average", "median": "Median", "min": "Minimum",
        "max": "Maximum", "count": "Count", "nunique": "Distinct count"}
KINDS = ("tile", "bar", "line")
# Columns the cleaning pipeline adds. They stay selectable (e.g. sum of anomaly_flag =
# number of anomalies) but are never used in the automatic suggestions.
PIPELINE_COLS = {"price_variant_flag", "near_dup_flag", "imputed_flag", "anomaly_flag", "anomaly_score"}
MAX_KPIS = 8
MAX_BARS = 10
MAX_POINTS = 60


class DashboardError(ValueError):
    """Bad request; the message is safe to show the user."""


def load(csv_text: str, max_rows: int, max_cols: int) -> pd.DataFrame:
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise DashboardError("No data supplied.")
    try:
        df = pd.read_csv(io.StringIO(csv_text), nrows=max_rows + 1)
    except Exception:
        raise DashboardError("Could not read the data.")
    if df.empty or len(df) > max_rows or df.shape[1] > max_cols + 20:
        raise DashboardError("The data is empty or too large.")
    # "<col>_original" columns are the pipeline's before-values; not useful for KPIs.
    return df[[c for c in df.columns if not str(c).endswith("_original")]]


def _as_dates(s: pd.Series):
    """Parsed dates if the column genuinely holds dates, else None."""
    if pd.api.types.is_numeric_dtype(s) or s.dropna().empty:
        return None
    parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    return parsed if parsed.notna().mean() >= 0.9 else None


def profile(df: pd.DataFrame) -> list:
    """Column list with a kind for each, used to build the KPI pickers."""
    out, n = [], len(df)
    for c in df.columns:
        s = df[c]
        nun = int(s.nunique(dropna=True))
        if pd.api.types.is_bool_dtype(s):
            kind = "category"
        elif pd.api.types.is_numeric_dtype(s):
            kind = "numeric"
        elif _as_dates(s) is not None:
            kind = "date"
        elif nun <= 12 or (nun <= 30 and nun <= n // 2):
            kind = "category"
        else:
            kind = "text"
        out.append({"name": str(c), "kind": kind, "distinct": nun})
    return out


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if (np.isnan(x) or np.isinf(x)) else round(x, 2)


def _agg(series: pd.Series, how: str):
    if how == "count":
        return series.count()
    if how == "nunique":
        return series.nunique()
    return getattr(series, how)()


def suggest(df: pd.DataFrame) -> list:
    """A sensible starting dashboard the user can edit."""
    cols = [c for c in profile(df) if c["name"] not in PIPELINE_COLS]
    nums = [c["name"] for c in cols if c["kind"] == "numeric" and c["distinct"] > 2]
    cats = [c["name"] for c in cols if c["kind"] == "category"]
    dates = [c["name"] for c in cols if c["kind"] == "date"]
    k = [{"kind": "tile", "agg": "count", "metric": None}]
    for m in nums[:2]:
        k.append({"kind": "tile", "agg": "sum", "metric": m})
        k.append({"kind": "tile", "agg": "mean", "metric": m})
    if cats and nums:
        k.append({"kind": "bar", "agg": "sum", "metric": nums[0], "by": cats[0]})
    elif cats:
        k.append({"kind": "bar", "agg": "count", "metric": None, "by": cats[0]})
    if dates and nums:
        k.append({"kind": "line", "agg": "sum", "metric": nums[0], "by": dates[0]})
    return k[:MAX_KPIS]


def compute(df: pd.DataFrame, kpis) -> list:
    if not isinstance(kpis, list) or not kpis:
        raise DashboardError("Choose at least one KPI.")
    if len(kpis) > MAX_KPIS:
        raise DashboardError(f"Choose at most {MAX_KPIS} KPIs.")
    kinds = {c["name"]: c["kind"] for c in profile(df)}
    n = len(df)
    results = []
    for i, k in enumerate(kpis):
        if not isinstance(k, dict):
            raise DashboardError("Invalid KPI.")
        kind, how = k.get("kind"), k.get("agg")
        metric, by = k.get("metric"), k.get("by")
        if kind not in KINDS or how not in AGGS:
            raise DashboardError("Invalid KPI type or calculation.")
        if metric is not None and (not isinstance(metric, str) or metric not in df.columns):
            raise DashboardError("Unknown metric column.")
        if how in ("sum", "mean", "median", "min", "max") and (metric is None or kinds[metric] != "numeric"):
            raise DashboardError(f"{AGGS[how]} needs a numeric column.")
        if how == "nunique" and metric is None:
            raise DashboardError("Distinct count needs a column.")

        what = f"{AGGS[how].lower()} of {metric}" if metric else "number of rows"
        item = {"id": i, "kind": kind, "metric": metric, "agg": how, "by": by}

        if kind == "tile":
            series = df[metric] if metric else pd.Series(np.ones(n))
            val = n if (how == "count" and metric is None) else _agg(series, how)
            item.update(title=_title(how, metric), value=_num(val),
                        how=(f"{what.capitalize()} across {n:,} rows (blank values ignored)." if metric
                             else f"Count of the {n:,} rows in the cleaned file."))

        elif kind == "bar":
            if not isinstance(by, str) or by not in df.columns or kinds[by] not in ("category", "text"):
                raise DashboardError("Bar charts need a category column to group by.")
            g = df.groupby(by, dropna=True)
            res = g.size() if (how == "count" and metric is None) else g[metric].agg(how)
            res = res.dropna().sort_values(ascending=False)
            shown = res.head(MAX_BARS)
            item.update(title=_title(how, metric) + f" by {by}",
                        series=[{"label": str(a)[:40], "value": _num(b)} for a, b in shown.items()],
                        how=f"{what.capitalize()} for each {by}; the top {len(shown)} of {len(res)} "
                            f"groups, largest first. Rows with a blank {by} are left out.")

        else:  # line
            if not isinstance(by, str) or by not in df.columns or kinds[by] != "date":
                raise DashboardError("Line charts need a date column.")
            d = _as_dates(df[by])
            ok = d.notna()
            span = (d[ok].max() - d[ok].min()).days if ok.any() else 0
            freq, unit = ("D", "day") if span <= 60 else (("W", "week") if span <= 400 else ("M", "month"))
            keyed = d[ok].dt.to_period(freq)
            sub = df.loc[ok]
            g = sub.groupby(keyed)
            res = g.size() if (how == "count" and metric is None) else g[metric].agg(how)
            res = res.dropna().sort_index().tail(MAX_POINTS)
            item.update(title=_title(how, metric) + f" per {unit}",
                        series=[{"label": _period_label(a, freq), "value": _num(b)} for a, b in res.items()],
                        how=f"{what.capitalize()} grouped by {unit} using {by}. "
                            f"{int((~ok).sum()):,} rows without a valid date are left out.")
        results.append(item)
    return results


def _period_label(p, freq):
    return p.start_time.strftime("%Y-%m") if freq == "M" else p.start_time.strftime("%Y-%m-%d")


def _title(how, metric):
    if metric is None:
        return "Total rows"
    return f"{AGGS[how]} of {metric}"
