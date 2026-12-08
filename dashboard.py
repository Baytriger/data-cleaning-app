"""KPI dashboards computed from a cleaned CSV.

The browser sends the cleaned CSV (it already holds it from /run), optional filters
and a list of KPI definitions. Everything is validated against the real column names
and fixed allow-lists, computed with pandas, and returned as plain numbers plus a
one-line plain-English explanation of exactly how each was calculated. Nothing is
stored, and nothing the user sends is ever evaluated as code.

KPI kinds: tile (optionally "change vs previous month"), bar, pie, line, hist, scatter.
"""
import io

import numpy as np
import pandas as pd

AGGS = {"sum": "Sum", "mean": "Average", "median": "Median", "min": "Minimum",
        "max": "Maximum", "count": "Count", "nunique": "Distinct count"}
NUMERIC_AGGS = ("sum", "mean", "median", "min", "max")
KINDS = ("tile", "bar", "pie", "line", "hist", "scatter")
# Columns the cleaning pipeline adds. They stay selectable (e.g. sum of anomaly_flag =
# number of anomalies) but are never used in the automatic suggestions.
PIPELINE_COLS = {"price_variant_flag", "near_dup_flag", "imputed_flag", "anomaly_flag", "anomaly_score"}
MAX_KPIS = 10
MAX_FILTERS = 5
MAX_BARS = 10
MAX_SLICES = 6
MAX_POINTS = 60
MAX_SCATTER = 400
HIST_BINS = 10
MAX_FILTER_VALUES = 50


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


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if (np.isnan(x) or np.isinf(x)) else round(x, 2)


def profile(df: pd.DataFrame) -> list:
    """Column list with a kind for each, used to build the KPI and filter pickers."""
    out, n = [], len(df)
    for c in df.columns:
        s = df[c]
        nun = int(s.nunique(dropna=True))
        info = {"name": str(c), "distinct": nun}
        if pd.api.types.is_bool_dtype(s):
            info["kind"] = "category"
        elif pd.api.types.is_numeric_dtype(s):
            info["kind"] = "numeric"
            if s.notna().any():
                info["min"], info["max"] = _num(s.min()), _num(s.max())
        elif (d := _as_dates(s)) is not None:
            info["kind"] = "date"
            info["min"], info["max"] = str(d.min().date()), str(d.max().date())
        elif nun <= 12 or (nun <= 30 and nun <= n // 2):
            info["kind"] = "category"
        else:
            info["kind"] = "text"
        if info["kind"] == "category":
            info["values"] = sorted(str(v)[:40] for v in s.dropna().unique())[:MAX_FILTER_VALUES]
        out.append(info)
    return out


def _agg(series: pd.Series, how: str):
    if how == "count":
        return series.count()
    if how == "nunique":
        return series.nunique()
    return getattr(series, how)()


# ------------------------------------------------------------------ filters ---

def apply_filters(df: pd.DataFrame, filters, kinds: dict) -> pd.DataFrame:
    """Keep only rows matching every filter. Filter shapes:
         {"col": c, "in": ["a", "b"]}                 category / text column
         {"col": c, "min": 1, "max": 9}               numeric column (either bound optional)
         {"col": c, "from": "2026-01-01", "to": ...}  date column (either bound optional)
    """
    if filters in (None, []):
        return df
    if not isinstance(filters, list) or len(filters) > MAX_FILTERS:
        raise DashboardError(f"Use at most {MAX_FILTERS} filters.")
    keep = pd.Series(True, index=df.index)
    for f in filters:
        if not isinstance(f, dict) or not isinstance(f.get("col"), str) or f["col"] not in df.columns:
            raise DashboardError("Unknown filter column.")
        col, kind = f["col"], kinds[f["col"]]
        s = df[col]
        if kind in ("category", "text"):
            vals = f.get("in")
            if not isinstance(vals, list) or not vals or len(vals) > MAX_FILTER_VALUES \
                    or not all(isinstance(v, str) for v in vals):
                raise DashboardError(f"Choose at least one value for {col}.")
            keep &= s.astype(str).str[:40].isin(vals)
        elif kind == "numeric":
            for key, op in (("min", "__ge__"), ("max", "__le__")):
                if f.get(key) is not None:
                    try:
                        bound = float(f[key])
                    except (TypeError, ValueError):
                        raise DashboardError(f"Invalid {key} for {col}.")
                    if not np.isfinite(bound):
                        raise DashboardError(f"Invalid {key} for {col}.")
                    keep &= getattr(s, op)(bound)
        else:   # date
            d = _as_dates(s)
            for key, op in (("from", "__ge__"), ("to", "__le__")):
                if f.get(key) is not None:
                    try:
                        bound = pd.Timestamp(str(f[key])[:10])
                    except (ValueError, TypeError):
                        raise DashboardError(f"Invalid date for {col}.")
                    if pd.isna(bound):
                        raise DashboardError(f"Invalid date for {col}.")
                    keep &= getattr(d, op)(bound)
    out = df[keep]
    if out.empty:
        raise DashboardError("No rows match these filters.")
    return out


# ------------------------------------------------------------------ suggest ---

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
    if len(cats) > 1:
        k.append({"kind": "pie", "agg": "count", "metric": None, "by": cats[1]})
    if dates and nums:
        k.append({"kind": "line", "agg": "sum", "metric": nums[0], "by": dates[0]})
    if nums:
        k.append({"kind": "hist", "metric": nums[0]})
    if len(nums) > 1:
        k.append({"kind": "scatter", "metric": nums[1], "by": nums[0]})
    return k[:MAX_KPIS]


# ------------------------------------------------------------------ compute ---

def compute(df: pd.DataFrame, kpis, kinds: dict = None) -> list:
    if not isinstance(kpis, list) or not kpis:
        raise DashboardError("Choose at least one KPI.")
    if len(kpis) > MAX_KPIS:
        raise DashboardError(f"Choose at most {MAX_KPIS} KPIs.")
    kinds = kinds or {c["name"]: c["kind"] for c in profile(df)}
    n = len(df)
    results = []
    for i, k in enumerate(kpis):
        if not isinstance(k, dict):
            raise DashboardError("Invalid KPI.")
        kind, how = k.get("kind"), k.get("agg")
        metric, by = k.get("metric"), k.get("by")
        if kind not in KINDS:
            raise DashboardError("Invalid KPI type.")
        for name in (metric, by):
            if name is not None and (not isinstance(name, str) or name not in df.columns):
                raise DashboardError("Unknown column.")
        item = {"id": i, "kind": kind, "metric": metric, "agg": how, "by": by}

        if kind in ("hist", "scatter"):
            _chart_distribution(df, item, kind, metric, by, kinds)
            results.append(item)
            continue

        if how not in AGGS:
            raise DashboardError("Invalid calculation.")
        if how in NUMERIC_AGGS and (metric is None or kinds[metric] != "numeric"):
            raise DashboardError(f"{AGGS[how]} needs a numeric column.")
        if how == "nunique" and metric is None:
            raise DashboardError("Distinct count needs a column.")
        what = f"{AGGS[how].lower()} of {metric}" if metric else "number of rows"
        title = _title(how, metric)

        if kind == "tile":
            if k.get("compare"):
                _tile_compare(df, item, how, metric, by, kinds, what, title)
            else:
                series = df[metric] if metric else pd.Series(np.ones(n))
                val = n if (how == "count" and metric is None) else _agg(series, how)
                item.update(title=title, value=_num(val),
                            how=(f"{what.capitalize()} across {n:,} rows (blank values ignored)." if metric
                                 else f"Count of the {n:,} rows in the cleaned file."))

        elif kind in ("bar", "pie"):
            if not isinstance(by, str) or kinds[by] not in ("category", "text"):
                raise DashboardError("Choose a category column to group by.")
            g = df.groupby(by, dropna=True)
            res = g.size() if (how == "count" and metric is None) else g[metric].agg(how)
            res = res.dropna().sort_values(ascending=False)
            if kind == "bar":
                shown = res.head(MAX_BARS)
                item.update(title=title + f" by {by}",
                            series=[{"label": str(a)[:40], "value": _num(b)} for a, b in shown.items()],
                            how=f"{what.capitalize()} for each {by}; the top {len(shown)} of {len(res)} "
                                f"groups, largest first. Rows with a blank {by} are left out.")
            else:
                if how in ("min", "max", "mean", "median"):
                    raise DashboardError("A pie chart shows shares of a total: use Sum, Count or Distinct count.")
                if (res < 0).any():
                    raise DashboardError("A pie chart cannot show negative values. Try a bar chart instead.")
                total = float(res.sum())
                if total <= 0:
                    raise DashboardError("There is nothing to show as shares of a total here.")
                top, rest = res.head(MAX_SLICES), res.iloc[MAX_SLICES:].sum()
                parts = [(str(a)[:40], float(b)) for a, b in top.items()]
                if len(res) > MAX_SLICES and rest > 0:
                    parts.append(("Other", float(rest)))
                item.update(title=title + f" by {by} (share)",
                            series=[{"label": a, "value": _num(b), "pct": round(b / total * 100, 1)} for a, b in parts],
                            how=f"{what.capitalize()} for each {by} as a share of the total {_num(total):,}"
                                + (f"; the {MAX_SLICES} largest groups, everything else as Other." if len(res) > MAX_SLICES else "."))

        else:  # line
            if not isinstance(by, str) or kinds[by] != "date":
                raise DashboardError("Trend charts need a date column.")
            d = _as_dates(df[by])
            ok = d.notna()
            span = (d[ok].max() - d[ok].min()).days if ok.any() else 0
            freq, unit = ("D", "day") if span <= 60 else (("W", "week") if span <= 400 else ("M", "month"))
            sub = df.loc[ok]
            g = sub.groupby(d[ok].dt.to_period(freq))
            res = g.size() if (how == "count" and metric is None) else g[metric].agg(how)
            res = res.dropna().sort_index().tail(MAX_POINTS)
            item.update(title=title + f" per {unit}",
                        series=[{"label": _period_label(a, freq), "value": _num(b)} for a, b in res.items()],
                        how=f"{what.capitalize()} grouped by {unit} using {by}. "
                            f"{int((~ok).sum()):,} rows without a valid date are left out.")
        results.append(item)
    return results


def _chart_distribution(df, item, kind, metric, by, kinds):
    if metric is None or kinds[metric] != "numeric":
        raise DashboardError("Choose a numeric column.")
    if kind == "hist":
        x = pd.to_numeric(df[metric], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(x) < 2 or x.nunique() < 2:
            raise DashboardError(f"{metric} has too few different values for a histogram.")
        counts, edges = np.histogram(x, bins=HIST_BINS)
        item.update(title=f"Spread of {metric}",
                    series=[{"label": f"{_num(edges[j])} to {_num(edges[j + 1])}", "value": int(counts[j])}
                            for j in range(len(counts))],
                    how=f"Number of rows whose {metric} falls in each of {HIST_BINS} equal-width ranges "
                        f"({len(x):,} rows with a value; long thin bars at the ends are often outliers).")
    else:
        if by is None or kinds[by] != "numeric":
            raise DashboardError("Scatter plots need two numeric columns.")
        both = pd.DataFrame({"x": pd.to_numeric(df[by], errors="coerce"),
                             "y": pd.to_numeric(df[metric], errors="coerce")}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(both) < 3:
            raise DashboardError("Not enough rows with both values for a scatter plot.")
        r = both["x"].corr(both["y"])
        step = max(1, int(np.ceil(len(both) / MAX_SCATTER)))
        pts = both.iloc[::step]
        item.update(title=f"{metric} against {by}",
                    points=[{"x": _num(a), "y": _num(b)} for a, b in zip(pts["x"], pts["y"])],
                    value=_num(r),
                    how=f"Each dot is one row: {by} across, {metric} up"
                        + (f" (every {step}th row shown)." if step > 1 else ".")
                        + (f" Correlation {_num(r)} (-1 to 1; near 0 means no straight-line relationship)." if r == r else ""))


def _tile_compare(df, item, how, metric, by, kinds, what, title):
    if not isinstance(by, str) or kinds[by] != "date":
        raise DashboardError("To compare with the previous month, choose a date column.")
    d = _as_dates(df[by])
    ok = d.notna()
    if not ok.any():
        raise DashboardError("No valid dates to compare.")
    months = d[ok].dt.to_period("M")
    latest = months.max()
    prev = latest - 1
    if not (months == prev).any() and months.min() == latest:
        raise DashboardError("The data covers a single month, so there is nothing to compare with.")

    def value(period):
        sub = df.loc[ok][months == period]
        if sub.empty:
            return None
        if how == "count" and metric is None:
            return len(sub)
        return _agg(sub[metric], how)

    cur, before = value(latest), value(prev)
    change = None
    if cur is not None and before not in (None, 0) and not pd.isna(before):
        change = round((float(cur) - float(before)) / abs(float(before)) * 100, 1)
    item.update(title=title, value=_num(cur), previous=_num(before), change_pct=change,
                period=str(latest), previous_period=str(prev),
                how=f"{what.capitalize()} in {latest} compared with {prev} (calendar months of {by}). "
                    f"The latest month may be incomplete.")


def _period_label(p, freq):
    return p.start_time.strftime("%Y-%m") if freq == "M" else p.start_time.strftime("%Y-%m-%d")


def _title(how, metric):
    if metric is None:
        return "Total rows"
    return f"{AGGS[how]} of {metric}"
