"""Declarative chart builders: turn study chart specs + DataFrames into render payloads."""

from __future__ import annotations

import copy
import math
from typing import Any

import pandas as pd

from sociomancy.nlp.text import extract_word_counts

DEFAULT_PALETTE = [
    "#f9445a",  # coral red
    "#5cd7c1",  # teal
    "#fff59c",  # warm yellow
    "#83c683",  # green
    "#1f87e8",  # blue
    "#fe5722",  # orange
    "#8e24aa",  # purple
    "#d81b43",  # crimson
]


def _clean_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if pd.isna(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def _clean_list(series: pd.Series) -> list[Any]:
    return [_clean_val(v) for v in series.tolist()]


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    return list(val)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _apply_series_colors(option: dict, colors: list[str]) -> None:
    if not colors:
        return
    series = option.get("series") or []
    if len(series) == 1 and isinstance(series[0].get("data"), list):
        data = series[0]["data"]
        if len(data) == len(colors):
            painted = []
            for val, color in zip(data, colors):
                if isinstance(val, dict):
                    item = dict(val)
                    style = dict(item.get("itemStyle") or {})
                    style.setdefault("color", color)
                    item["itemStyle"] = style
                    painted.append(item)
                else:
                    painted.append({"value": val, "itemStyle": {"color": color}})
            series[0]["data"] = painted
            return
    for idx, s in enumerate(series):
        color = colors[idx % len(colors)]
        style = s.setdefault("itemStyle", {})
        if isinstance(style, dict):
            style.setdefault("color", color)
        if s.get("type") == "line":
            ls = s.setdefault("lineStyle", {})
            if isinstance(ls, dict):
                ls.setdefault("color", color)


def _axis_formatter(suffix: str | None) -> dict:
    if not suffix:
        return {}
    return {"axisLabel": {"formatter": f"{{value}}{suffix}"}}


def _build_bar(spec: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    x_col = spec["x"]
    y_cols = _as_list(spec["y"])
    labels = _as_list(spec.get("labels"))
    horizontal = bool(spec.get("horizontal")) or spec["type"] == "horizontal_bar"
    stacked = bool(spec.get("stacked")) or spec["type"] == "stacked_bar"
    colors = spec.get("colors") or []

    categories = [str(v) for v in _clean_list(df[x_col])]
    cat_axis: dict[str, Any] = {"type": "category", "data": categories}
    val_axis: dict[str, Any] = {"type": "value"}

    if spec.get("x_label"):
        (val_axis if horizontal else cat_axis)["name"] = spec["x_label"]
    if spec.get("y_label"):
        (cat_axis if horizontal else val_axis)["name"] = spec["y_label"]
    if spec.get("y_min") is not None:
        val_axis["min"] = spec["y_min"]
    if spec.get("y_max") is not None:
        val_axis["max"] = spec["y_max"]
    if spec.get("y_suffix"):
        val_axis.update(_axis_formatter(spec["y_suffix"]))
    if horizontal:
        cat_axis["inverse"] = bool(spec.get("inverse", True))

    series = []
    for idx, col in enumerate(y_cols):
        name = labels[idx] if idx < len(labels) else col
        s: dict[str, Any] = {
            "name": name,
            "type": "bar",
            "data": _clean_list(df[col]),
            "barMaxWidth": spec.get("bar_max_width", 56),
            "itemStyle": {
                "borderRadius": [0, 6, 6, 0] if horizontal else [6, 6, 0, 0]
            },
        }
        if stacked:
            s["stack"] = "total"
            s["itemStyle"]["borderRadius"] = 0
        if spec.get("show_values"):
            suffix = spec.get("y_suffix") or ""
            s["label"] = {
                "show": True,
                "position": "right" if horizontal else "top",
                "color": "#e4e4e7",
                "formatter": f"{{c}}{suffix}",
            }
        series.append(s)

    option: dict[str, Any] = {
        "animationDuration": spec.get("animation_ms", 1400),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {
            "left": 180 if horizontal else 80,
            "right": 48,
            "top": 64,
            "bottom": 72,
            "containLabel": True,
        },
        "xAxis": val_axis if horizontal else cat_axis,
        "yAxis": cat_axis if horizontal else val_axis,
        "series": series,
    }
    if len(series) > 1:
        option["legend"] = {"top": 8, "textStyle": {"color": "#d4d4d8", "fontSize": 14}}

    _apply_series_colors(option, colors)
    return option


def _mark_line(spec: dict[str, Any]) -> dict[str, Any] | None:
    """Reference lines from ``mark_lines``: ``[{x: "0", label: "Launch"}, {y: 50, label: "50%"}]``.

    ``x`` must match a category on the x axis (as text); ``y`` is a value on the first y axis.
    """
    items = spec.get("mark_lines") or []
    data = []
    for item in items:
        if not isinstance(item, dict):
            continue
        entry: dict[str, Any] = {}
        if "x" in item:
            entry["xAxis"] = str(item["x"])
        elif "y" in item:
            entry["yAxis"] = item["y"]
        else:
            continue
        entry["label"] = {
            "show": bool(item.get("label")),
            "formatter": str(item.get("label") or ""),
            "color": item.get("color", "#e4e4e7"),
            "fontSize": 13,
            "position": "insideEndTop",
        }
        entry["lineStyle"] = {"color": item.get("color", "#a1a1aa"), "type": "dashed", "width": 1.5}
        data.append(entry)
    if not data:
        return None
    return {"silent": True, "symbol": ["none", "none"], "animation": False, "data": data}


def _build_line(spec: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    x_col = spec["x"]
    y_cols = _as_list(spec["y"])
    secondary_cols = _as_list(spec.get("secondary_y"))
    labels = _as_list(spec.get("labels"))
    is_area = bool(spec.get("area")) or spec["type"] == "area"
    smooth = bool(spec.get("smooth", True))
    colors = spec.get("colors") or []

    categories = [str(v) for v in _clean_list(df[x_col])]
    y_axes: list[dict[str, Any]] = [{"type": "value"}]
    if spec.get("y_label"):
        y_axes[0]["name"] = spec["y_label"]
        y_axes[0]["nameTextStyle"] = {"color": "#a1a1aa"}
    if spec.get("y_min") is not None:
        y_axes[0]["min"] = spec["y_min"]
    if spec.get("y_max") is not None:
        y_axes[0]["max"] = spec["y_max"]
    if spec.get("y_suffix"):
        y_axes[0].update(_axis_formatter(spec["y_suffix"]))

    if secondary_cols:
        sec_axis: dict[str, Any] = {"type": "value"}
        if spec.get("secondary_y_label"):
            sec_axis["name"] = spec["secondary_y_label"]
            sec_axis["nameTextStyle"] = {"color": "#a1a1aa"}
        if spec.get("secondary_y_suffix"):
            sec_axis.update(_axis_formatter(spec["secondary_y_suffix"]))
        y_axes.append(sec_axis)

    all_cols = [(c, 0) for c in y_cols] + [(c, 1) for c in secondary_cols]
    series = []
    for idx, (col, axis_idx) in enumerate(all_cols):
        name = labels[idx] if idx < len(labels) else col
        s: dict[str, Any] = {
            "name": name,
            "type": "line",
            "yAxisIndex": axis_idx,
            "smooth": smooth,
            "showSymbol": bool(spec.get("show_symbols", len(categories) <= 20)),
            "symbolSize": 7,
            "lineStyle": {"width": 3},
            "data": _clean_list(df[col]),
        }
        if is_area and axis_idx == 0:
            s["areaStyle"] = {"opacity": 0.18}
        if axis_idx == 1:
            s["lineStyle"]["type"] = "dashed"
        series.append(s)

    marks = _mark_line(spec)
    if marks and series:
        series[0]["markLine"] = marks

    option: dict[str, Any] = {
        "animationDuration": spec.get("animation_ms", 1600),
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 80, "right": 80 if secondary_cols else 48, "top": 64, "bottom": 72, "containLabel": True},
        "xAxis": {"type": "category", "data": categories, "boundaryGap": False},
        "yAxis": y_axes if len(y_axes) > 1 else y_axes[0],
        "series": series,
    }
    if len(series) > 1:
        option["legend"] = {"top": 8, "textStyle": {"color": "#d4d4d8", "fontSize": 14}}

    _apply_series_colors(option, colors)
    return option


def _build_pie(spec: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    name_col = spec.get("name") or spec.get("x") or spec.get("category")
    val_col = spec.get("value") or spec.get("y")
    if not name_col or not val_col:
        raise ValueError("pie/donut chart requires 'name' (or 'x') and 'value' (or 'y')")
    is_donut = spec["type"] == "donut" or bool(spec.get("donut"))
    colors = spec.get("colors") or []

    data = [
        {"name": str(_clean_val(n)), "value": _clean_val(v)}
        for n, v in zip(df[name_col], df[val_col])
    ]
    option: dict[str, Any] = {
        "animationDuration": spec.get("animation_ms", 1400),
        "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
        "legend": {"bottom": 12, "textStyle": {"color": "#d4d4d8", "fontSize": 14}},
        "series": [
            {
                "name": spec.get("title", ""),
                "type": "pie",
                "radius": ["44%", "72%"] if is_donut else "70%",
                "center": ["50%", "47%"],
                "itemStyle": {"borderRadius": 8, "borderColor": "#121217", "borderWidth": 3},
                "label": {"color": "#e4e4e7", "fontSize": 14, "formatter": "{b}\n{d}%"},
                "data": data,
            }
        ],
    }
    _apply_series_colors(option, colors)
    return option


def _build_scatter(spec: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    x_col = spec["x"]
    y_col = spec["y"]
    group_col = spec.get("color_by") or spec.get("group")
    label_col = spec.get("label")
    colors = spec.get("colors") or []

    def _points(part: pd.DataFrame) -> list[Any]:
        pts = []
        for _, row in part.iterrows():
            xv = _clean_val(row[x_col])
            yv = _clean_val(row[y_col])
            if xv is None or yv is None:
                continue
            item: dict[str, Any] = {"value": [xv, yv]}
            if label_col and label_col in part.columns:
                item["name"] = str(_clean_val(row[label_col]) or "")
            pts.append(item)
        return pts

    series = []
    if group_col and group_col in df.columns:
        for grp, part in df.groupby(group_col, dropna=False):
            series.append(
                {
                    "name": str(grp),
                    "type": "scatter",
                    "symbolSize": spec.get("symbol_size", 14),
                    "data": _points(part),
                }
            )
    else:
        series.append(
            {
                "name": spec.get("title", "Points"),
                "type": "scatter",
                "symbolSize": spec.get("symbol_size", 14),
                "data": _points(df),
            }
        )

    x_axis: dict[str, Any] = {"type": "log" if spec.get("x_log") else "value"}
    y_axis: dict[str, Any] = {"type": "log" if spec.get("y_log") else "value"}
    if spec.get("x_label"):
        x_axis["name"] = spec["x_label"]
        x_axis["nameTextStyle"] = {"color": "#a1a1aa"}
    if spec.get("y_label"):
        y_axis["name"] = spec["y_label"]
        y_axis["nameTextStyle"] = {"color": "#a1a1aa"}

    option: dict[str, Any] = {
        "animationDuration": spec.get("animation_ms", 1400),
        "tooltip": {"trigger": "item"},
        "grid": {"left": 80, "right": 48, "top": 64, "bottom": 72, "containLabel": True},
        "xAxis": x_axis,
        "yAxis": y_axis,
        "series": series,
    }
    if len(series) > 1:
        option["legend"] = {"top": 8, "textStyle": {"color": "#d4d4d8", "fontSize": 14}}
    _apply_series_colors(option, colors)
    return option


def _build_radar(spec: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    indicator_col = spec.get("indicator") or spec.get("x")
    val_cols = _as_list(spec["y"])
    labels = _as_list(spec.get("labels"))
    colors = spec.get("colors") or []

    max_val = spec.get("max")
    if max_val is None:
        max_val = float(df[val_cols].max().max()) * 1.15 if not df.empty else 100

    indicators = [
        {"name": str(_clean_val(n)), "max": max_val} for n in df[indicator_col].tolist()
    ]
    radar_data = []
    for idx, col in enumerate(val_cols):
        name = labels[idx] if idx < len(labels) else col
        radar_data.append({"name": name, "value": _clean_list(df[col])})

    option: dict[str, Any] = {
        "animationDuration": spec.get("animation_ms", 1400),
        "tooltip": {"trigger": "item"},
        "legend": {"bottom": 12, "textStyle": {"color": "#d4d4d8", "fontSize": 14}},
        "radar": {"indicator": indicators, "radius": "65%"},
        "series": [{"type": "radar", "areaStyle": {"opacity": 0.2}, "data": radar_data}],
    }
    if colors:
        for idx, item in enumerate(radar_data):
            item["itemStyle"] = {"color": colors[idx % len(colors)]}
    return option


def _build_wordcloud_payload(spec: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    palette = spec.get("colors") or DEFAULT_PALETTE
    color_map: dict[str, str] = dict(spec.get("color_map") or {})
    top_n = int(spec.get("top_n", 65))

    if spec.get("text_column"):
        text_col = spec["text_column"]
        color_by = spec.get("color_by")
        groups = df[color_by].fillna("").astype(str).tolist() if color_by and color_by in df.columns else None
        counts = extract_word_counts(
            df[text_col].fillna("").astype(str).tolist(),
            groups=groups,
            extra_stopwords=spec.get("extra_stopwords"),
            min_length=int(spec.get("min_length", 3)),
            top_n=top_n,
            mode=str(spec.get("mode", "document")),
        )
        # Assign deterministic colors per group if color_by was used
        if groups is not None:
            unique_groups = list(dict.fromkeys(c.get("group", "") for c in counts if c.get("group")))
            for idx, grp in enumerate(unique_groups):
                color_map.setdefault(grp, palette[idx % len(palette)])
        words = []
        for idx, item in enumerate(counts):
            grp = item.get("group")
            color = color_map.get(grp, palette[idx % len(palette)]) if grp else palette[idx % len(palette)]
            words.append({"name": item["word"], "value": item["count"], "textStyle": {"color": color}})
    else:
        word_col = spec.get("word_column") or spec.get("x") or "word"
        val_col = spec.get("value_column") or spec.get("y") or "count"
        color_by = spec.get("color_by")
        part = df.sort_values(val_col, ascending=False).head(top_n)
        if color_by and color_by in part.columns:
            unique_groups = list(dict.fromkeys(part[color_by].dropna().astype(str).tolist()))
            for idx, grp in enumerate(unique_groups):
                color_map.setdefault(grp, palette[idx % len(palette)])
        words = []
        for idx, (_, row) in enumerate(part.iterrows()):
            grp = str(row[color_by]) if color_by and color_by in part.columns else None
            color = color_map.get(grp, palette[idx % len(palette)]) if grp else palette[idx % len(palette)]
            words.append(
                {
                    "name": str(_clean_val(row[word_col])),
                    "value": float(_clean_val(row[val_col]) or 1),
                    "textStyle": {"color": color},
                }
            )

    return {
        "template": "wordcloud.html",
        "context": {
            "title": spec.get("title") or spec.get("id", "Word Cloud"),
            "subtitle": spec.get("subtitle", ""),
            "badge": spec.get("badge", "SOCIOMANCY"),
            "words": words,
        },
    }


ECHARTS_BUILDERS = {
    "bar": _build_bar,
    "bar_chart": _build_bar,
    "grouped_bar": _build_bar,
    "horizontal_bar": _build_bar,
    "stacked_bar": _build_bar,
    "line": _build_line,
    "line_chart": _build_line,
    "area": _build_line,
    "dual_axis": _build_line,
    "pie": _build_pie,
    "pie_chart": _build_pie,
    "donut": _build_pie,
    "donut_chart": _build_pie,
    "scatter": _build_scatter,
    "scatter_chart": _build_scatter,
    "radar": _build_radar,
    "radar_chart": _build_radar,
}


def build_chart_payload(spec: dict[str, Any], df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compile a declarative chart spec + DataFrame into a template & render context."""
    chart_type = str(spec.get("type", "bar")).strip().lower()
    title = str(spec.get("title") or spec.get("id") or "Chart")
    subtitle = str(spec.get("subtitle") or "")
    badge = str(spec.get("badge") or "SOCIOMANCY")

    if chart_type in {"echarts", "option"}:
        option = copy.deepcopy(spec.get("option") or {})
        if not option:
            raise ValueError(f"Chart '{title}': type '{chart_type}' requires an 'option' dict")
        if spec.get("colors"):
            _apply_series_colors(option, spec["colors"])
        return {
            "template": "option.html",
            "context": {"title": title, "subtitle": subtitle, "badge": badge, "option": option},
        }

    if df is None:
        raise ValueError(f"Chart '{title}' (type={chart_type}) requires a 'dataset'")

    if chart_type in {"wordcloud", "word_cloud"}:
        return _build_wordcloud_payload(spec, df)

    builder = ECHARTS_BUILDERS.get(chart_type)
    if builder is None:
        known = ", ".join(sorted(set(ECHARTS_BUILDERS) | {"wordcloud", "echarts"}))
        raise ValueError(f"Chart '{title}': unknown type '{chart_type}'. Supported: {known}")

    option = builder({**spec, "type": chart_type}, df)
    if isinstance(spec.get("echarts_overrides"), dict):
        option = _deep_merge(option, spec["echarts_overrides"])

    return {
        "template": "option.html",
        "context": {"title": title, "subtitle": subtitle, "badge": badge, "option": option},
    }
