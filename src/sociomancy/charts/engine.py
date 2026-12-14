"""High-level study rendering engine: loads a YAML/JSON study file and renders all charts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from sociomancy.charts.builders import build_chart_payload
from sociomancy.charts.loader import apply_transforms, load_dataset, load_study_file
from sociomancy.charts.renderer import ChartRenderer, DEFAULT_DURATION, VIEWPORT_HEIGHT, VIEWPORT_WIDTH


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._") or "chart"


# Inline text styling the builders set for the report card. A themed, frameless
# chart drops these so the theme's fonts, sizes and colours take over.
_THEMED_DROP_KEYS = {"color", "fontSize", "fontFamily", "fontWeight"}


def _theme_first(option: dict[str, Any]) -> dict[str, Any]:
    """Remove builder layout/text styling so a custom theme decides the look."""
    option.pop("grid", None)
    is_pie = any(isinstance(s, dict) and s.get("type") == "pie" for s in option.get("series") or [])
    legend = option.get("legend")
    if isinstance(legend, dict):
        for key in ("top", "bottom", "left", "right", "textStyle"):
            legend.pop(key, None)
        if is_pie:
            # Pies keep the legend under the ring, clear of the title.
            legend.update({"top": "auto", "bottom": 24})
    if is_pie:
        for s in option.get("series") or []:
            if isinstance(s, dict) and s.get("type") == "pie":
                s["center"] = ["50%", "54%"]

    def strip(node: Any) -> None:
        if isinstance(node, dict):
            for key in ("textStyle", "nameTextStyle", "label"):
                sub = node.get(key)
                if isinstance(sub, dict):
                    for drop in _THEMED_DROP_KEYS:
                        sub.pop(drop, None)
            node.pop("barMaxWidth", None)
            for value in node.values():
                strip(value)
        elif isinstance(node, list):
            for value in node:
                strip(value)

    strip({k: v for k, v in option.items() if k in ("series", "xAxis", "yAxis")})
    return option


def _resolve_style(raw: dict[str, Any] | None, base_dir: Path) -> dict[str, Any]:
    """Study/chart `style:` block -> render settings. Every key is optional.

    width, height   page size in px (default 1600 x 1200)
    frame           true (default): the report card. false: the chart fills the page,
                    title and subtitle drawn by ECharts (themed, centred), no badge
    theme           path to an ECharts theme JSON (relative to the study file)
    font            {"family": "Orbitron", "file": "path/to/font.ttf"}: loaded before drawing
    uppercase_title true: the title in capitals (default: true when frame is false)
    """
    raw = dict(raw or {})
    frame = bool(raw.get("frame", True))
    style: dict[str, Any] = {
        "width": int(raw.get("width") or 0) or None,
        "height": int(raw.get("height") or 0) or None,
        "frame": frame,
        "theme_json": None,
        "font_family": "",
        "font_url": "",
        "uppercase_title": bool(raw.get("uppercase_title", not frame)),
    }
    theme = raw.get("theme")
    if theme:
        theme_path = Path(str(theme)).expanduser()
        if not theme_path.is_absolute():
            theme_path = (base_dir / theme_path).resolve()
        style["theme_json"] = theme_path.read_text(encoding="utf-8")
    font = raw.get("font") or {}
    if isinstance(font, str):
        font = {"family": font}
    if font.get("family"):
        style["font_family"] = str(font["family"])
    if font.get("file"):
        font_path = Path(str(font["file"])).expanduser()
        if not font_path.is_absolute():
            font_path = (base_dir / font_path).resolve()
        if not font_path.is_file():
            raise FileNotFoundError(f"style.font.file not found: {font_path}")
        style["font_url"] = font_path.as_uri()
    return style


def _apply_style(payload: dict[str, Any], style: dict[str, Any]) -> dict[str, Any]:
    """Put the style into the template context (and the title into the chart when frameless)."""
    ctx = dict(payload["context"])
    ctx["frame"] = style["frame"]
    ctx["page_width"] = style["width"] or VIEWPORT_WIDTH
    ctx["page_height"] = style["height"] or VIEWPORT_HEIGHT
    ctx["font_family"] = style["font_family"]
    ctx["font_url"] = style["font_url"]
    if style["theme_json"] is not None:
        ctx["theme_json"] = style["theme_json"]
    option = ctx.get("option")
    if isinstance(option, dict) and not style["frame"]:
        if style["theme_json"] is not None:
            _theme_first(option)
        title = str(ctx.get("title") or "")
        if style["uppercase_title"]:
            title = title.upper()
        if title and "title" not in option:
            option["title"] = {"text": title, "subtext": str(ctx.get("subtitle") or ""),
                               "left": "center", "top": 48}
    payload = dict(payload)
    payload["context"] = ctx
    return payload


def render_study(
    study_path: str | Path,
    *,
    chart_ids: Sequence[str] | None = None,
    formats: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Load a study YAML/JSON file and render its charts to PNG, MP4, and/or OGV."""
    config, base_dir = load_study_file(study_path)
    study_id = str(config.get("id") or base_dir.name)
    default_formats = list(formats) if formats else list(config.get("formats") or ["png"])
    default_duration = float(config.get("duration", DEFAULT_DURATION))
    study_style_raw = config.get("style") if isinstance(config.get("style"), dict) else {}

    if output_dir is not None:
        out_dir = Path(output_dir).resolve()
    else:
        raw_out = config.get("output_dir") or "output"
        out_dir = Path(raw_out)
        if not out_dir.is_absolute():
            out_dir = (base_dir / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets_cfg: dict[str, Any] = config.get("datasets") or {}
    loaded_datasets: dict[str, pd.DataFrame] = {}

    def _get_dataset(ref: str | dict[str, Any]) -> pd.DataFrame:
        if isinstance(ref, str) and ref in datasets_cfg:
            if ref not in loaded_datasets:
                loaded_datasets[ref] = load_dataset(datasets_cfg[ref], base_dir)
            return loaded_datasets[ref]
        # Allow inline file paths or inline dataset dicts right on the chart
        cache_key = str(ref)
        if cache_key not in loaded_datasets:
            loaded_datasets[cache_key] = load_dataset(ref, base_dir)
        return loaded_datasets[cache_key]

    charts = config.get("charts") or []
    if not charts:
        print(f"[warn] No charts defined in {study_path}")
        return []

    wanted = set(chart_ids) if chart_ids else None
    jobs: list[dict[str, Any]] = []

    print(f"Study: {config.get('title') or study_id} ({study_id})")
    for idx, chart_spec in enumerate(charts, start=1):
        cid = str(chart_spec.get("id") or chart_spec.get("filename") or f"chart_{idx}")
        if wanted is not None and cid not in wanted:
            continue

        df: pd.DataFrame | None = None
        if "dataset" in chart_spec and chart_spec["dataset"] is not None:
            try:
                raw_df = _get_dataset(chart_spec["dataset"])
            except FileNotFoundError as exc:
                print(f"[skip] {cid}: {exc}")
                continue
            df = apply_transforms(raw_df, chart_spec)
            if df.empty:
                print(f"[skip] {cid}: no rows after filtering")
                continue

        payload = build_chart_payload(chart_spec, df)
        chart_style_raw = chart_spec.get("style") if isinstance(chart_spec.get("style"), dict) else {}
        style = _resolve_style({**study_style_raw, **chart_style_raw}, base_dir)
        payload = _apply_style(payload, style)
        chart_formats = list(formats) if formats else list(chart_spec.get("formats") or default_formats)
        filename = _safe_filename(chart_spec.get("filename") or cid)
        jobs.append(
            {
                "id": cid,
                "template": payload["template"],
                "context": payload["context"],
                "output_stem": out_dir / filename,
                "formats": chart_formats,
                "duration": float(chart_spec.get("duration", default_duration)),
                "width": style["width"],
                "height": style["height"],
                "autocrop": style["frame"],
            }
        )

    if not jobs:
        print("[warn] No matching charts to render.")
        return []

    renderer = ChartRenderer()
    return renderer.render_batch(jobs)
