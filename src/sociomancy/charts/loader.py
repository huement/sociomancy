"""Load YAML/JSON study files and CSV/Excel/JSON datasets with lightweight transforms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_study_file(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Load a study YAML or JSON file. Returns (config_dict, base_dir)."""
    study_path = Path(path).resolve()
    if study_path.is_dir():
        for candidate in ("study.yaml", "study.yml", "study.json"):
            if (study_path / candidate).exists():
                study_path = study_path / candidate
                break
        else:
            raise FileNotFoundError(
                f"No study.yaml, study.yml, or study.json found in {study_path}"
            )

    if not study_path.exists():
        raise FileNotFoundError(f"Study file not found: {study_path}")

    raw = study_path.read_text(encoding="utf-8")
    suffix = study_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(raw)
    elif suffix == ".json":
        data = json.loads(raw)
    else:
        raise ValueError(f"Unsupported study file extension '{suffix}'. Use .yaml, .yml, or .json.")

    if not isinstance(data, dict):
        raise ValueError(f"{study_path}: study file root must be a mapping/object")

    return data, study_path.parent


def _extract_json_key(payload: Any, key_path: str) -> Any:
    current = payload
    for part in key_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit():
            current = current[int(part)]
        else:
            raise KeyError(f"Key path '{key_path}' failed at '{part}'")
    return current


def _json_to_dataframe(payload: Any) -> pd.DataFrame:
    if isinstance(payload, list):
        if not payload:
            return pd.DataFrame()
        if isinstance(payload[0], dict):
            return pd.json_normalize(payload)
        return pd.DataFrame({"value": payload})

    if isinstance(payload, dict):
        # Dict of equal-length lists -> standard column-oriented DataFrame
        if payload and all(isinstance(v, list) for v in payload.values()):
            lengths = {len(v) for v in payload.values()}
            if len(lengths) == 1:
                return pd.DataFrame(payload)
        # Dict of scalars -> 2-column key/value table
        if payload and all(not isinstance(v, (dict, list)) for v in payload.values()):
            return pd.DataFrame(
                [{"key": k, "value": v} for k, v in payload.items()]
            )
        # Dict of dicts -> rows keyed by outer key
        if payload and all(isinstance(v, dict) for v in payload.values()):
            rows = []
            for k, v in payload.items():
                row = {"key": k}
                row.update(v)
                rows.append(row)
            return pd.json_normalize(rows)
        return pd.json_normalize([payload])

    return pd.DataFrame({"value": [payload]})


def load_dataset(spec: str | Path | dict[str, Any], base_dir: Path) -> pd.DataFrame:
    """Load a dataset from CSV, TSV, Excel, or JSON into a pandas DataFrame."""
    if isinstance(spec, (str, Path)):
        path = Path(spec)
        opts: dict[str, Any] = {}
    elif isinstance(spec, dict):
        if "path" not in spec:
            raise ValueError("Dataset object spec must include 'path'")
        path = Path(spec["path"])
        opts = spec
    else:
        raise ValueError(f"Invalid dataset spec: {spec!r}")

    if not path.is_absolute():
        candidate = (base_dir / path).resolve()
        if candidate.exists():
            path = candidate
        else:
            # Fallback to workspace-relative path
            path = path.resolve()

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in {".xlsx", ".xls"}:
        sheet = opts.get("sheet", 0)
        try:
            return pd.read_excel(path, sheet_name=sheet)
        except ImportError as exc:
            raise ImportError(
                "Reading Excel files requires 'openpyxl'. Install with: uv add openpyxl"
            ) from exc
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if opts.get("key"):
            payload = _extract_json_key(payload, str(opts["key"]))
        return _json_to_dataframe(payload)

    raise ValueError(f"Unsupported dataset format '{suffix}' for {path}")


def apply_transforms(df: pd.DataFrame, chart_spec: dict[str, Any]) -> pd.DataFrame:
    """Apply optional filter, group_by/agg, sort_by, and top_n transforms to a DataFrame."""
    work = df.copy()
    if work.empty:
        return work

    # 1. Filter (pandas query expression)
    query_expr = chart_spec.get("filter")
    if query_expr:
        work = work.query(str(query_expr)).copy()

    # 2. Group & aggregate
    group_by = chart_spec.get("group_by")
    if group_by:
        group_cols = [group_by] if isinstance(group_by, str) else list(group_by)
        agg = chart_spec.get("agg", "mean")
        if isinstance(agg, str):
            if agg == "count":
                work = work.groupby(group_cols, dropna=False).size().reset_index(name="count")
            else:
                num_cols = work.select_dtypes(include="number").columns.tolist()
                target_cols = [c for c in num_cols if c not in group_cols]
                work = work.groupby(group_cols, dropna=False)[target_cols].agg(agg).reset_index()
        elif isinstance(agg, dict):
            work = work.groupby(group_cols, dropna=False).agg(agg).reset_index()

    # 3. Sort
    sort_by = chart_spec.get("sort_by")
    if sort_by:
        ascending = bool(chart_spec.get("ascending", False))
        work = work.sort_values(sort_by, ascending=ascending)

    # 4. Limit / top_n
    limit = chart_spec.get("top_n") or chart_spec.get("limit")
    if limit and str(chart_spec.get("type", "")).lower() != "wordcloud":
        work = work.head(int(limit))

    return work.reset_index(drop=True)
