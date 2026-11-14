"""Static integrity checks on the published kernel."""

from __future__ import annotations

import ast
from pathlib import Path

KERNEL = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "kernels"
    / "reputation_policy.py"
)


def _function_source(name: str) -> str:
    source = KERNEL.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node) or ""
    raise AssertionError(f"function {name} not found")


def test_load_labels_resolves_column_names_before_selecting() -> None:
    src = _function_source("load_labels")
    assert ".rename(" in src, "load_labels must resolve finalx/maxx aliases"
    assert src.index(".rename(") < src.index(".select("), (
        "the finalx->final_x rename must happen before the column select, "
        "otherwise the select raises ColumnNotFoundError on a renamed file"
    )


def test_no_dead_min_a_dd_floor_branch() -> None:
    src = _function_source("main")
    assert "MIN_A_DD_FLOOR is not None" not in src, (
        "MIN_A_DD_FLOOR is a constant float; the `is not None` branch is unreachable"
    )


def test_kernel_keeps_a_feature_extraction_error_class() -> None:
    source = KERNEL.read_text(encoding="utf-8")
    assert "class FeatureExtractionError" in source
    assert "FeatureExtractionError" in source, (
        "the kernel must raise a named error when a feature block fails"
    )


def test_kernel_tp_values_stay_in_the_allowed_range() -> None:
    """Every literal `tp` the kernel can emit must be 0 or in [3, 100]."""
    source = KERNEL.read_text(encoding="utf-8")
    tree = ast.parse(source)
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, float):
                name = getattr(node.targets[0], "id", "")
                if name.endswith("_TP") or name in {"TP", "ABSORPTION_TP"}:
                    v = node.value.value
                    if v != 0.0 and not (3.0 <= v <= 100.0):
                        offenders.append(f"{name}={v}")
    assert not offenders, offenders
