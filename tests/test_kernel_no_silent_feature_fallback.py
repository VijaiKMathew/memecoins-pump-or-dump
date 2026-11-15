"""The kernel must never silently substitute default features.

Two `except Exception:` blocks in the kernel replaced every AMM/curve feature
with zeros. `a_sol = 0` then failed the `a_sol >= 85` gate for every token, so
the run emitted a valid-looking submission with 0 buys and exit code 0 - a
silent 0.0000 scoring day with no error signal anywhere in the log.

This is the mechanical candidate for the 11 consecutive zero-trade days the
Telegram bot recorded from 2026-10-30 to 2026-11-09.
"""

from __future__ import annotations

import ast
from pathlib import Path

KERNEL = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "kernels"
    / "reputation_policy.py"
)


def _kernel_tree() -> ast.AST:
    return ast.parse(KERNEL.read_text(encoding="utf-8"))


def test_kernel_has_no_bare_except() -> None:
    bare = [
        node
        for node in ast.walk(_kernel_tree())
        if isinstance(node, ast.ExceptHandler) and node.type is None
    ]
    assert bare == [], "bare `except:` hides the exception type"


def test_feature_block_errors_are_reraised() -> None:
    """A caught error inside a feature block must raise, not fall through."""
    source = KERNEL.read_text(encoding="utf-8")
    tree = ast.parse(source)
    main_fn = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    feature_blocks = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Try)
        and any(
            isinstance(handler, ast.ExceptHandler)
            and getattr(handler.type, "id", "") == "Exception"
            for handler in node.handlers
        )
    ]
    assert feature_blocks, "expected the kernel to guard its feature blocks"
    for block in feature_blocks:
        for handler in block.handlers:
            if getattr(handler.type, "id", "") != "Exception":
                continue
            assert any(isinstance(node, ast.Raise) for node in ast.walk(handler)), (
                "a feature-extraction except clause must re-raise, not fall "
                "through to default features"
            )


def test_a_feature_extraction_error_never_writes_a_submission() -> None:
    """The last-resort handler must re-raise a feature error, not write zeros.

    An all-zero file is indistinguishable from a policy that decided to take
    nothing, so it would score 0.0000 with no error in the log.
    """
    source = KERNEL.read_text(encoding="utf-8")
    tree = ast.parse(source)
    handlers = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler)
        and getattr(node.type, "id", "") == "FeatureExtractionError"
    ]
    assert handlers, "expected a dedicated FeatureExtractionError handler"
    body = handlers[0].body
    assert any(isinstance(node, ast.Raise) for node in ast.walk(handlers[0])), (
        "the FeatureExtractionError handler must re-raise instead of writing "
        "an all-zero submission"
    )
    writes = [
        node
        for node in ast.walk(handlers[0])
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") in {"write_csv", "replace"}
    ]
    assert not writes, (
        "the FeatureExtractionError handler must not write a submission file"
    )


def test_kernel_does_not_default_a_sol_to_zero() -> None:
    """`a_sol = 0` is what made a failed extraction look like a normal day."""
    source = KERNEL.read_text(encoding="utf-8")
    assert "pl.lit(0.0).alias(\"a_sol\")" not in source, (
        "the kernel still substitutes a_sol=0 somewhere; a failed feature "
        "extraction must raise instead"
    )
