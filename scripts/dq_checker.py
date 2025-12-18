"""
Data Quality Checker for Pandas DataFrames

Extensible module for performing data quality checks with column-level
and aggregate summaries. Add custom rules by subclassing or extending
the RULES dictionary.
"""

import pandas as pd
import numpy as np
from typing import Callable

# Core check functions - each returns a Series of booleans (True = issue found)
RULES: dict[str, Callable[[pd.Series], pd.Series]] = {
    "missing": lambda s: s.isna(),
    "duplicate": lambda s: s.duplicated(keep=False),
    "negative": lambda s: s.apply(lambda x: x < 0 if pd.api.types.is_number(x) else False),
    "whitespace_only": lambda s: s.apply(lambda x: isinstance(x, str) and x.strip() == ""),
    "zero": lambda s: s.apply(lambda x: x == 0 if pd.api.types.is_number(x) else False),
}


def check_quality(df: pd.DataFrame, rules: dict | None = None) -> dict:
    """
    Run data quality checks on a DataFrame.
    
    Args:
        df: DataFrame to check
        rules: Optional custom rules dict (defaults to RULES)
    
    Returns:
        Dict with 'by_column' and 'aggregate' summaries
    """
    rules = rules or RULES
    n_rows = len(df)
    
    # Build column-level results
    by_column = {}
    for col in df.columns:
        col_results = {"dtype": str(df[col].dtype), "count": n_rows}
        for rule_name, rule_fn in rules.items():
            try:
                issues = rule_fn(df[col]).sum()
                col_results[rule_name] = int(issues)
                col_results[f"{rule_name}_pct"] = round(100 * issues / n_rows, 2) if n_rows else 0
            except Exception:
                col_results[rule_name] = None
        by_column[col] = col_results
    
    # Aggregate across all columns
    aggregate = {"total_cells": n_rows * len(df.columns), "columns": len(df.columns), "rows": n_rows}
    for rule_name in rules:
        total = sum(c.get(rule_name, 0) or 0 for c in by_column.values())
        aggregate[f"total_{rule_name}"] = total
        aggregate[f"total_{rule_name}_pct"] = round(100 * total / aggregate["total_cells"], 2) if aggregate["total_cells"] else 0
    
    return {"by_column": by_column, "aggregate": aggregate}


def summarize(results: dict) -> pd.DataFrame:
    """Convert column results to a summary DataFrame."""
    return pd.DataFrame(results["by_column"]).T


# --- Example usage ---
if __name__ == "__main__":
    # Sample data with quality issues
    df = pd.DataFrame({
        "id": [1, 2, 2, 4, 5],
        "name": ["Alice", "Bob", None, "   ", "Eve"],
        "score": [85.0, -10.0, 90.0, np.nan, 0.0],
        "category": ["A", "B", "A", "C", None],
    })
    
    print("Sample DataFrame:")
    print(df, "\n")
    
    # Run checks
    results = check_quality(df)
    
    print("=== Column Summary ===")
    print(summarize(results), "\n")
    
    print("=== Aggregate Summary ===")
    for k, v in results["aggregate"].items():
        print(f"  {k}: {v}")
    
    # Example: adding a custom rule
    print("\n=== With Custom Rule ===")
    custom_rules = RULES | {
        "short_string": lambda s: s.apply(lambda x: isinstance(x, str) and len(x) < 3)
    }
    custom_results = check_quality(df, rules=custom_rules)
    print(summarize(custom_results))