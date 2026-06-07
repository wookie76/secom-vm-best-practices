from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from secom_vm.audit import audit_features, write_feature_audit
from secom_vm.io import combine_secom, write_csv
from secom_vm.near_constant import (
    analyze_near_constant_features,
    load_near_constant_features,
    write_near_constant_result,
)

app = typer.Typer(add_completion=False, help="SECOM virtual-metrology workflow CLI")
console = Console()


def _print_dict_table(title: str, values: dict[str, object]) -> None:
    table = Table(title=title)
    table.add_column("metric")
    table.add_column("value")
    for key, value in values.items():
        table.add_row(str(key), str(value))
    console.print(table)


@app.command()
def combine(
    features: Path = typer.Option(Path("data/raw/secom.data"), help="Raw secom.data path"),
    labels: Path = typer.Option(
        Path("data/raw/secom_labels.data"), help="Raw secom_labels.data path"
    ),
    output: Path = typer.Option(
        Path("data/interim/secom_combined.csv"), help="Output CSV path"
    ),
) -> None:
    """Combine raw SECOM feature and label files."""
    df = combine_secom(features, labels)
    write_csv(df, output)
    _print_dict_table(
        "combine summary",
        {
            "output": output,
            "rows": len(df),
            "columns": len(df.columns),
            "failures": int(df["target_fail"].sum()),
            "fail_rate": round(float(df["target_fail"].mean()), 6),
            "missing_cells": int(df.isna().sum().sum()),
            "timestamp_min": df["timestamp"].min(),
            "timestamp_max": df["timestamp"].max(),
        },
    )


@app.command("audit-features")
def audit_features_command(
    input: Path = typer.Option(..., help="Combined SECOM CSV"),
    out_dir: Path = typer.Option(Path("reports/feature_audit"), help="Output directory"),
    bad_threshold: float = typer.Option(0.95, min=0.0, max=1.0),
) -> None:
    """Audit missingness, top-value dominance, leaks, and timestamp order risk."""
    df = pd.read_csv(input)
    result = audit_features(df, bad_threshold=bad_threshold)
    write_feature_audit(result, out_dir)
    _print_dict_table("feature audit summary", result.summary)


@app.command("audit-near-constant")
def audit_near_constant_command(
    input: Path = typer.Option(..., help="Combined SECOM CSV"),
    feature_audit: Path = typer.Option(..., help="feature_missing_same_audit.csv path"),
    out_dir: Path = typer.Option(Path("reports/near_constant_audit")),
    min_rare_rows: int = typer.Option(3, min=1),
    min_rare_fails: int = typer.Option(2, min=1),
    min_lift: float = typer.Option(1.5, min=0.0),
) -> None:
    """Test near-constant sensors as rare-failure tripwire candidates."""
    df = pd.read_csv(input)
    features = load_near_constant_features(feature_audit)
    result = analyze_near_constant_features(
        df,
        features,
        min_rare_rows=min_rare_rows,
        min_rare_fails=min_rare_fails,
        min_lift=min_lift,
    )
    write_near_constant_result(result, out_dir)
    _print_dict_table("near-constant summary", result.summary.iloc[0].to_dict())


if __name__ == "__main__":
    app()
