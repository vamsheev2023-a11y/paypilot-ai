"""Payroll analytics calculations on synthetic SAP US Payroll datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from utils.config import BASE_DIR

REQUIRED_COLUMNS = {
    "employee_id",
    "personnel_area",
    "payroll_area",
    "wage_type",
    "wage_type_description",
    "previous_period_amount",
    "current_period_amount",
    "gross_pay",
    "federal_tax",
    "state_tax",
    "social_security",
    "medicare",
    "benefit_deductions",
    "other_deductions",
    "net_pay",
}


def load_payroll_dataframe(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate synthetic payroll CSV data."""
    path = Path(csv_path) if csv_path else BASE_DIR / "data" / "sample_payroll.csv"
    if not path.exists():
        raise FileNotFoundError(f"Payroll dataset not found at {path}")

    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Invalid payroll dataset. Missing required columns: {sorted(missing)}")

    numeric_cols = [
        "previous_period_amount",
        "current_period_amount",
        "gross_pay",
        "federal_tax",
        "state_tax",
        "social_security",
        "medicare",
        "benefit_deductions",
        "other_deductions",
        "net_pay",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["wage_type"] = df["wage_type"].astype(str)
    df["variance"] = (df["current_period_amount"] - df["previous_period_amount"]).round(2)
    df["total_taxes"] = (
        df["federal_tax"] + df["state_tax"] + df["social_security"] + df["medicare"]
    ).round(2)
    df["total_deductions"] = (df["benefit_deductions"] + df["other_deductions"]).round(2)
    df["calculated_net_pay"] = (df["gross_pay"] - df["total_taxes"] - df["total_deductions"]).round(2)
    df["net_check_diff"] = (df["net_pay"] - df["calculated_net_pay"]).round(2)
    if "retro_flag" not in df.columns:
        df["retro_flag"] = False
    else:
        df["retro_flag"] = df["retro_flag"].astype(str).str.lower().isin(["true", "1", "yes"])

    return df


def compute_payroll_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute aggregate KPIs and outlier flags for the dashboard and agents."""
    outliers = df[
        (df["variance"].abs() >= 400.0)
        | (df["other_deductions"] >= 200.0)
        | (df["retro_flag"])
        | (df["net_check_diff"].abs() > 1.0)
    ]
    return {
        "total_employees": int(df["employee_id"].nunique()),
        "total_gross": round(float(df["gross_pay"].sum()), 2),
        "total_taxes": round(float(df["total_taxes"].sum()), 2),
        "total_deductions": round(float(df["total_deductions"].sum()), 2),
        "total_net": round(float(df["net_pay"].sum()), 2),
        "discrepancies_count": int(len(outliers)),
        "retro_count": int(df["retro_flag"].sum()),
        "outlier_ids": outliers["employee_id"].tolist(),
        "demo_disclaimer": "Synthetic demonstration dataset only; not official US tax calculations.",
    }


def analyze_employee_comparison(employee_id: str | None = None, df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Compare previous vs current payroll results for an employee or top variances."""
    data = df if df is not None else load_payroll_dataframe()
    if employee_id:
        sub = data[data["employee_id"].str.upper() == employee_id.strip().upper()]
        if sub.empty:
            return {"found": False, "message": f"No synthetic record found for Employee ID '{employee_id}'."}
        records = sub.to_dict(orient="records")
        return {"found": True, "count": len(records), "records": records, "synthetic_data": True}

    top_var = data.reindex(data["variance"].abs().sort_values(ascending=False).index).head(5)
    return {
        "found": True,
        "count": len(top_var),
        "records": top_var.to_dict(orient="records"),
        "synthetic_data": True,
    }


def analyze_unusual_deductions(threshold_ratio: float = 0.25, df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Identify employees with unusually high deductions or new garnishments/arrears."""
    data = df if df is not None else load_payroll_dataframe()
    data = data.copy()
    data["deduction_ratio"] = data.apply(
        lambda r: round(r["total_deductions"] / r["gross_pay"], 3) if r["gross_pay"] > 0 else 0.0,
        axis=1,
    )
    flagged = data[(data["deduction_ratio"] >= threshold_ratio) | (data["other_deductions"] > 0)]
    return {
        "found": not flagged.empty,
        "count": int(len(flagged)),
        "flagged": flagged[
            [
                "employee_id",
                "employee_name",
                "wage_type",
                "wage_type_description",
                "gross_pay",
                "benefit_deductions",
                "other_deductions",
                "deduction_ratio",
                "net_pay",
                "notes",
            ]
        ].to_dict(orient="records"),
        "synthetic_data": True,
    }
