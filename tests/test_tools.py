"""Tests for PayPilot AI payroll analytics, document tools, and invalid data handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.analytics_tools import (
    analyze_employee_comparison,
    analyze_unusual_deductions,
    compute_payroll_summary,
    load_payroll_dataframe,
)
from tools.payroll_tools import (
    calculate_payroll_variance,
    compare_payroll_results,
    generate_payroll_report,
)


def test_load_sample_payroll_and_summary():
    df = load_payroll_dataframe()
    assert len(df) >= 20
    summary = compute_payroll_summary(df)
    assert summary["total_employees"] >= 20
    assert summary["discrepancies_count"] > 0
    assert "E1002" in summary["outlier_ids"]


def test_invalid_payroll_csv_raises(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("employee_id,gross_pay\nE1,100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_payroll_dataframe(bad_csv)


def test_employee_comparison_and_deductions():
    comp = analyze_employee_comparison("E1002")
    assert comp["found"] is True
    assert comp["records"][0]["net_pay"] == 2300.0

    missing = analyze_employee_comparison("E9999")
    assert missing["found"] is False

    ded = analyze_unusual_deductions(threshold_ratio=0.20)
    assert ded["found"] is True
    assert ded["count"] > 0


def test_langgraph_tools_return_structured_dicts():
    var = calculate_payroll_variance.invoke({"personnel_area": "US01"})
    assert var["total_employees"] > 0

    comp = compare_payroll_results.invoke({"employee_id": "E1006"})
    assert comp["found"] is True

    rep = generate_payroll_report.invoke({"report_scope": "full"})
    assert rep["synthetic_data"] is True
