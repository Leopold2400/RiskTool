"""Single-workbook audit trail and analytical tables."""

from io import BytesIO

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from .analysis import Report
from .model import STATEMENTS


def workbook(report: Report, scenario: dict[str, pd.DataFrame]) -> bytes:
    sheets = {
        name: report.statements[["company", "currency", "start", "end", *concepts]]
        for name, concepts in STATEMENTS.items()
    }
    sheets["Balance"] = sheets["Balance"].drop(columns="start")
    sheets.update(
        {
            "Metrics": report.metrics,
            "Checks": report.checks,
            "Sources": report.evidence,
            **scenario,
        }
    )
    stream = BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for i, column in enumerate(sheet.columns, 1):
                for cell in column:
                    if cell.data_type == "f":
                        cell.data_type = "s"
                    if cell.row == 1:
                        cell.fill = PatternFill("solid", fgColor="143452")
                        cell.font = Font(color="FFFFFF", bold=True)
                    elif isinstance(cell.value, float):
                        cell.number_format = "#,##0.0000"
                sheet.column_dimensions[get_column_letter(i)].width = min(
                    68, max(15, max(len(str(c.value)) for c in column) + 3)
                )
    return stream.getvalue()
