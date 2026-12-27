#!/usr/bin/env python3
"""
rice_source_data.py - one Excel workbook with the numbers behind every figure ("source data").

Run after  Rscript rice_figures.R  (which writes output/figures/source_data/: one CSV per panel and
manifest.csv), from ~/rice_pipeline:

    python rice_source_data.py                  # -> output/figures/figure_source_data.xlsx
    python rice_source_data.py --out-dir output

The workbook:
  README       every figure: its title, sheet, panels and what each table holds
  one sheet per figure (FigD1_genome_overview, ..., FigE6_gnn_reliance): the figure's title, then for
               every panel a heading ("Panel a - ...") and the table of the numbers plotted in it
  Statistics   figure_stats.csv: every test, confidence interval and summary number quoted with the figures
A table too big for a sheet stays as its CSV in source_data/ (the README says which).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2026-11-17b"
MAX_ROWS = 200_000          # bigger tables are referred to their CSV instead of copied into the sheet
SHEET_ROWS = 1_000_000      # Excel's limit is 1,048,576 rows per sheet


def sheet_name(name, used):
    base = re.sub(r"[\[\]:*?/\\]", "_", name)[:31]
    out, k = base, 2
    while out.lower() in used:
        out = f"{base[:28]}_{k}"
        k += 1
    used.add(out.lower())
    return out


def read_table(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype=str)
    for c in df.columns:
        v = df[c]
        num = pd.to_numeric(v, errors="coerce")
        if v.notna().sum() and num[v.notna()].notna().all():
            df[c] = num
    return df


def main():
    ap = argparse.ArgumentParser(description="Excel workbook of the numbers behind every figure.")
    ap.add_argument("--out-dir", default="output")
    args = ap.parse_args()
    fig = Path(args.out_dir) / "figures"
    sd = fig / "source_data"
    mf_path = sd / "manifest.csv"
    if not mf_path.exists():
        sys.exit(f"ERROR: {mf_path} not found - run  Rscript rice_figures.R  first")
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        sys.exit("ERROR: needs openpyxl (pip install openpyxl)")
    mf = pd.read_csv(mf_path, keep_default_na=False)
    mf["Group"] = mf["Figure"].str.replace(r"_p\d+$", "", regex=True)       # the example-gene pages: one sheet
    wb = Workbook()
    readme = wb.active
    readme.title = "README"
    bold, title_font = Font(bold=True), Font(bold=True, size=13)
    head_fill = PatternFill("solid", fgColor="DCE6F0")
    cap_font = Font(bold=True, color="1F3B57")
    used = {"readme", "statistics"}
    index_rows = []
    for group, g in mf.groupby("Group", sort=False):
        ws = wb.create_sheet(sheet_name(group, used))
        ws.cell(row=1, column=1, value=str(g["Title"].iloc[0])).font = title_font
        ws.cell(row=2, column=1, value=f"Source data of {group} (.pdf / .tiff in output/figures/)")
        r, widths, panels, n_rows = 4, {}, [], 0
        for _, row in g.iterrows():
            page = re.search(r"_p(\d+)$", row["Figure"])
            label = (f"page {page.group(1)}, " if page else "") + f"panel {row['Panel']}"
            panels.append(f"{label}: {row['What']}")
            path = sd / row["File"]
            if not path.exists():
                ws.cell(row=r, column=1, value=f"{label} - file missing: {row['File']}")
                r += 3
                continue
            df = read_table(path)
            n_rows += len(df)
            ws.cell(row=r, column=1, value=f"{label[0].upper() + label[1:]} - {row['What']}").font = cap_font
            r += 1
            if len(df) > MAX_ROWS or r + len(df) > SHEET_ROWS:
                ws.cell(row=r, column=1, value=f"{len(df):,} rows: too many for this sheet; see "
                                                f"output/figures/source_data/{row['File']}")
                r += 3
                continue
            for j, c in enumerate(df.columns, start=1):
                cell = ws.cell(row=r, column=j, value=str(c))
                cell.font, cell.fill = bold, head_fill
                widths[j] = max(widths.get(j, 8), min(40, len(str(c)) + 2))
            r += 1
            vals = df.to_numpy(dtype=object)
            for i in range(len(df)):
                for j in range(df.shape[1]):
                    v = vals[i, j]
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        continue
                    if isinstance(v, (np.integer,)):
                        v = int(v)
                    elif isinstance(v, (np.floating,)):
                        v = float(v)
                    ws.cell(row=r + i, column=j + 1, value=v)
                    if i < 200:
                        widths[j + 1] = max(widths.get(j + 1, 8), min(60, len(str(v)) + 2))
            r += len(df) + 2
        for j, w in widths.items():
            ws.column_dimensions[get_column_letter(j)].width = w
        index_rows.append((group, str(g["Title"].iloc[0]), ws.title, "\n".join(panels), len(g), n_rows))
    # statistics
    st_path = fig / "figure_stats.csv"
    if st_path.exists():
        st = read_table(st_path)
        ws = wb.create_sheet("Statistics")
        for j, c in enumerate(st.columns, start=1):
            cell = ws.cell(row=1, column=j, value=str(c))
            cell.font, cell.fill = bold, head_fill
        vals = st.to_numpy(dtype=object)
        for i in range(len(st)):
            for j in range(st.shape[1]):
                v = vals[i, j]
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                ws.cell(row=i + 2, column=j + 1, value=float(v) if isinstance(v, np.floating) else v)
        for j, w in zip(range(1, st.shape[1] + 1), (12, 28, 50, 12, 12, 12, 60)):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.freeze_panes = "A2"
    # README
    readme.cell(row=1, column=1, value="Numbers behind every figure (source data)").font = title_font
    readme.cell(row=2, column=1, value="Each figure has its own sheet: for every panel, the table of the numbers "
                                      "plotted in it. 'Statistics' holds the tests, confidence intervals and summary "
                                      "numbers quoted with the figures. Made by rice_source_data.py from "
                                      "output/figures/source_data/ (written by rice_figures.R).")
    heads = ["Figure", "Title", "Sheet", "Panels and what each table holds", "Tables", "Rows in all"]
    for j, h in enumerate(heads, start=1):
        cell = readme.cell(row=4, column=j, value=h)
        cell.font, cell.fill = bold, head_fill
    for i, vals in enumerate(index_rows, start=5):
        for j, v in enumerate(vals, start=1):
            cell = readme.cell(row=i, column=j, value=v)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for j, w in zip(range(1, 7), (30, 50, 30, 90, 8, 12)):
        readme.column_dimensions[get_column_letter(j)].width = w
    readme.freeze_panes = "A5"
    out = fig / "figure_source_data.xlsx"
    wb.save(out)
    print(f"rice_source_data {__version__}: {len(index_rows)} figures, {len(mf)} tables -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
