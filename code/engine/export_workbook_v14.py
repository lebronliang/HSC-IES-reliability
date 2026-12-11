"""Isolated, atomic Excel export, without importing solvers or ML libraries."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = Path(args.manifest)
    sheets = json.loads(manifest.read_text(encoding="utf-8"))
    output = Path(args.output)
    temporary = output.with_name(output.stem + ".tmp.xlsx")
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        for sheet, file in sheets.items():
            try:
                table = pd.read_csv(manifest.parent / file)
            except pd.errors.EmptyDataError:
                table = pd.DataFrame()
            if len(table) > 1048575:
                raise ValueError(f"Excel row limit exceeded: {sheet}; CSV retained")
            table.to_excel(writer, sheet_name=sheet, index=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.replace(output)
    print(f"Atomic workbook export finished: {output}", flush=True)


if __name__ == "__main__":
    main()
