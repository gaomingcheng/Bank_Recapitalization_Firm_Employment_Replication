# Replication supplement

Bank recapitalization and firm employment: evidence from local government bonds in China

Use Python 3.11 and run:

```sh
python -m pip install -r requirements.txt
python run_replication.py
```

The runner checks the Excel workbooks, constructs the model inputs, estimates the registered specifications, checks the new estimates against the reference results, and generates the two main figures and the supplementary figure. It writes to `rebuilt/`. Reference outputs in `results/` are used only in the comparison step. An optional `--output` selects another output folder.

The workbooks in `data/` contain the firm and city panel, the bank panel and the city allocation data. The firm and city panel is stored in seven consecutive workbooks, which the program reads in their documented order. They include all source records and variables, plus stable ASCII city or bank identifiers. Place and institution names use English names or romanization. The numeric types and missing values are restored using `data/input_schema.json`. Blank cells represent missing values. The identifiers preserve original label ordering for the seeded statistical checks.

`DATA_PROVENANCE.md` provides the source release and access details. `data_manifest.csv` gives workbook checksums. `design.md`, `data_dictionary.csv` and `policy_sources.csv` document measurement and estimation. `exhibit_sources.csv` maps selected displayed estimates to rebuilt output rows.
