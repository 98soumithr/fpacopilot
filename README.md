# FP&A Copilot

A minimal Streamlit application that turns Budget & Actuals into clear KPIs, variance analysis, anomaly detection, and concise summaries.

## Required CSV Schemas

**Budget & Actuals CSVs:**
- Columns: `Month`, `Department`, `Account`, `AccountName`, `Amount`
- Month format: YYYY-MM or parseable date strings
- Amounts: Positive values (signs applied internally via mapping)

**Account Mapping CSV:**
- Columns: `Account`, `AccountName`, `Bucket`, `Sign`
- Bucket values: `Revenue`, `COGS`, `Opex`
- Sign values: `+1` for Revenue, `-1` for expenses

## Quickstart

1. **Create and activate virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## Notes

- **Sign Logic**: Revenue stays positive, expenses become negative internally. Opex displays as positive in KPIs for clarity.
- **Anomaly Detection**: Uses IsolationForest with fallback to robust Z-score (MAD) when groups are too small or sklearn unavailable.
- **Safe Top N Selection**: Uses `df.reindex(df["Variance"].abs().nlargest(N).index)` to avoid pandas compatibility issues.
- **Auto-fallback**: If no files uploaded, automatically loads sample data from `./data/` directory.
