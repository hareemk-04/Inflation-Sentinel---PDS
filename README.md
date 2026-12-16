Inflation Sentinel 

This project is for our Problem solving with Data Science course. For the project, we are predicting US Core CPI inflation shocks (>0.4% month over month) one month ahead. Our stakeholders for this project are fixed-income portfolio managers who need an early warning before inflation rates spike.

What is inside

- "train\_model.py": pulls FRED data (`CPILFESL`, `DCOILWTICO`, `PPIACO`, `M2V`), builds 12 leak-free engineered macro features, trains 4 models with an 80/20 time split, and saves "inflation\_sentinel.pkl", "final\_macro\_data.csv", and "pane2\_batch\_demo.csv".
- "app.py": The 4-pane Streamlit product dashboard consists of:

  1. Live Shock Simulator (with custom background banner, presets, live 12-feature vector, and blue-to-red danger gauge)
  2. Batch CSV Scoring (upload any macro CSV or test the demo CSV and export scored alerts)
  3. Backtest \& Deep Analytics (test-set tracker, full metrics, ROC/PR curves, 4 confusion matrix heatmaps, 12x12 correlation matrix, threshold sensitivity)
  4. Model Comparison \& 12 Engineered Feature Drivers
- "pane1\_bg.png": dark-blue financial banner background for Pane 1.
- "pane2\_batch\_demo.csv": ready-to-upload 30-month sample CSV for testing Pane 2.
- ".streamlit/config.toml": blue theme config.

Run locally

```bash
pip install -r requirements.txt
python train\_model.py
streamlit run app.py
```

