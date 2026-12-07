# US Flight Delay Analysis & Pre-Departure Prediction

An end-to-end data analytics and machine learning portfolio project analyzing **7.06 million US domestic flights** across 12 months to uncover what drives arrival delays and predict whether a flight will arrive **15+ minutes late** using only information known before departure.

---

## 1. Problem

Flight delays disrupt passengers, miss connections, and cost airlines millions of dollars. Most post-flight analyses rely on departure delay to explain arrival delay—which is useless when planning a trip ahead of time.

This project answers two practical questions:
1. **Analytics:** Which airlines, airports, departure hours, weekdays, months, delay causes, and routes drive US domestic arrival delays?
2. **Prediction:** How accurately can we flag flights likely to arrive 15+ minutes late using **strictly pre-departure schedule and route features**?

---

## 2. Data Source & License

- **Dataset:** *Reporting Carrier On-Time Performance (1987–present)* published by the **U.S. Bureau of Transportation Statistics (BTS)** at [https://transtats.bts.gov/PREZIP/](https://transtats.bts.gov/PREZIP/).
- **Coverage:** 12 most recent complete months available at collection time (**October 2025 – September 2026**).
- **Scale:** `7,057,696` raw flight records (`~3.0 GB` uncompressed CSVs) → `6,901,247` completed flights after separating `135,189` cancelled and `21,260` diverted flights.
- **License:** U.S. Federal Government public-domain statistical data (U.S. Department of Transportation / BTS), free to use with attribution. Raw and processed data files are excluded from Git via `.gitignore`.

---

## 3. Method

1. **Automated Ingestion (`src/download.py`):** Checks `transtats.bts.gov/PREZIP/` for the latest 12 monthly ZIP archives, downloads them in parallel into `data/raw/`, extracts the CSVs, and removes temporary `.zip` files.
2. **DuckDB Cleaning (`src/clean.py`):** Reads all 12 CSVs with DuckDB, standardizes types and column names, extracts `sched_dep_hour`, fills missing delay-cause minutes with `0.0`, separates cancelled and diverted flights into `data/processed/flights_cancelled_diverted.parquet`, and saves `6,901,247` completed flights to `data/processed/flights_clean.parquet`.
3. **SQL Exploration (`src/queries.sql` & `notebooks/01_sql_analysis.ipynb`):** Aggregates delay rates (`arr_delay >= 15`) across 7 dimensions and exports clean summary CSVs to `data/processed/` for Power BI and visualization.
4. **Visualization (`notebooks/02_charts.ipynb`):** Produces labeled charts saved to `reports/figures/` with a one-line takeaway under each chart.
5. **Pre-Departure Modeling (`src/train_model.py` & `notebooks/03_model.ipynb`):**
   - **Target:** `delayed = 1` if `arr_delay >= 15` minutes, else `0`.
   - **Leakage Prevention:** Excludes `dep_delay`, actual departure/arrival times, and delay-cause columns, keeping only `airline`, `origin`, `destination`, `sched_dep_hour`, `day_of_week`, `month`, and `distance`.
   - **Chronological Split:** Trains on earlier months (`2025-10` to `2026-06`, `5,131,411` rows) and evaluates on later months (`2026-07` to `2026-09`, `1,769,836` rows).
   - **Models:** Compares a **Logistic Regression** baseline (`OneHotEncoder` + `StandardScaler`) against **HistGradientBoosting** (`TargetEncoder` on carrier/airports), both using `class_weight="balanced"`.

---

## 4. Key Findings

### Delays Build Throughout the Day
Early morning departures at `05:00` (`8.47%`) and `06:00` (`10.05%`) are the most punctual; delay rates climb steadily to `33.49%`–`33.50%` by `19:00`–`20:00` as earlier disruptions cascade down aircraft rotations.

![Arrival Delay Rate by Scheduled Departure Hour](reports/figures/03_delay_by_hour.png)

### Late Aircraft & Carrier Issues Dominate Delay Causes
Knock-on **Late Aircraft** (`40.06%`) and **Carrier** (`32.56%`) issues account for nearly three-quarters of all arrival delay minutes, followed by **NAS / Airspace Traffic** (`21.29%`), **Weather** (`5.95%`), and **Security** (`0.14%`).

![Share of Delay Causes](reports/figures/06_delay_causes_share.png)

### Airline, Hub, Calendar & Route Patterns
- **Airlines:** `NK` (`30.30%`), `B6` (`29.07%`), and `F9` (`27.55%`) had the highest delay rates; `MQ` (`19.33%`), `DL` (`19.35%`), and `AS` (`20.40%`) had the lowest.
- **Top 20 Busiest Origin Airports:** `ORD` (`30.12%`), `LGA` (`28.77%`), and `DCA` (`28.21%`) led delays, while `SLC` (`16.12%`) was the lowest.
- **Weekday & Month:** Midweek flights on `Wed` (`19.17%`) and `Tue` (`19.28%`) were most reliable vs. `Sun` (`27.72%`). Summer (`2026-07` at `28.34%`, `2026-08` at `26.87%`) and `2025-12` (`26.77%`) saw seasonal peaks, while `2026-02` (`19.76%`) was lowest.
- **Worst Routes (≥ 500 flights):** `MDW-SFO` (`58.74%`, `538` flights), `PHL-DCA` (`47.88%`, `708` flights), and `STL-SFO` (`45.69%`, `742` flights) topped the list, with inbound `SFO` corridors heavily represented.

| Airlines | Top 20 Busiest Origins |
| :---: | :---: |
| ![Delay Rate by Airline](reports/figures/01_delay_by_airline.png) | ![Delay Rate by Origin](reports/figures/02_delay_by_origin_top20.png) |

| Weekday | Monthly Trend |
| :---: | :---: |
| ![Delay Rate by Weekday](reports/figures/04_delay_by_weekday.png) | ![Delay Rate by Month](reports/figures/05_delay_by_month.png) |

![Top 15 Worst Routes](reports/figures/07_worst_routes_top15.png)

---

## 5. Model Results

Evaluated chronologically on **1,769,836** held-out flights (`Jul–Sep 2026`, `26.10%` delayed):

| Model | ROC-AUC | Precision | Recall | Confusion Matrix `[TN, FP; FN, TP]` |
| :--- | :---: | :---: | :---: | :--- |
| Logistic Regression (Baseline) | `0.6877` | `0.3772` | `0.6731` | `[[794,498, 513,408], [151,027, 310,903]]` |
| **HistGradientBoosting** | **`0.7026`** | **`0.3895`** | **`0.6764`** | `[[818,176, 489,730], [149,477, 312,453]]` |

- **Scheduled departure hour (`sched_dep_hour`)** is the strongest pre-departure signal (`0.1396` ROC-AUC drop when shuffled), followed by `airline` (`0.0231`), `destination` (`0.0215`), and `origin` (`0.0145`).
- The trained pipeline is saved at `models/delay_model.joblib` (`1.40 MB`).

| Confusion Matrix | Permutation Feature Importance |
| :---: | :---: |
| ![Confusion Matrix](reports/figures/08_model_confusion_matrix.png) | ![Feature Importance](reports/figures/09_model_feature_importance.png) |

---

## 6. Limitations

- **US domestic data only:** The BTS Reporting Carrier dataset covers US domestic flights by reporting carriers and does not generalize to international routes or non-reporting regional/charter operators.
- **No weather data:** Real-time or forecasted origin/destination weather (storms, wind, visibility) is not included, which limits accuracy on weather-driven disruptions.
- **Pre-departure features only:** Excluding departure delay, inbound aircraft status, and air-traffic flow controls prevents leakage, which naturally caps predictive ceiling (`ROC-AUC ≈ 0.70`) compared to day-of-operation models.
- **Single-year seasonal split:** Using 12 months (`Oct 2025 – Sep 2026`) with a chronological split means the test months (`Jul–Sep`) were unseen during `Oct–Jun` training.

---

## 7. How to Run

### 1. Set up environment
```bash
git clone <your-repo-url>
cd flight-delay-analysis

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the data & modeling pipeline
```bash
# 1. Download & unzip the 12 most recent BTS monthly files into data/raw/
python src/download.py

# 2. Clean with DuckDB and export Parquet files into data/processed/
python src/clean.py

# 3. Train & evaluate models, export metrics/plots, and save models/delay_model.joblib
python src/train_model.py
```

### 3. Open the notebooks (optional Power BI CSVs & charts)
Run the notebooks in order using Jupyter or VS Code:
1. `notebooks/01_sql_analysis.ipynb` — runs `src/queries.sql` and exports 7 summary CSVs to `data/processed/` (ready to load into Power BI Desktop)
2. `notebooks/02_charts.ipynb` — generates charts in `reports/figures/`
3. `notebooks/03_model.ipynb` — inspects model metrics, plots, and sample predictions

---

## 8. Future Improvements

- **Add historical weather data:** Join hourly NOAA/METAR airport weather forecasts (wind, precipitation, visibility) by airport and scheduled hour.
- **Engineer schedule congestion & aircraft rotation features:** Compute scheduled departures per airport-hour and tail-number turnaround buffers without leaking post-departure information.
- **Multi-year seasonality:** Expand to 24–36 months so summer/holiday seasonal patterns appear in both training and validation splits.
- **Probability calibration & threshold tuning:** Calibrate predicted probabilities and let travelers or dispatchers tune precision/recall thresholds by risk tolerance.

---

## Project Structure

```text
flight-delay-analysis/
├── data/
│   ├── raw/                        # Monthly BTS CSVs (gitignored)
│   └── processed/                  # Cleaned Parquet & summary CSVs (gitignored)
├── models/
│   └── delay_model.joblib          # Trained HistGradientBoosting pipeline
├── notebooks/
│   ├── 01_sql_analysis.ipynb       # DuckDB SQL analysis & Power BI CSV exports
│   ├── 02_charts.ipynb             # Matplotlib/Seaborn charts with insights
│   └── 03_model.ipynb              # Pre-departure delay model evaluation
├── reports/
│   └── figures/                    # Saved PNG charts (01–09)
├── src/
│   ├── download.py                 # BTS PREZIP downloader
│   ├── clean.py                    # DuckDB cleaning -> Parquet
│   ├── queries.sql                 # Analytical DuckDB SQL queries
│   └── train_model.py              # Baseline & HistGradientBoosting training
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```
