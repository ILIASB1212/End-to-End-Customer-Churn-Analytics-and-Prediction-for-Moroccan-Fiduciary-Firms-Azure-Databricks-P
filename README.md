# Which fiduciary clients are likely to leave within 90 days?

A Moroccan accounting firm has capacity to review 100 client files. In a historical test on 997 synthetic snapshots, the model ranked 37 of the 123 departures in those 100 places. A random selection would contain about 12 on average. The other 86 departures were outside the shortlist.

**Data** · 6,000 simulated clients, one dated snapshot each, January 2023–July 2026. All amounts are in MAD. No live customer records or Azure connection details are included.

## Start here

- **Existing Databricks workspace** — Import only `notebooks/03_Churn_MLflow.ipynb` and run all cells on Python compute with Spark, MLflow and scikit-learn. Requires read access to `fiduciary.bronze.customer_churn`. It prints a run ID and logs the fitted pipeline as a joblib artifact. No table is replaced.
- **Local reproduction** — In a Python 3.12 virtual environment run `python -m pip install -r requirements.txt` then `python churn.py`. This regenerates metrics and historical scores without Azure or MLflow.
- **Dashboard** — Open `dashboard/Fiduciary-Preview.html` offline. The companion Lakeview JSON uses the Silver and Gold tables. Its four pages cover the overview, financial risk, service and contracts.

## Pipeline and findings

ADLS Gen2 → Bronze CSV snapshot in Delta → Silver data quality → six Gold tables → SQL dashboard. The ML branch reads Bronze to learn preprocessing separately in each training period.

1. The cleaned analytics notebook assumes an existing catalog named `fiduciary` in Unity Catalog. For an empty setup, supply a governed CSV path. It creates missing tables only. It does not refresh existing tables. The original workspace setup cell and all stored outputs have been removed.
2. Exclude 141 rows without response time. In Silver, fill revenue by city and size, growth with employee-weighted group means, satisfaction by city/sector/size mode with the lowest score breaking ties. Flag missingness first. Keep plausible economic extremes. Assess selection bias before reusing these exclusions.
3. 717 of 5,859 clients left (12.24%). Their fees represented 12.94% of sampled fees. Each month contains different clients, so these totals cannot establish recurring portfolio revenue, realized losses or seasonality. Receivables mean money clients owe the firm.
4. Among clients with three or more late payments and at least two complaints in six months, 35 out of 66 left. The retention SQL models outreach under explicit cost assumptions. In the illustrative 30-client pilot, the firm would spend 4,500 MAD. Break-even requires about 2.02 percentage points of extra retention at six months of fully collected incremental contribution. Measure real impact with a controlled pilot.

## Model evaluation

Use 24 snapshot features. Exclude client ID, snapshot date and outcome. Drop rows with missing response time for consistency, then fit numeric imputation, missing indicators, scaling and categorical encoding using training data only. The test assumes all synthetic 90-day labels are complete.

| Period | Purpose | Rows |
|---|---|---:|
| Jan 2023–Dec 2024 | Initial training | 3,127 |
| Apr–Sep 2025 | Model selection | 900 |
| Jan 2023–Sep 2025 | Refit chosen pipeline | 4,423 |
| Jan–Jul 2026 | Final evaluation | 997 |

The gaps allow 90-day outcomes to mature before evaluation. Validation average precision was 0.332 for logistic regression and 0.318 for random forest. Final logistic results were ROC AUC 0.781, average precision 0.344, precision at the top decile 37.0%, recall 30.1% and lift 3.00×. See results/metrics.json. Scores are historical predictions. Use the risk ranking to test outreach, never as proof that a call will prevent churn.

## Azure Databricks run

The notebook completed on Azure Databricks and logged the **fiduciary_churn_90d** experiment run in MLflow. The selected model was logistic regression. The Databricks test results agreed with the local reproduction at the precision shown above. The workspace used scikit-learn 1.6.1 and the local run used 1.8.0. The results directory contains the local reproduction. The workspace run stores its own pipeline and evaluation artifacts.

The 100 highest scores included 37 clients who left and 63 who stayed. Across all 997 test clients, 123 left. This measures the value of ranking a fixed review list. The portfolio covers historical evaluation and experiment tracking. Production serving, scheduled retraining and monitoring are outside its scope.
