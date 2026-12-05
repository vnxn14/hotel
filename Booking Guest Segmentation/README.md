# Hotel Booking & Guest Segmentation System — Fixed Edition

An interactive Streamlit application for hotel Booking and Guest segmentation using four unsupervised clustering algorithms.

## Main navigation

1. **Segmentation** has separate Booking and Guest pages. Choose an algorithm, review the default attributes and run clustering. Both pages start at four clusters and accept any K from two up to the processed record count minus one. Model fitting uses up to 8,000 records by default and draws more when the requested K needs them. The random seed is 42. Results include a scatter plot, cluster profiles and evaluation metrics.
2. **Model Comparison & Reporting** compares the four algorithms for Booking, Guest or both. Set K below the comparison sample size. The page includes evaluation metrics, sampling stability, cluster interpretations and a downloadable TXT summary.

## Booking and Guest cluster profiles

| Page | Default inputs | Example cluster names |
| --- | --- | --- |
| Booking | Lead time, average daily rate, and arrival season | Spring Bookings, Summer Bookings, Autumn Bookings, Winter Bookings |
| Guest | Party composition, total stay nights, and average daily rate | Solo Adult Stays, Two-Adult Stays, Parties with Children, Adult Group Stays |

The examples are profile names based on the measurements of each fitted cluster. The app calculates each cluster's observed cancellation rate when valid `is_canceled` outcomes are available. The training features exclude that outcome. Numeric fields are standardized. K-Means, GMM and Agglomerative Clustering use one-hot encoded categories, and K-Prototypes combines numeric and categorical inputs directly.

The Booking defaults emphasize arrival season and the Guest defaults emphasize party composition. The weights for standardized numerical inputs are 0.45 and 0.28 respectively. Both scatter plots use t-SNE with up to 1,600 sampled records and mark the mean position of each plotted cluster. Cluster quality is calculated in the model feature space.

## Setup (Windows / VS Code)

Use Python 3.10–3.12. Open a terminal in this folder and run:

```bash
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If `py` is unavailable, use `python` to create the virtual environment. Make sure VS Code uses the `.venv` interpreter.

## Dataset

The app starts on Segmentation and automatically loads `data/hotel_bookings.csv`. It applies the hotel-main cleaning rules, removes exact duplicates and derives features before clustering. Model Comparison & Reporting includes the cleaning summary. To use a different dataset, replace the bundled CSV with a compatible file at the same path.

## Important methodological notes

- This project uses **unsupervised learning only**; clustering metrics are internal evaluation measures, not prediction accuracy.
- Numeric model matrices use float64 for improved GMM numerical stability. Categorical missing values are converted to the explicit `Unknown` category before string conversion.
- Agglomerative Clustering has no native `predict()` method. Original hierarchical labels are retained for fitted sample rows and used for evaluation. Records outside the fitted sample are assigned to the nearest fitted cluster centroid; this is an approximation and is disclosed in the UI.
- Sampling Stability ARI is calculated by fitting on different training subsets and comparing predictions on a shared holdout set. It is distinct from rerunning a deterministic model on identical records.
- The composite model ranking is a relative weighted percentile score: internal metrics 60% (Silhouette, Davies-Bouldin, Calinski-Harabasz), sampling stability 15%, smallest-cluster share 15%, runtime 10%. The score is not ground-truth accuracy and the weighting should be documented in project reports.
- Smallest-cluster share is a balance indicator, not a rule that every valid cluster must be equally sized. Interpret it alongside cluster profiles and the project's business objective.
- Booking and Guest segmentation are record-level clusters based on the rows in the dataset. Without a unique guest identifier and a defined guest aggregation step, Guest Segmentation should not be described as unique-person-level segmentation.
- K-Prototypes requires the `kmodes` package, included in `requirements.txt`. If it is unavailable, the app reports that model as unavailable instead of silently substituting another algorithm.
- The Booking and Guest scatter plots project the model inputs after clustering and use PCA for very small datasets.

## Fixed Edition changes

See `AUDIT_FIX_REPORT.md` for the list of repairs and the tests that were completed in the build environment.
