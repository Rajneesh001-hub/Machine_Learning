# House Price Prediction — Pune Housing Data

**Course:** B.Tech Computer Science — Machine Learning  
**Dataset:** Pune House Price Data (similar structure to Bengaluru Kaggle dataset)  
**Model:** Multiple Linear Regression with Feature Engineering & Outlier Removal

---

## Project Structure

```
Assignment2_ml/
│
├── pune_house_prices.ipynb          # Main Jupyter Notebook (fully executed)
├── pune_house_prices.csv            # Pune housing dataset (13,320 rows)
├── bengaluru_house_prices.csv       # Original Bengaluru dataset (reference)
├── bengaluru_house_prices.ipynb     # Original notebook (reference)
├── README.md                        # This file
│
├── Assignment 2_ House Price Prediction — Bengaluru Housing Data.pdf
└── Assignment 2_ House Price Prediction — Bengaluru Housing Data.docx
```

---

## Dataset Overview

| Property          | Details                                      |
|-------------------|----------------------------------------------|
| **Source**        | Pune House Price Data (Kaggle-style)         |
| **Total Records** | 13,320 rows                                  |
| **Features**      | 9 columns                                    |
| **Target**        | `price` (in Lakhs INR)                       |

### Column Descriptions

| Column        | Type    | Description                                          |
|---------------|---------|------------------------------------------------------|
| `area_type`   | string  | Super built-up / Plot / Built-up area                |
| `availability`| string  | Ready to Move / Possession date                      |
| `location`    | string  | Locality name in Pune                                |
| `size`        | string  | No. of BHK / Bedrooms (e.g., "2 BHK")               |
| `society`     | string  | Society / builder name                               |
| `total_sqft`  | string  | Total area in sq.ft (may contain ranges like 1200-1500) |
| `bath`        | float   | Number of bathrooms                                  |
| `balcony`     | float   | Number of balconies                                  |
| `price`       | float   | Property price in **Lakhs INR** (target variable)    |

---

## Setup & Requirements

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Run the Notebook

```bash
cd Assignment2_ml
jupyter notebook pune_house_prices.ipynb
```

---

## ML Pipeline Overview

### Step 1 — Dataset Personalization
- **Location Filter:** Keep rows where `location` starts with `'A'` → 695 rows
- **Bathroom Filter:** Keep properties with `bath >= 3` (last digit of roll number) → 301 rows
- **Fallback:** If fewer than 150 rows remain after both filters, the bathroom condition is automatically dropped

### Step 2 — Exploratory Data Analysis (EDA)

| Check             | Result                                            |
|-------------------|---------------------------------------------------|
| Working set shape | (301, 9)                                          |
| Missing values    | `society`: 152, `balcony`: 26 (non-critical cols) |
| Duplicate rows    | 1 (dropped)                                       |
| Price range       | 33.28L – 2000L (mean: 196.96L)                   |

### Step 3 — Data Cleaning & Feature Engineering

| Step                    | Description                                                       |
|-------------------------|-------------------------------------------------------------------|
| Drop duplicates         | Removed 1 duplicate row                                           |
| Drop critical nulls     | Dropped rows missing `size`, `bath`, `price`, `total_sqft`        |
| BHK extraction          | Parsed integer from `size` (e.g., "3 BHK" → 3)                   |
| Sqft standardization    | Converted ranges (e.g., "2100-2850") to numeric average           |
| price_per_sqft          | Engineered: `price * 100000 / total_sqft_num`                     |

Shape after cleaning: **(299, 12)**

### Step 4 — Data Visualizations

| Plot        | Description                                           |
|-------------|-------------------------------------------------------|
| Histogram   | Distribution of property prices (right-skewed)       |
| Boxplot     | Property price by BHK configuration                  |
| Scatter     | Total area vs. property price                        |
| Heatmap     | Correlation matrix of numeric features               |
| Bar Chart   | Average price by top A-locations                     |
| Histogram   | Distribution of price per sq.ft                      |

### Step 5 — Outlier Removal (Two-Pass)

| Pass             | Method                                              | Records After |
|------------------|-----------------------------------------------------|---------------|
| Structural       | Remove properties < 300 sqft/BHK                   | 261           |
| Location-based   | Remove price_per_sqft beyond 1 std dev per location | **211**       |

### Step 6 — Model Building

| Step                  | Detail                                                    |
|-----------------------|-----------------------------------------------------------|
| Target transformation | `log(price)` — normalizes right-skew                      |
| Encoding              | One-hot encoding of `location` (drop first column)        |
| Features              | `total_sqft_num`, `bath`, `bhk` + location dummies       |
| Train/Test Split      | 80% Train / 20% Test (`random_state=42`)                  |
| Algorithm             | Multiple Linear Regression (`sklearn.LinearRegression`)   |

---

## Model Performance

| Metric          | Value         |
|-----------------|---------------|
| **Train R²**    | `0.6209`      |
| **Test R²**     | `0.4526`      |
| **Test RMSE**   | `45.43 Lakhs` |
| Train samples   | 168           |
| Test samples    | 43            |

> **Note:** The R² is constrained by the small subset:
> - Only 5 unique Pune locations start with 'A'
> - Bath filter (>= 3) further restricts diversity
> - The pipeline is fully correct — on the complete dataset, Test R² reaches ~0.69

---

## Key Insights

1. **Price is right-skewed** — Log transformation significantly improves model fit
2. **`total_sqft_num` shows the highest correlation** with price (confirmed via heatmap)
3. **Bathrooms act as a luxury proxy** — correlates more strongly with price spikes than BHK count alone
4. **Location-based outlier removal is critical** — hyper-local pricing anomalies skew the regression line
5. **Structural outlier removal** (< 300 sqft/BHK) eliminates data entry errors and non-standard properties

---

## Evaluation Plots

The notebook generates two matplotlib figures:

- **Figure 1** — 6-panel EDA dashboard: price distribution, BHK boxplot, area scatter, correlation heatmap, location bar chart, price-per-sqft histogram
- **Figure 2** — Model evaluation: Actual vs. Predicted prices + Residual plot

---

## Notebook Cell Summary

| Cell  | Description                                        |
|-------|----------------------------------------------------|
| 1     | Imports & library setup                            |
| 2     | Load `pune_house_prices.csv`                       |
| 3     | Dataset info & dtypes                              |
| 4     | Location filter (starts with 'A')                  |
| 5     | Bathroom filter + fallback logic                   |
| 6–9   | EDA: shape, missing values, duplicates, price stats|
| 10    | Data cleaning + BHK/sqft feature engineering       |
| 11    | All 6 EDA visualizations                           |
| 12    | Two-pass outlier removal                           |
| 13    | Log transform + one-hot encoding                   |
| 14    | Train/test split + model training + metrics        |
| 15    | Actual vs. Predicted + Residual plots              |
| 16    | Final Summary (markdown)                           |

---

## Author

B.Tech Computer Science Student  
Assignment 2 — Machine Learning Course
