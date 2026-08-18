# 🏠 Real Estate Price Prediction — Assignment 3 (ML)

A Machine Learning project that predicts **house price per unit area** using the Real Estate dataset and **Linear Regression**.

---

## 📁 Project Structure

```
Assignment_3_ML/
├── car_dekho.ipynb       # Main Jupyter Notebook (Real Estate ML pipeline)
├── Real estate.csv       # Dataset used for training and evaluation
└── README.md             # Project documentation (this file)
```

---

## 📊 Dataset — `Real estate.csv`

| Column | Renamed | Description |
|--------|---------|-------------|
| `No` | — | Row index (dropped during preprocessing) |
| `X1 transaction date` | `transaction_date` | Date of the transaction (e.g., 2013.25) |
| `X2 house age` | `house_age` | Age of the house in years |
| `X3 distance to the nearest MRT station` | `distance_to_mrt` | Distance to nearest MRT station (meters) |
| `X4 number of convenience stores` | `num_convenience_stores` | Number of nearby convenience stores |
| `X5 latitude` | `latitude` | Geographic latitude |
| `X6 longitude` | `longitude` | Geographic longitude |
| `Y house price of unit area` | `price_per_unit_area` | **Target variable** — Price per unit area |

- **Total rows:** 414
- **Missing values:** 0
- **Duplicates:** 0

---

## 🔄 ML Pipeline (Notebook)

1. **Load Dataset** — Load `Real estate.csv` using pandas
2. **Rename Columns** — Use short, clean column names
3. **Exploratory Data Analysis (EDA)**
   - Price distribution (histogram)
   - House age vs. price (scatter plot)
   - Distance to MRT vs. price (scatter plot)
   - Convenience stores vs. price (box plot)
   - Correlation heatmap
   - Transaction date vs. price
4. **Outlier Removal** — IQR method on `price_per_unit_area` and `distance_to_mrt`
5. **Feature Engineering** — Log-transform of `distance_to_mrt` → `log_distance_to_mrt`
6. **Train/Test Split** — 80% train / 20% test (`random_state=42`)
7. **Model Training** — `LinearRegression` from scikit-learn
8. **Evaluation** — R², RMSE, MAE
9. **Visualization** — Actual vs. Predicted plot + Residual plot

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Train R² | **0.7047** |
| Test R²  | **0.5242** |
| Test RMSE | **8.1053** |
| Test MAE  | **5.8796** |

### Feature Coefficients

| Feature | Coefficient |
|---------|-------------|
| latitude | +365.54 |
| longitude | +86.19 |
| transaction_date | +5.53 |
| num_convenience_stores | +0.45 |
| house_age | −0.26 |
| log_distance_to_mrt | −6.42 |

> **Key insight:** Properties closer to an MRT station and with more nearby convenience stores tend to have higher prices.

---

## 🛠️ Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

Install all dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

---

## ▶️ How to Run

1. Clone/download the project folder
2. Open terminal and navigate to the project directory:
   ```bash
   cd /path/to/Assignment_3_ML
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook car_dekho.ipynb
   ```
4. Run all cells: **Kernel → Restart & Run All**

---

## 👤 Author

- **Roll Number:** 113  
- **Assignment:** 3 — Machine Learning  
- **Dataset:** Real Estate (Taiwan housing market)
