# Exploratory Data Analysis (EDA) — Titanic Dataset

## Overview
This project performs a complete Exploratory Data Analysis (EDA) on the classic **Titanic dataset** using Python (`pandas`, `seaborn`, and `matplotlib`). The objective is to inspect data quality, analyze univariate and multivariate feature distributions, detect outliers, and identify key factors influencing passenger survival.

---

## Project Structure
```text
├── exploaratory_data_analysis.py   # Main Python script executing the EDA workflow
├── eda_findings.md                 # Auto-generated summary of key quantitative findings
├── 1_numeric_histograms.png        # Distribution & KDE plots for numeric features
├── 2_numeric_boxplots.png          # Boxplots highlighting skewness and outliers
├── 3_categorical_survival.png      # Survival breakdown by sex, class, embarkation, and alone status
├── 4_correlation_heatmap.png       # Correlation matrix across numeric features
├── 5_pairplot_survival.png         # Multivariate pairplot grouped by survival outcome
└── README.md                       # Project documentation
```

---

## Key EDA Steps Performed
1. **Data Inspection & Missing Value Profiling:** Evaluated dataset structure (`891` rows, `15` columns), data types, and missing value percentages across features.
2. **Summary Statistics & Skewness:** Computed central tendencies (mean, median), dispersion, and skewness for numeric attributes (`age`, `fare`, `sibsp`, `parch`), alongside frequency summaries for categorical variables.
3. **Univariate Analysis:** Visualized numeric distributions with histograms/KDE curves and identified extreme values using boxplots.
4. **Categorical Survival Analysis:** Compared survival counts and exact survival rates across gender (`sex`), passenger class (`pclass`), port of embarkation (`embarked`), and solo travel status (`alone`).
5. **Multivariate & Correlation Analysis:** Generated a Pearson correlation heatmap and a survival-colored pairplot to examine feature relationships.

---

## Summary of Key Findings
* **Missing Data:** `deck` is missing ~77.2% of values (best dropped during preprocessing), `age` is missing ~19.9% (suitable for median imputation), and `embarked` / `embark_town` each have 2 missing entries.
* **Survival Disparity:**
  * **Gender Gap:** Females survived at **74.2%** compared to **18.9%** for males.
  * **Class Gap:** 1st-class passengers had a **63.0%** survival rate, whereas 3rd-class passengers survived at **24.2%**.
* **Skewness & Outliers:** Ticket `fare` is heavily right-skewed (skewness $\approx 4.79$) with extreme outliers up to `512.33`, while `age` shows mild right skewness with a median of `28.0` years.
* **Feature Correlations:** `pclass` exhibits the strongest negative correlation with survival (`-0.34`), while `fare` correlates positively with survival (`+0.26`) and strongly negatively with `pclass` (`-0.55`).

---

## Visualizations

### 1. Numeric Distributions & Outliers
| Distributions (Histograms + KDE) | Outlier Detection (Boxplots) |
| :---: | :---: |
| ![Numeric Histograms](1_numeric_histograms.png) | ![Numeric Boxplots](2_numeric_boxplots.png) |

### 2. Categorical Survival Breakdown
![Categorical Survival](3_categorical_survival.png)

### 3. Correlation Heatmap & Pairplot
| Correlation Matrix | Survival Pairplot |
| :---: | :---: |
| ![Correlation Heatmap](4_correlation_heatmap.png) | ![Pairplot Survival](5_pairplot_survival.png) |

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install pandas seaborn matplotlib
   ```

2. **Execute the script:**
   ```bash
   python3 exploaratory_data_analysis.py
   ```
   Running the script prints summary tables to the console, exports all five `.png` visualizations to the current directory, and writes the automated findings to `eda_findings.md`.
