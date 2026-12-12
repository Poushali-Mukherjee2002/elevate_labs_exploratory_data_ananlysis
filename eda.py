import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set visual theme
sns.set_theme(style="whitegrid")

# ==========================================
# 1. DATA LOADING & INITIAL INSPECTION
# ==========================================
df = sns.load_dataset("titanic")

print("--- First 5 Rows ---")
print(df.head(), "\n")

print("--- Dataset Info ---")
df.info()
print("\n")

print("--- Missing Values Summary ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    "Missing Count": missing,
    "Percentage (%)": missing_pct.round(2),
})
print(missing_df[missing_df["Missing Count"] > 0], "\n")

# ==========================================
# 2. SUMMARY STATISTICS & SKEWNESS
# ==========================================
print("--- Numeric Summary Statistics ---")
print(df.describe(), "\n")

num_cols = ["age", "fare", "sibsp", "parch"]
print("--- Medians & Skewness ---")
stats_summary = pd.DataFrame(
    {"Median": df[num_cols].median(), "Skewness": df[num_cols].skew().round(2)}
)
print(stats_summary, "\n")

print("--- Categorical Summary ---")
print(df.describe(include=["str", "category", "bool"]), "\n")

# ==========================================
# 3. UNIVARIATE ANALYSIS (NUMERIC FEATURES)
# ==========================================
# Histograms with KDE
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.flatten(), num_cols):
  sns.histplot(data=df, x=col, kde=True, ax=ax, color="steelblue")
  ax.set_title(f"Distribution of {col.capitalize()}")
plt.tight_layout()
plt.savefig("1_numeric_histograms.png", dpi=300, bbox_inches="tight")
plt.close()

# Boxplots for Outlier Detection
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.flatten(), num_cols):
  sns.boxplot(data=df, x=col, ax=ax, color="lightcoral")
  ax.set_title(f"Boxplot of {col.capitalize()}")
plt.tight_layout()
plt.savefig("2_numeric_boxplots.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# 4. CATEGORICAL SURVIVAL ANALYSIS
# ==========================================
cat_cols = ["sex", "pclass", "embarked", "alone"]
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, col in zip(axes.flatten(), cat_cols):
  sns.countplot(data=df, x=col, hue="survived", ax=ax, palette="Set2")
  ax.set_title(f"Survival Count by {col.capitalize()}")
  ax.legend(title="Survived", labels=["No (0)", "Yes (1)"])
plt.tight_layout()
plt.savefig("3_categorical_survival.png", dpi=300, bbox_inches="tight")
plt.close()

# Print exact survival rates by key categories
print("--- Survival Rate by Sex & Class ---")
print(
    df.groupby(["pclass", "sex"], observed=False)["survived"]
    .mean()
    .unstack()
    .round(3),
    "\n",
)

# ==========================================
# 5. MULTIVARIATE & CORRELATION ANALYSIS
# ==========================================
# Correlation Heatmap
plt.figure(figsize=(8, 6))
corr_matrix = df.corr(numeric_only=True)
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Matrix of Numeric Features")
plt.tight_layout()
plt.savefig("4_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

# Pairplot colored by Survival
pairplot_cols = ["survived", "pclass", "age", "fare", "sibsp", "parch"]
pair_fig = sns.pairplot(
    df[pairplot_cols].dropna(), hue="survived", palette="Set1", diag_kind="kde"
)
pair_fig.fig.suptitle("Pairplot of Numeric Features by Survival", y=1.02)
pair_fig.savefig("5_pairplot_survival.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# 6. KEY EDA OBSERVATIONS (DYNAMIC & SAVED)
# ==========================================
female_surv = df[df["sex"] == "female"]["survived"].mean() * 100
male_surv = df[df["sex"] == "male"]["survived"].mean() * 100
class1_surv = df[df["pclass"] == 1]["survived"].mean() * 100
class3_surv = df[df["pclass"] == 3]["survived"].mean() * 100
fare_skew = df["fare"].skew()
max_fare = df["fare"].max()
median_age = df["age"].median()

observations = f"""# Key Findings from Titanic EDA

1. **Missing Data:**
   - `deck` has the highest missingness ({missing_pct['deck']:.1f}%) and should likely be dropped.
   - `age` is missing {missing_pct['age']:.1f}% of values (suitable for median imputation).
   - `embarked` and `embark_town` each have {int(missing['embarked'])} missing entries.

2. **Survival Disparity:**
   - **Gender gap:** Females survived at {female_surv:.1f}% vs. males at {male_surv:.1f}%.
   - **Class gap:** 1st-class passengers survived at {class1_surv:.1f}% vs. 3rd-class at {class3_surv:.1f}%.

3. **Distributions & Outliers:**
   - `fare` is heavily right-skewed (skew = {fare_skew:.2f}) with extreme outliers up to {max_fare:.2f}.
   - `age` has a median of {median_age:.1f} years with mild right skewness.

4. **Feature Relationships:**
   - `pclass` has the strongest negative correlation with survival ({corr_matrix.loc['pclass', 'survived']:.2f}).
   - `fare` has a positive correlation with survival ({corr_matrix.loc['fare', 'survived']:.2f}) and a strong negative correlation with `pclass` ({corr_matrix.loc['fare', 'pclass']:.2f}).
"""

print(observations)

with open("eda_findings.md", "w", encoding="utf-8") as f:
  f.write(observations)

print(
    "All 5 plots and 'eda_findings.md' saved in the current working directory."
)
