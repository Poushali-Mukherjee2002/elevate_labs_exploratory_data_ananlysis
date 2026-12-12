# Key Findings from Titanic EDA

1. **Missing Data:**
   - `deck` has the highest missingness (77.2%) and should likely be dropped.
   - `age` is missing 19.9% of values (suitable for median imputation).
   - `embarked` and `embark_town` each have 2 missing entries.

2. **Survival Disparity:**
   - **Gender gap:** Females survived at 74.2% vs. males at 18.9%.
   - **Class gap:** 1st-class passengers survived at 63.0% vs. 3rd-class at 24.2%.

3. **Distributions & Outliers:**
   - `fare` is heavily right-skewed (skew = 4.79) with extreme outliers up to 512.33.
   - `age` has a median of 28.0 years with mild right skewness.

4. **Feature Relationships:**
   - `pclass` has the strongest negative correlation with survival (-0.34).
   - `fare` has a positive correlation with survival (0.26) and a strong negative correlation with `pclass` (-0.55).
