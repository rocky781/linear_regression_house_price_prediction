"""
Linear Regression - E-commerce Customer Spending Prediction
This project uses linear regression to predict how much customers will spend annually
based on their app/website usage and membership duration.

Dataset: Ecommerce Customers
Source: Kaggle
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set the visual style for plots
sns.set_style("whitegrid")

print("Linear Regression Project - E-commerce Customer Analysis")
print("=" * 60)

# ============================================================================
# STEP 1: LOAD AND EXPLORE THE DATA
# ============================================================================

# Load the customer dataset
data_path = "Ecommerce Customers"
customers = pd.read_csv(data_path)

# Display first few rows to understand the data structure
print("\n--- First 5 rows of the dataset ---")
print(customers.head())

# Display column names
print("\n--- Column Names ---")
print(customers.columns.tolist())

# Display basic information about the dataset
print("\n--- Dataset Info ---")
print(customers.info())

# Display statistical summary of numerical columns
print("\n--- Statistical Summary ---")
print(customers.describe())

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

# Analyze relationship between Time on Website and Yearly Amount Spent
print("\n--- EDA: Time on Website vs Yearly Amount Spent ---")
sns.jointplot(x='Time on Website', y='Yearly Amount Spent', data=customers, alpha=0.5)
plt.title("Time on Website vs Yearly Amount Spent")
plt.tight_layout()
plt.savefig('website_vs_spending.png')
plt.close()
print("Saved: website_vs_spending.png")

# Analyze relationship between Time on App and Yearly Amount Spent
print("\n--- EDA: Time on App vs Yearly Amount Spent ---")
sns.jointplot(x='Time on App', y='Yearly Amount Spent', data=customers, alpha=0.5)
plt.title("Time on App vs Yearly Amount Spent")
plt.tight_layout()
plt.savefig('app_vs_spending.png')
plt.close()
print("Saved: app_vs_spending.png")

# Create pairplot for all numerical variables
print("\n--- EDA: Pairplot of all variables ---")
sns.pairplot(customers, kind='scatter', plot_kws={'alpha':0.4}, diag_kws={'alpha':0.55, 'bins':40})
plt.suptitle("Pairplot of All Variables", y=1.02)
plt.tight_layout()
plt.savefig('pairplot.png')
plt.close()
print("Saved: pairplot.png")

# Analyze relationship between Length of Membership and Yearly Amount Spent
print("\n--- EDA: Length of Membership vs Yearly Amount Spent ---")
sns.lmplot(x='Length of Membership', y='Yearly Amount Spent', data=customers, scatter_kws={'alpha':0.3})
plt.title("Length of Membership vs Yearly Amount Spent")
plt.tight_layout()
plt.savefig('membership_vs_spending.png')
plt.close()
print("Saved: membership_vs_spending.png")

# ============================================================================
# STEP 3: PREPARE DATA FOR MODELING
# ============================================================================

from sklearn.model_selection import train_test_split

# Define features (X) and target (y)
# Features: Avg. Session Length, Time on App, Time on Website, Length of Membership
# Target: Yearly Amount Spent
X = customers[['Avg. Session Length', 'Time on App', 'Time on Website', 'Length of Membership']]
y = customers['Yearly Amount Spent']

print("\n--- Features (X) ---")
print(X.head())

print("\n--- Target (y) ---")
print(y.head())

# Split data into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"\nTraining set size: {len(X_train)} samples")
print(f"Testing set size: {len(X_test)} samples")

# ============================================================================
# STEP 4: TRAIN LINEAR REGRESSION MODEL
# ============================================================================

from sklearn.linear_model import LinearRegression

# Create and train the linear regression model
lm = LinearRegression()
lm.fit(X_train, y_train)

print("\n--- Model Training Complete ---")
print(f"Intercept: {lm.intercept_:.4f}")
print("\nCoefficients:")
for feature, coef in zip(X.columns, lm.coef_):
    print(f"  {feature}: {coef:.4f}")

# Display coefficients in a DataFrame
coef_df = pd.DataFrame(lm.coef_, X.columns, columns=['Coefficient'])
print("\n--- Coefficient Summary ---")
print(coef_df)

# Calculate R-squared score
r_squared = lm.score(X, y)
print(f"\nR-squared (full dataset): {r_squared:.4f}")

# ============================================================================
# STEP 5: MAKE PREDICTIONS AND EVALUATE MODEL
# ============================================================================

from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

# Make predictions on test data
predictions = lm.predict(X_test)

print("\n--- Predictions vs Actual Values ---")
print("First 10 predictions:")
for i in range(min(10, len(predictions))):
    print(f"  Actual: ${y_test.iloc[i]:.2f}, Predicted: ${predictions[i]:.2f}, Diff: ${abs(y_test.iloc[i] - predictions[i]):.2f}")

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = math.sqrt(mse)

print("\n--- Model Evaluation Metrics ---")
print(f"Mean Absolute Error (MAE): ${mae:.2f}")
print(f"Mean Squared Error (MSE): ${mse:.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")

# Visualize predictions vs actual values
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=predictions)
plt.xlabel("Actual Yearly Amount Spent ($)")
plt.ylabel("Predicted Yearly Amount Spent ($)")
plt.title("Actual vs Predicted Yearly Amount Spent")
plt.tight_layout()
plt.savefig('predictions_vs_actual.png')
plt.close()
print("\nSaved: predictions_vs_actual.png")

# ============================================================================
# STEP 6: RESIDUAL ANALYSIS
# ============================================================================

# Calculate residuals (difference between actual and predicted values)
residuals = y_test - predictions

# Plot distribution of residuals
plt.figure(figsize=(10, 6))
sns.histplot(residuals, bins=30, kde=True)
plt.xlabel("Residuals ($)")
plt.title("Distribution of Residuals")
plt.tight_layout()
plt.savefig('residuals_distribution.png')
plt.close()
print("Saved: residuals_distribution.png")

# ============================================================================
# STEP 7: CONCLUSION AND BUSINESS INSIGHTS
# ============================================================================

print("\n" + "=" * 60)
print("CONCLUSION AND BUSINESS INSIGHTS")
print("=" * 60)

print("\n1. MODEL PERFORMANCE:")
print(f"   - R-squared: {r_squared:.4f} (explains {r_squared*100:.1f}% of variance)")
print(f"   - RMSE: ${rmse:.2f}")

print("\n2. KEY FINDINGS (Coefficient Analysis):")
sorted_coefs = sorted(zip(X.columns, lm.coef_), key=lambda x: abs(x[1]), reverse=True)
for feature, coef in sorted_coefs:
    impact = "increases" if coef > 0 else "decreases"
    print(f"   - {feature}: For each unit increase, spending {impact} by ${abs(coef):.2f}")

print("\n3. BUSINESS RECOMMENDATIONS:")
print("   - Focus on mobile app improvements (higher ROI)")
print("   - Prioritize customer retention (membership duration matters most)")
print("   - Website needs improvement or may not be worth investment")

print("\n4. PREDICTION EXAMPLE:")
# Example prediction for a new customer
new_customer = [[35, 15, 38, 4]]  # [Avg Session, Time on App, Time on Website, Membership Years]
predicted_spending = lm.predict(new_customer)[0]
print(f"   For a customer with: Avg Session=35, App Time=15, Website Time=38, Membership=4 years")
print(f"   Predicted yearly spending: ${predicted_spending:.2f}")

print("\n" + "=" * 60)
print("Project Complete!")
print("=" * 60)
