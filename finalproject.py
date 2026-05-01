# import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# load dataset

file_path = "2018 County Health Rankings Data.xls"

df = pd.read_excel(file_path)

print("Dataset Loaded Successfully!")
print("\nFirst 5 Rows:")
print(df.head())

print("\nColumns in Dataset:")
print(df.columns.tolist())

# select variables

"""
IMPORTANT:
Because different Excel versions may have slightly different
column names, please check the exact column names printed above.

If needed, replace the column names below with the exact names
from your file.
"""

selected_columns = [
    'Premature death',          
    'Adult smoking',
    'Adult obesity',
    'Physical inactivity',
    'Excessive drinking',
    'Unemployment',
    'Children in poverty',
    'Income inequality',
    'Air pollution - particulate matter',
    'Violent crime',
    'Uninsured adults'
]

data = df[selected_columns].copy()

print("\nSelected Data Preview:")
print(data.head())

# handles missing values

imputer = SimpleImputer(strategy='mean')

data_imputed = pd.DataFrame(
    imputer.fit_transform(data),
    columns=selected_columns
)

print("\nMissing values handled successfully!")

# defining x and y

X = data_imputed.drop('Premature death', axis=1)
y = data_imputed['Premature death']

# train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain-Test Split Completed!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# Model 1:Multiple Linear Regression


lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
mae_lr = mean_absolute_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("\n==============================")
print("Multiple Linear Regression")
print("==============================")
print(f"RMSE: {rmse_lr:.4f}")
print(f"MAE : {mae_lr:.4f}")
print(f"R²  : {r2_lr:.4f}")

# Model 2: Random Forest Regression

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("\n==============================")
print("Random Forest Regression")
print("==============================")
print(f"RMSE: {rmse_rf:.4f}")
print(f"MAE : {mae_rf:.4f}")
print(f"R²  : {r2_rf:.4f}")

# compare results

results = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest Regression'],
    'RMSE': [rmse_lr, rmse_rf],
    'MAE': [mae_lr, mae_rf],
    'R2 Score': [r2_lr, r2_rf]
})

print("\n==============================")
print("Model Comparison")
print("==============================")
print(results)

# Feature Importance: Random Forest

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\n==============================")
print("Feature Importance")
print("==============================")
print(importance)

# plot feature importance

plt.figure(figsize=(10, 6))
plt.barh(
    importance['Feature'],
    importance['Importance']
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Feature Importance (Random Forest)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# save results

results.to_csv("model_results.csv", index=False)
importance.to_csv("feature_importance.csv", index=False)

print("\nFiles saved successfully:")
print("- model_results.csv")
print("- feature_importance.csv")
