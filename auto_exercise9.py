import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 50)
print("LOADING AND CLEANING DATA")
print("=" * 50)

url = "https://raw.githubusercontent.com/JWarmenhoven/ISLR-python/master/Notebooks/Data/Auto.csv"
auto = pd.read_csv(url)

auto = auto[auto['horsepower'] != '?']
auto['horsepower'] = auto['horsepower'].astype(int)

print(f"Dataset shape: {auto.shape}")
print(auto.head())

#Question (a)
print("\n" + "=" * 50)
print("QUESTION (a) - Data Types")
print("=" * 50)
print(auto.dtypes)
print("\nQuantitative predictors: mpg, cylinders, displacement, horsepower, weight, acceleration, year, origin")
print("Qualitative predictors: name")

#Question (b)
print("\n" + "=" * 50)
print("QUESTION (b) - Range of each quantitative predictor")
print("=" * 50)

quant_cols = ['mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'year', 'origin']

for col in quant_cols:
    range_val = auto[col].max() - auto[col].min()
    print(f"{col:15} Range: {range_val}")

#Question (c)
print("\n" + "=" * 50)
print("QUESTION (c) - Mean and Standard Deviation")
print("=" * 50)

for col in quant_cols:
    mean_val = auto[col].mean()
    std_val = auto[col].std()
    print(f"{col:15} Mean: {mean_val:.2f}, Std: {std_val:.2f}")

#Question (d)
print("\n" + "=" * 50)
print("QUESTION (d) - After removing observations 10-85")
print("=" * 50)

auto_subset = auto.drop(auto.index[9:85])
print(f"Original size: {len(auto)}")
print(f"Subset size: {len(auto_subset)}")

for col in quant_cols:
    range_val = auto_subset[col].max() - auto_subset[col].min()
    mean_val = auto_subset[col].mean()
    std_val = auto_subset[col].std()
    print(f"{col:15} Range: {range_val}, Mean: {mean_val:.2f}, Std: {std_val:.2f}")

#Question (e)
print("\n" + "=" * 50)
print("QUESTION (e) - Generating Plots")
print("=" * 50)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

predictors = ['weight', 'horsepower', 'displacement', 'cylinders', 'year', 'acceleration']

for i, pred in enumerate(predictors):
    axes[i].scatter(auto[pred], auto['mpg'], alpha=0.5)
    axes[i].set_xlabel(pred)
    axes[i].set_ylabel('mpg')
    axes[i].set_title(f'MPG vs {pred}')

plt.suptitle('Scatterplots: MPG vs Various Predictors', fontsize=16)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 8))
correlation_matrix = auto[quant_cols].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Heatmap of Quantitative Predictors')
plt.tight_layout()
plt.show()

sns.pairplot(auto[quant_cols])
plt.show()

#Question (f)
print("\n" + "=" * 50)
print("QUESTION (f) - Which variables are useful for predicting MPG?")
print("=" * 50)

print("\nCorrelation with MPG:")
corr_with_mpg = auto[quant_cols].corr()['mpg'].sort_values(ascending=False)
print(corr_with_mpg)

print("\n" + "-" * 50)
print("CONCLUSIONS:")
print("-" * 50)
print("Most useful predictors (strong correlation with mpg):")
print("  1. weight (strong negative correlation)")
print("  2. horsepower (strong negative correlation)")
print("  3. displacement (strong negative correlation)")
print("  4. cylinders (moderate negative correlation)")
print("  5. year (moderate positive correlation)")
print("\nLess useful predictors (weak correlation):")
print("  - acceleration (weak positive correlation)")
print("  - origin (very weak correlation)")