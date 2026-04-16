import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

# Set plot style
sns.set(style="whitegrid")

# Load dataset
df = pd.read_csv("Housing.csv")

# Show first 5 rows
print(df.head())

# Dataset info
print(df.info())

# Statistical summary
print(df.describe())

# Categorical columns
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    print(f"\nValue counts for {col}:\n")
    print(df[col].value_counts())

# Numerical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

# Histograms
df[num_cols].hist(figsize=(15, 10), bins=20)
plt.suptitle("Histograms of Numerical Columns")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Boxplots
plt.figure(figsize=(8, 4))
sns.boxplot(x="mainroad", y="price", data=df)
plt.title("Price vs Main Road")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(x="guestroom", y="price", data=df)
plt.title("Price vs Guest Room")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(x="basement", y="price", data=df)
plt.title("Price vs Basement")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(x="hotwaterheating", y="price", data=df)
plt.title("Price vs Hot Water Heating")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(x="airconditioning", y="price", data=df)
plt.title("Price vs Air Conditioning")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(x="prefarea", y="price", data=df)
plt.title("Price vs Preferred Area")
plt.tight_layout()
plt.show()

# T-test for guestroom price comparison
group1 = df[df['guestroom'] == 'yes']['price']
group2 = df[df['guestroom'] == 'no']['price']

t_stat, p_val = stats.ttest_ind(group1, group2)

print(f"T-Test Result:")
print(f"T-Statistic = {t_stat}")
print(f"P-Value = {p_val}")