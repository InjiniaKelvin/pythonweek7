# Iris Dataset Analysis
# This script demonstrates data loading, exploration, analysis, and visualization using the Iris dataset.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    print("First five rows:")
    print(df.head())
    print("\nData info:")
    print(df.info())
    print("\nMissing values:")
    print(df.isnull().sum())
except Exception as e:
    print(f"Error loading dataset: {e}")

# Clean the dataset (if any missing values)
df_clean = df.dropna()

# Task 2: Basic Data Analysis
print("\nBasic statistics:")
print(df_clean.describe())

print("\nGroup by species and compute mean of numerical columns:")
grouped = df_clean.groupby('target').mean()
print(grouped)

# Task 3: Data Visualization
species_names = iris.target_names

# Line chart: Petal length across samples (simulating time-series)
plt.figure(figsize=(10,4))
plt.plot(df_clean.index, df_clean['petal length (cm)'], label='Petal Length')
plt.title('Petal Length Across Samples')
plt.xlabel('Sample Index')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.show()

# Bar chart: Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x=species_names, y=grouped['petal length (cm)'])
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show()

# Histogram: Distribution of sepal width
plt.figure(figsize=(8,5))
sns.histplot(df_clean['sepal width (cm)'], bins=20, kde=True)
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# Scatter plot: Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='target', data=df_clean, palette='Set1')
plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species', labels=species_names)
plt.show()

# Findings
print("\nFindings:")
print("- The Iris dataset is clean and well-structured.")
print("- Distinct patterns are visible between species, especially in petal measurements.")
print("- Visualizations help in understanding the distribution and relationships in the data.")
