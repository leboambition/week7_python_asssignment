# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
try:
    # Load the Iris dataset
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Explore dataset structure
    print("\nDataset info:")
    print(df.info())
    
    # Check for missing values
    print("\nMissing values in each column:")
    print(df.isnull().sum())
    
    # Clean the dataset (though Iris dataset typically has no missing values)
    # For demonstration, we'll show how we would handle missing values
    if df.isnull().sum().sum() > 0:
        print("\nCleaning dataset...")
        # Fill numerical missing values with mean
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())
        
        # Fill categorical missing values with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
    else:
        print("\nNo missing values found. Dataset is clean!")
        
except Exception as e:
    print(f"Error loading dataset: {e}")

# Task 2: Basic Data Analysis
print("\n" + "="*50)
print("BASIC DATA ANALYSIS")
print("="*50)

# Basic statistics
print("\nBasic statistics of numerical columns:")
print(df.describe())

# Group by species and compute mean of numerical columns
print("\nMean values by species:")
species_group = df.groupby('species').mean()
print(species_group)

# Additional analysis: find the species with the largest sepal length
max_sepal_length_species = df.loc[df['sepal length (cm)'].idxmax(), 'species']
print(f"\nThe species with the largest sepal length is: {max_sepal_length_species}")

# Task 3: Data Visualization
print("\n" + "="*50)
print("DATA VISUALIZATION")
print("="*50)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis', fontsize=16, fontweight='bold')

# 1. Line chart showing trends (using index as pseudo-time)
# We'll sort by sepal length to create a meaningful trend
df_sorted = df.sort_values('sepal length (cm)')
axes[0, 0].plot(df_sorted.index, df_sorted['sepal length (cm)'], label='Sepal Length')
axes[0, 0].plot(df_sorted.index, df_sorted['petal length (cm)'], label='Petal Length')
axes[0, 0].set_title('Trend of Sepal and Petal Length (Sorted by Sepal Length)')
axes[0, 0].set_xlabel('Index (Sorted)')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, linestyle='--', alpha=0.7)

# 2. Bar chart showing comparison of numerical values across categories
species_means = df.groupby('species').mean()
x = np.arange(len(species_means.index))
width = 0.35

axes[0, 1].bar(x - width/2, species_means['sepal length (cm)'], width, label='Sepal Length')
axes[0, 1].bar(x + width/2, species_means['petal length (cm)'], width, label='Petal Length')
axes[0, 1].set_title('Average Sepal and Petal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Length (cm)')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(species_means.index)
axes[0, 1].legend()
axes[0, 1].grid(True, linestyle='--', alpha=0.7)

# 3. Histogram of a numerical column
axes[1, 0].hist(df['sepal length (cm)'], bins=15, edgecolor='black', alpha=0.7)
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, linestyle='--', alpha=0.7)

# 4. Scatter plot to visualize relationship between two numerical columns
scatter = axes[1, 1].scatter(df['sepal length (cm)'], df['petal length (cm)'], 
                             c=df['species'].astype('category').cat.codes, 
                             cmap='viridis', alpha=0.7)
axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
# Create legend for species
legend_labels = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
handles, _ = scatter.legend_elements()
axes[1, 1].legend(handles, legend_labels.values(), title="Species")
axes[1, 1].grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

# Additional visualizations with more customization
print("\nAdditional visualizations:")

# Box plot to show distribution by species
plt.figure(figsize=(12, 6))
df.boxplot(column=['sepal length (cm)', 'sepal width (cm)', 
                   'petal length (cm)', 'petal width (cm)'], by='species')
plt.suptitle('')  # Remove automatic subtitle
plt.title('Distribution of Features by Species')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix of Numerical Features')
plt.tight_layout()
plt.show()

# Findings and Observations
print("\n" + "="*50)
print("FINDINGS AND OBSERVATIONS")
print("="*50)
print("1. The dataset contains 150 samples with 4 numerical features and 1 categorical feature (species).")
print("2. There are no missing values in the dataset.")
print("3. Setosa species generally has smaller petals but wider sepals compared to other species.")
print("4. Virginica species has the largest petals on average.")
print("5. There's a strong positive correlation between petal length and petal width.")
print("6. Sepal length and petal length also show a positive correlation.")
print("7. The distribution of sepal length appears to be approximately normal.")
print("8. Each species forms distinct clusters in the feature space, which makes them easily separable.")