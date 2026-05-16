# ============================================
# Student Performance Prediction Project
# ============================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Display Settings
plt.rcParams['figure.figsize'] = (10,6)
sns.set_style("whitegrid")

# ============================================
# Sample Student Dataset
# ============================================

data = {
    'Study_Hours': [2, 5, 3, 8, 6, 1, 7, 4, 9, 5],
    'Attendance': [65, 80, 70, 95, 88, 60, 92, 75, 98, 85],
    'Previous_Scores': [50, 65, 55, 90, 78, 45, 85, 60, 95, 72],
    'Extracurricular': ['Yes', 'No', 'Yes', 'Yes', 'No',
                        'No', 'Yes', 'No', 'Yes', 'Yes'],
    'Internet_Access': ['Yes', 'Yes', 'No', 'Yes', 'Yes',
                        'No', 'Yes', 'Yes', 'Yes', 'No'],
    'Final_Score': [55, 68, 58, 92, 80, 48, 88, 65, 96, 75]
}

# Create DataFrame
df = pd.DataFrame(data)

# ============================================
# Basic Dataset Information
# ============================================

print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

# ============================================
# Missing Values Check
# ============================================

print("\nMissing Values")
print(df.isnull().sum())

# ============================================
# Data Preprocessing
# ============================================

# Convert Categorical Columns into Numerical Values
label_encoder = LabelEncoder()

df['Extracurricular'] = label_encoder.fit_transform(df['Extracurricular'])
df['Internet_Access'] = label_encoder.fit_transform(df['Internet_Access'])

print("\nProcessed Dataset")
print(df.head())

# ============================================
# Exploratory Data Analysis (EDA)
# ============================================

# Correlation Heatmap
plt.figure(figsize=(8,6))

sns.heatmap(df.corr(),
            annot=True,
            cmap='coolwarm')

plt.title('Correlation Heatmap')
plt.show()

# Study Hours vs Final Score
sns.scatterplot(x='Study_Hours',
                y='Final_Score',
                data=df)

plt.title('Study Hours vs Final Score')
plt.xlabel('Study Hours')
plt.ylabel('Final Score')
plt.show()

# Attendance Distribution
sns.histplot(df['Attendance'], bins=5)

plt.title('Attendance Distribution')
plt.xlabel('Attendance Percentage')
plt.ylabel('Count')
plt.show()

# ============================================
# Feature Selection
# ============================================

X = df.drop('Final_Score', axis=1)
y = df['Final_Score']

# ============================================
# Train-Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ============================================
# Model Training
# ============================================

model = LinearRegression()

model.fit(X_train, y_train)

# ============================================
# Model Prediction
# ============================================

y_pred = model.predict(X_test)

print("\nPredicted Scores")
print(y_pred)

# ============================================
# Model Evaluation
# ============================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# ============================================
# Actual vs Predicted Comparison
# ============================================

comparison = pd.DataFrame({
    'Actual Score': y_test,
    'Predicted Score': y_pred
})

print("\nActual vs Predicted Scores")
print(comparison)

# ============================================
# Visualization of Predictions
# ============================================

plt.scatter(y_test, y_pred)

plt.title('Actual vs Predicted Scores')
plt.xlabel('Actual Scores')
plt.ylabel('Predicted Scores')
plt.show()

# ============================================
# Feature Importance
# ============================================

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nFeature Importance")
print(feature_importance)

# Bar Plot
sns.barplot(x='Coefficient',
            y='Feature',
            data=feature_importance)

plt.title('Feature Importance')
plt.xlabel('Coefficient Value')
plt.ylabel('Features')
plt.show()

# ============================================
# Key Insights
# ============================================

print("\nKey Insights")
print("1. Study hours positively affect student scores.")
print("2. Attendance has a strong relationship with performance.")
print("3. Previous scores are important predictors.")
print("4. Students with extracurricular participation performed better.")

# ============================================
# Save Processed Dataset
# ============================================

df.to_csv('processed_student_data.csv', index=False)

print("\nProcessed dataset saved successfully.")
