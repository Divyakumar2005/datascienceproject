# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from sklearn.ensemble import RandomForestClassifier

# Step 2: Load Dataset
df = pd.read_csv("ds.csv") 

# Step 3: Initial Exploration
print(df.head())
print(df.info())
print(df.describe())
print("Missing values:\n", df.isnull().sum())

# Step 4: Data Cleaning
# Convert date
df['last_update'] = pd.to_datetime(df['last_update'], format='%d/%m/%Y %H:%M')

# Fill missing values with group mean
df['pollutant_min'] = df['pollutant_min'].fillna(df.groupby('pollutant_id')['pollutant_min'].transform('mean'))
df['pollutant_max'] = df['pollutant_max'].fillna(df.groupby('pollutant_id')['pollutant_max'].transform('mean'))
df['pollutant_avg'] = df['pollutant_avg'].fillna(df.groupby('pollutant_id')['pollutant_avg'].transform('mean'))

# Step 5: Feature Engineering
df['hour'] = df['last_update'].dt.hour
df['day'] = df['last_update'].dt.day
df['month'] = df['last_update'].dt.month
df['year'] = df['last_update'].dt.year

# Label Encoding for categorical columns
le = LabelEncoder()
df['state_encoded'] = le.fit_transform(df['state'])
df['pollutant_encoded'] = le.fit_transform(df['pollutant_id'])

# Step 6: Exploratory Data Analysis
plt.figure(figsize=(10, 5))
sns.histplot(df['pollutant_avg'], kde=True)
plt.title("Distribution of Pollutant Average")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.select_dtypes(include='number').corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Step 7: Prepare Data for Modeling
features = ['latitude', 'longitude', 'hour', 'day', 'month', 'year', 'state_encoded', 'pollutant_encoded']
target = 'pollutant_avg'

X = df[features]
y = df[target]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 8: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Step 9: Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# Step 10: Evaluation (Regression Metrics)
# print("rr",X_test)
y_pred = model.predict(X_test)
# print("yyy",y_pred)
print("📈 R² Score:", r2_score(y_test, y_pred))
print("📉 MSE:", mean_squared_error(y_test, y_pred))

# --- Additional Classification Metrics ---
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Define threshold: pollutant_avg > 100 is considered "high pollution"
y_true_class = (y_test > 60).astype(int)
y_pred_class = (y_pred > 60).astype(int)

# Calculate metrics
accuracy = accuracy_score(y_true_class, y_pred_class)
precision = precision_score(y_true_class, y_pred_class, zero_division=0)
recall = recall_score(y_true_class, y_pred_class, zero_division=0)
f1 = f1_score(y_true_class, y_pred_class, zero_division=0)

# Print results
print("\n📊 Classification Metrics (for pollutant_avg > 100):")
print(f"✅ Accuracy: {accuracy:.3f}")
print(f"🎯 Precision: {precision:.3f}")
print(f"🔁 Recall: {recall:.3f}")
print(f"📏 F1 Score: {f1:.3f}")


