import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, r2_score

# ==========================================
#DATA LOADING
# ==========================================
print("--- Loading Data ---")
customer_churn = pd.read_csv(r'C:\Users\devaa\Downloads\dataset.csv')
print(f"Data Loaded. Shape: {customer_churn.shape}")
print(customer_churn.head())

# ==================================================
# 2. LEVEL 1: DATA MANIPULATION AND VISUALIZATION
# ==================================================
print("\n=== LEVEL 1: DATA MANIPULATION ===")

# Task 1: Extract the 5th column
customer_5 = customer_churn.iloc[:, 4]
print("\n1. 5th Column (First 5 rows):")
print(customer_5.head())

# Task 2: Extract the 15th column
try:
    customer_15 = customer_churn.iloc[:, 14]
    print("\n2. 15th Column (First 5 rows):")
    print(customer_15.head())
except IndexError:
    print("\n2. 15th Column: Dataset has fewer than 15 columns, skipping.")

# Task 3: Extract 'Male' Senior Citizens with 'Electronic check'
required_cols = {'gender', 'SeniorCitizen', 'PaymentMethod'}
if required_cols.issubset(customer_churn.columns):
    senior_male_electronic = customer_churn[
        (customer_churn['gender'] == 'Male') & 
        (customer_churn['SeniorCitizen'] == 1) & 
        (customer_churn['PaymentMethod'] == 'Electronic check')
    ]
    print("\n3. Senior Male with Electronic Check (First 5 rows):")
    print(senior_male_electronic.head())
else:
    print(f"\n3. Skipping 'Senior Male' task: One or more columns {required_cols} are missing.")

# Task 4: Extract customers with tenure > 70 months OR MonthlyCharges > 100$
customer_total_tenure = customer_churn[
    (customer_churn['tenure'] > 70) | 
    (customer_churn['MonthlyCharges'] > 100)
]
print("\n4. High Tenure or High Charges (First 5 rows):")
print(customer_total_tenure.head())


# Set plot style
plt.style.use('ggplot')

# Visualization 1: Bar Plot of InternetService
plt.figure(figsize=(8, 5))
customer_churn['InternetService'].value_counts().plot(kind='bar', color='orange')
plt.title('Distribution of Internet Service')
plt.xlabel('Internet Service Type')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Visualization 2: Histogram of Tenure
plt.figure(figsize=(8, 5))
plt.hist(customer_churn['tenure'], bins=30, color='green', edgecolor='black')
plt.title('Distribution of Tenure')
plt.xlabel('Tenure (Months)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# Visualization 3: Scatter Plot (Tenure vs MonthlyCharges)
plt.figure(figsize=(10, 6))
plt.scatter(customer_churn['tenure'], customer_churn['MonthlyCharges'], color='brown', alpha=0.6)
plt.title('Tenure vs Monthly Charges')
plt.xlabel('Tenure (Months)')
plt.ylabel('Monthly Charges ($)')
plt.tight_layout()
plt.show()

# Visualization 4: Box Plot (Tenure vs Contract)
plt.figure(figsize=(10, 6))
sns.boxplot(x='Contract', y='tenure', data=customer_churn, palette='Set2')
plt.title('Tenure Distribution by Contract Type')
plt.xlabel('Contract Type')
plt.ylabel('Tenure (Months)')
plt.tight_layout()
plt.show()

# ==========================================
# 4. LEVEL 2: MACHINE LEARNING
# ==========================================
print("\n=== LEVEL 3: MACHINE LEARNING ===")

# Preprocessing: Convert 'Churn' to numeric (1 for Yes, 0 for No)
if 'Churn' in customer_churn.columns:
    customer_churn['Churn'] = customer_churn['Churn'].map({'Yes': 1, 'No': 0})
    customer_churn['Churn'] = customer_churn['Churn'].fillna(0) # Handle edge cases

# --- ML Model 1: Linear Regression ---
# Predict 'MonthlyCharges' based on 'tenure'
print("\n--- Model 1: Linear Regression (Tenure -> MonthlyCharges) ---")
X = customer_churn[['tenure']]
y = customer_churn['MonthlyCharges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

lm = LinearRegression()
lm.fit(X_train, y_train)
y_pred = lm.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")

# --- ML Model 2: Logistic Regression ---
# Predict 'Churn' based on 'MonthlyCharges'
print("\n--- Model 2: Logistic Regression (MonthlyCharges -> Churn) ---")
X = customer_churn[['MonthlyCharges']]
y = customer_churn['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.35, random_state=42)

log_model = LogisticRegression()
log_model.fit(X_train, y_train)
y_pred = log_model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# --- ML Model 3: Decision Tree ---
# Predict 'Churn' based on 'tenure'
print("\n--- Model 3: Decision Tree (Tenure -> Churn) ---")
X = customer_churn[['tenure']]
y = customer_churn['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
y_pred = dt_model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# --- ML Model 4: Random Forest ---
# Predict 'Churn' based on 'tenure' and 'MonthlyCharges'
print("\n--- Model 4: Random Forest (Tenure & MonthlyCharges -> Churn) ---")
X = customer_churn[['tenure', 'MonthlyCharges']]
y = customer_churn['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
