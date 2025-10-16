import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Generate synthetic data
np.random.seed(42)
n_samples = 1000
data = {
    'age': np.random.randint(20, 60, n_samples),
    'income': np.random.randint(30000, 100000, n_samples),
    'debt_to_income': np.random.rand(n_samples) * 0.5,
    'credit_score': np.random.randint(600, 800, n_samples),
    'transaction_count': np.random.randint(10, 100, n_samples),
    'avg_transaction_amount': np.random.rand(n_samples) * 100,
    'late_payment_count': np.random.randint(0, 5, n_samples),
    'default': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]) # Imbalanced dataset
}
df = pd.DataFrame(data)

# Define features (X) and target (y)
X = df[[
    'age',
    'income',
    'debt_to_income',
    'credit_score',
    'transaction_count',
    'avg_transaction_amount',
    'late_payment_count'
]]
y = df['default']

# Handle class imbalance using SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.3, random_state=42
)

# Train a Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Example prediction for a new borrower
new_borrower = pd.DataFrame({
    'age': [35],
    'income': [60000],
    'debt_to_income': [0.3],
    'credit_score': [720],
    'transaction_count': [50],
    'avg_transaction_amount': [50],
    'late_payment_count': [1]
})

default_probability = model.predict_proba(new_borrower)[0, 1]
print(f"\nPredicted default probability for new borrower: {default_probability:.4f}")