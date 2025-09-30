# --- Simple Machine Learning Program for Student Dropout Risk Prediction ---
# This program uses a Logistic Regression model (a fundamental classification algorithm)
# to predict if a student is at high risk of dropping out based on a synthetic dataset.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. GENERATE SYNTHETIC DATA (Simulating real-world student data)
# Features used to predict risk:
# - StudyHours: Weekly hours spent studying
# - AttendanceRate: Percentage of classes attended (0.0 to 1.0)
# - PreviousGrade: Average grade from the last term (1-100)
# - SupportReceived: 0 (No) or 1 (Yes)
# Target variable:
# - DropoutRisk: 1 (High Risk/Dropout) or 0 (Low Risk/Stays)

data = {
    'StudyHours': [2, 15, 3, 10, 5, 12, 4, 1, 9, 14, 6, 11, 3, 16, 7, 2, 8, 13, 5, 10],
    'AttendanceRate': [0.5, 0.95, 0.6, 0.85, 0.7, 0.9, 0.55, 0.4, 0.8, 0.98, 0.65, 0.88, 0.45, 0.99, 0.75, 0.52, 0.78, 0.92, 0.68, 0.83],
    'PreviousGrade': [55, 92, 60, 85, 70, 88, 58, 45, 82, 95, 72, 90, 50, 98, 77, 60, 80, 91, 65, 84],
    'SupportReceived': [0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1],
    'DropoutRisk': [1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0] # 1 means dropout risk is high
}

df = pd.DataFrame(data)

print("--- 1. Sample Data Overview ---")
print(df.head())
print("\nTotal Samples:", len(df))
print("High Risk Students (1):", df['DropoutRisk'].sum())
print("-" * 50)

# 2. PREPARE DATA FOR ML MODEL
# X = Features (what we use to predict)
# y = Target (what we want to predict)
X = df[['StudyHours', 'AttendanceRate', 'PreviousGrade', 'SupportReceived']]
y = df['DropoutRisk']

# Split data into training and testing sets
# We use 70% for training the model and 30% for testing its performance
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. TRAIN THE CLASSIFICATION MODEL
print("\n--- 2. Training Logistic Regression Model ---")

# Initialize the Logistic Regression model
model = LogisticRegression(random_state=42)

# Train the model using the training data
model.fit(X_train, y_train)

print("Model training complete.")
print("-" * 50)

# 4. EVALUATE MODEL PERFORMANCE
# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate the accuracy (how often the model is correct)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n--- 3. Model Evaluation ---")
print(f"Accuracy on Test Set: {accuracy:.2f} (This is the percentage of correct predictions)")
print("\nClassification Report:")
# This report shows precision, recall, and F1-score for each class (0=Stays, 1=Risk)
print(classification_report(y_test, y_pred))
print("-" * 50)


# 5. MAKING A NEW PREDICTION
print("\n--- 4. Predict Risk for a New Student ---")

# Example for a new student:
# Student A: 
# - StudyHours: 5 (Low)
# - AttendanceRate: 0.6 (Poor)
# - PreviousGrade: 65 (Average)
# - SupportReceived: 0 (No)
new_student_data = pd.DataFrame({
    'StudyHours': [5],
    'AttendanceRate': [0.60],
    'PreviousGrade': [65],
    'SupportReceived': [0]
})

# Make the prediction
new_prediction = model.predict(new_student_data)
# Get the probability (confidence) for each class
prediction_proba = model.predict_proba(new_student_data)

# Interpret the results
risk_label = "HIGH RISK OF DROPOUT" if new_prediction[0] == 1 else "LOW RISK (Likely to Stay)"
risk_score = prediction_proba[0][1] * 100 # Probability of being class 1 (Dropout)

print(f"Input Features: {new_student_data.iloc[0].to_dict()}")
print(f"Prediction: {risk_label}")
print(f"Model Confidence (Probability of Dropout): {risk_score:.2f}%")
print("-" * 50)

# Example 2: Low Risk Student
# Student B: 
# - StudyHours: 15 (High)
# - AttendanceRate: 0.98 (Excellent)
# - PreviousGrade: 90 (High)
# - SupportReceived: 1 (Yes)
low_risk_student = pd.DataFrame({
    'StudyHours': [15],
    'AttendanceRate': [0.98],
    'PreviousGrade': [90],
    'SupportReceived': [1]
})

new_prediction_low = model.predict(low_risk_student)
prediction_proba_low = model.predict_proba(low_risk_student)

risk_label_low = "HIGH RISK OF DROPOUT" if new_prediction_low[0] == 1 else "LOW RISK (Likely to Stay)"
risk_score_low = prediction_proba_low[0][1] * 100

print(f"Input Features: {low_risk_student.iloc[0].to_dict()}")
print(f"Prediction: {risk_label_low}")
print(f"Model Confidence (Probability of Dropout): {risk_score_low:.2f}%")

