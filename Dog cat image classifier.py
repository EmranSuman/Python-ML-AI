# --- Simple Machine Learning Program for Cat/Dog Classification ---
# This program uses the K-Nearest Neighbors (KNN) algorithm to classify animals
# as either a Cat (0) or a Dog (1) based on simplified, measurable features.
# This simulates the ML process without needing complex image processing libraries.

import numpy as np
import pandas as pd # Using pandas for better data handling structure
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. CREATE SYNTHETIC FEATURE DATASET
# Instead of 8x8 pixels, we use simplified biological features:
# Features: Weight_kg, Height_cm, WhiskerLength_cm, Meow_Bark_Score (0=Meow, 1=Bark)
# Target: 0 = Cat, 1 = Dog

data = {
    'Weight_kg': [4, 5, 3, 25, 30, 8, 40, 6, 2, 15, 7, 20],
    'Height_cm': [25, 30, 20, 55, 60, 40, 70, 35, 18, 50, 32, 45],
    'WhiskerLength_cm': [10, 8, 12, 5, 4, 6, 3, 7, 11, 4, 9, 5],
    'Meow_Bark_Score': [0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1], # 0 for Cat sounds, 1 for Dog sounds
    'Animal_Class': [0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1] # Target: 0 = Cat, 1 = Dog
}
df = pd.DataFrame(data)

# Map target labels for clearer printing
class_names = {0: "Cat", 1: "Dog"}
df['Animal_Name'] = df['Animal_Class'].map(class_names)

X = df[['Weight_kg', 'Height_cm', 'WhiskerLength_cm', 'Meow_Bark_Score']]
y = df['Animal_Class']

print("--- 1. Data Overview (Cat/Dog Features) ---")
print(df[['Weight_kg', 'Height_cm', 'Animal_Name']].head())
print(f"\nTotal number of samples: {len(X)}")
print(f"Features used: {list(X.columns)}")
print("-" * 50)

# 2. PREPARE DATA FOR ML MODEL
# Split data into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. TRAIN THE CLASSIFICATION MODEL
print("\n--- 2. Training K-Nearest Neighbors Model ---")

# Initialize the K-Nearest Neighbors classifier
# We'll use n_neighbors=3
model = KNeighborsClassifier(n_neighbors=3)

# Train the model using the training data
model.fit(X_train, y_train)

print(f"Model trained successfully with {len(X_train)} samples.")
print("-" * 50)

# 4. EVALUATE MODEL PERFORMANCE
# Make predictions on the test set (samples the model has never seen)
y_pred = model.predict(X_test)

# Calculate the accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\n--- 3. Model Evaluation ---")
print(f"Accuracy on Test Set: {accuracy:.4f} (Percentage of correct classifications)")
print("\nClassification Report (0=Cat, 1=Dog):")
# This report shows precision, recall, and F1-score for each class
print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))
print("-" * 50)


# 5. MAKING A NEW PREDICTION
print("\n--- 4. Predict a New Animal ---")

# Example for a new animal:
# A heavy, tall animal with short whiskers and a high Meow/Bark score (1)
new_animal_features = {
    'Weight_kg': [35],
    'Height_cm': [65],
    'WhiskerLength_cm': [4],
    'Meow_Bark_Score': [1] # Indicates barking tendency
}
new_animal = pd.DataFrame(new_animal_features)

# Make the prediction
predicted_label = model.predict(new_animal)[0]
predicted_animal_name = class_names[predicted_label]

print(f"Input Features: {new_animal_features}")
print(f"Model Prediction: {predicted_animal_name}")
print("-" * 50)

# Example 2: Small, light animal with long whiskers and a low Meow/Bark score (0)
new_animal_features_2 = {
    'Weight_kg': [4],
    'Height_cm': [28],
    'WhiskerLength_cm': [10],
    'Meow_Bark_Score': [0] # Indicates meowing tendency
}
new_animal_2 = pd.DataFrame(new_animal_features_2)

predicted_label_2 = model.predict(new_animal_2)[0]
predicted_animal_name_2 = class_names[predicted_label_2]

print(f"Input Features: {new_animal_features_2}")
print(f"Model Prediction: {predicted_animal_name_2}")
print("-" * 50)