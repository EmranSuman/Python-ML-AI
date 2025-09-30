# এই প্রোগ্রামটি পাইথন এবং scikit-learn ব্যবহার করে টিউবওয়েলে আর্সেনিক দূষণ ভবিষ্যদ্বাণী করে।
# এটি একটি রিগ্রেশন মডেল ব্যবহার করে আর্সেনিকের সুনির্দিষ্ট পরিমাণ (mg/L-এ) অনুমান করে।

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np

# --- ১. ডেটা তৈরি ---
# এই ডেটা নমুনা হিসেবে ব্যবহার করা হয়েছে। বাস্তব পরিস্থিতিতে, আপনার নিজস্ব ডেটা এখানে ব্যবহার করা উচিত।
data = {
    'latitude': np.random.uniform(23.5, 24.5, 100),
    'longitude': np.random.uniform(89.5, 91.5, 100),
    'soil_type': np.random.randint(0, 2, 100), # 0 = পুরোনো পলিমাটি, 1 = পলিমাটি
    'depth': np.random.uniform(50, 200, 100),
    'ph_value': np.random.uniform(6.5, 8.5, 100),
    'hardness': np.random.uniform(100, 250, 100),
    'sulfate_concentration': np.random.uniform(10, 40, 100),
    # লক্ষ্য পরিবর্তনশীল: আর্সেনিকের ঘনত্ব (mg/L)
    'arsenic_concentration': np.random.uniform(0.005, 0.05, 100)
}

df = pd.DataFrame(data)

# --- ২. মডেল প্রশিক্ষণ ---
print("Training processing ...")

features = ['latitude', 'longitude', 'soil_type', 'depth', 'ph_value', 'hardness', 'sulfate_concentration']
target = 'arsenic_concentration'

X = df[features]
y = df[target]

# ডেটা প্রশিক্ষণ এবং পরীক্ষার সেটে বিভক্ত করা হয়েছে
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# RandomForestRegressor মডেল ব্যবহার করা হয়েছে
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# মডেল মূল্যায়ন
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Mean Absolute Error (MAE): {mae:.4f} mg/L")

# --- ৩. নতুন ডেটার জন্য পূর্বাভাস ---
print("\nMaking prediction for a new Deep Tube Well...")

# একটি কাল্পনিক নতুন টিউবওয়েলের ডেটা
new_data = {
    'latitude': [23.95],
    'longitude': [90.85],
    'soil_type': [1],
    'depth': [75],
    'ph_value': [7.1],
    'hardness': [180],
    'sulfate_concentration': [35]
}
 
new_df = pd.DataFrame(new_data)
predicted_arsenic = model.predict(new_df)

# ফলাফল প্রদর্শন
print(f"Predicted Arsenic Concentration: {predicted_arsenic[0]:.4f} mg/L")

# WHO-এর গ্রহণযোগ্য স্তরের সাথে তুলনা
who_limit = 0.01 # 0.01 mg/L (10 micrograms per liter)
if predicted_arsenic <= who_limit:
    print("Arsenic is in Accepted level as per WHO")
else:
    print("Arsenic is more as per WHO level")