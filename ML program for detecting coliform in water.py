import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: ডেটা সেট তৈরি (ডেমো ডেটা)
# বাস্তব প্রয়োগের জন্য, আপনাকে একটি বড় CSV ফাইল থেকে ডেটা লোড করতে হবে।
# এখানে একটি ছোট উদাহরণ ডেটা সেট তৈরি করা হয়েছে।
data = {
    'ph': [7.2, 7.8, 6.5, 8.1, 7.5, 6.9, 8.5, 6.7, 7.4, 7.9],
    'turbidity': [2.5, 5.1, 1.8, 6.2, 3.4, 2.1, 7.5, 1.5, 4.0, 5.8],
    'conductivity': [450, 520, 380, 610, 480, 400, 680, 350, 500, 550],
    'hardness': [150, 200, 120, 250, 170, 140, 280, 110, 160, 220],
    'residual_chlorine': [0.5, 0.1, 0.8, 0.0, 0.3, 0.6, 0.0, 0.9, 0.2, 0.1],
    'temperature': [25.0, 28.5, 22.0, 30.1, 26.5, 23.0, 32.5, 21.0, 27.0, 29.0],
    'coliform_present': [0, 1, 0, 1, 0, 0, 1, 0, 0, 1]  # 0 = নেই, 1 = আছে
}

df = pd.DataFrame(data)

# Step 2: ফিচার এবং টার্গেট ভ্যারিয়েবল আলাদা করা
# ফিচার (X) হলো ইনপুট ডেটা, এবং টার্গেট (y) হলো আউটপুট (কলিফর্ম আছে কি না)
features = ['ph', 'turbidity', 'conductivity', 'hardness', 'residual_chlorine', 'temperature']
X = df[features]
y = df['coliform_present']

# Step 3: ডেটাকে ট্রেনিং এবং টেস্টিং সেটে ভাগ করা
# 80% ডেটা ট্রেনিং এর জন্য এবং 20% টেস্টিং এর জন্য
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: মডেল তৈরি এবং প্রশিক্ষণ
# Logistic Regression মডেল ব্যবহার করা হচ্ছে
model = LogisticRegression(random_state=42)

# মডেলকে ডেটা দিয়ে প্রশিক্ষণ দেওয়া
print("মডেল প্রশিক্ষণ শুরু হচ্ছে...")
model.fit(X_train, y_train)
print("মডেল প্রশিক্ষণ সম্পন্ন।")

# Step 5: মডেলের কার্যকারিতা মূল্যায়ন
# টেস্টিং ডেটা দিয়ে মডেলের ভবিষ্যদ্বাণী করা
y_pred = model.predict(X_test)

# মডেলের নির্ভুলতা (Accuracy), প্রিসিশন (Precision) এবং রিকল (Recall) মূল্যায়ন করা
print("\nমডেলের কার্যকারিতার রিপোর্ট:")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Coliform", "Coliform Present"]))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 6: নতুন ডেটার উপর ভবিষ্যদ্বাণী করা
def predict_coliform(new_data_point):
    """
    নতুন পানির নমুনার জন্য কলিফর্ম আছে কি না, তা ভবিষ্যদ্বাণী করে।
    """
    # নতুন ডেটা পয়েন্টকে DataFrame-এ রূপান্তর করা
    new_df = pd.DataFrame([new_data_point], columns=features)
    
    # ভবিষ্যদ্বাণী করা
    prediction = model.predict(new_df)
    
    # ফলাফলের উপর ভিত্তি করে বার্তা দেখানো
    if prediction[0] == 1:
        print("\nনতুন নমুনাটিতে কলিফর্ম উপস্থিত থাকার সম্ভাবনা বেশি।")
    else:
        print("\nনতুন নমুনাটিতে কলিফর্ম উপস্থিত থাকার সম্ভাবনা কম।")

if __name__ == "__main__":
    # একটি নতুন ডেমো ডেটা পয়েন্ট
    new_sample = {
        'ph': 7.6,
        'turbidity': 6.0,
        'conductivity': 540,
        'hardness': 210,
        'residual_chlorine': 0.1,
        'temperature': 28.0
    }
    
    # নতুন ডেটার উপর ভবিষ্যদ্বাণী করা
    predict_coliform(new_sample)