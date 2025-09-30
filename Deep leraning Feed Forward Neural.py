# প্রয়োজনীয় লাইব্রেরিগুলো ইম্পোর্ট করা হচ্ছে
import numpy as np
from sklearn.neural_network import MLPClassifier

# ১. ডেটাসেট তৈরি করা
# এখানে আমরা দুটি ভিন্ন ক্লাসের ডেটা তৈরি করছি।
# ইনপুট: [x, y] স্থানাঙ্ক
# আউটপুট: 0 অথবা 1

X_train = np.array([
    [0, 0], [0, 1], [1, 0],   # ক্লাস 0 এর ডেটা
    [1, 1], [2, 2], [2, 1]    # ক্লাস 1 এর ডেটা
])

y_train = np.array([0, 0, 0, 1, 1, 1]) # 0 = ক্লাস 0, 1 = ক্লাস 1

# ২. মডেল তৈরি করা
# এখানে আমরা MLPClassifier ব্যবহার করছি।
# hidden_layer_sizes=(3,) মানে, একটি হিডেন লেয়ার আছে যার ৩টি নিউরন আছে।
# max_iter=1000 মানে, মডেলটি সর্বোচ্চ 1000 বার প্রশিক্ষণের চেষ্টা করবে।
model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=1000, random_state=42)

# ৩. মডেলকে ডেটা দিয়ে প্রশিক্ষণ দেওয়া (Training)
# মডেলটি ডেটা থেকে প্যাটার্ন বা সম্পর্ক খুঁজে বের করে।
model.fit(X_train, y_train)

# ৪. নতুন ডেটার জন্য প্রেডিকশন করা
# আমরা নতুন কিছু ইনপুট দিয়ে তার ক্লাস প্রেডিক্ট করব।
new_data = np.array([[0.5, 0.5], [1.5, 1.5]])
predictions = model.predict(new_data)

# ৫. ফলাফল প্রিন্ট করা
print("Model Training Completed")
print(f"New Deta Point: {new_data}")
print(f"Predicted Class: {predictions}")
