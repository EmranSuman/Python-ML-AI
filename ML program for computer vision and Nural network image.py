import numpy as np
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- ১. একটি ছবি লোড এবং প্রসেস করা ---
# একটি ছবি লোড করার ফাংশন
def load_and_process_image(img_path, target_size=(224, 224)):
    """
    ছবি লোড করে এবং মডেলের জন্য উপযুক্ত ফরম্যাটে প্রসেস করে।
    """
    img = Image.open(img_path)
    img = img.resize(target_size)
    x = np.array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

# ছবির পাথ (আপনার ছবির ফাইল নাম)
image_path = 'D:/Univarsal IT python/dog.jpg'

try:
    # ছবির ফাইলটিকে লোড ও প্রসেস করা হচ্ছে
    processed_image = load_and_process_image(image_path)
    print("ছবিটি সফলভাবে লোড ও প্রসেস করা হয়েছে।")
except FileNotFoundError:
    print(f"Error: '{image_path}' ফাইলটি খুঁজে পাওয়া যায়নি।")
    print("দয়া করে নিশ্চিত করুন যে ছবিটি একই ফোল্ডারে আছে।")
    exit()

# --- ২. প্রাক-প্রশিক্ষিত CNN মডেল লোড করা ---
# VGG16 মডেলটি লোড করা হচ্ছে।
# weight='imagenet' মানে, এটি ImageNet ডেটাসেট দ্বারা প্রশিক্ষণপ্রাপ্ত।
model = VGG16(weights='imagenet')
print("\nVGG16 মডেলটি সফলভাবে লোড করা হয়েছে।")

# --- ৩. ছবিতে থাকা জিনিসটি প্রেডিক্ট করা ---
# মডেলটি ইনপুট ছবিকে বিশ্লেষণ করে প্রেডিক্ট করছে
predictions = model.predict(processed_image)

# প্রেডিকশনের ফলাফল ডিকোড করা হচ্ছে
decoded_predictions = decode_predictions(predictions, top=3)[0]

# --- ৪. ফলাফল দেখানো হচ্ছে ---
print("\nছবির প্রেডিকশন:")
for i, (imagenet_id, label, score) in enumerate(decoded_predictions):
    print(f"{i+1}. {label}: {score*100:.2f}%")

