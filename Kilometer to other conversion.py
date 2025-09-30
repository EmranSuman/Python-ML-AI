# km_converter.py

def kilometer_converter(kilometers):
    """
    কিলোমিটার থেকে মিটার, ইঞ্চি, সেন্টিমিটার, এবং মিলিমিটারে রূপান্তর করে।
    """


    meters = kilometers * 1000

   
    centimeters = meters * 100

 
    millimeters = centimeters * 10

   
    inches = centimeters / 2.54

    # একটি ডিকশনারি আকারে সব ফলাফল ফেরত দেওয়া হলো
    return {
        "meters": meters,
        "centimeters": centimeters,
        "millimeters": millimeters,
        "inches": inches
    }

# --- প্রধান অংশ ---
try:
    # ব্যবহারকারীর কাছ থেকে কিলোমিটারে দূরত্ব ইনপুট নেওয়া
    distance_km = float(input("দূরত্ব কিলোমিটারে প্রবেশ করুন: "))

    # ফাংশন কল করে রূপান্তর করা
    results = kilometer_converter(distance_km)

    # ফলাফল প্রিন্ট করা
    print("\n--- রূপান্তরের ফলাফল ---")
    print(f"দূরত্ব (কিলোমিটার): {distance_km} km")
    print(f"মিটার (m):          {results['meters']:.2f} m")
    print(f"সেন্টিমিটার (cm):    {results['centimeters']:.2f} cm")
    print(f"মিলিমিটার (mm):     {results['millimeters']:.2f} mm")
    print(f"ইঞ্চি (inches):     {results['inches']:.2f} in")
    print("----------------------")

except ValueError:
    print("\nভুল ইনপুট! অনুগ্রহ করে একটি বৈধ সংখ্যা প্রবেশ করুন।")