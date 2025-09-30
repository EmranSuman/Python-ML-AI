import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

data = {
    'latitude': [23.81, 23.82, 23.83, 23.84, 23.85, 23.86, 23.87, 23.88],
    'longitude': [90.41, 90.42, 90.43, 90.44, 90.45, 90.46, 90.47, 90.48],
    'soil_type': [1, 0, 1, 0, 1, 0, 1, 0],
    'depth': [120, 150, 100, 135, 110, 160, 95, 145],
    'ph_value': [7.5, 6.8, 7.2, 7.0, 7.8, 6.5, 7.4, 6.9],
    'hardness': [150, 120, 180, 140, 160, 110, 175, 130],
    'sulfate_concentration': [25, 18, 30, 22, 28, 15, 32, 20],
    'iron_concentration': [2.5, 1.8, 3.1, 2.1, 2.8, 1.5, 3.5, 2.0]
}

df = pd.DataFrame(data)

features = ['latitude','longitude','soil_type','depth','ph_value','hardness','sulfate_concentration']
target = 'iron_concentration'

X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f'(MAE): {mae:.2f}')
new_data = {
    'latitude': [23.85],
    'longitude': [90.46],
    'soil_type': [1],
    'depth': [125],
    'ph_value': [7.3],
    'hardness': [165],
    'sulfate_concentration': [26]
}
 
new_df = pd.DataFrame(new_data)
predicted_iron = model.predict(new_df)
print(f'\n Predicted Iron: {predicted_iron[0]:.2f} mg/L')

if predicted_iron <= 0.3:
        print("\n Iron is in Acceptance level as per WHO")
else:
        print("\n Iron is more than acceptance level as per WHO")


