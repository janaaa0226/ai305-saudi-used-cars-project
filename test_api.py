# test_api.py
# Calls the two endpoints of the running container and prints the answers.
# Run it after "docker run":   python test_api.py

import requests

URL = "http://localhost:8000"

cars = [
    {"Make": "Toyota", "Type": "Camry", "Year": 2018, "Engine_Size": 2.5, "Mileage": 80000,
     "Origin": "Saudi", "Options": "Full", "Fuel_Type": "Gas", "Gear_Type": "Automatic",
     "Color": "White", "Region": "Riyadh"},
    {"Make": "Toyota", "Type": "Hilux", "Year": 2015, "Engine_Size": 2.7, "Mileage": 150000,
     "Origin": "Saudi", "Options": "Standard", "Fuel_Type": "Gas", "Gear_Type": "Manual",
     "Color": "White", "Region": "Jeddah"},
    {"Make": "Hyundai", "Type": "Accent", "Year": 2015, "Engine_Size": None, "Mileage": 150000,
     "Origin": "Saudi", "Options": "Standard", "Fuel_Type": "Gas", "Gear_Type": "Automatic",
     "Color": "Silver", "Region": "Jeddah"},
]

print("GET / :", requests.get(URL + "/").json())

print("\n=== /predict_price (Task 2, SVR) ===")
for car in cars:
    print(requests.post(URL + "/predict_price", json=car).json())

print("\n=== /predict_class?target=Gear_Type (Task 3, MLP) ===")
for car in cars:
    print(requests.post(URL + "/predict_class?target=Gear_Type", json=car).json())

print("\n=== /predict_class?target=Options (Task 3, MLP) ===")
for car in cars:
    print(requests.post(URL + "/predict_class?target=Options", json=car).json())

print("\n=== bad request (missing fields) ===")
r = requests.post(URL + "/predict_price", json={"Make": "Toyota"})
print(r.status_code, r.json())
