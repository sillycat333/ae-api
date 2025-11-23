import requests

# url = "http://10.5.21.146:8000/predict"
url = "http://localhost:7999/predict"
payload = [
        {"suhu": 30.89, "ph": 7.40, "tds": 186},
        {"suhu": 70.0, "ph": 5.0, "tds": 200},
        ]

for i in payload:
    response = requests.post(url, json=i)
    print(f"{response.json()["error"][0]:.6f}")
