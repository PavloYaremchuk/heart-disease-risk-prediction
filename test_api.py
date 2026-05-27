
import requests
import base64

url = "http://127.0.0.1:8001/predict"
payload = {
    "age": 55,
    "trestbps": 130,
    "chol": 250,
    "thalch": 150,
    "oldpeak": 1.0,
    "sex": "Male",
    "cp": "Typical Angina",
    "fbs": False,
    "restecg": "Normal",
    "exang": False,
    "slope": "Flat"
}

try:
    print(f"Sending request to {url}...")
    resp = requests.post(url, json=payload)
    print(f"Status Code: {resp.status_code}")
    
    if resp.status_code == 200:
        data = resp.json()
        print(f"Risk: {data['risk_percentage']}%")
        if data['shap_image'].startswith("data:image/png;base64,"):
            print("SHAP image received correctly.")
        else:
            print("SHAP image format invalid.")
    else:
        print(f"Error: {resp.text}")

except Exception as e:
    print(f"Test failed: {e}")
