import requests
import random
import time
import pandas as pd

X_test = pd.read_csv('../Membangun_model/diabetes_preprocessing/X_test.csv')

def send_request():
    sample = X_test.sample(1).values.tolist()
    payload = {
        "columns": list(X_test.columns),
        "data": sample
    }
    try:
        r = requests.post('http://localhost:8001/predict', json=payload, timeout=5)
        print(f"Status: {r.status_code}, Response: {r.json()}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    print("Mengirim request untuk generate traffic monitoring...")
    for i in range(100):
        send_request()
        time.sleep(random.uniform(0.1, 0.5))