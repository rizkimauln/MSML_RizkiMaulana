from prometheus_client import Counter, Histogram, Gauge, start_http_server
from flask import Flask, request, jsonify
import requests
import time
import psutil
import threading

app = Flask(__name__)

# 10+ METRIK
REQUEST_COUNT = Counter('http_requests_total', 'Total API requests', ['method','endpoint','status'])
REQUEST_LATENCY = Histogram('http_request_duration_seconds', 'Request latency')
ERROR_COUNT = Counter('http_errors_total', 'Total error responses')
PREDICTION_COUNT = Counter('model_predictions_total', 'Total predictions made', ['class'])

CPU_USAGE = Gauge('system_cpu_usage_percent', 'CPU usage percentage')
RAM_USAGE = Gauge('system_ram_usage_percent', 'RAM usage percentage')
DISK_USAGE = Gauge('system_disk_usage_percent', 'Disk usage percentage')
NETWORK_SENT = Gauge('system_network_bytes_sent', 'Network bytes sent')
NETWORK_RECV = Gauge('system_network_bytes_recv', 'Network bytes received')

ACTIVE_REQUESTS = Gauge('http_active_requests', 'Active in-flight requests')
THROUGHPUT = Gauge('http_throughput_rps', 'Requests per second (approx)')
AVG_LATENCY = Gauge('http_avg_latency_ms', 'Average latency in ms')

MODEL_URL = "http://127.0.0.1:5002/invocations"  # ganti sesuai serving
request_times = []

# Background system metrics collector
def collect_system_metrics():
    while True:
        CPU_USAGE.set(psutil.cpu_percent(interval=1))
        RAM_USAGE.set(psutil.virtual_memory().percent)
        DISK_USAGE.set(psutil.disk_usage('/').percent)
        net = psutil.net_io_counters()
        NETWORK_SENT.set(net.bytes_sent)
        NETWORK_RECV.set(net.bytes_recv)
        time.sleep(2)

@app.route('/predict', methods=['POST'])
def predict():
    ACTIVE_REQUESTS.inc()
    start = time.time()
    try:
        data = request.get_json()
        # Forward ke MLflow serve
        response = requests.post(MODEL_URL,
                                 json={"dataframe_split": data},
                                 headers={"Content-Type":"application/json"})
        elapsed = time.time() - start
        
        REQUEST_LATENCY.observe(elapsed)
        request_times.append(elapsed)
        if len(request_times) > 100:
            request_times.pop(0)
        AVG_LATENCY.set(sum(request_times)/len(request_times)*1000)
        
        if response.status_code == 200:
            REQUEST_COUNT.labels('POST','/predict','200').inc()
            result = response.json()
            pred_class = int(result['predictions'][0])
            PREDICTION_COUNT.labels(str(pred_class)).inc()
            return jsonify(result)
        else:
            REQUEST_COUNT.labels('POST','/predict',str(response.status_code)).inc()
            ERROR_COUNT.inc()
            return jsonify({"error": "Model error"}), 500
    except Exception as e:
        ERROR_COUNT.inc()
        REQUEST_COUNT.labels('POST','/predict','500').inc()
        return jsonify({"error": str(e)}), 500
    finally:
        ACTIVE_REQUESTS.dec()

if __name__ == '__main__':
    threading.Thread(target=collect_system_metrics, daemon=True).start()
    start_http_server(8000)
    app.run(host='0.0.0.0', port=8001)