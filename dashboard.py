# dashboard.py
# v6 Professional Beginner Edition

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="LLM Serving Executive Dashboard",
    layout="wide"
)

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------
model_with_queue = joblib.load("models/gbt_log_with_queue.pkl")
model_no_queue = joblib.load("models/gbt_log_no_queue.pkl")

# -------------------------------------------------
# HELPERS
# -------------------------------------------------
def predict_latency(
    prompt_tokens,
    output_tokens,
    queue_depth,
    batch_size,
    num_gpus,
    arrival_rate,
    with_queue=True
):

    total_tokens = prompt_tokens + output_tokens
    tokens_per_gpu = total_tokens / max(num_gpus, 1)
    load_per_gpu = arrival_rate / max(num_gpus, 1)
    queue_per_batch = queue_depth / max(batch_size, 1)
    gpu_batch_capacity = num_gpus * batch_size
    output_per_batch = output_tokens / max(batch_size, 1)

    if with_queue:

        cols = [
            "prompt_tokens",
            "output_tokens",
            "queue_depth",
            "batch_size",
            "num_gpus",
            "arrival_rate",
            "total_tokens",
            "tokens_per_gpu",
            "load_per_gpu",
            "queue_per_batch",
            "gpu_batch_capacity",
            "output_per_batch"
        ]

        vals = [[
            prompt_tokens,
            output_tokens,
            queue_depth,
            batch_size,
            num_gpus,
            arrival_rate,
            total_tokens,
            tokens_per_gpu,
            load_per_gpu,
            queue_per_batch,
            gpu_batch_capacity,
            output_per_batch
        ]]

        model = model_with_queue

    else:

        cols = [
            "prompt_tokens",
            "output_tokens",
            "batch_size",
            "num_gpus",
            "arrival_rate",
            "total_tokens",
            "tokens_per_gpu",
            "load_per_gpu",
            "gpu_batch_capacity",
            "output_per_batch"
        ]

        vals = [[
            prompt_tokens,
            output_tokens,
            batch_size,
            num_gpus,
            arrival_rate,
            total_tokens,
            tokens_per_gpu,
            load_per_gpu,
            gpu_batch_capacity,
            output_per_batch
        ]]

        model = model_no_queue

    X = pd.DataFrame(vals, columns=cols)

    pred_log = model.predict(X)[0]

    ml_latency = np.exp(pred_log) - 1e-6

    # physics floor
    floor = (
        prompt_tokens / (700 * num_gpus)
        + output_tokens / (350 * num_gpus)
        + queue_depth / (80 * batch_size * num_gpus)
    )

    latency = max(ml_latency, floor, 0.05)

    return latency


def ttft(latency, prompt_tokens, batch_size):
    return min(latency, latency * 0.35 + prompt_tokens / 6000 + batch_size * 0.02)


def throughput(latency, batch_size):
    if latency <= 0:
        return 0
    return batch_size / latency


def utilization(arrival_rate, tp):
    if tp <= 0:
        return 100
    return min(100, arrival_rate / tp * 100)


def cost_hr(gpu_count, gpu_price):
    return gpu_count * gpu_price


def cost_per_request(gpu_count, gpu_price, tp):
    if tp <= 0:
        return 0
    return (gpu_count * gpu_price) / (tp * 3600)


def memory_pressure(batch_size, output_tokens):
    return min(100, (batch_size * output_tokens) / 4096 * 100)


def confidence(prompt_tokens, output_tokens, arrival_rate):
    if prompt_tokens <= 2048 and output_tokens <= 1024 and arrival_rate <= 12:
        return "High"
    elif prompt_tokens <= 3072 and output_tokens <= 1536:
        return "Medium"
    return "Low"


def recommended_queue_depth(
    prompt_tokens,
    output_tokens,
    batch_size,
    num_gpus,
    arrival_rate,
    sla,
    with_queue
):
    best = 1

    for q in range(1, 241):
        lat = predict_latency(
            prompt_tokens,
            output_tokens,
            q,
            batch_size,
            num_gpus,
            arrival_rate,
            with_queue
        )

        if lat <= sla:
            best = q
        else:
            break

    return best


def find_best(
    prompt_tokens,
    output_tokens,
    queue_depth,
    arrival_rate,
    gpu_price,
    sla,
    with_queue
):

    best = None

    for g in [1, 2, 4, 8]:
        for b in [1, 2, 4, 8]:

            lat = predict_latency(
                prompt_tokens,
                output_tokens,
                queue_depth,
                b,
                g,
                arrival_rate,
                with_queue
            )

            if lat <= sla:

                c = cost_hr(g, gpu_price)

                if best is None or c < best["cost"]:
                    best = {
                        "gpu": g,
                        "batch": b,
                        "latency": lat,
                        "cost": c
                    }

    return best


# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.title("LLM Serving Demo Dashboard")
st.caption("Latency prediction, optimization, and infrastructure planning")

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.header("Controls")

preset = st.sidebar.selectbox(
    "Preset Scenario",
    [
        "Custom",
        "Light Load",
        "Heavy Load",
        "Cost Optimized",
        "Low Latency"
    ]
)

prompt_tokens = 512
output_tokens = 256
arrival_rate = 4.0
queue_depth = 10
gpu_count = 2
batch_size = 4

if preset == "Light Load":
    prompt_tokens = 256
    output_tokens = 128
    arrival_rate = 1

elif preset == "Heavy Load":
    prompt_tokens = 2048
    output_tokens = 1024
    arrival_rate = 8
    gpu_count = 2
    batch_size = 8

elif preset == "Cost Optimized":
    gpu_count = 2
    batch_size = 8

elif preset == "Low Latency":
    gpu_count = 8
    batch_size = 1

mode = st.sidebar.radio(
    "Prediction Mode",
    ["With Queue Depth", "Without Queue Depth"]
)

with_queue = mode == "With Queue Depth"

prompt_tokens = st.sidebar.slider(
    "Prompt Tokens",
    16, 4096, prompt_tokens,
    help="Number of input tokens in the request."
)

output_tokens = st.sidebar.slider(
    "Output Tokens",
    16, 2048, output_tokens,
    help="Number of generated output tokens."
)

arrival_rate = st.sidebar.slider(
    "Arrival Rate",
    0.5, 24.0, float(arrival_rate),
    help="Requests arriving per second."
)

queue_depth = st.sidebar.slider(
    "Queue Depth",
    1, 240, queue_depth,
    help="Requests waiting in line."
)

gpu_count = st.sidebar.select_slider(
    "GPU Count",
    [1, 2, 4, 8],
    value=gpu_count
)

batch_size = st.sidebar.select_slider(
    "Batch Size",
    [1, 2, 4, 8],
    value=batch_size
)

sla = st.sidebar.slider(
    "Target SLA (sec)",
    0.5, 15.0, 2.0,
    help="Maximum acceptable latency."
)

gpu_price = st.sidebar.slider(
    "GPU Cost €/hr",
    0.5, 8.0, 2.0
)

stress = st.sidebar.slider(
    "Stress Test Arrival +%",
    0, 100, 0,
    help="Simulate extra traffic load."
)

arrival_rate *= (1 + stress / 100)

# glossary
with st.sidebar.expander("Glossary"):
    st.markdown("""
**Latency**: Total request time  
**TTFT**: Time to First Token  
**Throughput**: Requests/sec  
**Utilization**: GPU busy %  
**SLA**: Max acceptable latency  
**Queue Depth**: Waiting requests
""")

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
lat = predict_latency(
    prompt_tokens,
    output_tokens,
    queue_depth,
    batch_size,
    gpu_count,
    arrival_rate,
    with_queue
)

tp = throughput(lat, batch_size)
util = utilization(arrival_rate, tp)
first = ttft(lat, prompt_tokens, batch_size)
hourly = cost_hr(gpu_count, gpu_price)
per_req = cost_per_request(gpu_count, gpu_price, tp)
mem = memory_pressure(batch_size, output_tokens)
conf = confidence(prompt_tokens, output_tokens, arrival_rate)

best = find_best(
    prompt_tokens,
    output_tokens,
    queue_depth,
    arrival_rate,
    gpu_price,
    sla,
    with_queue
)

max_q = recommended_queue_depth(
    prompt_tokens,
    output_tokens,
    batch_size,
    gpu_count,
    arrival_rate,
    sla,
    with_queue
)

# -------------------------------------------------
# METRICS
# -------------------------------------------------
c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Latency", f"{lat:.3f}s",
              help="Total request completion time.")
    st.metric("TTFT", f"{first:.3f}s",
              help="Time until first token.")

with c2:
    st.metric("Throughput", f"{tp:.3f}",
              help="Requests served per second.")
    st.metric("Utilization", f"{util:.1f}%",
              help="GPU busy percentage.")

with c3:
    st.metric("Hourly Cost", f"€{hourly:.2f}")
    st.metric("Cost / Request", f"€{per_req:.4f}",
              help="Average serving cost per request.")

# -------------------------------------------------
# EXTRA METRICS
# -------------------------------------------------
st.progress(mem / 100)
st.caption(f"Memory Pressure: {mem:.1f}% (high values risk OOM)")

st.info(
    f"Recommended Max Queue Depth: {max_q} "
    f"(largest safe queue before SLA breach)"
)

# -------------------------------------------------
# SUMMARY
# -------------------------------------------------
if util > 95:
    st.warning(
        f"System overloaded. Arrival {arrival_rate:.1f} > capacity {tp:.2f}. "
        f"Latency may grow quickly."
    )

elif lat > sla:
    st.warning(
        f"Latency {lat:.2f}s exceeds SLA {sla:.2f}s. "
        f"Consider more GPUs."
    )

else:
    st.success(
        f"Healthy system. Latency {lat:.2f}s meets SLA "
        f"with {util:.1f}% utilization."
    )

# -------------------------------------------------
# CONFIDENCE
# -------------------------------------------------
if conf == "High":
    st.success("Prediction Confidence: High")

elif conf == "Medium":
    st.warning("Prediction Confidence: Medium")

else:
    st.error("Prediction Confidence: Low")

st.caption(
    "Prediction error: 26.49% MAPE on unseen hold-out data. "
    "Use as planning guidance, not exact guarantee."
)

# -------------------------------------------------
# OPTIMIZER
# -------------------------------------------------
st.subheader("Optimization Engine")

with st.expander("How Optimizer Works"):
    st.write(
        "Searches GPU counts [1,2,4,8] and "
        "batch sizes [1,2,4,8]. "
        "Chooses cheapest setup meeting SLA."
    )

if best:

    st.success(
        f"Recommended: {best['gpu']} GPU(s), "
        f"Batch {best['batch']} → "
        f"{best['latency']:.2f}s, "
        f"€{best['cost']:.2f}/hr"
    )

    compare = pd.DataFrame({
        "Metric": ["GPUs", "Batch", "Latency", "Cost/hr"],
        "Current": [
            gpu_count,
            batch_size,
            f"{lat:.2f}s",
            f"€{hourly:.2f}"
        ],
        "Recommended": [
            best["gpu"],
            best["batch"],
            f"{best['latency']:.2f}s",
            f"€{best['cost']:.2f}"
        ]
    })

    st.table(compare)

else:
    st.error("No configuration meets SLA.")

# -------------------------------------------------
# EXPORT
# -------------------------------------------------
st.subheader("Export Scenario")

payload = {
    "prompt_tokens": prompt_tokens,
    "output_tokens": output_tokens,
    "arrival_rate": arrival_rate,
    "queue_depth": queue_depth,
    "gpu_count": gpu_count,
    "batch_size": batch_size,
    "latency": lat,
    "throughput": tp,
    "utilization": util
}

st.download_button(
    "Download Scenario JSON",
    data=json.dumps(payload, indent=2),
    file_name="scenario.json",
    mime="application/json"
)

# -------------------------------------------------
# EXPLAINER
# -------------------------------------------------
with st.expander("Explain This Dashboard"):

    st.markdown("""
### Metrics

- **Latency**: Total request time  
- **TTFT**: Time to first token  
- **Throughput**: Requests completed per second  
- **Utilization**: GPU busy percentage  

### Optimizer

Finds cheapest GPU + batch combination meeting SLA.

### Confidence

Higher confidence means inputs are closer to training range.

### Model Quality

Validated on unseen test data:

- MAE: 13.69 sec  
- RMSE: 61.76 sec  
- MAPE: 26.49%
""")