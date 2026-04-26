import math
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px


MODEL_WITH_QUEUE = "models/gbt_log_with_queue.pkl"
MODEL_NO_QUEUE = "models/gbt_log_no_queue.pkl"
EPS = 1e-6

GPU_OPTIONS = [1, 2, 4, 8]
BATCH_OPTIONS = [1, 2, 4, 8]


# -----------------------------------
# PAGE
# -----------------------------------
st.set_page_config(
    page_title="LLM Serving Optimizer",
    layout="wide"
)

# -----------------------------------
# STYLE
# -----------------------------------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
div[data-testid="metric-container"] {
    background-color: #1f2937;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------------
# LOAD MODELS
# -----------------------------------
@st.cache_resource
def load_models():
    m1 = joblib.load(MODEL_WITH_QUEUE)
    m2 = joblib.load(MODEL_NO_QUEUE)
    return m1, m2


model_q, model_nq = load_models()


# -----------------------------------
# HELPERS
# -----------------------------------
def predict(model, data):

    df = pd.DataFrame([data])

    pred_log = model.predict(df)[0]

    pred = math.exp(pred_log) - EPS

    return max(pred, 0.0)


def ttft(lat, p, o):

    total = p + o

    if total <= 0:
        return lat * 0.5

    ratio = p / total

    return lat * max(0.15, min(0.85, ratio))


def throughput(batch, lat):

    if lat <= 0:
        return 0.0

    return batch / lat


def util(arrival, thr):

    return min(
        100.0,
        arrival / max(thr, 1e-6) * 100
    )


def hourly_cost(gpus, price):
    return gpus * price


# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("Controls")

mode = st.sidebar.radio(
    "Prediction Mode",
    ["With Queue Depth", "Without Queue Depth"]
)

use_queue = mode == "With Queue Depth"

prompt_tokens = st.sidebar.selectbox(
    "Prompt Tokens",
    [16,32,64,128,256,512,1024,2048,4096],
    index=5
)

output_tokens = st.sidebar.selectbox(
    "Output Tokens",
    [16,32,64,128,256,512,1024],
    index=4
)

arrival_rate = st.sidebar.slider(
    "Arrival Rate",
    0.5, 24.0, 4.0, 0.5
)

queue_depth = st.sidebar.slider(
    "Queue Depth",
    1, 240, 20
)

num_gpus = st.sidebar.selectbox(
    "GPU Count",
    GPU_OPTIONS,
    index=1
)

batch_size = st.sidebar.selectbox(
    "Batch Size",
    BATCH_OPTIONS,
    index=2
)

sla = st.sidebar.slider(
    "Target Latency SLA",
    0.5, 15.0, 2.0, 0.5
)

gpu_price = st.sidebar.slider(
    "GPU Cost €/hr",
    0.5, 10.0, 2.0, 0.5
)

# -----------------------------------
# CURRENT CONFIG
# -----------------------------------
model = model_q if use_queue else model_nq

if use_queue:
    data = {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "queue_depth": queue_depth,
        "batch_size": batch_size,
        "num_gpus": num_gpus,
        "arrival_rate": arrival_rate
    }
else:
    data = {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "batch_size": batch_size,
        "num_gpus": num_gpus,
        "arrival_rate": arrival_rate
    }

lat = predict(model, data)
first = ttft(lat, prompt_tokens, output_tokens)
thr = throughput(batch_size, lat)
u = util(arrival_rate, thr)
cost = hourly_cost(num_gpus, gpu_price)

# -----------------------------------
# HEADER
# -----------------------------------
st.title("LLM Serving Supervisor Demo Edition")
st.write("Latency prediction, optimization, and infrastructure planning dashboard")

# -----------------------------------
# METRICS
# -----------------------------------
c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Latency", f"{lat:.3f}s")
c2.metric("TTFT", f"{first:.3f}s")
c3.metric("Throughput", f"{thr:.3f}")
c4.metric("Utilization", f"{u:.1f}%")
c5.metric("Hourly Cost", f"€{cost:.2f}")

# -----------------------------------
# HEALTH
# -----------------------------------
if u < 60:
    st.success("Healthy cluster")
elif u < 90:
    st.warning("Moderate load")
else:
    st.error("Near saturation")

# -----------------------------------
# AUTO GPU + BATCH OPTIMIZER
# -----------------------------------
st.subheader("Optimization Engine")

best = None

for g in GPU_OPTIONS:
    for b in BATCH_OPTIONS:

        if use_queue:
            d = {
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "queue_depth": queue_depth,
                "batch_size": b,
                "num_gpus": g,
                "arrival_rate": arrival_rate
            }
        else:
            d = {
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "batch_size": b,
                "num_gpus": g,
                "arrival_rate": arrival_rate
            }

        l = predict(model, d)

        if l <= sla:

            c = hourly_cost(g, gpu_price)

            if best is None or c < best["cost"]:
                best = {
                    "gpu": g,
                    "batch": b,
                    "lat": l,
                    "cost": c
                }

if best:

    r1, r2, r3, r4 = st.columns(4)

    r1.metric("Best GPUs", best["gpu"])
    r2.metric("Best Batch", best["batch"])
    r3.metric("Expected Latency", f"{best['lat']:.3f}s")
    r4.metric("Cheapest Cost", f"€{best['cost']:.2f}/hr")

else:
    st.error("No configuration meets SLA")

# -----------------------------------
# LIVE CHARTS
# -----------------------------------
st.subheader("Live Charts")

# GPU chart
gpu_rows = []

for g in GPU_OPTIONS:

    if use_queue:
        d = {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "queue_depth": queue_depth,
            "batch_size": batch_size,
            "num_gpus": g,
            "arrival_rate": arrival_rate
        }
    else:
        d = {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "batch_size": batch_size,
            "num_gpus": g,
            "arrival_rate": arrival_rate
        }

    l = predict(model, d)

    gpu_rows.append({
        "GPUs": g,
        "Latency": l
    })

df_gpu = pd.DataFrame(gpu_rows)

fig1 = px.line(
    df_gpu,
    x="GPUs",
    y="Latency",
    markers=True,
    title="Latency vs GPU Count"
)

st.plotly_chart(fig1, use_container_width=True)

# Batch chart
batch_rows = []

for b in BATCH_OPTIONS:

    if use_queue:
        d = {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "queue_depth": queue_depth,
            "batch_size": b,
            "num_gpus": num_gpus,
            "arrival_rate": arrival_rate
        }
    else:
        d = {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "batch_size": b,
            "num_gpus": num_gpus,
            "arrival_rate": arrival_rate
        }

    l = predict(model, d)

    batch_rows.append({
        "Batch": b,
        "Throughput": throughput(b, l)
    })

df_batch = pd.DataFrame(batch_rows)

fig2 = px.bar(
    df_batch,
    x="Batch",
    y="Throughput",
    title="Throughput vs Batch Size"
)

st.plotly_chart(fig2, use_container_width=True)