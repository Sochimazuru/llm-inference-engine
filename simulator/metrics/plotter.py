import os
import matplotlib.pyplot as plt


RESULTS_DIR = "simulator/metrics/results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# save helper
# -----------------------------------
def _save_plot(filename):

    path = os.path.join(
        RESULTS_DIR,
        filename
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300
    )

    plt.close()

    print(f"Saved: {path}")


# generic single line plot
# -----------------------------------
def _single_plot(
    x,
    y,
    title,
    xlabel,
    ylabel,
    filename
):
    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        y,
        marker="o",
        linewidth=2
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.xticks(x)
    plt.grid(True, alpha=0.3)

    _save_plot(filename)


# 3-line compare plot
# -----------------------------------
def plot_compare(
    x,
    a,
    b,
    c,
    ylabel,
    title,
    filename,
    xlabel="X"
):
    plt.figure(figsize=(10, 6))

    plt.plot(
        x, a,
        marker="o",
        linewidth=2,
        label="A"
    )

    plt.plot(
        x, b,
        marker="s",
        linewidth=2,
        label="B"
    )

    plt.plot(
        x, c,
        marker="^",
        linewidth=2,
        label="C"
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.xticks(x)
    plt.legend()
    plt.grid(True, alpha=0.3)

    _save_plot(filename)


# NEW 4-line compare plot
# -----------------------------------
def plot_four_compare(
    x,
    a,
    b,
    c,
    d,
    labels,
    ylabel,
    title,
    filename,
    xlabel="X"
):
    plt.figure(figsize=(10, 6))

    plt.plot(
        x, a,
        marker="o",
        linewidth=2,
        label=labels[0]
    )

    plt.plot(
        x, b,
        marker="s",
        linewidth=2,
        label=labels[1]
    )

    plt.plot(
        x, c,
        marker="^",
        linewidth=2,
        label=labels[2]
    )

    plt.plot(
        x, d,
        marker="d",
        linewidth=2,
        label=labels[3]
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    plt.xticks(x)
    plt.legend()
    plt.grid(True, alpha=0.3)

    _save_plot(filename)


# metric plots
# -----------------------------------
def plot_latency(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} Average Latency",
        xlabel,
        "Latency (sec)",
        f"{name.lower()}_latency.png"
    )


def plot_ttft(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} Average TTFT",
        xlabel,
        "TTFT (sec)",
        f"{name.lower()}_ttft.png"
    )


def plot_throughput(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} Request Throughput",
        xlabel,
        "Requests/sec",
        f"{name.lower()}_throughput.png"
    )


def plot_token_throughput(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} Token Throughput",
        xlabel,
        "Tokens/sec",
        f"{name.lower()}_token_tp.png"
    )


def plot_p95_latency(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} P95 Latency",
        xlabel,
        "Latency (sec)",
        f"{name.lower()}_p95.png"
    )


def plot_p99_latency(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} P99 Latency",
        xlabel,
        "Latency (sec)",
        f"{name.lower()}_p99.png"
    )


def plot_utilization(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} GPU Utilization",
        xlabel,
        "Utilization",
        f"{name.lower()}_utilization.png"
    )


def plot_memory(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} Peak KV Cache",
        xlabel,
        "Pages",
        f"{name.lower()}_memory.png"
    )


def plot_fragmentation(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} Fragmentation",
        xlabel,
        "Free Holes",
        f"{name.lower()}_fragmentation.png"
    )


def plot_oom(
    x,
    values,
    name,
    xlabel="X"
):
    _single_plot(
        x,
        values,
        f"{name} OOM Events",
        xlabel,
        "Count",
        f"{name.lower()}_oom.png"
    )