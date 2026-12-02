"""
Machine Data Anomaly Detector
Flags unusual temperature and vibration readings using a rolling Z-score.
Creates SIMULATED data if machine_data.csv does not exist.
Run:  python anomaly_detector.py
"""

import csv
import os
import random
import statistics

DATA_FILE = "machine_data.csv"
OUTPUT_FILE = "anomalies.csv"
WINDOW = 30         # how many previous readings to compare against
THRESHOLD = 3.0     # Z-score above this = anomaly
COLUMNS = ["temperature_c", "vibration_mm_s"]


def generate_data(path, n=500, seed=42):
    """Create simulated sensor data with a few injected faults."""
    random.seed(seed)
    rows = []
    for i in range(n):
        temp = 70 + random.gauss(0, 0.8) + i * 0.002
        vib = 0.50 + random.gauss(0, 0.03)
        rows.append([i, round(temp, 2), round(vib, 3)])

    # Inject faults: temperature spikes and vibration bursts
    for i in (120, 121, 260, 410):
        rows[i][1] += 9
    for i in (190, 191, 192, 330):
        rows[i][2] += 0.4

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reading_id"] + COLUMNS)
        writer.writerows(rows)
    print(f"Created simulated data: {path} ({n} readings)")


def load_data(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def detect(rows, column, window=WINDOW, threshold=THRESHOLD):
    """Return a list of (row_index, value, z_score) for anomalies."""
    found = []
    values = [float(r[column]) for r in rows]
    for i in range(window, len(values)):
        history = values[i - window:i]
        mean = statistics.mean(history)
        std = statistics.stdev(history)
        if std == 0:
            continue
        z = (values[i] - mean) / std
        if abs(z) > threshold:
            found.append((i, values[i], round(z, 2)))
    return found


def main():
    if not os.path.exists(DATA_FILE):
        generate_data(DATA_FILE)

    rows = load_data(DATA_FILE)
    print(f"Loaded {len(rows)} readings from {DATA_FILE}\n")

    results = []
    for col in COLUMNS:
        anomalies = detect(rows, col)
        print(f"{col}: {len(anomalies)} anomalies flagged")
        for idx, value, z in anomalies:
            print(f"  reading #{rows[idx]['reading_id']}: value={value}, z-score={z}")
            results.append([rows[idx]["reading_id"], col, value, z])

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reading_id", "sensor", "value", "z_score"])
        writer.writerows(results)
    print(f"\nSaved results to {OUTPUT_FILE}")

    # Optional chart (only if matplotlib is installed)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Tip: run 'pip install matplotlib' to also get a chart.")
        return

    fig, axes = plt.subplots(len(COLUMNS), 1, figsize=(10, 6), sharex=True)
    for ax, col in zip(axes, COLUMNS):
        ids = [int(r["reading_id"]) for r in rows]
        vals = [float(r[col]) for r in rows]
        ax.plot(ids, vals, linewidth=1)
        bad = detect(rows, col)
        ax.scatter([int(rows[i]["reading_id"]) for i, _, _ in bad],
                   [v for _, v, _ in bad], color="red", zorder=3, label="anomaly")
        ax.set_ylabel(col)
        ax.legend()
    axes[-1].set_xlabel("reading_id")
    fig.suptitle("Machine Sensor Data - Detected Anomalies")
    fig.tight_layout()
    fig.savefig("anomalies_chart.png", dpi=120)
    print("Saved chart to anomalies_chart.png")


if __name__ == "__main__":
    main()
