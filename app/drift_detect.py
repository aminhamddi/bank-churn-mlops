import matplotlib
matplotlib.use("Agg")  # Required for Docker/Azure

import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def detect_drift(reference_file, production_file, threshold=0.05, output_dir="drift_reports"):
    """
    Detect data drift between reference and production datasets
    using Kolmogorov-Smirnov test
    
    Args:
        reference_file: Path to reference dataset CSV
        production_file: Path to production dataset CSV
        threshold: p-value threshold for drift detection (default 0.05)
        output_dir: Directory to save drift reports
        
    Returns:
        Dictionary with drift results for each feature
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load datasets
    ref = pd.read_csv(reference_file)
    prod = pd.read_csv(production_file)

    results = {}

    # Test each numerical feature
    for col in ref.columns:
        if col != "Exited" and col in prod.columns:
            # Kolmogorov-Smirnov test
            stat, p = ks_2samp(ref[col].dropna(), prod[col].dropna())
            results[col] = {
                "p_value": float(p),
                "statistic": float(stat),
                "drift_detected": bool(p < threshold),
                "type": "numerical"
            }

    # Save report
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = f"{output_dir}/drift_{timestamp}.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    # Create visualization
    create_drift_visualization(results, output_dir, timestamp)

    return results

def create_drift_visualization(results, output_dir, timestamp):
    """Create a visualization of drift detection results"""
    features = list(results.keys())
    p_values = [results[f]["p_value"] for f in features]
    drift_detected = [results[f]["drift_detected"] for f in features]
    
    plt.figure(figsize=(12, 6))
    colors = ['red' if d else 'green' for d in drift_detected]
    plt.barh(features, p_values, color=colors)
    plt.axvline(x=0.05, color='black', linestyle='--', label='Threshold (0.05)')
    plt.xlabel('P-value')
    plt.title('Data Drift Detection Results')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/drift_visualization_{timestamp}.png")
    plt.close()
