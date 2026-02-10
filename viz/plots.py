
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

def plot_results(results_path="results/sweep_results.csv", save_dir="figures/"):
    if not os.path.exists(results_path):
        print(f"No results found at {results_path}")
        return

    df = pd.read_csv(results_path)
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Accuracy vs Length (Hue=Mode)
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="length", y="correct", hue="mode", marker="o")
    plt.title("Needle Retrieval Accuracy vs Context Length")
    plt.xlabel("Context Length")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "accuracy_vs_length.png"))
    plt.close()
    
    # 2. Memory Usage vs Length
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="length", y="memory_mb", hue="mode", marker="o")
    plt.title("KV Cache Memory vs Context Length")
    plt.xlabel("Context Length")
    plt.ylabel("Memory (MB)")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "memory_vs_length.png"))
    plt.close()
    
    # 3. Latency vs Length
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="length", y="latency_ms", hue="mode", marker="o")
    plt.title("Inference Latency vs Context Length")
    plt.xlabel("Context Length")
    plt.ylabel("Latency (ms)")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "latency_vs_length.png"))
    plt.close()
    
    print(f"Plots saved to {save_dir}")

if __name__ == "__main__":
    plot_results()
