import re
import matplotlib.pyplot as plt

# Assuming the logs are saved under these paths
log_files = {
    "Short": "runs/logs/gnn_short.log",   # Update file paths if needed
    "Medium": "runs/logs/gnn_medium.log",
    "Long": "runs/logs/gnn_long.log"
}

plt.figure(figsize=(11, 6))

# Colors to distinguish between the different runs
colors = {"Short": "blue", "Medium": "green", "Long": "red"}

for label, filename in log_files.items():
    steps, losses = [], []
    val_steps, val_mses = [], []
    
    try:
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                # Extract training loss (recon loss)
                train_match = re.search(r"step\s+(\d+)\s+recon\s+loss\s+([\d.]+)", line)
                if train_match:
                    steps.append(int(train_match.group(1)))
                    losses.append(float(train_match.group(2)))
                
                # Extract validation error (mean MSE)
                val_match = re.search(r"mean MSE over BTPZ:\s+([\d.]+)", line)
                if val_match and steps:
                    # Assign the last known step to the validation point
                    val_steps.append(steps[-1])
                    val_mses.append(float(val_match.group(1)))
        
        # Plot training loss with a dashed line
        plt.plot(steps, losses, linestyle="--", alpha=0.5, color=colors[label], label=f"{label} - Train Loss")
        
        # Plot validation loss with a solid line and markers
        plt.plot(val_steps, val_mses, marker="o", linewidth=2, color=colors[label], label=f"{label} - Validation Loss")
        
    except FileNotFoundError:
        print(f"Error: {filename} not found. Please place it next to the script.")

# Format the plot
plt.title("Training Process Comparison (Reconstruction Loss and Validation Loss)")
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.tight_layout()

# Save the plot as an image
plt.savefig("loss_comparison_plot.png", dpi=300)
print("Plot successfully saved as 'loss_comparison_plot.png'!")
# plt.show() # Uncomment this to display the plot locally
