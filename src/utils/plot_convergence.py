import json
import yaml
import matplotlib.pyplot as plt


def generate_convergence_plot(
    history_path: str = "runs/optimization_history.json",
    config_path: str = "configs/bracket_design.yaml",
    output_png: str = "runs/convergence_chart.png",
):
    with open(history_path, "r") as f:
        history = json.load(f)

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    targets = cfg["design_targets"]
    yield_mpa = cfg["material"]["yield_strength_mpa"]
    max_allowable_stress = yield_mpa / targets["min_static_fos"]
    min_cycles = targets["min_propagation_cycles"]

    iters = [row["iteration"] for row in history]
    masses = [row["mass_kg"] * 1000.0 for row in history]  # convert kg to grams
    global_vm = [row["global_max_vm_mpa"] for row in history]
    fillet_vm = [row["fillet_zone_vm_mpa"] for row in history]
    pocket_vm = [row["pocket_zone_vm_mpa"] for row in history]
    cycles = [row["propagation_cycles"] / 1000.0 for row in history]  # in thousands (kCycles)

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    plt.subplots_adjust(hspace=0.28)

    # Panel 1: Objective Function — Part Mass (g)
    axes[0].plot(iters, masses, marker="o", linewidth=2.2, color="#1f77b4", label="Bracket Mass (g)")
    axes[0].set_ylabel("Mass (g)", fontweight="bold")
    axes[0].set_title("Closed-Loop AI-CAD & FEA Structural Optimization Trajectory", fontsize=13, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right")

    # Panel 2: Spatial Stress Breakdown vs. Yield Limit (MPa)
    axes[1].plot(iters, global_vm, marker="s", linewidth=2.2, color="#d62728", label="Global Peak von Mises")
    axes[1].plot(iters, fillet_vm, marker="^", linestyle="--", color="#ff7f0e", label="Inner Fillet Zone")
    axes[1].plot(iters, pocket_vm, marker="v", linestyle=":", color="#9467bd", label="Pocket Ligament Zone")
    axes[1].axhline(max_allowable_stress, color="black", linestyle="--", linewidth=1.2, label=f"Allowable Limit ({max_allowable_stress:.1f} MPa)")
    axes[1].set_ylabel("Stress (MPa)", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", ncol=2)

    # Panel 3: Paris' Law Crack Propagation Life (kCycles)
    axes[2].plot(iters, cycles, marker="D", linewidth=2.2, color="#2ca02c", label="Paris' Law Propagation Life")
    axes[2].axhline(min_cycles / 1000.0, color="black", linestyle="--", linewidth=1.2, label=f"Min Target ({min_cycles/1000:.0f}k cycles)")
    axes[2].set_ylabel("Propagation Life (kCycles)", fontweight="bold")
    axes[2].set_xlabel("AI Agent Optimization Iteration", fontweight="bold")
    axes[2].set_xticks(iters)
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(loc="lower right")

    plt.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved convergence plot to {output_png}")


if __name__ == "__main__":
    generate_convergence_plot()