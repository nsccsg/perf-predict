import os
import sys
from skops.io import load
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import math

from perfpredict.utils.model_helpers import (
    get_modelname_vasp,
    get_vasp_algo,
    get_modelname_qe,
)


def plot_ascii(x, y, width=70, height=20, y_range=(0, 120), threshold=80):
    ymin, ymax = y_range
    xmin, xmax = x.min(), x.max()

    # Create grid
    grid = [[" " for _ in range(width)] for _ in range(height)]

    # Calculate scales
    x_scale = (width - 1) / (xmax - xmin) if xmax != xmin else 1
    y_scale = (height - 1) / (ymax - ymin) if ymax != ymin else 1

    # 1. Draw background for the recommended zone (> 80%)
    # Find the row index corresponding to 80%
    # y pixel 0 is at ymin, y pixel height-1 is at ymax.
    # actually usually row 0 is top. Let's make row 0 be ymax.
    # row = (ymax - val) * y_scale

    threshold_row = math.ceil((ymax - threshold) * y_scale)
    # Clip to grid boundaries
    threshold_row = max(0, min(height, threshold_row))

    for r in range(threshold_row):
        for c in range(width):
            grid[r][c] = "."  # Dotted background for recommended zone

    # 2. Draw axes (simplified)
    # Y-axis is the left margin (implied), X-axis is bottom (implied)

    # 3. Plot the ideal line (100%)
    ideal_y = 100
    if ymin <= ideal_y <= ymax:
        r_ideal = int((ymax - ideal_y) * y_scale)
        if 0 <= r_ideal < height:
            for c in range(width):
                # Use a specific char for the line if it doesn't overwrite a point
                grid[r_ideal][c] = "-"

    # 4. Plot the data points
    # Interpolate lines between points?
    # For ASCII, just plotting points 'o' and connecting them roughly is better.
    # Let's just plot points first, maybe simple linear interpolation if needed.
    # Let's simple plot points with 'O'.

    points = []
    for xi, yi in zip(x, y, strict=False):
        c = int((xi - xmin) * x_scale)
        r = int((ymax - yi) * y_scale)
        if 0 <= r < height and 0 <= c < width:
            grid[r][c] = "O"
            points.append((r, c))

    # Connect points with approximating characters (simple line drawing)
    for i in range(len(points) - 1):
        r1, c1 = points[i]
        r2, c2 = points[i + 1]

        # Bresenham-like or simple stepping
        steps = max(abs(r2 - r1), abs(c2 - c1))
        if steps == 0:
            continue

        dr = (r2 - r1) / steps
        dc = (c2 - c1) / steps

        for step in range(1, steps):
            r = int(r1 + dr * step)
            c = int(c1 + dc * step)
            if 0 <= r < height and 0 <= c < width:
                if grid[r][c] == " " or grid[r][c] == ".":
                    grid[r][c] = "*"  # Path character
                elif grid[r][c] == "-":
                    grid[r][c] = "+"  # Intersection with ideal line

    # Print the chart
    print(f"{'Eff %':<6} | Parallel efficiency chart")
    print("-" * (width + 10))

    for r in range(height):
        # Calculate y-value for this row label
        curr_y = ymax - (r / y_scale)
        row_str = "".join(grid[r])
        print(f"{curr_y:6.1f} | {row_str}")

    # X-axis labels
    print("-" * (width + 10))
    # We want to place labels at their approximate positions
    # We have points at specific x values
    # Let's place a few ticks

    # Create a buffer for x labels
    x_labels = [" "] * width
    for xi in x[::2]:  # Label every other point to avoid overlap
        c = int((xi - xmin) * x_scale)
        lbl = str(xi)
        if c + len(lbl) < width:
            for k, char in enumerate(lbl):
                x_labels[c + k] = char

    print(f"{'nproc':<6} | " + "".join(x_labels))
    print("\nLegend:")
    print("  O : Data point")
    print("  * : Trend line")
    print("  - : Ideal efficiency")
    print("  . : Recommended zone (> 80% Efficiency)")
    print("  + : Intersection with ideal line\n")


def plot_png(x, y, is_gpu):
    if is_gpu == 0:
        device = "CPU"
        tick_space = 128
    elif is_gpu == 1:
        device = "GPU"
        tick_space = 1
    else:
        raise Exception("ERROR: wrong value for is_gpu.")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y, "bo-", label="Parallel Efficiency")
    ax.axhline(y=100, color="k", linestyle="--", label="Ideal Efficiency (100%)")
    ax.axhspan(80, 120, color="green", alpha=0.2, label="Recommended (>80%)", zorder=1)
    ax.set_title("Parallel Efficiency Scaling")
    ax.set_xlabel("Number of Processors (nproc)")
    ax.set_ylabel("Efficiency (%)")
    ax.set_ylim(0, 120)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(tick_space))
    ax.legend()
    ax.grid(True)

    fig.savefig(f"parallel_efficiency_chart_{device}.png")


def predict_vasp(args, pred):
    feats = pred.get_feats()
    feats_to_bool = ["is_hybrid", "is_spin_polarized", "has_soc", "is_ldau"]
    for feat in feats_to_bool:
        if feats[feat]:
            feats[feat] = 1
        else:
            feats[feat] = 0
    feats["algo"] = get_vasp_algo(feats["algo"])

    if args.debug:
        print(feats)

    cpu_cores, gpu_cards = None, None

    for device in range(2):
        MODEL_FILE = get_modelname_vasp(feats, device)
        if os.path.exists(MODEL_FILE):
            model = load(MODEL_FILE)
        else:
            print(f"\033[33mWARNING:\033[0m {MODEL_FILE} does not exist.")
            continue

        if device == 0:
            proc_range = range(128, 4097, 128)
            print("---------- CPU predictions ----------")
        if device == 1:
            proc_range = [1, 2, 3, 4, 6, 8, 9, 12, 15, 16]  # manual set for now
            print("---------- GPU predictions ----------")

        df_scan = pd.DataFrame([feats] * len(proc_range))
        df_scan["nproc"] = list(proc_range)
        df_scan = df_scan[model.feature_names_in_]
        df_scan["Predicted_Wall_Time"] = model.predict(df_scan)

        if device == 0:
            try:
                baseline_row = df_scan[df_scan["nproc"] == 128].iloc[0]
                baseline_time = baseline_row["Predicted_Wall_Time"]
                baseline_cost = baseline_time * 128
            except IndexError:
                print(
                    "Error: Range does not include 128 CPUs. Cannot calculate efficiency baseline."
                )
                sys.exit(1)
        elif device == 1:
            try:
                baseline_row = df_scan[df_scan["nproc"] == 1].iloc[0]
                baseline_time = baseline_row["Predicted_Wall_Time"]
                baseline_cost = baseline_time
            except IndexError:
                print(
                    "Error: Range does not include 1 GPU. Cannot calculate efficiency baseline."
                )
                sys.exit(1)

        df_scan["Efficiency"] = baseline_cost / (
            df_scan["Predicted_Wall_Time"] * df_scan["nproc"]
        )

        df_print = df_scan[df_scan["Efficiency"] >= 0.50]
        print("\n--- Parallel efficiency table ---")
        print(
            df_print.to_string(
                columns=["nproc", "Predicted_Wall_Time", "Efficiency"],
                formatters={
                    "Predicted_Wall_Time": "{:,.2f}".format,
                    "Efficiency": "{:.1%}".format,
                },
                index=False,
            )
        )
        print("---------------------------------")
        print(
            "\nNotes: "
            "\n (1) the predicted wall time may be the same for consecutive"
            "\n     processor counts. This indicates that there is insufficient data for"
            "\n     the regression model to capture the patterns for the particular"
            "\n     processor count."
            "\n"
            "\n (2) nproc: Number of processors (CPU cores or GPU cards)."
            "\n     Predicted_Wall_Time: Predicted wall time per electronic step in seconds."
            "\n     Efficiency: Parallel efficiency, relative to baseline (1 CPU node/1 GPU card)."
            "\n"
        )

        plot_ascii(df_print["nproc"], df_print["Efficiency"] * 100)
        plot_png(df_print["nproc"], df_print["Efficiency"] * 100, device)

        # If the predicted wall time for consecutive processor counts is the same,
        # then it implies insufficient data for the processor count, such that the random forest
        # cannot capture the variations, resulting in the same wall time prediction.
        #
        # Start from the largest possible processor count that predicts 80% parallel efficiency,
        # then check if the prediction is valid by checking if there is actually a speedup.
        # Give a threshold of 5% in case of noise.
        valid_configs = df_scan[df_scan["Efficiency"] >= 0.80].sort_values("nproc")

        if not valid_configs.empty:
            # Start from highest core count.
            best_config = valid_configs.iloc[-1]
            MARGINAL_THRESHOLD = 0.05

            if args.debug:
                print("\n--- Analyzing Marginal Utility ---")

            if len(valid_configs) >= 2:
                for i in range(len(valid_configs) - 2, -1, -1):
                    candidate = valid_configs.iloc[i]

                    current_time = best_config["Predicted_Wall_Time"]
                    new_time = candidate["Predicted_Wall_Time"]

                    speedup_pct = (new_time - current_time) / current_time

                    if args.debug:
                        print(
                            f"  Comparing {int(best_config['nproc'])} -> {int(candidate['nproc'])} processors: "
                            f"Speedup = {speedup_pct:.1%}"
                        )

                    if speedup_pct <= MARGINAL_THRESHOLD and speedup_pct >= 0:
                        best_config = candidate
                    else:
                        pass

            print("******************************************************************")
            print("\n>>> Resource recommendation to acheive >80% parallel efficiency:")
            if device == 0:
                print(f"    Predicted optimal CPUs: {int(best_config['nproc'])}")
                cpu_cores = int(best_config["nproc"])
            elif device == 1:
                print(f"    Predicted optimal GPUs: {int(best_config['nproc'])}")
                gpu_cards = int(best_config["nproc"])
            print(
                f"    Predicted parallel efficiency: {best_config['Efficiency']:.1%}\n"
            )
            print("******************************************************************")
            print("")

        else:
            if device == 0:
                print("\n>>> RECOMMENDATION: Use Baseline (128 CPUs)")
                print("    No configuration above 128 CPUs achieved >80% efficiency.")
                cpu_cores = 128
            elif device == 1:
                print("\n>>> RECOMMENDATION: Use Baseline (1 GPU)")
                print("    No configuration above 1 GPU achieved >80% efficiency.")
                gpu_cards = 1

    # Print some metadata
    pred.print_metadata()

    return cpu_cores, gpu_cards


def predict_qe(args, pred):
    """Predicts resources for Quantum ESPRESSO using ML models."""
    feats = pred.get_feats()
    # Ensure bools are ints
    for feat in ["is_hybrid", "is_spin_polarized", "has_soc"]:
        feats[feat] = 1 if feats[feat] else 0

    if args.debug:
        print(feats)

    cpu_cores, gpu_cards = None, None

    for device in range(2):
        MODEL_FILE = get_modelname_qe(feats, device)
        if os.path.exists(MODEL_FILE):
            model = load(MODEL_FILE)
        else:
            print(f"\033[33mWARNING:\033[0m {MODEL_FILE} does not exist.")
            continue

        if device == 0:
            proc_range = range(128, 4097, 128)
            print("---------- CPU predictions ----------")
        if device == 1:
            proc_range = [1, 2, 3, 4, 6, 8, 9, 12, 15, 16]
            print("---------- GPU predictions ----------")

        df_scan = pd.DataFrame([feats] * len(proc_range))
        df_scan["nproc"] = list(proc_range)
        df_scan = df_scan[model.feature_names_in_]
        df_scan["Predicted_Wall_Time"] = model.predict(df_scan)

        if device == 0:
            try:
                baseline_row = df_scan[df_scan["nproc"] == 128].iloc[0]
                baseline_time = baseline_row["Predicted_Wall_Time"]
                baseline_cost = baseline_time * 128
            except IndexError:
                sys.exit(1)
        elif device == 1:
            try:
                baseline_row = df_scan[df_scan["nproc"] == 1].iloc[0]
                baseline_time = baseline_row["Predicted_Wall_Time"]
                baseline_cost = baseline_time
            except IndexError:
                sys.exit(1)

        df_scan["Efficiency"] = baseline_cost / (
            df_scan["Predicted_Wall_Time"] * df_scan["nproc"]
        )

        df_print = df_scan[df_scan["Efficiency"] >= 0.50]
        print("\n--- Parallel efficiency table ---")
        print(
            df_print.to_string(
                columns=["nproc", "Predicted_Wall_Time", "Efficiency"],
                formatters={
                    "Predicted_Wall_Time": "{:,.2f}".format,
                    "Efficiency": "{:.1%}".format,
                },
                index=False,
            )
        )
        print("---------------------------------")

        plot_ascii(df_print["nproc"], df_print["Efficiency"] * 100)
        plot_png(df_print["nproc"], df_print["Efficiency"] * 100, device)

        valid_configs = df_scan[df_scan["Efficiency"] >= 0.80].sort_values("nproc")

        if not valid_configs.empty:
            best_config = valid_configs.iloc[-1]
            MARGINAL_THRESHOLD = 0.05

            if len(valid_configs) >= 2:
                for i in range(len(valid_configs) - 2, -1, -1):
                    candidate = valid_configs.iloc[i]
                    current_time = best_config["Predicted_Wall_Time"]
                    new_time = candidate["Predicted_Wall_Time"]
                    speedup_pct = (new_time - current_time) / current_time
                    if speedup_pct <= MARGINAL_THRESHOLD and speedup_pct >= 0:
                        best_config = candidate

            if device == 0:
                print(f"    Predicted optimal CPUs: {int(best_config['nproc'])}")
                cpu_cores = int(best_config["nproc"])
            elif device == 1:
                print(f"    Predicted optimal GPUs: {int(best_config['nproc'])}")
                gpu_cards = int(best_config["nproc"])
        else:
            if device == 0:
                cpu_cores = 128
            elif device == 1:
                gpu_cards = 1

    pred.print_metadata()
    return cpu_cores, gpu_cards
