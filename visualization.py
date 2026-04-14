import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd
import plotly.express as px


def export_and_plot(pareto_front, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)

    risks = [ind["objectives"][1] for ind in pareto_front]
    returns = [-ind["objectives"][0] for ind in pareto_front]
    crowding = [ind["crowding_distance"] for ind in pareto_front]

    df = pd.DataFrame({
        "Risk": risks,
        "Return": returns,
        "CrowdingDistance": crowding
    })

    df.to_csv(os.path.join(output_dir, "pareto_front.csv"), index=False)
    df.to_excel(os.path.join(output_dir, "pareto_front.xlsx"), index=False)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        df["Risk"], df["Return"],
        c=df["CrowdingDistance"],
        cmap="viridis",
        s=80,
        edgecolors="black"
    )
    plt.colorbar(scatter, label="Crowding Distance")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlabel("Risk")
    plt.ylabel("Return")
    plt.title("Pareto Front - NSGA-II")
    plt.savefig(os.path.join(output_dir, "pareto_front_static.png"), dpi=300)
    plt.close()

    fig = px.scatter(
        df, x="Risk", y="Return",
        color="CrowdingDistance",
        color_continuous_scale="viridis",
        title="Pareto Front - NSGA-II (Interactive)"
    )
    fig.write_html(os.path.join(output_dir, "pareto_front_interactive.html"))