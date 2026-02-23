# ============================================================
# GeForce NOW - Prescriptive Capacity Allocation
# Part 3: CP-SAT Constraint Optimization
# ============================================================
# Input:  outputs/user_segments.csv  (from Part 2)
# Output: outputs/capacity_plan.csv
#         outputs/eda/capacity_allocation.png
#         outputs/eda/capacity_vs_demand.png
# ============================================================
# Install: pip install ortools
# ============================================================

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from ortools.sat.python import cp_model

warnings.filterwarnings("ignore")

OUTPUT_DIR = "outputs/eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Simulation Parameters
# ============================================================

# Regions modeled after real GeForce NOW infrastructure zones
REGIONS = ["US-West", "US-East", "EU-West", "EU-Central", "APAC"]

# Time slots: 24 hours in 4-hour blocks
TIME_SLOTS = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]

# GPU server cost per slot per region (USD, relative to US-West baseline)
SERVER_COST = {
    "US-West":    1.00,
    "US-East":    0.95,
    "EU-West":    1.10,
    "EU-Central": 1.05,
    "APAC":       1.20,
}

# SLA: maximum tolerable load factor per server unit
MAX_LOAD_FACTOR = 0.85

# Minimum reserved capacity per region (baseline always-on servers)
MIN_SERVERS = 2

# Maximum servers per region (infrastructure ceiling)
MAX_SERVERS = 20

# Cost per server unit per time slot
COST_PER_SERVER = 10


# ============================================================
# Step 1: Load Segment Data & Simulate Demand
# ============================================================

def load_segments(path="outputs/user_segments.csv"):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} users across {df['segment'].nunique()} segments.")
    return df


def simulate_demand(df):
    """
    Simulate hourly regional demand based on segment size, churn risk,
    and realistic gaming usage patterns by time of day.

    Each segment contributes differently to server load:
    - power_user:     high sustained demand
    - casual_gamer:   peak evening demand
    - at_risk:        declining demand, modeled as partial load
    - churned_likely: minimal demand
    """

    segment_load = {
        "power_user":     1.5,
        "casual_gamer":   1.0,
        "at_risk":        0.6,
        "churned_likely": 0.2,
    }

    # Time-of-day multipliers (gaming peaks in evenings)
    slot_multipliers = {
        "00-04": 0.3,
        "04-08": 0.2,
        "08-12": 0.5,
        "12-16": 0.7,
        "16-20": 1.0,
        "20-24": 1.3,
    }

    # Regional user distribution (approximate real-world split)
    region_weights = {
        "US-West":    0.20,
        "US-East":    0.25,
        "EU-West":    0.20,
        "EU-Central": 0.15,
        "APAC":       0.20,
    }

    segment_counts = df["segment"].value_counts().to_dict()
    avg_risk = df.groupby("segment")["churn_risk_score"].mean().to_dict()

    demand = {}
    for region in REGIONS:
        demand[region] = {}
        for slot in TIME_SLOTS:
            total = 0.0
            for seg, count in segment_counts.items():
                load = segment_load.get(seg, 1.0)
                risk_factor = 1.0 - avg_risk.get(seg, 0.0) * 0.3
                total += count * load * risk_factor
            demand[region][slot] = (
                total
                * region_weights[region]
                * slot_multipliers[slot]
            )

    demand_df = pd.DataFrame(demand).T
    demand_df.index.name = "region"
    demand_df = demand_df[TIME_SLOTS]

    print("\nSimulated demand (user-load units) by region and time slot:")
    print(demand_df.round(0).astype(int).to_string())

    return demand_df


# ============================================================
# Step 2: CP-SAT Optimization
# ============================================================

def normalize_demand(demand_df):
    """
    Normalize raw demand values to a [MIN_SERVERS, MAX_SERVERS] integer scale.
    This maps peak demand to MAX_SERVERS * MAX_LOAD_FACTOR, ensuring the
    optimization problem is always feasible regardless of dataset size.
    """
    raw_max = demand_df.values.max()
    raw_min = demand_df.values.min()

    # Target range: map demand into server units that fit within MAX_SERVERS
    target_max = MAX_SERVERS * MAX_LOAD_FACTOR
    target_min = MIN_SERVERS * MAX_LOAD_FACTOR

    normalized = (demand_df - raw_min) / (raw_max - raw_min + 1e-9)
    scaled = normalized * (target_max - target_min) + target_min

    return scaled.round(2)


def optimize_capacity(demand_df):
    """
    Use CP-SAT to find the minimum-cost server allocation across
    regions and time slots that satisfies demand under SLA constraints.

    Decision variable: servers[r][t] = number of server units allocated
                       to region r during time slot t

    Objective: minimize total cost = sum(servers[r][t] * cost[r])

    Constraints:
      1. servers[r][t] >= MIN_SERVERS  (always-on baseline)
      2. servers[r][t] <= MAX_SERVERS  (infrastructure ceiling)
      3. servers[r][t] * MAX_LOAD_FACTOR >= demand[r][t]
         (SLA: normalized demand must be covered within load tolerance)
      4. |servers[r][t+1] - servers[r][t]| <= 3  (smooth ramp constraint)
    """

    demand_normalized = normalize_demand(demand_df)

    model = cp_model.CpModel()

    regions = demand_normalized.index.tolist()
    slots = demand_normalized.columns.tolist()

    # Decision variables (integer number of server units)
    servers = {}
    for r in regions:
        for t in slots:
            servers[(r, t)] = model.NewIntVar(
                MIN_SERVERS, MAX_SERVERS, f"servers_{r}_{t}"
            )

    # Constraint 1: SLA — servers * load_factor must cover normalized demand
    # Multiply both sides by 100 to work in integers (CP-SAT requires integers)
    capacity_val = int(MAX_LOAD_FACTOR * 100)
    for r in regions:
        for t in slots:
            demand_val = int(demand_normalized.loc[r, t] * 100)
            model.Add(servers[(r, t)] * capacity_val >= demand_val)

    # Constraint 2: Smooth scaling - limit ramp between adjacent slots
    for r in regions:
        for i in range(len(slots) - 1):
            t_curr = slots[i]
            t_next = slots[i + 1]
            model.Add(servers[(r, t_next)] - servers[(r, t_curr)] <= 3)
            model.Add(servers[(r, t_curr)] - servers[(r, t_next)] <= 3)

    # Objective: minimize total weighted server cost
    cost_terms = []
    for r in regions:
        region_cost = int(SERVER_COST[r] * COST_PER_SERVER * 100)
        for t in slots:
            cost_terms.append(servers[(r, t)] * region_cost)

    model.Minimize(sum(cost_terms))

    # Solve
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(
            f"CP-SAT solver did not find a feasible solution. Status: {solver.StatusName(status)}"
        )

    print(f"\nSolver status: {solver.StatusName(status)}")
    print(f"Objective (total cost x100): {solver.ObjectiveValue():,.0f}")

    # Extract results
    results = []
    for r in regions:
        for t in slots:
            allocated = solver.Value(servers[(r, t)])
            demand_val = demand_normalized.loc[r, t]
            utilization = demand_val / (allocated * MAX_LOAD_FACTOR)
            cost = allocated * SERVER_COST[r] * COST_PER_SERVER
            results.append({
                "region": r,
                "time_slot": t,
                "servers_allocated": allocated,
                "demand_load": round(demand_val, 1),
                "utilization_pct": round(min(utilization * 100, 100), 1),
                "slot_cost_usd": round(cost, 2),
            })

    plan_df = pd.DataFrame(results)

    total_cost = plan_df["slot_cost_usd"].sum()
    avg_utilization = plan_df["utilization_pct"].mean()

    print(f"Total allocation cost (all regions, all slots): ${total_cost:,.2f}")
    print(f"Average server utilization: {avg_utilization:.1f}%")

    return plan_df, total_cost, avg_utilization


# ============================================================
# Step 3: Visualization
# ============================================================

def plot_capacity_allocation(plan_df):
    pivot = plan_df.pivot(index="region", columns="time_slot", values="servers_allocated")
    pivot = pivot[TIME_SLOTS]

    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(pivot.values, cmap="YlGn", aspect="auto")

    ax.set_xticks(range(len(TIME_SLOTS)))
    ax.set_xticklabels(TIME_SLOTS)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Optimized Server Allocation — GeForce NOW Regions")
    ax.set_xlabel("Time Slot (UTC)")
    ax.set_ylabel("Region")

    for i in range(len(pivot.index)):
        for j in range(len(TIME_SLOTS)):
            ax.text(j, i, str(pivot.values[i, j]),
                    ha="center", va="center", fontsize=9)

    plt.colorbar(im, ax=ax, label="Servers Allocated")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/capacity_allocation.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_demand_vs_capacity(plan_df):
    fig, axes = plt.subplots(1, len(REGIONS), figsize=(18, 4), sharey=False)
    fig.suptitle("Demand vs Allocated Capacity by Region", fontsize=12)

    for ax, region in zip(axes, REGIONS):
        region_df = plan_df[plan_df["region"] == region].set_index("time_slot")
        region_df = region_df.loc[TIME_SLOTS]

        ax.bar(TIME_SLOTS, region_df["servers_allocated"],
               color="#76b900", alpha=0.8, label="Allocated Servers")
        ax2 = ax.twinx()
        ax2.plot(TIME_SLOTS, region_df["utilization_pct"],
                 color="#e53935", marker="o", linewidth=1.5, label="Utilization %")
        ax2.set_ylim(0, 110)
        ax2.set_ylabel("Utilization %", fontsize=8)

        ax.set_title(region, fontsize=10)
        ax.set_xlabel("Time Slot")
        ax.set_ylabel("Servers", fontsize=8)
        ax.tick_params(axis="x", rotation=45, labelsize=7)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/capacity_vs_demand.png", dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================
# Step 4: Save Outputs
# ============================================================

def save_outputs(plan_df):
    plan_df.to_csv("outputs/capacity_plan.csv", index=False)
    print("\nCapacity plan saved to outputs/capacity_plan.csv")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    mlflow.set_experiment("GeForceNOW_Capacity_Optimization")

    df = load_segments()
    demand_df = simulate_demand(df)

    with mlflow.start_run(run_name="CPSAT_Capacity_Optimizer"):
        plan_df, total_cost, avg_utilization = optimize_capacity(demand_df)

        mlflow.log_params({
            "regions": len(REGIONS),
            "time_slots": len(TIME_SLOTS),
            "max_load_factor": MAX_LOAD_FACTOR,
            "min_servers": MIN_SERVERS,
            "max_servers": MAX_SERVERS,
            "cost_per_server": COST_PER_SERVER,
        })
        mlflow.log_metrics({
            "total_cost_usd": round(total_cost, 2),
            "avg_utilization_pct": round(avg_utilization, 2),
            "total_servers_allocated": int(plan_df["servers_allocated"].sum()),
        })

        mlflow.log_dict(
            plan_df.to_dict(orient="records"),
            "capacity_plan.json"
        )

    print("\nAllocation summary by region:")
    summary = plan_df.groupby("region").agg(
        avg_servers=("servers_allocated", "mean"),
        peak_servers=("servers_allocated", "max"),
        total_cost=("slot_cost_usd", "sum"),
        avg_utilization=("utilization_pct", "mean"),
    ).round(2)
    print(summary.to_string())

    plot_capacity_allocation(plan_df)
    plot_demand_vs_capacity(plan_df)
    save_outputs(plan_df)

    print("\nPart 3 complete.")
    print("To view MLflow runs: mlflow ui -> http://localhost:5000")