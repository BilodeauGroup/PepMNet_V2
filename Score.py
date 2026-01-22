#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file_path = "results_algorithm/v2/Candidates_NCAA_substitutions_up70_low50_15_sequences.csv" #Enter .csv file path here
output_name = "results_algorithm/v2/Candidates_NCAA_substitutions_up70_low50_15_sequences_with_costs.csv"
AADB_df = pd.read_excel("amino_acids_library.xlsx", usecols="C:E,L") #open amino acid data base to acquire costs

# Rename columns for convenience
AADB_df.columns = ["class", "notation", "name", "cost_raw"]

#define data frame from .csv file
candidates_df = pd.read_csv(
    file_path,
    usecols=[
        "Sequence",
        "μ_Score_1",
        "μ_Score_2",
        "μ_Score_3", 
        "Sum_σ",
        "μ_Distances",
    ],
    encoding="utf-8"  # usually safe for Greek characters
)


AADB_df["notation"] = AADB_df["notation"].astype(str).str.strip()

# Clean cost: remove $/commas, convert to numeric
AADB_df["Costs"] = pd.to_numeric(
    AADB_df["cost_raw"].astype(str).str.replace(r"[\$,]", "", regex=True).str.strip(),
    errors="coerce"
)

# Drop amino acids that don't have a valid cost
AADB_df = AADB_df.dropna(subset=["Costs"])

# You already made numeric Costs + dropped NaNs, so now:
cost_lookup = AADB_df.set_index("notation")["Costs"].to_dict()

def tokenize_sequence(seq: str):
    """
    Turn a sequence string into a list of amino-acid tokens, respecting case and braces.

    Rules:
      - Uppercase / lowercase single letters are distinct tokens.
      - '{...}' groups (e.g. '{Xx}', '{Dy-x}') are single tokens.
      - '{am}' is ignored (removed).
    """
    if not isinstance(seq, str):
        return []

    seq = seq.strip()
    tokens = []
    i = 0
    n = len(seq)

    while i < n:
        ch = seq[i]
        if ch == "{":
            # Find closing brace
            j = seq.find("}", i + 1)
            if j == -1:
                # Malformed: treat rest as one token
                token = seq[i:]
                i = n
            else:
                token = seq[i : j + 1]
                i = j + 1

            # Skip {am} specifically
            if token == "{am}":
                continue

            tokens.append(token)

        else:
            # Single-character token
            tokens.append(ch)
            i += 1

    return tokens

def sequence_cost_stats(seq: str, cost_lookup: dict):
    """
    For a given peptide sequence, compute:
      - total_cost
      - mean_cost
      - std_cost
      - var_cost
    based on per-token costs from cost_lookup.

    Returns (total_cost, mean_cost, std_cost, var_cost),
    or (None, None, None, None) if ANY token is missing a cost.
    """
    tokens = tokenize_sequence(seq)
    if not tokens:
        return (None, None, None, None)

    costs = []
    for tok in tokens:
        c = cost_lookup.get(tok, None)
        if c is None:
            # If you prefer to ignore unknown tokens instead of failing,
            # you could `continue` here and then handle an empty costs list.
            return (None, None, None, None)
        costs.append(c)

    if not costs:
        return (None, None, None, None)

    arr = np.array(costs, dtype=float)

    total_cost = arr.sum()
    mean_cost = arr.mean()
    std_cost = arr.std(ddof=0)  # population std
    var_cost = arr.var(ddof=0)

    return (total_cost, mean_cost, std_cost, var_cost)

# Cleaned sequence string that just removes {am} but keeps other mods
candidates_df["sequence_clean"] = (
    candidates_df["Sequence"]
    .astype(str)
    .str.replace("{am}", "", regex=False)
    .str.strip()
)

# Apply the cost stats
stats = candidates_df["Sequence"].apply(
    lambda s: sequence_cost_stats(s, cost_lookup)
)

candidates_df[["total_cost", "mean_cost", "std_cost", "var_cost"]] = pd.DataFrame(
    stats.tolist(),
    index=candidates_df.index,
)

# Drop sequences that use any amino acid / token without a known cost
candidates_df = candidates_df.dropna(subset=["total_cost"])

print(
    candidates_df[
        ["Sequence", "μ_Score_1", "μ_Score_2", "μ_Score_3", "Sum_σ", "μ_Distances", "sequence_clean", "total_cost", "mean_cost", "std_cost", "var_cost"]
    ]
)

candidates_df_only =candidates_df.iloc[:, :-3].drop(columns=['sequence_clean'])

candidates_df_only.to_csv(output_name, index=False)

eps = 1e-8

# --- μ1, μ2, μ3 goodness (higher is better) ---
for k in [1, 2, 3]:
    col = f"μ_Score_{k}"
    mu_raw = candidates_df[col]
    mu_min, mu_max = mu_raw.min(), mu_raw.max()
    candidates_df[f"g_mu{k}"] = (mu_raw - mu_min) / (mu_max - mu_min + eps)

# --- σ goodness (lower is better) ---
sigma_raw = candidates_df["Sum_σ"]
sigma_min, sigma_max = sigma_raw.min(), sigma_raw.max()
sigma_bad = (sigma_raw - sigma_min) / (sigma_max - sigma_min + eps)
candidates_df["g_sigma"] = 1.0 - sigma_bad

# --- distance goodness (assuming lower distance = better) ---
dist_raw = candidates_df["μ_Distances"]
dist_min, dist_max = dist_raw.min(), dist_raw.max()
dist_bad = (dist_raw - dist_min) / (dist_max - dist_min + eps)
candidates_df["g_dist"] = 1.0 - dist_bad

# --- cost goodness (lower total_cost = better) ---
cost_raw = candidates_df["total_cost"]
#will make this into log scale since cost's range spans quite a lot
cost_min, cost_max = np.log(cost_raw.min()), np.log(cost_raw.max())
cost_bad = (np.log(cost_raw) - cost_min) / (cost_max - cost_min + eps)
candidates_df["g_cost"] = 1.0 - cost_bad

# Weights (tune these)
w_mu1   = 0.25
w_mu2   = w_mu1
w_mu3   = 0.20
w_sigma = 0.15
w_dist  = 0.10
w_cost  = (1-w_mu1-w_mu2-w_mu3-w_sigma-w_dist) #0.05

# Normalize to sum to 1
w_sum = w_mu1 + w_mu2 + w_mu3 + w_sigma + w_dist + w_cost
w_mu1, w_mu2, w_mu3, w_sigma, w_dist, w_cost = [
    w / w_sum for w in (w_mu1, w_mu2, w_mu3, w_sigma, w_dist, w_cost)
]

# Final Score
candidates_df["Score"] = (
    w_mu1   * candidates_df["g_mu1"] +
    w_mu2   * candidates_df["g_mu2"] +
    w_mu3   * candidates_df["g_mu3"] +
    w_sigma * candidates_df["g_sigma"] +
    w_dist  * candidates_df["g_dist"] +
    w_cost  * candidates_df["g_cost"]
)

# Look at the best sequences
print(
    candidates_df[
        [
            "Sequence",
            "μ_Score_1",
            "μ_Score_2",
            "μ_Score_3",
            "Sum_σ",
            "μ_Distances",
            "total_cost",
            "Score",
            "std_cost"
        ]
    ].sort_values("Score", ascending=False)
)

# Choose the order of features
feature_cols = ["g_mu1", "g_mu2", "g_mu3", "g_sigma", "g_dist", "g_cost"]

# Matrix of shape (n_sequences, 6)
G = candidates_df[feature_cols].to_numpy()


def compute_scores(candidates_df, weight_dict):
    """
    weight_dict: e.g. {"g_mu1": 0.25, "g_mu2": 0.25, "g_mu3": 0.10,
                       "g_sigma": 0.15, "g_dist": 0.10, "g_cost": 0.15}
    Returns a numpy array of scores (one per row).
    """
    # Ensure we follow the same feature order
    feature_cols = ["g_mu1", "g_mu2", "g_mu3", "g_sigma", "g_dist", "g_cost"]
    G = candidates_df[feature_cols].to_numpy()

    # Build weight vector in same order and normalize
    w = np.array([weight_dict[col] for col in feature_cols], dtype=float)
    w = w / w.sum()

    scores = G @ w
    return scores

#constant ratio 1:1:0.6:0.4:0.4:0.6

base_weights = {
    "g_mu1": 0.25,
    "g_mu2": 0.25,
    "g_mu3": 0.20,
    "g_sigma": 0.15,
    "g_dist": 0.1,
    "g_cost": 0.05,
}

# Values of cost weight we want to explore
cost_weights = np.linspace(0.0, 1, 13)  # 0.00, 0.05, ..., 0.60

# you can vary a single parameter and see what it looks like visually here, change the var variable
var = "g_mu2"

all_scores = []  # list of score arrays, one per cost weight

for w_cost in cost_weights:
    w = base_weights.copy()
    w[var] = w_cost

    # Renormalize others to fill the remaining 1 - w_cost, preserving ratios
    other_keys = [k for k in w.keys() if k != var]
    sum_base_others = sum(base_weights[k] for k in other_keys)
    
    if sum_base_others == 0:
        raise ValueError("Base weights for non-cost terms sum to zero.")

    for k in other_keys:
        w[k] = (base_weights[k] / sum_base_others) * (1.0 - w_cost)

    scores = compute_scores(candidates_df, w)
    all_scores.append(scores)

all_scores = np.column_stack(all_scores)  # shape: (n_sequences, len(cost_weights))

# Baseline scores (using original base_weights)
baseline_scores = compute_scores(candidates_df, base_weights)
candidates_df["Score_base"] = baseline_scores

# Indices of top 5 sequences under baseline
top_k = 5
top_idx = np.argsort(baseline_scores)[-top_k:]

plt.figure()
for idx in top_idx:
    seq_label = candidates_df.iloc[idx]["Sequence"]
    seq_scores = all_scores[idx, :]
    plt.plot(cost_weights, seq_scores, marker="o", label=seq_label)

# 🔹 Vertical line at the “all weights equal” point
num_features = 6  # g_mu1, g_mu2, g_mu3, g_sigma, g_dist, g_cost
equal_weight = 1.0 / num_features

plt.axvline(equal_weight, linestyle="--")

# Optional: annotate it
ymin, ymax = plt.ylim()
plt.text(
    equal_weight,
    ymax,
    " equal weights\nw = 1/6",
    rotation=90,
    va="top",
    ha="right",
)

plt.xlabel(var)
plt.ylabel("Score")
plt.title("Score vs cost weight for top candidates")
plt.legend()
plt.grid(True)
plt.show()
# %%
