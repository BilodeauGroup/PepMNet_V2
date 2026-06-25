#%%
import torch
import pandas as pd

def load_state_dict(path):
    ckpt = torch.load(path, map_location="cpu")

    if isinstance(ckpt, dict) and any(k in ckpt for k in ["state_dict", "model_state_dict", "model", "net"]):
        for k in ["state_dict", "model_state_dict", "model", "net"]:
            if k in ckpt:
                return ckpt[k]
    return ckpt


def extract_df(state_dict):
    rows = []

    for name, tensor in state_dict.items():
        rows.append([
            name,
            tuple(tensor.shape),
            tensor.numel(),
            tensor.numel() * 4 / (1024**2)
        ])

    df = pd.DataFrame(rows, columns=["parameter", "shape", "num_params", "size_MB"])
    return df.sort_values("num_params", ascending=False)


# paths
path_A = "000_AmpHGT_Ruiz_balanced_300_epoch_70_batch/best_model_weights_fold_1.pth"
path_B = "000_PepMNet_NoN_ft_toTL/best_model_weights_fold_1.pth"

df_A = extract_df(load_state_dict(path_A))
df_B = extract_df(load_state_dict(path_B))

# merge by parameter name
cmp = pd.merge(
    df_A[["parameter", "shape", "num_params"]],
    df_B[["parameter", "shape", "num_params"]],
    on="parameter",
    how="outer",
    suffixes=("_AmpHGT", "_PepMNet")
)

cmp["same_shape"] = cmp["shape_AmpHGT"] == cmp["shape_PepMNet"]
cmp["same_size"] = cmp["num_params_AmpHGT"] == cmp["num_params_PepMNet"]

cmp = cmp.sort_values("num_params_AmpHGT", ascending=False)

print(cmp)

# %%
