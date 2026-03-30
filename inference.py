import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

# =====================
# CONFIG
# =====================

MODEL_PATH = "loan_transformer_stable.pt"
DATA_PATH = "synthetic_transformer_loan_dataset.parquet"
OUTPUT_PATH = "recommendations.parquet"

MAX_SEQ_LEN = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 2048


# =====================
# MODEL
# =====================

class LoanTransformer(nn.Module):
    def __init__(
        self,
        product_vocab_size,
        feature_dim,
        embed_dim=128
    ):
        super().__init__()
        self.product_emb = nn.Embedding(
            product_vocab_size,
            embed_dim
        )
        self.feature_proj = nn.Linear(
            feature_dim,
            embed_dim
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )
        self.fc = nn.Linear(
            embed_dim,
            product_vocab_size
        )

    def forward(
        self,
        prod_seq,
        feat_seq,
        mask
    ):
        p = self.product_emb(prod_seq)
        f = self.feature_proj(feat_seq)
        x = p + f
        x = self.encoder(
            x,
            src_key_padding_mask=~mask
        )
        last = x[:, -1, :]
        return self.fc(last)


# =====================
# LOAD MODEL
# =====================

# FIX: Added weights_only=False to allow loading scikit-learn objects
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False 
)

scaler = checkpoint["scaler"]
encoders = checkpoint["encoders"]
state_dict = checkpoint["model"]

product_vocab_size = state_dict["product_emb.weight"].shape[0]
feature_dim = state_dict["feature_proj.weight"].shape[1]

model = LoanTransformer(
    product_vocab_size,
    feature_dim
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("model loaded successfully")


# =====================
# LOAD DATA
# =====================

df = pd.read_parquet(DATA_PATH)

df = df.sort_values(
    ["customer_id","loan_rank"]
)

cat_cols = [
    "gender",
    "marital_status",
    "education",
    "profession",
    "channel",
    "income_band",
    "macro_regime"
]

num_cols = [
    "amount",
    "tenure",
    "interest_rate",
    "foir",
    "emi",
    "credit_utilization",
    "time_gap_days",
    "age",
    "income",
    "bank_vintage",
    "delinq_streak",
    "max_dpd"
]


# =====================
# APPLY ENCODERS
# =====================

for col in cat_cols:
    df[col] = encoders[col].transform(
        df[col].astype(str)
    )

df[num_cols] = scaler.transform(
    df[num_cols]
)


# =====================
# SEQUENCE BUILDING
# =====================

def pad_prod(x):
    pad_len = MAX_SEQ_LEN - len(x)
    if pad_len <= 0:
        return x[-MAX_SEQ_LEN:]
    return np.concatenate([
        np.zeros(pad_len),
        x
    ])


def pad_feat(x):
    pad_len = MAX_SEQ_LEN - len(x)
    if pad_len <= 0:
        return x[-MAX_SEQ_LEN:]
    return np.vstack([
        np.zeros(
            (pad_len,x.shape[1])
        ),
        x
    ])


def pad_mask(length):
    m = np.zeros(MAX_SEQ_LEN)
    m[-length:] = 1
    return m


customer_sequences = []

for cid, grp in df.groupby("customer_id"):
    prod_seq = grp["product_id"].values
    feat_seq = grp[num_cols+cat_cols].values
    customer_sequences.append(
        (cid, prod_seq, feat_seq)
    )

print(
    "customers:",
    len(customer_sequences)
)


# =====================
# INFERENCE
# =====================

results = []

for i in tqdm(
    range(0,len(customer_sequences),BATCH_SIZE)
):
    batch = customer_sequences[i:i+BATCH_SIZE]
    prod_batch = []
    feat_batch = []
    mask_batch = []
    ids = []
    
    for cid,p,f in batch:
        prod_batch.append(pad_prod(p))
        feat_batch.append(pad_feat(f))
        mask_batch.append(pad_mask(len(p)))
        ids.append(cid)
        
    prod_batch = torch.tensor(
        prod_batch
    ).long().to(DEVICE)
    
    feat_batch = torch.tensor(
        feat_batch
    ).float().to(DEVICE)
    
    mask_batch = torch.tensor(
        mask_batch
    ).bool().to(DEVICE)
    
    with torch.no_grad():
        logits = model(
            prod_batch,
            feat_batch,
            mask_batch
        )
        probs = torch.softmax(
            logits,
            dim=1
        )
        
    top3 = torch.topk(
        probs,
        3
    )
    
    idx = top3.indices.cpu().numpy()
    val = top3.values.cpu().numpy()
    
    for j in range(len(ids)):
        results.append({
            "customer_id":ids[j],
            "rec1":int(idx[j][0]),
            "rec2":int(idx[j][1]),
            "rec3":int(idx[j][2]),
            "prob1":float(val[j][0]),
            "prob2":float(val[j][1]),
            "prob3":float(val[j][2])
        })


# =====================
# SAVE
# =====================

pd.DataFrame(results).to_parquet(
    OUTPUT_PATH,
    index=False
)

print(
    "saved:",
    OUTPUT_PATH
)