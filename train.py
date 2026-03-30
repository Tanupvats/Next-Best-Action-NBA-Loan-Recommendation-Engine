import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

# =====================
# CONFIG
# =====================

DATA_PATH = "synthetic_transformer_loan_dataset.parquet"

MAX_SEQ_LEN = 10

BATCH_SIZE = 512

EMBED_DIM = 128

EPOCHS = 10

LR = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =====================
# LOAD DATA
# =====================

df = pd.read_parquet(DATA_PATH)

df = df.sort_values(

    ["customer_id","loan_rank"]

)


# =====================
# CATEGORICAL ENCODING
# =====================

cat_cols = [

"gender",

"marital_status",

"education",

"profession",

"channel",

"income_band",

"macro_regime"

]

encoders = {}

for col in cat_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col].astype(str))

    encoders[col] = le


# =====================
# NUMERIC FEATURES
# =====================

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

# clip extreme values

df[num_cols] = df[num_cols].clip(-1e6,1e6)

# normalize

scaler = StandardScaler()

df[num_cols] = scaler.fit_transform(

df[num_cols]

)


PRODUCT_VOCAB_SIZE = df["product_id"].nunique()


# =====================
# BUILD TRAIN SEQUENCES
# =====================

sequences = []

targets = []


for cid,grp in df.groupby("customer_id"):

    prod_seq = grp["product_id"].values

    feat_seq = grp[num_cols+cat_cols].values

    for i in range(1,len(prod_seq)):

        sequences.append(

            (prod_seq[:i],feat_seq[:i])

        )

        targets.append(prod_seq[i])


# =====================
# DATASET
# =====================

class LoanDataset(Dataset):

    def pad_prod(self,x):

        pad_len = MAX_SEQ_LEN-len(x)

        if pad_len<=0:

            return x[-MAX_SEQ_LEN:]

        return np.concatenate(

            [np.zeros(pad_len),x]

        )

    def pad_feat(self,x):

        pad_len = MAX_SEQ_LEN-len(x)

        if pad_len<=0:

            return x[-MAX_SEQ_LEN:]

        return np.vstack(

            [

                np.zeros(

                    (pad_len,x.shape[1])

                ),

                x

            ]

        )

    def pad_mask(self,x):

        mask = np.zeros(MAX_SEQ_LEN)

        mask[-len(x):]=1

        return mask

    def __init__(self,seq,tgt):

        self.seq=seq

        self.tgt=tgt

    def __len__(self):

        return len(self.seq)

    def __getitem__(self,i):

        p,f = self.seq[i]

        return (

            torch.tensor(

                self.pad_prod(p)

            ).long(),

            torch.tensor(

                self.pad_feat(f)

            ).float(),

            torch.tensor(

                self.pad_mask(p)

            ).bool(),

            torch.tensor(

                self.tgt[i]

            ).long()

        )


dataset = LoanDataset(

sequences,

targets

)

loader = DataLoader(

dataset,

batch_size=BATCH_SIZE,

shuffle=True

)


# =====================
# MODEL
# =====================

class LoanTransformer(nn.Module):

    def __init__(self):

        super().__init__()

        self.product_emb = nn.Embedding(

            PRODUCT_VOCAB_SIZE,

            EMBED_DIM

        )

        self.feature_proj = nn.Linear(

            len(num_cols)+len(cat_cols),

            EMBED_DIM

        )

        encoder_layer = nn.TransformerEncoderLayer(

            d_model=EMBED_DIM,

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

            EMBED_DIM,

            PRODUCT_VOCAB_SIZE

        )

    def forward(

        self,

        prod_seq,

        feat_seq,

        mask

    ):

        p = self.product_emb(prod_seq)

        f = self.feature_proj(feat_seq)

        x = p+f

        x = self.encoder(

            x,

            src_key_padding_mask=~mask

        )

        last = x[:,-1,:]

        return self.fc(last)


model = LoanTransformer().to(DEVICE)

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LR

)


# =====================
# TRAIN LOOP
# =====================

loss_history = []


for epoch in range(EPOCHS):

    total_loss = 0

    for prod_seq,feat_seq,mask,target in tqdm(loader):

        prod_seq = prod_seq.to(DEVICE)

        feat_seq = feat_seq.to(DEVICE)

        mask = mask.to(DEVICE)

        target = target.to(DEVICE)

        optimizer.zero_grad()

        logits = model(

            prod_seq,

            feat_seq,

            mask

        )

        loss = loss_fn(

            logits,

            target

        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(

            model.parameters(),

            1.0

        )

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss/len(loader)

    loss_history.append(avg_loss)

    print(

        f"epoch {epoch} loss {avg_loss:.4f}"

    )


torch.save(

{

"model":model.state_dict(),

"scaler":scaler,

"encoders":encoders

},

"loan_transformer_stable.pt"

)

print("training complete")