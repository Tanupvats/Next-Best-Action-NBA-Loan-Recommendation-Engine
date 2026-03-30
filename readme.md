# Next-Best-Action (NBA) Loan Recommendation Engine

An end-to-end, production-ready deep learning pipeline designed to predict the next financial product for a customer based on their sequential transaction history and evolving risk profile. This project leverages **Transformer Architectures** to capture long-term temporal dependencies in customer behavior, translating raw AI probabilities into actionable business signals.

---

## Overview
Traditional recommendation systems often treat customer actions as isolated events. This engine treats a customer's financial journey as a **sequence**, using self-attention mechanisms to understand how past product holdings (e.g., an Auto Loan 2 years ago) influence the current propensity for a new product (e.g., a Personal Loan or Insurance).

### Key Business Outcomes:
* **Precision Targeting:** High-confidence lead generation for sales teams.
* **Revenue Optimization:** Prioritizing outreach based on "Expected Revenue" (Confidence × Margin).
* **Risk Mitigation:** Real-time filtering of recommendations for customers with high DPD (Days Past Due).
* **Cross-Sell Strategy:** Identifying "Multi-Product" opportunities where a customer shows high affinity for multiple products simultaneously.

## Demo Video

### ▶ Demo

[![Watch Demo](demo_insight.gif)](https://drive.google.com/file/d/17XNLQ99mtwCx6ozWvDipU_-smBEFTXKq/view?usp=drive_link)


---

## Architecture & Technical Workflow

[![Flow Diagram](architecture_of_the_system.png)]()

The system is divided into three distinct phases:

### 1. Training Phase (`train_amp.py`)
* **Model:** A custom `LoanTransformer` utilizing a 4-layer Transformer Encoder with 8 attention heads.
* **Feature Fusion:** Combines categorical embeddings (Product IDs) with continuous feature projections (Income, Credit Score, DPD).
* **Optimization:** Uses **Automatic Mixed Precision (AMP)** for 2x-3x faster training on NVIDIA GPUs without losing accuracy.
* **Artifacts:** Exports a serialized `.pt` file containing model weights, Scikit-learn scalers, and label encoders.

### 2. Inference Phase (`inference.py`)
* **Sequential Scoring:** Generates Top-3 product recommendations for the entire customer base.
* **Probabilistic Output:** Converts raw model logits into calibrated confidence scores (0.0 - 1.0).
* **Parquet Integration:** High-speed data writing using the Parquet format for downstream analytics.

### 3. Intelligence Layer (`customer_intelligence_app.py`)
* **Interactive Dashboard:** A Streamlit-based UI for executives and campaign managers.
* **Multi-Objective Analysis:** Visualizes the "Pareto Front" of Risk vs. Revenue.
* **Graph Analytics:** Maps product affinities using NetworkX to identify complementary product bundles.
* **Customer Deep-Dive:** A dedicated search tab to view individual risk profiles and personalized "Next-Best-Action" bars.

---

## 🛠️ Tech Stack
* **Deep Learning:** PyTorch (Transformer Encoders, AMP)
* **Data Processing:** Pandas, NumPy, FastParquet
* **Machine Learning:** Scikit-Learn (Preprocessing)
* **Visualization:** Plotly, Streamlit, Matplotlib
* **Network Analysis:** NetworkX

---

[![Flow Diagram](training_and_inference.png)]()


## Project Structure
```text
├── synthetic_transformer_loan_dataset.parquet  # Raw customer journey data
├── loan_transformer_stable.pt 
├── train.py                                    # Optimized training script
├── inference.py                                    # Batch scoring & recommendation script
├── customer_intelligence_app.py                    # Streamlit business dashboard
└── README.md                                       # Project documentation
```

---

## Getting Started

### 1. Prerequisites
Ensure you have Python 3.9+ and the following libraries:
```bash
pip install torch pandas numpy plotly streamlit networkx scikit-learn fastparquet tqdm
```

### 2. Execute Training
Run the mixed-precision training script to generate your model:
```bash
python train.py
```

### 3. Generate Recommendations
Run the inference script to score your customer base:
```bash
python inference.py
```

### 4. Launch Intelligence Dashboard
Start the interactive UI to explore business signals:
```bash
streamlit run insight.py
```

---

## Dashboard Insights Included
* **Portfolio Mix:** Distribution of recommended products vs. historical holdings.
* **Policy Drift:** Heatmap identifying shifts in model strategy compared to historical patterns.
* **Segment Fingerprints:** Radar charts showing the behavioral DNA of different customer segments.
* **Campaign Export:** One-click download of "Campaign Ready" lists for CRM integration.

---

