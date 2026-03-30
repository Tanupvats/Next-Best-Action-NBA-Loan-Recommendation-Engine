import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import os

# -----------------------------------------------------------------------------
# 1. App Configuration & Setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Loan Inference & Business Insights",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("💼 AI Loan Inference & Business Insights")
st.markdown("Interactive dashboard for campaign targeting, cross-sell strategy, and credit policy optimization.")

# -----------------------------------------------------------------------------
# 2. Data Loading & Fallback Generation
# -----------------------------------------------------------------------------
PRODUCT_MAP = {
    0: "Personal Loan",
    1: "Credit Card",
    2: "Auto Loan",
    3: "Home Loan",
    4: "Business Loan",
    5: "Education Loan",
    6: "Gold Loan",
    7: "Consumer Durable Loan",
    8: "Two-Wheeler Loan",
    9: "Loan Against Property"
}

@st.cache_data
def load_data():
    """Loads parquet files or generates mock data if files don't exist."""
    if os.path.exists("synthetic_transformer_loan_dataset.parquet") and os.path.exists("recommendations.parquet"):
        df = pd.read_parquet("synthetic_transformer_loan_dataset.parquet")
        rec = pd.read_parquet("recommendations.parquet")
        latest_profile = df.sort_values(["customer_id", "loan_rank"]).groupby("customer_id").tail(1)
        data = rec.merge(latest_profile, on="customer_id")
    else:
        # Fallback Mock Data Generation
        st.warning("Parquet files not found. Loading synthetic production data for demonstration.")
        np.random.seed(42)
        n = 5000
        data = pd.DataFrame({
            "customer_id": range(1, n + 1),
            "prob1": np.random.beta(5, 2, n),
            "prob2": np.random.beta(2, 5, n),
            "prob3": np.random.beta(1, 6, n), # Added for 3rd recommendation
            "rec1": np.random.choice(range(10), n, p=[0.1, 0.15, 0.05, 0.2, 0.1, 0.05, 0.1, 0.05, 0.1, 0.1]),
            "rec2": np.random.choice(range(10), n),
            "rec3": np.random.choice(range(10), n),
            "product_id": np.random.choice(range(10), n),  # Historical product
            "amount": np.random.uniform(1000, 50000, n),
            "max_dpd": np.random.exponential(15, n).clip(0, 120),
            "credit_utilization": np.random.uniform(0.1, 0.95, n),
            "income": np.random.normal(60000, 20000, n),
            "bureau_score": np.random.normal(700, 50, n),
            "foir": np.random.uniform(0.2, 0.6, n)
        })

    # Apply Pipeline Engineering
    data["confidence_segment"] = pd.cut(data["prob1"], bins=[0, 0.4, 0.6, 0.8, 1.0], 
                                        labels=["Low", "Medium", "High", "Very High"])
    
    product_margin = {0:0.12, 1:0.05, 2:0.06, 3:0.09, 4:0.11, 5:0.20, 6:0.14, 7:0.13, 8:0.15, 9:0.08}
    data["expected_revenue"] = data["prob1"] * data["amount"] * data["rec1"].map(product_margin).fillna(0.1)
    data["multi_product_opportunity"] = (data["prob1"] - data["prob2"]) < 0.05
    data["safe_customer"] = (data["max_dpd"] <= 30) & (data["credit_utilization"] < 0.7)
    
    # Generate behavior segments
    data["segment"] = np.random.choice(["High Income Low Risk", "Mid Income High FOIR", "Low Score High Util", "Young Professionals", "Revolvers"], len(data))
    
    # Map Product IDs to Human Readable Names
    data["rec1_name"] = data["rec1"].map(PRODUCT_MAP).fillna("Unknown Product")
    data["rec2_name"] = data["rec2"].map(PRODUCT_MAP).fillna("Unknown Product")
    data["rec3_name"] = data["rec3"].map(PRODUCT_MAP).fillna("Unknown Product")
    data["product_name"] = data["product_id"].map(PRODUCT_MAP).fillna("Unknown Product")

    return data

data = load_data()

# -----------------------------------------------------------------------------
# 3. Sidebar Filters
# -----------------------------------------------------------------------------
st.sidebar.header("🎛️ Campaign Targeting Filters")
selected_segments = st.sidebar.multiselect("Select Segments", data["segment"].unique(), default=data["segment"].unique())
min_prob = st.sidebar.slider("Minimum Model Confidence (prob1)", 0.0, 1.0, 0.5)
risk_tolerance = st.sidebar.slider("Max Days Past Due (DPD)", 0, 120, 30)

filtered_data = data[
    (data["segment"].isin(selected_segments)) & 
    (data["prob1"] >= min_prob) & 
    (data["max_dpd"] <= risk_tolerance)
]

# -----------------------------------------------------------------------------
# 4. Executive KPI Metrics
# -----------------------------------------------------------------------------
st.markdown("### 📋 Executive Summary")
col1, col2, col3, col4 = st.columns(4)

campaign_ready = filtered_data[filtered_data["prob1"] > 0.65]
cross_sell_pool = filtered_data[filtered_data["multi_product_opportunity"]]

col1.metric("Total Expected Revenue", f"${filtered_data['expected_revenue'].sum():,.0f}")
col2.metric("Campaign Ready Size", f"{len(campaign_ready):,}", f"{(len(campaign_ready)/len(data))*100:.1f}% of base")
col3.metric("Cross-Sell Opportunities", f"{len(cross_sell_pool):,}")
col4.metric("Average Model Confidence", f"{filtered_data['prob1'].mean():.2f}")

st.divider()

# -----------------------------------------------------------------------------
# 5. Advanced Visualizations (Tabs)
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Portfolio & Drift", 
    "⚖️ Risk vs. Revenue", 
    "🔗 Cross-Sell Network", 
    "🧭 Segment Discovery",
    "👤 Individual Customer View"
])

with tab1:
    st.markdown("### Recommendation Portfolio & Policy Drift")
    c1, c2 = st.columns(2)
    
    with c1:
        # Portfolio Mix (Donut Chart)
        portfolio_mix = filtered_data["rec1_name"].value_counts().reset_index()
        portfolio_mix.columns = ["Product", "Count"]
        fig_donut = px.pie(portfolio_mix, values='Count', names='Product', hole=0.4,
                           title="Recommended Product Mix", color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig_donut, use_container_width=True)
        
    with c2:
        # Recommendation Drift (Heatmap)
        drift = pd.crosstab(filtered_data["product_name"], filtered_data["rec1_name"])
        fig_drift = px.imshow(drift, text_auto=True, aspect="auto",
                              labels=dict(x="Recommended Product", y="Historical Product", color="Count"),
                              title="Policy Shift: Historical vs. Recommended",
                              color_continuous_scale="Blues")
        st.plotly_chart(fig_drift, use_container_width=True)

with tab2:
    st.markdown("### Multi-Objective Optimization: Risk vs. Revenue")
    st.info("Identify 'Sweet Spot' customers (Top Left quadrant: Low Risk, High Expected Revenue).")
    
    fig_scatter = px.scatter(
        filtered_data.head(1500), # Sampled for performance
        x="max_dpd", y="expected_revenue", 
        color="confidence_segment", size="amount",
        hover_data=["customer_id", "rec1_name", "bureau_score"],
        labels={"max_dpd": "Risk (Max DPD)", "expected_revenue": "Expected Revenue ($)"},
        title="Pareto Front Visualization: Balancing Risk and Reward",
        color_discrete_map={"Low": "#ef553b", "Medium": "#ffa15a", "High": "#00cc96", "Very High": "#636efa"}
    )
    fig_scatter.add_vline(x=30, line_dash="dash", line_color="red", annotation_text="Risk Threshold")
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.markdown("### Graph-Based Cross-Sell Affinity")
    st.write("Visualizing which products are frequently competing or complementary (prob1 ≈ prob2).")
    
    # Create NetworkX Graph of Multi-Product overlaps
    edges = cross_sell_pool.groupby(["rec1_name", "product_name"]).size().reset_index(name="weight")
    edges = edges[edges["weight"] > 5] # Filter noise
    
    G = nx.Graph()
    for _, row in edges.iterrows():
        G.add_edge(row['rec1_name'], row['product_name'], weight=row["weight"])
        
    pos = nx.spring_layout(G, seed=42)
    
    edge_x = []
    edge_y = []
    for edge in G.edges():
        if edge[0] in pos and edge[1] in pos:
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color='#888'), hoverinfo='none', mode='lines')

    node_x = [pos[node][0] for node in G.nodes()]
    node_y = [pos[node][1] for node in G.nodes()]
    
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text',
        text=[node for node in G.nodes()], textposition="bottom center",
        hoverinfo='text',
        marker=dict(showscale=True, colorscale='YlGnBu', size=30, color=[G.degree(n) for n in G.nodes()],
                    line_width=2))

    fig_net = go.Figure(data=[edge_trace, node_trace],
             layout=go.Layout(
                title="Product Similarity Network (Bundling Candidates)",
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20,l=5,r=5,t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                )
    st.plotly_chart(fig_net, use_container_width=True)

with tab4:
    st.markdown("### Customer Segment Discovery (Behavioral Fingerprints)")
    st.write("Comparing average characteristics of model-discovered customer segments.")
    
    features = ["prob1", "credit_utilization", "foir", "bureau_score", "income"]
    
    normalized_data = filtered_data.copy()
    for col in features:
        # Handle zero division potential safely
        col_min = normalized_data[col].min()
        col_max = normalized_data[col].max()
        if col_max > col_min:
            normalized_data[col] = (normalized_data[col] - col_min) / (col_max - col_min)
        else:
            normalized_data[col] = 0.5
            
    radar_data = normalized_data.groupby("segment")[features].mean().reset_index()
    
    fig_radar = go.Figure()
    for i, row in radar_data.iterrows():
        fig_radar.add_trace(go.Scatterpolar(
            r=row[features].values.tolist() + [row[features].values.tolist()[0]],
            theta=features + [features[0]],
            fill='toself',
            name=row["segment"]
        ))
        
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Segment Behavioral Fingerprints (Normalized)",
        showlegend=True
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with tab5:
    st.markdown("### 🔍 Customer Deep-Dive")
    st.write("Lookup an individual customer to see their specific product recommendations and profile.")
    
    # Use selectbox for easy searching
    customer_list = data["customer_id"].unique()
    selected_customer = st.selectbox("Search Customer ID:", customer_list)
    
    if selected_customer:
        cust = data[data["customer_id"] == selected_customer].iloc[0]
        
        st.markdown(f"#### Customer Profile: `{selected_customer}`")
        profile_c1, profile_c2, profile_c3, profile_c4 = st.columns(4)
        profile_c1.metric("Bureau Score", int(cust["bureau_score"]))
        profile_c2.metric("Annual Income", f"${cust['income']:,.0f}")
        profile_c3.metric("Max DPD (Risk)", int(cust["max_dpd"]))
        profile_c4.metric("Assigned Segment", cust["segment"])
        
        st.divider()
        st.markdown("#### 🏆 Top 3 Next-Best-Action Recommendations")
        rec_c1, rec_c2, rec_c3 = st.columns(3)
        
        with rec_c1:
            st.success(f"**#1: {cust['rec1_name']}**")
            st.progress(float(cust["prob1"]))
            st.caption(f"Confidence: {cust['prob1']:.1%}")
            
        with rec_c2:
            st.info(f"**#2: {cust['rec2_name']}**")
            st.progress(float(cust["prob2"]))
            st.caption(f"Confidence: {cust['prob2']:.1%}")
            
        with rec_c3:
            st.warning(f"**#3: {cust['rec3_name']}**")
            # Fallback handling if prob3 is missing in older parquet files
            prob3_val = float(cust.get("prob3", 0.0)) if pd.notna(cust.get("prob3")) else 0.0
            st.progress(prob3_val)
            st.caption(f"Confidence: {prob3_val:.1%}")

# -----------------------------------------------------------------------------
# 6. Export & Actions
# -----------------------------------------------------------------------------
st.markdown("### 💾 Production Action Outputs")
st.write("Filtered datasets ready for downstream CRM and marketing engines.")

c_export1, c_export2 = st.columns(2)
with c_export1:
    st.download_button(
        label="Download Campaign Ready Parquet (Mocked as CSV)",
        data=campaign_ready.to_csv(index=False).encode('utf-8'),
        file_name='campaign_ready.csv',
        mime='text/csv',
    )
with c_export2:
    st.download_button(
        label="Download High-Value Target List",
        data=filtered_data.sort_values("expected_revenue", ascending=False).head(1000).to_csv(index=False).encode('utf-8'),
        file_name='top_value_customers.csv',
        mime='text/csv',
    )