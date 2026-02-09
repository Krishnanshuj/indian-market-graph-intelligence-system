import streamlit as st
import torch
import pandas as pd
import plotly.graph_objects as go

from data_loader import load_nifty_index
from feature_engineering import add_candlestick_features
from graph_builder import build_temporal_graph
from gat_model import GATNet  

st.set_page_config(
    page_title="Indian Market Graph Intelligence",
    layout="centered"
)

st.title("📊 Indian Market Graph Intelligence System")
st.caption("Graph Attention Network (GAT) on NIFTY Candlestick Patterns")

@st.cache_data
def load_data():
    df = load_nifty_index()
    df = add_candlestick_features(df)

    df['direction'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df = df.dropna()

    return df

@st.cache_resource
def load_model(input_dim):
    model = GATNet(input_dim=input_dim)
    state = torch.load("gat_model.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model

def plot_candles(df):
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                increasing_line_color="green",
                decreasing_line_color="red"
            )
        ]
    )
    fig.update_layout(
        height=450,
        template="plotly_dark",
        title="NIFTY Candlestick Chart"
    )
    return fig

if st.button("Run Market Analysis 🚀"):

    df = load_data()

    feature_cols = [
        "body_ratio",
        "upper_wick_ratio",
        "lower_wick_ratio",
        "bullish",
        "volatility",
        "trend_strength",
        "sideways"
    ]

    graph = build_temporal_graph(df, feature_cols, "direction")

    model = load_model(graph.x.shape[1])

    with torch.no_grad():
        logits = model(graph.x, graph.edge_index)
        preds = torch.argmax(logits, dim=1)

    latest_pred = preds[-1].item()
    signal = "📈 BULLISH (Up)" if latest_pred == 1 else "📉 BEARISH (Down)"

    st.subheader("🔮 Model Prediction (Next Day)")
    st.success(signal)

    st.subheader("🕯️ Market Structure")
    st.plotly_chart(plot_candles(df.tail(120)), use_container_width=True)

    st.subheader("🧠 Candlestick Feature Dynamics")
    st.line_chart(
        df[
            ["body_ratio", "upper_wick_ratio", "lower_wick_ratio"]
        ].tail(120)
    )

    st.info(
        """
**How to read this:**
- Model predicts **direction**, not price
- Uses **Graph Attention** on candlestick structure
- Each day is a node, time creates edges
- Candlestick geometry drives learning
"""
    )
