📊 Indian Market Graph Intelligence System
🚀 Overview

Indian Market Graph Intelligence System is a Graph Neural Network-based financial prediction platform that analyzes NIFTY market candlestick structures using Graph Attention Networks (GAT).

Instead of traditional time-series models, this system:

Converts each trading day into a graph node

Connects days temporally via graph edges

Learns market structure using attention mechanisms

Predicts next-day market direction (Bullish / Bearish)

🧠 Problem Statement

Traditional stock models:

Predict price directly

Fail in volatile markets

Ignore structural candlestick behavior

This system focuses on:

Market direction prediction

Candlestick geometry learning

Structural pattern recognition

Graph-based relational learning

🏗️ Architecture
Data Pipeline
NIFTY Data → Feature Engineering → Graph Construction → GAT Model → Direction Prediction

Graph Design

Nodes = Trading Days

Edges = Temporal (t → t+1)

Node Features:

Body Ratio

Upper Wick Ratio

Lower Wick Ratio

Bullish Indicator

Volatility

Trend Strength

Sideways Indicator

🧩 Model

Graph Attention Network (GAT)

Multi-head attention

Learns importance of previous market days

Classifies direction (0 = Bearish, 1 = Bullish)

📊 Output

Next-day direction prediction

Candlestick chart visualization

Candlestick feature dynamics

Validation metrics:

Accuracy

F1 Score

Confusion Matrix

🛠️ Tech Stack

Python 3.11

PyTorch

PyTorch Geometric

Pandas / NumPy

Scikit-learn

Streamlit

Plotly

yFinance

📈 Sample Output

Direction Prediction: Bullish / Bearish

Candlestick Feature Dynamics Visualization

Structural Market Learning via Attention

⚠️ Limitations

Uses temporal edges only (no cross-stock relations)

No macroeconomic features

No sentiment data

🔮 Future Enhancements

Cross-stock relational graph

Sector-based connections

Sentiment integration

Portfolio optimization layer

Real-time inference

🎯 Project Status

Frozen Version (Baseline GAT Implementation)

This version establishes:

Graph-based market modeling

Direction-based prediction

Structural candlestick learning

Future work will expand to multi-stock relational graphs.