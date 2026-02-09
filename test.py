from data_loader import load_nifty_index
from feature_engineering import add_candlestick_features
from graph_builder import build_temporal_graph
from train import train_gat
from evaluate import evaluate_gat

import torch

df = load_nifty_index()
df = add_candlestick_features(df)

df['direction'] = (df['Close'].shift(-1) > df['Close']).astype(int)
df = df.dropna()

feature_cols = [
    'body_ratio',
    'upper_wick_ratio',
    'lower_wick_ratio',
    'bullish',
    'volatility',
    'trend_strength',
    'sideways'
]

graph = build_temporal_graph(df, feature_cols, 'direction')

num_nodes = graph.num_nodes
split_idx = int(num_nodes * 0.8)

train_mask = torch.zeros(num_nodes, dtype=torch.bool)
val_mask = torch.zeros(num_nodes, dtype=torch.bool)

train_mask[:split_idx] = True
val_mask[split_idx:] = True

model = train_gat(graph, train_mask)

acc, f1, cm = evaluate_gat(model, graph, val_mask)

torch.save(model.state_dict(), "gat_model.pt")

print("✅ GAT model saved")
print("Node feature dim:", graph.x.shape[1])

print("\n📊 VALIDATION RESULTS")
print(f"Accuracy: {acc:.4f}")
print(f"F1-score: {f1:.4f}")
print("Confusion Matrix:")
print(cm)

assert graph.x.shape[1] == 7, "❌ Graph does NOT have 7 features"
print("✅ Feature dimension check passed")
