from gat_model import GATNet
import torch
import torch.nn.functional as F


def train_gat(graph, train_mask, epochs=50, lr=0.005):
    model = GATNet(
        input_dim=graph.x.shape[1],
        hidden_dim=32,
        num_classes=2
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        out = model(graph.x, graph.edge_index)
        loss = F.cross_entropy(out[train_mask], graph.y[train_mask])

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            pred = out.argmax(dim=1)
            acc = (pred[train_mask] == graph.y[train_mask]).float().mean()
            print(f"Epoch {epoch:03d} | Loss {loss:.4f} | Acc {acc:.4f}")

    return model
