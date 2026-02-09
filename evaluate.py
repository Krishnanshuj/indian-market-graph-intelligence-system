import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def evaluate_gat(model, graph, mask):
    model.eval()

    with torch.no_grad():
        out = model(graph.x, graph.edge_index)
        pred = out.argmax(dim=1)

    y_true = graph.y[mask].cpu().numpy()
    y_pred = pred[mask].cpu().numpy()

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    return acc, f1, cm
