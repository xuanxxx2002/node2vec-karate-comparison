import torch
from torch_geometric.nn import Node2Vec


def train_node2vec(edge_index, num_nodes, p, q,
                   embedding_dim=64, walk_length=20,
                   context_size=10, walks_per_node=10,
                   num_epochs=100, lr=0.01, batch_size=128):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = Node2Vec(
        edge_index,
        embedding_dim=embedding_dim,
        walk_length=walk_length,
        context_size=context_size,
        walks_per_node=walks_per_node,
        p=p,
        q=q,
        num_nodes=num_nodes,
        sparse=True
    ).to(device)

    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)
    loader = model.loader(batch_size=batch_size, shuffle=True, num_workers=0)

    model.train()
    for epoch in range(1, num_epochs + 1):
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 20 == 0:
            print(f"    Epoch {epoch:3d}/{num_epochs}, Loss: {total_loss / len(loader):.4f}")

    model.eval()
    with torch.no_grad():
        embeddings = model().cpu().numpy()

    return embeddings
