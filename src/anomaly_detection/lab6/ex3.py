# %%
import scipy.io
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils.convert import from_scipy_sparse_matrix

# %%
data = scipy.io.loadmat("ACM.mat")

attributes = data["Attributes"]
labels = data["Label"]
network = data["Network"]
adj_matrix = from_scipy_sparse_matrix(network)
edge_index, edge_weight = adj_matrix
edge_weight = edge_weight.float()
x = torch.tensor(attributes.toarray(), dtype=torch.float)

adj_sparse = torch.sparse_coo_tensor(
    edge_index, edge_weight, size=(x.size(0), x.size(0))
).coalesce()
adj_fro_sq = torch.sum(edge_weight**2)


# %%
class Encoder(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 128)
        self.conv2 = GCNConv(128, 64)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return x


class AttributeDecoder(nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(64, 128)
        self.conv2 = GCNConv(128, out_channels)

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(z, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        return x


class StructureDecoder(nn.Module):
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.conv = GCNConv(latent_dim, latent_dim)

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(z, edge_index))


class GraphAutoencoder(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.encoder = Encoder(in_channels)
        self.attr_decoder = AttributeDecoder(in_channels)
        self.struct_decoder = StructureDecoder(latent_dim=64)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x, edge_index)
        x_hat = self.attr_decoder(z, edge_index)
        a_hat = self.struct_decoder(z, edge_index)
        return x_hat, a_hat


# %%
def struct_loss_sparse(
    z: torch.Tensor, adj_sparse: torch.Tensor, adj_fro_sq: torch.Tensor
) -> torch.Tensor:
    # tr(Z^T A Z) = sum(Z * (A @ Z))
    az = torch.sparse.mm(adj_sparse, z)
    trace_term = torch.sum(z * az)
    # ||Z Z^T||_F^2 = ||Z^T Z||_F^2
    ztz = z.T @ z
    zz_fro_sq = torch.sum(ztz**2)
    return adj_fro_sq - 2.0 * trace_term + zz_fro_sq


def struct_err_per_node(z: torch.Tensor, adj_sparse: torch.Tensor) -> torch.Tensor:
    row_idx = adj_sparse.indices()[0]
    row_norm_sq = torch.zeros(z.size(0), device=z.device)
    row_norm_sq.scatter_add_(0, row_idx, adj_sparse.values() ** 2)

    az = torch.sparse.mm(adj_sparse, z)
    cross_term = torch.sum(z * az, dim=1)

    ztz = z.T @ z
    recon_norm_sq = torch.sum((z @ ztz) * z, dim=1)

    return torch.clamp(row_norm_sq - 2.0 * cross_term + recon_norm_sq, min=0.0)


model = GraphAutoencoder(x.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
alpha = 0.8

for epoch in range(1, 201):
    model.train()
    optimizer.zero_grad()
    x_hat, z_struct = model(x, edge_index)

    attr_loss = torch.sum((x - x_hat) ** 2)
    struct_loss = struct_loss_sparse(z_struct, adj_sparse, adj_fro_sq)
    loss = alpha * attr_loss + (1.0 - alpha) * struct_loss

    loss.backward()
    optimizer.step()

    if epoch % 5 == 0:
        model.eval()
        with torch.no_grad():
            attr_err = torch.sum((x - x_hat) ** 2, dim=1)
            struct_err = struct_err_per_node(z_struct, adj_sparse)
            scores = (alpha * attr_err + (1.0 - alpha) * struct_err).cpu().numpy()
            auc = roc_auc_score(labels, scores)
            print(f"Epoch: {epoch:03d} | Loss: {loss.item():.4f} | ROC AUC: {auc:.4f}")
