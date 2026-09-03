import torch
import torch.nn as nn
import torch.nn.functional as F

class FashionSetCompatibilityNet(nn.Module):
    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 4,
        num_layers: int = 2,
        num_slots: int = 8,
    ):
        super().__init__()
        # Slot positional encoding (top, bottom, dress, footwear, etc.)
        self.slot_embedding = nn.Embedding(num_slots, embed_dim)

        # Cross-item set attention (captures color, texture, and silhouette synergy)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            batch_first=True,
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Attention Pooling (aggregates variable number of outfit items)
        self.pool_query = nn.Parameter(torch.randn(1, 1, embed_dim))

        # Compatibility Prediction Head
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, item_embeddings: torch.Tensor, slot_indices: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        item_embeddings: (batch_size, set_size, 512)
        slot_indices: (batch_size, set_size)
        mask: (batch_size, set_size) boolean mask for padding
        """
        # Inject slot role context into visual features
        x = item_embeddings + self.slot_embedding(slot_indices)

        # Self-attention over all items in the outfit
        attended = self.transformer(x, src_key_padding_mask=mask)

        # Attentive set pooling
        scores = F.softmax(torch.bmm(attended, self.pool_query.repeat(x.shape[0], 1, 1).transpose(1, 2)), dim=1)
        outfit_embedding = (attended * scores).sum(dim=1)

        return self.head(outfit_embedding)