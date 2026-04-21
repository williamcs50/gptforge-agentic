import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """Position-wise feedforward network used in Transformer-style blocks.

    This module applies a two-layer MLP independently at each sequence position:
    it expands the feature dimension to ``4 * d_model``, applies GELU activation,
    projects back to ``d_model``, and then applies dropout.
    """

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        """Initialize the feedforward network.

        Args:
            d_model: Model (embedding) dimension for input and output features.
            dropout: Dropout probability applied after the second linear layer.

        Raises:
            TypeError: If ``d_model`` is not an integer.
            ValueError: If ``d_model`` is not positive.
            ValueError: If ``dropout`` is outside the range [0.0, 1.0].
        """
        super().__init__()
        if not isinstance(d_model, int):
            raise TypeError(f"d_model must be an int, got {type(d_model).__name__}.")
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0], got {dropout}.")

        hidden_dim = 4 * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feedforward transformation.

        Args:
            x: Input tensor of shape ``(..., d_model)``.

        Returns:
            Tensor with the same shape as ``x`` after feedforward processing.
        """
        return self.net(x)


class SimpleBlock(nn.Module):
    """Minimal pre-norm Transformer-style block with residual connection.

    The block applies layer normalization before a feedforward sublayer and
    adds the sublayer output back to the original input.
    """

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        """Initialize the simple Transformer-style block.

        Args:
            d_model: Model (embedding) dimension for input and output features.
            dropout: Dropout probability forwarded to the feedforward sublayer.

        Raises:
            TypeError: If ``d_model`` is not an integer.
            ValueError: If ``d_model`` is not positive.
            ValueError: If ``dropout`` is outside the range [0.0, 1.0].
        """
        super().__init__()
        if not isinstance(d_model, int):
            raise TypeError(f"d_model must be an int, got {type(d_model).__name__}.")
        if d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {d_model}.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0], got {dropout}.")

        self.norm = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a pre-norm feedforward residual update.

        Args:
            x: Input tensor of shape ``(..., d_model)``.

        Returns:
            Tensor with the same shape as ``x`` after residual update.
        """
        return x + self.ffn(self.norm(x))
