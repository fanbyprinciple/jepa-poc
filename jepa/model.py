"""The three networks of an image JEPA (Joint-Embedding Predictive Architecture).

What it does:
    - context encoder: sees only the visible patches of an image
    - target encoder:  sees the whole image; a slow-moving average of the context encoder
    - predictor:       guesses the target encoder's output for the hidden patches

How to run: this file is a library. It is used by train.py, evaluate.py and app.py.
Reads and writes: nothing.
"""

import copy

import torch
from torch import nn
from torch.nn import functional

IMAGE_SIZE = 32
PATCH_SIZE = 4
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE
PATCH_COUNT = GRID_SIZE * GRID_SIZE


def build_position_embedding(dimension):
    """Return fixed sine/cosine position codes, shape (1, PATCH_COUNT, dimension).

    Half of the channels encode the row and half encode the column.
    """
    channels_per_wave = dimension // 4
    # 10000 is the standard wavelength range from the original Transformer paper
    frequencies = 1.0 / (10000 ** (torch.arange(channels_per_wave) / channels_per_wave))

    rows = torch.arange(GRID_SIZE).repeat_interleave(GRID_SIZE)
    columns = torch.arange(GRID_SIZE).repeat(GRID_SIZE)
    row_angles = rows[:, None] * frequencies[None, :]
    column_angles = columns[:, None] * frequencies[None, :]

    waves = [
        row_angles.sin(),
        row_angles.cos(),
        column_angles.sin(),
        column_angles.cos(),
    ]
    return torch.cat(waves, dim=1).unsqueeze(0)


class TransformerBlock(nn.Module):
    """Standard pre-norm Transformer block: attention, then a small MLP."""

    def __init__(self, dimension, head_count):
        super().__init__()
        self.head_count = head_count
        self.attention_norm = nn.LayerNorm(dimension)
        self.query_key_value = nn.Linear(dimension, dimension * 3)
        self.attention_output = nn.Linear(dimension, dimension)
        self.mlp_norm = nn.LayerNorm(dimension)
        self.mlp = nn.Sequential(
            nn.Linear(dimension, dimension * 4),
            nn.GELU(),
            nn.Linear(dimension * 4, dimension),
        )

    def attend(self, tokens, readable):
        batch_size, token_count, dimension = tokens.shape
        head_dimension = dimension // self.head_count

        combined = self.query_key_value(tokens)
        combined = combined.view(batch_size, token_count, 3, self.head_count, head_dimension)
        # New order: (query/key/value, batch, head, token, channel)
        query, key, value = combined.permute(2, 0, 3, 1, 4)

        attention_mask = None
        if readable is not None:
            # Shape (batch, 1, 1, token): False means "nobody may look at this token"
            attention_mask = readable[:, None, None, :]

        attended = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask
        )
        attended = attended.transpose(1, 2).reshape(batch_size, token_count, dimension)
        return self.attention_output(attended)

    def forward(self, tokens, readable=None):
        tokens = tokens + self.attend(self.attention_norm(tokens), readable)
        tokens = tokens + self.mlp(self.mlp_norm(tokens))
        return tokens


class Encoder(nn.Module):
    """Small Vision Transformer: image in, one representation vector per patch out."""

    def __init__(self, dimension=384, depth=6, head_count=6):
        super().__init__()
        self.dimension = dimension
        self.patch_embedding = nn.Conv2d(3, dimension, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)
        self.register_buffer("positions", build_position_embedding(dimension))
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(TransformerBlock(dimension, head_count))
        self.output_norm = nn.LayerNorm(dimension)

    def forward(self, images, visible=None):
        """visible: optional boolean mask (batch, PATCH_COUNT).

        Hidden patches are blocked in every attention layer, so they cannot influence the
        output of visible patches. The output at hidden positions must not be used.
        """
        tokens = self.patch_embedding(images).flatten(2).transpose(1, 2)
        tokens = tokens + self.positions
        for block in self.blocks:
            tokens = block(tokens, visible)
        return self.output_norm(tokens)


class Predictor(nn.Module):
    """Predicts the representation of one hidden block from the visible patches."""

    def __init__(self, encoder_dimension=384, dimension=192, depth=4, head_count=6):
        super().__init__()
        self.input_projection = nn.Linear(encoder_dimension, dimension)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dimension))
        nn.init.normal_(self.mask_token, std=0.02)
        self.register_buffer("positions", build_position_embedding(dimension))
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(TransformerBlock(dimension, head_count))
        self.output_norm = nn.LayerNorm(dimension)
        self.output_projection = nn.Linear(dimension, encoder_dimension)

    def forward(self, context_tokens, visible, target):
        """visible and target are boolean masks (batch, PATCH_COUNT)."""
        projected = self.input_projection(context_tokens)
        # Every non-visible position is overwritten, so nothing hidden can leak in
        tokens = torch.where(visible[:, :, None], projected, self.mask_token.to(projected.dtype))
        tokens = tokens + self.positions
        readable = visible | target
        for block in self.blocks:
            tokens = block(tokens, readable)
        return self.output_projection(self.output_norm(tokens))


class Jepa(nn.Module):
    """Holds the three networks and computes the training loss."""

    def __init__(self):
        super().__init__()
        self.context_encoder = Encoder()
        self.predictor = Predictor()
        self.target_encoder = copy.deepcopy(self.context_encoder)
        self.target_encoder.requires_grad_(False)

    @torch.no_grad()
    def encode_targets(self, images):
        """Return the representations the predictor must guess (no gradient flows here)."""
        representations = self.target_encoder(images)
        # Normalising each vector keeps the targets on a fixed scale
        return functional.layer_norm(representations, representations.shape[-1:])

    def predict_blocks(self, images, visible, targets):
        """targets: (batch, block, PATCH_COUNT). Returns (batch, block, PATCH_COUNT, channel)."""
        batch_size, block_count, _ = targets.shape
        context_tokens = self.context_encoder(images, visible)
        # Each block is predicted on its own, so repeat the context once per block
        repeated_context = context_tokens.repeat_interleave(block_count, dim=0)
        repeated_visible = visible.repeat_interleave(block_count, dim=0)
        flat_targets = targets.flatten(0, 1)
        predictions = self.predictor(repeated_context, repeated_visible, flat_targets)
        return predictions.view(batch_size, block_count, PATCH_COUNT, -1)

    def forward(self, images, visible, targets):
        predictions = self.predict_blocks(images, visible, targets)
        expected = self.encode_targets(images).unsqueeze(1).expand_as(predictions)
        return functional.smooth_l1_loss(predictions[targets], expected[targets])

    @torch.no_grad()
    def update_target_encoder(self, momentum):
        """Move the target encoder a small step towards the context encoder."""
        context_parameters = list(self.context_encoder.parameters())
        target_parameters = list(self.target_encoder.parameters())
        torch._foreach_lerp_(target_parameters, context_parameters, 1.0 - momentum)
