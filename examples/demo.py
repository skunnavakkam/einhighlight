"""
Demo file showing einops syntax highlighting.
Open this file in VS Code with the extension enabled to see the highlighting.
"""

from einops import rearrange, reduce, repeat
import torch

# Create a sample tensor
x = torch.randn(2, 3, 4, 5)  # batch, channels, height, width

# ============================================================================
# MATCHED DIMENSIONS - Same color on both sides
# ============================================================================

# All dimensions preserved, just reordered
# b, c, h, w all appear on both sides -> each gets a distinct color
y = rearrange(x, "b c h w -> b h w c")

# Flatten spatial dimensions
# b, c matched | h, w only on left (deleted/merged)
y = rearrange(x, "b c h w -> b c (h w)")

# ============================================================================
# DELETED DIMENSIONS - Bold red italic (only on left side)
# ============================================================================

# Reduce over height and width
# b, c matched | h, w deleted (reduced)
y = reduce(x, "b c h w -> b c", "mean")

# Reduce over channels
# b, h, w matched | c deleted
y = reduce(x, "b c h w -> b h w", "sum")

# ============================================================================
# CREATED DIMENSIONS - Bold green underline (only on right side)
# ============================================================================

# Add new dimensions
# b, c matched | h, w created
y = repeat(x[:, :, 0, 0], "b c -> b c h w", h=4, w=4)

# Tile along a new dimension
# b, c, h, w matched | n created
y = repeat(x, "b c h w -> b n c h w", n=3)

# ============================================================================
# COMPLEX PATTERNS
# ============================================================================

# Split and merge dimensions
# b1, b2 from split | c, h, w matched
y = rearrange(x, "(b1 b2) c h w -> b1 b2 c h w", b1=1)

# Attention pattern
q = torch.randn(2, 8, 16, 64)  # batch, heads, seq, dim
k = torch.randn(2, 8, 16, 64)
# b, heads, seq_q, seq_k, d - various dimension handling
attention = rearrange(q, "b heads seq d -> b heads seq 1 d")

# Patch embedding style
img = torch.randn(1, 3, 224, 224)
# b, c matched | h, w, p1, p2 - patches created from spatial dims
patches = rearrange(img, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=16, p2=16)

# ============================================================================
# EINOPS LAYERS
# ============================================================================

from einops.layers.torch import Rearrange, Reduce

# As nn.Module layers
layer1 = Rearrange("b c h w -> b (c h w)")
layer2 = Reduce("b c h w -> b c", "mean")

# ============================================================================
# EDGE CASES
# ============================================================================

# Single dimension
y = rearrange(x, "b c h w -> (b c h w)")

# Numbered dimensions
y = rearrange(x, "b c h1 w1 -> b c w1 h1")

# Underscore in dimension names
y = rearrange(x, "batch_size channels height width -> batch_size height width channels")

# Anonymous dimensions with numbers
y = reduce(x, "b c h w -> b c 1 1", "mean")  # 1s are size literals, not dimensions
