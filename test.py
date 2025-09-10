import torch
from einops import rearrange, reduce, repeat
import numpy as np

# Basic rearrangements
x = torch.randn(32, 64, 128)
y = rearrange(x, "batch height width -> batch (height width)")
z = rearrange(y, "batch (h w) -> batch h w", h=64, w=128)

# Matrix operations
matrix = torch.randn(100, 200)
reshaped = rearrange(matrix, "(h1 h2) (w1 w2) -> h1 w1 h2 w2", h1=10, w1=20)
flattened = rearrange(reshaped, "h1 w1 h2 w2 -> (h1 h2) (w1 w2)")

# Image processing
images = torch.randn(8, 3, 224, 224)
patches = rearrange(images, " c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=16, p2=16)
reconstructed = rearrange(
    patches, "b (h w) (p1 p2 c) -> b c (h p1) (w p2)", h=14, w=14, p1=16, p2=16, c=3
)

# Attention mechanisms
queries = torch.randn(32, 512, 64)
keys = torch.randn(32, 512, 64)
values = torch.randn(32, 512, 64)

# Multi-head attention reshape
q_heads = rearrange(queries, "batch seq (heads dim) -> batch heads seq dim", heads=8)
k_heads = rearrange(keys, "batch seq (heads dim) -> batch heads seq dim", heads=8)
v_heads = rearrange(values, "batch seq (heads dim) -> batch heads seq dim", heads=8)

# Attention computation
attention_scores = torch.einsum("bhqd,bhkd->bhqk", q_heads, k_heads)
attention_weights = torch.softmax(attention_scores, dim=-1)
attended = torch.einsum("bhqk,bhvd->bhqd", attention_weights, v_heads)
output = rearrange(attended, "batch heads seq dim -> batch seq (heads dim)")

# Reduction operations
tensor_4d = torch.randn(10, 20, 30, 40)
mean_spatial = reduce(tensor_4d, "b c h w -> b c", "mean")
sum_batch = reduce(tensor_4d, "b c h w -> c h w", "sum")
max_channels = reduce(tensor_4d, "b c h w -> b h w", "max")

# Repeat operations
single_vector = torch.randn(256)
repeated_batch = repeat(single_vector, "dim -> batch dim", batch=32)
repeated_spatial = repeat(single_vector, "dim -> h w dim", h=16, w=16)

# Complex transformations
conv_features = torch.randn(16, 256, 14, 14)
transformer_input = rearrange(conv_features, "b c h w -> b (h w) c")
positional_encoding = repeat(
    torch.randn(196, 256), "seq dim -> batch seq dim", batch=16
)
encoded = transformer_input + positional_encoding

# Batch processing
sequences = torch.randn(64, 100, 512)
packed = rearrange(sequences, "batch seq dim -> (batch seq) dim")
processed = torch.nn.functional.relu(packed)
unpacked = rearrange(processed, "(batch seq) dim -> batch seq dim", batch=64)

# Video processing
video = torch.randn(4, 16, 3, 224, 224)  # batch, frames, channels, height, width
video_patches = rearrange(
    video, "b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)", p1=16, p2=16
)
temporal_flatten = rearrange(video_patches, "b t hw d -> b (t hw) d")

# 3D convolution reshaping
conv3d_out = torch.randn(8, 128, 16, 32, 32)
spatial_temporal = rearrange(conv3d_out, "b c t h w -> b (c t) h w")
temporal_spatial = rearrange(conv3d_out, "b c t h w -> b c (t h w)")

# Graph neural network style
node_features = torch.randn(1000, 64)
edge_features = torch.randn(5000, 32)
batched_nodes = rearrange(
    node_features, "(batch nodes) dim -> batch nodes dim", batch=10
)
batched_edges = rearrange(
    edge_features, "(batch edges) dim -> batch edges dim", batch=10
)

rearrange(batched_nodes, "batch nodes dim -> (batch nodes) dim")

# Spectral operations
fft_input = torch.randn(32, 1024)
freq_domain = torch.fft.fft(fft_input)
reshaped_freq = rearrange(
    freq_domain, "batch (bins groups) -> batch bins groups", groups=32
)

# Multi-scale features
feature_pyramid = [
    torch.randn(8, 256, 56, 56),  # level 0
    torch.randn(8, 256, 28, 28),  # level 1
    torch.randn(8, 256, 14, 14),  # level 2
]
flattened_pyramid = [rearrange(f, "b c h w -> b (h w) c") for f in feature_pyramid]
