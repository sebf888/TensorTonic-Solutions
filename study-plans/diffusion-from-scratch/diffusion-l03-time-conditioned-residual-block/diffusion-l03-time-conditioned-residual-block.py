import torch
import torch.nn.functional as F

def time_residual_block(x: torch.Tensor, time_embedding: torch.Tensor, params: dict, num_groups: int) -> torch.Tensor:
    # x is a tensor shape is B,Cin,H,W
    # time embedding is a tensor (e) shape is B,E
    # silu(z) = z * sigmoid(z)
    
        # tau = SiLU(e) @ W_t^T + b_t, shape (B, C_out)
    tau = F.linear(F.silu(time_embedding), params["time_weight"], params["time_bias"])

    # h = conv1(SiLU(GN1(x))) + tau
    h = F.group_norm(x, num_groups, params["norm1_weight"], params["norm1_bias"], eps=1e-5)
    h = F.silu(h)
    h = F.conv2d(h, params["conv1_weight"], params["conv1_bias"], stride=1, padding=1)
    h = h + tau[:, :, None, None]  # broadcast over H, W

    # skip(x): 1x1 conv if skip_weight present, else identity
    if "skip_weight" in params:
        skip = F.conv2d(x, params["skip_weight"], params["skip_bias"])
    else:
        skip = x

    # out = skip(x) + conv2(SiLU(GN2(h)))
    out = F.group_norm(h, num_groups, params["norm2_weight"], params["norm2_bias"], eps=1e-5)
    out = F.silu(out)
    out = F.conv2d(out, params["conv2_weight"], params["conv2_bias"], stride=1, padding=1)
    out = skip + out

    return out