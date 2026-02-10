import math

import numpy as np
import torch
from torch import nn
from typing import Any
import torch.nn.functional as F
from transformers.activations import ACT2FN


class ProprioProjector(nn.Module):
    """
    Projects proprio state inputs into the LLM's embedding space.
    """
    def __init__(self, llm_dim: int, max_state_dim: int) -> None:
        super().__init__()
        self.llm_dim = llm_dim
        self.max_state_dim = max_state_dim

        self.fc1 = nn.Linear(self.max_state_dim, self.llm_dim, bias=True)
        self.fc2 = nn.Linear(self.llm_dim, self.llm_dim, bias=True)
        self.act_fn1 = nn.GELU()

    def forward(self, proprio: torch.Tensor = None) -> torch.Tensor:
        # proprio: (bsz, max_state_dim)
        # print(proprio.shape)
        # print(self.max_state_dim)
        projected_features = self.fc1(proprio)
        projected_features = self.act_fn1(projected_features)
        projected_features = self.fc2(projected_features)
        return projected_features


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sine- and cosine-based positional encoding that produces embeddings of a batch of timesteps.

    For example, at train time, the input might be a batch of 32 randomly sampled diffusion timesteps -> shape (32,)
    Then the output would be a batch of 32 timestep embeddings -> shape (32, D)

    Adapted from: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/diffusion/positional_embedding.py
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim  # dimensionality of the positional encoding

    def forward(self, x):
        # x: (batch_size,)
        device = x.device
        assert self.dim % 2 == 0, f"# dimensions must be even but got {self.dim}"
        half_dim = self.dim // 2
        exponent = torch.arange(half_dim, device=device) * -math.log(10000) / (half_dim - 1)  # shape: (D/2,)
        emb = torch.exp(exponent)  # shape: (D/2,)
        emb = x[:, None] * emb[None, :]  # shape: (batch_size, 1) * (1, D/2) -> (batch_size, D/2)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)  # shape: (batch_size, D)
        return emb

class FlowMatchingHead(nn.Module):
    def __init__(self, condition_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.action_dim = action_dim
        
        self.time_encoder = SinusoidalPositionalEncoding(dim=hidden_dim)

        fusion_input_dim = condition_dim + action_dim + hidden_dim
        self.fusion_layer = nn.Linear(fusion_input_dim, hidden_dim)

        self.model = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, noisy_action: torch.Tensor, time: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        time_embed = self.time_encoder(time).to(noisy_action.dtype).to(noisy_action.device)

        if noisy_action.ndim == 3 and time_embed.ndim == 2:
            time_embed = time_embed.unsqueeze(1).expand(-1, noisy_action.shape[1], -1)

        concatenated_features = torch.cat([condition, noisy_action, time_embed], dim=-1)

        fused_features = self.fusion_layer(concatenated_features)
        fused_features = self.layer_norm(fused_features)
        predicted_velocity = self.model(fused_features)
        
        return predicted_velocity

class MLPResNetBlock(nn.Module):
    """One MLP ResNet block with a residual connection."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.ffn = nn.Sequential(  # feedforward network, similar to the ones in Transformers
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch_size, hidden_dim)
        # We follow the module ordering of "Pre-Layer Normalization" feedforward networks in Transformers as
        # described here: https://arxiv.org/pdf/2002.04745.pdf
        identity = x
        x = self.ffn(x)
        x = x + identity
        return x


class MLPResNet(nn.Module):
    """MLP with residual connection blocks."""
    def __init__(self, num_blocks, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_resnet_blocks.append(MLPResNetBlock(dim=hidden_dim))
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (batch_size, input_dim)
        x = self.layer_norm1(x)  # shape: (batch_size, input_dim)
        x = self.fc1(x)  # shape: (batch_size, hidden_dim)
        x = self.relu(x)  # shape: (batch_size, hidden_dim)
        for block in self.mlp_resnet_blocks:
            x = block(x)  # shape: (batch_size, hidden_dim)
        x = self.layer_norm2(x)  # shape: (batch_size, hidden_dim)
        x = self.fc2(x)  # shape: (batch_size, output_dim)
        return x
    

class InternVLConnector(nn.Module):
    def __init__(self, llm_hidden_size, vit_hidden_size, downsample_ratio):
        super().__init__()
        self.downsample_ratio = downsample_ratio
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size)
        )

    def init_weights(self, state_dict, logger):
        if state_dict is None:
            raise NotImplementedError
        else:
            logger.info("Initializing connector from MLLM weights")
            for name, param in self.named_parameters():
                param.data.copy_(state_dict.pop(name).data)

        return state_dict
    
    def forward(self, x):
        return self.mlp1(x)



def swish(x):
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        # timesteps: shape (B, T) or (N,) for packed 1D inputs
        # Works for both 2D (batched sequences) and 1D (packed per-token) formats
        timesteps = timesteps.float()

        # NOTE: Removed explicit shape unpacking to support both 1D and 2D inputs
        # For 1D: (N,) -> unsqueeze(-1) -> (N, 1) -> broadcast with freqs
        # For 2D: (B, T) -> unsqueeze(-1) -> (B, T, 1) -> broadcast with freqs
        device = timesteps.device

        half_dim = self.embedding_dim // 2
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        freqs = timesteps.unsqueeze(-1) * exponent.exp()

        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        enc = torch.cat([sin, cos], dim=-1)

        return enc

class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(1)

        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        output = torch.bmm(x, selected_W) + selected_b.unsqueeze(1)

        if is_2d:
            output = output.squeeze(1)

        return output


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        B, T, _ = actions.shape

        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError("Expected `timesteps` to have shape (B,)")

        a_emb = self.W1(actions, cat_ids)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        x = self.W3(x, cat_ids)
        return x


class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        hidden = F.relu(self.layer1(x))
        return self.layer2(hidden)


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

        self.W1 = nn.Linear(action_dim, hidden_size)
        self.W2 = nn.Linear(2 * hidden_size, hidden_size)
        self.W3 = nn.Linear(hidden_size, hidden_size)
        
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        Encode action sequences with timestep conditioning.

        Args:
            actions (torch.Tensor): Action sequence
                - 2D: (B*Chunk, action_dim) - packed actions (Training-Time RTC)
                - 3D: (B, T, action_dim) - batched sequences
            timesteps (torch.Tensor): Timestep information
                - Per-token mode (2D actions, RTC): (B*Chunk,) - one per action token
                - Scalar mode (3D actions): (B,) - broadcast to all actions

        Returns:
            torch.Tensor: Encoded action features
                - 2D input: (B*Chunk, hidden_size)
                - 3D input: (B, T, hidden_size)
        """

        if actions.dim() == 2:
            B_times_Chunk, A_dim = actions.shape

            if timesteps.dim() == 1 and timesteps.shape[0] == B_times_Chunk:
                a_emb = self.W1(actions)  # (B*Chunk, hidden_size)
                tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)  # (B*Chunk, hidden_size)

            else:
                raise ValueError(
                    f"For 2D actions with shape {actions.shape}, expected per-token timesteps "
                    f"with shape ({B_times_Chunk},), got {timesteps.shape}. "
                    f"Training-time RTC requires per-token timesteps."
                )

            # Concatenate and process
            x = torch.cat([a_emb, tau_emb], dim=-1)  # (B*Chunk, 2*hidden_size)
            x = swish(self.W2(x))  # (B*Chunk, hidden_size)
            x = self.W3(x)  # (B*Chunk, hidden_size)
            return x

        elif actions.dim() == 3:
            B, T, _ = actions.shape

            if timesteps.dim() == 1 and timesteps.shape[0] == B:
                timesteps = timesteps.unsqueeze(1).expand(-1, T)  # (B,) -> (B, T)
            else:
                raise ValueError(f"Expected timesteps shape (B,) for 3D actions, got {timesteps.shape}")

            a_emb = self.W1(actions)
            tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

            x = torch.cat([a_emb, tau_emb], dim=-1)
            x = swish(self.W2(x))

            x = self.W3(x)
            return x

        else:
            raise ValueError(f"Actions must be 2D or 3D, got {actions.dim()}D")