"""Self-similarity matrix (SSM) features and query-conditioned residual gating.

Frames are processed in chunks (4 frames by default). For each chunk:

1. SSM: cosine similarity between all pairs of visual tokens, computed
   before token merging so that the repetition structure is still intact.
2. The SSM is max-pooled to 8x8 and mapped by an MLP to one residual vector
   of the LLM's hidden size.
3. A scalar gate in (0, 1), predicted from the prompt embeddings, scales the
   residual, which is added to every merged token of the chunk.
"""
import torch
import torch.nn.functional as F
from torch import nn

SSM_POOL_SIZE = 8


def compute_ssm(tokens):
    """(chunks, num_tokens, dim) -> (chunks, num_tokens, num_tokens)"""
    tokens = F.normalize(tokens, p=2, dim=-1)
    return torch.einsum("bic,bjc->bij", tokens, tokens)


def summarize_ssm(ssm, pool_size=SSM_POOL_SIZE):
    """(chunks, num_tokens, num_tokens) -> (chunks, pool_size ** 2)"""
    return F.adaptive_max_pool2d(ssm.unsqueeze(1), (pool_size, pool_size)).flatten(start_dim=1)


def build_residual_network(output_dim, pool_size=SSM_POOL_SIZE):
    """Maps a pooled SSM to a residual in the merged-token space."""
    input_dim = pool_size * pool_size
    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, 512),
        nn.GELU(),
        nn.Linear(512, output_dim),
    )


def build_gate_predictor(hidden_size):
    """Maps a prompt embedding to the scalar weight of the residual."""
    return nn.Sequential(
        nn.LayerNorm(hidden_size),
        nn.Linear(hidden_size, 512),
        nn.GELU(),
        nn.Linear(512, 1),
        nn.Sigmoid(),
    )


def apply_gated_residual(merged_tokens, residual, prompt_embeds, gate_predictor):
    """
    merged_tokens: (chunks, num_merged_tokens, dim)
    residual:      (chunks, 1, dim)
    prompt_embeds: (1, sequence_length, dim)

    Returns the corrected tokens and the gate value.
    """
    # The query representation is the mean of all prompt token embeddings.
    gate = gate_predictor(prompt_embeds.mean(dim=1)).unsqueeze(-1)  # (1, 1, 1)
    return merged_tokens + residual * gate, gate


def init_gating_weights(module, residual_network, gate_predictor):
    """
    Initialize the SSM modules when they are absent from the checkpoint, e.g.
    when starting from the InternVideo2.5 weights.
    """
    ours = list(residual_network) + list(gate_predictor)
    if not any(module is m for m in ours):
        return
    if isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif module is residual_network[3]:
        # Near zero, so training starts close to the base model.
        with torch.no_grad():
            module.weight.uniform_(-1e-8, 1e-8)
            module.bias.uniform_(-1e-8, 1e-8)
    elif module is gate_predictor[3]:
        # The gate starts at 0.05.
        nn.init.zeros_(module.weight)
        nn.init.constant_(module.bias, torch.logit(torch.tensor(0.05)).item())
    elif isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight, a=5 ** 0.5)
        fan_in = module.weight.shape[1]
        nn.init.uniform_(module.bias, -fan_in ** -0.5, fan_in ** -0.5)
