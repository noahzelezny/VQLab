"""A published Qwen3DSparkModel drafter head (NVIDIA Model-Optimizer's dspark,
PR 2340: modelopt/torch/speculative/plugins/modeling_dflash.py,
modeling_dspark.py, hf_dflash.py) in MLX, for MEASUREMENT only: `fit dspark
eval --qwen3-dspark DIR` scores its held-out agreement on our trunk with the
same eval as our own sidecars. Nothing here trains or serves.

Its forward, read from that source (DFlashModule.forward,
DFlashAttention.forward, HFDSparkModel.pseudo_speculative_generate):

    ctx      hidden_norm(fc(concat of the target layers' outputs)) per
             committed position (HF hidden_states[lid + 1])
    block    [t, mask_token x (K-1)] embedded with the trunk's table; t is the
             token at p+1 and the block sits at positions p+1..p+K
    layer    x = input_layernorm(h); q = q_norm(q_proj(x)); keys and values
             project ctx AND x, k_norm on every key (no input norm on ctx);
             RoPE (HF Qwen3: full head_dim, rotate_half, rope_theta) on q at
             the block's positions, on keys at theirs; no output gate;
             h += o_proj(attn); h += mlp(post_attention_layernorm(h))
    mask     a block query at position q sees context j < p+1 with
             j > q - sliding_window, and its whole block (bidirectional)
    logits   trunk lm_head(norm(h)) + markov_w2(markov_w1(prev)) (vanilla),
             prev = t for depth 0, then the depth before's pick

The key set is the checkpoint's: fc, hidden_norm, layers.N.{input_layernorm,
post_attention_layernorm, self_attn.{q,k,v,o}_proj, q_norm, k_norm,
mlp.{gate,up,down}_proj}, norm, markov_head.markov_w{1,2},
confidence_head.proj (with a bias).
"""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
from mlx import nn

from vqlab.fit import dspark_drafter as dd

WEIGHTS = "model.safetensors"
MARKOV_TYPE = "vanilla"     # the only head variant this forward implements


class _Attention(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        D, hd = cfg["hidden_size"], cfg["head_dim"]
        H, KV = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.num_attention_heads, self.head_dim, self.scale = H, hd, hd ** -0.5
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.q_norm = nn.RMSNorm(hd, eps=cfg["rms_norm_eps"])
        self.k_norm = nn.RMSNorm(hd, eps=cfg["rms_norm_eps"])


class _Layer(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        D, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.self_attn = _Attention(cfg)
        self.mlp = dd.SwiGLU(D, cfg["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(D, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(D, eps=eps)


class Qwen3DSpark(nn.Module):
    """The published head; `draft` is eval's dd.BlockDrafter interface."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        dflash = cfg["dflash_config"]
        if dflash.get("markov_head_type", MARKOV_TYPE) != MARKOV_TYPE or dflash.get("causal"):
            raise ValueError(f"only a bidirectional {MARKOV_TYPE}-Markov head is implemented")
        D = cfg["hidden_size"]
        self.block_size = int(cfg["block_size"])
        self.target_layers = tuple(dflash["target_layer_ids"])
        self.window = int(dflash["swa_window_size"]) if dflash.get("use_swa") else 1 << 30
        self.mask_id = int(dflash["mask_token_id"])
        self.fc = nn.Linear(len(self.target_layers) * D, D, bias=False)
        self.hidden_norm = nn.RMSNorm(D, eps=cfg["rms_norm_eps"])
        self.layers = [_Layer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(D, eps=cfg["rms_norm_eps"])
        self.markov_head = dd.Markov(cfg["vocab_size"], int(dflash["markov_rank"]))
        self.confidence_head = dd.Confidence(D + int(dflash["markov_rank"]), bias=True)
        self._rope = nn.RoPE(cfg["head_dim"], traditional=False, base=float(cfg["rope_theta"]))

    @classmethod
    def load(cls, d: Path) -> Qwen3DSpark:
        """The head from a checkpoint dir (config.json + model.safetensors),
        every key required."""
        head = cls(json.loads((Path(d) / "config.json").read_text()))
        head.load_weights(str(Path(d) / WEIGHTS), strict=True)
        mx.eval(head.parameters())
        return head

    def hidden(self, trunk: dd.Trunk, b: dd.Batch) -> mx.array:
        """The group's blocks -> norm(h) [G, K, D]."""
        K = self.block_size
        ctx = self.hidden_norm(self.fc(b.main_h[None]))
        mask = dd.context_mask(b.anchors, b.start, b.main_h.shape[0], self.window, K,
                               per_query=True)
        h = trunk.embed(dd.block_ids(b.first, K, self.mask_id))
        pos = (b.anchors + 1).astype(mx.int32)
        for lay in self.layers:
            kv = dd.context_kv(lay.self_attn, self._rope, ctx, b.start)
            h = h + dd.attend(lay.self_attn, self._rope, lay.input_layernorm(h), kv, mask, pos)
            h = h + lay.mlp(lay.post_attention_layernorm(h))
        return self.norm(h)

    def draft(self, trunk: dd.Trunk, b: dd.Batch) -> mx.array:
        base = trunk.head(self.hidden(trunk, b))
        return dd.greedy_markov(base, self.markov_head, b.first)
