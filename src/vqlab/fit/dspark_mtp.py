"""The trunk's MTP head as a one-token drafter (dd.RowDrafter), so
`fit dspark eval` scores it on the same held-out rows, by the same rule, as
every DSpark drafter.

Teacher-forced, as the head serves (mtp/loop.py, one cache row per committed
token): it reads the trunk's pre-norm final hidden state at every position
0..p and the row's real token after each, and its argmax at anchor p is its
draft of t_{p+2}. Block size 1, so its accepted run is its acceptance rate.
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab.fit import dspark_drafter as dd

# positions per head forward: its attention is CHUNK x row length x heads fp32,
# 2 GiB at a 32k-token row with 16 heads
CHUNK = 1024


class MtpDrafter:
    block_size = 1

    def __init__(self, head, new_cache, n_layers: int) -> None:
        self.head, self.new_cache = head, new_cache
        self.target_layers = (n_layers - 1,)     # captured as the final norm's input

    @classmethod
    def load(cls, trunk: dd.Trunk, sidecar: Path) -> MtpDrafter:
        from vqlab.mtp.loop import load_mtp_head
        head, spec = load_mtp_head(trunk.text, sidecar)
        return cls(head, lambda: spec.make_draft_cache(head.arch),
                   trunk.args.num_hidden_layers)

    def draft_row(self, trunk: dd.Trunk, main_h: mx.array, ids: np.ndarray,
                  anchors: np.ndarray) -> mx.array:
        """[A, 1]: the head over positions 0 .. the last anchor, a CHUNK at
        a time on one cache, projected to the vocabulary at the anchors."""
        cache, nxt, out = self.new_cache(), mx.array(ids[1:], dtype=mx.int32), []
        end = int(anchors[-1]) + 1
        for s in range(0, end, CHUNK):
            e = min(s + CHUNK, end)
            h = self.head.draft_hidden(main_h[None, s:e], nxt[None, s:e], cache)
            here = anchors[(anchors >= s) & (anchors < e)] - s
            if len(here):
                out.append(mx.argmax(trunk.head(h[0][mx.array(here)]), axis=-1))
            mx.eval(out[-1:], cache.state)
        return mx.concatenate(out)[:, None]
