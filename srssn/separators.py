import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def checkpoint_block(block, x):
    try:
        return checkpoint(block, x, use_reentrant=False)
    except TypeError:
        return checkpoint(block, x)


class ResidualEarlyAdapter(nn.Module):
    """Small residual adapter used only by the early-exit branch."""

    def __init__(self, channels: int, hidden_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.PReLU(hidden_channels),
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.PReLU(hidden_channels),
            nn.Conv1d(hidden_channels, channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class GlobalLayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=(1, 2), keepdim=True)
        var = ((x - mean) ** 2).mean(dim=(1, 2), keepdim=True)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


def segment(x: torch.Tensor, chunk_size: int):
    hop = chunk_size // 2
    if x.size(-1) < chunk_size:
        pad = chunk_size - x.size(-1)
    else:
        pad = (hop - (x.size(-1) - chunk_size) % hop) % hop
    x = F.pad(x, (0, pad))
    framed_len = x.size(-1)
    chunks = x.unfold(2, chunk_size, hop)
    return chunks.permute(0, 1, 3, 2).contiguous(), framed_len


def overlap_add(chunks: torch.Tensor, target_len: int):
    bsz, channels, chunk_size, n_chunks = chunks.shape
    hop = chunk_size // 2
    total_len = hop * (n_chunks - 1) + chunk_size
    out = chunks.new_zeros(bsz, channels, total_len)
    norm = chunks.new_zeros(total_len)
    for idx in range(n_chunks):
        start = idx * hop
        out[:, :, start : start + chunk_size] += chunks[:, :, :, idx]
        norm[start : start + chunk_size] += 1.0
    out = out / norm.clamp_min(1.0).view(1, 1, -1)
    return out[:, :, :target_len]


class DPRNNBlock(nn.Module):
    def __init__(self, channels: int, hidden_channels: int):
        super().__init__()
        self.intra = nn.LSTM(channels, hidden_channels, batch_first=True, bidirectional=True)
        self.intra_proj = nn.Linear(hidden_channels * 2, channels)
        self.intra_norm = nn.GroupNorm(1, channels)
        self.inter = nn.LSTM(channels, hidden_channels, batch_first=True, bidirectional=True)
        self.inter_proj = nn.Linear(hidden_channels * 2, channels)
        self.inter_norm = nn.GroupNorm(1, channels)

    def forward(self, x):
        bsz, channels, chunk_len, n_chunks = x.shape
        y = x.permute(0, 3, 2, 1).reshape(bsz * n_chunks, chunk_len, channels)
        y, _ = self.intra(y)
        y = self.intra_proj(y)
        y = y.reshape(bsz, n_chunks, chunk_len, channels).permute(0, 3, 2, 1)
        y = self.intra_norm(y.reshape(bsz, channels, -1)).reshape_as(x)
        x = x + y

        y = x.permute(0, 2, 3, 1).reshape(bsz * chunk_len, n_chunks, channels)
        y, _ = self.inter(y)
        y = self.inter_proj(y)
        y = y.reshape(bsz, chunk_len, n_chunks, channels).permute(0, 3, 1, 2)
        y = self.inter_norm(y.reshape(bsz, channels, -1)).reshape_as(x)
        return x + y


class DPTNetBlock(nn.Module):
    """Lightweight dual-path transformer block."""

    def __init__(self, channels: int, nhead: int, ff_channels: int):
        super().__init__()
        self.intra = nn.TransformerEncoderLayer(
            channels,
            nhead=nhead,
            dim_feedforward=ff_channels,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.inter = nn.TransformerEncoderLayer(
            channels,
            nhead=nhead,
            dim_feedforward=ff_channels,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

    def forward(self, x):
        bsz, channels, chunk_len, n_chunks = x.shape
        y = x.permute(0, 3, 2, 1).reshape(bsz * n_chunks, chunk_len, channels)
        y = self.intra(y)
        y = y.reshape(bsz, n_chunks, chunk_len, channels).permute(0, 3, 2, 1)
        x = x + y

        y = x.permute(0, 2, 3, 1).reshape(bsz * chunk_len, n_chunks, channels)
        y = self.inter(y)
        y = y.reshape(bsz, chunk_len, n_chunks, channels).permute(0, 3, 1, 2)
        return x + y


class DualPathSeparator(nn.Module):
    def __init__(
        self,
        backbone: str,
        in_channels: int,
        num_speakers: int,
        chunk_size: int,
        bottleneck_channels: int,
        hidden_channels: int,
        num_blocks: int,
        nhead: int = 4,
        checkpoint_blocks: bool = False,
        early_exit_block: int = 0,
        early_adapter_channels: int = 0,
        repeat_last_block: int = 0,
        shared_block_index: int = 3,
    ):
        super().__init__()
        if backbone not in {"dprnn", "dptnet"}:
            raise ValueError("backbone must be dprnn or dptnet")
        self.in_channels = in_channels
        self.num_speakers = num_speakers
        self.chunk_size = chunk_size
        self.checkpoint_blocks = checkpoint_blocks
        self.early_exit_block = int(early_exit_block)
        self.repeat_last_block = int(repeat_last_block)
        self.shared_block_index = int(shared_block_index)
        if self.early_exit_block < 0 or self.early_exit_block >= num_blocks:
            raise ValueError("early_exit_block must be 0 or lie in [1, num_blocks - 1]")
        if self.repeat_last_block < 0:
            raise ValueError("repeat_last_block must be >= 0")
        if self.repeat_last_block > 0 and num_blocks < 1:
            raise ValueError("repeat_last_block requires at least one separator block")
        if self.repeat_last_block > 0 and backbone != "dprnn":
            raise ValueError("repeat_last_block is only supported for DPRNN separators")
        if not 0 <= self.shared_block_index < num_blocks:
            if self.shared_block_index == 3 and num_blocks > 0:
                # Backward-compatible default for pre-STI baselines with <4 blocks.
                self.shared_block_index = num_blocks - 1
            else:
                raise ValueError("shared_block_index must select an existing separator block")

        self.norm = GlobalLayerNorm(in_channels)
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, 1)
        blocks = []
        for _ in range(num_blocks):
            if backbone == "dprnn":
                blocks.append(DPRNNBlock(bottleneck_channels, hidden_channels))
            else:
                blocks.append(DPTNetBlock(bottleneck_channels, nhead, hidden_channels * 4))
        self.blocks = nn.ModuleList(blocks)
        self.prelu = nn.PReLU()
        self.mask = nn.Sequential(
            nn.Conv1d(bottleneck_channels, num_speakers * in_channels, 1),
            nn.ReLU(),
        )
        self.early_mask = (
            nn.Sequential(
                nn.Conv1d(bottleneck_channels, num_speakers * in_channels, 1),
                nn.ReLU(),
            )
            if self.early_exit_block > 0
            else None
        )
        self.early_adapter = (
            ResidualEarlyAdapter(
                bottleneck_channels,
                early_adapter_channels,
            )
            if self.early_exit_block > 0 and early_adapter_channels > 0
            else None
        )

    def _run_block(self, block, chunks):
        if self.checkpoint_blocks and self.training and chunks.requires_grad:
            return checkpoint_block(block, chunks)
        return block(chunks)

    def _to_masks(self, x, head):
        masks = head(self.prelu(x))
        bsz, _, time = masks.shape
        return masks.view(bsz, self.num_speakers, self.in_channels, time)

    def _early_to_masks(self, x):
        if self.early_adapter is not None:
            x = x + self.early_adapter(x)
        return self._to_masks(x, self.early_mask)

    def encode_and_run_unique_blocks(self, features):
        """Return the post-unique-block DPRNN chunk state without tail repeats."""
        x = self.bottleneck(self.norm(features))
        chunks, framed_len = segment(x, self.chunk_size)
        for block in self.blocks:
            chunks = self._run_block(block, chunks)
        return chunks, framed_len, features.size(-1)

    def encode_and_run_unique_blocks_with_pre_tail(self, features):
        """Return initial and pre-shared-block states for conditional iteration."""
        if not self.blocks:
            raise RuntimeError("pre-tail state requires at least one separator block")
        x = self.bottleneck(self.norm(features))
        chunks, framed_len = segment(x, self.chunk_size)
        mixture_chunks = chunks
        pre_tail = None
        for index, block in enumerate(self.blocks):
            if index == self.shared_block_index:
                pre_tail = chunks
            chunks = self._run_block(block, chunks)
        return chunks, pre_tail, mixture_chunks, framed_len, features.size(-1)

    def run_shared_tail(self, chunks, repeats):
        """Apply the existing final block repeatedly without creating parameters."""
        repeats = int(repeats)
        if repeats < 0:
            raise ValueError("repeats must be >= 0")
        if repeats > 0 and not self.blocks:
            raise RuntimeError("shared-tail execution requires at least one block")
        for _ in range(repeats):
            chunks = self._run_block(self.blocks[self.shared_block_index], chunks)
        return chunks

    def masks_from_chunks(self, chunks, framed_len, feature_len):
        x = self.features_from_chunks(chunks, framed_len, feature_len)
        return self.masks_from_features(x)

    def features_from_chunks(self, chunks, framed_len, feature_len):
        """Merge the original 4D DPRNN chunks without applying the mask head."""
        return overlap_add(chunks, framed_len)[..., :feature_len]

    def masks_from_features(self, features):
        """Apply the existing separator mask head to a merged 3D representation."""
        return self._to_masks(features, self.mask)

    def forward_early(self, features):
        """Run only up to the configured early-exit DPRNN block."""
        if self.early_mask is None:
            raise RuntimeError("This separator was created without an early exit.")
        x = self.bottleneck(self.norm(features))
        chunks, framed_len = segment(x, self.chunk_size)
        for index, block in enumerate(self.blocks, start=1):
            chunks = self._run_block(block, chunks)
            if index == self.early_exit_block:
                early_x = overlap_add(chunks, framed_len)
                early_x = early_x[..., : features.size(-1)]
                return self._early_to_masks(early_x)
        raise RuntimeError("Early-exit block was not reached.")

    def forward_multi_exit(self, features, return_early=True):
        if self.early_mask is None:
            raise RuntimeError("This separator was created without an early exit.")
        x = self.bottleneck(self.norm(features))
        chunks, framed_len = segment(x, self.chunk_size)
        early_masks = None
        for index, block in enumerate(self.blocks, start=1):
            chunks = self._run_block(block, chunks)
            if return_early and index == self.early_exit_block:
                early_x = overlap_add(chunks, framed_len)
                early_x = early_x[..., : features.size(-1)]
                early_masks = self._early_to_masks(early_x)
        x = overlap_add(chunks, framed_len)
        x = x[..., : features.size(-1)]
        final_masks = self._to_masks(x, self.mask)
        return final_masks, early_masks

    def forward(self, features):
        chunks, framed_len, feature_len = self.encode_and_run_unique_blocks(features)
        chunks = self.run_shared_tail(chunks, self.repeat_last_block)
        return self.masks_from_chunks(chunks, framed_len, feature_len)
