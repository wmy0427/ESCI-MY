from torch import nn

from .model import ModelConfig, match_length
from .separators import (
    DPRNNBlock,
    DPTNetBlock,
    GlobalLayerNorm,
    checkpoint_block,
    overlap_add,
    segment,
)


class BranchMultiExitSeparator(nn.Module):
    """Shared low blocks with separate early and final high-level branches."""

    def __init__(
        self,
        backbone: str,
        in_channels: int,
        num_speakers: int,
        chunk_size: int,
        bottleneck_channels: int,
        hidden_channels: int,
        num_blocks: int,
        early_exit_block: int,
        shared_blocks: int,
        nhead: int = 4,
        checkpoint_blocks: bool = False,
    ):
        super().__init__()
        if backbone not in {"dprnn", "dptnet"}:
            raise ValueError("backbone must be dprnn or dptnet")
        if not (0 < shared_blocks < early_exit_block < num_blocks):
            raise ValueError("Need 0 < shared_blocks < early_exit_block < num_blocks")

        self.backbone = backbone
        self.in_channels = in_channels
        self.num_speakers = num_speakers
        self.chunk_size = chunk_size
        self.checkpoint_blocks = checkpoint_blocks
        self.shared_block_count = int(shared_blocks)
        self.early_exit_block = int(early_exit_block)
        self.num_blocks = int(num_blocks)

        self.norm = GlobalLayerNorm(in_channels)
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, 1)

        def make_block():
            if backbone == "dprnn":
                return DPRNNBlock(bottleneck_channels, hidden_channels)
            return DPTNetBlock(bottleneck_channels, nhead, hidden_channels * 4)

        self.shared_blocks = nn.ModuleList([make_block() for _ in range(shared_blocks)])
        self.early_blocks = nn.ModuleList(
            [make_block() for _ in range(early_exit_block - shared_blocks)]
        )
        self.final_blocks = nn.ModuleList(
            [make_block() for _ in range(num_blocks - shared_blocks)]
        )

        self.final_prelu = nn.PReLU()
        self.final_mask = nn.Sequential(
            nn.Conv1d(bottleneck_channels, num_speakers * in_channels, 1),
            nn.ReLU(),
        )
        self.early_prelu = nn.PReLU()
        self.early_mask = nn.Sequential(
            nn.Conv1d(bottleneck_channels, num_speakers * in_channels, 1),
            nn.ReLU(),
        )

    def _run_blocks(self, chunks, blocks):
        for block in blocks:
            if self.checkpoint_blocks and self.training and chunks.requires_grad:
                chunks = checkpoint_block(block, chunks)
            else:
                chunks = block(chunks)
        return chunks

    def _to_masks(self, x, prelu, head):
        masks = head(prelu(x))
        batch, _, frames = masks.shape
        return masks.view(batch, self.num_speakers, self.in_channels, frames)

    def _shared_chunks(self, features):
        x = self.bottleneck(self.norm(features))
        chunks, framed_len = segment(x, self.chunk_size)
        chunks = self._run_blocks(chunks, self.shared_blocks)
        return chunks, framed_len

    def _chunks_to_feature(self, chunks, framed_len, target_frames):
        x = overlap_add(chunks, framed_len)
        return x[..., :target_frames]

    def initialize_early_branch_from_final(self):
        if len(self.early_blocks) > len(self.final_blocks):
            raise RuntimeError("Early branch has more blocks than final branch.")
        for early_block, final_block in zip(self.early_blocks, self.final_blocks):
            early_block.load_state_dict(final_block.state_dict())
        self.early_prelu.load_state_dict(self.final_prelu.state_dict())
        self.early_mask.load_state_dict(self.final_mask.state_dict())

    def forward_early(self, features):
        shared_chunks, framed_len = self._shared_chunks(features)
        early_chunks = self._run_blocks(shared_chunks, self.early_blocks)
        early_x = self._chunks_to_feature(early_chunks, framed_len, features.size(-1))
        return self._to_masks(early_x, self.early_prelu, self.early_mask)

    def forward_multi_exit(self, features, return_early=True):
        shared_chunks, framed_len = self._shared_chunks(features)
        final_chunks = self._run_blocks(shared_chunks, self.final_blocks)
        final_x = self._chunks_to_feature(final_chunks, framed_len, features.size(-1))
        final_masks = self._to_masks(final_x, self.final_prelu, self.final_mask)

        early_masks = None
        if return_early:
            early_chunks = self._run_blocks(shared_chunks, self.early_blocks)
            early_x = self._chunks_to_feature(
                early_chunks,
                framed_len,
                features.size(-1),
            )
            early_masks = self._to_masks(early_x, self.early_prelu, self.early_mask)
        return final_masks, early_masks

    def forward(self, features):
        final_masks, _ = self.forward_multi_exit(features, return_early=False)
        return final_masks


class BranchMultiExitTasNet(nn.Module):
    """B6-protected final branch plus an independent early branch."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.coarse_encoder = nn.Sequential(
            nn.Conv1d(
                1,
                config.coarse_channels,
                config.coarse_kernel_size,
                stride=config.coarse_stride,
                bias=False,
            ),
            nn.ReLU(),
        )
        self.coarse_separator = BranchMultiExitSeparator(
            backbone=config.backbone,
            in_channels=config.coarse_channels,
            num_speakers=config.num_speakers,
            chunk_size=config.chunk_size,
            bottleneck_channels=config.bottleneck_channels,
            hidden_channels=config.hidden_channels,
            num_blocks=config.num_blocks,
            early_exit_block=config.multi_exit_block,
            shared_blocks=config.branch_shared_blocks,
            nhead=config.nhead,
            checkpoint_blocks=config.checkpoint_blocks,
        )
        self.coarse_decoder = nn.ConvTranspose1d(
            config.coarse_channels,
            1,
            config.coarse_kernel_size,
            stride=config.coarse_stride,
            bias=False,
        )
        self.early_decoder = nn.ConvTranspose1d(
            config.coarse_channels,
            1,
            config.coarse_kernel_size,
            stride=config.coarse_stride,
            bias=False,
        )

    def initialize_early_branch_from_final(self):
        self.coarse_separator.initialize_early_branch_from_final()
        self.early_decoder.load_state_dict(self.coarse_decoder.state_dict())

    def _decode(self, decoder, features, masks, original_len):
        latents = features.unsqueeze(1) * masks
        batch, speakers, channels, frames = latents.shape
        wav = decoder(latents.reshape(batch * speakers, channels, frames))
        return match_length(wav.view(batch, speakers, -1), original_len)

    def forward_early(self, mixture):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        features = self.coarse_encoder(mixture)
        early_masks = self.coarse_separator.forward_early(features)
        return self._decode(self.early_decoder, features, early_masks, original_len)

    def forward(self, mixture, return_coarse=False):
        if mixture.ndim == 2:
            mixture = mixture.unsqueeze(1)
        original_len = mixture.size(-1)
        features = self.coarse_encoder(mixture)
        final_masks, early_masks = self.coarse_separator.forward_multi_exit(
            features,
            return_early=return_coarse,
        )
        final_wav = self._decode(
            self.coarse_decoder,
            features,
            final_masks,
            original_len,
        )
        if return_coarse:
            early_wav = self._decode(
                self.early_decoder,
                features,
                early_masks,
                original_len,
            )
            return final_wav, early_wav
        return final_wav
