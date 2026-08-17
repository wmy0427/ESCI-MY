import torch
from torch import nn
from torch.nn import functional as F


EPS = 1e-8


def extract_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    if isinstance(output, dict):
        for value in output.values():
            if torch.is_tensor(value):
                return value
    raise TypeError(f"Could not extract a tensor from output type {type(output)!r}")


def _modulelist_candidates(separator):
    candidates = []
    for path, module in separator.named_modules():
        if isinstance(module, nn.ModuleList):
            candidates.append((path, module))
    return candidates


def find_block_container(separator, expected_blocks):
    candidates = _modulelist_candidates(separator)
    exact = [(path, module) for path, module in candidates if len(module) == expected_blocks]
    if len(exact) == 1:
        return exact[0]

    details = [
        {
            "path": path,
            "length": len(module),
            "child_types": sorted({child.__class__.__name__ for child in module}),
        }
        for path, module in candidates
    ]
    raise RuntimeError(
        "Could not uniquely find DPRNN top-level block ModuleList "
        f"with expected length {expected_blocks}. Candidates: {details}"
    )


class TrajectoryHook:
    def __init__(self, blocks, detach=False):
        self.blocks = list(blocks)
        self.detach = detach
        self.handles = []
        self.inputs = []
        self.outputs = []

    def __enter__(self):
        self.register()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def register(self):
        self.close()
        self.clear()
        if not self.blocks:
            raise ValueError("TrajectoryHook requires at least one block")
        self.handles.append(self.blocks[0].register_forward_pre_hook(self._pre_hook))
        for index, block in enumerate(self.blocks, start=1):
            self.handles.append(block.register_forward_hook(self._make_post_hook(index)))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def clear(self):
        self.inputs = [None]
        self.outputs = [None for _ in self.blocks]

    def _store(self, tensor):
        tensor = tensor.float()
        return tensor.detach() if self.detach else tensor

    def _pre_hook(self, _module, args):
        if not args:
            raise TypeError("First DPRNN block pre-hook received no input")
        self.inputs[0] = self._store(extract_tensor(args[0]))

    def _make_post_hook(self, index):
        def hook(_module, _args, output):
            self.outputs[index - 1] = self._store(extract_tensor(output))

        return hook

    @property
    def features(self):
        if not self.inputs or self.inputs[0] is None:
            raise RuntimeError("TrajectoryHook is missing H0. Did you run a forward pass?")
        if any(output is None for output in self.outputs):
            raise RuntimeError("TrajectoryHook is missing one or more block outputs.")
        return [self.inputs[0], *self.outputs]


def normalize_feature(x):
    if x.ndim < 3:
        raise ValueError(f"Expected feature shape [B, C, ...], got {tuple(x.shape)}")
    batch, channels = x.shape[:2]
    return x.float().reshape(batch, channels, -1)


def feature_delta(features, i):
    if i < 1:
        raise ValueError("Block index i is 1-based and must be >= 1")
    if i >= len(features):
        raise ValueError(f"Block index {i} is out of range for {len(features) - 1} blocks")
    return features[i] - features[i - 1]


def _match_positions(a, b):
    if a.size(1) != b.size(1):
        raise ValueError(
            f"Channel mismatch in trajectory features: {a.size(1)} vs {b.size(1)}"
        )
    target_positions = max(a.size(-1), b.size(-1))
    if a.size(-1) != target_positions:
        a = F.interpolate(a, size=target_positions, mode="linear", align_corners=False)
    if b.size(-1) != target_positions:
        b = F.interpolate(b, size=target_positions, mode="linear", align_corners=False)
    return a, b


def cosine_delta_loss(student_delta, teacher_delta):
    student = normalize_feature(student_delta)
    teacher = normalize_feature(teacher_delta)
    student, teacher = _match_positions(student, teacher)
    student_flat = student.reshape(student.size(0), -1)
    teacher_flat = teacher.reshape(teacher.size(0), -1)
    cosine = F.cosine_similarity(student_flat, teacher_flat, dim=1, eps=EPS).mean()
    return 1.0 - cosine


def trajectory_distillation_loss(student_features, teacher_features, mapping, weights):
    losses = []
    weight_values = []
    stats = {"traj_mapping": dict(mapping)}
    for student_block, teacher_block in sorted(mapping.items()):
        weight = float(weights.get(student_block, 1.0))
        if weight <= 0.0:
            continue
        delta_s = feature_delta(student_features, int(student_block))
        delta_t = feature_delta(teacher_features, int(teacher_block))
        block_loss = cosine_delta_loss(delta_s, delta_t)
        losses.append(weight * block_loss)
        weight_values.append(weight)
        stats[f"traj_cos_block{student_block}"] = float((1.0 - block_loss).detach().cpu())

    if not losses:
        raise ValueError("trajectory_distillation_loss received no positive layer weights")

    total_weight = sum(weight_values)
    loss = sum(losses) / total_weight
    stats["traj_loss"] = float(loss.detach().cpu())
    return loss, stats
