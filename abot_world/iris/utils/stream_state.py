"""Streaming-state helpers for CausalInferencePipeline.

These helpers save, restore, and extend the rolling KV window that Iris keeps
while it streams a world. They are duck-typed (they only touch the attributes
listed below), so unit tests can drive them with a small fake pipeline and no
model weights:

    pipeline.generator            callable Wan wrapper (``generator.model`` holds
                                  ``blocks`` / ``freqs`` on a real model)
    pipeline.kv_cache1            list[dict] (one dict per transformer block)
    pipeline.crossattn_cache      list[dict] | None
    pipeline.conditional_dict     dict with prompt/ref/action conditions
    pipeline.current_start_frame  int, latent frames already in the stream
    pipeline.num_input_frames     int
    pipeline.frame_seq_length     int, tokens per latent frame
    pipeline.num_frame_per_block  int
    pipeline.local_attn_size      int (-1 = no sliding window)
    pipeline.args.context_noise   int timestep used for clean context frames
    pipeline.set_act(...)         installs the per-frame action condition
    pipeline._ensure_stream_caches(batch_size, dtype, device)

How Iris keeps memory (what these helpers rely on)
--------------------------------------------------
* ``kv_cache1[layer]["k"/"v"]`` is a fixed-size buffer:
  ``ref_tokens + local_attn_size * frame_seq_length`` tokens. Reference tokens
  (the 5 character views) sit at the front and are never evicted; video tokens
  roll through the rest. VRAM use therefore never grows with session length.
* With ``use_relative_rope`` (every shipped Iris config) the temporal RoPE id of
  each cached frame is re-computed relative to the visible window and clamped
  to ``0..local_attn_size-1``. ``current_start_frame`` and ``global_end_index``
  are plain Python / int64 counters, so a stream can run indefinitely.
* With absolute RoPE (not used by any shipped config) the temporal id is the
  absolute latent frame index, so the 1024-entry rotary table is a hard limit.
  :func:`max_stream_latent_frames` reports it so callers can end cleanly.
"""
from __future__ import annotations

from typing import Callable, Iterable, Iterator

import torch

KV_INDEX_KEYS = ("global_end_index", "local_end_index", "ref_token_len")
KV_TENSOR_KEYS = ("k", "v", "k_raw", "k_roped")
LAYOUT_KEYS = (
    "num_layers", "cache_tokens", "num_heads", "head_dim",
    "frame_seq_length", "kv_cache_extra_tokens",
)
STATE_FORMAT = "abot-iris-stream-state"
STATE_VERSION = 1


class StreamStateMismatch(RuntimeError):
    """Saved stream state does not fit the currently loaded model/config."""


# ── RoPE / session-length safety ──────────────────────────────────────────────

def _model(pipeline):
    return getattr(getattr(pipeline, "generator", None), "model", None)


def uses_relative_rope(pipeline) -> bool:
    """True when every attention block re-ropes keys relative to the window."""
    blocks = list(getattr(_model(pipeline), "blocks", ()) or ())
    return bool(blocks) and all(
        bool(getattr(getattr(block, "self_attn", None), "use_relative_rope", False))
        for block in blocks
    )


def rope_table_frames(pipeline) -> int | None:
    freqs = getattr(_model(pipeline), "freqs", None)
    return int(freqs.shape[0]) if freqs is not None else None


def max_stream_latent_frames(pipeline) -> int | None:
    """Largest ``current_start_frame + block`` the model can address.

    ``None`` means unlimited: relative RoPE keeps temporal ids window-local, the
    KV buffers are fixed-size ring buffers, and the counters are unbounded ints.
    With absolute RoPE the rotary table length is a real ceiling.
    """
    if uses_relative_rope(pipeline):
        return None
    return rope_table_frames(pipeline)


# ── KV layout / capture ─────────────────────────────────────────────────────────

def kv_layout(pipeline) -> dict | None:
    caches = getattr(pipeline, "kv_cache1", None)
    if not caches:
        return None
    k = caches[0]["k"]
    return {
        "num_layers": len(caches),
        "cache_tokens": int(k.shape[1]),
        "num_heads": int(k.shape[2]),
        "head_dim": int(k.shape[3]),
        "dtype": str(k.dtype).replace("torch.", ""),
        "frame_seq_length": int(getattr(pipeline, "frame_seq_length", 0)),
        "kv_cache_extra_tokens": int(getattr(pipeline, "kv_cache_extra_tokens", 0) or 0),
    }


def _index_value(value) -> int:
    return int(value.item()) if torch.is_tensor(value) else int(value)


def capture_indices(pipeline) -> dict | None:
    """Small, pure-Python description of where the stream is (no tensors).

    Capture this *before* ``reset_stream`` so the KV buffers (which reset_stream
    reuses without clearing) can still be exported afterwards.
    """
    caches = getattr(pipeline, "kv_cache1", None)
    if not caches:
        return None
    layers = []
    for cache in caches:
        entry = {key: _index_value(cache[key]) for key in KV_INDEX_KEYS if key in cache}
        if "rel_rope_base_frame" in cache:
            entry["rel_rope_base_frame"] = _index_value(cache["rel_rope_base_frame"])
        layers.append(entry)
    return {
        "format": STATE_FORMAT,
        "version": STATE_VERSION,
        "current_start_frame": int(getattr(pipeline, "current_start_frame", 0)),
        "num_input_frames": int(getattr(pipeline, "num_input_frames", 0) or 0),
        "layout": kv_layout(pipeline),
        "layers": layers,
    }


def kv_bytes(indices: dict | None) -> int:
    """Approximate on-disk size of the exact KV export described by ``indices``."""
    if not indices or not indices.get("layout"):
        return 0
    layout = indices["layout"]
    per_token = int(layout["num_heads"]) * int(layout["head_dim"]) * 2  # bf16/fp16
    used = sum(int(layer.get("local_end_index", 0)) for layer in indices["layers"])
    return used * per_token * 2  # k and v


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.data_ptr() == b.data_ptr() and a.shape == b.shape


def iter_kv_layers(pipeline, indices: dict) -> Iterator[tuple[int, dict]]:
    """Yield ``(layer, {name: cpu_tensor})`` one layer at a time.

    Only the used prefix (``[:local_end_index]``) is copied, and only one layer
    is resident in host RAM at a time, so exporting ~3.5 GB of KV never needs
    3.5 GB of free RAM.
    """
    caches = pipeline.kv_cache1
    if len(caches) != len(indices["layers"]):
        raise StreamStateMismatch("KV layer count changed since the stream stopped")
    for i, cache in enumerate(caches):
        used = int(indices["layers"][i].get("local_end_index", 0))
        out = {}
        for name in KV_TENSOR_KEYS:
            tensor = cache.get(name)
            if not torch.is_tensor(tensor):
                continue
            if name != "k" and _shares_storage(tensor, cache["k"]):
                continue  # relative RoPE aliases k_raw to k; store it once
            out[name] = tensor[:, :used].detach().to("cpu", copy=True)
        yield i, out


def restore_kv_state(
    pipeline,
    indices: dict,
    load_layer: Callable[[int], dict],
    *,
    batch_size: int,
    dtype: torch.dtype,
    device,
) -> None:
    """Allocate caches for the current conditions and copy a saved window in.

    Call after the prompt and reference latents are installed (they decide the
    reference-token prefix size). Raises :class:`StreamStateMismatch` without
    touching the stream if the saved layout does not match.
    """
    if not indices or indices.get("format") != STATE_FORMAT:
        raise StreamStateMismatch("This save does not contain an exact AI memory snapshot")
    pipeline._ensure_stream_caches(batch_size, dtype, device)
    have, want = kv_layout(pipeline), indices.get("layout") or {}
    mismatched = [key for key in LAYOUT_KEYS if (have or {}).get(key) != want.get(key)]
    if mismatched:
        detail = ", ".join(f"{key}: saved {want.get(key)} vs now {(have or {}).get(key)}" for key in mismatched)
        raise StreamStateMismatch(f"AI memory layout changed ({detail})")
    caches = pipeline.kv_cache1
    for i, cache in enumerate(caches):
        meta = indices["layers"][i]
        used = int(meta.get("local_end_index", 0))
        if used > cache["k"].shape[1]:
            raise StreamStateMismatch("Saved KV window is larger than the current cache")
        tensors = load_layer(i)
        for name, tensor in tensors.items():
            if name not in KV_TENSOR_KEYS:
                continue
            if name not in cache or not torch.is_tensor(cache[name]):
                cache[name] = torch.empty_like(cache["k"])
            target = cache[name]
            if tuple(tensor.shape[2:]) != tuple(target.shape[2:]) or tensor.shape[1] != used:
                raise StreamStateMismatch(f"Saved tensor {name} in layer {i} has the wrong shape")
            target[:, :used].copy_(tensor.to(device=target.device, dtype=target.dtype))
        for key in KV_INDEX_KEYS:
            if key in meta:
                if key not in cache:
                    cache[key] = torch.tensor([0], dtype=torch.long, device=cache["k"].device)
                cache[key].fill_(int(meta[key]))
        if "rel_rope_base_frame" in meta:
            cache["rel_rope_base_frame"] = int(meta["rel_rope_base_frame"])
    crossattn = getattr(pipeline, "crossattn_cache", None) or []
    for cache in crossattn:
        cache["is_init"] = False
    pipeline.current_start_frame = int(indices["current_start_frame"])
    pipeline.num_input_frames = int(indices.get("num_input_frames", 0))


# ── Clean-context injection (resume + location recall) ─────────────────────────

def _chunk_sizes(total: int, chunk: int) -> list[int]:
    """Split ``total`` frames so every chunk but the first is a full block."""
    chunk = max(1, int(chunk))
    sizes = [total % chunk] if total % chunk else []
    return sizes + [chunk] * (total // chunk)


@torch.no_grad()
def inject_clean_context(
    pipeline,
    latents: torch.Tensor,
    *,
    key_snapshots: Iterable[dict] | None = None,
    height: int,
    width: int,
    device,
) -> int:
    """Write already-clean latent frames into the rolling KV window.

    This is the same clean-context pass Iris runs after every denoised block
    (timestep = ``context_noise``), applied to frames we already have: a saved
    latent window (snapshot resume) or a saved location's latents (recall). The
    frames take normal slots in the fixed sliding window and push the oldest
    frames out, so it costs no extra VRAM and no extra attention tokens.

    ``latents`` is ``[1, F, C, H, W]``. ``key_snapshots`` optionally gives the
    W/A/S/D/I/J/K/L state that was active for each frame. Returns ``F``.
    """
    if latents.ndim != 5 or latents.shape[0] != 1:
        raise ValueError("Expected clean latents shaped [1, F, C, H, W]")
    total = int(latents.shape[1])
    if total == 0:
        return 0
    keys = list(key_snapshots) if key_snapshots is not None else []
    dtype = getattr(pipeline, "torch_dtype", torch.bfloat16)
    if int(pipeline.current_start_frame) == 0:
        pipeline._ensure_stream_caches(1, dtype, device)
    context_noise = int(getattr(pipeline.args, "context_noise", 0) or 0)
    start = 0
    for size in _chunk_sizes(total, getattr(pipeline, "num_frame_per_block", 1)):
        piece = latents[:, start:start + size].to(device=device, dtype=dtype)
        frame_keys = keys[start + size - 1] if len(keys) >= start + size else {}
        pipeline.set_act(frame_keys or {}, height=height, width=width,
                         num_frames=size, device=device)
        timestep = torch.full([1, size], context_noise, device=device, dtype=torch.int64)
        pipeline.generator(
            noisy_image_or_video=piece,
            conditional_dict=pipeline.conditional_dict,
            timestep=timestep,
            kv_cache=pipeline.kv_cache1,
            crossattn_cache=pipeline.crossattn_cache,
            current_start=int(pipeline.current_start_frame) * int(pipeline.frame_seq_length),
        )
        pipeline.current_start_frame = int(pipeline.current_start_frame) + size
        start += size
    return total
