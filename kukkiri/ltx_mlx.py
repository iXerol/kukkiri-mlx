"""Experimental Apple Silicon kiyo-ltx inference using LTX-2.5 MLX."""

from pathlib import Path

import numpy as np


def _pixels(crops: np.ndarray) -> np.ndarray:
    if crops.ndim != 4 or crops.shape[-1] != 3 or crops.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR frames in THWC layout")
    n, h, w, _ = crops.shape
    if not n or not h or not w or h % 32 or w % 32:
        raise ValueError("Expected frames with positive dimensions divisible by 32")
    # LTX compresses every eight frames after the first.
    extra = (1 - n) % 8
    if extra:
        crops = np.concatenate((crops, np.repeat(crops[-1:], extra, axis=0)))
    rgb = crops[..., ::-1].transpose(3, 0, 1, 2)[None]
    return np.ascontiguousarray(rgb, dtype=np.float32) / 127.5 - 1.0


def _frames(pixels: np.ndarray, count: int) -> np.ndarray:
    if pixels.ndim != 5 or pixels.shape[:2] != (1, 3) or not 0 < count <= pixels.shape[2]:
        raise ValueError("Invalid decoded video shape")
    bgr = pixels[0, ::-1, :count].transpose(1, 2, 3, 0)
    if not np.isfinite(bgr).all():
        raise ValueError("Non-finite MLX decoder output")
    return np.ascontiguousarray(np.clip(np.rint((bgr + 1) * 127.5), 0, 255), dtype=np.uint8)


class MlxVideoCodec:
    """Load the split convolutional VAE from mlx-community/ltx-2.5-mlx."""

    def __init__(self, model_dir: Path):
        from ltx_core_mlx.model.video_vae.video_vae import VideoDecoder, VideoEncoder
        from ltx_core_mlx.utils.weights import load_split_safetensors

        self.encoder = VideoEncoder()
        self.decoder = VideoDecoder()
        for name, module in (("vae_encoder", self.encoder), ("vae_decoder", self.decoder)):
            weights = load_split_safetensors(model_dir / f"{name}.safetensors", prefix=f"{name}.")
            # MLX exposes the encoder's normalization statistics as public attributes.
            if module is self.encoder:
                weights = {k.replace("._mean_of_means", ".mean_of_means").replace(
                    "._std_of_means", ".std_of_means"): v for k, v in weights.items()}
            module.load_weights(list(weights.items()), strict=True)

    @staticmethod
    def _tiles():
        from ltx_core_mlx.model.video_vae.tiling import SpatialTilingConfig, TemporalTilingConfig, TilingConfig

        import mlx.core as mx

        side = 192 if mx.get_memory_limit() < (8 << 30) else 256
        return TilingConfig(SpatialTilingConfig(side, 64), TemporalTilingConfig(24, 8))

    def encode(self, crops: np.ndarray):
        import mlx.core as mx

        pixels = mx.array(_pixels(crops), dtype=mx.bfloat16)
        if len(crops) <= 17 and max(crops.shape[1:3]) <= 192:
            return self.encoder.encode(pixels)
        from ltx_core_mlx.model.video_vae.tiling import prepare_tiles_for_encoding

        # Materialize each accumulation. Keeping all tile graphs lazy can
        # retain a whole clip's intermediate feature maps at once.
        _, _, t, h, w = pixels.shape
        result = mx.zeros((1, 128, 1 + (t - 1) // 8, h // 32, w // 32))
        weights = mx.zeros_like(result)
        for tile in prepare_tiles_for_encoding(pixels.shape, self._tiles()):
            encoded = self.encoder.encode(pixels[tile.in_coords])
            dst = tile.out_coords
            result[dst] = result[dst] + encoded * tile.blend_mask
            weights[dst] = weights[dst] + tile.blend_mask
            mx.eval(result, weights)
        return (result / mx.maximum(weights, 1e-8)).astype(mx.bfloat16)

    def decode(self, latent, count: int) -> np.ndarray:
        import mlx.core as mx

        if count <= 17 and max(latent.shape[-2:]) <= 6:
            return _frames(np.asarray(self.decoder.decode(latent).astype(mx.float32)), count)
        chunks = self.decoder.tiled_decode(latent, self._tiles())
        out = np.empty((count, latent.shape[-2] * 32, latent.shape[-1] * 32, 3), np.uint8)
        offset = 0
        for chunk in chunks:
            n = min(count - offset, chunk.shape[2])
            if n:
                out[offset:offset + n] = _frames(np.asarray(chunk.astype(mx.float32)), n)
                offset += n
        if offset != count:
            raise ValueError("Incomplete MLX VAE decode")
        return out

    @staticmethod
    def reference(latent):
        """Match the 30 fps conditioning time base in kukkiri.ltx."""
        from ltx_core_mlx.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core_mlx.utils.positions import compute_video_positions

        batch, channels, frames, height, width = latent.shape
        tokens = latent.transpose(0, 2, 3, 4, 1).reshape(batch, -1, channels)
        positions = compute_video_positions(frames, height, width, frame_rate=30.0)
        return VideoConditionByReferenceLatent(tokens, reference_positions=positions)


def problem():
    try:
        import mlx.core as mx
        from ltx_core_mlx.model.transformer.model import LTXModel, X0Model
        from ltx_core_mlx.model.video_vae.video_vae import VideoEncoder
        if not mx.metal.is_available():
            return "Metal is unavailable"
    except (ImportError, OSError, RuntimeError) as exc:
        return f"MLX setup incomplete ({exc}). See docs/kiyo-ltx.md"
    return None


def codec_dir(weights_dir):
    import os

    if path := os.getenv("KUKKIRI_MLX_DIR"):
        folder = Path(path)
        for name in ("vae_encoder.safetensors", "vae_decoder.safetensors"):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        return folder

    from kukkiri.constants import hf_hub
    from kukkiri.weights import _fetch

    folder = Path(weights_dir) / "mlx"
    if Path(weights_dir).name == "ltx-v1.1" and not folder.exists():
        previous = folder.parent.parent / "ltx-v1" / "mlx"
        if all((previous / name).is_file() for name in ("vae_encoder.safetensors", "vae_decoder.safetensors")):
            return previous
    folder.mkdir(parents=True, exist_ok=True)
    revision = "891eef810a598b93817afd2b592501a911290e21"
    base = f"{hf_hub()}/mlx-community/ltx-2.5-mlx/resolve/{revision}"
    files = {
        "vae_encoder.safetensors": (637885335, "101970a6cdc83345fa591027d0e5106ae53a1b291220f76640b58c2177e407a5"),
        "vae_decoder.safetensors": (814349515, "edcc3294126fc3ec9f11e83088cc39026b8efdce0fd17987f2c90661da2e0ddb"),
    }
    for name, (size, digest) in files.items():
        dest = folder / name
        if dest.is_file():
            continue
        part = folder / (name + ".part")
        h, got = _fetch(f"{base}/{name}", part, size, print)
        if got != size or h.hexdigest() != digest:
            part.unlink(missing_ok=True)
            raise ValueError(f"Invalid MLX download: {name}")
        part.replace(dest)
    return folder


def _key(name):
    return (name.removeprefix("model.diffusion_model.")
            .replace(".ff.net.0.proj.", ".ff.proj_in.").replace(".ff.net.2.", ".ff.proj_out.")
            .replace(".to_out.0.", ".to_out.").replace(".timestep_embedder.linear_", ".timestep_embedder.linear"))


def _video_key(name):
    # The upstream audio-free forward skips audio and AV cross-attention.
    return not any(s in name for s in ("audio_", "av_ca_", "scale_shift_table_a2v_", "scale_shift_table_v2a_"))


def _load_model(path, adapter=None, extra=0.0):
    import json
    import logging

    import mlx.core as mx
    import mlx.nn as nn
    import torch
    from mlx.utils import tree_flatten
    from safetensors import safe_open
    from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig, X0Model

    # The memory map stays open for streamed blocks. Read BF16 as raw bits
    # because NumPy has no native bfloat16 dtype.
    source = safe_open(path, framework="pt", device="cpu")
    config = LTXModelConfig.from_checkpoint_config(json.loads(source.metadata()["config"]))
    model = LTXModel(config)
    keys = {_key(k): k for k in source.keys()}
    expected = {k: v.shape for k, v in tree_flatten(model.parameters()) if _video_key(k)}
    for key, shape in expected.items():
        if key not in keys or tuple(source.get_slice(keys[key]).get_shape()) != shape:
            raise ValueError(f"Invalid kiyo-ltx checkpoint: expected {key} with shape {shape}")
    groups = [[] for _ in range(config.num_layers)]
    shared = []
    for key in keys:
        if key not in expected and not (key.endswith(".weight_scale") and key[:-6] in expected):
            raise ValueError(f"Unexpected kiyo-ltx tensor: {key}")
        if key.startswith("transformer_blocks."):
            groups[int(key.split(".")[1])].append(key)
        else:
            shared.append(key)

    def read_tensor(file, key):
        t = file.get_tensor(key)
        if t.dtype == torch.bfloat16:
            return mx.array(t.view(torch.uint16).numpy()).view(mx.bfloat16)
        return mx.array(t.numpy())

    class AdaptedLinear(nn.QuantizedLinear):
        def __call__(self, x):
            base = super().__call__(x)
            update = (x @ self.lora_a.T) @ self.lora_b.T
            return (base + update * extra).astype(base.dtype)

    pairs = {}
    if extra:
        if adapter is None:
            raise ValueError("Missing kiyo-ltx LoRA path")
        lora = safe_open(adapter, framework="pt", device="cpu")
        for key in lora.keys():
            if not key.endswith(".lora_A.weight"):
                continue
            name = _key(key.removeprefix("diffusion_model.")).removesuffix(".lora_A.weight")
            if not name.startswith("transformer_blocks.") or name + ".weight_scale" not in keys:
                raise ValueError(f"Unsupported kiyo-ltx LoRA projection: {name}")
            b_key = key.removesuffix(".lora_A.weight") + ".lora_B.weight"
            rows, cols = expected[name + ".weight"]
            rank, inputs = lora.get_slice(key).get_shape()
            if inputs != cols or tuple(lora.get_slice(b_key).get_shape()) != (rows, rank):
                raise ValueError(f"Incompatible kiyo-ltx LoRA shape: {name}")
            pairs[name] = (key, b_key)
        if not pairs:
            raise ValueError("No kiyo-ltx LoRA projections found")

    model.load_weights([(k, read_tensor(source, keys[k])) for k in shared], strict=False)
    model.eval()
    # Reserve room for the split VAE, shared layers, activations and one
    # transient block. Kiyo's INT8 blocks occupy about 256 MiB each.
    block_bytes = 288 << 20
    if pairs:
        block_bytes += Path(adapter).stat().st_size // config.num_layers
    keep = min(config.num_layers, max(0, (mx.get_memory_limit() - (7 << 30)) // block_bytes))
    logging.getLogger(__name__).info("MLX: keeping %d/%d Transformer blocks resident", keep, config.num_layers)

    def bind(block, index):
        state = {k.split(".", 2)[2]: read_tensor(source, keys[k]) for k in groups[index]}
        modules = dict(block.named_modules())
        for name, layer in modules.items():
            scale = state.pop(name + ".weight_scale", None)
            if scale is None:
                continue
            w = state.pop(name + ".weight")
            if w.dtype != mx.int8 or scale.shape != (w.shape[0],):
                raise ValueError(f"Invalid INT8 projection: {name}")
            packed = (w.view(mx.uint8) ^ mx.array(128, dtype=mx.uint8)).view(mx.uint32)
            scales = mx.repeat(scale[:, None], w.shape[1] // 64, axis=1).astype(mx.bfloat16)
            offsets = -128 * scales
            mx.eval(packed, scales, offsets)
            pair = pairs.get(f"transformer_blocks.{index}.{name}")
            linear = AdaptedLinear if pair else nn.QuantizedLinear
            quant = linear(w.shape[1], w.shape[0], "bias" in layer, group_size=64, bits=8)
            if pair:
                quant.lora_a = read_tensor(lora, pair[0]).astype(mx.bfloat16)
                quant.lora_b = read_tensor(lora, pair[1]).astype(mx.bfloat16)
            quant.weight, quant.scales, quant.biases = packed, scales, offsets
            if "bias" in layer:
                quant.bias = state.pop(name + ".bias")
            parent, attr = name.rsplit(".", 1)
            setattr(modules[parent], attr, quant)
        if any(v.dtype == mx.int8 for v in state.values()):
            raise ValueError("Missing kiyo-ltx INT8 weight scale")
        block.load_weights(list(state.items()), strict=False)
        return block

    blocks = model.transformer_blocks
    for i in range(keep):
        bind(blocks[i], i)
    if keep == config.num_layers:
        return X0Model(model), None

    # The upstream block provider materializes the output after each block,
    # so the next iteration can safely replace the same slot's parameters.
    def provide(index):
        return blocks[index] if index < keep else bind(blocks[keep], index)

    return X0Model(model), provide


class MlxRestorer:
    canvas = 512

    def __init__(self, weights_dir, *, version=None, strength=1.0, adapter=None):
        import mlx.core as mx
        from kukkiri.weights import adapter_extra, lora_path, ltx_paths

        transformer, _, prompt = ltx_paths(Path(weights_dir), version)
        extra = adapter_extra(version, strength)
        if extra and adapter is None:
            adapter = lora_path(weights_dir, version)
        self.codec = MlxVideoCodec(codec_dir(weights_dir))
        self.context = mx.load(str(prompt))["video_encoding"].astype(mx.bfloat16)
        self.model, self.block_provider = _load_model(transformer, adapter, extra)

    def warm(self, n_frames):
        # MLX compiles on demand. Avoid a separate full-length dummy clip.
        import mlx.core as mx
        mx.eval(self.context)

    def restore_clip(self, tr, sp, cc, lead=None):
        return self.restore_canvas(cc.crops, lead)

    def restore_canvas(self, crops, lead=None):
        from kukkiri import device, limits

        token = limits.begin()
        try:
            with device.gpu_lock():
                return self._restore_canvas(crops, lead)
        finally:
            limits.end(token)

    def _restore_canvas(self, crops, lead):
        import time

        import mlx.core as mx
        from ltx_core_mlx.components.diffusion_steps import EulerDiffusionStep
        from ltx_core_mlx.conditioning.mask_utils import first_latent_frame_keyframes_mask
        from ltx_core_mlx.conditioning.types.latent_cond import (
            VideoConditionByLatentIndex, apply_denoise_mask, create_initial_state, noise_latent_state,
        )
        from kukkiri import health
        from kukkiri.ltx import LEAD_STRENGTH, SEED, SIGMAS

        start = time.monotonic()
        ref = self.codec.encode(np.asarray(crops))
        mx.eval(ref)
        dims = ref.shape[2:]
        cond = self.codec.reference(ref)
        tokens = cond.reference_latent
        state = create_initial_state(tokens.shape, SEED, positions=cond.reference_positions)
        if lead is not None:
            prefix = self.codec.encode(np.asarray(lead))
            clean = self.codec.reference(prefix).reference_latent
            state = VideoConditionByLatentIndex(list(range(prefix.shape[2])), clean, LEAD_STRENGTH).apply(state, dims)
        state = noise_latent_state(cond.apply(state, dims), SIGMAS[0], SEED)
        x = state.latent.astype(mx.bfloat16)
        keyframes = first_latent_frame_keyframes_mask(x.shape[1], dims[1] * dims[2], batch=1)
        sigmas = mx.array(SIGMAS)
        step = EulerDiffusionStep()
        for i, sigma in enumerate(SIGMAS[:-1]):
            pred, _ = self.model(x, None, mx.array([sigma]), video_text_embeds=self.context, keyframes_mask=keyframes,
                                 block_provider=self.block_provider, video_positions=state.positions,
                                 video_timesteps=state.denoise_mask[..., 0] * sigma)
            clean = apply_denoise_mask(pred, state.clean_latent, state.denoise_mask)
            x = step.step(x, clean, sigmas, i)
            mx.eval(x)
        latent = x[:, :tokens.shape[1]].reshape(1, *dims, tokens.shape[-1]).transpose(0, 4, 1, 2, 3)
        if not mx.isfinite(latent).all().item():
            raise ValueError("Non-finite MLX Transformer output")
        result = self.codec.decode(latent, len(crops))
        health.ltx_seconds.append(time.monotonic() - start)
        return result
