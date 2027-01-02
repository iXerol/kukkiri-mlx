import os
from pathlib import Path
import unittest

import numpy as np

from kukkiri.ltx_mlx import MlxVideoCodec, _frames, _pixels


class MlxCodecTests(unittest.TestCase):
    def test_layout_and_padding(self):
        for n, padded in ((1, 1), (8, 9), (9, 9), (10, 17)):
            x = np.random.default_rng(0).integers(256, size=(n, 32, 64, 3), dtype=np.uint8)
            x[0, 0, 0] = [255, 0, 0]
            y = _pixels(x)
            self.assertEqual(y.shape, (1, 3, padded, 32, 64))
            np.testing.assert_array_equal(y[0, :, 0, 0, 0], [-1, -1, 1])
            np.testing.assert_array_equal(y[:, :, -1], y[:, :, n - 1])
            np.testing.assert_array_equal(_frames(y, n), x)

    def test_invalid_input(self):
        for shape in ((0, 32, 32, 3), (1, 32, 33, 3), (1, 32, 32, 4)):
            with self.assertRaises(ValueError):
                _pixels(np.zeros(shape, dtype=np.uint8))
        with self.assertRaises(ValueError):
            _frames(np.full((1, 3, 1, 32, 32), np.nan), 1)

    @unittest.skipUnless(os.getenv("KUKKIRI_MLX_DIR"), "requires split MLX VAE weights and Metal")
    def test_video_codec(self):
        codec = MlxVideoCodec(Path(os.environ["KUKKIRI_MLX_DIR"]))
        t, y, x = np.indices((8, 128, 128))
        clip = np.stack([(x + t) * 1.5, y * 2, 255 - x * 2], axis=-1).astype(np.uint8)
        latent = codec.encode(clip)
        ref = codec.reference(latent)
        self.assertEqual(ref.reference_latent.shape, (1, 32, 128))
        decoded = codec.decode(latent, len(clip))
        self.assertEqual(decoded.shape, clip.shape)
        self.assertLess(np.mean(np.abs(decoded.astype(float) - clip)), 32)


class MlxRoutingTests(unittest.TestCase):
    def test_unsupported_options_before_download(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch

        from kukkiri import cli

        # An earlier in-process restore can leave the CLI's hard-exit flag set.
        with patch.object(cli, "_RAN", [False]), patch.object(cli, "pick", return_value=cli.Device.MPS), \
                patch("kukkiri.ltx_mlx.problem", return_value=None), \
                patch("kukkiri.health.start_log_file"), patch("kukkiri.weights.download") as download:
            output = StringIO()
            with redirect_stderr(output), self.assertRaises(SystemExit) as error:
                cli.main(["restore", "clip.mp4", "--model", "kiyo-ltx-v1.2", "--vr", "sbs", "--full-frame"])
            self.assertEqual(error.exception.code, 1)
            self.assertIn("full-frame", output.getvalue())
            download.assert_not_called()

    def test_apple_loaders(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self._check_loaders(Path(tmp))

    def _check_loaders(self, folder):
        from unittest.mock import patch
        from kukkiri import remaster

        (folder / "detector.pth").touch()
        cfg = remaster.RemasterConfig(ltx=True, version="ltx-v1.2", ltx_strength=0.9)
        with patch.object(remaster.device, "pick", return_value=remaster.Device.MPS), \
                patch("kukkiri.ltx_mlx.MlxRestorer") as model, \
                patch("kukkiri.detector.CensorDetector"), patch("kukkiri.restorer.VideoRestorer"), \
                patch("kukkiri.weights.detector_checkpoint"), patch("kukkiri.weights.restorer_weights"), \
                patch.object(remaster, "_ltx_staged", side_effect=AssertionError):
            self.assertIs(remaster._load_full_frame(folder, cfg, {"width": 640, "height": 480}), model.return_value)
            _, restorer = remaster._build_models(folder, cfg, 0.2, 1)
            self.assertIs(restorer.ltx, model.return_value)
            self.assertEqual(restorer.ltx_min_size, cfg.ltx_min_size)
            self.assertEqual(model.call_count, 2)
            for call in model.call_args_list:
                self.assertEqual(call.kwargs["version"], "ltx-v1.2")
                self.assertEqual(call.kwargs["strength"], 0.9)
                self.assertIn("adapter", call.kwargs)


@unittest.skipUnless(os.getenv("KUKKIRI_MLX_DIR"), "requires split MLX VAE weights and Metal")
class MlxInferenceTests(unittest.TestCase):
    def test_quantized_video_only_forward_with_lead(self):
        import json
        import tempfile

        import mlx.core as mx
        from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
        from mlx.utils import tree_flatten

        from kukkiri.ltx_mlx import MlxRestorer, _video_key

        config = dict(num_layers=2, cross_attention_dim=128, num_attention_heads=1, attention_head_dim=128,
                      audio_num_attention_heads=1, audio_cross_attention_dim=64, audio_attention_head_dim=64,
                      ff_bias=False, use_keyframes_abs_pos_embedding=True)
        model = LTXModel(LTXModelConfig.from_checkpoint_config(config))
        weights = {}
        for name, value in tree_flatten(model.parameters()):
            if not _video_key(name):
                continue
            key = "model.diffusion_model." + name.replace(".to_out.", ".to_out.0.")
            if name.startswith("transformer_blocks.") and value.ndim == 2 and name.endswith(".weight"):
                weights[key] = (value * 100).astype(mx.int8)
                weights[key + "_scale"] = mx.full((value.shape[0],), 0.01)
            else:
                weights[key] = value.astype(mx.bfloat16)
        with tempfile.TemporaryDirectory() as folder:
            mx.save_safetensors(str(Path(folder) / "ltx-transformer.safetensors"), weights,
                                metadata={"config": json.dumps(config)})
            mx.save_safetensors(str(Path(folder) / "ltx-prompt.safetensors"), {"video_encoding": mx.ones((1, 8, 128))})
            restorer = MlxRestorer(folder)
            frames = np.zeros((9, 128, 128, 3), dtype=np.uint8)
            out = restorer.restore_canvas(frames, frames[:1])
            self.assertEqual(out.shape, frames.shape)
            self.assertEqual(out.dtype, np.uint8)
            # The same prompt projections must work with different clips and lead masks.
            other = frames[:1] + 48
            second = restorer.restore_canvas(other)
            old = mx.set_memory_limit(6 << 30)
            try:
                streamed = MlxRestorer(folder)
                self.assertIsNotNone(streamed.block_provider)
                np.testing.assert_array_equal(streamed.restore_canvas(frames, frames[:1]), out)
                np.testing.assert_array_equal(streamed.restore_canvas(other), second)

                from kukkiri.weights import lora_path, ltx_paths

                version = "ltx-v1.2"
                dest = Path(folder) / version
                dest.mkdir()
                transformer, _, prompt = ltx_paths(dest, version)
                for path in (transformer, prompt):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    (Path(folder) / path.name).rename(path)
                prefix = "diffusion_model.transformer_blocks.0.attn1.to_q.lora_"
                mx.save_safetensors(str(lora_path(dest, version)), {
                    prefix + "A.weight": mx.ones((1, 128)) / 128,
                    prefix + "B.weight": mx.ones((128, 1)),
                })
                x = mx.ones((1, 128), dtype=mx.bfloat16)

                def project(strength):
                    r = MlxRestorer(dest, version=version, strength=strength)
                    block = r.block_provider(0) if r.block_provider else r.model.model.transformer_blocks[0]
                    return block.attn1.to_q(x).astype(mx.float32)

                base = project(0)
                np.testing.assert_allclose(np.array(project(0.5) - base), 0.5, atol=0.02)
                mx.set_memory_limit(8 << 30)
                np.testing.assert_allclose(np.array(project(1) - base), 1, atol=0.02)
            finally:
                mx.set_memory_limit(old)


def test_fixed_prompt_cache_is_bounded_and_step_specific():
    from kukkiri.ltx_mlx import _PromptProjection, _PromptSchedule

    class Layer:
        weight = np.zeros(8, dtype=np.int8)

        def __call__(self, x):
            return x * 2

    schedule = _PromptSchedule((1.0, 0.725))
    schedule.remaining = 8
    cached, uncached = (_PromptProjection(Layer(), schedule) for _ in range(2))
    for sigma in schedule.sigmas:
        schedule.sigma = sigma
        x = np.full(2, sigma, dtype=np.float32)
        np.testing.assert_array_equal(cached(x), uncached(x))
    assert schedule.remaining == 0
    assert cached.layer is None and not uncached.outputs
    for sigma in schedule.sigmas:
        schedule.sigma = sigma
        x = np.full(2, sigma, dtype=np.float32)
        np.testing.assert_array_equal(cached(x), uncached(x))
