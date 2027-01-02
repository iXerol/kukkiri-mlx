"""Train a kiyo-ltx LoRA from a short config (example-config.yaml).

    python train.py my-lora.yaml

Turns the config into ltx-trainer's (make_config.py), fetches the base model if the config names none (base_model.py),
encodes the pairs that need it (encode.py), and runs Lightricks' ltx-trainer on them. The log has a loss line every 10
steps. Around the trainer, at run time:

- the base model's video half is loaded on its own, the part a kiyo-ltx LoRA trains;
- the prompt is always `restore`, and its embedding comes from prompt/restore.safetensors;
- before training (the LoRA it starts from) and at the steps the config asks for, the checkpoint is exported as a
  custom model and kukkiri restores the validation pairs (validate.py) and clips with it, while the training model
  waits in system memory.

Environment:
- KUKKIRI_PYTHON: the Python kukkiri is installed in, for validation pairs or clips.
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OWN_ALLOCATOR = "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import base_model
import encode
import make_config
from export_lora import export_folder
from pairs import file_hash, has_pair_files, read_pairs, shared

HERE = Path(__file__).resolve().parent
PROMPT = HERE / "prompt" / "restore.safetensors"
GIB = 2**30


def log(text: str) -> None:
    print(f"training: {text}", flush=True)


def load_video_only(checkpoint_path, device="cpu", dtype=torch.bfloat16):
    from ltx_core.loader.sd_ops import SDOps
    from ltx_core.loader.simple_builder import SimpleBuilder
    from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
    from ltx_core.model.transformer.model_configurator import LTXV_MODEL_COMFY_RENAMING_MAP, transformer_checkpoint_selection_ops
    from safetensors import safe_open

    prefix, connectors = "model.diffusion_model.", ("video_embeddings_connector.", "audio_embeddings_connector.")
    builder = SimpleBuilder(LTXVideoOnlyModelConfigurator, (Path(checkpoint_path),), (LTXV_MODEL_COMFY_RENAMING_MAP,))
    selection = transformer_checkpoint_selection_ops(builder.model_config())
    if selection is not None:
        builder = builder.with_sd_ops((*builder.sd_ops, selection))
    with torch.device("meta"):
        want = set(LTXVideoOnlyModelConfigurator.from_metadata({"config": builder.model_config()}).state_dict())
    with safe_open(str(checkpoint_path), "pt") as f:
        have = [k.removeprefix(prefix) for k in f.keys() if k.startswith(prefix)]
    drop = tuple(k for k in have if k not in want and not k.startswith(connectors))
    other = [k for k in drop if not any(part in k for part in ("audio", "a2v", "v2a", "av_ca"))]
    if other:
        raise ValueError(f"{checkpoint_path} is not the LTX-2.5 base model this was made for (layer {other[0]})")
    builder = builder.with_sd_ops((*builder.sd_ops, SDOps("video-only", excluded_prefixes=drop)))
    return builder.build(device=torch.device(device), dtype=dtype)


LOSSES: list[float] = []
LOG_EVERY = 10

INT8_FORMAT = "kukkiri-train video-only int8-quanto 1"


def is_int8_base(path: str | Path) -> bool:
    from safetensors import safe_open

    try:
        with safe_open(str(path), "pt") as f:
            return (f.metadata() or {}).get("format") == INT8_FORMAT
    except Exception:
        return False


def load_int8(checkpoint_path, device="cpu", dtype=torch.bfloat16):
    from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
    from optimum import quanto
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(checkpoint_path), "pt") as f:
        meta = f.metadata()
    with torch.device("meta"):
        model = LTXVideoOnlyModelConfigurator.from_metadata({"config": json.loads(meta["config"])}).to(dtype)
    state = load_file(str(checkpoint_path), device=str(device))
    quanto.requantize(model, state, json.loads(meta["quantization_map"]), device=torch.device(device))
    loaded = model.state_dict()
    if set(loaded) != set(state) or any(tuple(loaded[k].shape) != tuple(state[k].shape) for k in state):
        raise ValueError(f"{checkpoint_path} does not hold this model's layers: make it again with make_int8_base.py")
    if {name for name, _ in model.named_buffers()} - set(state):
        raise ValueError(f"{checkpoint_path} lacks some of the model's buffers: make it again with make_int8_base.py")
    return model


def wrap_trainer(base_model: str | Path | None = None) -> None:
    import ltx_trainer.training_strategies.flexible.strategy as strategy
    from safetensors.torch import load_file

    prompt, on_device = load_file(str(PROMPT)), {}

    def stored_prompt(self, conditions, models) -> None:
        mask = conditions["prompt_attention_mask"]
        if mask.device not in on_device:
            on_device[mask.device] = {k: v.to(mask.device) for k, v in prompt.items()}
        for key, value in on_device[mask.device].items():
            conditions[key] = value[None].expand(mask.shape[0], *value.shape)

    step = strategy.FlexibleStrategy.train_step

    def step_with_loss(self, batch, ctx):
        result = step(self, batch, ctx)
        loss = result.metrics.get("train/loss")
        LOSSES.append(float(getattr(loss, "value", loss)))
        return result

    strategy.FlexibleStrategy.train_step = step_with_loss
    strategy.load_transformer = load_video_only
    if base_model is not None and is_int8_base(base_model):
        strategy.load_transformer = load_int8
        strategy.quantize_model = lambda model, precision: model
    strategy.embedding_weight_paths = lambda *args, **kwargs: None
    strategy.load_embeddings_processor = lambda *args, **kwargs: torch.nn.Module()
    strategy.FlexibleStrategy._apply_context_connectors = stored_prompt


def lora_rank(path: str) -> int:
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        ranks = {f.get_slice(k).get_shape()[0] for k in f.keys() if k.endswith(".lora_A.weight")}
    if len(ranks) != 1:
        raise ValueError(f"{path} is not a LoRA of one rank")
    return ranks.pop()


def check(user: dict, trainer: dict) -> int | None:
    model, start = trainer["training_strategy"]["model"], trainer["checkpoints"].get("load_checkpoint")
    if start and not Path(start).exists():
        raise ValueError(f"load_checkpoint: {start} does not exist")
    resume = make_config.resume_step(user, trainer)
    fresh = (("start_lora", user["start_lora"]),) if resume is None else ()
    for key, path in (("base_model", model["model_path"]), ("vae", model["video_vae_path"]), *fresh):
        if path and not Path(path).is_file():
            raise ValueError(f"{key}: {path} does not exist" + (" (kukkiri download-weights fetches kiyo-ltx's files)" if key != "base_model" else ""))
    if not PROMPT.is_file():
        raise ValueError(f"{PROMPT} is missing")
    if is_int8_base(model["model_path"]) and trainer["training_strategy"].get("quantization") != "int8-quanto":
        raise ValueError("base_model is an 8-bit file: it trains with low_vram: true only")
    if resume is None and start and Path(start).is_file() and lora_rank(start) != trainer["training_strategy"]["lora"]["rank"]:
        raise ValueError(f"start_lora is of rank {lora_rank(start)}: set rank to that (a LoRA continues at its own rank)")
    return resume


class ResumeFailed(RuntimeError):
    pass


def continue_exactly(trainer, step: int) -> None:
    restore = trainer._restore_for_resume

    def restored():
        got = restore()
        if tuple(got) != (step, True):
            raise ResumeFailed(f"the trainer could not continue from step {step} (see its warning above): stopped before training")
        return got

    trainer._restore_for_resume = restored


def check_kukkiri() -> None:
    python = os.environ.get("KUKKIRI_PYTHON")
    if not python:
        raise ValueError("validation needs KUKKIRI_PYTHON: set it to the Python kukkiri is installed in (README: What it needs)")
    try:
        done = subprocess.run([python, "-c", "import kukkiri.ltx, kukkiri.cli"], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"KUKKIRI_PYTHON ({python}) cannot be run: {e}") from None
    if done.returncode:
        raise ValueError(f"KUKKIRI_PYTHON ({python}) cannot import kukkiri: {(done.stderr.strip().splitlines() or ['?'])[-1]}")


def check_validation(user: dict) -> None:
    val = user["validation"]
    for clip in val["clips"]:
        if not Path(clip).is_file():
            raise ValueError(f"validation clip {clip} does not exist")
    if val["pairs"] or val["clips"]:
        check_kukkiri()
    if not val["pairs"]:
        log("no validation pairs given (validation: pairs): checkpoints will not be scored")
        return
    pairs = read_pairs(val["pairs"])
    if not pairs:
        raise ValueError(f"no pairs in the validation folder {val['pairs']}")
    for pair in pairs:
        for clip in pair:
            encode.load_clip(clip)
    training = training_pairs(user["dataset"])
    if not training:
        log("the dataset holds latents only, so it cannot be checked for validation pairs that are also trained on")
        return
    both = shared(training, pairs)
    if both:
        log(f"WARNING: {len(both)} validation files are also in the training data (same content), so their scores "
            f"may be inflated: {', '.join(p.name for p in both[:5])}{' ...' if len(both) > 5 else ''}")
    else:
        log(f"{len(pairs)} validation pairs, none of them in the training data")


@contextlib.contextmanager
def gpu_freed(trainer):
    model = trainer._models.models["transformer"]
    device = next(p.device for p in model.parameters() if p.requires_grad)
    with trainer._offloaded_optimizer_state():
        model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            yield
        finally:
            model.to(device)


def training_pairs(dataset: str) -> list:
    return read_pairs(dataset) if has_pair_files(dataset) else []


def prepare_dataset(user: dict) -> None:
    dataset = user["dataset"]
    if training_pairs(dataset):
        log(f"{encode.encode(dataset, user['vae'], log=log)} training pairs in {dataset}")
    elif (Path(dataset) / encode.PRECOMPUTED / encode.SOURCES).is_file():
        raise ValueError(f"dataset: {dataset} has no pairs any more, only the latents made from its earlier ones: put "
                         f"pairs there, or delete its {encode.PRECOMPUTED} folder")
    elif not encode.is_encoded(dataset):
        raise ValueError(f"dataset: no pairs and no latents in {dataset}")
    else:
        log(f"dataset: the latents of {dataset}, as they are")


class Validation:

    def __init__(self, user: dict, alpha: float | None = None) -> None:
        self.user, self.out, self.seconds, self.alpha = user, Path(user["output"]), 0.0, alpha
        self.final: Path | None = None
        self.name = self.out.name
        self.python = os.environ.get("KUKKIRI_PYTHON", "")

    def due(self, step: int, total: int) -> tuple[bool, bool]:
        val = self.user["validation"]
        return (bool(val["pairs"]) and (step % val["pairs_every"] == 0 or step == total),
                bool(val["clips"]) and (step % val["clips_every"] == 0 or step == total))

    def _run(self, cmd: list[str], what: str, output: Path | None = None) -> bool:
        with open(output, "w") if output else contextlib.nullcontext() as f:
            env = {k: v for k, v in os.environ.items() if not (OWN_ALLOCATOR and k == "PYTORCH_CUDA_ALLOC_CONF")}
            code = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT if f else None, env=env).returncode
        if code:
            log(f"WARNING: {what} failed (exit code {code}{f', see {output}' if output else ''}); training goes on")
        return not code

    def baseline(self) -> None:
        val, start = self.user["validation"], self.user["start_lora"]
        if not val["pairs"]:
            return
        if not start:
            log("training from scratch: no score before the first checkpoint")
            return
        folder = self.out / "loras" / f"start-{file_hash(Path(start))[:8]}"
        folder.mkdir(parents=True, exist_ok=True)
        if not any(folder.glob("*.safetensors")):
            try:
                (folder / Path(start).name).symlink_to(Path(start).resolve())
            except OSError:
                shutil.copyfile(start, folder / Path(start).name)
        t0 = time.time()
        self._run([self.python, str(HERE.parent / "validate.py"), "--model-type", HERE.name, str(folder), val["pairs"], str(self.out / "validation" / "step_0"),
                   "--step", "0", "--history", str(self.out / "validation" / "scores.csv")], "scoring the start LoRA")
        self.seconds += time.time() - t0

    def __call__(self, trainer, step: int, total: int) -> None:
        pairs, clips = self.due(step, total)
        if step == total and trainer._last_checkpoint_step != step:
            trainer._save_checkpoint()
        if not (pairs or clips or step == total):
            return
        t0 = time.time()
        try:
            lora = export_folder(trainer._checkpoints.step_dir(step), name=f"{self.name}-step_{step}", alpha=self.alpha)
        except Exception as e:
            log(f"WARNING: step {step}: the checkpoint could not be exported ({e}); it is not validated, training goes on")
            self.seconds += time.time() - t0
            return
        log(f"step {step}: exported {lora}")
        if step == total:
            self.final = lora
        if pairs or clips:
            val, folder = self.user["validation"], self.out / "validation" / f"step_{step}"
            with gpu_freed(trainer):
                if pairs:
                    self._run([self.python, str(HERE.parent / "validate.py"), "--model-type", HERE.name, str(lora.parent), val["pairs"], str(folder),
                               "--step", str(step), "--history", str(self.out / "validation" / "scores.csv")], "scoring the validation pairs")
                for i, clip in enumerate(val["clips"] if clips else []):
                    dst = folder / "clips" / f"{i:03d}_{Path(clip).stem}.mp4"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.unlink(missing_ok=True)
                    if self._run([self.python, "-m", "kukkiri", "restore", clip, "-o", str(dst), "--model", str(lora.parent),
                                  "--skip-check"], f"restoring {Path(clip).name}", dst.with_suffix(".log")) and dst.is_file():
                        log(f"step {step}: restored {dst}")
        self.seconds += time.time() - t0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 1
    try:
        user = make_config.load_user(argv[0])
        kept = make_config.kept(user)
        config = kept or make_config.trainer_config(user)
        check_validation(user)
        if Path(config["training_strategy"]["model"]["model_path"]) == base_model.cache_path():
            base_model.fetch(log)
        resume = check(user, config)
        path, new = make_config.write(user)
        log(f"trainer config: {path}" + ("" if new else " (it was there already and is used as it is)"))
        prepare_dataset(user)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    from ltx_trainer.config import LtxTrainerConfig
    from ltx_trainer.trainer import LtxvTrainer

    wrap_trainer(config["training_strategy"]["model"]["model_path"])
    trainer, validation, times, seen = LtxvTrainer(LtxTrainerConfig.from_dict(config)), Validation(user, config["training_strategy"]["lora"].get("alpha")), [], [0]
    if resume is None:
        validation.baseline()
    else:
        continue_exactly(trainer, resume)
        log(f"continuing the run from step {resume}")
    steps = config["optimization"]["steps"]

    def after_step(step: int, total: int, _sample) -> None:
        times.append((time.time(), validation.seconds))
        if step % LOG_EVERY == 0 or step == total:
            recent, n = LOSSES[seen[0]:], min(LOG_EVERY, len(times) - 1)
            pace = (times[-1][0] - times[-1 - n][0] - (times[-1][1] - times[-1 - n][1])) / n if n else 0.0
            log(f"step {step} of {total}: loss {sum(recent) / max(1, len(recent)):.4f} (mean since the last line), {pace:.2f} s per step")
            seen[0] = len(LOSSES)
        validation(trainer, step, total)

    t0 = time.time()
    try:
        trainer.train(disable_progress_bars=not sys.stdout.isatty(), step_callback=after_step)
    except ResumeFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    stats = {"steps": len(times), "seconds": round(time.time() - t0, 1), "validation_seconds": round(validation.seconds, 1),
             "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / GIB, 2),
             "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / GIB, 2)}
    if len(times) > 1:
        (first, before), (last, until) = times[0], times[-1]
        stats["seconds_per_step"] = round((last - first - (until - before)) / (len(times) - 1), 3)
    (Path(user["output"]) / "run_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(f"done: {json.dumps(stats)}")
    if validation.final is None:
        log(f"WARNING: the last checkpoint was not exported: python export_lora.py {trainer._checkpoints.step_dir(steps)}")
        return 1
    log(f"your LoRA: {validation.final.parent}\nrestore with it: kukkiri restore input.mp4 --model {validation.final.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
