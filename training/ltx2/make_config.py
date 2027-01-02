"""Your short config -> the full config ltx-trainer runs.

    python make_config.py my-lora.yaml          writes <output>/trainer_config.yaml

train.py writes it the same way when <output>/trainer_config.yaml is missing and uses an existing one as it is, so
you can make it with this script, edit any trainer setting in it and then train.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import yaml

FRAMES, CANVAS = 49, 512
TARGETS = ("attn1.to_k", "attn1.to_q", "attn1.to_v", "attn1.to_out.0", "attn2.to_k", "attn2.to_q", "attn2.to_v",
           "attn2.to_out.0", "ff.net.0.proj", "ff.net.2")
DEFAULTS = {"start_lora": None, "rank": 128, "steps": 1500, "low_vram": True}
VALIDATION = {"pairs": None, "pairs_every": 250, "clips": [], "clips_every": 1000}
REQUIRED = ("dataset", "output")
MODEL_FILES = ("base_model", "vae")
CONFIG_NAME = "trainer_config.yaml"
PRECOMPUTED = ".precomputed"
PARTS = ("latents", "reference_latents", "conditions")


def latents_root(dataset: str | Path) -> Path:
    d = Path(dataset)
    return d if all((d / part).is_dir() for part in PARTS) else d / PRECOMPUTED


def load_user(path: str | Path) -> dict:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"{path} is not valid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: not a list of settings")
    names = [k for k in (*raw, *(raw.get("validation") if isinstance(raw.get("validation"), dict) else ())) if not isinstance(k, str)]
    if names:
        raise ValueError(f"{path}: {names[0]!r} is not the name of a setting")
    unknown = set(raw) - set(DEFAULTS) - set(REQUIRED) - set(MODEL_FILES) - {"validation"}
    if unknown:
        raise ValueError(f"{path}: unknown setting {', '.join(sorted(unknown))}")
    missing = [k for k in REQUIRED if not raw.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    val = raw.get("validation") or {}
    if not isinstance(val, dict):
        raise ValueError(f"{path}: validation must be a list of settings (pairs, pairs_every, clips, clips_every)")
    if set(val) - set(VALIDATION):
        raise ValueError(f"{path}: unknown validation setting {', '.join(sorted(set(val) - set(VALIDATION)))}")
    user = {**DEFAULTS, **raw, "validation": {**VALIDATION, **val}}
    if not user.get("base_model") and user["low_vram"] is False:
        raise ValueError(f"{path}: low_vram: false needs base_model set to the full-precision "
                         "ltx-2.5-22b-dev-transformer-bf16.safetensors (the default base model is the 8-bit one)")
    if not (user.get("base_model") and user.get("vae")):
        import base_model

        user["base_model"] = user.get("base_model") or str(base_model.cache_path())
        user["vae"] = user.get("vae") or str(base_model.default_vae())
    val = user["validation"]
    clips = [val["clips"]] if isinstance(val["clips"], str) else val["clips"] or []
    if not isinstance(clips, list) or not all(isinstance(c, str) for c in clips):
        raise ValueError(f"{path}: validation clips must be a list of video files")
    val["clips"] = [str(Path(c).expanduser()) for c in clips]
    for key, value in [(k, user[k]) for k in ("base_model", "vae", "dataset", "output", "start_lora")] + [("pairs", val["pairs"])]:
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{path}: {key} must be a path")
    for key in ("base_model", "vae", "dataset", "output", "start_lora"):
        user[key] = str(Path(user[key]).expanduser()) if user[key] else None
    val["pairs"] = str(Path(val["pairs"]).expanduser()) if val["pairs"] else None
    for key, value in (("rank", user["rank"]), ("steps", user["steps"]), ("pairs_every", val["pairs_every"]),
                       ("clips_every", val["clips_every"])):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{path}: {key} must be a whole number from 1")
    if not isinstance(user["low_vram"], bool):
        raise ValueError(f"{path}: low_vram must be true or false")
    return user


def checkpoint_every(user: dict) -> int:
    val = user["validation"]
    due = [val["pairs_every"]] * bool(val["pairs"]) + [val["clips_every"]] * bool(val["clips"])
    return math.gcd(*due) if due else val["pairs_every"]


def trainer_config(user: dict) -> dict:
    low = user["low_vram"]
    return {
        "training_strategy": {
            "name": "flexible",
            "share_sigmas": True,
            "model": {"model_path": user["base_model"], "video_vae_path": user["vae"], "audio_vae_path": None,
                      "text_encoder_path": None},
            "training_mode": "lora",
            "lora": {"rank": user["rank"], "alpha": user["rank"], "dropout": 0.0, "target_modules": list(TARGETS)},
            "quantization": "int8-quanto" if low else None,
            "data": {"preprocessed_data_root": str(latents_root(user["dataset"])), "num_dataloader_workers": 2,
                     "resolution_buckets": [[CANVAS, CANVAS, FRAMES]],
                     "reference_spatial_scale_factor": 1, "reference_temporal_scale_factor": 1},
            "video": {"is_generated": True, "latents_dir": "latents",
                      "conditions": [{"type": "reference", "latents_dir": "reference_latents", "probability": 1.0}]},
            "optimizer": {"learning_rate": 1e-4, "optimizer_type": "adamw8bit" if low else "adamw",
                          "scheduler_type": "linear", "scheduler_params": {"end_factor": 0.1},
                          "gradient_checkpointing": True},
            "timestep_sampling": {"timestep_sampling_mode": "shifted_logit_normal", "timestep_sampling_params": {}},
        },
        "optimization": {"steps": user["steps"], "batch_size": 1, "gradient_accumulation_steps": 4,
                         "max_grad_norm": 1.0, "mixed_precision_mode": "bf16",
                         "offload_optimizer_during_validation": True},
        "validation": {"interval": None, "skip_initial_validation": True},
        "checkpoints": {"save_training_state": "full", "load_checkpoint": user["start_lora"],
                        "interval": checkpoint_every(user), "keep_last_n": -1, "precision": "bfloat16"},
        "allow_stale_preprocessed": True,
        "wandb": {"enabled": False},
        "seed": 42,
        "output_dir": user["output"],
    }


OWNED = {
    "base_model": ("training_strategy", "model", "model_path"),
    "vae": ("training_strategy", "model", "video_vae_path"),
    "dataset": ("training_strategy", "data", "preprocessed_data_root"),
    "rank": ("training_strategy", "lora", "rank"),
    "low_vram": ("training_strategy", "quantization"),
    "low_vram (optimizer)": ("training_strategy", "optimizer", "optimizer_type"),
    "steps": ("optimization", "steps"),
    "start_lora": ("checkpoints", "load_checkpoint"),
    "output": ("output_dir",),
}


def _at(config: dict, keys: tuple):
    for key in keys:
        config = config.get(key) if isinstance(config, dict) else None
    return config


def continues(user: dict, load_checkpoint) -> bool:
    path = Path(load_checkpoint) if load_checkpoint else None
    return bool(path) and path.resolve().is_relative_to(Path(user["output"]).resolve()) and not path.is_file()


def disagreements(user: dict, kept: dict) -> list[str]:
    made, out = trainer_config(user), []
    for name, keys in OWNED.items():
        want, have = _at(made, keys), _at(kept, keys)
        if name == "start_lora" and continues(user, have):
            continue
        if want != have:
            out.append(f"{name.split()[0]} ({'.'.join(keys)}: {have!r} there, {want!r} from your config)")
    interval, val = _at(kept, ("checkpoints", "interval")), user["validation"]
    if (val["pairs"] or val["clips"]) and (not isinstance(interval, int) or interval < 1 or checkpoint_every(user) % interval):
        out.append(f"validation steps (checkpoints.interval: {interval!r} there, has to divide {checkpoint_every(user)})")
    return out


STATE_FILES = ("weights.safetensors", "state.pt", "metadata.json")
FINGERPRINT = {"optimizer_type": ("training_strategy", "optimizer", "optimizer_type"),
               "scheduler_type": ("training_strategy", "optimizer", "scheduler_type"),
               "training_mode": ("training_strategy", "training_mode"),
               "lora_rank": ("training_strategy", "lora", "rank")}


def _step(path: Path) -> int | None:
    match = re.fullmatch(r"step_(\d+)", path.name)
    return int(match.group(1)) if match and path.is_dir() else None


def newest_checkpoint(path: Path) -> Path | None:
    if _step(path) is not None:
        return path
    found = [p for root in (path, path / "checkpoints") if root.is_dir() for p in root.iterdir() if _step(p) is not None]
    return max(found, key=_step, default=None)


def resume_step(user: dict, config: dict) -> int | None:
    out, start = Path(user["output"]), _at(config, ("checkpoints", "load_checkpoint"))
    done = sorted(s for s in map(_step, (out / "checkpoints").glob("step_*")) if s is not None)
    if not continues(user, start):
        if done:
            raise ValueError(f"{out} holds checkpoints of an earlier run: choose another output, or continue that run by "
                             f"setting load_checkpoint in its {CONFIG_NAME} to {out / 'checkpoints' / f'step_{done[-1]:05d}'}")
        return None
    start = newest_checkpoint(Path(start)) or Path(start)
    why = f"load_checkpoint: {start} cannot be continued from"
    if _step(start) is None:
        raise ValueError(f"{why}: set it to a checkpoint folder of the run (checkpoints/step_XXXXX) or to the run's folder")
    missing = [name for name in STATE_FILES if not (start / name).is_file()]
    if missing:
        raise ValueError(f"{why}: it has no {', '.join(missing)} (checkpoints.save_training_state has to be full)")
    try:
        meta = json.loads((start / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = None
    step = meta.get("global_step") if isinstance(meta, dict) else None
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError(f"{why}: its metadata.json has no step")
    if step != _step(start):
        raise ValueError(f"{why}: it holds step {step}, not the step of its folder's name")
    saved = meta.get("resume_fingerprint") or {}
    changed = [f"{key} ({saved.get(key)!r} there, {_at(config, keys)!r} now)" for key, keys in FINGERPRINT.items()
               if _at(config, keys) is not None and saved.get(key) != _at(config, keys)]
    if changed:
        raise ValueError(f"{why}: it was trained with other settings: {'; '.join(changed)}")
    if _at(config, ("checkpoints", "no_resume")):
        raise ValueError(f"{why}: checkpoints.no_resume is set")
    if done and done[-1] > step:
        raise ValueError(f"{why}: the run has later checkpoints, which training would write over (continue from "
                         f"step_{done[-1]:05d}, or delete the later ones)")
    steps = _at(config, ("optimization", "steps"))
    if isinstance(steps, int) and steps <= step:
        raise ValueError(f"{why}: it is of step {step}, and the run has {steps} steps (set steps higher in both configs)")
    return step


def kept(user: dict) -> dict | None:
    path = Path(user["output"]) / CONFIG_NAME
    if not path.is_file():
        return None
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        config = None
    if not isinstance(config, dict):
        raise ValueError(f"{path} is not a trainer config: delete it to have it made again")
    wrong = disagreements(user, config)
    if wrong:
        raise ValueError(f"{path} differs from your config: " + "; ".join(wrong) + ". Make the two agree, or delete "
                         "it to have it made again from your config")
    return config


def write(user: dict) -> tuple[Path, bool]:
    path = Path(user["output"]) / CONFIG_NAME
    if path.is_file():
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(trainer_config(user), sort_keys=False), encoding="utf-8")
    return path, True


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 1
    try:
        user = load_user(argv[0])
        resume_step(user, kept(user) or trainer_config(user))
        path, new = write(user)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{path}: {'written' if new else 'already there, used as it is (delete it to make it again)'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
