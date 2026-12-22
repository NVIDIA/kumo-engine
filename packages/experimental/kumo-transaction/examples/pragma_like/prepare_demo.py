# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a small saved PRAGMA-like checkpoint and churn classifier on synthetic CPU data."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

from tfm.config import RecipeConfig, load_recipe_config
from tfm.data.adapters.pragmatiq import write_pragmatiq_dataset
from tfm.data.synthetic.lab_book import lab_book_records
from tfm.features.tokenizers.registry import tokenizer_for
from tfm.runtime.token_cache import build_recipe_cache

RECIPE = Path(__file__).parents[2] / "recipes" / "pragma_like"
N_USERS = 120
PROFILE_ATTRIBUTES = {
    "age_band": ("20-29", "30-39", "40-49", "50-59", "60-69"),
    "occupation": ("student", "employee", "self_employed", "retired", "executive"),
    "kyc_tier": ("full", "basic"),
    "marital": ("single", "married"),
    "housing": ("rent", "own"),
    "device_count": ("1", "2"),
}
"""The pragmatiq 1.1.0 generator's profile attributes that the lab book's profiles lack."""


def churn_book(path: Path, n_users: int = N_USERS) -> Path:
    """`lab_book_records` written as a book under `path`, each profile also given
    `PROFILE_ATTRIBUTES` and the `kyc_passed` and `card_activated` milestones.

    A run trained on it knows every key of a pragmatiq 1.1.0 profile, such as notebook
    07's example user's, so its input check accepts them.
    """
    records = lab_book_records(n_users)
    for index, profile in enumerate(records["profiles"]):
        for key, values in PROFILE_ATTRIBUTES.items():
            profile["attributes"][key] = values[index % len(values)]
        opened = dict(profile["lifelong"])["account_opened"]
        profile["lifelong"] = [
            *profile["lifelong"],
            ("kyc_passed", opened + timedelta(hours=1 + index % 47)),
            ("card_activated", opened + timedelta(days=2 + index % 9)),
        ]
    return write_pragmatiq_dataset(path, records)


def churn_run_config(root: Path, n_users: int = N_USERS) -> tuple[Path, dict[str, Any]]:
    """Write `churn_book`, its token cache, and the run's config under `root`.

    The config is the recipe's `config.yaml` on that book, with the smoke model and
    schedule and the Python history loader, on CPU. `tfm train`, then
    `tfm report --reuse-checkpoint` on it, writes the churn bundle. Returns the config's
    path and the config as written.
    """
    raw = load_recipe_config(RECIPE / "config.yaml").model_dump(mode="json")
    smoke = load_recipe_config(RECIPE / "config.smoke.yaml").model_dump(mode="json")
    book = churn_book(root / "book", n_users)
    raw["data"].update(
        path=str(book),
        token_cache=str(root / "cache"),
        n_entities=n_users,
        max_entities=n_users,
        sequence_length=16,
        events_per_entity=16,
        pretrain_windows={"events": 16},
    )
    raw["data"]["identity_theft"]["donors"] = "random"
    # The reference history loader, which needs no `native` extra (DiskGraph). With a token
    # cache, pretraining reads the cache under either loader; only history retrieval for
    # setup, probes, and scoring differs, and the native loader applies the same reference
    # selection after its DiskGraph read. The recipe's own runs keep `kumo_pytorch`.
    raw["data"]["loader"] = "python"
    # The smoke model and schedule on the reference recipe's data, cache, and probes.
    raw["model"] = smoke["model"]
    raw["model"]["composition"]["granularity"]["decoder"]["max_seq_len"] = raw["data"]["max_tokens"]
    raw["training"] = smoke["training"]
    raw["fraud_task"]["finetune"]["enabled"] = False
    raw["evaluation"]["history_window"]["enabled"] = False
    raw["evaluation"]["precision_at_k"] = 5
    raw["evaluation"]["inference_precision"] = "fp32"
    raw["evaluation"]["tabular_baselines"].update(n_jobs=1, device="cpu")
    raw["runtime"]["device"] = "cpu"
    config = RecipeConfig.model_validate(raw)
    build_recipe_cache(config, tokenizer_for(config), workers=1)
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path, raw


def main() -> None:
    """Write a new synthetic run or verify the existing demo at the selected path."""
    import torch

    from tfm.cli.recipe import run_command
    from tfm.inference.churn_bundle import ChurnScorer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=RECIPE.parents[1] / "outputs" / "pragma_explanation_demo",
        help="Directory for the synthetic book, training configuration, and run.",
    )
    root = parser.parse_args().output.expanduser().resolve()
    run = root / "run"
    if root.exists():
        if not run.is_dir():
            parser.exit(1, f"{root} already exists. Choose a new directory with --output.\n")
        ChurnScorer.load(run, device="cpu")
        print(f"Using existing saved run: {run}")
        return
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    config, _ = churn_run_config(root)
    run_command("train", config_path=config, run_dir=run, device="cpu")
    run_command("report", config_path=config, run_dir=run, device="cpu", reuse_checkpoint=True)
    ChurnScorer.load(run, device="cpu")
    print(f"Saved CPU demo: {run}")


if __name__ == "__main__":
    main()
