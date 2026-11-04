"""Entropy anneal: ent_coef follows the cosine to its floor with the agent step and stays there; off logs nothing."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pufferlib.pufferl import PuffeRL, load_config, load_env, load_policy

SEED = 3
EPOCHS = 6
ANNEAL_EPOCHS = 4
BPTT_HORIZON = 16
ENT_COEF = 0.01
ENT_COEF_FINAL = 0.002


def _run(anneal):
    saved_argv = sys.argv
    sys.argv = [saved_argv[0]]
    try:
        args = load_config("puffer_drive")
    finally:
        sys.argv = saved_argv
    args["vec"].update({"backend": "Serial", "num_envs": 1, "seed": SEED})
    args["env"].update(
        {
            "num_agents": 16,
            "min_agents_per_env": 16,
            "max_agents_per_env": 16,
            "num_maps": 2,
            "map_dir": "pufferlib/resources/drive/binaries/carla",
        }
    )
    args["wandb"] = False
    args["neptune"] = False
    args["eval"] = None
    vecenv = load_env("puffer_drive", args, seed=SEED)
    pufferl = None
    try:
        batch_size = vecenv.num_agents * BPTT_HORIZON
        args["train"].update(
            {
                "device": "cpu",
                "compile": False,
                "bptt_horizon": BPTT_HORIZON,
                "minibatch_size": batch_size,
                "max_minibatch_size": batch_size,
                "update_epochs": 1,
                "checkpoint_interval": 1_000_000,
                "ent_coef": ENT_COEF,
                "ent_coef_final": ENT_COEF_FINAL,
                "ent_coef_anneal_end_step": ANNEAL_EPOCHS * batch_size if anneal else 0,
            }
        )
        train_config = dict(**args["train"], env="puffer_drive", eval={}, run_name="test_entropy_anneal")
        pufferl = PuffeRL(train_config, vecenv, load_policy(args, vecenv, "puffer_drive"))
        logged = []
        for _ in range(EPOCHS):
            pufferl.evaluate()
            pufferl.last_log_time = 0.0
            pufferl.train()
            logged.append((pufferl.global_step, pufferl.losses.get("ent_coef")))
        return logged, ANNEAL_EPOCHS * batch_size
    finally:
        if pufferl is not None:
            pufferl.utilization.stop()
        vecenv.close()


def test_ent_coef_follows_the_cosine_to_its_floor():
    logged, end_step = _run(anneal=True)
    print("ent_coef by epoch: " + " ".join(f"{value:.5f}" for _, value in logged))
    for global_step, value in logged:
        progress = min(1.0, global_step / end_step)
        expected = ENT_COEF_FINAL + (ENT_COEF - ENT_COEF_FINAL) * 0.5 * (1.0 + math.cos(math.pi * progress))
        assert value == pytest.approx(expected)
    values = np.array([value for _, value in logged])
    assert np.all(np.diff(values) <= 0.0) and values[-1] == pytest.approx(ENT_COEF_FINAL)


def test_no_anneal_logs_nothing():
    logged, _ = _run(anneal=False)
    assert all(value is None for _, value in logged)
