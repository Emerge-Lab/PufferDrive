"""PuffeRL._ppo_loss weights the entropy by the trainer's scheduled ent_coef_now, not by the configured ent_coef."""

import contextlib

import pytest
import torch

from pufferlib.pufferl import PuffeRL

CONFIGURED_ENT_COEF = 0.01
SCHEDULED_ENT_COEFS = (0.01, 0.002)


class _FinitePolicy(torch.nn.Module):
    def forward(self, observations, state):
        batch = observations.shape[0]
        return torch.tensor([[0.2, -0.1, 0.4]]).repeat(batch, 1), torch.zeros(batch, 1)


class _Trainer:
    compress_observations = False
    amp_context = contextlib.nullcontext()
    config = {"clip_coef": 0.2, "vf_clip_coef": None, "vf_coef": 0.5, "ent_coef": CONFIGURED_ENT_COEF}
    policy = _FinitePolicy()


def _loss(ent_coef_now, batch=8):
    trainer = _Trainer()
    trainer.ent_coef_now = ent_coef_now
    loss, _, _, stats = PuffeRL._ppo_loss(
        trainer,
        mb_obs=torch.zeros(batch, 4),
        mb_actions=torch.zeros(batch, dtype=torch.long),
        mb_logprobs=torch.full((batch,), -1.0986),
        mb_values=torch.zeros(batch),
        mb_returns=torch.zeros(batch),
        mb_adv=torch.linspace(-1.0, 1.0, batch),
    )
    return loss.item(), stats["entropy"].item()


def test_loss_uses_the_scheduled_entropy_weight():
    (loss_high, entropy), (loss_low, _) = (_loss(value) for value in SCHEDULED_ENT_COEFS)
    assert entropy > 0.0
    assert loss_low - loss_high == pytest.approx((SCHEDULED_ENT_COEFS[0] - SCHEDULED_ENT_COEFS[1]) * entropy, rel=1e-5)
