"""S4: Dr-GRPO as in TRL 1.19.0 (loss_type="dr_grpo" with scale_rewards="none")."""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages


def dr_grpo_loss(per_token: list[list[float]], max_len: int) -> float:
    return sum(map(sum, per_token)) / (len(per_token) * max_len)


# Hand example: a right answer of 2 tokens, a wrong answer of 4 tokens, max_len 4, ratio 1.
REWARDS, LENGTHS, MAX_LEN = [1.0, 0.0], [2, 4], 4


def token_losses(scale):
    advantages, _ = group_advantages(REWARDS, G=2, scale=scale)
    return [[clipped_token_loss(1.0, adv)] * length for adv, length in zip(advantages, LENGTHS)]


def token_weight(loss, rows, row):
    bumped = [list(tokens) for tokens in rows]
    bumped[row][0] += 1.0
    return loss(bumped) - loss(rows)


def grpo(rows):
    return aggregate_loss(rows, [[1] * len(tokens) for tokens in rows], "grpo")


def test_advantages_by_hand():
    # mean 0.5, sample std 0.7071, so GRPO gives 0.5 / 0.7072 and Dr-GRPO keeps 0.5.
    assert group_advantages(REWARDS, G=2)[0] == pytest.approx([0.707007, -0.707007], abs=1e-6)
    assert group_advantages(REWARDS, G=2, scale="none")[0] == [0.5, -0.5]


def test_loss_by_hand():
    # Dr-GRPO: (2 * -0.5 + 4 * 0.5) / (2 * 4) = 0.125; GRPO: (-0.707 + 0.707) / 2 = 0.
    assert dr_grpo_loss(token_losses("none"), MAX_LEN) == pytest.approx(0.125)
    assert grpo(token_losses("group")) == pytest.approx(0.0)


def test_dr_grpo_removes_length_bias():
    rows = token_losses("none")
    dr = [token_weight(lambda r: dr_grpo_loss(r, MAX_LEN), rows, i) for i in (0, 1)]
    plain = [token_weight(grpo, rows, i) for i in (0, 1)]
    assert dr == pytest.approx([0.125, 0.125])
    assert plain == pytest.approx([0.25, 0.125])
