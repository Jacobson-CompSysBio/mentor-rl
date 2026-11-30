"""Reject incomplete MP/DP checkpoint grids and reset optimizer state."""
import pytest

from scripts.qualify_world_model_comparison_tp import checkpoint_files, require_steps


def checkpoint_fixture(path):
    (path / "CHECKPOINT_COMPLETE").touch()
    for dp in range(2):
        for tp in range(8):
            (path / f"zero_pp_rank_{dp}_mp_rank_{tp:02d}_model_states.pt").touch()
            (path / f"bf16_zero_pp_rank_{dp}_mp_rank_{tp:02d}_optim_states.pt").touch()
            (path / f"rng-rank-{dp * 8 + tp:05d}.pt").touch()


def test_checkpoint_inventory_covers_every_mp_and_dp_rank(tmp_path):
    checkpoint_fixture(tmp_path)
    inventory = checkpoint_files(tmp_path)
    assert len(inventory["model"]) == len(inventory["optimizer"]) == 16
    (tmp_path / "bf16_zero_pp_rank_1_mp_rank_07_optim_states.pt").unlink()
    with pytest.raises(AssertionError, match="sixteen DP2/MP8 optimizer"):
        checkpoint_files(tmp_path)


def test_checkpoint_inventory_rejects_wrong_mp_grid_and_missing_rng(tmp_path):
    checkpoint_fixture(tmp_path)
    original = tmp_path / "zero_pp_rank_1_mp_rank_07_model_states.pt"
    wrong = tmp_path / "zero_pp_rank_2_mp_rank_07_model_states.pt"
    original.rename(wrong)
    with pytest.raises(AssertionError, match="sixteen DP2/MP8 model"):
        checkpoint_files(tmp_path)
    wrong.rename(original)
    (tmp_path / "rng-rank-00015.pt").unlink()
    with pytest.raises(AssertionError, match="RNG"):
        checkpoint_files(tmp_path)


def test_optimizer_resume_checks_actual_adam_steps_beside_model_metadata():
    metadata = {"model_global_steps": [6] * 16, "optimizer_steps": {f"rank-{rank}": [6] for rank in range(16)}}
    require_steps(metadata, 6)
    metadata["optimizer_steps"]["rank-15"] = [1]
    with pytest.raises(AssertionError, match="CPUAdam"):
        require_steps(metadata, 6)
