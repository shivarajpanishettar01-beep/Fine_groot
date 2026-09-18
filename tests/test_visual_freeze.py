"""Selective visual adaptation: last-N vision-block trainability.

Pure logic plus a tiny torch stand-in. The real Qwen3-VL tower is 407 M
parameters; nothing here needs its weights, only its *shape* -- a module named
`visual` owning an ordered `ModuleList` called `blocks`. A three-block toy
exercises the same discovery, the same freeze and the same reports as the 24
blocks on the GPU.

The load-bearing tests are the two that fail loudly rather than quietly:
`test_wrong_block_count_raises` (a tower of another depth must stop the run,
not silently redefine "last 4") and `test_freeze_does_not_leak_outside_blocks`
(anything trainable inside the tower but outside the last N would move without
appearing in the experiment's description).
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from sonata_groot import visual_freeze as VF  # noqa: E402


# --------------------------------------------------------------------------
# A model shaped like GR00T-H's, four orders of magnitude smaller
# --------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.attn = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x):
        # tanh, not relu, and this is load-bearing for the gradient tests.
        # At dim=4 with a batch of 2 a relu block can be entirely dead by
        # chance (p ~ 0.4%), which zeroes the gradient of every block BEFORE
        # it -- so `grad_norm > 0` fails on a correctly wired model roughly one
        # full-suite run in a few hundred. A gate that cries wolf at that rate
        # is a gate people learn to ignore. tanh has no exactly-zero
        # derivative, so a live path always shows a live gradient.
        return self.mlp(torch.tanh(self.attn(x)))


class _Visual(nn.Module):
    """`patch_embed` + blocks + `merger`, like Qwen3VLVisionModel."""

    def __init__(self, n_blocks: int = 3, dim: int = 4):
        super().__init__()
        self.patch_embed = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(_Block(dim) for _ in range(n_blocks))
        self.merger = nn.Linear(dim, dim)

    def forward(self, x):
        x = self.patch_embed(x)
        for b in self.blocks:
            x = b(x)
        return self.merger(x)


class _Backbone(nn.Module):
    def __init__(self, n_blocks: int = 3, dim: int = 4):
        super().__init__()
        self.visual = _Visual(n_blocks, dim)
        self.language_model = nn.Linear(dim, dim)

    def forward(self, x):
        return self.language_model(self.visual(x))


class _Model(nn.Module):
    """`backbone` + `action_head`, the two halves visual_freeze reports on."""

    def __init__(self, n_blocks: int = 3, dim: int = 4):
        super().__init__()
        self.backbone = _Backbone(n_blocks, dim)
        self.action_head = nn.Linear(dim, dim)

    def forward(self, x):
        return self.action_head(self.backbone(x))


def _fresh(n_blocks: int = 3) -> _Model:
    torch.manual_seed(0)          # a failure here must be reproducible
    model = _Model(n_blocks)
    for p in model.parameters():
        p.requires_grad = True
    return model


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


def test_config_is_none_when_absent_or_disabled():
    assert VF.config_from_dict(None) is None
    assert VF.config_from_dict({}) is None
    assert VF.config_from_dict({"enabled": False, "unfreeze_last_n": 4}) is None


def test_config_rejects_unknown_keys():
    # A typo must not train a different set of blocks than the config claims.
    with pytest.raises(AssertionError, match="unknown visual_freeze keys"):
        VF.config_from_dict({"enabled": True, "unfreeze_last_n": 4,
                             "unfreeze_last": 8})


def test_config_requires_unfreeze_last_n():
    with pytest.raises(AssertionError, match="unfreeze_last_n is required"):
        VF.config_from_dict({"enabled": True})


def test_config_rejects_more_blocks_than_the_tower_has():
    with pytest.raises(AssertionError, match="exceeds"):
        VF.config_from_dict({"enabled": True, "unfreeze_last_n": 40,
                             "expect_blocks": 24})


def test_config_rejects_nonpositive_n():
    with pytest.raises(AssertionError, match="must be positive"):
        VF.config_from_dict({"enabled": True, "unfreeze_last_n": 0})


def test_v1_config_is_last_four_of_twenty_four():
    cfg = VF.config_from_dict({"enabled": True, "unfreeze_last_n": 4,
                               "expect_blocks": 24})
    assert (cfg.unfreeze_last_n, cfg.expect_blocks, cfg.lr_scale) == (4, 24, 1.0)


# --------------------------------------------------------------------------
# Discovery -- never assume the module path
# --------------------------------------------------------------------------


def test_finds_the_tower_and_its_blocks():
    model = _fresh(3)
    name, tower, blocks = VF.find_vision_tower(model)
    assert name == "backbone.visual"
    assert tower is model.backbone.visual
    assert len(blocks) == 3


def test_missing_tower_raises_rather_than_guessing():
    with pytest.raises(RuntimeError, match="could not locate a vision tower"):
        VF.find_vision_tower(nn.Linear(4, 4))


def test_two_towers_are_ambiguous_and_stop():
    model = nn.Module()
    model.a = _Backbone(2)
    model.b = _Backbone(2)
    with pytest.raises(RuntimeError, match="several vision towers matched"):
        VF.find_vision_tower(model)


# --------------------------------------------------------------------------
# The freeze
# --------------------------------------------------------------------------


def test_last_n_trainable_rest_frozen():
    model = _fresh(3)
    record = VF.partial_freeze_vision(model, 1, expect_blocks=3)
    assert record["frozen_blocks"] == [0, 1]
    assert record["trainable_blocks"] == [2]
    blocks = model.backbone.visual.blocks
    assert not any(p.requires_grad for p in blocks[0].parameters())
    assert not any(p.requires_grad for p in blocks[1].parameters())
    assert all(p.requires_grad for p in blocks[2].parameters())


def test_freeze_does_not_leak_outside_blocks():
    # patch_embed and merger are inside the tower and must stay frozen: they
    # feed every block, so training them is not "the last N blocks".
    model = _fresh(3)
    VF.partial_freeze_vision(model, 2, expect_blocks=3)
    visual = model.backbone.visual
    assert not any(p.requires_grad for p in visual.patch_embed.parameters())
    assert not any(p.requires_grad for p in visual.merger.parameters())


def test_freeze_leaves_everything_outside_the_tower_alone():
    model = _fresh(3)
    VF.partial_freeze_vision(model, 1, expect_blocks=3)
    assert all(p.requires_grad for p in model.action_head.parameters())
    assert all(p.requires_grad for p in model.backbone.language_model.parameters())


def test_wrong_block_count_raises():
    # The one that must never be silent: "last 4" of a 12-block tower is a
    # different experiment from "last 4" of a 24-block one.
    model = _fresh(3)
    with pytest.raises(RuntimeError, match="has 3 blocks, not the expected 24"):
        VF.partial_freeze_vision(model, 1, expect_blocks=24)


def test_expect_blocks_none_skips_the_depth_check():
    model = _fresh(5)
    record = VF.partial_freeze_vision(model, 2, expect_blocks=None)
    assert record["trainable_blocks"] == [3, 4]


def test_unfreezing_every_block_is_allowed():
    model = _fresh(3)
    record = VF.partial_freeze_vision(model, 3, expect_blocks=3)
    assert record["frozen_blocks"] == []
    assert record["tower_frozen_params"] > 0   # patch_embed and merger remain


def test_parameter_counts_add_up():
    model = _fresh(4)
    record = VF.partial_freeze_vision(model, 2, expect_blocks=4)
    tower = model.backbone.visual
    assert (record["tower_trainable_params"] + record["tower_frozen_params"]
            == sum(p.numel() for p in tower.parameters()))


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------


def test_trainable_report_counts_match_the_model():
    model = _fresh(3)
    VF.partial_freeze_vision(model, 1, expect_blocks=3)
    rep = VF.trainable_report(model)
    assert rep["trainable_params"] == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    assert rep["total_params"] == sum(p.numel() for p in model.parameters())
    assert rep["trainable_params"] + rep["frozen_params"] == rep["total_params"]
    assert "action_head" in rep["by_module"]


def test_optimizer_report_flags_a_frozen_parameter_being_optimized():
    model = _fresh(3)
    VF.partial_freeze_vision(model, 1, expect_blocks=3)
    # Build the optimizer the wrong way on purpose: every parameter, including
    # the 20 frozen blocks' equivalent. This is the failure the report exists
    # to catch, and requires_grad alone would not show it.
    optimizer = torch.optim.SGD(list(model.parameters()), lr=1e-3)
    rep = VF.optimizer_report(model, optimizer)
    assert not rep["ok"]
    assert rep["frozen_in_optimizer"]
    assert not rep["trainable_not_in_optimizer"]


def test_optimizer_report_ok_when_built_from_requires_grad():
    model = _fresh(3)
    VF.partial_freeze_vision(model, 1, expect_blocks=3)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )
    rep = VF.optimizer_report(model, optimizer)
    assert rep["ok"], (rep["trainable_not_in_optimizer"], rep["frozen_in_optimizer"])
    assert rep["n_groups"] == 1
    names = rep["groups"][0]["parameter_names"]
    assert any("visual.blocks.2" in n for n in names)
    assert not any("visual.blocks.0" in n for n in names)


# --------------------------------------------------------------------------
# Gradient flow -- the check that requires_grad cannot make
# --------------------------------------------------------------------------


def _one_step(model: _Model) -> None:
    out = model(torch.randn(2, 4))
    out.square().mean().backward()


def test_gradient_report_passes_on_a_correct_setup():
    model = _fresh(4)
    VF.partial_freeze_vision(model, 2, expect_blocks=4)
    _one_step(model)
    rep = VF.gradient_report(model, unfreeze_last_n=2)
    assert rep["checks"]["pass"], rep["checks"]
    assert rep["checks"]["observed_trainable_blocks"] == [2, 3]
    for entry in rep["per_block"]:
        if entry["requires_grad"]:
            assert entry["grad_norm"] > 0.0
        else:
            assert entry["grad_norm"] is None


def test_gradient_report_fails_when_the_wrong_blocks_are_warm():
    model = _fresh(4)
    VF.partial_freeze_vision(model, 2, expect_blocks=4)
    # Unfreeze a middle block as well: requires_grad is now wrong, and the
    # report must say so rather than average it away.
    for p in model.backbone.visual.blocks[0].parameters():
        p.requires_grad = True
    _one_step(model)
    rep = VF.gradient_report(model, unfreeze_last_n=2)
    assert not rep["checks"]["pass"]
    assert rep["checks"]["observed_trainable_blocks"] == [0, 2, 3]


def test_gradient_report_fails_when_nothing_reaches_the_blocks():
    model = _fresh(4)
    VF.partial_freeze_vision(model, 2, expect_blocks=4)
    # No backward at all: every grad is None. A run in this state would
    # train the action head and report a "last 2 blocks" experiment.
    rep = VF.gradient_report(model, unfreeze_last_n=2)
    assert not rep["checks"]["pass"]
    assert not rep["checks"]["trainable_blocks_have_grad"]


def test_gradient_report_sees_the_action_head():
    model = _fresh(3)
    VF.partial_freeze_vision(model, 1, expect_blocks=3)
    _one_step(model)
    assert rep_head(model)["grad_norm"] > 0.0


def rep_head(model: _Model) -> dict:
    return VF.gradient_report(model, unfreeze_last_n=1)["other_modules"]["action_head"]


# --------------------------------------------------------------------------
# On-disk artifacts
# --------------------------------------------------------------------------


def test_write_reports_emits_both_files(tmp_path):
    model = _fresh(3)
    record = VF.partial_freeze_vision(model, 1, expect_blocks=3)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )
    written = VF.write_reports(model, optimizer, tmp_path, freeze_record=record)
    assert set(written) == {"trainable", "optimizer"}

    trainable = json.loads(written["trainable"].read_text())
    assert trainable["visual_freeze"]["trainable_blocks"] == [2]
    assert json.loads(written["optimizer"].read_text())["ok"]


def test_write_reports_without_an_optimizer_still_writes_the_parameter_report(tmp_path):
    model = _fresh(3)
    VF.partial_freeze_vision(model, 1, expect_blocks=3)
    written = VF.write_reports(model, None, tmp_path)
    assert set(written) == {"trainable"}


# --------------------------------------------------------------------------
# Config plumbing: the profile must reach the launcher intact
# --------------------------------------------------------------------------


class _Emb:
    """The handful of EmbodimentConfig fields build_train_config reads."""

    tag = "TUM_SONATA_FRANKA"
    action_horizon = 50
    state_dropout_prob = 1.0
    base_model = "nvidia/GR00T-H-N1.7"


def test_config_refuses_visual_freeze_without_tune_visual():
    # tune_visual: false freezes the tower AND holds it in eval() mode, so a
    # partial freeze on top of it would train four blocks the backbone
    # believes are frozen.
    from sonata_groot import train as T

    cfg = {"output_dir": "runs/does-not-matter", "tune_visual": False,
           "visual_freeze": {"enabled": True, "unfreeze_last_n": 4}}
    with pytest.raises(AssertionError, match="tune_visual is false"):
        T.build_train_config("/nonexistent", _Emb(), cfg)


def test_config_accepts_visual_freeze_with_tune_visual():
    from sonata_groot import train as T

    cfg = {"output_dir": "runs/does-not-matter", "tune_visual": True,
           "visual_freeze": {"enabled": True, "unfreeze_last_n": 4}}
    built = T.build_train_config("/nonexistent", _Emb(), cfg)
    # The flag GR00T-H sees is the plain boolean: `visual_freeze` never reaches
    # its config parser, which rejects keys it does not define.
    assert built["model"]["tune_visual"] is True
    assert "visual_freeze" not in built["model"]


def test_recipe_deviations_records_the_partial_freeze():
    from sonata_groot import train as T

    out = T.recipe_deviations(
        {"tune_visual": True,
         "visual_freeze": {"enabled": True, "unfreeze_last_n": 4,
                           "expect_blocks": 24}},
        _Emb(),
    )
    assert out["visual_adaptation"]["this_run"] == "last 4 of 24 vision blocks trainable"
    # tune_visual: true on its own reads as a full 316 M unfreeze; both entries
    # must be present so the record cannot be misread either way.
    assert out["tune_visual"]["this_run"] is True


# --------------------------------------------------------------------------
# Gradient checkpointing -- the defect that made the first smoke run a silent
# null. See exempt_trainable_blocks_from_checkpointing.
# --------------------------------------------------------------------------


class _CheckpointedBlock(_Block):
    """A block that checkpoints itself the way GradientCheckpointingLayer does.

    Reentrant `torch.utils.checkpoint` builds a backward graph only when an
    INPUT tensor requires grad. The vision tower's input is `pixel_values`,
    which never does, so a checkpointed block silently produces no parameter
    gradients -- while `requires_grad` stays True and the optimizer still holds
    every tensor.
    """

    gradient_checkpointing = False

    def forward(self, x):
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                super().forward, x, use_reentrant=True
            )
        return super().forward(x)


def _checkpointed_model(n_blocks: int = 4) -> _Model:
    torch.manual_seed(0)
    model = _Model(n_blocks)
    model.backbone.visual.blocks = nn.ModuleList(
        _CheckpointedBlock(4) for _ in range(n_blocks)
    )
    for p in model.parameters():
        p.requires_grad = True
    for b in model.backbone.visual.blocks:
        b.gradient_checkpointing = True
    model.train()
    return model


def test_reentrant_checkpointing_silently_kills_vision_gradients():
    # The failure mode, reproduced. If this ever stops failing, the exemption
    # below is no longer needed -- check before deleting it.
    model = _checkpointed_model(4)
    VF.partial_freeze_vision(model, 2, expect_blocks=4)
    _one_step(model)
    rep = VF.gradient_report(model, unfreeze_last_n=2)
    assert not rep["checks"]["trainable_blocks_have_grad"]
    assert rep["checks"]["blocks_as_configured"]   # requires_grad looks perfect


def test_exempting_the_trainable_blocks_restores_the_gradients():
    model = _checkpointed_model(4)
    VF.partial_freeze_vision(model, 2, expect_blocks=4)
    record = VF.exempt_trainable_blocks_from_checkpointing(model)
    assert record["exempted_blocks"] == [2, 3]
    assert record["still_checkpointed_blocks"] == [0, 1]
    _one_step(model)
    rep = VF.gradient_report(model, unfreeze_last_n=2)
    assert rep["checks"]["pass"], rep["checks"]


def test_exemption_leaves_the_frozen_blocks_checkpointed():
    # Frozen blocks keep the memory saving; backward never enters them.
    model = _checkpointed_model(4)
    VF.partial_freeze_vision(model, 1, expect_blocks=4)
    VF.exempt_trainable_blocks_from_checkpointing(model)
    flags = [b.gradient_checkpointing for b in model.backbone.visual.blocks]
    assert flags == [True, True, True, False]


def test_exemption_is_a_no_op_when_checkpointing_is_off():
    model = _fresh(4)
    VF.partial_freeze_vision(model, 2, expect_blocks=4)
    record = VF.exempt_trainable_blocks_from_checkpointing(model)
    assert record["exempted_blocks"] == []
    assert record["still_checkpointed_blocks"] == []
