"""Checks of the missing-chord model (ModelConfig.chord_masking / chord_position).

1. A model with the new options, loaded from a checkpoint without them, gives the same
   output as the original model (the new parameters start at zero).
2. With all chords present, a mask changes nothing.
3. With a chord masked, nothing in the input of that chord reaches the outputs of the other
   chords or its own output (the masked chord is predicted from the others only).
4. The masked model stays causal.
5. With a trained position embedding, chords with different radii get different outputs
   for the same input (chords have an identity).
6. The real causal DIII-D checkpoint loads into the new model and is unchanged.

    pixi run --frozen python -m tests.chord_masking_check
(needs PyTorch; CPU, about a minute)
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from cer_transfer.configs import ModelConfig, get_machine
from cer_transfer.models import build_model, load_state_allow_new_chord_params

T, T0, W = 32, 20, 256
SMALL = dict(feature_width=32, encoder_widths=(32, 32, 32), agnostic=True,
             agnostic_stem_width=8, chord_attention=True, chord_attention_heads=2,
             chord_attention_depth=2, resample_w=256, hidden_dim=8, causal=True)


def _models(cfg_old, machine):
    torch.manual_seed(0)
    old = build_model(machine, cfg_old).eval()
    cfg_new = dataclasses.replace(cfg_old, chord_masking=True, chord_position=True)
    new = build_model(machine, cfg_new).eval()
    fresh = load_state_allow_new_chord_params(new, old.state_dict())
    assert sorted(fresh) == sorted(
        ["backbone.mask_token", "backbone.pos_proj.weight", "backbone.pos_proj.bias",
         "backbone.pos_unknown"]
    ), fresh
    return old, new


def main():
    nstx = get_machine("nstx")
    C = nstx.n_chords
    old, new = _models(ModelConfig(**SMALL), nstx)
    torch.manual_seed(1)
    x = torch.randn(2, C, T, W)
    full = torch.ones(2, C, dtype=torch.bool)
    with torch.no_grad():
        a = old(x)[0]
        b = new(x)[0]
        c = new(x, chord_mask=full)[0]
    d1, d2 = (a - b).abs().max().item(), (a - c).abs().max().item()
    print(f"1. new options, old weights: max |diff| {d1:.2e}")
    print(f"2. all chords present, with mask: max |diff| {d2:.2e}")
    assert d1 < 1e-5 and d2 < 1e-5

    # 3. masked chords do not leak; give the mask token and attention real values first
    with torch.no_grad():
        new.backbone.mask_token.normal_()
    mask = full.clone()
    drop = [3, 4, 5, 30]
    mask[:, drop] = False
    y = x.clone()
    y[:, drop] = torch.randn_like(y[:, drop]) * 5
    with torch.no_grad():
        p = new(x, chord_mask=mask)[0]
        q = new(y, chord_mask=mask)[0]
    leak = (p - q).abs().max().item()
    print(f"3. masked chords' input changed: max change of any output {leak:.2e}")
    assert leak < 1e-5

    # 4. causality with a mask
    z = x.clone()
    z[:, :, T0:] = torch.randn_like(z[:, :, T0:]) * 3
    with torch.no_grad():
        r = new(z, chord_mask=mask)[0]
    past = (p[:, :, :T0] - r[:, :, :T0]).abs().max().item()
    print(f"4. future input changed: max change of a past output {past:.2e}")
    assert past < 1e-5

    # 5. identity from the position embedding
    with torch.no_grad():
        new.backbone.pos_proj.weight.normal_(std=0.5)
        same = x[:, :1].expand(2, C, T, W).contiguous()  # every chord sees the same input
        s0 = new(same)[0]
    spread = (s0 - s0[:, :1]).abs().amax(dim=(0, 2, 3))
    print(f"5. same input on every chord: outputs differ between chords by up to "
          f"{spread.max().item():.3f} (0 without positions)")
    assert spread[1:].min().item() > 1e-4

    # 6. the real causal DIII-D model
    ck = Path("cer_ckpts/d3d_fixed_dg_rt.pt")
    if ck.exists():
        from cer_transfer.training import load_checkpoint

        sd = load_checkpoint(ck)
        cfg = ModelConfig(**sd["model_config"])
        assert cfg.causal
        m_old = build_model(nstx, cfg).eval()
        m_old.load_state_dict(sd["model_state"])
        m_new = build_model(nstx, dataclasses.replace(cfg, chord_masking=True,
                                                      chord_position=True)).eval()
        load_state_allow_new_chord_params(m_new, sd["model_state"])
        xx = torch.randn(1, C, 16, W)
        with torch.no_grad():
            dd = (m_old(xx)[0] - m_new(xx, chord_mask=torch.ones(1, C, dtype=torch.bool))[0])
        print(f"6. {ck.name} in the new model: max |diff| {dd.abs().max().item():.2e}")
        assert dd.abs().max().item() < 1e-4
    print("all chord-masking checks passed")


if __name__ == "__main__":
    main()
