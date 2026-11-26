"""Tests for augmentation, including the label-preservation guarantee.

A Camelyon17 label describes the central 32x32 region of a 96x96 patch, so no
spatial augmentation may move pixels into or out of that region.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

import pytest
import torch

from hospitalshift.augment import LEVELS, AugmentConfig, GpuAugment, hed_jitter, random_dihedral


def _batch(n=64, seed=0):
    return torch.rand(n, 3, 96, 96, generator=torch.Generator().manual_seed(seed))


def test_spatial_augmentation_keeps_the_labelled_centre_region_in_place():
    marker = torch.zeros(256, 3, 96, 96)
    marker[:, :, 32:64, 32:64] = 1.0
    out = random_dihedral(marker, torch.Generator().manual_seed(0))
    assert torch.equal(out, marker)


def test_centre_pixels_are_only_permuted_within_the_centre():
    x = _batch()
    out = random_dihedral(x, torch.Generator().manual_seed(1))
    before = x[:, :, 32:64, 32:64].flatten(1).sort(dim=1).values
    after = out[:, :, 32:64, 32:64].flatten(1).sort(dim=1).values
    assert torch.equal(before, after)


def test_dihedral_outputs_are_exactly_the_eight_symmetries():
    x = _batch(n=1).expand(200, -1, -1, -1).clone()
    out = random_dihedral(x, torch.Generator().manual_seed(2))
    base = x[0]
    symmetries = [torch.rot90(b, k, dims=(-2, -1)) for b in (base, base.flip(-1)) for k in range(4)]
    seen = set()
    for image in out:
        matches = [i for i, s in enumerate(symmetries) if torch.equal(image, s)]
        assert matches, "output is not a flip/rotation of the input"
        seen.add(matches[0])
    assert len(seen) == 8


@pytest.mark.parametrize("level", LEVELS)
def test_every_level_keeps_shape_and_range(level):
    x = _batch(n=16)
    out = GpuAugment(AugmentConfig(level=level), seed=0, device="cpu")(x)
    assert out.shape == x.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


@pytest.mark.parametrize("level", LEVELS)
def test_every_level_returns_the_standard_memory_layout(level):
    # einsum-based colour operations can return channels-last views, which made
    # convolution training about seven times slower on the development GPU.
    out = GpuAugment(AugmentConfig(level=level), seed=0, device="cpu")(_batch(n=4))
    assert out.is_contiguous()


def test_level_none_is_the_identity():
    x = _batch(n=8)
    assert torch.equal(GpuAugment(AugmentConfig(level="none"), device="cpu")(x), x)


def test_same_seed_gives_the_same_augmentation():
    x = _batch(n=8)
    cfg = AugmentConfig(level="geom_hed")
    a = GpuAugment(cfg, seed=7, device="cpu")(x)
    b = GpuAugment(cfg, seed=7, device="cpu")(x)
    c = GpuAugment(cfg, seed=8, device="cpu")(x)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_zero_strength_stain_jitter_is_the_identity():
    x = _batch(n=8) * 0.9 + 0.05
    out = hed_jitter(x, AugmentConfig(hed_scale=0.0, hed_shift=0.0))
    assert torch.allclose(out, x, atol=1e-4)


def test_colour_levels_change_pixels_but_not_geometry_class():
    x = _batch(n=8) * 0.8 + 0.1
    for level in ("geom_color", "geom_hed"):
        out = GpuAugment(AugmentConfig(level=level), seed=0, device="cpu")(x)
        assert not torch.equal(out, x)
