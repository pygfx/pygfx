"""Tests for PointsMaterial.screen_size_range."""

import numpy as np
import pygfx as gfx
import pytest

from ..testutils import can_use_wgpu_lib

if not can_use_wgpu_lib:
    pytest.skip("Skipping tests that need the wgpu lib", allow_module_level=True)


render_tex = gfx.Texture(dim=2, size=(128, 64, 1), format="rgba8unorm")


@pytest.mark.parametrize("size_space", ["screen", "world", "model"])
@pytest.mark.parametrize(
    "screen_size_range, expected_widths",
    [
        (None, (6, 30)),
        ((0, 12), (6, 12)),
        ((10, 100), (10, 30)),
        ((16, 16), (16, 16)),
    ],
)
def test_screen_size_range(size_space, screen_size_range, expected_widths):
    """The diameter on screen is clamped, whatever space the size is in."""

    # One world unit is one logical pixel. In model space, the scale of 2 doubles the size.
    scale = 2 if size_space == "model" else 1
    points = gfx.Points(
        gfx.Geometry(
            positions=np.array([[-32, 0, 0], [32, 0, 0]], np.float32) / scale,
            sizes=np.array([6, 30], np.float32) / scale,
        ),
        gfx.PointsMaterial(
            color="#fff",
            size_space=size_space,
            size_mode="vertex",
            screen_size_range=screen_size_range,
        ),
    )
    points.local.scale = scale

    scene = gfx.Scene().add(points)
    camera = gfx.OrthographicCamera(128, 64)
    renderer = gfx.WgpuRenderer(render_tex, pixel_ratio=1, ppaa="none")
    renderer.render(scene, camera)
    row = renderer.snapshot()[32, :, 3] > 0

    widths = (int(row[:64].sum()), int(row[64:].sum()))
    assert widths == expected_widths


def test_screen_size_range_validation():
    material = gfx.PointsMaterial()
    assert material.screen_size_range == (0, float("inf"))

    material.screen_size_range = (2, 20)
    assert material.screen_size_range == (2, 20)

    for value in [(20, 2), (-1, 20)]:
        with pytest.raises(ValueError):
            material.screen_size_range = value

    material.screen_size_range = None
    assert material.screen_size_range == (0, float("inf"))
