"""Demo logic that needs no model, data or GPU."""

import numpy as np
import pytest

pytest.importorskip("gradio")
import app


def test_heavy_probability_counts_members_and_keeps_off_land_nan():
    ens = np.zeros((16, 2, 2))
    ens[:4, 0, 0] = 64.5  # the threshold itself counts as heavy
    ens[:, 1, 1] = np.nan
    p = app.heavy_probability(ens)
    assert p[0, 0] == 25.0 and p[0, 1] == 0.0 and np.isnan(p[1, 1])


def test_dates():
    assert str(app.make_date(2018, "August", 16).date()) == "2018-08-16"
    with pytest.raises(ValueError):
        app.make_date(2018, "June", 31)
    assert all(y > 2010 for y in app.YEARS)  # held-out years only


def test_bad_date_is_reported_not_crashed():
    for y, m, d in ((2018, "June", 31), (2005, "June", 1)):
        with pytest.raises(app.gr.Error):
            app.run(y, m, d, next(iter(app.MODELS)), next(iter(app.SAMPLERS)), 0)


def test_day_list_follows_the_month():
    d = app.day_choices(2018, "June", 31)
    assert len(d.choices) == 30 and d.value == 30


def test_final_model_is_the_default():
    assert list(app.MODELS.values()) == ["diffusion_pow025", "diffusion_old"]


def test_renamed_checkpoints_resolve(tmp_path, monkeypatch):
    from vrishti.eval import forecasts

    monkeypatch.setattr(forecasts, "ROOT", tmp_path)
    old = tmp_path / "checkpoints" / "unet_old" / "best_ema_fp16.pt"
    old.parent.mkdir(parents=True)
    old.touch()
    assert forecasts.checkpoint_path("unet") == forecasts.checkpoint_path("unet_old") == old
    new = tmp_path / "checkpoints" / "unet" / "best_ema_fp16.pt"
    new.parent.mkdir()
    new.touch()
    assert forecasts.checkpoint_path("unet") == new  # a retrained model is not silently replaced by the old one


def test_all_members_button_shows_then_hides(monkeypatch):
    asked = []

    def fake(name, day, steps, seed):
        asked.append((name, day, steps, seed))
        return None, np.zeros((16, 136, 136))

    monkeypatch.setattr(app, "predict", fake)
    monkeypatch.setattr(app, "make_members_figure", lambda day, ens, label: None)
    shown = ("2024-07-30", "Log model (old)", 18, 3)
    is_open, button, image = app.toggle_members(shown, False)
    assert asked == [("diffusion_old", "2024-07-30", 18, 3)]  # the maps on screen, not the menus
    assert is_open and button.value == app.HIDE16 and image.visible
    is_open, button, image = app.toggle_members(shown, True)
    assert not is_open and button.value == app.SHOW16 and not image.visible and len(asked) == 1
