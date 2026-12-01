"""Smoke tests for the web app.  Run:  .venv/bin/python -m pytest -v"""

from streamlit.testing.v1 import AppTest


def run_app():
    app = AppTest.from_file("app.py", default_timeout=60)
    app.run()
    assert not app.exception
    return app


def test_app_runs_with_defaults():
    app = run_app()
    assert app.slider[0].value == 3.0
    assert app.toggle[0].value is True
    assert "1.21 h" in app.metric[0].value  # matches model.py's half-time at 3 uM


def test_slider_and_toggle_update_the_half_time():
    app = run_app()
    app.slider[0].set_value(5.0).run()
    assert not app.exception
    assert "0.61 h" in app.metric[0].value
    app.toggle[0].set_value(False).run()
    assert not app.exception
    assert "1.72 h" in app.metric[0].value  # primary nucleation only is slower
