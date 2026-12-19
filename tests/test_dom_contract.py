"""Contract test ensuring every DOM ID referenced by a page script exists in that page's rendered HTML."""

import pathlib
import re

import pytest

import app as flask_app
from learnlift.data import load_and_merge_oulad

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent

SCRIPT_PAGE_MAP = {
    "app.js": ["/"],
    "supervised.js": ["/supervised"],
    "unsupervised.js": ["/unsupervised"],
    "playground.js": ["/playground"],
    "simulator.js": ["/simulator"],
    "predictor.js": ["/predict"],
    "batch.js": ["/batch"],
    "leaderboard.js": ["/analytics"],
    "how_it_works.js": ["/how-it-works"],
    "data_pages.js": ["/", "/dataset", "/eda", "/visualization"],
}

# Dynamic element IDs created at runtime in JS rather than static template HTML
DYNAMIC_ID_PREFIXES = ("unsup_param_", "vizFallback_", "readout_", "pill_", "seg_", "tick_", "sim_", "base_", "num_sim_", "delta")


@pytest.fixture()
def dom_client(mini_oulad_dir, monkeypatch):
    flask_app.DATA_CACHE.clear()
    monkeypatch.setattr(flask_app, "get_cached_dataset", lambda module_id="ALL": load_and_merge_oulad(module_id, data_dir=mini_oulad_dir))
    monkeypatch.setattr(flask_app, "get_available_modules", lambda: [{"id": "ALL", "name": "All"}, {"id": "AAA", "name": "AAA"}])
    monkeypatch.setattr(flask_app, "_load_startup_artifacts", lambda: None)
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as test_client:
        yield test_client


@pytest.mark.parametrize("script_name,routes", list(SCRIPT_PAGE_MAP.items()))
def test_script_required_ids_exist_in_rendered_html(dom_client, script_name, routes):
    js_path = ROOT_DIR / "Static" / "js" / script_name
    assert js_path.exists(), f"Missing script {js_path}"
    js_text = js_path.read_text(encoding="utf-8")

    # Strip single-line // comments so documentation comments don't count as selectors
    stripped = re.sub(r"//.*", "", js_text)
    used_ids = set(re.findall(r"getElementById\(\s*['\"]([A-Za-z0-9_-]+)['\"]\s*\)", stripped))
    # Remove IDs created dynamically via el.id = '...'
    created_in_js = set(re.findall(r"\.id\s*=\s*['\"]([A-Za-z0-9_-]+)['\"]", stripped))

    combined_html = ""
    for route in routes:
        resp = dom_client.get(route)
        assert resp.status_code == 200, f"GET {route} failed with {resp.status_code}"
        combined_html += resp.get_data(as_text=True)

    rendered_ids = set(re.findall(r"\bid=['\"]([^'\"]+)['\"]", combined_html))

    # For data_pages.js shared across 3 routes, each ID must appear in at least one of those routes
    missing = [
        el_id
        for el_id in sorted(used_ids)
        if el_id not in rendered_ids
        and el_id not in created_in_js
        and not el_id.startswith("unsup_param_")
        and not el_id.startswith("vizFallback_")
    ]
    assert not missing, f"{script_name} references IDs missing from {routes}: {missing}"
