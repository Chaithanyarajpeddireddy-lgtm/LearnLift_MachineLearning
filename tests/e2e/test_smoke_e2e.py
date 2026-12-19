"""Playwright end-to-end smoke tests (marked 'e2e'; skipped if browser binaries are missing)."""

import os
import socket
import threading

import pytest
from werkzeug.serving import make_server

from learnlift.data import load_and_merge_oulad
from learnlift.web import create_app
from learnlift.web import services as web_services

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


def _launch_browser(p):
    for candidate in CHROME_CANDIDATES:
        if os.path.exists(candidate):
            return p.chromium.launch(executable_path=candidate, headless=True, args=["--no-proxy-server"])
    try:
        return p.chromium.launch(headless=True)
    except Exception as exc:
        pytest.skip(f"Playwright browser binary unavailable: {exc}")


@pytest.fixture(scope="module")
def live_server_url():
    """Serve the hardened Flask app against a free ephemeral localhost port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    os.environ["LL_DEMO_MODE"] = "1"
    web_services.DATA_CACHE.clear()
    app = create_app({"TESTING": False, "RATELIMIT_ENABLED": False, "LL_CSP_MODE": "enforce"})
    server = make_server("127.0.0.1", port, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Warm demo dataset cache once
        load_and_merge_oulad("ALL")
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        os.environ.pop("LL_DEMO_MODE", None)


@pytest.mark.e2e
def test_pages_load_without_console_or_csp_errors(live_server_url):
    routes = [
        "/",
        "/dataset",
        "/preprocessing",
        "/eda",
        "/visualization",
        "/supervised",
        "/unsupervised",
        "/playground",
        "/how-it-works",
        "/simulator",
        "/predict",
        "/batch",
        "/analytics",
        "/about",
    ]
    with sync_playwright() as p:
        browser = _launch_browser(p)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: errors.append(str(err)))

        try:
            for route in routes:
                resp = page.goto(live_server_url + route, wait_until="domcontentloaded")
                assert resp is not None and resp.status == 200
                page.wait_for_timeout(150)
            assert not errors, f"Browser console/page errors: {errors}"
        finally:
            browser.close()


@pytest.mark.e2e
def test_supervised_run_switch_simulator_batch_xss_and_theme(live_server_url):
    with sync_playwright() as p:
        browser = _launch_browser(p)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        try:
            # 1. Supervised: Run Logistic Regression -> success -> switch model -> clears to idle
            page.goto(live_server_url + "/supervised?type=classification&model=lr", wait_until="domcontentloaded")
            assert page.locator("#resultsCard").get_attribute("data-state") == "idle"
            page.locator("#runSupervisedBtn").click()
            page.wait_for_function(
                "() => document.getElementById('resultsCard')?.getAttribute('data-state') === 'success'",
                timeout=20000,
            )
            page.locator("#modelGroupList button", has_text="Random Forest Classifier").first.click()
            assert page.locator("#resultsCard").get_attribute("data-state") == "idle"

            # 2. Simulator slider updates predicted delta
            page.goto(live_server_url + "/simulator", wait_until="domcontentloaded")
            page.wait_for_timeout(300)
            slider = page.locator("#sim_submitted")
            slider.fill("10")
            slider.dispatch_event("input")
            page.wait_for_timeout(500)
            assert page.locator("#deltaPassText").inner_text().strip() != ""

            # 3. Batch XSS payload renders safely as text (no injected <img> or JS execution)
            page.goto(live_server_url + "/batch", wait_until="domcontentloaded")
            page.fill("#new_id", "<img src=x onerror=window.__xssHit=1>")
            page.locator("#addStudentForm button[type='submit']").click()
            page.wait_for_timeout(600)
            assert page.evaluate("() => Boolean(window.__xssHit)") is False
            assert page.locator("#rosterTbody img").count() == 0

            # 4. Predictor starts idle -> explicit click runs -> input change marks result out of date
            page.goto(live_server_url + "/predict", wait_until="domcontentloaded")
            assert page.locator("#resultCard").get_attribute("data-state") == "idle"
            page.locator("#predictBtn").click()
            page.wait_for_function(
                "() => document.getElementById('resultCard')?.getAttribute('data-state') === 'success'",
                timeout=15000,
            )
            page.fill("#assessments_submitted", "8")
            page.locator("#assessments_submitted").dispatch_event("input")
            assert "is-stale" in (page.locator("#resultCard").get_attribute("class") or "")
            assert page.locator("#predStaleBanner").is_visible()

            # 5. How it works: switch stage, toggle leakage guards, and trace a student
            page.goto(live_server_url + "/how-it-works", wait_until="domcontentloaded")
            page.locator("#hiwStageBtn_8").click()
            assert "#stage-8" in page.url
            page.locator("#hiwLeakageToggle").click()
            assert page.locator("#hiwLeakageToggle").get_attribute("aria-pressed") == "true"
            page.locator("#hiwStudentToggleBtn").click()
            page.wait_for_function(
                "() => document.getElementById('hiwStudentPanel')?.getAttribute('data-state') === 'success'",
                timeout=15000,
            )
            assert "Sample student #0" in page.locator("#hiwStudentSampleLabel").inner_text()
            page.locator("#hiwShowAnotherBtn").click()
            page.wait_for_function(
                "() => (document.getElementById('hiwStudentSampleLabel')?.textContent || '').includes('#1')",
                timeout=15000,
            )

            # 6. Theme toggle persists across reload
            page.locator("#themeToggle").click()
            assert page.evaluate("() => document.documentElement.getAttribute('data-theme')") == "dark"
            page.reload(wait_until="domcontentloaded")
            assert page.evaluate("() => document.documentElement.getAttribute('data-theme')") == "dark"
        finally:
            browser.close()
