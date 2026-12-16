"""Unit tests for the CML v3.4 interactive landing page and FastAPI static routing."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SITE_DIR = _REPO_ROOT / "site"
_ASSETS_DIR = _REPO_ROOT / "assets"


def test_landing_page_files_exist_and_reference_relative_assets() -> None:
    """Verify site assets exist and use portable relative links."""
    index_path = _SITE_DIR / "index.html"
    styles_path = _SITE_DIR / "styles.css"
    script_path = _SITE_DIR / "app.js"

    assert index_path.is_file()
    assert styles_path.is_file()
    assert script_path.is_file()

    html = index_path.read_text(encoding="utf-8")
    css = styles_path.read_text(encoding="utf-8")
    js = script_path.read_text(encoding="utf-8")

    assert 'href="./styles.css"' in html
    assert 'src="./app.js"' in html
    assert "A Whole-Brain Memory Runtime for AI." in html
    assert "/dashboard/" in html
    assert "/docs" in html

    combined = "\n".join((html, css, js))
    for keyword in (
        "Subconscious",
        "Homeostatic",
        "ActiveCML",
        "LoCoMo-Plus",
        "LongMemEval-V2",
        "EmbeddedCognitiveMemoryLayer",
    ):
        assert keyword in combined, f"Missing required CML v3.4 capability keyword: {keyword}"

    assert "#06080E" in css
    assert "prefers-reduced-motion" in css


def test_fastapi_serves_landing_page_and_site_assets_hermetically() -> None:
    """Verify /, /styles.css, /app.js, and /site/ routes without running DB lifespan."""
    fastapi_app = create_app()
    # Calling TestClient without `with` avoids triggering DB/network lifespan startup.
    client = TestClient(fastapi_app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]
    assert "A Whole-Brain Memory Runtime for AI." in root_resp.text
    assert "./styles.css" in root_resp.text
    assert "./app.js" in root_resp.text

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers["content-type"]
    assert "#06080E" in css_resp.text

    js_resp = client.get("/app.js")
    assert js_resp.status_code == 200
    assert "javascript" in js_resp.headers["content-type"].lower()
    assert "EmbeddedCognitiveMemoryLayer" in js_resp.text

    site_index = client.get("/site/")
    assert site_index.status_code == 200
    assert "text/html" in site_index.headers["content-type"]
    assert "A Whole-Brain Memory Runtime for AI." in site_index.text

    site_css = client.get("/site/styles.css")
    assert site_css.status_code == 200
    assert "text/css" in site_css.headers["content-type"]

    site_js = client.get("/site/app.js")
    assert site_js.status_code == 200
    assert "javascript" in site_js.headers["content-type"].lower()


def test_landing_routes_registered_with_expected_schema_visibility() -> None:
    """Verify landing routes are mounted on the FastAPI app and hidden from OpenAPI schema."""
    fastapi_app = create_app()
    routes_by_path = {getattr(r, "path", None): r for r in fastapi_app.routes}

    for path in ("/", "/styles.css", "/app.js"):
        assert path in routes_by_path
        assert getattr(routes_by_path[path], "include_in_schema", True) is False

    assert "/site" in routes_by_path
    assert "/assets" in routes_by_path


def test_animated_readme_svgs_are_valid_and_served() -> None:
    """Verify all 4 GitHub README animated SVGs parse cleanly and resolve via /assets."""
    expected_svgs = (
        "hero-banner.svg",
        "whole-brain-flow.svg",
        "subconscious-demo.svg",
        "benchmark-bars.svg",
    )
    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    client = TestClient(create_app())

    for svg_name in expected_svgs:
        svg_path = _ASSETS_DIR / svg_name
        assert svg_path.is_file(), f"Missing animated SVG: {svg_name}"
        assert f"./assets/{svg_name}" in readme_text
        raw = svg_path.read_text(encoding="utf-8")
        assert "<script" not in raw.lower()
        ET.fromstring(raw)

        resp = client.get(f"/assets/{svg_name}")
        assert resp.status_code == 200
        assert "image/svg+xml" in resp.headers["content-type"]
