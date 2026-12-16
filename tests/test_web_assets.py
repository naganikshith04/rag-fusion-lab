import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "web" / "app" / "globals.css").read_text(encoding="utf-8")


def token(name):
    return re.search(rf"--{name}:\s*(#[0-9A-Fa-f]{{6}})", CSS).group(1)


def luminance(hex_):
    chans = [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in chans]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a, b):
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_reduced_motion_block_disables_transitions():
    m = re.search(r"@media \(prefers-reduced-motion: reduce\)\s*\{(.*?)\n\}", CSS, re.S)
    assert m and "transition: none" in m.group(1) and "animation: none" in m.group(1)


def test_palette_tokens_and_contrast():
    assert token("bg").upper() == "#04060D" and token("accent").upper() == "#7EE0B5"
    assert contrast(token("ink"), token("bg")) >= 4.5
    assert contrast(token("muted"), token("bg")) >= 4.5
    assert contrast(token("muted-on-surface"), token("surface")) >= 4.5
    assert contrast(token("ink"), token("surface")) >= 4.5


def test_system_fonts_and_no_external_requests():
    assert "system-ui" in CSS and "tabular-nums" in CSS and ":focus-visible" in CSS
    assert "http://" not in CSS and "https://" not in CSS and "@import" not in CSS


def test_package_json_exact_versions():
    pkg = json.loads((ROOT / "web" / "package.json").read_text())
    assert pkg["dependencies"]["next"] == "16.5.2" and pkg["dependencies"]["react"] == "19.3.1"
    assert "test" in pkg["scripts"]
    assert all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in pkg["dependencies"].values())
