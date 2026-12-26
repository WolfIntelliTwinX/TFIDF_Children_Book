"""The JavaScript page must give the same numbers as the Python code, and its
embedded stories must equal the files in data/stories/."""
import glob
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
HTML = os.path.join(ROOT, "docs", "index.html")
pytestmark = pytest.mark.skipif(not os.path.exists(HTML), reason="docs/index.html not added yet")


def embedded_data():
    html = open(HTML, encoding="utf-8").read()
    raw = re.search(r'<script id="data"[^>]*>(.*?)</script>', html, re.S).group(1)
    return json.loads(raw)


def test_embedded_stories_equal_data_files():
    data = embedded_data()
    files = sorted(glob.glob(os.path.join(ROOT, "data", "stories", "*.txt")))
    for f, title, text in zip(files, data["titles"], data["texts"]):
        lines = open(f, encoding="utf-8").read().strip().split("\n")
        assert lines[0] == title and "\n".join(lines[1:]) == text
    assert len(files) == len(data["texts"])


def test_embedded_stopwords_equal_python():
    from src.tfidf import STOPWORDS
    assert set(embedded_data()["stopwords"]) == set(STOPWORDS)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_scores_match_python_reference():
    ref = os.path.join(ROOT, "assets", "reference_values.json")
    if not os.path.exists(ref):
        pytest.skip("run python -m src.make_all first")
    out = subprocess.run(["node", os.path.join(ROOT, "tests", "js_check.js")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["max_abs_diff"] < 1e-8
