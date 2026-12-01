"""Tests for the deployment files: they must parse, and must only name files that exist."""
import re
from pathlib import Path

import yaml


def test_ci_workflow_runs_tests_then_docker():
    wf = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert set(wf["jobs"]) == {"test", "docker"}
    assert wf["jobs"]["docker"]["needs"] == "test"


def test_dockerfile_copies_only_files_that_exist():
    for line in Path("Dockerfile").read_text(encoding="utf-8").splitlines():
        if line.startswith("COPY "):
            src = line.split()[1]
            assert Path(src).exists(), f"{src} is copied by the Dockerfile but is missing (is it committed to git?)"


def test_dockerfile_does_not_run_as_root():
    text = Path("Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER (?!root)", text, re.MULTILINE)


def test_requirements_are_pinned():
    for line in Path("requirements-api.txt").read_text(encoding="utf-8").splitlines():
        assert "==" in line or not line.strip()


def test_gitignore_blocks_zip_files_and_secrets():
    text = Path(".gitignore").read_text(encoding="utf-8")
    assert "*.zip" in text and ".env" in text
