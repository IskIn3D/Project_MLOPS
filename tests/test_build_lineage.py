import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT_DIR / "pipeline" / "build_lineage.py"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def run_lineage(
    output_path: Path,
    allow_overwrite: bool = False,
) -> subprocess.CompletedProcess:
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--output",
        str(output_path),
    ]

    if allow_overwrite:
        command.append("--allow-overwrite")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    return subprocess.run(
        command,
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )


def test_lineage_manifest_is_created(tmp_path: Path) -> None:
    output_path = tmp_path / "run_manifest.json"

    result = run_lineage(output_path)

    assert result.returncode == 0, (
        f"Ошибка формирования манифеста.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    assert output_path.exists()

    manifest = json.loads(output_path.read_text(encoding="utf-8"))

    assert manifest["manifest_version"] == "1.0"
    assert manifest["project"]["name"] == "helpdesk-ticket-classifier"

    assert re.fullmatch(r"[0-9a-f]{40}", manifest["git"]["commit"])
    assert manifest["git"]["branch"]

    assert manifest["runtime"]["python_version"]
    assert manifest["runtime"]["packages"]["scikit-learn"]

    assert manifest["experiment"]["seed"] == 17
    assert manifest["experiment"]["dataset_version"]
    assert manifest["experiment"]["eval_version"]

    assert set(manifest["data"]) == {"train", "eval"}
    assert set(manifest["experiment"]["models"]) == {
        "baseline",
        "candidate",
    }

    assert manifest["experiment"]["evaluation_metrics"]["candidate"]["macro_f1"] >= 0
    assert manifest["experiment"]["quality_gate"]["threshold"] == 0.75


def test_lineage_hashes_match_source_files(tmp_path: Path) -> None:
    output_path = tmp_path / "run_manifest.json"

    result = run_lineage(output_path)

    assert result.returncode == 0, result.stderr

    manifest = json.loads(output_path.read_text(encoding="utf-8"))

    for section in ("train", "eval"):
        relative_path = manifest["data"][section]["path"]
        source_path = ROOT_DIR / relative_path

        assert source_path.is_file()
        assert manifest["data"][section]["sha256"] == sha256_file(source_path)

    for model_name in ("baseline", "candidate"):
        model_info = manifest["experiment"]["models"][model_name]
        model_path = ROOT_DIR / model_info["path"]

        assert model_path.is_file()
        assert model_info["sha256"] == sha256_file(model_path)

    metrics_path = ROOT_DIR / manifest["experiment"]["metrics_file"]["path"]

    assert manifest["experiment"]["metrics_file"]["sha256"] == sha256_file(
        metrics_path
    )


def test_lineage_does_not_overwrite_existing_file(tmp_path: Path) -> None:
    output_path = tmp_path / "run_manifest.json"
    original_content = '{"original": true}'

    output_path.write_text(original_content, encoding="utf-8")

    result = run_lineage(output_path)

    assert result.returncode == 1
    assert output_path.read_text(encoding="utf-8") == original_content


def test_lineage_allows_explicit_overwrite(tmp_path: Path) -> None:
    output_path = tmp_path / "run_manifest.json"

    output_path.write_text('{"old": true}', encoding="utf-8")

    result = run_lineage(output_path, allow_overwrite=True)

    assert result.returncode == 0, (
        f"Ошибка формирования манифеста.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    manifest = json.loads(output_path.read_text(encoding="utf-8"))

    assert manifest["manifest_version"] == "1.0"
    assert "git" in manifest
    assert "experiment" in manifest
