"""Record the model digest and local runtime in use during real Tier-2 evaluation."""

import argparse
import csv
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config
from src.tier1.train import _git_commit


def snapshot(cfg: Config) -> None:
    """Save allowlisted runtime metadata for the configured, loaded Ollama model."""
    base = cfg.llm.base_url.rstrip("/")

    def api(endpoint: str) -> dict:
        response = requests.get(
            f"{base}/api/{endpoint}", timeout=cfg.llm.timeout_seconds
        )
        response.raise_for_status()
        return response.json()

    version = api("version")["version"]
    models = [m for m in api("ps")["models"] if m["name"] == cfg.llm.model]
    if len(models) != 1:
        raise RuntimeError("Configured model must be loaded for runtime provenance")
    model = models[0]
    details = model["details"]
    hardware = []
    smi = shutil.which("nvidia-smi")
    if smi:
        result = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        for name, mib, driver in csv.reader(
            result.stdout.splitlines(), skipinitialspace=True
        ):
            hardware.append(
                {"name": name, "memory_mib": int(mib), "driver_version": driver}
            )
    data = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "os": platform.system(),
        "ollama_version": version,
        "loaded_model": {
            k: model[k]
            for k in ("name", "digest", "size", "size_vram", "context_length")
        },
        "model_details": {
            k: details.get(k)
            for k in ("format", "family", "parameter_size", "quantization_level")
        },
        "nvidia_devices": hardware,
        "scope": "Live snapshot during the resumed frozen test sample; earlier runs have no independent runtime digest.",
    }
    destination = PROJECT_ROOT / cfg.paths.reports / "ollama_runtime.json"
    destination.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    snapshot(load_config(parser.parse_args().config))
