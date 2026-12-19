"""Read only official public metadata and vLLM documentation. Never request model files."""
import datetime as dt
import html
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "zai-org/GLM-4-32B-0414"
SOURCES = {
    "model": f"https://huggingface.co/api/models/{MODEL}?blobs=true",
    "docs": "https://docs.vllm.ai/en/v0.10.2/models/supported_models.html",
    "registry": "https://raw.githubusercontent.com/vllm-project/vllm/v0.10.2/vllm/model_executor/models/registry.py",
}


def main():
    report = dict(checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(), sources=SOURCES,
                  model_page=f"https://huggingface.co/{MODEL}", errors={},
                  disk="unknown until server access")
    pages = {}
    for label, url in SOURCES.items():
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                pages[label] = response.read().decode()
        except (urllib.error.URLError, OSError) as exc:
            report["errors"][label] = str(getattr(exc, "reason", exc))
    if "model" in pages:
        data = json.loads(pages["model"])
        if data["id"] != MODEL or not re.fullmatch("[0-9a-f]{40}", data["sha"]):
            raise ValueError("Unexpected model or revision")
        files = {item["rfilename"]: item["size"] for item in data["siblings"]}
        weights = {name: size for name, size in files.items()
                   if re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name)}
        report.update(revision=data["sha"], license=data.get("cardData", {}).get("license"),
                      architectures=data.get("config", {}).get("architectures", []),
                      weights=weights, weights_bytes=sum(weights.values()) if weights else None,
                      repository_bytes=sum(files.values()))
    if "docs" in pages:
        rows = re.findall(r"<tr\b.*?</tr>", pages["docs"], re.S)
        report["vllm_glm_rows"] = [" ".join(html.unescape(re.sub("<[^>]*>", " ", row)).split())
                                   for row in rows if re.search("Glm4ForCausalLM|GLM-4-32B-0414", row, re.I)]
    if "registry" in pages:
        report["registry_matches"] = [s.strip() for s in pages["registry"].splitlines()
                                      if "Glm4ForCausalLM" in s]
    out = Path(__file__).resolve().parents[3] / "results/scoring_reports/a3_metadata.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["errors"]) or not all(report.get(k) for k in (
        "license", "architectures", "weights_bytes", "vllm_glm_rows", "registry_matches")))


if __name__ == "__main__":
    sys.exit(main())
