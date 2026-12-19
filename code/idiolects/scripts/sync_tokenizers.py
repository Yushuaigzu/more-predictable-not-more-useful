"""Copy small tokenizer artifacts from authorized caches and verify upstream hashes."""
import argparse
import json
from pathlib import Path

from prepare_models import CACHED_NAMES, checksum
from remote import connect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info-file", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--models", default="M1,M2,M3,M4,M5,M6,S")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "results/operations/hf_model_artifacts.json").read_text())
    runtime_path = root / "results/operations/model_runtime.json"
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    base = "/path/to"
    client = connect(args.info_file, args.port)
    sftp = client.open_sftp()
    try:
        for mid in args.models.split(","):
            dest = root / "data/tokenizers" / mid
            dest.mkdir(parents=True, exist_ok=True)
            m = manifest[mid]
            artifacts = []
            for a in m["siblings"]:
                name = a["rfilename"]
                if "/" in name or not (name in {"config.json", "params.json", "merges.txt", "vocab.json", "tekken.json"}
                                          or name.startswith(("tokenizer", "special_tokens", "added_tokens", "chat_template"))):
                    continue
                target = dest / name
                if not target.exists() or not checksum(target, a):
                    candidates = [f"{base}/machine_idiolects_acl2027/models/{mid}/{name}"]
                    if mid in CACHED_NAMES:
                        candidates.append(f"{base}/cached_models/models/{CACHED_NAMES[mid]}/{name}")
                    for candidate in candidates:
                        try:
                            sftp.get(candidate, str(target) + ".part")
                            if not checksum(Path(str(target) + ".part"), a):
                                raise ValueError(f"Tokenizer hash mismatch: {mid}/{name}")
                            Path(str(target) + ".part").replace(target)
                            break
                        except FileNotFoundError:
                            continue
                    else:
                        raise FileNotFoundError(f"Tokenizer file not prepared: {mid}/{name}")
                artifacts.append(name)
            (dest / "VERIFIED.json").write_text(json.dumps(dict(hf_id=m["hf_id"], revision=m["revision"], files=artifacts)))
            runtime.setdefault(mid, {})["local_path"] = str(dest)
            print(mid, "tokenizer verified", flush=True)
    finally:
        sftp.close()
        client.close()
    runtime["X1"] = {**runtime.get("X1", {}), "local_path": str(root / "data/tokenizers/M1")}
    runtime_path.write_text(json.dumps(runtime, indent=2) + "\n")


if __name__ == "__main__":
    main()
