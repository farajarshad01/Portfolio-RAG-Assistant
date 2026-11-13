"""Clone (or update) the public repos listed in config/sources.yaml into ./repos."""
import subprocess
import sys
from pathlib import Path

import yaml


def main(dest: str = "repos", sources: str = "config/sources.yaml") -> int:
    cfg = yaml.safe_load(Path(sources).read_text(encoding="utf-8"))
    Path(dest).mkdir(exist_ok=True)
    for r in cfg["repos"]:
        target = Path(dest) / r["repo"]
        url = f"https://github.com/{cfg['github_user']}/{r['repo']}.git"
        if target.exists():
            cmd = ["git", "-C", str(target), "pull", "--ff-only"]
        else:
            cmd = ["git", "clone", "--depth", "1", "--branch", r["branch"], url, str(target)]
        print("$", " ".join(cmd))
        if subprocess.run(cmd).returncode != 0:
            print(f"failed: {r['repo']}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
