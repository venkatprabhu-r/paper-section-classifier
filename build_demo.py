"""Build the standalone, network-free demo from its browser source and fitted model."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    template = (ROOT / "web" / "template.html").read_text(encoding="utf-8")
    model = json.loads((ROOT / "models" / "section.json").read_bytes())
    weights = json.dumps(model, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    # Keep model strings inert inside the embedded JSON script element.
    weights = weights.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    logic = (ROOT / "web" / "inference.js").read_text(encoding="utf-8")
    assert template.count("%%MODEL%%") == 1 and template.count("%%LOGIC%%") == 1
    return template.replace("%%LOGIC%%", logic).replace("%%MODEL%%", weights).encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if demo.html is stale")
    args = parser.parse_args()
    page = ROOT / "demo.html"
    content = build()
    if args.check:
        if page.read_bytes() != content:
            raise SystemExit("Rebuild demo.html using python build_demo.py")
    else:
        page.write_bytes(content)
    print(f"{page.name} is up to date.")
