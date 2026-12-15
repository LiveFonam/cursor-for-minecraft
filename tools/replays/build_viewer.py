"""Build the 3D replay page: the template with one recording and its findings embedded.

    python3 build_viewer.py <recording.jsonl> <out.html> [--bot-name NAME] [--findings findings.html]
    python3 build_viewer.py --empty <out.html>        the viewer alone, opens recordings from disk
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv):
    template = (HERE / "viewer-template.html").read_text(encoding="utf-8")
    if argv[0] == "--empty":
        Path(argv[1]).write_text(template, encoding="utf-8")
        return
    rec, out = Path(argv[0]), Path(argv[1])
    bot_name = argv[argv.index("--bot-name") + 1] if "--bot-name" in argv else None
    findings = Path(argv[argv.index("--findings") + 1]).read_text(encoding="utf-8") if "--findings" in argv else ""
    lines = []
    for line in rec.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("type") == "meta" and bot_name:
            row["botName"] = bot_name
        lines.append(json.dumps(row, separators=(",", ":")))
    body = "\n".join(lines)
    assert "</script" not in body and "</script" not in findings
    page = template.replace("/*__REPLAY_JSONL__*/", body, 1).replace("/*__FINDINGS__*/", findings, 1)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({len(page) // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1:])
