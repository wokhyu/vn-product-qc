"""Đóng gói report/ thành report_overleaf.zip để upload lên Overleaf (New Project > Upload Project).

    python tools/package_report.py
"""
from __future__ import annotations

import zipfile

from common import ROOT

SKIP = {".aux", ".log", ".out", ".toc", ".bbl", ".blg", ".fls", ".fdb_latexmk", ".synctex.gz", ".xdv"}


def main():
    src = ROOT / "report"
    out = ROOT / "report_overleaf.zip"
    used = set()
    tex = "\n".join(p.read_text(encoding="utf-8") for p in src.rglob("*.tex"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_dir() or p.suffix in SKIP:
                continue
            rel = p.relative_to(src)
            # Chỉ đưa hình thực sự được dùng, để file zip nhỏ
            if rel.parts[0] == "figures" and p.name not in tex:
                continue
            z.write(p, rel.as_posix())
            used.add(rel.as_posix())
    print(f"{len(used)} file -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
