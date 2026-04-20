from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEM_ROOT = REPO_ROOT / "my_traffic_system"
THESIS_PATH = SYSTEM_ROOT / "本科毕业论文_按设计论文范例模板版.md"
OUTPUT_DIR = SYSTEM_ROOT / "thesis_figures"
SOURCE_DIR = OUTPUT_DIR / "_mermaid_src"


def normalize_caption(caption: str, index: int) -> tuple[str, str]:
    match = re.match(r"图\s*(\d+)\.(\d+)\s*(.+)", caption.strip())
    if not match:
        figure_id = f"figure_{index:02d}"
        return figure_id, caption.strip() or figure_id
    chapter, order, title = match.groups()
    figure_id = f"figure_{chapter}_{order}"
    return figure_id, f"图 {chapter}.{order} {title.strip()}"


def extract_blocks(text: str) -> list[tuple[str, str]]:
    parts = text.split("```mermaid\n")
    blocks: list[tuple[str, str]] = []
    for index, part in enumerate(parts[1:], start=1):
        if "\n```" not in part:
            continue
        body, rest = part.split("\n```", 1)
        rest_lines = [line.strip() for line in rest.strip().splitlines() if line.strip()]
        caption = next((line for line in rest_lines if line.startswith("图 ")), f"图 {index}")
        blocks.append((body.strip() + "\n", caption))
    return blocks


def main() -> None:
    text = THESIS_PATH.read_text(encoding="utf-8")
    blocks = extract_blocks(text)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    manifest_lines = ["# 论文 Mermaid 图导出清单", ""]
    for index, (body, caption) in enumerate(blocks, start=1):
        figure_id, normalized_caption = normalize_caption(caption, index)
        mmd_path = SOURCE_DIR / f"{figure_id}.mmd"
        png_path = OUTPUT_DIR / f"{figure_id}.png"
        mmd_path.write_text(body, encoding="utf-8")
        manifest_lines.append(f"- `{png_path.name}` -> {normalized_caption}")

    (OUTPUT_DIR / "README.md").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Prepared {len(blocks)} Mermaid source files in {SOURCE_DIR}")
    print(f"Target PNG directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
