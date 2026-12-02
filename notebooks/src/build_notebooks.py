"""Собирает .ipynb из notebooks/src/*.py (ячейки разделены «# %%»).

Запуск из корня репозитория: python notebooks/src/build_notebooks.py
lab4_00_data получает модули opt*.py ячейками %%writefile — дальше они едут в выводе ноутбука.
Строка «#HEAD» заменяется общим началом (_head.py): поиск модулей, клонирование кода ВКР.
"""
import json
import re
from pathlib import Path

SRC = Path(__file__).parent
DST = SRC.parent
ROOT = DST.parent
MODULES = ["optlab.py", "optstoch.py", "optstat.py"]
HEAD = (SRC / "_head.py").read_text(encoding="utf-8").rstrip("\n")


def cells_from(text: str):
    cells = []
    for chunk in re.split(r"^# %%", text, flags=re.M):
        if not chunk.strip():
            continue
        if chunk.startswith(" [markdown]"):
            body = chunk[len(" [markdown]"):].strip("\n")
            lines = [re.sub(r"^# ?", "", ln) for ln in body.splitlines()]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": chunk.strip("\n")})
    for c in cells:
        src = c["source"]
        c["source"] = [ln + "\n" for ln in src.split("\n")[:-1]] + [src.split("\n")[-1]]
    return cells


def source(name: str) -> str:
    """Текст ноутбука с подставленным началом и (для lab4_00) модулями."""
    text = (SRC / f"{name}.py").read_text(encoding="utf-8").replace("#HEAD", HEAD)
    if name == "lab4_00_data":
        first, rest = text.split("\n# %%\n", 1)
        kit = "".join(f"\n# %%\n%%writefile /kaggle/working/{m}\n" + (ROOT / m).read_text(encoding="utf-8").rstrip("\n") + "\n"
                      for m in MODULES)
        text = first + kit + "\n# %%\n" + rest
    return text


if __name__ == "__main__":
    for f in sorted(SRC.glob("lab4_*.py")):
        nb = {"cells": cells_from(source(f.stem)),
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        (DST / f"{f.stem}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        print("→", DST / f"{f.stem}.ipynb")
