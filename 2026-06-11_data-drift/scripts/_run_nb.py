#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Executa um notebook com nbclient e grava o erro exato (se houver)."""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

nb_path = Path(sys.argv[1])
log_path = Path(__file__).resolve().parent.parent / "outputs" / (nb_path.stem + "_runlog.txt")

nb = nbformat.read(nb_path, as_version=4)
client = NotebookClient(
    nb,
    timeout=1200,
    kernel_name="python3",
    resources={"metadata": {"path": str(nb_path.parent)}},
)

try:
    client.execute()
    nbformat.write(nb, nb_path)
    log_path.write_text("OK\n", encoding="utf-8")
    print("OK")
except CellExecutionError as exc:
    # Salva o notebook parcialmente executado para inspecao.
    nbformat.write(nb, nb_path)
    msg = [f"CELL EXECUTION ERROR in {nb_path.name}", "=" * 60, str(exc)]
    log_path.write_text("\n".join(msg), encoding="utf-8")
    print("ERROR")
    sys.exit(2)
except Exception as exc:  # noqa: BLE001
    import traceback

    log_path.write_text(
        f"OTHER ERROR in {nb_path.name}:\n{traceback.format_exc()}", encoding="utf-8"
    )
    print("ERROR")
    sys.exit(3)
