"""
Caricamento dinamico dei filtri.

Ogni file ``*.py`` presente nelle cartelle ``filters/`` (filtri built-in) e
``plugins/`` (filtri esterni) viene importato; tutte le sottoclassi di
``Filter`` con un ``id`` valorizzato vengono registrate.

* I file il cui nome inizia con ``_`` vengono ignorati (es. ``_template.py``).
* Un plug-in che solleva un'eccezione all'import NON blocca il programma:
  l'errore viene raccolto in ``Registry.errors`` e mostrato all'utente.
* Un plug-in non può sovrascrivere un filtro con lo stesso ``id`` già
  registrato (si evita che un plug-in "sostituisca" di nascosto un filtro
  built-in, cosa che renderebbe un report non affidabile).
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
import traceback
from pathlib import Path

from .filter_base import Filter



def _category_key(cat: str) -> tuple:
    """Ordina le categorie per il numero iniziale («10. …» dopo «9. …»);
    quelle senza numero vanno in fondo, in ordine alfabetico."""
    num, dot, rest = cat.partition(".")
    if dot and num.strip().isdigit():
        return (0, int(num), rest.strip().lower())
    return (1, 0, cat.lower())


class Registry:
    def __init__(self, folders: list[Path]):
        self.folders = [Path(f) for f in folders]
        self.filters: dict[str, Filter] = {}
        self.errors: list[tuple[str, str]] = []      # (file, traceback)
        self.file_hashes: dict[str, str] = {}        # file -> sha256 (per il report)

    # ------------------------------------------------------------------
    def load(self) -> None:
        self.filters.clear()
        self.errors.clear()
        self.file_hashes.clear()
        for folder in self.folders:
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.py")):
                if path.name.startswith("_"):
                    continue
                self._load_file(path, folder.name)

    def _load_file(self, path: Path, group: str) -> None:
        module_name = f"_ie_{group}_{path.stem}"
        try:
            self.file_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            spec = importlib.util.spec_from_file_location(module_name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module          # ricarica pulita a ogni load()
            spec.loader.exec_module(module)
        except Exception:
            self.errors.append((str(path), traceback.format_exc()))
            return

        for _, obj in inspect.getmembers(module, inspect.isclass):
            if not issubclass(obj, Filter) or obj is Filter or not obj.id:
                continue
            if obj.__module__ != module_name:      # classi importate da altri moduli
                continue
            if obj.id in self.filters:
                self.errors.append((str(path), f"id duplicato '{obj.id}': già definito in "
                                                f"{self.filters[obj.id].source}. Filtro ignorato."))
                continue
            try:
                instance = obj()
                instance.source = str(path)
                self.filters[obj.id] = instance
            except Exception:
                self.errors.append((str(path), traceback.format_exc()))

    # ------------------------------------------------------------------
    def get(self, filter_id: str) -> Filter | None:
        return self.filters.get(filter_id)

    def by_category(self) -> dict[str, list[Filter]]:
        cats: dict[str, list[Filter]] = {}
        for f in self.filters.values():
            cats.setdefault(f.category, []).append(f)
        for lst in cats.values():
            lst.sort(key=lambda f: f.name.lower())
        return dict(sorted(cats.items(), key=lambda kv: _category_key(kv[0])))
