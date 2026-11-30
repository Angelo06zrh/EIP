"""
Catena di filtri (pipeline) non distruttiva.

L'immagine originale non viene mai modificata: il risultato è sempre
ricalcolato applicando in ordine i passi abilitati. I risultati intermedi
sono messi in cache, quindi modificando il passo k vengono ricalcolati solo
i passi da k in poi.

La pipeline si salva in JSON (file di progetto) insieme all'hash SHA-256
dell'originale: lo stesso progetto applicato allo stesso file produce lo
stesso risultato -> ripetibilità del trattamento, requisito chiave in ambito
forense.
"""
from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .region import apply_in_region, normalize_region
from .registry import Registry

PROJECT_FORMAT = 1


@dataclass
class Step:
    filter_id: str
    params: dict[str, Any]
    enabled: bool = True
    region: dict | None = None      # area di applicazione (None = tutta l'immagine)
    uid: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def signature(self) -> str:
        return json.dumps([self.filter_id, self.params, self.enabled, self.region], sort_keys=True)


@dataclass
class StepResult:
    step: Step
    seconds: float
    error: str | None = None


class Pipeline:
    def __init__(self, registry: Registry):
        self.registry = registry
        self.steps: list[Step] = []
        self._cache: list[tuple[str, np.ndarray, str | None]] = []   # (firma cumulativa, output, errore)
        self.last_results: list[StepResult] = []
        self._lock = threading.Lock()      # la GUI elabora in un thread separato

    # --- modifica della catena ----------------------------------------
    def add(self, filter_id: str, params: dict | None = None) -> Step:
        f = self.registry.get(filter_id)
        if f is None:
            raise KeyError(f"Filtro sconosciuto: {filter_id}")
        step = Step(filter_id, f.normalize_params(params))
        self.steps.append(step)
        return step

    def remove(self, index: int) -> None:
        del self.steps[index]

    def move(self, index: int, delta: int) -> int:
        j = index + delta
        if 0 <= j < len(self.steps):
            self.steps[index], self.steps[j] = self.steps[j], self.steps[index]
            return j
        return index

    def clear(self) -> None:
        self.steps.clear()
        self._cache.clear()

    def invalidate(self) -> None:
        self._cache.clear()

    # --- esecuzione ----------------------------------------------------
    def snapshot(self) -> list[Step]:
        """Copia dei passi, da passare a process() quando si elabora in un altro thread."""
        return copy.deepcopy(self.steps)

    def process(self, original: np.ndarray, steps: list[Step] | None = None) -> np.ndarray:
        """Applica in ordine i passi (default: quelli correnti) all'originale."""
        return self.process_with_results(original, steps)[0]

    def process_with_results(self, original: np.ndarray, steps: list[Step] | None = None
                             ) -> tuple[np.ndarray, list[StepResult]]:
        """Come process(), ma restituisce anche gli esiti di QUESTA elaborazione:
        last_results può essere sostituito da un'altra elaborazione in un altro thread."""
        with self._lock:
            # copia: gli esiti devono descrivere i passi come erano al momento dell'esecuzione
            run_steps = copy.deepcopy(self.steps if steps is None else steps)
            img, results = self._process(original, run_steps)
            self.last_results = results
            return img, results

    def _process(self, original: np.ndarray, steps: list[Step]) -> tuple[np.ndarray, list[StepResult]]:
        img = original
        sig = f"orig:{id(original)}"
        results: list[StepResult] = []
        for i, step in enumerate(steps):
            sig = sig + "|" + step.signature()
            if i < len(self._cache) and self._cache[i][0] == sig:
                _, img, error = self._cache[i]           # anche l'errore resta memorizzato
                results.append(StepResult(step, 0.0, error))
                continue
            del self._cache[i:]                      # cache non più valida da qui
            t0 = time.perf_counter()
            error = None
            if step.enabled:
                f = self.registry.get(step.filter_id)
                if f is None:
                    error = "filtro non disponibile (plug-in mancante?)"
                else:
                    try:
                        if step.region:
                            img = apply_in_region(f, img, step.params, step.region)
                        else:
                            img = f.run(img, step.params)
                    except Exception as exc:        # un filtro difettoso non blocca tutto
                        error = f"{type(exc).__name__}: {exc}"
            results.append(StepResult(step, time.perf_counter() - t0, error))
            self._cache.append((sig, img, error))
        return img, results

    # --- persistenza ---------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": PROJECT_FORMAT,
            "steps": [
                {"filter": s.filter_id, "params": s.params, "enabled": s.enabled,
                 **({"region": s.region} if s.region else {})}
                for s in self.steps
            ],
        }

    def load_dict(self, data: dict) -> list[str]:
        """Carica i passi da un dizionario. Restituisce una lista di avvisi."""
        warnings = []
        self.clear()
        for raw in data.get("steps", []):
            fid = raw.get("filter")
            f = self.registry.get(fid)
            params = copy.deepcopy(raw.get("params", {}))
            if f is None:
                warnings.append(f"Filtro '{fid}' non disponibile: il passo è mantenuto "
                                f"ma non verrà eseguito.")
            else:
                params = f.normalize_params(params)
            region = normalize_region(raw.get("region"))
            if region and f is not None and f.whole_image:
                warnings.append(f"«{f.name}» agisce sempre sull'intera immagine: l'area "
                                "salvata nel progetto per questo passo è stata ignorata.")
                region = None
            self.steps.append(Step(fid, params, bool(raw.get("enabled", True)), region))
        return warnings
