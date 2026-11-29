"""Controlli dei parametri di un filtro, generati da ``Filter.params``.

Usato dalle sezioni che hanno una propria catena (es. Video). Si comporta come il
pannello dei parametri dell'enhancement: cursore + casella per i numeri, casella di
spunta per i booleani, menu a tendina per le scelte.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def build_param_form(parent, flt, values: dict, on_change, wrap: int = 280) -> None:
    """Crea in `parent` un controllo per ogni parametro di `flt`.

    `values` (i parametri del passo) viene aggiornato a ogni modifica, dopo la quale
    si chiama on_change()."""
    if not flt.params:
        ttk.Label(parent, text="(nessun parametro)").pack(anchor="w")
    for p in flt.params:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        value = values.get(p.name, p.default)

        def commit(var, param=p):
            try:
                v = param.coerce(var.get())
            except (tk.TclError, ValueError):
                return
            if values.get(param.name) != v:
                values[param.name] = v
                on_change()

        if p.kind in ("int", "float"):
            ttk.Label(row, text=p.label).pack(anchor="w")
            var = tk.DoubleVar(value=value) if p.kind == "float" else tk.IntVar(value=value)
            inner = ttk.Frame(row)
            inner.pack(fill="x")
            step = p.step or (1 if p.kind == "int" else 0.01)

            def on_scale(raw, var=var, param=p, st=step):
                snapped = round(round(float(raw) / st) * st, 6)
                var.set(int(snapped) if param.kind == "int" else snapped)
                commit(var, param)

            scale = ttk.Scale(inner, from_=p.min, to=p.max, value=value, command=on_scale)
            scale.pack(side="left", fill="x", expand=True)
            spin = ttk.Spinbox(inner, from_=p.min, to=p.max, increment=step, textvariable=var, width=8,
                               command=lambda s=scale, v=var, param=p: (s.set(v.get()), commit(v, param)))
            spin.pack(side="right", padx=(4, 0))
            spin.bind("<Return>", lambda e, s=scale, v=var, param=p: (s.set(v.get()), commit(v, param)))
            spin.bind("<FocusOut>", lambda e, v=var, param=p: commit(v, param))
        elif p.kind == "bool":
            var = tk.BooleanVar(value=value)
            ttk.Checkbutton(row, text=p.label, variable=var,
                            command=lambda v=var, param=p: commit(v, param)).pack(anchor="w")
        else:
            ttk.Label(row, text=p.label).pack(anchor="w")
            var = tk.StringVar(value=value)
            cb = ttk.Combobox(row, values=list(p.choices), textvariable=var, state="readonly")
            cb.pack(fill="x")
            cb.bind("<<ComboboxSelected>>", lambda e, v=var, param=p: commit(v, param))
        if p.help:
            ttk.Label(row, text=p.help, foreground="#777", wraplength=wrap).pack(anchor="w")
