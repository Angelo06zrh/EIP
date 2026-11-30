# Documentazione PDF

`Documentazione_EIP.pdf` si genera con `build_pdf.py`, dalla cartella del progetto:

```
pip install reportlab
python docs/build_pdf.py . docs/assets Documentazione_EIP.pdf
```

Solo Windows: usa i font Segoe UI e Consolas di sistema.

Quando si aggiunge un test, la sua descrizione va inserita in `tdesc` dentro `build_pdf.py`.

Le immagini sono in `assets/`. Per rifarle (serve anche `matplotlib`):

- `make_assets.py <progetto> <cartella>`: figure, tabella chi-quadro e schermate;
- `make_screens.py <progetto> <cartella>`: solo le schermate (apre la finestra di EIP e cattura lo schermo).
