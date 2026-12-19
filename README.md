# Anomaly Detection

## Rulare în Zed (celule `# %%`)

1. Instalează dependențele (o singură dată):

   ```sh
   uv sync
   ```

2. Deschide în Zed **rădăcina proiectului** (folderul care conține `pyproject.toml`), ca să funcționeze căile relative către fișierele `.mat` și `.txt`.

3. Deschide un exercițiu din `src/anomaly_detection/lab6/`, de exemplu `ex1.py`.

4. Kernelul Python este preluat din `.venv` (are `ipykernel` instalat). Dacă nu apare automat:
   - rulează `repl: refresh kernelspecs` și apoi `repl: sessions`;
   - sau `repl: restart` / selectează kernelul `.venv` din bara din dreapta-sus.

5. Rulează celulele de sus în jos cu `Ctrl+Shift+Enter` (comanda `repl: run`).

Comenzi utile:
- `repl: clear outputs` – șterge rezultatele afișate;
- `repl: restart` – repornește kernelul;
- `repl: interrupt` – oprește o celulă care rulează prea mult.

## Rulare din terminal

Exercițiile pot rula în continuare și ca script:

```sh
uv run python -m anomaly_detection.lab6 --ex 1
```

Sau toate exercițiile din laboratorul 6:

```sh
uv run python -m anomaly_detection.lab6
```
