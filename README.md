# aircraft_com_scrp

Scrapes aircraft listing pages from aircraft.com, downloads listing images, and runs AI watermark removal on the downloaded media.

## What this project does

1. `scrape_aircraft.py` fetches and parses a listing page.
2. It saves:
   - `data.json` (listing specs + source image URLs)
   - downloaded images in `output/<registration_or_title>/`
3. `run_pipeline.py` then calls the local `remove_watermark.py` cleaner to produce outputs in:
   - `output/<registration_or_title>/clean/`

## Repository layout

- `scrape_aircraft.py` — listing scraper + image downloader
- `run_pipeline.py` — end-to-end orchestrator (scrape -> clean)
- `remove_watermark.py` — local AI watermark cleaner (LaMa ONNX + corner detection)

## Setup

This repo uses Pipenv.

```bash
pipenv install
```

## Usage

### Run full pipeline (recommended)

```bash
pipenv run python run_pipeline.py "https://www.aircraft.com/aircraft/<listing-id>"
```

This runs both steps and writes cleaned files under `output/<...>/clean/`.

### Run scraper only

```bash
pipenv run python scrape_aircraft.py "https://www.aircraft.com/aircraft/<listing-id>"
```

### Run watermark remover directly

```bash
pipenv run python remove_watermark.py <input_path> --output <output_path>
```

Where:
- `<input_path>` can be a single file or folder
- `<output_path>` can be a file path or output directory
- if `--output` is omitted, images are modified in place

## Output

Example output structure:

```text
output/
  C-FXOO/
    data.json
    001.jpg
    002.jpg
    ...
    clean/
      001.jpg
      002.jpg
      ...
```

## Notes

- The pipeline relies on scraper log output containing `Data saved to .../data.json`.
- `output/` is gitignored and treated as runtime artifact data.
