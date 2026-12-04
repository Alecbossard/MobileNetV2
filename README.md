# Catalog consistency with MobileNetV2

This project ranks product listings by the likelihood that their photo, English title and structured attributes disagree. A fixed review budget models the work of a catalog reviewer who can inspect 5% of a batch. The project demonstrates dataset design, multimodal learning, statistical evaluation and local serving for the product-catalog track described in [Amazon Applied Scientist internship 10596377](https://www.amazon.jobs/en/jobs/10596377).

The original CIFAR-100 script remains available as `python train.py`. Both entry points use the same ImageNet-initialized MobileNetV2 backbone factory. Catalog training freezes the image encoder and compares small heads on cached image embeddings.

## Reproduce the ABO run

Use Python 3.12. The reference run used a Windows CPU. Start from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-catalog.txt
.\.venv\Scripts\python.exe -m catalog.data --root data/catalog --pairs 360 --seed 42 --workers 24
.\.venv\Scripts\python.exe -m catalog.train --root data/catalog --output models/catalog --seed 371831 --epochs 18 --batch-size 48
.\.venv\Scripts\python.exe -m catalog.benchmark --root data/catalog --bundle models/catalog --output results --freeze
.\.venv\Scripts\python.exe -m catalog.benchmark --root data/catalog --bundle models/catalog --output results
.\.venv\Scripts\python.exe -m pytest -q
```

On Linux or macOS, use `python3.12 -m venv .venv` and `./.venv/bin/python` in the same commands. The first run downloads public ABO metadata and selected catalog images, and Keras downloads the ImageNet weights. The manifest, raw inputs, features and per-row scores stay under `data/catalog/`. The trained heads and fitted transforms stay under `models/catalog/`. Git ignores both directories.

The trainer preserves completed bundles. For a fresh repeat in the same checkout, change `--output models/catalog` to `--output models/catalog-repeat` in the training command and use that path for the benchmark and API `--bundle` arguments.

The data command groups possible variants before partitioning, pairs colors within a product type, and retains the original listings alongside controlled image swaps and color edits. The training command fits the title vocabulary and structured attribute encoder on training rows. Three single-source models, concatenation, learned masked fusion and three retrained two-source ablations use the same family splits. The validation ranking selects the serving model. The first benchmark command records the test rules and validation decision; the second evaluates the held-out families, including missing-input scenarios and paired family intervals.

## Try the local API

Run this in one terminal.

```powershell
.\.venv\Scripts\python.exe -m catalog.api --bundle models/catalog --host 127.0.0.1 --port 8000
```

Run the demo in a second terminal. It sends real ABO examples, including requests with missing inputs, and saves loopback HTTP latency measurements for batches of 1, 8 and 16.

```powershell
.\.venv\Scripts\python.exe -m catalog.demo --root data/catalog --url http://127.0.0.1:8000 --batch-sizes 1 8 16 --repetitions 30 --output results/api_demo.json
```

`POST /score` accepts a JSON `listings` array with 1 to 32 entries. Supply a unique `id` and at least one of `title`, `attributes` (string-to-string mapping) and `image_base64` (JPEG, PNG or WebP). Recognized structured fields are `product_type`, `brand`, `color` and `material`. The response contains the selected model and the inputs sorted by decreasing score, with ascending ID resolving ties. `GET /health` reports the loaded model and `/docs` shows the request schema.

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/score -Method Post -ContentType 'application/json' -Body '{"listings":[{"id":"example","title":"Blue ceramic mug","attributes":{"product_type":"mug","color":"blue","material":"ceramic"}}]}'
```

## Results and sources

- [Technical report](TECHNICAL_REPORT.md)
- [Benchmark by model, corruption and missing input](results/benchmark.json)
- [Frozen benchmark protocol](results/protocol.json)
- [Live API demo and latency](results/api_demo.json)
- [Amazon Berkeley Objects dataset and citation](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)

## CIFAR-100 entry point

```powershell
.\.venv\Scripts\python.exe train.py
```

`train.py` downloads CIFAR-100 on its first run and trains a classification head over the frozen backbone before selective fine-tuning. The script reports evaluation on the configured 1,000-image proxy test set and saves models under `models/`.

## Author

**Alec Bossard**, engineering student in Robotics and Interactive Systems at UPSSITECH, University of Toulouse. [LinkedIn](https://www.linkedin.com/in/alec-bossard/)
