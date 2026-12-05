# Catalog consistency with MobileNetV2

This project ranks product listings by the likelihood that their photo, English title and structured attributes disagree. A fixed review budget models the work of a catalog reviewer who can inspect 5% of a batch. The project demonstrates dataset design, multimodal learning, statistical evaluation and local serving for the product-catalog track described in [Amazon Applied Scientist internship 10596377](https://www.amazon.jobs/en/jobs/10596377).

The original CIFAR-100 script remains available as `python train.py`. Both entry points use the same ImageNet-initialized MobileNetV2 backbone factory. Catalog training freezes the image encoder and compares small heads on cached image embeddings.

## Preproduction deployment

The preproduction study reuses the selected concatenation checkpoint from `c5cc738`. The two releases verify and copy the same scoring files, and have different CPU thread profiles and release fingerprints. On the measured Windows host, the replicas bind to `127.0.0.1:8101` and `127.0.0.1:8102`. Each exposes `/health`, `/ready`, `/version` and `/metrics`, and includes release and replica headers on scores. The open-loop driver uses both private endpoints and can fall back to a ready peer.

From the preproduction worktree, use the reference checkout beside it as the source of the ignored ABO data and trained bundle. Install the preproduction dependencies into that checkout's Python 3.12 environment. The ABO procedure below describes how to build those inputs if they are missing.

```powershell
$catalogPython = '..\mobilr\.venv\Scripts\python.exe'
$catalogSource = (Resolve-Path '..\mobilr\data\catalog').Path
$catalogBundle = (Resolve-Path '..\mobilr\models\catalog').Path
& $catalogPython -m pip install -r requirements-preprod.txt
& $catalogPython -m preprod.deploy prepare --source $catalogBundle
& $catalogPython -m preprod.deploy start --replica a --release v1
& $catalogPython -m preprod.deploy start --replica b --release v1
& $catalogPython -m preprod.deploy status
Invoke-RestMethod http://127.0.0.1:8101/version
Invoke-RestMethod http://127.0.0.1:8102/metrics
& $catalogPython -m preprod.parity freeze --source $catalogBundle --data $catalogSource
& $catalogPython -m preprod.parity check --replica a --release v1
& $catalogPython -m preprod.parity check --replica b --release v1
```

The parity fixture contains six ABO examples, including a missing-input case for each modality. It requires identical ranks and an absolute score tolerance of `1e-6`. Freeze it once per deployment state. Reuse it for subsequent checks, including after rollback.

The prepare command checks the source artifacts against the checked-in ABO protocol. For a separately reproduced training run, pass its own frozen ABO protocol with `--original-protocol` and use a fresh deployment state. Its hashes and results belong to that run.

Replace one replica at a time, checking readiness before moving to the peer. These commands exercise the version change and rollback on A while B remains available.

```powershell
& $catalogPython -m preprod.deploy stop --replica a
& $catalogPython -m preprod.deploy start --replica a --release v2
Invoke-RestMethod http://127.0.0.1:8101/ready
& $catalogPython -m preprod.deploy stop --replica a
& $catalogPython -m preprod.deploy start --replica a --release v1
& $catalogPython -m preprod.deploy status
```

To shut down the lab, run `& $catalogPython -m preprod.deploy stop --replica a` and repeat for B. The stop command verifies ownership before terminating a process. Release files and operational logs are under `data/preprod/deployment/`.

### Replay the load campaign

Execute the stages in order on an otherwise quiet host with both replicas at `v1`. The pilot runs short rate steps. The freeze command records the measured workload and the selected operating objectives. The soak runs for just over 30 minutes. Reserve additional time for the single and dual capacity steps, the outage and the version rehearsal.

Run `& $catalogPython -m preprod.campaign calibrate` to compare scheduler wake-up lag without scoring traffic. The published diagnostics include the interrupted initial soak and the calibration that preceded the full repeat.

```powershell
& $catalogPython -m preprod.campaign pilot --abo $catalogSource
& $catalogPython -m preprod.campaign freeze --abo $catalogSource --soak-rate 3 --capacity-rates 2 3 4 6 8 12 --resilience-rate 2 --rationale 'The two-worker pilot had full success at 2 and 6 requests/s, but p95 rose from around 400 to 700 ms and top stages timed out. Use 3 requests/s for the soak and a 600 ms p95 target, with 2 requests/s during replica replacements to reserve single-worker headroom. Exclude first-use Windows CPU-counter setup from measured time.'
foreach ($catalogStage in @('soak', 'capacity', 'fault', 'rollout', 'finalize')) {
    & $catalogPython -m preprod.campaign $catalogStage --abo $catalogSource
    if ($LASTEXITCODE -ne 0) { throw "Campaign stage failed: $catalogStage" }
}
```

In a checkout with the recorded results, add `--output results/preprod/replay --raw data/preprod/charge-replay` to **each** campaign invocation for a new run. Compact measurements and the evidence inventory are in `results/preprod/charge/`. The request, health/event and resource streams are in `data/preprod/charge/` as compressed JSON lines. Both use the same per-stage names.

With the replicas back on `v1`, run this short demo against A. It shows the live ranking of real ABO rows and includes missing inputs.

```powershell
& $catalogPython -m catalog.demo --root $catalogSource --url http://127.0.0.1:8101 --batch-sizes 1 8 --repetitions 5 --output results/preproduction/deployment_demo.json
```

### Reproduce the blind review pilot

```powershell
& $catalogPython -m preprod.pilot prepare --reference $catalogSource --bundle $catalogBundle
Invoke-Item data/pilot/review/index.html
```

The local review page shows photos, titles and attributes. It exports a CSV with verdicts and notes. Save annotations before scoring the frozen queue. The preparation retains provenance and synthetic-label flags under `data/pilot/private/`, separate from the review page. An exploratory visual review is recorded in `results/pilot/visual_annotations.csv`.

For a new review after the packet is frozen, add a fresh `--root data/pilot-replay` to each pilot command and open the review page under that root. The default packet remains available for submitting and evaluating human verdicts against the frozen rankings.

```powershell
& $catalogPython -m preprod.pilot score --reference $catalogSource --bundle $catalogBundle
& $catalogPython -m preprod.pilot adjudicate --annotations results/pilot/visual_annotations.csv --reviewer model_assisted --annotator 'Codex blind visual inspection of six ABO contact sheets (nonhuman exploratory review)'
```

For a human adjudication, run the last command with the reviewer-exported CSV, `--reviewer human` and the reviewer's name or local identifier.

### Run the checks and the CIFAR-100 smoke

```powershell
$env:CATALOG_DATA_DIR = $catalogSource
$env:CATALOG_MODEL_DIR = $catalogBundle
& $catalogPython -m pytest -q
& $catalogPython train.py --smoke
& $catalogPython -c "import tensorflow as tf; from image_backbone import preprocess_input; model = tf.keras.models.load_model('models/cifar-smoke/mobilenetv2_cifar100_final.h5', custom_objects={'preprocess_input': preprocess_input}, compile=False); assert model.output_shape == (None, 100)"
```

The [preproduction report](PREPRODUCTION_REPORT.md) records the test setup, resource usage and limitations. The [ABO model report](TECHNICAL_REPORT.md) covers the original training and benchmark.

## Reproduce the ABO run

Use Python 3.12. The reference run used a Windows CPU. Start from the repository root in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-catalog.txt
.\.venv\Scripts\python.exe -m catalog.data --root data/catalog --pairs 360 --seed 42 --workers 24
.\.venv\Scripts\python.exe -m catalog.train --root data/catalog --output models/catalog --seed 371831 --epochs 18 --batch-size 48
.\.venv\Scripts\python.exe -m catalog.benchmark --root data/catalog --bundle models/catalog --output results --freeze
.\.venv\Scripts\python.exe -m catalog.benchmark --root data/catalog --bundle models/catalog --output results
.\.venv\Scripts\python.exe -m pytest -q tests/test_api.py tests/test_data.py tests/test_fusion.py tests/test_metrics.py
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

`train.py` downloads CIFAR-100 on its first run and trains a classification head over the frozen backbone before selective fine-tuning. The script reports evaluation on the configured 1,000-image proxy test set and saves models under `models/`. Use `python train.py --smoke` to run a real CIFAR-100 batch through both stages and evaluation. Smoke artifacts are isolated in `models/cifar-smoke/`.

## Author

**Alec Bossard**, engineering student in Robotics and Interactive Systems at UPSSITECH, University of Toulouse. [LinkedIn](https://www.linkedin.com/in/alec-bossard/)
