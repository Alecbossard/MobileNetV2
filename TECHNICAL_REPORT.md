# Catalog consistency on a held-out ABO subset

## Data and protocol

The run used the 16 public Amazon Berkeley Objects listing shards and the image index, then fetched 1,688 candidate thumbnails. Seed 42 selected 360 reciprocal color-variant pairs from 12 ABO product types. The 720 original listings used 645 distinct main photos. The 2,160 resulting rows were partitioned into 1,296 training rows from 135 families, 432 validation rows from 44 families, and 432 test rows from 45 families. A second preparation run reproduced the manifest byte for byte. `data/catalog/preparation.json` records source hashes and selection criteria. [ABO dataset](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)

Pairs share brand, product type, material and a color-masked title template. The original title and color attribute agree, and the two photos pass a coarse foreground color-distance screen. Family components join title and model matches, shared ABO identifiers and exact or near-duplicate candidate main photos. The family assignment precedes label generation. Each original yields a clean row, a reciprocal same-family photo swap and a reciprocal color-attribute edit. The input marginals of each source are therefore matched across labels. The split check recomputes image fingerprints and checks donor membership.

Manual inspection of six seeded validation families covered 18 rows. All six triplets showed the intended color discrepancy, including a pink-to-black handbag swap and a beige-to-blue mattress protector swap. The black storage-box photo shows one box while the pink donor shows three, although both titles describe a three-pack. Phone-screen colors, lighting and framing also vary. The clean rows inherit ABO metadata, and the edited labels describe generated discrepancies.

## Models and selection

The image encoder uses frozen ImageNet MobileNetV2 with global average pooling at 128 pixels. The image branch combines 64 train-fitted PCA components of log-pooled activations with 16 HSV bins. The title uses word unigram and bigram TF-IDF, and the attributes use categorical indicators. Titles, attributes, PCA and image standardization are fitted using training rows. The raw image cache is keyed by content. Heads receive an explicit presence mask and train with additional copies for 30% of training rows, each hiding one modality.

Both fusion heads project each source before the classifier. The custom Keras layer learns softmax weights from the projections and mask. It assigns zero weight to missing inputs and concatenates the weighted projections so the classifier can use interactions. Checkpoints use validation loss. The serving model was chosen by validation recall under the review budget, then average precision, then fewer sources and declaration order. The protocol and model hashes were recorded before test scoring.

## Results

The queue has `floor(0.05 × 432) = 21` slots and the test set contains 288 synthetic positives. Thus the maximum recall is 7.29%, and a random queue has 4.86% expected recall. Each missing-input column masks that source on every test row. Retrained ablations have the named input removed during training and scoring.

| Model | Validation recall | Validation AP | Test recall | No image | No title | No attributes |
|---|---:|---:|---:|---:|---:|---:|
| Image | 4.86% | 66.68% | 4.86% | 3.47% | 4.86% | 4.86% |
| Title | 4.86% | 66.67% | 5.21% | 5.21% | 3.47% | 5.21% |
| Attributes | 4.86% | 66.67% | 4.86% | 4.86% | 4.86% | 3.47% |
| **Concatenation** | **7.29%** | **92.30%** | **7.29%** | **5.21%** | **7.29%** | **5.56%** |
| Learned fusion | 7.29% | 87.60% | 7.29% | 4.51% | 6.94% | 4.86% |
| Learned, drop image | 5.56% | 66.85% | 4.86% | 4.86% | 4.86% | 4.86% |
| Learned, drop title | 6.94% | 80.45% | 7.29% | 4.86% | 7.29% | 4.86% |
| Learned, drop attributes | 4.86% | 66.72% | 5.21% | 5.21% | 4.86% | 5.21% |

Concatenation and learned fusion each flagged 21 positives in 21 reviews, with 12 of 144 photo swaps and 9 of 144 attribute edits. The paired 95% family-bootstrap interval over 2,000 replicates was **+2.08 pp [1.81, 3.00]** for concatenation minus title, and **0.00 pp [0.00, 0.00]** for concatenation minus learned fusion. Both fusion heads saturated the complete-input queue in every resample. Concatenation also led in validation AP, which broke the recall tie before test. A small color-focused task with strong image and attribute cues leaves limited room for an additional learned gate at this review budget. [Full results](results/benchmark.json)

## Local API

The local HTTP demo exercised complete and incomplete ABO inputs. Tests found identical offline and API rankings and verified score parity to an absolute tolerance of `1e-6`. On Windows 11 with an AMD Ryzen 7 7435HS, the demo sent 3 warm-ups and timed 30 sequential requests per batch size. The timings include loopback HTTP, JSON, image validation and inference. Files were read and base64-encoded before timing. [Measurements](results/api_demo.json)

| Batch | Median | p95 |
|---:|---:|---:|
| 1 | 92.537 ms | 98.795 ms |
| 8 | 139.217 ms | 154.697 ms |
| 16 | 179.258 ms | 202.023 ms |

## Error review and scope

- **B071SHDFPH**, rank 22, scored 0.933. The image shows a pink boot with a black title and attribute. The score is high and the queue ends at rank 21.
- **B083P9W2YZ**, rank 23, scored 0.932. The Oppo cover is black in the title and photo while the edited color says brown. This is a second example of the capacity trade-off.
- **B082PN1882**, rank 423, scored 0.185. The black knit flat was paired with a gray photo. **B082PN79Q7**, rank 419, scored 0.194 after the reverse color-attribute edit. The similar neutral shoes are a concrete failure case for these representations.

The task samples English color-bearing listings and makes two-thirds of test rows inconsistent. Queue precision and score calibration depend on that prevalence and on the synthetic error recipe. A foreground color histogram can respond to shadows, backgrounds and framing. The family heuristics cover the candidate photo pool and metadata they observe. Human-verified production labels and a representative prevalence would be required to estimate real catalog performance.

For an interview, explain why the split unit is the family, why the reciprocal edits balance the unimodal inputs, how the fixed queue changes the interpretation of recall, and why validation AP breaks a tie at the ceiling. The paired intervals condition on the trained heads and held-out families. Training-seed and dataset-selection variability remain outside those intervals.
