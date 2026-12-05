# MobileNetV2 catalog consistency in preproduction

## Final validation

The closure audit reconciled all 19 measured stages with 57 compressed streams. It checked the SHA-256 hashes, readable request and event records, and reproduced the request counts and latency summaries. The full test suite passed all 38 tests, including the ABO split and HTTP parity tests. The original measurements and frozen queues were retained. [Evidence inventory](results/preprod/charge/inventory.json)

Live checks confirmed both existing V1 replicas ready on Windows loopback. Each reproduced the six frozen offline ranks with zero absolute score error. Both V1 and V2 release manifests matched the previously recorded files and the validation-selected ABO bundle. The V2 traffic and rollback evidence comes from the original rolling exercise. [Final live parity](results/preproduction/final_parity.json) · [Rolling exercise](results/preprod/charge/rollout.json)

## Deployment

The lab uses one Windows 11 host with an AMD Ryzen 7 7435HS (8 physical cores, 16 logical CPUs) and 16,069 MiB of usable RAM. Uvicorn processes A and B listen on loopback ports 8101 and 8102. The load client alternates replicas, probes readiness, and can retry a request once on the ready peer after a connection failure or gateway/unavailable response if its original deadline allows. Both worker processes and the generator share the host. B is stopped during the one-replica measurements.

The two releases serve the same concat checkpoint selected at `c5cc738`. V1 uses one TensorFlow intra-op thread and V2 uses two. Both use one inter-op and BLAS thread. Release manifests hash the selected model, the shared image encoder, the fitted transforms, the selection and the runtime profile. On starting, workers verify the files and run a warm scoring call before advertising readiness. The scoring response provides release and replica IDs in headers. Each process exposes readiness and cumulative score counters with a bounded recent latency window. [Release manifests](results/preproduction/releases.json)

The frozen six-row ABO fixture includes three full listings and three missing-input variants. Exact rank parity and absolute score error no greater than `1e-6` are enforced. Initial V1 checks on A and B had zero observed score drift. [A parity](results/preproduction/parity-a-v1.json) · [B parity](results/preproduction/parity-b-v1.json)

## Load and recovery protocol

The short pilot applied 2, 6, 12 and 24 requests/s. The final protocol fixed a cyclic sequence of 128 compiled ABO request bodies with an even mix of one- and eight-listing batches. The same schedule was used for both replica counts. Inter-arrival times are independent of replies. Latency runs from the scheduled arrival through HTTP receipt and response validation, using a 2-second total request deadline. The final protocol required at least 99.5% successful requests, p95 at most 600 ms, p99 at most 1,200 ms, no generator shedding and generator p99 scheduling lag at most 25 ms. The two-worker soak target is 3 requests/s, and recovery and rollback run separately at 2 requests/s. [Pilot](results/preprod/charge/pilot.json) · [Frozen campaign](results/preprod/charge/protocol.json)

The initial soak was interrupted after its readable request prefix showed 28 ms p99 scheduling lag. A request-free calibration tested the native event-loop timer and a dedicated thread using Python's waitable timer. At 12 and 24 requests/s, their respective p99 lags were about 16 and 15 ms, and about 1.2 ms at both rates with the waitable timer. The full campaign used the calibrated scheduler and kept the frozen rates, payloads and objectives. [Python 3.12 timer documentation](https://docs.python.org/3.12/library/time.html#time.sleep) · [Calibration](results/preprod/charge/scheduler_calibration.json) · [Interrupted attempt](results/preprod/charge/diagnostic_soak_initial.json)

The corrected soak maintained 3.001 offered and successful requests/s for **1,801.996 s of observed dispatch time**. All **5,407** requests succeeded, with 2,704 served by A and 2,703 by B. The throughput was 13.504 listings/s. End-to-end p50/p95/p99 were **129.7/164.9/175.4 ms**. There were no timeouts, retries or generator sheds. Scheduler p99 was 13.0 ms, generator p95 CPU was 7.7% of one core and host p95 CPU was 12.7% of total. Peak RSS was 659/671 MiB for A/B and 60 MiB for the generator. Worker late-period median RSS was about 8 MiB below early-period median RSS. All frozen soak objectives passed. [Soak results](results/preprod/charge/soak.json)

Each capacity step lasted 30 seconds. Latencies in the table are for successful responses. Busy steps include the scheduled-arrival waiting time in those latencies and count expired requests separately.

| Target req/s | One replica successful / offered | One replica p95 | Two replicas successful / offered | Two replicas p95 |
|---:|---:|---:|---:|---:|
| 2 | 61 / 61 | 174.0 ms | 61 / 61 | 179.9 ms |
| 3 | 91 / 91 | 166.4 ms | 91 / 91 | 177.3 ms |
| 4 | 121 / 121 | 170.4 ms | 121 / 121 | 172.4 ms |
| 6 | 181 / 181 | 166.7 ms | 181 / 181 | 158.5 ms |
| 8 | 241 / 241 | 165.6 ms | 241 / 241 | 152.2 ms |
| 12 | 65 / 361 | 1,902.3 ms | 361 / 361 | 159.8 ms |

The highest passing levels were **8 req/s** with one replica and **12 req/s** with two, the highest rate in the final grid. At the 12 req/s step the actual successful rates were 2.167 and 12.033 req/s, or 9.633 and 54.033 listings/s. The single replica recorded 296 timeouts. Its generator p99 scheduling lag was 7.4 ms, peak in-flight count was 25 out of 128, and generator p95 CPU was 7.8% of one core with zero shedding. At the same level with two replicas, p50/p95/p99 were 121.1/159.8/170.5 ms, worker p95 CPU was 74.7%/67.5% of one core, and worker peak RSS was 684/631 MiB. Short capacity steps and the 3 req/s soak support separate claims about burst capacity and sustained traffic. [Capacity and resource details](results/preprod/charge/capacity.json)

The abrupt failure test killed A at 2 req/s. **211/211 requests succeeded**. One connection attempt failed and was recovered by a retry to B. B served the first scheduled request after the kill in **0.332 s** and handled all 40 arrivals in the deliberate 20-second outage. The controller confirmed both replicas ready **29.140 s** after the kill, or **9.122 s** after restart was issued. End-to-end p50/p95/p99 were 125.5/166.2/192.9 ms. [Failure trace summary](results/preprod/charge/fault.json)

The separate rolling-change test promoted B then A to V2, then restored A and B to V1. **391/391 requests succeeded**, with 102 responses from V2 and 289 from V1. Both V2 replicas rejoined traffic after **33.080 s**. Both restored V1 replicas rejoined after **33.225 s**, including readiness and parity. p50/p95/p99 were 138.0/181.0/202.0 ms. Each of the four replacement or rollback checks matched the six reference ranks with zero absolute score drift before its replica rejoined traffic. The fixed-rate request counts exclude those direct parity probes, which are marked in the event stream. [Rolling trace summary](results/preprod/charge/rollout.json)

The inventory reconciles 19 measured stages against 57 compressed streams and records their SHA-256 hashes. The local classification demo was also run after rollback with full and incomplete inputs. All 38 tests passed. Separately, the CIFAR-100 smoke trained both stages, evaluated and reloaded a 100-class HDF5 model using actual CIFAR-100 data with four rows per split. [Evidence inventory](results/preprod/charge/inventory.json) · [API demo](results/preproduction/deployment_demo.json) · [CIFAR-100 smoke](results/preproduction/cifar_smoke.json)

## Blind catalog review

The separate ABO cohort contains 60 rows from 60 families. Reconstructed metadata components exclude families from train, validation and test. Exact and perceptual photo checks use the 1,688 original candidate photos and all accepted pilot source and donor photos. The seeded cohort has 57 untouched ABO listings, two same-family photo swaps and one color-attribute edit. The private provenance records the source listing and image identifiers and checksums. The blind review page reveals the provided photo, title and attributes. It offers consistent, inconsistent and indeterminate verdicts. The queue budget is three rows per method, frozen before scoring, with opaque ID ordering for ties. [Pilot freeze](results/pilot/protocol.json)

### Exploratory Codex review

A Codex visual pass of all rows was recorded before computing either ranking. It identified 44 consistent, 7 inconsistent and 9 indeterminate rows. Four of the seven observed discrepancies were in untouched rows. The closure audit matched all 60 review IDs and verified the protocol, scores and annotation hashes.

| Method | Queue | Hits on visual review | Queue precision | Recall among known discrepancies | Untouched hits | Injected edits hit |
|---|---:|---:|---:|---:|---:|---:|
| Concat | 3 | 2 | 66.7% | 2/7 (28.6%) | 0/4 | 2/3 |
| Title/attribute color rule | 3 | 2 | 66.7% | 2/7 (28.6%) | 1/4 | 1/3 |

Both queues had one known false positive and zero indeterminate rows. All nine indeterminate rows were outside both queues, yielding a 12.5%–28.6% recall range for each under extreme assignments. The shared hit was a black shoe with its color edited to pink. Concat alone found a simulated black moccasin shown under a brown title and brown attribute. The rule alone found an untouched light-gray sofa with a brown attribute. Its watch false positive illustrates a limitation of matching a single color token because the dial is white and the strap is blue. The holdout shows one example of a photo-only gain on an injected row and a tie overall, with fewer untouched hits for concat. [Blind verdicts](results/pilot/visual_annotations.csv) · [Visual evaluation](results/pilot/adjudicated_model_assisted.json) · [Injected edits](results/pilot/synthetic.json)

### Human adjudication

No human verdict CSV was supplied for the 60 frozen IDs. Human precision, recall and reviewer agreement remain open. The outstanding evidence is a completed blind-review CSV against those IDs, evaluated with the existing three-slot queues and reported separately for untouched and injected rows.

## Limits to defend

- One authorized physical host was available for validation. Both replicas share the same CPU, RAM, network stack and failure domain. The outstanding cross-host evidence is fixed-batch parity across a private network, a 30-minute load run, loss of a physical host and a rolling rollback, with per-host traces recording request losses, retries and recovery times.
- The version exercise changes the runtime profile while keeping the checkpoint fixed. It validates identity, distribution, recovery and ranking parity when the release changes. Model-quality regressions under new weights require their own reference fixture.
- The review sample is small, color-centered and partially simulated. Its estimated error prevalence is specific to these sampled listings and exploratory verdicts.
