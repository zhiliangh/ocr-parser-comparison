# Details: document parser comparison (full report)

As of 28 November 2026. This is the full report, with every number, method note and caveat. It is written to be complete, so that a script or an AI agent can read it in one pass. For a short summary for people, see [README.md](README.md).

**No engine was best at everything, and the benchmark rank did not predict the rank on our own documents.** We ran 12 local engines and 2 cloud services on 107 hard PDFs (2,075 pages) and on OmniDocBench (1,651 pages), on one 8 GB laptop GPU.

This repository holds this report, the scores for each document and each table, and the scorer and evaluation code. It does not hold the PDFs or the engine outputs. See [What is in this repository](#what-is-in-this-repository).

## Summary

Three findings matter most:

1. **Test on your own documents.** OXR-1.0 and TeleOCR are 1st and 2nd on OmniDocBench. On our documents, OXR-1.0 is 9th of 11 for invented numbers, and TeleOCR is 10th of 11 for wrong table values. MinerU (VLM) is 7th on OmniDocBench and 1st on our tables.
2. **Check for invented content, not only for missing content.** Benchmarks score what an engine misses. Several engines also add numbers that are not on the page: estimated chart values, loops, garbage on non-Latin scripts.
3. **Do not merge engines.** Our full merge of an engine with the text layer failed our harm test (number precision −11.3 points), and a page fallback dropped 513 correct table numbers. Adding figure OCR lines inside the engine's figure boxes did raise number recall (+5.8), but only as a separate, labelled source. One engine for the main text, with other sources given beside it and labelled, is safer.

What we would choose, for documents like ours:

| Need | Choice | Why |
| --- | --- | --- |
| One local engine for mixed documents | MiniCPM-OCR 1.0, with chart-to-table text removed | Consistent on both test sets, few invented numbers (99.5 precision), few wrong table cells, 3.8 s/page |
| Best tables from born-digital PDFs | MinerU 4.1.7 (VLM) | Table accuracy 86.0; but it mixes in the text layer |
| Fewest invented numbers | OvisOCR3 or MiniCPM-OCR | Number precision 99.7 and 99.5 |
| Text inside charts and figures | PP-OCRv6 on cropped figures | Number recall 92.7 against 43.7 for MiniCPM-OCR on 1,871 charts |
| Fast text from born-digital PDFs | LiteParse or Docling (text layer) | Under 1.3 s/page, but weak tables |
| Cloud is acceptable | Reducto | Best on every local measure |

The rest of this page gives the numbers, the method, and what went wrong.

## The problem

We needed one local engine that turns PDFs into text, tables and figures that an AI agent can search and read. There are dozens of candidates. Most publish a score on OmniDocBench (ODB), and the top scores are within 2 points of each other.

A benchmark score did not answer our question, for three reasons:

- **Our documents are not like the benchmark pages.** They are sports-science papers, match reports, technical handbooks, old scanned rules and posters. Many have dense tables, charts, two columns and non-Latin scripts.
- **The benchmark does not measure invented content.** Its text metric scores what the engine missed, not what it added. For an agent, an invented number is worse than a missing number, because nothing shows that it is wrong.
- **A single overall score hides the failure that matters to you.** An engine can be first overall and still lose table cells or loop on one script.

So we ran every engine on two test sets: our own 107 documents and the ODB pages. We also ran each ODB evaluation again ourselves, to check the published scores. This page gives the results, the method, the problems we met and what we decided. Use it to make your own choice, not as a ranking.

## Engines tested

All local runs used one laptop: NVIDIA RTX 4070 Laptop GPU (8 GB), AMD Ryzen 7 7745HX, 32 GB RAM, Windows 11. Each engine ran at a pinned version, and the weights were checked by hash. Tests ran from October to November 2026. Newer versions can give different results.

| Engine | Kind | Version tested | Licence (as recorded) | Configs run locally | Run on ODB |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-OCR-2 | Vision-language model (VLM) | weights `aaa02f38` | Apache-2.0 | grounding | No |
| Docling | Layout pipeline + RapidOCR | 2.145.0 | not recorded | text layer; force OCR | No |
| GLM-OCR | VLM + PP-DocLayoutV3 layout | weights `2e85a628`, SDK 0.1.5 | weights MIT, SDK Apache-2.0 | vendor; keep-all | Yes |
| LightOnOCR-3 | VLM, 0.8B and 1B | revisions `36d86369` (0.8B), `23d54408` (1B) | not recorded | plain; grounding | Yes (grounding) |
| LiteParse | Text layer, OCR only where there is no layer (CPU) | as of Oct 2026 | not recorded | default | No |
| MinerU | Pipeline, VLM (MinerU2.5) and hybrid | 4.1.7 | MinerU Open Source License (Apache-2.0 + extra terms) | pipeline auto; pipeline OCR; VLM; hybrid | Yes (VLM, hybrid, pipeline OCR) |
| MiniCPM-OCR | VLM + layout model | 1.0, SDK 1.0.4 and 1.0.5 | Apache-2.0 | vendor; keep-all | Yes |
| OvisOCR3 | VLM | weights `5b252386` | Apache-2.0 | structured; Markdown | Yes (structured) |
| OXR-1.0 | VLM + layout model | weights `c708407f` | OXR Open Source License (Apache-2.0 + limits on commercial use) | one run, header/footer kept or removed | Yes |
| PaddleOCR | PP-OCRv5 text lines; PP-StructureV3; PaddleOCR-VL-1.6 | as of Oct 2026 | not recorded | text; structure; VL | Yes (VL) |
| TeleOCR | VLM | as of Nov 2026 | weights Apache-2.0 (repository has no licence file) | detection | Yes |
| Unlimited-OCR-2 | VLM | weights `04809669` | MIT | single | No |
| LlamaParse | Cloud service | Oct 2026 | commercial | default | No (reference only) |
| Reducto | Cloud service | Oct 2026 | commercial | default | No (reference only) |

For chart and figure text we also tested **PP-OCRv6** (text lines on cropped figures) against MiniCPM-OCR. See [Failure modes](#failure-modes-to-test-before-you-choose).

Licence matters if you will sell a product: two licences (MinerU, OXR) add terms to Apache-2.0. Read them before you choose.

## How we tested, and why

We measured **information loss only**. The output format is free: Markdown, HTML or JSON all score the same if they keep the same facts. A fact on the wrong page counts as lost.

### Test set 1: 107 hard local documents (2,075 pages)

- **What:** 107 PDFs from a sports-science research collection: papers, match statistics sheets, federation handbooks, scanned rule books from 1902–1940, posters, a 92-page technical report, non-English papers (Serbian, Korean, Arabic, Latvian and others). Each was picked for a hard feature: tables, charts, two columns, formulas, footnotes, scans. It is not a random sample. The list is in [`data/documents.csv`](data/documents.csv).
- **Reference for text and numbers:** the PDF's own text layer, visible text only. Text outside the page box, invisible text and text on hidden layers are removed. We do not trust a text layer blindly. Pages with suspect fonts, or where two OCR engines disagree with the layer on numbers, go to a vision check. A page with a bad layer is not scored. Scanned pages have no layer, so about 1,820 of 2,075 pages are scored for text.
- **Reference for tables:** a gold set of 586 tables in 81 documents. Three AI agents read each table blind, and a cell is gold only when two of three agree. Each gold cell is a triple: row labels, column labels, value.
- **The scorer is mechanical.** The same output always gets the same score. No AI judges the engine's output at scoring time.

| Measure | Question it answers |
| --- | --- |
| Text recall (TR) | Are all the words of the page in the output? |
| Number recall (NR) | Are all the numbers in the output? A changed digit is a miss. |
| Number precision (NP) | Does the output add numbers that are not on the page? |
| Table accuracy | Is each table value under the correct row and column labels? |
| Contradictions per 1,000 cells | Does the output state a wrong table value under the right labels? |

**Numbers read from images are not punished.** An engine that reads a chart axis label correctly adds a number that the text layer does not have. Such a number counts as correct when at least two OCR engines of other families also read it in the page image. No engine family checks its own output. A hand audit of this pool found 3.6 % false pairs.

**Confidence intervals.** Every interval is a 95 % bootstrap over documents. With 107 documents, the smallest difference that we can resolve is about 1.6 points for text, about 2.5 points for numbers and about 13 points for tables. A table difference smaller than about 13 points is probably a tie.

### Test set 2: OmniDocBench (1,651 pages)

- **What:** the public ODB v1.6 pages, scored by the official evaluation code at a pinned commit (`7ddb8df4`), run by us in Docker on the same laptop.
- **Why we ran it ourselves:** to check each published score before we trusted it. Our **reproduction gate**: our Overall score must be within 1.0 point of the published Overall.
- **Two defects we found in the official evaluation.** (1) It drops the first table of each page from the reading-order score. (2) It converts Markdown pipe tables to HTML with extra attributes on every cell, which its table edit distance counts as errors. This punishes engines that write pipe tables (MinerU) for format, not for loss. We report the official value and, beside it, a fixed value.

## Results on our 107 documents

On text recall, most engines are within 3 points of each other (93–97), which is near our resolution. **The engines are different on tables and on invented numbers.** Table accuracy goes from 33 to 86, and number precision from 76 to 99.7.

One row per engine and config. OCR engines are sorted by table accuracy. Higher is better, except contradictions and time. All runs: [`data/local_run_summary.csv`](data/local_run_summary.csv).

| Engine (config) | Text recall | Number recall | Number precision | Table accuracy (95 % CI) | Contradictions /1,000 | s/page (local GPU) |
| --- | --- | --- | --- | --- | --- | --- |
| MinerU 4.1.7 (VLM) \* | 96.2 | 90.5 | 99.6 | 86.0 (79.8–90.7) | 12.6 | 2.10 |
| LightOnOCR-3 0.8B (grounding) | 96.6 | 94.4 | 84.0 | 79.1 (71.1–85.4) | 41.9 | 13.97 |
| MiniCPM-OCR 1.0 (keep-all, chart tables removed) | 95.9 | 89.6 | 99.5 | 77.1 (68.0–85.4) | 16.4 | 3.79 |
| MiniCPM-OCR 1.0 (keep-all, chart tables kept) | 96.3 | 93.2 | 89.0 | 79.1 (72.3–85.6) | 23.0 | 3.79 |
| OvisOCR3 (structured) | 96.0 | 89.8 | 99.7 | 74.7 (66.5–82.5) | 40.8 | 13.08 |
| GLM-OCR (keep-all, reference lists once) | 95.8 | 88.3 | 97.9 | 73.8 (62.1–82.9) | 28.9 | 5.24 |
| PaddleOCR-VL-1.6 | 94.2 | 85.0 | 99.4 | 73.2 (61.6–82.6) | 42.5 | 24.54 |
| OXR-1.0 (header/footer removed) | 93.4 | 84.9 | 89.4 | 73.1 (66.6–79.1) | 41.0 | 5.51 |
| GLM-OCR (vendor) | 94.1 | 84.5 | 98.2 | 72.2 (60.5–81.4) | 29.9 | 4.29 |
| TeleOCR (detection) | 95.2 | 88.1 | 94.5 | 71.9 (58.9–82.5) | 75.7 | 7.02 |
| MinerU 4.1.7 (hybrid) \* | 96.2 | 89.9 | 98.5 | 70.8 (57.3–83.7) | 15.9 | 0.85 |
| Unlimited-OCR-2 | 95.8 | 88.4 | 99.2 | 65.5 (55.1–73.7) | 74.0 | 58.85 |
| DeepSeek-OCR-2 (grounding) | 94.1 | 84.1 | 98.1 | 57.6 (49.7–66.0) | 66.2 | 11.23 |
| Docling 2.145 (force OCR) | 92.5 | 87.1 | 98.1 | 51.9 (38.6–64.3) | 33.6 | 2.09 |
| MinerU 4.1.7 (pipeline OCR) | 95.6 | 85.9 | 94.5 | 41.7 (29.4–55.9) | 85.5 | 1.11 |
| PP-StructureV3 | 93.9 | 85.4 | 75.6 | 33.3 (23.0–44.9) | 74.0 | 7.58 |
| **Text-layer tools** (need a PDF text layer) | | | | | | |
| Docling 2.145 (text layer) | 96.1 | 90.5 | 98.4 | 56.5 (46.2–65.4) | 79.7 | 1.29 |
| LiteParse | 96.2 | 93.8 | 97.5 | 13.3 (9.3–19.8) | 24.6 | 0.67 (CPU) |
| **Cloud references** | | | | | | |
| Reducto | 97.1 | 94.5 | 98.7 | 89.4 (85.6–92.8) | 12.4 | 0.21 (vendor time) |
| LlamaParse | 96.7 | 94.2 | 74.3 | 65.2 (56.4–72.0) | 34.7 | 0.92 (client time) |

\* MinerU in `auto` mode reads 92 of 107 documents as text-layer PDFs. A later check showed that it does use that text for part of its output: it copies known text-layer errors (for example `20.661.2` for `20.6±1.2`) that no vision engine wrote. So its local scores are partly the text layer's, not the model's. ODB has no text layer, so its ODB scores do not have this problem.

How to read this table:

- **Number precision below about 95 is a warning.** It means that the engine writes numbers that are not on the page. The causes are different. OXR-1.0 writes garbage and loops on non-Latin scripts (Arabic, Korean). MiniCPM-OCR writes estimated chart values as a table. Our LlamaParse review found invented and duplicated table values. LightOnOCR-3 is low only in grounding mode (its plain mode gets 94.3); we did not analyse why.
- **The same engine changes with its config.** MiniCPM-OCR goes from number precision 89.0 to 99.5 when its chart-to-table text is removed. MinerU goes from table accuracy 41.7 (pipeline) to 86.0 (VLM).
- **Most table differences are ties.** The intervals of MiniCPM-OCR, OvisOCR3, GLM-OCR, PaddleOCR-VL and OXR all overlap widely. A paired test on the same documents is more exact: it separates MinerU (VLM) from OXR-1.0 (+12.9, interval +7.7 to +18.3) and from PaddleOCR-VL-1.6 (+12.8, +4.2 to +24.4). In general, a table difference under about 13 points is a tie. All pairs: [`data/local_table_paired.csv`](data/local_table_paired.csv).
- **Text-layer tools are fast and complete on text, but weak on tables.** LiteParse keeps the words but not the table structure (13.3).

## Results on OmniDocBench

**Most published scores reproduced.** Five of the six engines with a published leaderboard row passed our gate (within 1.0 Overall). MinerU failed by 0.01 past the limit. OvisOCR3 has only a model-card value, and we got 0.92 less. LightOnOCR-3 publishes no ODB score.

Official evaluation method, sorted by our Overall. Text edit and reading order: lower is better. All values: [`data/odb_scores.csv`](data/odb_scores.csv) and [`data/odb_ci95.csv`](data/odb_ci95.csv).

| Engine (config) | Our Overall (95 % CI) | Published Overall | Gate | Text edit | Table TEDS | Formula CDM | Failed pages / restarts | s/page |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TeleOCR (detection) | 97.54 (97.15–97.90) | 96.91 | Pass (+0.63) † | 0.0274 | 96.83 | 98.54 | 0 / 0 | 16.47 |
| OXR-1.0 (header/footer removed) | 97.09 (96.72–97.44) | 97.03 | Pass (+0.06) | 0.0243 | 96.63 | 97.06 | 0 / 5 | 5.28 |
| MiniCPM-OCR 1.0 (keep-all) | 96.53 (96.05–96.95) | 96.44 | Pass (+0.09) | 0.0286 | 94.36 | 98.08 | 0 / 0 | 6.72 |
| PaddleOCR-VL-1.6 | 96.31 (95.85–96.72) | 96.34 | Pass (−0.05) | 0.0326 | 94.74 | 97.45 | 0 / 0 | 29.44 |
| OvisOCR3 (structured) | 95.82 (95.28–96.32) | 96.74 (model card only) | No gate (−0.92) | 0.0387 | 93.97 | 97.38 | 0 / 0 | 21.28 |
| GLM-OCR (vendor) | 95.03 (94.44–95.58) | 95.22 | Pass (−0.20) | 0.0503 | 92.88 | 97.24 | 5 / 30 | 5.08 |
| MinerU 4.1.7 (VLM) | 94.76 (94.11–95.36); fixed method 95.18 | 95.75 | Fail (−1.01) ‡ | 0.0419 | 91.89 | 96.56 | 0 / 0 | 7.91 |
| MinerU 4.1.7 (hybrid) | 94.74 (94.07–95.37); fixed 95.24 | — | — | 0.0388 | 91.59 | 96.52 | 0 / 0 | 3.43 |
| LightOnOCR-3 0.8B (grounding) | 91.21 (90.27–92.09) | none published | No gate | 0.0650 | 88.08 | 92.05 | 0 / 0 | 18.69 |
| LightOnOCR-3 1B (grounding) | 89.84 (88.88–90.73) | none published | No gate | 0.1177 | 88.01 | 93.27 | 0 / 0 | 23.02 |
| MinerU 4.1.7 (pipeline OCR) | 89.03 (88.05–90.00); fixed 89.33 | — | — | 0.0491 | 80.36 | 91.65 | 0 / 0 | 1.95 |

† Our formula CDM for TeleOCR is 1.95 points above its published CDM; its text, table and reading-order values agree with the published row. With the published CDM, its Overall is 96.89. We did not find the cause.

‡ The gate input was MinerU's own Markdown (94.74, a fail by 0.01 against the 1.0 limit). We excluded the matching, export, version and weights as causes. The inference back-end and the image-to-PDF input path are not known.

Notes:

- **Overall gives formulas a third of the weight and numbers no weight.** If your documents have few formulas, look at text edit and TEDS, not at Overall.
- **GLM-OCR crashed on dense pages.** Its vLLM engine died 30 times (CUDA device-side assert), and 5 pages had no output.
- **The 1B LightOnOCR-3 is worse than the 0.8B.** It loops to the token limit on 78 pages (mostly newspapers) and returns empty answers on 13.
- **Time is our laptop, not a server.** It is useful only to compare engines on this set. Do not compare it with the local time column.

## Benchmark rank against our rank

**The ODB rank did not predict the rank on our documents.** The top two engines on ODB are in the bottom half on our documents for invented numbers. The engine that is seventh on ODB is first on our tables.

The 11 configs that ran on both test sets. Rank 1 is best. Each local measure is ranked on its own, because there is no fair way to blend them.

| Engine (config) | ODB Overall rank | Local number precision rank | Local table accuracy rank | Local contradictions rank | Local number recall rank |
| --- | --- | --- | --- | --- | --- |
| TeleOCR | 1 | 7 (94.5) | 9 (71.9) | 10 (75.7) | 7 (88.1) |
| OXR-1.0 | 2 | 9 (89.4) | 7 (73.1) | 6 (41.0) | 10 (84.9) |
| MiniCPM-OCR 1.0 § | 3 | 3 (99.5) | 3 (77.1) | 3 (16.4) | 6 (89.6) |
| PaddleOCR-VL-1.6 | 4 | 4 (99.4) | 6 (73.2) | 8 (42.5) | 9 (85.0) |
| OvisOCR3 | 5 | 1 (99.7) | 5 (74.7) | 5 (40.8) | 5 (89.8) |
| GLM-OCR (vendor) | 6 | 6 (98.2) | 8 (72.2) | 4 (29.9) | 11 (84.5) |
| MinerU (VLM) \* | 7 | 2 (99.6) | 1 (86.0) | 1 (12.6) | 3 (90.5) |
| MinerU (hybrid) \* | 8 | 5 (98.5) | 10 (70.8) | 2 (15.9) | 4 (89.9) |
| LightOnOCR-3 0.8B | 9 | 10 (84.0) | 2 (79.1) | 7 (41.9) | 1 (94.4) |
| LightOnOCR-3 1B | 10 | 11 (80.3) | 4 (75.6) | 9 (45.1) | 2 (94.1) |
| MinerU (pipeline OCR) | 11 | 7 (94.5) | 11 (41.7) | 11 (85.5) | 8 (85.9) |

§ Locally with chart-to-table text removed; on ODB with it kept. \* See the text-layer note under the local results.

Ranks change with small differences, so read them with the intervals. Three changes are larger than our resolution:

- **OXR-1.0: 2nd on ODB, 9th locally on number precision (89.4).** On our non-Latin documents it loses text and loops to the token limit. Two Arabic pages failed. ODB has English, Chinese and a small "other" group, so it does not test this.
- **TeleOCR: 1st on ODB, 10th locally on table contradictions (75.7 per 1,000 cells).** It writes wrong values under the right labels about six times as often as MinerU (VLM).
- **MinerU (VLM): 7th on ODB, 1st locally on tables (86.0, interval 79.8–90.7).** Against OXR-1.0 and PaddleOCR-VL-1.6, its table lead is about 13 points, and the paired intervals do not include zero. But two things move this result in opposite directions. Locally, it uses the PDF text layer for part of its text, which helps it. On ODB, the official evaluation punishes its pipe tables, which hurts it (fixed method: +0.4 Overall).

One engine was consistent: MiniCPM-OCR is 3rd on ODB and 3rd on our tables, numbers and contradictions. **Our advice: use ODB to make a shortlist, then test the shortlist on 20–100 of your own documents.**

## Strengths and weaknesses of each engine

From both test sets and from what we saw while we ran them. "Local" is our 107 documents.

| Engine | Strengths | Weaknesses | Good fit |
| --- | --- | --- | --- |
| MiniCPM-OCR 1.0 | Consistent: 3rd on ODB and 3rd locally on tables, numbers and contradictions. Few wrong table values (16.4 per 1,000). Fast for a VLM (3.8 s/page). Passed the ODB gate. | Its chart-to-table output gives estimated values as if printed (number precision 89.0 with it, 99.5 without). Weak at reading small text in figure crops. Output changes a little between container starts. | General documents, if you remove or label the chart-to-table text. **We chose it as our main engine.** |
| MinerU 4.1.7 (VLM) | Best local tables (86.0) and fewest contradictions (12.6). Fast (2.1 s/page). | `auto` mode mixes in the PDF text layer, with its errors. Writes pipe tables, which the official ODB evaluation punishes. Failed the ODB gate by 0.01. Licence has extra terms. | Born-digital PDFs with many tables, if you can accept text-layer errors. Test its OCR-only mode first. |
| TeleOCR | 1st on ODB (97.54). Lowest formula edit distance. | Many wrong table values locally (75.7 per 1,000). Number precision 94.5. Slow (7–16 s/page). | Formula-heavy pages similar to ODB. |
| OXR-1.0 | 2nd on ODB (97.09). Strong ODB tables (TEDS 96.6). | Garbage and loops on non-Latin scripts: two Arabic pages failed, number precision 89.4. Licence limits commercial use. | English and Chinese documents. |
| OvisOCR3 | Best local number precision (99.7). Good text recall (96.0). | 0.92 below its model card on ODB. Slow (13–21 s/page). Some pages loop to the token limit. | Documents where invented numbers are not acceptable and time is not critical. |
| PaddleOCR-VL-1.6 | High number precision (99.4). Passed the ODB gate. | Slowest of the useful engines (24.5 s/page locally). Stalled the GPU on figure crops until a PC restart. | Batch work with no time limit. |
| GLM-OCR | Few wrong table values (29.9). Passed the ODB gate. | vLLM crashed 30 times on dense ODB pages, 5 pages lost. Keep-all mode reads each reference list twice. | Simple, not dense, pages. |
| LightOnOCR-3 | Best local number recall (94.4) and text recall (96.6). Good local tables (79.1). | Loops on newspapers; lowest ODB score of the VLMs. Grounding mode adds unsupported numbers. The 1B is worse than the 0.8B. | Recall-first use, with a check for loops. |
| Unlimited-OCR-2 | High number precision (99.2). | Very slow on 8 GB (58.9 s/page). Weak tables (65.5). | Not recommended on small GPUs. |
| DeepSeek-OCR-2 | High number precision (98.1). | Weak tables (57.6), many contradictions (66.2). | Text-only documents. |
| Docling | Fast (1.3–2.1 s/page). Text-layer mode keeps words well. | Weak tables (52–57). Force-OCR mode has the lowest text recall (92.5). | Simple born-digital text. |
| MinerU (pipeline) and PP-StructureV3 | Fast (MinerU pipeline 1.1 s/page). | Weakest tables (33–42) and most contradictions (74–86). PP-StructureV3 number precision 75.6. | Not recommended for tables. |
| PP-OCRv5/v6 (text lines only) | Best number recall on figure crops (92.7 on 1,871 public charts). Fast. | No tables, no block types: it gives lines only. | Text inside figures and charts, as a second reader. |
| LiteParse | Fastest (0.67 s/page on CPU). Complete text when the PDF has a good text layer. | No table structure (13.3). Copies text-layer errors. | Quick text extraction from born-digital PDFs. |
| Reducto (cloud) | Best on every local measure (tables 89.4). Fast. | Cloud only, paid, documents leave your machine. | When cloud is acceptable. |
| LlamaParse (cloud) | Good recall. | Invented and duplicated table values (number precision 74.3). | Check its output before you use it. |

## Failure modes to test before you choose

An average score hides these. Each one we found in our runs. Test for them on your own documents.

1. **Invented values that look real.** MiniCPM-OCR's chart-to-table mode and PaddleOCR-VL on chart crops write estimated values as a table. On 285 checked PaddleOCR-VL chart values, only 25.6 % were within 5 % of the axis range from the true value. An agent cannot see that a value is an estimate. Our rule: estimated values must be labelled "estimated", or left out.
2. **Loops to the token limit.** The model repeats a line until it stops. LightOnOCR-3 1B did this on 78 ODB pages, OvisOCR3 on 8. The repeated text stays in the output, and the rest of the page is lost.
3. **Wrong values under the right labels.** A table can look complete and still have wrong cells. This is the "contradictions" measure: 12.6 to 85.5 per 1,000 cells across engines. A missing cell is safer than a wrong one.
4. **Crashes on dense pages.** GLM-OCR's vLLM engine died 30 times on ODB. OXR-1.0 failed on two Arabic pages in two fresh containers. Check how your pipeline restarts, and what it keeps from a crashed page.
5. **Silent text-layer errors.** A PDF text layer can be wrong while it looks healthy. On one paper, a symbol font maps "±" to "6", so `20.6±1.2` becomes `20.661.2`. Arabic text can be stored in reverse order. Tools that read the layer (LiteParse, Docling text mode, MinerU auto) copy these errors.
6. **Hidden text.** PDFs can hold text outside the page box, in invisible render modes, or on hidden layers. A tool that reads it gives the agent text that no person sees. It can also be a way to put instructions into an LLM. Most hidden characters in our set were outside the page box.
7. **Figure text at low resolution.** For text in charts, PP-OCRv6 had number recall 92.7 against MiniCPM-OCR 43.7 on 1,871 public charts. But on figures below 150 DPI, PP-OCRv6 recall fell to about 71.
8. **Duplicated blocks.** GLM-OCR in keep-all mode reads each reference list twice: once as one block, once as entries (45,488 extra words on 137 pages).

## Obstacles and decisions

What went wrong during the tests, and what we decided. Most of these took longer than the engine runs.

| Obstacle | What we found | Decision |
| --- | --- | --- |
| Merging engines made the output worse | We tried to combine sources: a full merge of MinerU (VLM) with the text layer and figure OCR, a page fallback to the text layer, and a search for merge rules. The full merge lowered number precision by 11.3 points. The fallback dropped 513 correct table numbers on two documents. The rule search stopped after three rounds with no gain. Only one shape helped: OCR lines from inside the engine's figure boxes (number recall +5.8). | One engine writes the main text. Other sources are given beside it, each with its own label. Nothing is merged. |
| The first scorer punished correct chart reads | Version 1.0 counted a correct chart label as an invented number, and let an engine that skipped charts look better. | Numbers read from images count as correct when two other OCR families also read them. |
| An engine family checked its own output | PP-OCR confirmed the numbers of Paddle tools, so paddle-text's image-number recall was 98.4. With an independent panel it was 90.6. | No engine family confirms its own numbers. |
| Format was scored as loss | Different table layout, spaces, `%` position or units joined to numbers (`80ms`) cost points and hid about 11 % of numbers. | Measure information loss only. Format is free. A fact on the wrong page is real loss. |
| Number precision alone misleads | An output with one correct number gets 100 % precision. | Never compare engines on one measure. Report recall, precision and table measures side by side. |
| No blended score is fair | Any weighting (ODB Overall gives formulas a third) decides the winner. | Each capability is reported on its own, with intervals. |
| 107 documents is a small sample | Paired bootstraps resolve about 2.5 points on numbers but about 13 on tables. | Every result has a 95 % interval. A gap smaller than the resolution is a tie. |
| Two defects in the official ODB evaluation | It drops the first table of each page from reading order. It punishes Markdown pipe tables. | Report the official value, and a fixed value beside it. |
| ODB match time-outs change scores | Under CPU load, one newspaper page timed out and scored text edit 0.995 instead of 0.344. | Run evaluations alone, or with 3× time limits, and check every time-out page. |
| The 8 GB GPU spills to system memory with no error | The Windows driver moves memory to shared system RAM instead of an out-of-memory error. The run gets very slow, with no message. | A guard watches shared GPU memory. A limit of 1 GB gave false stops; 4 GB on two reads in a row worked. |
| Some models do not fit | LightOnOCR-3 4B needed CPU offload: about 28 GPU-days for the set. Unlimited-OCR-2 whole-document mode spilled and slowed down. | Skipped. Results are for models that fit in 8 GB. |
| Outputs are not exactly reproducible | Temperature 0.1 with a fixed seed did not give the same output. MiniCPM-OCR changed by up to 36 characters per page between container starts. | We accept functional parity: same blocks, small text changes. |
| A good result can come from the text layer | MinerU auto mode copied text-layer errors. | Our main engine must not depend on the text layer. The text layer is given as a separate labelled view. |

**Our choice.** For our documents we chose MiniCPM-OCR 1.0 (keep-all, chart tables removed) as the one engine that writes, and PP-OCRv6 for text inside figures. It was not first on any single measure. It was the most consistent: high on both test sets, few invented numbers, few wrong table cells, and fast enough. The PDF text layer is given beside it as its own view, so a reader can compare.

## Speed and hardware cost

**On an 8 GB laptop GPU, the useful engines take 1 to 25 seconds per page.** The time of each engine is in the results tables above. Time is processing time with the model already loaded, one page at a time.

For our 2,075 pages (s/page × pages, model load not included): MinerU VLM about 1.2 GPU-hours, MiniCPM-OCR about 2.2, OvisOCR3 about 7.5, PaddleOCR-VL-1.6 about 14, Unlimited-OCR-2 about 34.

What we learnt about small GPUs:

- **Most VLMs run through vLLM.** Each one needed its own memory setting. For example, OXR-1.0 needed the smallest setting that holds one 16,384-token sequence.
- **Windows hides out-of-memory errors.** It moves memory to shared system RAM and the run slows down with no error. Watch the shared GPU memory counter.
- **vLLM on WSL2** needed `VLLM_WSL2_ENABLE_PIN_MEMORY=1` for some engines.
- **Large images crash some models.** LightOnOCR-3 1B crashed vLLM on images above 1,540 px, so its input was made smaller.
- **Each engine has its own environment.** Most need their own Docker image or virtual environment with pinned versions. Our main engine image is 31.9 GB.

## Limits of this study

- **One domain.** Our documents are sports-science and football material. They were picked because they are hard. Results on invoices, legal text or forms can be different.
- **Our reference for text is the PDF text layer.** It is checked, but it is not human ground truth. Scanned pages without a layer are not scored for text.
- **AI agents made the table gold.** Three agents read each table blind, and two must agree. No person checked every cell.
- **No reading-order, layout or formula measure locally.** For those, only ODB values exist.
- **One laptop.** Times on a server GPU will be different, and some models that we skipped (LightOnOCR-3 4B) can run there.
- **Versions change quickly.** We tested versions from October and November 2026. A new release can change a result.
- **We are not neutral on one point.** We built and tuned our scorers while we ran the tests. Every scorer change was versioned, and the final results use one scorer version for all engines.

## What is in this repository

| Path | What it holds |
| --- | --- |
| [`data/documents.csv`](data/documents.csv) | The 107 test documents: ID, title, pages, the hard features each was picked for, SHA-256 of the exact file. We do not share the PDFs. Some are publisher previews or paywalled. |
| [`data/local_run_summary.csv`](data/local_run_summary.csv) | Every run scored on the local set (37 rows): text and number recall, number precision, table accuracy with interval, contradictions, text precision, speed, failed pages, crashes. |
| [`data/local_document_scores.csv`](data/local_document_scores.csv) | Text and number scores for each document and each run (107 × 35). |
| [`data/local_table_scores.csv`](data/local_table_scores.csv) | Table scores for each gold table and each run (586 × 35): gold cells, correct, merged, missing, contradictions. The gold cell values are not included. |
| [`data/local_table_paired.csv`](data/local_table_paired.csv) | Paired bootstrap of table accuracy between every two runs. |
| [`data/odb_scores.csv`](data/odb_scores.csv), [`data/odb_ci95.csv`](data/odb_ci95.csv) | Our OmniDocBench runs: official and fixed-method values, 95 % intervals over pages. |
| [`code/scorers/`](code/scorers/) | The information-loss scorer (scorer 1.7.9, config `4688aef8`) and the table scorer (0.7.1, config `eea8a827`), with their configs. |
| [`code/omnidocbench/`](code/omnidocbench/) | Our ODB run scripts for each engine, the evaluation Dockerfile, the interval script `odb_ci.py` and the pipe-table fix `pipe_tables_odb.py`. |

The code is a **record of what we ran**, not a package that you can install. It expects our folder layout and stored engine outputs. Two edits were made for publication: private local paths are replaced by `<collection-root>`, and the private name of the source collection is replaced by `Collection`. Nothing else is changed.

Run names in the data files are short tool names (for example `minicpmocr-keepall-nochart`). `local_run_summary.csv` maps each run name to its engine and config.

## Licence

Code (`code/`): MIT, see [LICENSE](LICENSE). Report and data: CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA).

## Contact

Open an issue in this repository.
