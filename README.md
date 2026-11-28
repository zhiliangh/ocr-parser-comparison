# Which PDF parser should I use?

We tested 12 free local parsers and 2 paid cloud services on 107 difficult PDFs, and on the public OmniDocBench benchmark. This page is the short version. Every number and method note is in [DETAILS.md](DETAILS.md).

## What we found

**1. Benchmark scores did not predict results on our documents.**
The top two engines on OmniDocBench (TeleOCR, OXR-1.0) were near the bottom on our documents for wrong numbers and wrong table cells. An engine in 7th place on the benchmark (MinerU) was 1st on our tables.

**2. Some engines invent numbers.**
A missing number is easy to notice. An invented one is not. We saw engines write estimated chart values as if they were printed, repeat text in a loop, or write garbage on Arabic and Korean pages. Benchmarks mostly do not measure this.

**3. Mixing engines made things worse.**
We tried to combine the best parts of several engines. It added errors. One engine for the main text works better. If you add a second source, keep it separate and labelled.

## Our picks

| If you need... | Try | Watch out for |
| --- | --- | --- |
| One good all-round local engine | MiniCPM-OCR 1.0 | Turn off or label its chart-to-table output: those values are estimates |
| The best tables | MinerU 4.1.7 (VLM mode) | It mixes in the PDF's own text, with that text's errors |
| As few invented numbers as possible | OvisOCR3 or MiniCPM-OCR | OvisOCR3 is slow (about 13 s per page) |
| Text inside charts and figures | PP-OCRv6 on the cut-out figure | Weaker on small, low-resolution figures |
| Fast text from normal PDFs | LiteParse or Docling | Tables lose their structure |
| Best quality, and cloud is OK | Reducto | Paid, and your files leave your machine |

These picks are for documents like ours. Your documents may give a different answer.

## Test it yourself

1. Use benchmark scores to make a short list of 3 to 5 engines.
2. Run them on 20 to 100 of your own documents.
3. Check for invented numbers and wrong table cells, not only for missing text.
4. Look at pages that crash, loop or come back empty.

## How we tested, in brief

- **Our documents:** 107 PDFs (2,075 pages) of sports-science papers, match reports, handbooks, old scans, posters and non-English papers. We picked them because they are hard.
- **What we measured:** what each engine lost or added: words, numbers and table cells. The output format did not matter.
- **Benchmark:** we ran OmniDocBench ourselves, to check the published scores. Most of them matched.
- **Hardware:** one laptop with an 8 GB GPU.
- **Fairness:** every result has a 95 % confidence interval. With 107 documents, small differences are ties, mainly on tables.

## Limits

- One topic area (sports science). Invoices, contracts or forms can give different results.
- AI agents, not people, made the table answer key.
- Versions from October to November 2026. New releases change quickly.

## What is in this repository

- [DETAILS.md](DETAILS.md): the full report, with all tables, methods, failure modes and the problems we met.
- [data/](data/): scores for each document, each table and each engine, as CSV files, and the list of the 107 documents (title and file hash; no PDFs).
- [code/](code/): the scoring and benchmark code, as we ran it. It is a record, not a ready-to-run tool.

## Licence

- Code (`code/`): [MIT](LICENSE).
- Report and data (`README.md`, `DETAILS.md`, `data/`): [CC BY 4.0](LICENSE-DATA).
