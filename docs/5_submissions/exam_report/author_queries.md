# Author queries and quality notes (29 November 2026)

**Status: ready for author review. Not ready for submission.** Not part of the submission.

## A. Blocking

- **AQ1. AI declaration.** Removed from the title page at the request of Charis (29 November). The exam (Part A, section 6) allows AI-assisted coding and debugging and does not ask for a written declaration; it requires every member to be able to explain the work. Each member must review and revise the text.
- **AQ2. Licences and font.** Done on 29 November, as the exam requires: licensing is in Section 3.1 and Table 5, and the report is in Trebuchet MS (15 pages). Open: no written TED licence exists for machine-learning use. The report says so. The lecturer approval is recorded in the week 4 report. Confirm it before submission.
- **AQ3. Live system.** Live captioning was not re-run (Charis asked to wait for Cole's fix). On 29 November only the page and `/health` were checked. Re-test, then update the Status sentence in Section 1 and the two-week plan table.
- **AQ4. Backup video (3 to 5 minutes)** is required by the exam and does not exist yet.
- **AQ5. Contribution matrix** is back on the title page, as the exam requires. It was inferred from git names, commits and task cards. Every member confirms their row. `make_splits.py` and `make_noise_splits.py` history partly points to Faith; the handbook credits Lisa with the MUSAN pools.

## B. Facts to confirm

- **AQ6.** Ablation budget: the report says X1 to X3 ran with one component removed and P4 ran six epochs in a 30-minute budget. Confirm the budget was identical.
- **AQ7.** X2 against P4: greedy decoding shows a small significant gain (+0.55 [0.26, 0.83] at -5 dB); the study pack quotes 0.02 with grammar. Both are reported. B3 v2 and X2 are both concatenations, and B3 v2 is better: explain the difference before the oral.
- **AQ8.** `data/noise_splits.csv` and the TED train manifest are not in git, so noise-file and talk overlap were not re-checked. The exam asks for exact manifests: add them if licences allow (IDs only).
- **AQ9.** README and `backend/README.md` disagree on deployment (Coolify container against quick tunnel). The report describes the tunnel, as in `docs/PAGES_AUTO_DEPLOY.md`.
- **AQ10.** GPU figures (3 s, 54 s, 30 s) come from `backend/README.md`, 17 November, and were not repeated.
- **AQ11.** `backend/requirements.txt` leaves a few packages loosely pinned (transformers, sentencepiece, kenlm, pygtrie). Pin them.
- **AQ12.** The final film references are Whisper output on 41 clips. Films v4 and v5 rows in Table 8 use different references and are not strictly comparable.

## C. Open evidence the exam asks for

Ugandan-English recordings; blur, low light, occlusion and compression tests; Grad-CAM or saliency; GPU memory and latency table; more than one seed. The report says each was not done.

## Checks run

| Check | Result |
|---|---|
| Tests | 290 passed, 1 skipped (172.95 s) |
| `grid_bootstrap.py .` | identical to `analysis/01_grid/bootstrap.txt` |
| `build_tables.py` | failed (blank lines in `results.csv`, then cp1252 error); both fixed; all tables identical to git |
| New audit | `analysis/scripts/integrity_and_failures.py`, summary in `analysis/05_integrity_failures/` |
| CPU benchmark | `scripts/benchmark_cpu.py`, random weights, network only |
| Speaker-level bootstrap | exact, 4^4 resamples of four speakers, matches the draft paper's clean interval |
| Licences | GRID (Zenodo), MUSAN, LibriSpeech (OpenSLR), TED terms, Auto-AVSR (GitHub), UniSpeech LICENSE read online 29 November |
| Census figure | UBOS 2024 Disability Monograph, Section 2.3, read in the PDF |
| Bibliography | existing entries reused; three web sources added; arXiv and proceedings metadata not re-fetched |

## Rebuild

```
python analysis/scripts/integrity_and_failures.py
python docs/5_submissions/exam_report/figures/make_figures.py pdf   # report PDFs; without pdf: slide PNGs
cd docs/5_submissions/exam_report && xelatex exam_report && bibtex exam_report && xelatex exam_report && xelatex exam_report
python make_slides.py
```
