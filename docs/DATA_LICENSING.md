# Data, licences and what may be shared

Written 29 Nov 2026. It records what each source allows, what the team did, and what is and is not
published from this repository.

## Summary

| Source | Used for | Licence or terms | Status |
|---|---|---|---|
| GRID audio-visual corpus (Cooke et al., 2006; Zenodo) | P4, B1, B2 and the GRID results | Allows this use with credit (see the exam report, section 3.1) | Fine. Models trained only on GRID may be published |
| MUSAN, LibriSpeech (OpenSLR) | Noise; the 4-gram language model | Allow this use with credit | Fine |
| TED talks (ted.com) | Flix v3 to v6: ws_v5, twin_v5, ws_v6, lips_v5 | CC BY-NC-ND 4.0 for sharing; TED's terms of use exclude ML training without written permission | **Used without TED's permission.** See below |
| Films and TV (Flix v1 and v2) | Early real-world experiments | Copyrighted | Not in the repository; those models are not published |
| Pretrained parts (Auto-AVSR, WavLM) | Encoders in the real-world models | Auto-AVSR code Apache 2.0 (weights may carry their training data's terms); WavLM points to CC BY-SA 3.0 | Downloaded from their own sources; not re-hosted |

## TED: what we did, and what TED's terms say

**What we did.** On 12 Nov 2026, `scripts/ted_harvest.py` (commit `35c9a250`) worked through the
3,040 talks in TED's playlists on TED's own servers. It mined mouth crops, clip audio and subtitle
text from each talk, then deleted the talk's video, audio and subtitles. The mined clips trained the
real-world models (Flix v3 to v6), and 67 held-out talks form the TED test set. No TED video, clip or
transcript is in this repository.

**The decision.** The team chose TED over downloading films, because copying films would be piracy
and TED talks are well-lit, frontal, professionally subtitled, and the source of the LRS3 benchmark.
It was a team decision. **Neither TED nor the lecturer approved it.** The Week 4 report first called
TED "a licensed source" and mentioned "lecturer approval"; both were corrected on 29 Nov 2026.

**What TED's terms say.** From TED's Terms of Use, "Date updated: May 7, 2024", so in force when we
harvested:

- Section 6.3 excludes from permitted educational use: "incorporating TED Content into research
  datasets, archives, or collections", "creating derivative works", and "using TED Content for the
  development, training, evaluation, fine-tuning, or operation of machine learning or artificial
  intelligence systems."
- Section 6.4: "You may not use automated means — including scraping tools, bots, crawlers,
  harvesting technologies, or similar mechanisms — to access, collect, download, extract, or analyze
  TED Content in a manner inconsistent with these Terms."
- Uses beyond the licence require "TED's prior written authorization."

The TED Talks Usage Policy adds: "Scraping video from TED.com is not permitted." The CC BY-NC-ND
licence covers sharing talks unchanged for non-commercial purposes; it grants no training rights.

Sources: https://ted.com/about/our-organization/our-policies-terms/ted-com-terms-of-use and
https://www.ted.com/about/programs-initiatives/ted-talks/ted-talks-usage-policy (both read 29 Nov 2026).

**What follows from it.**

- The models trained on TED clips (ws_v5, twin_v5, ws_v6, lips_v5) are **not published**. They are
  shared within the team only, for the course demonstration.
- The TED clips stay on the team's machines and are not shared.
- The team asked TED for permission through its media request form (https://media-requests.ted.com/)
  on 30 Nov 2026. TED's confirmation page is
  `docs/5_submissions/exam_report/figures/ted_request_confirmation.png` (on the `charis` branch until
  merged). Record TED's reply here.
- Replacing TED with data licensed for machine learning is the first item of future work.

## What this repository publishes

- Code, configurations, reports and results tables.
- **GRID-only model weights** (P4 and B1), for the local run (`docs/LOCAL_RUN.md`), as a GitHub
  release.
- Nothing trained on TED or film data, and no TED or film media.
