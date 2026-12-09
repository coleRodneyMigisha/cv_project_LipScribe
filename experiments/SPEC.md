# Adapting Parakeet: audio only and audio-visual (8 December 2026)

## Goal and metric
Lower word error rate (WER) on real conversational English. Greedy decoding; apostrophes and
fillers ignored. The project target stays under 10 %.

## Data (licensed for this use; no TED and no film data in training)
| Data | Use | Licence |
|---|---|---|
| AMI meetings, 48 train / 8 dev / 12 test (official split) | headset audio + close-up video | CC BY 4.0 |
| LibriSpeech train-clean-100 (12,000 utterances) | audio only | CC BY 4.0 |
| MUSAN noise, OpenSLR 28 room responses, other voices | augmentation | allow this use with credit |

Starting weights: `nvidia/parakeet-ctc-0.6b` (CC BY 4.0) and the Auto-AVSR visual encoder
`vsr_trlrs2lrs3vox2avsp_base` (frozen; trained by its authors on data that includes TED material;
research use only until its terms are checked).

## Locked evaluation
Selection: mean WER over AMI dev (600), film_val and ted_val (300), clean and 0 dB.
Test, run once: AMI test (1,500), 43 film clips, 1,094 TED clips; clean, 0, -5 and -10 dB.

## Baseline
Parakeet as downloaded. Earlier on the same test clips (apostrophes ignored): TED 10.0, films 20.1;
with lip re-ranking 9.2 and 19.7.

## Runs
1. **audio**: top 6 of 24 encoder layers and the output layer; AMI + LibriSpeech with noise, echo
   and a second voice. Up to 6,000 steps, early stop after 6 evaluations without a gain.
2. **av**: a lip adapter (frozen audio and lip encoders), zero-initialised so it starts as run 1.
   AMI only. Same stop rule.

## Expected
Best: audio gains 2 to 4 points on AMI and in noise; the adapter adds a few points below 0 dB.
Realistic: gains on AMI and in noise, little change on clean TED and films.
Worst: gains on AMI only and losses elsewhere; then step 0 stays the best and nothing is adopted.

## Success
Adopt a model only if it beats Parakeet on validation and does not lose on film or TED test clips
beyond noise (films: 43 clips, so several points).

## Budget
One RTX 4080 SUPER shared with two demos (about 6 GB free). Data about 30 GB downloaded, about
18 GB kept. One seed per run: small differences are not evidence.
