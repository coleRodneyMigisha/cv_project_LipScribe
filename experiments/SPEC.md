# Parakeet with better lips: the unattended Alienware run

Date: 24 December 2026 (replaces the plan of 8 December) · Status: approved, waiting for the machine

## Goal
Lower the word error rate (WER) of Parakeet with lips on real conversational English. ws_v5 is left
as it is. The run recommends; it never changes a live demo.

## Data
TED is dropped: no TED clip trains, chooses or scores anything from here on (decision of 24 December).

| Data | Use | Licence |
|---|---|---|
| AMI meetings, 48 train / 8 dev / 12 test (official split) | headset audio and close-up video | CC BY 4.0 |
| LibriSpeech train-clean-100 (12,000 utterances) | audio only | CC BY 4.0 |
| MUSAN noise, OpenSLR 28 room responses, other voices | augmentation | allow this use with credit |
| Film clips (film_val, film_test) | choosing and scoring only | copyrighted, not shared |

Published weights: Parakeet CTC 0.6b (CC BY 4.0), Auto-AVSR, USR 2.0 (code MIT). The last two were
trained by their authors on data that includes TED talks (LRS3): research use only.

## Metric and locked evaluation
Mean WER; apostrophes and fillers ignored. Selection: 600 AMI dev clips and film_val. Test, once,
after the choice is written to `runs_pk/lips/lock.json`: 1,500 AMI test clips and film_test at
clean, 0, -5 and -10 dB. Intervals: paired bootstrap, by speaker on AMI, by clip on film.

## Baseline
Parakeet as downloaded, on the same clips.

## Runs, in order
| Step | Hypothesis | Rule |
|---|---|---|
| audio | adapting the top 6 of 24 layers to meetings helps on AMI and in noise | 6,000 steps, stop after 6 evaluations without a gain |
| av | a lip adapter on Auto-AVSR features helps below 0 dB | same |
| compare | USR 2.0 reads lips better than Auto-AVSR does without its decoder | wins if the 95 % interval on AMI dev is below 0 and the mean over both sets is lower |
| combine | re-ranking with a better lip model, or a word vote, beats any single model | the simplest system within 0.1 points of the best |
| av_usr | the adapter does better on USR 2.0 features | only if USR 2.0 won |
| test, report | | once |

A run from 9 December goes on only if its best model is the same without TED; if not it is set
aside (`*_chosen_with_ted`) and trained again.

## Expected
Best: 3 to 4 points on AMI and more in noise. Realistic: 1 to 2 points on AMI, gains below 0 dB, no
measurable change on film. Worst: no system beats Parakeet and the report says so.

## Budget and stop rule
72 hours of running time on one RTX 4080 SUPER, the last 8 kept for the test and report. One seed per
run. The public demo stays up; the private one is paused and brought back at the end.

## How to run
`bash backend/alienware.sh` on the laptop; see backend/README.md.
