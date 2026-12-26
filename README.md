# VietCulture probe: do similarity models notice cultural meaning in translation?

A small experiment I ran while reading about the **VietCulture** UROP project (annotating and evaluating cultural meaning in Vietnamese–English translation).

## The question

Vietnamese sentences often carry cultural meaning that the English translation can drop, even when the basic message is right:

| | |
|---|---|
| Vietnamese | Dạ, để em báo lại với anh ạ. |
| Tagged | [Dạ]{RESPECT}, để [em]{KINSHIP} báo lại với [anh]{KINSHIP} [ạ]{RESPECT}. |
| English | I'll let you know. |
| Assessment | Lost or altered: the relational address and politeness markers are gone. |

If we judge translations with a multilingual sentence-similarity model, **does the score notice this loss?**

## What I did

1. Wrote 20 short Vietnamese sentences in [`data/pairs.csv`](data/pairs.csv) and tagged the cultural expressions with the project's tagset:

   | Tag | Covers | Sentences |
   |---|---|---|
   | KINSHIP | relational address (*anh, chị, em, con, cháu, bác...*) | 17 |
   | RESPECT | politeness and hierarchy (*dạ, ạ, thưa, mời, xin phép...*) | 15 |
   | TRADITION | Tet, ancestor worship, lucky money | 2 |
   | VALUES | community and family values | 3 |
   | IDIOM | proverbs and their imagery | 2 |
   | REGIONAL | not covered yet | 0 |

2. For each sentence, wrote two English translations:
   - **marked**: tries to keep the cultural cues (*sir, Dad, Tet, the proverb's image...*)
   - **plain**: same basic message, cues dropped
3. Scored each Vietnamese–English pair with cosine similarity using two multilingual models:
   - `paraphrase-multilingual-mpnet-base-v2` (built on XLM-R)
   - `LaBSE`
4. As a sanity check, also scored each Vietnamese sentence against a **wrong** translation (another sentence's English), which should score much lower.

## Results

| Model | Mean score, marked | Mean score, plain | Mean score, wrong | Plain scored higher |
|---|---|---|---|---|
| mpnet | 0.783 | 0.715 | 0.332 | 6 / 20 |
| LaBSE | 0.749 | 0.600 | 0.225 | 0 / 20 |

![scores](results/scores.png)

Results by tag are in [`results/summary_by_tag.csv`](results/summary_by_tag.csv).

**What I see:** Both models clearly separate correct translations from wrong ones. Contrary to what I expected, they usually scored the culturally marked translation higher: LaBSE in all 20 pairs and mpnet in 14 of 20. However, mpnet barely distinguished translations that kept or dropped kinship terms (0.778 vs 0.748) and preferred the plain version for both TRADITION sentences.

Looking at the data, my "plain" translations often drop content as well as cultural cues (e.g. *"Got it."* for *"Dạ, em hiểu rồi ạ."*), so part of the gap probably comes from content rather than culture. A fairer test would compare translations that differ only in the cultural words.

## Limitations

- Only 20 sentences, written and tagged by one person (me), so this is a quick probe, not a conclusion. Some tags have only 2–3 examples, and REGIONAL has none.
- English has no exact equivalent for *anh / chị / em*; my "marked" translations are one attempt, and words like *sir* can sound unnatural.
- With a single annotator, there is no way to check whether others would tag the same spans the same way.
- Cosine similarity was designed to compare meaning, not cultural cues, so this mainly shows **why** a dedicated annotated dataset and model are needed.

## What I'd like to learn next

- How to write annotation guidelines clear enough that independent annotators agree (inter-annotator agreement).
- Whether a model fine-tuned on annotated pairs (e.g. XLM-R) can detect when cultural meaning is lost.

## How to run

Open [`run_on_colab.ipynb`](run_on_colab.ipynb) in Google Colab, or locally:

```bash
pip install -r requirements.txt
python probe.py
```

Outputs go to `results/`: `scores.csv` (every pair), `summary.csv` (averages), `summary_by_tag.csv` (averages per tag) and `scores.png` (chart).

---
Khuc Nhat Minh · Data Science, VinUniversity
