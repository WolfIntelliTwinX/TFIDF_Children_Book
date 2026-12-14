# TF-IDF and Cosine Similarity for Understanding – Searching Ten Children's Stories

> **Note:** This repository is primarily a personal learning aid. I use it to
> learn and understand machine learning. It was built with the help of AI
> (details at the end of this README).

![Animation in six frames: the wish "Eine Geschichte über den Mond und das Meer" is cut into tokens, mapped onto a 389-word vocabulary, turned into a TF-IDF vector, compared with the story vectors, shown as angles and finally as a ranking.](assets/tfidf_story_search.gif)

*One query, six steps: text → tokens → vocabulary → vectors → angles → ranking. Smoothed-IDF variant with L2 normalisation; each frame is shown for 1.6 seconds.*

Interactive page: follows in a later commit.

## The question

A child asks for *"Eine Geschichte über den Mond und das Meer"* (a story about the moon and the sea). Which of ten short German children's stories fits best?

1. Which story wins, and **which words carry the similarity**?
2. What do IDF, stop words and the TF weighting change in the ranking?
3. Where does TF-IDF fail (word forms, synonyms)?
4. How stable is the ranking when the query changes slightly?

## Results

Setup: 10 stories (88–102 words each), 389 distinct words after lower-casing and removing the words of a 60-word stop list, no stemming. Query tokens: *geschichte*, *mond*, *meer*; *geschichte* is not in the vocabulary, so only *mond* (in 4 stories) and *meer* (in 2 stories) count. All numbers come from `assets/results.json`, written by the notebook.

| Rank | Story | cosine (smoothed IDF, L2) | angle |
|---|---|---|---|
| 1 | 10 The little wave (sea) | 0.238 | 76.2° |
| 2 | 2 The hedgehog and the moon (forest) | 0.129 | 82.6° |
| 3 | 5 Rhyme world | 0.105 | 84.0° |
| 4 | 7 The train (ends at the sea) | 0.081 | 85.4° |
| 5 | 9 The dragon (dreams of the moon) | 0.048 | 87.2° |
| 6–10 | the other five stories | 0.000 | 90° |

![Cosine similarity of the query with each story, for the two IDF variants.](assets/ranking.png)

- **The sea story wins with both words:** *meer* adds 0.183 and *mond* 0.055 to its cosine of 0.238.
- **Places 2 to 5 are mixed cases and distractors.** The forest story says *Mond* three times; the rhyme story twice in its first line; the train story mentions *Meer* once at the end; the dragon dreams of the *Mond* once. None of them is about the moon *and* the sea.
- **IDF at work:** *meer* is rarer than *mond* (2 vs 4 stories), so it gets the larger weight (IDF 2.30 vs 1.79). With log10 IDF the gap is larger (0.70 vs 0.40), and the train story (*Meer*) moves ahead of the forest story (*Mond*): 0.076 vs 0.066.
- **All angles are close to 90°** because the vectors have 389 dimensions and the query has only 2 non-zero entries.

![Stacked bars: which query words make the five best stories similar to the query.](assets/contributions.png)

### Experiment A – what does each part do?

Rank agreement is the Spearman correlation between the 10 similarity scores of a variant and the baseline.

| Variant | Top 3 stories | Spearman vs baseline |
|---|---|---|
| baseline (smoothed IDF, L2) | 10, 2, 5 | 1.000 |
| log10 IDF | 10, 7, 2 | 0.959 |
| no IDF | 10, 2, 5 | 1.000 |
| keep stop words | 10, 2, 5 | 0.640 |
| keep stop words, log10 IDF | 10, 2, 7 | 0.808 |
| TF binary (0/1) | 10, 7, 2 | 0.931 |
| TF 1 + ln(count) | 10, 2, 5 | 1.000 |
| TF raw count | 10, 2, 5 | 1.000 |

- Keeping the stop words changes the ranking most (0.640): *eine*, *über*, *den*, *und*, *das* then count as query words and give the stories without moon or sea a score above 0 (the top 3 stay the same).
- Switching IDF off does **not** change the ranking for this query: with only two query words, how often each word occurs decides the order. IDF matters more for longer queries (see the rhyme case below, where the IDF of *astronauten* decides the winner).
- Raw counts give exactly the baseline: the smoothed variant rescales every vector to length 1, so dividing the counts by the story length changes nothing. With binary TF the forest story loses the advantage of its three *Mond*.

### Interesting use cases

| Query | Best stories (smoothed IDF) | What it shows |
|---|---|---|
| *Meine Tochter liebt Dinosaurier, Astronauten und Reime* | 4 Astronauts 0.255, 3 Dinosaurs 0.236, **5 Rhymes 0.069** | The rhyme story is only 3rd: it has *reim*, *reimen*, *reime*, *reimewelt*, and only the exact form *reime* matches. *liebt* is not in the vocabulary (the dinosaur story has *liebte*). |
| *Eine Reise mit der Rakete zum Mond* | **9 Dragon 0.156**, 4 Astronauts 0.130 | The short dragon story mentions *Reise*, *Rakete* and *Mond* once each and beats the astronaut story (*Rakete* twice). With log10 IDF the astronaut story is just ahead (0.125 vs 0.120). |
| *Kinder, Mond und Meer* | 10 Sea 0.259, **1 Construction site 0.124** | A distractor: the digger story says *Kinder* twice and is 2nd. |
| *Tiere, die nachts schlafen* | 8 Farm 0.157, 9 Dragon 0.069 | The forest story is full of animals but never uses the word *Tiere* (only its file name does) and says *schläft*, not *schlafen*: it scores 0. |
| *Astronaut*, *Raumfahrer* | only 9 Dragon 0.119 | Singular and synonym: neither finds the astronaut story, which uses *Astronauten* and *Astronautin*. |

### Experiment B – limits: word forms and synonyms

| Query word | Stories with cosine > 0 | Best story |
|---|---|---|
| Astronauten | 1 | 4 Astronauts (0.472) |
| Astronaut | 1 | **9 Dragon** (0.119), not the astronaut story |
| Raumfahrer | 1 | **9 Dragon** (0.119), not the astronaut story |
| Reim / Reime | 1 / 1 | 5 Rhymes (0.387 / 0.129) |
| Dinosaurierbaby, Kapitänstochter | 0 | – (not in the vocabulary) |

TF-IDF only matches identical strings. The singular *Astronaut* and the synonym *Raumfahrer* both find only the dragon story, where each appears once.

### Experiment C – stability of the ranking (100 seeds)

- Dropping one query word: without *mond* only the sea and the train story match (sea first); without *meer* the forest story wins.
- Random changes (each query word dropped with probability 0.3, one random vocabulary word added with probability 0.5; seeds 0–99): the sea story still wins in 71 of 100 runs, the forest story in 23, the rhyme and the train story in 2 each, the construction-site and the astronaut story in 1 each. Spearman correlation with the baseline ranking: mean 0.835, minimum 0.215, maximum 1.0.

![Number of seeds in which each story wins under random query changes.](assets/stability.png)

### Experiment D – document length

Repeating the astronaut story k = 1 … 5 times makes the raw dot product with the query *astronauten rakete* grow from 4.977 to 24.886, while the cosine stays at 0.501. Only the direction of a vector counts, not its length.

![Raw dot product grows with story length, cosine similarity does not.](assets/length.png)

## How it works

1. **Tokens:** lower-case, split into letter runs (umlauts and ß count as letters), drop stop words from a small hand-written list. No stemming.
2. **Vocabulary:** all distinct tokens, sorted; the position is the vector index (389 words).
3. **Document frequency** df(w) = number of stories containing w; **IDF**:
   smoothed `idf = ln((1 + N) / (1 + df)) + 1`, or `idf = log10(N / df)` (a word in every story would get weight 0; here none does).
4. **TF** = count / number of tokens in the story.
5. **TF-IDF vector** = TF · IDF per word; in the smoothed variant each vector is then scaled to length 1.
6. **Cosine similarity** = (q · d) / (‖q‖ ‖d‖). A word adds `q_j d_j / (‖q‖ ‖d‖)` to the sum, which gives the per-word breakdown.
7. **Angle** = arccos(cosine).

Decisions: query words that are not in the vocabulary carry no weight but still count towards the query length (this only changes the printed numbers, never the ranking, because the cosine ignores the scale of a vector). A vector of length 0 has cosine 0.

![TF-IDF values of the query words in each story.](assets/tfidf_matrix.png)
![Angle of each story to the query (the angles between the stories are not to scale).](assets/angles.png)
![Document frequency and IDF of some words.](assets/df_idf.png)

Everything is plain NumPy in `src/tfidf.py`, one function per step. The notebook `notebooks/tfidf-story-search.ipynb` is the centre of the project: it loads the stories, shows the code with `inspect.getsource`, produces every figure and runs the experiments. `python -m src.make_all` runs the notebook and saves it with its outputs. scikit-learn is only used for comparison: `TfidfVectorizer` (smoothed IDF, L2, same token pattern and stop words) gives the same vocabulary, IDF values, document vectors (maximum difference 1.1e-16) and ranking.

## What I learned

- TF-IDF does not handle singular and plural: for the model, *Astronaut* and *Astronauten* are two different words. I noticed this the first time I played through the example.
- Synonyms are not recognised either: *Raumfahrer* does not find the astronaut story. Normally a synonym database helps with this.
- I expected the best story to have a very small angle to the query (about 5°). It is 76° away. The query has only two words that count (*mond*, *meer*), while the sea story has 46 different words. Most of the length of the story vector lies in words that are not in the query, and those add nothing to the dot product. Rule of thumb: if query and story share k of the story's n roughly equally weighted words, cos ≈ √(k/n); with k = 2 and n = 46 that is about 0.21, close to the real 0.238. So the absolute cosine says little; what matters is the ranking. With longer texts the angles to a short query get even larger.

<!-- To be continued by me. -->

## Limitations

- **Toy corpus:** ten self-made stories of about 100 words, written on purpose so that the method shows clearly (clear matches, mixed cases, distractors). The results show the method, not the quality of a search engine.
- **No word forms, no meaning:** *Astronaut*, *Astronauten* and *Astronautin* are three different words; *Raumfahrer* is unrelated to *Astronaut*. Compound words (*Bauerntochter*) do not match their parts (*Tochter*). A stemmer or lemmatiser and a synonym list would reduce this; they are left out on purpose.
- **Only the text counts:** titles and file names are not part of the vectors.
- **Short query:** the main query has only two words that are in the vocabulary, so one word decides most of the ranking; dropping *meer* changes the winner, and one shared word such as *Kinder* is enough for a high rank.
- **Stop word list** is short and hand-written for this corpus; the ranking depends on it (Experiment A).
- **Stability experiment:** the perturbation (drop words, add a random word) is one choice among many.
- **Not compared with real search engines** and not tuned: no BM25, no stemming, no embeddings.

## How to run

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m src.make_all
pytest -q
```

`python -m src.make_all` executes the notebook, writes all figures and `assets/results.json`, and saves the notebook with its outputs.

## Data

**Ten short children's stories (German)**, written for this project with the help of AI (Claude, Anthropic), 2026. They are original texts about invented characters and contain no real persons.
Source: `data/stories/` in this repository (no download needed).
License: CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/
Changes: none. The first line of each file is the title, the rest is the story.

The stories were generated for this demonstration: they were written so that the method can be shown as clearly as possible, with a clear match for some words, mixed cases (stories that share only one word with a query) and distractors (stories that share a word but are about something else).

<!-- To be confirmed by me: I read the stories. -->

The corpus is a toy corpus: it shows the method, not the quality of a search. The MIT license in `LICENSE` covers the code only; the stories are CC0.

## About this project

I built this project to learn and understand machine learning.

**Use of AI:** I created this project with the help of Claude (Anthropic). The AI wrote the stories, the code, the notebook, the figures and most of the text.

**My part:** Step-by-step guideline of the TFIDF Workflow. Review of each single step and calculation procedure. Accompaning hand calculation and verification of calculation results. 

This is a learning project and may contain mistakes. Feedback is welcome.
