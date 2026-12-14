"""Tests for src/tfidf.py. scikit-learn is used here for comparison only."""
import glob
import math
import os

import numpy as np
import pytest

from src import tfidf as T

ROOT = os.path.dirname(os.path.dirname(__file__))
QUERY = "Eine Geschichte über den Mond und das Meer"
RHYME_QUERY = "Meine Tochter liebt Dinosaurier, Astronauten und Reime"

# Own mini corpus, worked out by hand (no stop words involved).
MINI = ["hund bellt laut", "katze miaut laut", "hund jagt katze"]


def load_stories():
    files = sorted(glob.glob(os.path.join(ROOT, "data", "stories", "*.txt")))
    # first line = title, the rest is the story text (same as in the notebook)
    return ["\n".join(open(f, encoding="utf-8").read().strip().split("\n")[1:]) for f in files]


def test_corpus_shape_and_content():
    docs = load_stories()
    assert len(docs) == 10
    for d in docs:
        assert 70 <= len(d.split()) <= 130   # roughly 100 words each
    ix = T.TfidfIndex(docs)
    assert ix.matrix.shape == (10, len(ix.vocab))
    assert np.isfinite(ix.matrix).all()
    assert ix.vocab == sorted(set(ix.vocab))


def test_tokenize_lowercase_umlauts_no_stemming():
    assert T.tokenize("Die Räuber ÜBEN: Straße, Straßen!", stopwords=()) == ["die", "räuber", "üben", "straße", "straßen"]
    assert T.tokenize("Der Astronaut und die Astronauten") == ["astronaut", "astronauten"]  # stop words removed, forms kept


def test_hand_computed_document_frequency_and_idf():
    tokens = [T.tokenize(d, ()) for d in MINI]
    vocab = T.build_vocabulary(tokens)
    assert vocab == ["bellt", "hund", "jagt", "katze", "laut", "miaut"]
    df = T.document_frequency(tokens, vocab)
    assert df.tolist() == [1, 2, 1, 2, 2, 1]
    # by hand, N = 3
    log10 = T.idf_vector(df, 3, "log10")
    assert log10[0] == pytest.approx(math.log10(3))      # 0.47712
    assert log10[1] == pytest.approx(math.log10(1.5))    # 0.17609
    smooth = T.idf_vector(df, 3, "smooth_l2")
    assert smooth[0] == pytest.approx(math.log(4 / 2) + 1)  # 1.69315
    assert smooth[1] == pytest.approx(math.log(4 / 3) + 1)  # 1.28768


def test_hand_computed_cosine_log10():
    ix = T.TfidfIndex(MINI, "log10", stopwords=())
    # Query "hund laut": tf = 1/2 each. idf(hund) = idf(laut) = log10(1.5) = 0.17609
    q = ix.query_vector("hund laut")
    assert q[ix.vocab.index("hund")] == pytest.approx(0.5 * math.log10(1.5))
    s = ix.scores("hund laut")
    a = math.log10(1.5)
    b = math.log10(3)
    # doc1 "hund bellt laut": tf 1/3 each -> vector (bellt b/3, hund a/3, laut a/3)
    # dot with query (a/2 on hund and laut) = 2 * (a/3)(a/2) = a^2/3
    # |doc1| = sqrt(b^2 + 2a^2)/3, |q| = a*sqrt(2)/2
    expected1 = (a * a / 3) / ((math.sqrt(b * b + 2 * a * a) / 3) * (a * math.sqrt(2) / 2))
    assert s[0] == pytest.approx(expected1)
    # doc2 "katze miaut laut": shares only "laut": dot = (a/3)(a/2) = a^2/6
    # |doc2| = sqrt(a^2 + b^2 + a^2)/3
    expected2 = (a * a / 6) / ((math.sqrt(2 * a * a + b * b) / 3) * (a * math.sqrt(2) / 2))
    assert s[1] == pytest.approx(expected2)
    assert s[0] > s[1]
    # doc3 "hund jagt katze": shares only "hund" -> dot a^2/6, |doc3| = sqrt(2a^2 + b^2)/3 -> same as doc2
    assert s[2] == pytest.approx(expected2)


def test_vector_lengths_and_normalisation():
    docs = load_stories()
    ix = T.TfidfIndex(docs, "smooth_l2")
    assert ix.matrix.shape[1] == len(ix.vocab) == len(ix.idf)
    assert np.allclose(np.linalg.norm(ix.matrix, axis=1), 1.0)
    assert ix.query_vector(QUERY).shape == (len(ix.vocab),)


def test_cosine_identical_and_disjoint():
    v = np.array([[1.0, 2.0, 0.0]])
    assert T.cosine_similarity(v[0], v)[0] == pytest.approx(1.0)
    assert T.cosine_similarity(np.array([1.0, 0.0, 0.0]), np.array([[0.0, 5.0, 1.0]]))[0] == 0.0
    # zero vector gives 0, not NaN
    assert T.cosine_similarity(np.zeros(3), v)[0] == 0.0


def test_log10_word_in_every_document_has_weight_zero():
    ix = T.TfidfIndex(["hund laut", "katze laut", "vogel laut"], "log10", stopwords=())
    assert ix.idf[ix.vocab.index("laut")] == 0.0
    assert ix.matrix[:, ix.vocab.index("laut")].tolist() == [0.0, 0.0, 0.0]


def test_unknown_query_words_are_ignored():
    ix = T.TfidfIndex(load_stories())
    base = ix.scores("Dinosaurier")
    extra = ix.scores("Dinosaurier xyzzyquux plugh")
    assert np.allclose(base, extra)   # cosine is scale-free, unknown words add nothing
    assert np.all(ix.scores("xyzzyquux") == 0.0)
    # but they do count towards the query length (visible in the un-normalised log10 variant)
    ixl = T.TfidfIndex(load_stories(), "log10")
    j = ixl.vocab.index("dinosaurier")
    assert ixl.query_vector("Dinosaurier xyzzyquux")[j] == pytest.approx(ixl.query_vector("Dinosaurier")[j] / 2)


def test_ranking_independent_of_document_order():
    docs = load_stories()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(docs))
    for variant in T.VARIANTS:
        a = T.TfidfIndex(docs, variant).scores(QUERY)
        b = T.TfidfIndex([docs[i] for i in perm], variant).scores(QUERY)
        # b[k] is the score of docs[perm[k]]; undo the permutation
        restored = np.empty_like(b)
        restored[perm] = b
        assert np.allclose(a, restored)


def test_matches_scikit_learn_vectors_and_ranking():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sk_cos

    docs = load_stories()
    ix = T.TfidfIndex(docs, "smooth_l2")
    vec = TfidfVectorizer(
        lowercase=True, token_pattern=r"[a-zäöüß]+", stop_words=sorted(T.STOPWORDS),
        smooth_idf=True, sublinear_tf=False, norm="l2", use_idf=True,
    )
    X = vec.fit_transform(docs)
    assert list(vec.get_feature_names_out()) == ix.vocab
    assert np.allclose(X.toarray(), ix.matrix)
    assert np.allclose(vec.idf_, ix.idf)
    for q in [QUERY, RHYME_QUERY, "Piraten Schatz", "Astronaut"]:
        sk = sk_cos(vec.transform([q]), X).ravel()
        mine = ix.scores(q)
        assert np.allclose(sk, mine)
        assert [i for i, _ in ix.search(q)][:3] == list(np.argsort(-sk, kind="stable")[:3])


def test_main_query_expected_top_documents():
    docs = load_stories()
    for variant in T.VARIANTS:
        ix = T.TfidfIndex(docs, variant)
        assert ix.query_tokens(QUERY) == ["geschichte", "mond", "meer"]
        assert [i for i, _ in ix.search(QUERY)][0] == 9          # the sea story wins
        # the rhyme query: dinosaur and astronaut stories first, rhyme story only 3rd
        order = [i for i, _ in ix.search(RHYME_QUERY)]
        assert set(order[:2]) == {2, 3} and order[2] == 4


def test_cosine_ignores_document_length_scale():
    # a document repeated twice has the same direction, so the same cosine
    docs = load_stories()
    ix1 = T.TfidfIndex(docs[:3] + [docs[3]], "log10")
    ix2 = T.TfidfIndex(docs[:3] + [docs[3] + " " + docs[3]], "log10")
    q = "Astronauten Rakete"
    # idf is identical (same df), tf = count/len is identical -> equal vectors
    assert ix1.scores(q)[3] == pytest.approx(ix2.scores(q)[3])
