"""What there is around a commercial break that isn't the show (a bumper, a sponsor card, a look at the stadium): training
for `adbreak_model::around`, which cuts the time around each break into shots, computes their columns and chooses the
moment the show is back (or stopped). Only the two models are learned here: a picture score for a shot, and trees on
the shots' columns and that score.

The truth is what is labelled right after a break, or right before it, whatever its kind: from the break's edge on
through every label that touches it, and before a break in a game back to where its last play was over (its lead-in).
Learned only from recordings that label bumpers, from the breaks as labelled and as a model that hasn't seen the
recording finds them: a recorder has the second, whose edges are often some seconds off.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import adbreak_rs as R
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from . import export as E

# How the scores are read (adbreak_model::around::Post). A second of show skipped is as bad as four of filler watched: four
# offers in five are then right to within 2 s.
POST = {"lose": 4.0, "trust": 0.6, "min_len": 4.0}
FOLDS = 5
# Labels this close touch. Commercials this close, with nothing unlabelled between them, are one break; shorter breaks
# aren't used.
GAP, JOIN, SHORTEST = 2.0, 15.0, 20.0
# A game's last play before a break counts this many times: it is one shot among a dozen, often a kick (as wide and steady
# as a look at the stadium), and the one a viewer mustn't miss. Cross-validated: 5 s of play skipped in 89 breaks, not 43.
LAST_PLAY = 8.0


def usable(d: E.Data) -> bool:
    return bool(d.rec.labels and d.rec.labels["reviewed"] and "bumper" in d.rec.labels.get("labelled_kinds", []))


def reach(labels: list[dict], edge: float, after: bool) -> float:
    """The far end of what is labelled from a break's edge on: after it, or before it (going back). An edge inside a
    label starts from there."""
    way, x, moved = (1 if after else -1), edge, True
    while moved:
        moved = False
        for b in labels:
            near, far = (b["start"], b["end"]) if after else (b["end"], b["start"])
            if (near - x) * way <= GAP and (far - x) * way > 0.05:
                x, moved = far, True
    return x


def lead_in(spans: list[dict], edge: float) -> float:
    """Where the last play before the break at `edge` was over, or `edge`. Found breaks are matched as well: some start
    a few seconds off."""
    near = [s["start"] for s in spans if abs(s["end"] - edge) <= JOIN and s["start"] < edge]
    return min(near, default=edge)


def labelled_breaks(labels: list[dict]) -> list[tuple[float, float]]:
    """The commercial breaks as a viewer meets them: labelled commercials with only other labels between them are one."""
    out: list[list[float]] = []
    for a, z in sorted((b["start"], b["end"]) for b in labels if b.get("kind", "ad") == "ad"):
        if out and a - out[-1][1] <= JOIN and reach(labels, out[-1][1], True) >= a - GAP:
            out[-1][1] = max(z, out[-1][1])
        else:
            out.append([a, z])
    return [(a, z) for a, z in out if z - a >= SHORTEST]


@dataclass
class Example:
    """One side of a break of one recording."""

    rec: str
    found: bool  # as a model found the break, rather than as labelled
    side: object  # adbreak_rs.Side
    truth: float  # where the show is back, or stopped
    played: bool = False  # stopped with a game's last play before the break (a lead-in is labelled)

    def __post_init__(self):
        self.after, self.edge, self.spans = self.side.after, self.side.edge, self.side.spans
        way = 1 if self.after else -1
        # Never past the last shot (the next break, or as far as is looked).
        last = self.spans[-1][1 if self.after else 0]
        self.truth = min(self.truth * way, last * way) * way
        self.filler = np.array([((a + z) / 2 - self.truth) * way < 0 for a, z in self.spans])
        self.weight = np.sqrt(np.clip([z - a for a, z in self.spans], 0.5, 10))
        if self.played and not self.filler.all():
            self.weight[np.argmin(self.filler)] *= LAST_PLAY
        self.pictures = self.side.embeddings()


def edges_of(d: E.Data) -> list[float]:
    return [float(e) for e in d.edges if e > -1e8]


def sides(x: np.ndarray, cap: np.ndarray, av: np.ndarray, edges: list[float], scores: list[np.ndarray], breaks: list) -> list:
    def f(a):
        return np.ascontiguousarray(a, np.float64)

    columns = [f(cap[:, i]) for i in range(4)] + [f(av[:, i]) for i in range(2)]
    return R.around(np.ascontiguousarray(x, np.float32), columns, edges, [f(s) for s in scores], [tuple(b) for b in breaks])


def out_of_fold(labelled: list[E.Data], data: list[E.Data]) -> dict[str, list[np.ndarray]]:
    """Each recording's scores (break, bumper, ad read, live play) from models that haven't seen it. `labelled` have
    their breaks labelled; live play also learns from the rest of `data`."""
    out = {}
    ordered = sorted(labelled, key=lambda d: d.rec.id)
    for i in range(FOLDS):
        test = ordered[i::FOLDS]
        if not any(usable(d) for d in test):
            continue
        ids = {d.rec.id for d in test}
        train = [d for d in ordered if d.rec.id not in ids]
        ad, kinds = E.train_head(train, "ad"), [E.train_head(train, k) for k in ("bumper", "ad_read")]
        play = E.play_model([d for d in data if d.rec.id not in ids])
        for d in test:
            if usable(d) and play is not None:
                out[d.rec.id] = [E.predict_head(h, d)[1] for h in (ad, *kinds)] + [play.predict_proba(d.x)[:, 1]]
    return out


def examples(d: E.Data, scores: list[np.ndarray]) -> list[Example]:
    labels = d.rec.labels["breaks"]
    true, edges = labelled_breaks(labels), edges_of(d)
    found = [b for b in E.to_breaks(scores[0], edges, black=d.av[:, 0])
             if any(min(b[1], z) - max(b[0], a) > 0.5 * min(b[1] - b[0], z - a) for a, z in true)]
    spans = d.rec.labels["reviewed"]
    out = []
    for breaks, as_found in ((true, False), (found, True)):
        for s in sides(d.x, d.cap, d.av, edges, scores, breaks):
            if any(r["start"] <= s.edge <= r["end"] for r in spans) and not any(x["start"] <= s.edge <= x["end"] for x in d.rec.labels.get("excluded", [])):
                played = s.edge if s.after else lead_in(d.rec.labels.get("lead_ins") or [], s.edge)
                truth = reach(labels, s.edge, s.after)
                out.append(Example(d.rec.id, as_found, s, truth if s.after else min(truth, played), played < s.edge))
    return out


def picture_model(x: list[Example]) -> LogisticRegression:
    return LogisticRegression(C=0.3, max_iter=1000, class_weight="balanced").fit(
        np.concatenate([e.pictures for e in x]), np.concatenate([e.filler for e in x]), np.concatenate([e.weight for e in x]))


def train(x: list[Example]) -> tuple[LogisticRegression, HistGradientBoostingClassifier]:
    """The picture score, and the trees, which learn from picture scores of recordings the score hadn't seen."""
    recs = sorted({e.rec for e in x})
    order = np.random.default_rng(0).permutation(recs)
    score = {}
    for i in range(min(FOLDS, len(recs))):
        out = set(order[i::FOLDS])
        m = picture_model([e for e in x if e.rec not in out])
        score |= {id(e): m.decision_function(e.pictures) for e in x if e.rec in out}
    rows = np.concatenate([e.side.rows(score[id(e)].astype(np.float64)) for e in x])
    trees = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=25, l2_regularization=5.0,
                                           max_features=0.4, early_stopping=False, random_state=0)
    return picture_model(x), trees.fit(rows, np.concatenate([e.filler for e in x]), np.concatenate([e.weight for e in x]))


def predict(model, side, pictures: np.ndarray) -> np.ndarray:
    picture, trees = model
    return trees.predict_proba(side.rows(picture.decision_function(pictures).astype(np.float64)))[:, 1]


def export(model) -> dict:
    """The model file's `around`."""
    picture, trees = model
    baseline, tj = E.trees_json(trees)
    return {"picture_coef": [float(c) for c in picture.coef_[0]], "picture_intercept": float(picture.intercept_[0]), "columns": R.around_columns(),
            "baseline": baseline, "trees": tj, "post": POST}


def score(x: list[tuple[Example, float]]) -> dict:
    """What choosing these moments does: the share of filler skipped, the show skipped (s), the offers, and the share
    of them that skip at most 2 s of the show."""
    skipped = [(abs(at - e.edge), abs(e.truth - e.edge)) for e, at in x]
    offers = [(m, t) for m, t in skipped if m > 0]
    return {"reached": sum(min(m, t) for m, t in skipped) / max(1e-9, sum(t for _, t in skipped)), "lost": sum(max(0, m - t) for m, t in skipped),
            "offers": len(offers), "right": sum(m - t <= 2 for m, t in offers) / max(1, len(offers))}


def cross_validate(x: list[Example], repeats: int = 3) -> list[tuple[Example, list[np.ndarray]]]:
    """The breaks a model found, each shot scored by around-break models that haven't seen the recording: `repeats`
    times, over different folds."""
    names = sorted({e.rec for e in x})
    filler: dict[int, list] = {}
    for seed in range(repeats):
        order = np.random.default_rng(seed).permutation(names)
        for i in range(FOLDS):
            out = set(order[i::FOLDS])
            m = train([e for e in x if e.rec not in out])
            for e in x:
                if e.found and e.rec in out:
                    filler.setdefault(id(e), []).append(predict(m, e.side, e.pictures))
    return [(e, filler[id(e)]) for e in x if e.found]


def report(found: list[tuple[Example, list[np.ndarray]]]) -> None:
    for after in (True, False):
        side = [(e, p) for e, p in found if e.after == after]
        print(f"{'after' if after else 'before'} {len(side)} breaks: {sum(abs(e.truth - e.edge) for e, _ in side):.0f} s of filler")
        for lose in (2.0, POST["lose"], 8.0):
            post = json.dumps(POST | {"lose": lose})
            r = [score([(e, e.side.choose(p[k].tolist(), post)) for e, p in side]) for k in range(len(side[0][1]))]
            m = {k: float(np.mean([q[k] for q in r])) for k in r[0]}
            print(f"  lose {lose:g}: {m['reached']:.0%} of it skipped, {m['lost']:.0f} s of show too; {m['offers']:.0f} offers, {m['right']:.0%} right")


def evaluate(recs: list) -> None:
    """Every recording that labels bumpers, by models that haven't seen it: what skipping the filler around the breaks
    a model found would do."""
    data = [E.Data(r) for r in recs if r.features(E.RUST).with_suffix(".json").exists()]
    labelled = [d for d in data if (d.y != E.IGNORE).any()]
    scores = out_of_fold(labelled, data)
    x = [e for d in labelled if d.rec.id in scores for e in examples(d, scores[d.rec.id])]
    if len({e.rec for e in x}) < FOLDS:
        raise SystemExit(f"needs {FOLDS} recordings that label bumpers")
    report(cross_validate(x))
