"""
VietCulture probe: do multilingual similarity models notice cultural meaning?

Each Vietnamese sentence is tagged with the VietCulture tagset
(KINSHIP, RESPECT, TRADITION, VALUES, IDIOM, REGIONAL) and has two English translations:
  - translation_marked: tries to keep the cultural cues (sir, Dad, Tet, the idiom's image...)
  - translation_plain:  keeps the basic message but drops those cues
As a sanity check, each sentence is also compared with the plain translation
of a *different* sentence (a wrong translation), which should score much lower.

Usage:
    python probe.py                 # runs both models, writes results/
    python probe.py --models mpnet  # run one model only
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

MODELS = {
    "mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",  # built on XLM-R
    "labse": "sentence-transformers/LaBSE",
}

DATA_PATH = Path("data/pairs.csv")
RESULTS_DIR = Path("results")


# ---------- 1. Data ----------
def load_pairs(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"id", "vietnamese", "tags", "translation_marked", "translation_plain"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    # Wrong translation for the sanity check: the next sentence's plain translation
    df["translation_wrong"] = df["translation_plain"].shift(-1).fillna(df["translation_plain"].iloc[0])
    return df


# ---------- 2. Scoring ----------
def score_pairs(df: pd.DataFrame, model_name: str, model_id: str) -> pd.DataFrame:
    from sentence_transformers import SentenceTransformer, util

    model = SentenceTransformer(model_id)
    vi = model.encode(df["vietnamese"].tolist(), convert_to_tensor=True)

    out = df[["id", "vietnamese", "tags"]].copy()
    out["model"] = model_name
    for col, key in [("translation_marked", "marked"),
                     ("translation_plain", "plain"),
                     ("translation_wrong", "wrong")]:
        en = model.encode(df[col].tolist(), convert_to_tensor=True)
        out[key] = util.cos_sim(vi, en).diagonal().cpu().numpy()
    out["plain_wins"] = out["plain"] > out["marked"]
    return out


# ---------- 3. Summary ----------
def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    return (scores.groupby("model")
            .agg(mean_marked=("marked", "mean"),
                 mean_plain=("plain", "mean"),
                 mean_wrong=("wrong", "mean"),
                 plain_wins_rate=("plain_wins", "mean"),
                 n_pairs=("id", "count"))
            .round(3))


def summarize_by_tag(scores: pd.DataFrame) -> pd.DataFrame:
    """Same summary, split by cultural tag (a sentence with two tags counts in both)."""
    exploded = scores.assign(tag=scores["tags"].str.split(";")).explode("tag")
    return (exploded.groupby(["model", "tag"])
            .agg(mean_marked=("marked", "mean"),
                 mean_plain=("plain", "mean"),
                 plain_wins_rate=("plain_wins", "mean"),
                 n_pairs=("id", "count"))
            .round(3))


# ---------- 4. Chart ----------
def plot_scores(scores: pd.DataFrame, path: Path) -> None:
    models = scores["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        s = scores[scores["model"] == m].sort_values("id")
        for _, r in s.iterrows():
            color = "tab:red" if r["plain_wins"] else "tab:gray"
            ax.plot([r["marked"], r["plain"]], [r["id"], r["id"]], color=color, lw=1)
        ax.scatter(s["marked"], s["id"], label="keeps cultural cues", zorder=3)
        ax.scatter(s["plain"], s["id"], label="drops cultural cues", zorder=3)
        ax.scatter(s["wrong"], s["id"], marker="x", color="black", label="wrong translation", zorder=3)
        ax.set_title(m)
        ax.set_xlabel("cosine similarity to the Vietnamese sentence")
        ax.set_yticks(s["id"])
    axes[0].invert_yaxis()  # shared y-axis: invert once so sentence 1 is on top
    axes[0].set_ylabel("sentence id (red line = plain translation scored higher)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- 5. Main ----------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_pairs()
    scores = pd.concat([score_pairs(df, m, MODELS[m]) for m in args.models], ignore_index=True)

    scores.round(3).to_csv(RESULTS_DIR / "scores.csv", index=False)
    summary = summarize(scores)
    summary.to_csv(RESULTS_DIR / "summary.csv")
    by_tag = summarize_by_tag(scores)
    by_tag.to_csv(RESULTS_DIR / "summary_by_tag.csv")
    plot_scores(scores, RESULTS_DIR / "scores.png")

    print(summary.to_string())
    print("\nBy cultural tag:")
    print(by_tag.to_string())
    print(f"\nSaved scores.csv, summary.csv, summary_by_tag.csv and scores.png in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
