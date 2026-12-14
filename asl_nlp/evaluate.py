"""Compare the rule-based converter with the T5 refiner.

    python -m asl_nlp.evaluate             # writes results/nlp/

Two experiments are reported.

1. Hand-written sentences: gloss sequences with accepted English references. The test
   split was written before either system was tuned and was scored only for the report.
2. Recognizer streams: the gloss sequences the LSTM actually produced for the sentence
   prompts in ``results/vocabulary/sentences.json``, including its recognition errors.
"""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from . import compare
from .data import load_eval
from .guard import check, words
from .rules import convert
from .t5 import CHECKPOINT, PRETRAINED, T5Refiner

ROOT = Path(__file__).resolve().parent.parent
SYSTEMS = {"builtin": "Built-in dashboard grammar", "rules": "Rule-based converter",
           "t5_pretrained": "T5, pretrained only", "t5": "T5, fine-tuned",
           "t5_checked": "T5, fine-tuned, meaning check", "hybrid": "Combined (displayed)"}
COLORS = {"builtin": "#9c9c9c", "rules": "#257de0", "t5_pretrained": "#f2a600", "t5": "#f47230",
          "t5_checked": "#ee7fac", "hybrid": "#00b894"}


SHORT = {"builtin": "Built-in", "rules": "Rules", "t5_pretrained": "T5\npretrained", "t5": "T5\nfine-tuned",
         "t5_checked": "T5 +\ncheck", "hybrid": "Combined"}


def normal(text):
    return " ".join(words(text or "")) + ("?" if (text or "").strip().endswith("?") else "")


def chrf(candidate, reference, order=6, beta=2.0):
    """Character n-gram F-score (chrF) between two strings, 0 to 1."""
    candidate, reference = normal(candidate).replace(" ", ""), normal(reference).replace(" ", "")
    scores = []
    for n in range(1, order + 1):
        left = Counter(candidate[i:i + n] for i in range(len(candidate) - n + 1))
        right = Counter(reference[i:i + n] for i in range(len(reference) - n + 1))
        if not left or not right:
            continue
        overlap = sum((left & right).values())
        precision, recall = overlap / sum(left.values()), overlap / sum(right.values())
        scores.append(0.0 if not overlap else (1 + beta ** 2) * precision * recall / (beta ** 2 * precision + recall))
    return sum(scores) / len(scores) if scores else 0.0


def error_types(glosses, text, references):
    """Name what is wrong with an output that matches no reference."""
    if not text:
        return ["no output"]
    verdict = check(glosses, text)
    found = [*(["dropped sign"] if verdict.missing else []), *(["added content"] if verdict.added else []),
             *([] if verdict.negation_kept else ["negation changed"])]
    if text.strip().endswith("?") != references[0].strip().endswith("?"):
        found.append("statement/question confusion")
    return found or ["grammar or word choice"]


def timed(function, glosses):
    start = time.perf_counter()
    text = function(glosses)
    return text or "", (time.perf_counter() - start) * 1000


def build_systems(pretrained=True):
    from sentence_rules import refine as builtin  # the dashboard's own small grammar

    fine_tuned = T5Refiner(CHECKPOINT)
    systems = {"builtin": builtin, "rules": lambda glosses: convert(glosses).text,
               "t5": fine_tuned, "t5_checked": lambda glosses: compare(glosses, fine_tuned, "t5").final,
               "hybrid": lambda glosses: compare(glosses, fine_tuned).final}
    if pretrained:
        systems["t5_pretrained"] = T5Refiner(PRETRAINED)
    return {name: systems[name] for name in SYSTEMS if name in systems}


def score_sentences(systems, items):
    report, rows = {}, []
    outputs = {name: [timed(function, item["glosses"]) for item in items] for name, function in systems.items()}
    for name in systems:
        groups = {"all": list(range(len(items)))}
        for index, item in enumerate(items):
            groups.setdefault(item["category"], []).append(index)
        summary = {}
        errors = Counter()
        for group, indexes in groups.items():
            exact = preserved = produced = 0
            quality = []
            for index in indexes:
                item, (text, _) = items[index], outputs[name][index]
                hit = normal(text) in {normal(reference) for reference in item["references"]}
                exact += hit
                produced += bool(text)
                preserved += bool(text) and check(item["glosses"], text).preserved
                quality.append(max(chrf(text, reference) for reference in item["references"]))
                if group == "all" and not hit:
                    errors.update(error_types(item["glosses"], text, item["references"]))
            summary[group] = {"sentences": len(indexes), "exact": exact, "exact_rate": round(exact / len(indexes), 4),
                              "chrf": round(sum(quality) / len(quality), 4), "with_output": produced,
                              "meaning_preserved": preserved}
        summary["errors"] = dict(errors.most_common())
        summary["median_ms"] = round(statistics.median(ms for _, ms in outputs[name]), 2)
        report[name] = summary
    for index, item in enumerate(items):
        rows.append({"glosses": item["glosses"], "category": item["category"], "references": item["references"],
                     **{name: outputs[name][index][0] for name in systems}})
    return report, rows


def score_streams(systems, path):
    """Score every system on the gloss sequences the recognizer actually produced."""
    prompts = json.loads(path.read_text())["prompts"]
    attempts = [(prompt["target"], prompt["english_target"], attempt["reference"], attempt["actual"])
                for prompt in prompts for attempt in prompt["attempts"]]
    report = {"streams": len(attempts),
              "recognized_exactly": sum(reference == actual for _, _, reference, actual in attempts),
              "empty": sum(not actual for *_, actual in attempts)}
    rows = []
    for name, function in systems.items():
        counts = Counter()
        for prompt, target, reference, actual in attempts:
            text = function(actual) or "" if actual else ""
            correct = bool(text) and normal(text) in {normal(prompt), normal(target)}
            clean = reference == actual
            counts["matches_intended_sentence"] += correct
            counts["correct_when_recognized_exactly"] += correct and clean
            counts["recovered_despite_recognition_error"] += correct and not clean
            counts["sentence_from_wrong_signs"] += bool(text) and not correct and not clean
            counts["no_output"] += not text
            rows.append({"system": name, "signed": reference, "recognized": actual, "intended": prompt, "output": text})
        report[name] = dict(counts)
    return report, rows


def figure(sentences, streams, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name in SYSTEMS if name in sentences]
    groups = ["all", "core", "extended", "oov", "noisy"]
    titles = ["All test\nsentences", "Dashboard\nvocabulary", "Extended\nvocabulary", "Unseen\nwords", "Recognizer\nartifacts"]
    figure_, (left, right) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    width = 0.8 / len(names)
    for offset, name in enumerate(names):
        values = [100 * sentences[name][group]["exact_rate"] for group in groups]
        bars = left.bar([x + offset * width for x in range(len(groups))], values, width * 0.92, label=SYSTEMS[name],
                        color=COLORS[name])
        left.text(offset * width, values[0] + 1.5, f"{values[0]:.0f}", ha="center", fontsize=8, color="#191919")
    left.set_xticks([x + width * (len(names) - 1) / 2 for x in range(len(groups))], titles)
    left.set_ylabel("Sentences matching a reference (%)")
    left.set_ylim(0, 108)
    left.set_title("Hand-written test sentences", loc="left", fontsize=11, fontweight="bold")
    left.legend(frameon=False, fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    values = [streams[name]["matches_intended_sentence"] for name in names]
    bars = right.bar(range(len(names)), values, 0.7, color=[COLORS[name] for name in names])
    right.bar_label(bars, fontsize=9, color="#191919", padding=2)
    right.axhline(streams["recognized_exactly"], color="#666666", linewidth=1, linestyle="--")
    right.text(len(names) - 0.55, streams["recognized_exactly"] + 1, "streams recognized exactly", ha="right",
               fontsize=8, color="#666666")
    right.set_xticks(range(len(names)), [SHORT[name] for name in names], fontsize=8)
    right.set_ylabel(f"Intended sentence produced (of {streams['streams']} streams)")
    right.set_ylim(0, max(values + [streams["recognized_exactly"]]) * 1.25)
    right.set_title("Real recognizer output", loc="left", fontsize=11, fontweight="bold")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
    figure_.tight_layout()
    figure_.savefig(path, dpi=160)
    plt.close(figure_)


def examples_markdown(rows, systems):
    lines = ["# Test sentences: every system's output", "",
             "A check mark means the output matches an accepted reference after normalizing case, punctuation and contractions.",
             ""]
    lines.append("| Recognized signs | Reference | " + " | ".join(SYSTEMS[name] for name in systems) + " |")
    lines.append("|---|---|" + "---|" * len(systems))
    for row in rows:
        accepted = {normal(reference) for reference in row["references"]}
        cells = [("✓ " if normal(row[name]) in accepted else "✗ ") + (row[name] or "(none)") for name in systems]
        lines.append(f"| {' '.join(row['glosses']).replace('|', '/')} | {row['references'][0]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="test", choices=["dev", "test", "test2", "test3"])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "nlp")
    parser.add_argument("--streams", type=Path, default=ROOT / "results" / "vocabulary" / "sentences.json")
    parser.add_argument("--skip-pretrained", action="store_true", help="leave out the zero-shot T5 row")
    args = parser.parse_args(arguments)
    if not (CHECKPOINT / "config.json").exists():
        parser.error("Fine-tuned checkpoint not found. Run `python -m asl_nlp.train` first.")
    systems = build_systems(not args.skip_pretrained)
    items = load_eval(args.split)
    sentences, rows = score_sentences(systems, items)
    streams, stream_rows = score_streams(systems, args.streams)
    training = json.loads((CHECKPOINT / "training.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.split == "test" else f"_{args.split}"
    (args.out / f"comparison{suffix}.json").write_text(json.dumps(
        {"split": args.split, "systems": SYSTEMS, "sentences": sentences, "recognizer_streams": streams,
         "training": training, "outputs": rows, "stream_outputs": stream_rows}, indent=1))
    (args.out / f"examples{suffix}.md").write_text(examples_markdown(rows, list(systems)))
    figure(sentences, streams, args.out / f"comparison{suffix}.png")
    for name in systems:
        overall = sentences[name]["all"]
        print(f"{SYSTEMS[name]:36} exact {overall['exact']:3}/{overall['sentences']}  chrF {overall['chrf']:.3f}  "
              f"meaning kept {overall['meaning_preserved']:3}  streams {streams[name]['matches_intended_sentence']:3}/"
              f"{streams['streams']}  {sentences[name]['median_ms']:.1f} ms")


if __name__ == "__main__":
    main()
