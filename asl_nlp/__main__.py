"""Show recognized signs next to the rule-based and T5 sentences.

    python -m asl_nlp ME WANT1 WATER
    python -m asl_nlp                  # interactive: type glosses, blank line to quit
"""

import argparse
import os

from . import compare, warm_up


def show(glosses):
    result = compare(glosses)
    label = "T5, meaning check passed" if result.source == "t5" else "rule-based"
    if result.t5 and result.verdict and not result.verdict.preserved:
        label += ", T5 failed the meaning check"
    print(f"Recognized signs : {' '.join(result.signs)}")
    print(f"Rule-based       : {result.rule_based}")
    print(f"T5 refined       : {result.t5 if result.t5 is not None else '(model unavailable)'}")
    print(f"Displayed        : {result.final}  [{label}]")
    for note in result.notes:
        print(f"Note             : {note}")


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Convert ASL glosses to English with both converters.")
    parser.add_argument("glosses", nargs="*", help="recognized signs in order, for example ME WANT1 WATER")
    parser.add_argument("--rules-only", action="store_true", help="skip the T5 model")
    args = parser.parse_args(arguments)
    if args.rules_only:
        os.environ["ASL_NLP_T5"] = "off"
    if args.glosses:
        show(args.glosses)
        return
    if not args.rules_only:
        print("Loading T5..." if warm_up() else "T5 unavailable. Showing rule-based output only.")
    while True:
        try:
            line = input("signs> ").strip()
        except EOFError:
            break
        if not line:
            break
        show(line.split())
        print()


if __name__ == "__main__":
    main()
