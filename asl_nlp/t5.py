"""T5 text refinement: a small pretrained language model turns glosses into English.

Two checkpoints are supported. The fine-tuned checkpoint (``python -m asl_nlp.train``)
reads the glosses directly. Without it the public ``google/flan-t5-small`` weights are
prompted with a few examples, which shows what the pretrained model does on its own.
"""

import os
import re
from pathlib import Path

from .lexicon import normalize

PRETRAINED = "google/flan-t5-small"
CHECKPOINT = Path(__file__).resolve().parent.parent / "data" / "nlp" / "t5-asl"
TASK = "translate ASL gloss to English: "
FEW_SHOT = ("Rewrite sign language glosses as a correct English sentence.\n"
            "Glosses: me want water\nEnglish: I want water.\n"
            "Glosses: you hungry you\nEnglish: Are you hungry?\n"
            "Glosses: she not like coffee\nEnglish: She does not like coffee.\n"
            "Glosses: {glosses}\nEnglish:")


def encode(glosses):
    """Model input for the fine-tuned checkpoint. Training and inference share this."""
    return TASK + " ".join(normalize(glosses)).lower()


def tidy(text):
    """Remove an echoed prompt label and give a zero-shot answer sentence case and a full stop."""
    text = re.sub(r"^(glosses|english)\s*:\s*", "", text.strip(), flags=re.I)
    if not text:
        return ""
    return text[0].upper() + text[1:] + ("" if text[-1] in ".?!" else ".")


class T5Refiner:
    def __init__(self, model=None, beams=4, max_new_tokens=48):
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        source = model or os.environ.get("ASL_T5_MODEL") or (CHECKPOINT if (CHECKPOINT / "config.json").exists()
                                                             else PRETRAINED)
        self.name = str(source)
        self.fine_tuned = Path(self.name).is_dir()
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.name).to(self.device).eval()
        self.beams, self.max_new_tokens = beams, max_new_tokens

    def prompt(self, glosses):
        if self.fine_tuned:
            return encode(glosses)
        return FEW_SHOT.format(glosses=" ".join(normalize(glosses)).lower())

    def refine_many(self, sequences):
        """Translate a batch of gloss sequences. Empty sequences give an empty string."""
        texts = [""] * len(sequences)
        filled = [index for index, glosses in enumerate(sequences) if normalize(glosses)]
        for start in range(0, len(filled), 32):
            batch = filled[start:start + 32]
            inputs = self.tokenizer([self.prompt(sequences[i]) for i in batch], return_tensors="pt",
                                    padding=True, truncation=True, max_length=192).to(self.device)
            with self.torch.no_grad():
                output = self.model.generate(**inputs, num_beams=self.beams, max_new_tokens=self.max_new_tokens,
                                             repetition_penalty=1.0 if self.fine_tuned else 1.3)
            for index, text in zip(batch, self.tokenizer.batch_decode(output, skip_special_tokens=True)):
                texts[index] = text.strip() if self.fine_tuned else tidy(text)
        return texts

    def candidates(self, glosses):
        """Beam-search alternatives for one sequence, best first."""
        if not normalize(glosses):
            return []
        inputs = self.tokenizer([self.prompt(glosses)], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            output = self.model.generate(**inputs, num_beams=self.beams, num_return_sequences=self.beams,
                                         max_new_tokens=self.max_new_tokens,
                                         repetition_penalty=1.0 if self.fine_tuned else 1.3)
        texts = [text.strip() if self.fine_tuned else tidy(text)
                 for text in self.tokenizer.batch_decode(output, skip_special_tokens=True)]
        return list(dict.fromkeys(text for text in texts if text))

    def __call__(self, glosses):
        return self.refine_many([list(glosses)])[0] or None
