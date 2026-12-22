"""Phase 7, step 1: turn TinyStoriesInstruct into (request, story) training examples.

Run from the my-slm folder:  python data/prepare_sft.py valid   then   python data/prepare_sft.py train
"""
import re
import sys
import numpy as np
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, ".")
from prompt_format import make_prompt

EOT = "<|endoftext|>"
MAXLEN = 257                                   # 256 tokens the model reads + 1 to predict
LIMITS = {"valid": 5000, "train": 300000}      # how many examples to keep

REPLACE = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
           "\u2013": "-", "\u2014": " - ", "\u2026": "...", "\u00a0": " "}


def clean(text):
    for fancy, plain in REPLACE.items():
        text = text.replace(fancy, plain)
    text = re.sub(r"[\x80-\x9f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def read_entries(path):
    """Yield one entry (instructions + story) at a time."""
    buffer = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if EOT in line:
                before, _, after = line.partition(EOT)
                buffer.append(before)
                yield "".join(buffer)
                buffer = [after]
            else:
                buffer.append(line)
    if buffer:
        yield "".join(buffer)


def parse(entry):
    """Split an entry into its instruction fields and its story."""
    entry = clean(entry)
    if "Story:" not in entry or not entry.isascii():
        return None
    head, story = entry.split("Story:", 1)
    fields = {}
    for line in head.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
    lines = [l for l in story.strip().splitlines() if l.strip()]
    if lines and lines[-1].startswith("Summary:"):          # some entries put the summary after the story
        fields.setdefault("Summary", lines[-1].split(":", 1)[1].strip())
        lines = lines[:-1]
    story = "\n".join(lines).strip()
    summary, words = fields.get("Summary", ""), fields.get("Words", "")
    if not story or not (summary or words):                  # need something to ask for
        return None
    return make_prompt(summary, words, fields.get("Features", "")), story


split = sys.argv[1]                                         # "valid" or "train"
path = sys.argv[2] if len(sys.argv) > 2 else hf_hub_download(
    repo_id="roneneldan/TinyStoriesInstruct",
    filename=f"TinyStories-Instruct-{split}.txt",
    repo_type="dataset", local_dir="data/raw")

tok = Tokenizer.from_file("tokenizer/tinystories_8k.json")
eot_id = tok.token_to_id(EOT)
limit = LIMITS[split]
ids = np.zeros((limit, MAXLEN), dtype=np.uint16)            # each row = one example, padded with 0
plen = np.zeros(limit, dtype=np.int32)                      # how many tokens are the request
length = np.zeros(limit, dtype=np.int32)                    # request + story + end marker

n = skipped = 0
bar = tqdm(total=limit, desc=f"Building {split} examples")
for entry in read_entries(path):
    parsed = parse(entry)
    if parsed is None:
        skipped += 1
        continue
    prompt, story = parsed
    p_ids = tok.encode(prompt).ids
    full = p_ids + tok.encode(story).ids + [eot_id]
    if len(full) > MAXLEN:                                  # too long for the model's window
        skipped += 1
        continue
    ids[n, :len(full)] = full
    plen[n], length[n] = len(p_ids), len(full)
    n += 1
    bar.update(1)
    if n == limit:
        break
bar.close()

np.savez(f"data/clean/sft_{split}.npz", ids=ids[:n], plen=plen[:n], length=length[:n])
print(f"Kept {n:,} examples, skipped {skipped:,} -> data/clean/sft_{split}.npz")
print("\nExample request:\n" + tok.decode(ids[0, :plen[0]].tolist()))
