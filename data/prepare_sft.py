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


tok = Tokenizer.from_file("tokenizer/tinystories_8k.json")
eot_id = tok.token_to_id(EOT)


def examples(path):
    """Yield (token ids, request length) for every usable entry in the file."""
    for entry in read_entries(path):
        parsed = parse(entry)
        if parsed is None:
            continue
        prompt, story = parsed
        p_ids = tok.encode(prompt).ids
        full = p_ids + tok.encode(story).ids + [eot_id]
        if len(full) <= MAXLEN:                              # skip ones too long for the window
            yield full, len(p_ids)


def build(stream, limit, name):
    ids = np.zeros((limit, MAXLEN), dtype=np.uint16)        # each row = one example, padded with 0
    plen = np.zeros(limit, dtype=np.int32)                  # how many tokens are the request
    length = np.zeros(limit, dtype=np.int32)                # request + story + end marker
    n = 0
    for full, p in tqdm(stream, total=limit, desc=f"Building {name} examples"):
        ids[n, :len(full)] = full
        plen[n], length[n] = p, len(full)
        n += 1
        if n == limit:
            break
    np.savez(f"data/clean/sft_{name}.npz", ids=ids[:n], plen=plen[:n], length=length[:n])
    print(f"Kept {n:,} examples -> data/clean/sft_{name}.npz")
    print("Example request:\n" + tok.decode(ids[0, :plen[0]].tolist()))


def download(split):
    return hf_hub_download(repo_id="roneneldan/TinyStoriesInstruct",
                           filename=f"TinyStories-Instruct-{split}.txt",
                           repo_type="dataset", local_dir="data/raw")


mode = sys.argv[1]                                          # "valid", "train" or "laptop"
if mode == "laptop":
    # Small version for a CPU: use only the small 27 MB file,
    # first 1,000 examples for checking, the rest for training
    path = sys.argv[2] if len(sys.argv) > 2 else download("valid")
    stream = examples(path)
    build(stream, 1000, "valid")
    build(stream, 30000, "train")
else:
    path = sys.argv[2] if len(sys.argv) > 2 else download(mode)
    build(examples(path), LIMITS[mode], mode)
