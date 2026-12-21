import re
from collections import Counter
import tiktoken

# 1. Take a small sample of stories (BPE by hand is slow)
text = open("data/clean/valid.txt", encoding="utf-8").read()
stories = text.split("\n<|endoftext|>\n")[:3000]
sample = " ".join(stories)

# 2. Cut text into words, keeping the space in front ("Tim" vs " Tim")
WORD = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")
word_freq = Counter(WORD.findall(sample))
splits = {w: list(w) for w in word_freq}       # each word starts as letters
vocab = sorted(set(sample))                     # starting pieces = letters
merges = []
print(f"Starting with {len(vocab)} single characters, {len(word_freq):,} different words\n")

def count_pairs():
    pairs = Counter()
    for w, freq in word_freq.items():
        pieces = splits[w]
        for a, b in zip(pieces, pieces[1:]):
            pairs[(a, b)] += freq
    return pairs

def apply_merge(pieces, a, b):
    out, i = [], 0
    while i < len(pieces):
        if i < len(pieces) - 1 and pieces[i] == a and pieces[i + 1] == b:
            out.append(a + b); i += 2
        else:
            out.append(pieces[i]); i += 1
    return out

# 3. The BPE loop: find the most common pair, glue it, repeat
NUM_MERGES = 500
for step in range(NUM_MERGES):
    pairs = count_pairs()
    if not pairs:
        break
    (a, b), n = pairs.most_common(1)[0]
    for w in splits:
        splits[w] = apply_merge(splits[w], a, b)
    merges.append((a, b))
    vocab.append(a + b)
    if step < 15 or (step + 1) % 100 == 0:
        print(f"merge {step+1:3d}: {a!r:8} + {b!r:8} -> {a+b!r:12} (seen {n:,} times)")

# 4. Use the learned merges to tokenize new text
def encode(text):
    tokens = []
    for w in WORD.findall(text):
        pieces = list(w)
        for a, b in merges:
            pieces = apply_merge(pieces, a, b)
        tokens.extend(pieces)
    return tokens

print(f"\nFinal vocabulary size: {len(vocab)}")
for sentence in ["Once upon a time, Tim saw a big red ball.",
                 "Ojaswi built a tokenizer."]:
    mine = encode(sentence)
    gpt2 = tiktoken.get_encoding("gpt2").encode(sentence)
    print(f"\n{sentence}")
    print(f"  yours ({len(mine)} tokens): {mine}")
    print(f"  ids: {[vocab.index(t) for t in mine]}")
    print(f"  GPT-2 uses {len(gpt2)} tokens")
