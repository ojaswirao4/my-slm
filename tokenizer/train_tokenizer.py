from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import tiktoken

VOCAB_SIZE = 8192
EOT = "<|endoftext|>"


def story_batches(path, batch_size=1000):
    """Read the cleaned file and hand over stories in batches, without the marker."""
    batch, buf = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == EOT:
                batch.append("".join(buf))
                buf = []
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            else:
                buf.append(line)
    if batch:
        yield batch


# 1. Set up an empty byte-level BPE tokenizer
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=[EOT],                                  # gets id 0
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes
    min_frequency=2,
    show_progress=True,
)

# 2. Learn the merges from the full training set
tok.train_from_iterator(story_batches("data/clean/train.txt"), trainer)
tok.save("tokenizer/tinystories_8k.json")
print("Saved tokenizer/tinystories_8k.json")
print("Vocab size:", tok.get_vocab_size(), "| id of <|endoftext|>:", tok.token_to_id(EOT))

# 3. Try it out
gpt2 = tiktoken.get_encoding("gpt2")
for s in ["Once upon a time, Tim saw a big red ball.",
          "Ojaswi built a tokenizer. \U0001F600"]:
    enc = tok.encode(s)
    print(f"\n{s}")
    print("  pieces:", enc.tokens)
    print("  ids:   ", enc.ids)
    print("  decodes back correctly:", tok.decode(enc.ids) == s)
    print(f"  ours: {len(enc.ids)} tokens | GPT-2: {len(gpt2.encode(s))} tokens")

# 4. Compare on 1,000 real validation stories
val = open("data/clean/valid.txt", encoding="utf-8").read().split(f"\n{EOT}\n")[:1000]
ours = sum(len(tok.encode(s).ids) for s in val)
theirs = sum(len(gpt2.encode(s)) for s in val)
print(f"\nOn 1,000 validation stories: ours {ours:,} tokens, GPT-2 {theirs:,} tokens")
print(f"Average tokens per story (ours): {ours / len(val):.0f}")