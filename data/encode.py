import sys
import numpy as np
from tqdm import tqdm
from tokenizers import Tokenizer

EOT = "<|endoftext|>"
split = sys.argv[1]                       # "valid" or "train"
tok = Tokenizer.from_file("tokenizer/tinystories_8k.json")
eot_id = tok.token_to_id(EOT)


def story_batches(path, batch_size=1000):
    batch, buf = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == EOT:
                batch.append("".join(buf).strip())
                buf = []
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            else:
                buf.append(line)
    if batch:
        yield batch


total = 0
with open(f"data/clean/{split}.bin", "wb") as out:
    for batch in tqdm(story_batches(f"data/clean/{split}.txt"), desc=f"Encoding {split}"):
        ids = []
        for enc in tok.encode_batch(batch):
            ids.extend(enc.ids)
            ids.append(eot_id)            # mark the end of each story
        np.array(ids, dtype=np.uint16).tofile(out)
        total += len(ids)

print(f"Wrote {total:,} tokens to data/clean/{split}.bin ({total * 2 / 1e6:.0f} MB)")
