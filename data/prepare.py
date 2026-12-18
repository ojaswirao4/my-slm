import re, sys
from tqdm import tqdm
from huggingface_hub import hf_hub_download

# Fancy punctuation -> plain keyboard versions
REPLACE = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
           "\u2013": "-", "\u2014": " - ", "\u2026": "...", "\u00a0": " "}

def clean(story):
    for fancy, plain in REPLACE.items():
        story = story.replace(fancy, plain)
    story = re.sub(r"[\x80-\x9f]", "", story)   # delete garbage codes
    story = re.sub(r"[ \t]+", " ", story)        # squash repeated spaces
    return story.strip()

def keep(story):
    if not story:
        return False
    if not story.isascii():                      # odd characters left over
        return False
    if not (story[0].isupper() or story[0] in "\"'"):   # starts mid-sentence
        return False
    if len(story.split()) < 20:                  # too short to be a story
        return False
    return True

def read_stories(path):
    """Yield one story at a time without loading the whole file."""
    buffer = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if "<|endoftext|>" in line:
                before, _, after = line.partition("<|endoftext|>")
                buffer.append(before)
                yield "".join(buffer)
                buffer = [after]
            else:
                buffer.append(line)
    if buffer:
        yield "".join(buffer)

split = sys.argv[1]   # "valid" or "train"
path = hf_hub_download(repo_id="roneneldan/TinyStories",
                       filename=f"TinyStoriesV2-GPT4-{split}.txt",
                       repo_type="dataset", local_dir="data/raw")

kept = dropped = 0
with open(f"data/clean/{split}.txt", "w", encoding="utf-8") as out:
    for story in tqdm(read_stories(path), desc=f"Cleaning {split}"):
        story = clean(story)
        if keep(story):
            out.write(story + "\n<|endoftext|>\n")
            kept += 1
        else:
            dropped += 1

print(f"Kept {kept:,} stories, dropped {dropped:,}")
print(f"Saved to data/clean/{split}.txt")
