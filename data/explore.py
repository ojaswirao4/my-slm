from huggingface_hub import hf_hub_download
from collections import Counter
import matplotlib.pyplot as plt

# 1. Download the small validation file into data/raw/
path = hf_hub_download(
    repo_id="roneneldan/TinyStories",
    filename="TinyStoriesV2-GPT4-valid.txt",
    repo_type="dataset",
    local_dir="data/raw",
)

# 2. Read it and cut it into separate stories
text = open(path, encoding="utf-8").read()
stories = [s.strip() for s in text.split("<|endoftext|>") if s.strip()]

print("File size (MB):", round(len(text) / 1e6, 1))
print("Number of stories:", len(stories))
print("\n--- Story 1 ---\n" + stories[0])
print("\n--- Story 2 ---\n" + stories[1])

# 3. How long are the stories?
word_counts = [len(s.split()) for s in stories]
print("\nAverage words per story:", round(sum(word_counts) / len(word_counts)))
print("Shortest:", min(word_counts), "| Longest:", max(word_counts))

# 4. How many different words are used?
vocab = Counter(w.lower().strip('.,!?"\':;') for s in stories for w in s.split())
print("\nDifferent words used:", len(vocab))
print("20 most common:", vocab.most_common(20))

# 5. Any unusual (non-English) characters?
odd = Counter(ch for ch in text if ord(ch) > 127)
print("\nUnusual characters:", odd.most_common(10))

# 6. Draw a chart of story lengths
plt.hist(word_counts, bins=50)
plt.xlabel("Words per story")
plt.ylabel("Number of stories")
plt.title("TinyStories V2: story lengths (validation set)")
plt.savefig("data/story_lengths.png")
print("\nSaved chart to data/story_lengths.png")
