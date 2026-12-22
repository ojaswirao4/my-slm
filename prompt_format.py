"""The one place that decides what a request to the model looks like.
Fine-tuning data, fine-tuning samples and the chat app all use this, so they always match."""


def make_prompt(summary="", words="", features=""):
    parts = []
    if summary:
        parts.append(f"Write a story about: {summary}")
    if words:
        parts.append(f"Use the words: {words}.")
    if features:
        parts.append(f"Include: {features}.")
    return "Request: " + " ".join(parts) + "\nStory:\n"
