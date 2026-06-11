import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import evaluate
from tqdm import tqdm

# =====================
# CONFIG
# =====================

MODEL_NAME = "google/pegasus-xsum"
SAMPLES = 20
MAX_ARTICLE_LENGTH = 1700
CHUNK_LENGTH = 500
TOKEN_OVERLAP = 100
DO_CHUNKING = True # implies MAX_ARTICLE_LENGTH = min(MAX_ARTICLE_LENGTH, 1000) if False

rouge = evaluate.load("rouge")


# =====================
# MODEL
# =====================

def load_summarizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "summarization",
        model=model,
        tokenizer=tokenizer,
        device=device
    ), tokenizer


# =====================
# CHUNKING
# =====================

def chunk_by_tokens(text, tokenizer):
    tokens = tokenizer.encode(text, truncation=False)

    if len(tokens) > MAX_ARTICLE_LENGTH:
        tokens = tokens[:MAX_ARTICLE_LENGTH]
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i:i + CHUNK_LENGTH]
        decoded = tokenizer.decode(chunk, skip_special_tokens=True)
        chunks.append(decoded)
        i += CHUNK_LENGTH - TOKEN_OVERLAP

    return chunks

def limit_by_tokens(text, tokenizer, max_tokens=1000):
    tokens = tokenizer.encode(text, truncation=False)

    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]

    return tokenizer.decode(tokens, skip_special_tokens=True)

def summarize_long(text, summarizer, tokenizer):
    if DO_CHUNKING:
        chunks = chunk_by_tokens(text, tokenizer)

        # outputs = summarizer(
        #     chunks,
        #     max_length=120,
        #     min_length=30,
        #     do_sample=False,
        #     batch_size=4
        # )
        # merged = " ".join([o["summary_text"] for o in outputs])

        partials = []
        for c in chunks:
            out = summarizer(
                c,
                max_length=min(120, int(len(c.split()) * 0.6)), # fix dla bardzo krótkich chunków
                max_new_tokens=None,
                min_length=min(30, int(len(c.split()) * 0.2)), # fix dla bardzo krótkich chunków
                do_sample=False
            )[0]["summary_text"]
            partials.append(out)

        merged = " ".join(partials)
    else:
        merged = limit_by_tokens(text, tokenizer, max_tokens=min(1000, MAX_ARTICLE_LENGTH))

    if len(merged.split()) < 150:
        return merged

    if len(merged.split()) > 1000:
        print("Warning: merged summary is too long, truncating to 1000 tokens.")
        print(f"Original merged summary length: {len(merged.split())} tokens.")
        merged = " ".join(merged.split()[:1000])

    final = summarizer(
        merged,
        max_length=150,
        max_new_tokens=None,
        min_length=60,
        do_sample=False
    )[0]["summary_text"]

    return final


# =====================
# MAIN
# =====================

def main():
    print("Loading dataset...")
    dataset = load_dataset("ccdv/arxiv-summarization", split="train")

    dataset = dataset.select(range(SAMPLES))

    print("Loading model...")
    summarizer, tokenizer = load_summarizer(MODEL_NAME)

    predictions = []
    references = []

    print("Running summarization...\n")

    for item in tqdm(dataset):
        try:
            article = item["article"]
            reference = item["abstract"]

            if article is None or reference is None:
                print("Skipping due to missing data.")
                continue

            if not isinstance(article, str):
                print("Skipping due to invalid article.")
                continue

            article = article.strip()

            if len(article) < 50:
                print("Skipping due to short article.")
                continue

            pred = summarize_long(article, summarizer, tokenizer)
            if pred is None or not isinstance(pred, str) or len(pred.strip()) == 0:
                print("Skipping due to invalid prediction.")
                continue

            predictions.append(pred)
            references.append(reference)
        except Exception as e:
            print("Error during processing:", e)
            continue

    print("\nEvaluating ROUGE...\n")

    scores = rouge.compute(
        predictions=predictions,
        references=references
    )

    scores = {k: round(float(v), 4) for k, v in scores.items()}

    print(scores)


if __name__ == "__main__":
    main()