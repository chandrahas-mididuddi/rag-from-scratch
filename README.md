# rag-from-scratch

A retrieval-augmented generation (RAG) system built from first
principles: hand-rolled chunking, a hand-rolled TF-IDF embedder, a
FAISS index, thresholded retrieval, and a groundedness check that
scores whether the answer is actually backed by the retrieved text.

A portfolio project. It is **not** a production system and has **no
affiliation with any company** — the corpus is about a fictional bike
shop (Summit Cycles), and the "LLM" is a local extractive stand-in, so
everything runs offline with no API key and no network.

## What it does

- **Chunking** (`chunking.py`) — two chunkers written by hand. A
  fixed-size chunker cuts text into character windows with overlap.
  A sentence-aware chunker splits on sentence boundaries and packs
  whole sentences into a chunk up to a size limit, carrying the last
  few sentences over into the next chunk as overlap.
- **Embeddings** (`embeddings.py`) — a TF-IDF embedder written by
  hand: tokenise, count term frequencies, weight by inverse document
  frequency, L2-normalise. Stopwords are dropped before indexing, so
  a question does not match every document just because they share
  "the" and "is". Any object matching the `Embedder` protocol can be
  swapped in.
- **Vector store** (`store.py`) — a FAISS `IndexFlatIP` index over the
  normalised vectors, so inner product is cosine similarity. Add
  documents, search, and save/load the index plus its chunk text.
- **Retrieval** (`retrieval.py`) — top-k search *with a score
  threshold*. Top-k alone always returns something, even when nothing
  in the index is really about the question; the threshold lets the
  pipeline come back empty instead.
- **Answer generation** (`llm.py`) — behind a small `LLM` interface.
  The default is a local extractive stand-in: it returns the sentence
  from the retrieved context that shares the most content words with
  the question, and says it does not know when nothing in the context
  matches. It never invents a fact, which makes the groundedness check
  meaningful instead of circular.
- **Groundedness** (`groundedness.py`) — a local heuristic: for each
  sentence of the answer, what share of its content words (and
  numbers) appear in the retrieved context. A wrong number counts
  against the score. Treat it as a triage signal, not proof — it
  catches unsupported claims, not subtle contradictions.
- **Eval** (`eval_runner.py`) — runs the bundled 8-question set
  through the pipeline and reports pass rate and mean groundedness.
  A question passes when the answer is grounded (score ≥ 0.5) and
  contains the expected key terms — or, for the one off-topic
  question, when the pipeline abstains instead of answering from
  nothing.
- **Optional Bedrock adapters** (`bedrock.py`) — an embeddings adapter
  and an LLM adapter for Amazon Bedrock. They are never used by the
  demo, the eval, or any test, and they import `boto3` lazily, so
  importing this package never needs AWS credentials or network.

## Architecture

```
question
   │  chunk (sentence-aware) ──► TF-IDF embed ──► FAISS index
   ├─ retrieve top-k, drop scores below threshold
   ├─ generate (extractive stand-in, abstains if no match)
   └─ groundedness check against the retrieved context
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ask one question
python run_demo.py "How much does the Trailblazer 500 cost?"

# Run the 8-question eval set
python run_demo.py --eval

# Docker
docker build -t rag-from-scratch .
docker run rag-from-scratch
```

## Example output

```
Q: How much does the Trailblazer 500 cost?

A: The Trailblazer 500 is a mountain bike and costs $1,899.

Retrieved:
  - models (chunk 0, score 0.204)
  - shipping (chunk 0, score 0.172)
  - maintenance (chunk 0, score 0.071)

Groundedness: 1.0
```

## Example eval report

Real output of `python run_demo.py --eval` on the bundled 8-question
set (`data/eval.jsonl`, 6 documents about a fictional bike shop):

| Metric | Value |
|---|---|
| Questions | 8 |
| Passed | 8 |
| Pass rate | 100% |
| Mean groundedness (answered questions) | 1.0 |

Groundedness is 1.0 here because the stand-in LLM only repeats
sentences from the retrieved context — it cannot write an unsupported
word. That is the point of the stand-in: the number measures the
plumbing (retrieval + extraction + scoring), not a model's ability to
write grounded prose. Swap in a real LLM via the `LLM` interface and
the same eval will show you what it actually does.

## Using the pieces in your own code

```python
from rag_from_scratch import RAGPipeline

pipeline = RAGPipeline.from_directory("data/docs", score_threshold=0.05)
answer = pipeline.ask("How long is the frame warranty?")
print(answer.answer)               # Every ... frame is covered by a 5-year warranty ...
print(answer.groundedness_score)   # 1.0
print([c.chunk.doc_id for c in answer.chunks])  # ['warranty']
```

Save and reload the FAISS index:

```python
pipeline.store.save("my-index")
# later:
from rag_from_scratch import FaissVectorStore
store = FaissVectorStore.load("my-index")
```

Use the Bedrock adapters instead of the offline defaults (needs
`boto3` and AWS credentials — optional, never required):

```python
from rag_from_scratch.bedrock import BedrockEmbedder, BedrockLLM
from rag_from_scratch import RAGPipeline

pipeline = RAGPipeline(embedder=BedrockEmbedder(), llm=BedrockLLM())
```

## Tests

```bash
pip install -r requirements.txt
pytest -v
```

31 tests covering both chunkers, TF-IDF embedding, the FAISS
save/load round-trip, threshold filtering, the groundedness check
(including wrong-number detection), the extractive LLM's abstention,
and the end-to-end ask-a-question flow including the full eval set.

## Limitations

- **TF-IDF is not dense retrieval.** It matches words, not meaning,
  so a question phrased with synonyms of the corpus wording will
  score poorly. Fine for a 6-document demo corpus; at real scale you
  would want a dense embedding model.
- **The LLM is a stand-in.** It extracts one sentence from the
  context; it cannot synthesise, reason, or answer from parametric
  knowledge. The eval numbers above describe this stand-in, not a
  hosted model.
- **Groundedness is a heuristic**, not an NLI model. Word and number
  overlap catches obvious hallucinations but will miss a true sentence
  stitched together from unrelated context.
- **FAISS `IndexFlatIP` is exact search.** It scans the whole index
  per query, which is fine for hundreds of chunks and slow for
  millions.
- **Sentence splitting is a regex**, not a full segmenter. It works
  on the short plain-text documents bundled here; it will mis-split
  abbreviations and decimals in messier text.

## License

MIT — see [LICENSE](LICENSE).
