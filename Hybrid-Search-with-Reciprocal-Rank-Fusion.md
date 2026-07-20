Welcome to the emailindex wiki!
# Why Two Search Engines Are Better Than One

Email search usually falls into two camps: **keyword search** (like Ctrl+F, but for your whole inbox) and **semantic search** (finding emails by meaning, even when the exact words don't match). Each has glaring blind spots.

Keyword search is precise but brittle. Search for "budget overrun" and you miss "we went over the allocated funds" — same meaning, different words. Semantic search is flexible but noisy. Search for "confused" and it returns emails about Moodle, phone static, and canceled meetings because the AI model thinks those topics are "similar" in vector space. (It literally ranked `Subject: Moodle` as the most similar result to "confused". That's not useful.)

## What We Built

We combined both approaches using **Reciprocal Rank Fusion (RRF)** — a well-established algorithm from information retrieval research. Here's the simple version:

1. **Keyword search finds exact matches** — emails that literally contain your search terms, ranked by relevance (BM25).
2. **Semantic search finds meaning matches** — emails whose meaning is similar to your search, using AI embeddings (BAAI/bge-small-en-v1.5, 384 dimensions via sqlite-vec).
3. **RRF merges both lists** — emails that appear in BOTH results get a big boost to the top. Emails found by only one method still appear, but lower down.

The formula is simple: if an email ranked #2 in keyword search and #3 in semantic search, its combined score is `0.4/62 + 0.6/61 = 0.016`. The 60 is a smoothing constant that prevents any single rank from dominating.

## Why This Works

**RRF doesn't need score normalization.** Keyword BM25 scores and semantic cosine distances are on completely different scales — mixing them directly is mathematically fragile. RRF avoids this entirely by working with ranks (1st place, 2nd place...) instead of raw scores.

**It catches paraphrases.** The semantic side brings in emails that mean the same thing but use different words. The keyword side ensures literal matches aren't drowned out.

## The Research Behind It

A 2026 paper from the vstash project tested this exact stack (SQLite + FTS5 + sqlite-vec + BAAI/bge-small-en-v1.5) and found RRF with adaptive IDF weighting improved results by up to 21% over either method alone. Their key finding: **cross-encoder re-ranking on top of RRF didn't help** — the simple rank fusion is already the ceiling.

Elasticsearch, OpenSearch, Qdrant, and Weaviate all use RRF as their default hybrid fusion method. It's not clever. It's correct.

## What Changed

The `query_email_database` tool now supports **both parameters at once**:

```
query_email_database(
    semantic_query="confused no idea what is going on",
    exact_keywords="confused",
    limit=10
)
```

When both are provided, the server runs both searches, fuses the rankings, and returns results annotated with `fts_rank`, `vec_rank`, and `retrieval_method` ("both", "fts", or "vector") so you can see exactly where each result came from.

Before RRF, the top result for "confused" was `Subject: Moodle` (a false positive). After RRF, emails literally about being confused jump to positions 1-3, with semantically similar results filling out the list below.

## Technical Details

- **Engine**: SQLite FTS5 (BM25) + sqlite-vec (cosine distance) + BAAI/bge-small-en-v1.5
- **Fusion**: Reciprocal Rank Fusion with k=60, vec_weight=0.6, fts_weight=0.4
- **Pool size**: Top 50 from each retriever, merged to final limit
- **Response**: Each result includes `fts_rank`, `vec_rank`, and `retrieval_method` for transparency
- **Backward compatible**: Using `semantic_query` alone or `exact_keywords` alone works exactly as before