# GloVe Word Embeddings on Wikipedia

Trains [GloVe](https://nlp.stanford.edu/projects/glove/) word embeddings from scratch on a Wikipedia dump, then uses nearest-neighbor lookup in embedding space to find semantically related words.

Based on Chapter 8 of [*Building Recommendation Systems in Python and JAX*](https://www.oreilly.com/library/view/building-recommendation-systems/9781492097983/) by Hector Yee & Bryan Bischoff — adapted here for **PyTorch**.

---

## How it works

The pipeline has four stages:

```
Wikipedia XML dump
      │
      ▼
xml2proto.py               ← parse XML pages → serialized proto (bz2)
      │
      ▼
tokenize_wiki_pyspark.py   ← tokenize text, extract title links → TextDocument protos (Spark)
      │
      ├──▶ make_dictionary.py     ← count token frequencies → token dictionary (Spark)
      │
      ▼
make_cooccurrence.py       ← sliding window co-occurrence counts → CooccurrenceRow protos (Spark)
      │
      ▼
train_cooccurence.py       ← GloVe training loop (PyTorch) + W&B logging
```

The GloVe model learns token embeddings by predicting the log co-occurrence count between word pairs. Tokens that appear together often (e.g. "neural" and "network") end up with similar embeddings.

---

## Usage

### 1. Parse Wikipedia XML → proto

```bash
python xml2proto.py \
  --input_file enwiki-latest-pages-articles1.xml.bz2 \
  --output_file output_file
```

### 2. Tokenize pages (Spark)

```bash
spark-submit tokenize_wiki_pyspark.py \
  --input_file output_file/part-*.bz2 \
  --output_file tokenized_output
```

### 3. Build token dictionary (Spark)

```bash
spark-submit make_dictionary.py \
  --input_file tokenized_output/part-*.bz2 \
  --token_output data/dictionaries/token.tstat.pb.b64.bz2
```

### 4. Build co-occurrence matrix (Spark)

```bash
spark-submit make_cooccurrence.py \
  --input_file tokenized_output/part-*.bz2 \
  --token_dictionary data/dictionaries/token.tstat.pb.b64.bz2 \
  --output_file cooccurrence_output
```

### 5. Train GloVe

```bash
python train_cooccurence.py \
  --train_input_pattern "cooccurrence_output/part-*.bz2" \
  --token_dictionary data/dictionaries/token.tstat.pb.b64.bz2 \
  --embedding_dim 64 \
  --num_epochs 20
```

---