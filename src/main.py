import json

def tokenize_signature(signature: str) -> list:
    """Tokenize crash signature into words."""
    return signature.split()

def embed_tokens(tokens: list) -> list:
    """Embed tokens into numerical vectors (simplified example)."""
    return [[ord(c) for c in token] for token in tokens]

def cluster_embeddings(embeddings: list) -> list:
    """Cluster embeddings into buckets (simplified example)."""
    return [sum(embedding) for embedding in embeddings]

def demo() -> dict:
    """Run the clustering pipeline on sample data."""
    signature = "crash head unit stack trace error"
    tokens = tokenize_signature(signature)
    embeddings = embed_tokens(tokens)
    clusters = cluster_embeddings(embeddings)
    return {"signature": signature, "tokens": tokens, "embeddings": embeddings, "clusters": clusters}

if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
