from src.main import tokenize_signature, embed_tokens, cluster_embeddings, demo

def test_tokenize_signature():
    assert tokenize_signature("crash head unit stack trace error") == ["crash", "head", "unit", "stack", "trace", "error"]

def test_embed_tokens():
    tokens = ["crash", "head", "unit", "stack", "trace", "error"]
    expected = [[99, 114, 97, 115, 104], [104, 101, 97, 100], [117, 110, 105, 116], [115, 116, 97, 99, 107], [116, 114, 97, 99, 101], [101, 114, 114, 111, 114]]
    assert embed_tokens(tokens) == expected

def test_cluster_embeddings():
    embeddings = [[99, 114, 97, 115, 104], [104, 101, 97, 100], [117, 110, 105, 116], [115, 116, 97, 99, 107], [116, 114, 97, 99, 101], [101, 114, 114, 111, 114]]
    expected = [529, 402, 448, 534, 527, 554]
    assert cluster_embeddings(embeddings) == expected

def test_demo():
    result = demo()
    expected = {
        "clusters": [529, 402, 448, 534, 527, 554],
        "embeddings": [[99, 114, 97, 115, 104], [104, 101, 97, 100], [117, 110, 105, 116], [115, 116, 97, 99, 107], [116, 114, 97, 99, 101], [101, 114, 114, 111, 114]],
        "signature": "crash head unit stack trace error",
        "tokens": ["crash", "head", "unit", "stack", "trace", "error"]
    }
    assert result == expected
