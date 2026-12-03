import json
from pathlib import Path

def get_stats(ids:list[int]) -> dict[tuple[int, int], int]:

    stats = {}

    for pair in zip(ids, ids[1:]):

        stats[pair] = stats.get(pair, 0) + 1

    return stats

def merge(ids:list[int],pair:tuple[int,int],new_id:int) -> list[int]:

    new_ids = []

    i = 0

    while i < len(ids):

        if (i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]):

            new_ids.append(new_id)

            i += 2

        else:

            new_ids.append(ids[i])

            i += 1

    return new_ids  

def train(text:str, vocab_size:int):

    if vocab_size < 256:
        raise ValueError("vocab_size must be at least 256")

    ids = list(text.encode("utf-8"))

    num_merges = vocab_size - 256

    merges = {}

    vocab = {
        idx:bytes([idx])
        for idx in range(256)
    }

    for i in range(num_merges):

        stats = get_stats(ids)

        if not stats:
            break

        pair = max(stats, key=stats.get)

        new_id = 256 + i

        ids = merge(ids, pair, new_id)

        merges[pair] = new_id

        vocab[new_id] = (vocab[pair[0]] + vocab[pair[1]])

        print(f"Merge {i + 1} / {num_merges}: "
              f"{pair} -> {new_id}"
              )

    return ids, merges, vocab

def encode(text:str, merges: dict[tuple[int, int],int]) -> list[int]:

    ids = list(text.encode("utf-8"))

    while len(ids) >= 2:

        stats = get_stats(ids)

        pair = min(stats,key=lambda p: merges.get(p, float("inf")))

        if pair not in merges:
            break

        new_id = merges[pair]

        ids = merge(ids,pair,new_id)

    return ids

def decode(ids: list[int], vocab: dict[int,bytes]) -> str:

    text_bytes = b"".join(vocab[idx] for idx in ids)

    text = text_bytes.decode("utf-8",errors="replace")

    return text

def save(path:Path,merges:dict[tuple[int,int], int], special_tokens: dict[str,int]) -> None:

    data = {
        "version":1, 
        "merges":[
            [a, b, new_id]
            for (a,b), new_id in merges.items()
        ],
        "special_tokens":special_tokens
        }

    Path(path).write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

def load(path:Path):

    data = json.loads(Path(path).read_text(encoding="utf-8"))

    if data["version"] != 1:
        raise ValueError("Unsupported tokenizer version")

    merges = {}

    vocab = {
        idx: bytes([idx])
        for idx in range(256)
    }

    for a, b, new_id in data["merges"]:

        if (
            new_id != len(vocab)
            or a not in vocab
            or b not in vocab
            or (a,b) in merges
        ):
            raise ValueError("Invalid merge rule")

        merges[(a,b)] = new_id

        vocab[new_id] = vocab[a] + vocab[b]

    special_tokens = data["special_tokens"]

    if special_tokens != {
        "<BOS>": len(vocab),
        "<EOS>": len(vocab) + 1,
        "<PAD>": len(vocab) + 2
    }:
        raise ValueError("Invalid special token IDs")

    return merges, vocab, special_tokens

if __name__ == "__main__":

    training_text = "abababab"

    ids, merges, vocab = train(
        text=training_text,
        vocab_size=259
    )

    special_tokens = {
        "<BOS>": len(vocab),
        "<EOS>": len(vocab) + 1,
        "<PAD>": len(vocab) + 2
    }

    path = Path(__file__).resolve().parent / "test_tokenizer.json"

    save(path, merges, special_tokens)

    loaded_merges, loaded_vocab, loaded_special = load(path)

    assert merges == loaded_merges

    assert vocab == loaded_vocab

    assert special_tokens == loaded_special

    text = "ababab"

    encoded = encode(text, loaded_merges)

    decoded = decode(encoded, loaded_vocab)

    assert text == decoded

    print("Original:", text)

    print("Encoded:", encoded)

    print("Decoded:", decoded)

    print("Special tokens:", loaded_special)

    print("Save and load tests passed.")