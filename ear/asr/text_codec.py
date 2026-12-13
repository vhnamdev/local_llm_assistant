import re
import string

import numpy as np


VOCAB = (
    ["<blank>", " "]
    + list(string.ascii_lowercase)
    + ["'"]
)

BLANK_ID = 0
VOCAB_SIZE = len(VOCAB)

CHAR_TO_ID = {
    char: index
    for index, char in enumerate(VOCAB)
}

ID_TO_CHAR = {
    index: char
    for index, char in enumerate(VOCAB)
}


def normalize_text(text: str) -> str:

    text = text.lower()

    text = text.replace("’", "'")
    text = text.replace("‘", "'")

    # Numbers must be written as spoken words
    if re.search(r"\d", text):
        raise ValueError(
            "Write numbers as words before tokenization: "
            + text
        )

    text = re.sub(
        r"[^a-z' ]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def encode(text: str) -> list[int]:

    text = normalize_text(text)

    return [
        CHAR_TO_ID[char]
        for char in text
    ]


def decode(token_ids) -> str:

    characters = []

    for token_id in token_ids:

        token_id = int(token_id)

        if token_id == BLANK_ID:
            continue

        if token_id not in ID_TO_CHAR:
            raise ValueError(
                f"Invalid token ID: {token_id}"
            )

        characters.append(
            ID_TO_CHAR[token_id]
        )

    return "".join(characters)


def ctc_required_frames(token_ids):

    repeated = sum(
        token_ids[i] == token_ids[i - 1]
        for i in range(1, len(token_ids))
    )

    return len(token_ids) + repeated


class StreamingCTCDecoder:

    def __init__(self):
        self.reset()

    def reset(self):

        self.previous_id = BLANK_ID
        self.characters = []

    def push_ids(self, token_ids):

        for token_id in token_ids:

            token_id = int(token_id)

            if (
                token_id != BLANK_ID
                and token_id != self.previous_id
            ):

                self.characters.append(
                    ID_TO_CHAR[token_id]
                )

            self.previous_id = token_id

        return self.text

    def push_logits(self, logits):

        token_ids = np.argmax(
            logits,
            axis=-1
        )

        return self.push_ids(token_ids)

    @property
    def text(self):

        text = "".join(self.characters)

        return " ".join(text.split())


def greedy_decode(token_ids):

    decoder = StreamingCTCDecoder()

    return decoder.push_ids(token_ids)


if __name__ == "__main__":

    text = "move forward"

    tokens = encode(text)

    print("Vocabulary size:", VOCAB_SIZE)
    print("Text:", text)
    print("Tokens:", tokens)
    print("Decoded:", decode(tokens))

    h = CHAR_TO_ID["h"]
    e = CHAR_TO_ID["e"]
    l = CHAR_TO_ID["l"]
    o = CHAR_TO_ID["o"]

    prediction = [
        0, h, h, e, e,
        l, 0, l, o, o
    ]

    print("CTC:", greedy_decode(prediction))