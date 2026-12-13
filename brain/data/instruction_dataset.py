"""One command per sequence; supervise only the action and EOS."""
import json
from pathlib import Path
from functools import partial
import torch
from torch.utils.data import Dataset, DataLoader

IGNORE_INDEX = -100


def format_sample(sample):
    arm = str(sample['state']['arm_available']).lower()
    prompt = f"Arm available: {arm}\nUser: {sample['text']}\nAction:\n"
    target = json.dumps(sample['target'], ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    return prompt, target


def encode_sample(sample, merges, specials, encode, context_length=256):
    prompt, target = format_sample(sample)
    prefix = [specials['<BOS>']] + encode(prompt, merges)
    answer = encode(target, merges) + [specials['<EOS>']]
    x = (prefix + answer)[:-1]
    y = [IGNORE_INDEX] * (len(prefix) - 1) + answer
    if len(x) > context_length:
        raise ValueError(f"Sequence too long: {len(x)} > {context_length}; {sample['text']!r}")
    assert len(x) == len(y)
    return {'input_ids': x, 'labels': y}


class InstructionDataset(Dataset):
    def __init__(self, path):
        self.rows = torch.load(Path(path), map_location='cpu', weights_only=True)
        if not self.rows:
            raise ValueError('Empty instruction dataset')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return torch.tensor(row['input_ids'], dtype=torch.long), torch.tensor(row['labels'], dtype=torch.long)


def collate_instruction(batch, pad_id):
    xs, ys = zip(*batch)
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=pad_id)
    y = torch.nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=IGNORE_INDEX)
    return x, y


def create_instruction_loader(path, batch_size, pad_id, shuffle=True):
    return DataLoader(InstructionDataset(path), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0,
                      collate_fn=partial(collate_instruction, pad_id=pad_id))
