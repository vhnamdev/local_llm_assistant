"""Manifest-backed log-mel/CTC batches. Long clips are rejected, never truncated."""
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .audio_frontend import LogMelFrontend, augment_waveform, load_audio, spec_augment
from .config import resolve_path
from .text_codec import encode, ctc_required_frames


class SpeechDataset(Dataset):
    def __init__(self, manifest, config, *, augment=False, max_duration=None, limit=None):
        self.frontend = LogMelFrontend(config)
        self.augment = augment
        self.stride = config['model']['cnn_stride']
        self.rows = []
        for line in Path(manifest).read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if max_duration is None or row['duration'] <= max_duration:
                self.rows.append(row)
        if limit is not None:
            if limit < 1:
                raise ValueError('Limit must be positive')
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError('No usable audio in manifest')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        waveform, _ = load_audio(resolve_path(row['audio']), self.frontend.sample_rate)
        if self.augment:
            waveform = augment_waveform(waveform)
        features = self.frontend.extract(waveform)
        if self.augment:
            features = spec_augment(features)
        tokens = encode(row['text'])
        if not tokens or ctc_required_frames(tokens) > (len(features) + self.stride - 1) // self.stride:
            raise ValueError(f"Invalid CTC alignment: {row['id']}")
        return torch.from_numpy(features), torch.tensor(tokens, dtype=torch.long), row


def collate(samples):
    features, targets, rows = zip(*samples)
    return (pad_sequence(features, batch_first=True), torch.cat(targets),
            torch.tensor([len(x) for x in features]),
            torch.tensor([len(x) for x in targets]), list(rows))
