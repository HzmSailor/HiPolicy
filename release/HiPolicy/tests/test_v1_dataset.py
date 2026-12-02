"""Regression checks for V1 DP batches using a real temporary Zarr dataset."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader
import zarr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'policy')]

from hipolicy_compat.robotwin_v1.dp_dataset import RobotImageDataset


def unwrap_batch(batch):
    # The single-GPU trainer passes one ndarray of indices per loader item.
    return batch[0]


class V1DatasetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = str(Path(self.directory.name) / 'fixture.zarr')
        steps = np.arange(320, dtype=np.float32)
        pixels = (steps.astype(np.int64) % 251 + 1).astype(np.uint8)
        self.raw = {
            'head_camera': np.broadcast_to(pixels[:, None, None, None], (320, 3, 2, 2)).copy(),
            'state': steps[:, None] + np.arange(14, dtype=np.float32)[None, :] / 16,
            'action': -steps[:, None] - np.arange(14, dtype=np.float32)[None, :] / 8 - 1,
        }
        store = zarr.open(self.path, mode='w')
        for key, value in self.raw.items():
            store.create_dataset('data/' + key, data=value)
        store.create_dataset('meta/episode_ends', data=np.array([160, 320], dtype=np.int64))

    def dataset(self, batch_size=128):
        return RobotImageDataset(
            self.path, horizon=3, pad_before=1, pad_after=1,
            val_ratio=0, batch_size=batch_size)

    def assert_batch_matches_samples(self, dataset, indices, batch):
        samples = [dataset[int(index)] for index in indices]
        for key in self.raw:
            expected = torch.stack([sample[key] for sample in samples])
            if key == 'head_camera':
                expected = expected.float() / 255.0
            torch.testing.assert_close(batch[key], expected, rtol=0, atol=0)
            self.assertEqual(batch[key].dtype, torch.float32)

    def test_full_and_partial_batches_preserve_samples_and_padding(self):
        dataset = self.dataset()
        for indices in (np.arange(128), np.array([0, 159, 160, 319])):
            with self.subTest(batch_size=len(indices)):
                batch = dataset[indices]
                self.assert_batch_matches_samples(dataset, indices, batch)
                self.assertGreater(torch.count_nonzero(batch['head_camera']).item(), 0)
        # Scalar indexing is the DDP data path and retains raw uint8 RGB.
        self.assertEqual(dataset[0]['head_camera'].dtype, torch.uint8)

    def test_later_batches_do_not_overwrite_returned_tensors(self):
        dataset = self.dataset()
        first = dataset[np.arange(128)]
        saved = {key: value.clone() for key, value in first.items()}
        second = dataset[np.arange(128, 256)]
        for key in self.raw:
            torch.testing.assert_close(first[key], saved[key], rtol=0, atol=0)
            self.assertFalse(torch.equal(first[key], second[key]), key)
        self.assert_batch_matches_samples(dataset, np.arange(128, 256), second)

    def test_prefetched_worker_batches_remain_correct_and_independent(self):
        batches = [np.arange(start, start + 4) for start in range(0, 24, 4)]
        for workers in (1, 2):
            with self.subTest(num_workers=workers):
                dataset = self.dataset(batch_size=4)
                loader = DataLoader(
                    dataset, sampler=batches, batch_size=1, collate_fn=unwrap_batch,
                    num_workers=workers, prefetch_factor=2, pin_memory=True,
                    multiprocessing_context='spawn')
                # Keep every returned tensor alive while workers sample ahead.
                received = list(loader)
                self.assertEqual(len(received), len(batches))
                for indices, batch in zip(batches, received):
                    self.assert_batch_matches_samples(dataset, indices, batch)


if __name__ == '__main__':
    unittest.main()
