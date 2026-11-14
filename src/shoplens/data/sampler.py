import random
from collections import defaultdict

from torch.utils.data import Sampler


class PKBatchSampler(Sampler):
    """Each batch = P distinct items x K images per item (batch size P*K)."""

    def __init__(self, labels, p: int, k: int, seed: int = 42):
        self.p, self.k = p, k
        self.by_label = defaultdict(list)
        for idx, lab in enumerate(labels):
            self.by_label[lab].append(idx)
        # An item needs at least 2 images to form a positive pair
        self.labels = [l for l, idx in self.by_label.items() if len(idx) >= 2]
        self.num_batches = len(labels) // (p * k)
        self.rng = random.Random(seed)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        order = self.labels[:]
        self.rng.shuffle(order)
        ptr = 0
        for _ in range(self.num_batches):
            if ptr + self.p > len(order):
                self.rng.shuffle(order)
                ptr = 0
            chosen = order[ptr:ptr + self.p]
            ptr += self.p
            batch = []
            for lab in chosen:
                idx = self.by_label[lab]
                if len(idx) >= self.k:
                    batch += self.rng.sample(idx, self.k)
                else:
                    batch += self.rng.choices(idx, k=self.k)
            yield batch
