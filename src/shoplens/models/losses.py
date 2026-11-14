import torch
import torch.nn.functional as F


def _masks(labels):
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    return same & ~eye, ~same          # positive mask, negative mask


def batch_hard_triplet_loss(emb, labels, margin: float = 0.2):
    """For every anchor: hardest positive vs hardest negative in the batch."""
    dist = torch.cdist(emb, emb)       # (B, B) euclidean distances
    pos_mask, neg_mask = _masks(labels)
    hardest_pos = (dist * pos_mask).max(dim=1).values
    hardest_neg = dist.masked_fill(~neg_mask, float("inf")).min(dim=1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def contrastive_loss(emb, labels, margin: float = 0.5):
    """Pull positive pairs together, push negative pairs beyond the margin."""
    dist = torch.cdist(emb, emb)
    pos_mask, neg_mask = _masks(labels)
    pos_loss = (dist.pow(2) * pos_mask).sum() / pos_mask.sum().clamp(min=1)
    neg_loss = (F.relu(margin - dist).pow(2) * neg_mask).sum() / neg_mask.sum().clamp(min=1)
    return pos_loss + neg_loss


LOSSES = {"triplet": batch_hard_triplet_loss, "contrastive": contrastive_loss}
