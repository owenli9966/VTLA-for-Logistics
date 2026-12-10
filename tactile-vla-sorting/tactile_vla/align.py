import torch
import torch.nn.functional as F


def info_nce(z: torch.Tensor, v: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Bidirectional InfoNCE, report Eq. (3) / patent step 3:

        L = L_{T->V} + L_{V->T}
        L_{T->V} = -1/B sum_i log exp(<z_i, v_i>/tau) / sum_j exp(<z_i, v_j>/tau)
        L_{V->T} = -1/B sum_i log exp(<v_i, z_i>/tau) / sum_j exp(<v_i, z_j>/tau)

    z, v: (B, D) paired embeddings; both are L2-normalised here.
    """
    z = F.normalize(z, dim=-1)
    v = F.normalize(v, dim=-1)
    logits = z @ v.t() / tau
    target = torch.arange(z.shape[0], device=z.device)
    return F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target)


def zero_shot_classify(z: torch.Tensor, class_emb: torch.Tensor):
    """Patent module 4(1): cosine similarity between touch embeddings and class text embeddings.

    z: (B, D) aligned touch embeddings, class_emb: (M, D) e.g. text embeddings of
    "a photo of a [class]". Returns (predicted class index (B,), similarity (B, M)).
    """
    s = F.normalize(z, dim=-1) @ F.normalize(class_emb, dim=-1).t()
    return s.argmax(dim=-1), s
