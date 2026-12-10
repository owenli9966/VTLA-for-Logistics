import torch


def _draw(pool: torch.Tensor, k: int, gen) -> torch.Tensor:
    if k <= 0:
        return pool[:0]
    if len(pool) >= k:
        return pool[torch.randperm(len(pool), generator=gen)[:k]]
    return pool[torch.randint(len(pool), (k,), generator=gen)]


class MixedSensorSampler:
    """Mixed-batch sampling across sensors (patent step 4).

    Per batch: pick an anchor sensor n with probability p_n = |D_n| / sum_m |D_m|; draw
    round(sigma * B) samples from D_n (intra-sensor hard negatives) and the remaining
    (1 - sigma) * B uniformly from the other sensors (inter-sensor discrimination).
    """

    def __init__(self, sensor_ids: torch.Tensor, batch_size: int, sigma: float = 0.75, generator=None):
        self.bs, self.sigma, self.gen = batch_size, sigma, generator
        self.sensors = [int(s) for s in sensor_ids.unique()]
        self.pools = {s: (sensor_ids == s).nonzero().squeeze(1) for s in self.sensors}
        counts = torch.tensor([len(self.pools[s]) for s in self.sensors], dtype=torch.float)
        self.p = counts / counts.sum()

    def sample(self) -> torch.Tensor:
        n = self.sensors[int(torch.multinomial(self.p, 1, generator=self.gen))]
        if len(self.sensors) == 1:
            return _draw(self.pools[n], self.bs, self.gen)
        n_same = int(round(self.sigma * self.bs))
        others = torch.cat([self.pools[s] for s in self.sensors if s != n])
        return torch.cat([_draw(self.pools[n], n_same, self.gen),
                          _draw(others, self.bs - n_same, self.gen)])

    def __iter__(self):
        while True:
            yield self.sample()
