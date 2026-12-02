"""CPU/Gloo regression for the V1 DP training entry point and checkpoint layout."""
import copy
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'policy'))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from hipolicy_compat.robotwin_v1.ddp import (
    LossDistributedDataParallel, compute_training_loss)


class ToyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.2, -0.4]))
        self.register_buffer('gain', torch.tensor(1.25))

    def forward(self, batch):
        raise AssertionError('Training must use compute_loss, not policy inference')

    def compute_loss(self, batch):
        prediction = (batch['x'] * self.weight).sum(dim=-1) * self.gain
        residual = prediction - batch['target']
        return residual.square().mean(), residual.abs().mean()


def make_model(compiled):
    model = ToyPolicy()
    return torch.compile(model, mode='default') if compiled else model


def local_batch(rank, step, microstep):
    return {
        'x': torch.tensor([[1.0 + step + microstep, 0.25 * (rank + 1)],
                           [0.5 * (step + 1), -1.0 - rank]]),
        'target': torch.tensor([0.1 + rank * 2.0, -0.4 + rank]),
    }


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4,
                             betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-6)


def distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2,
                            init_method='file://' + rendezvous,
                            timeout=timedelta(seconds=45))
    settings = dict(gradient_as_bucket_view=True, bucket_cap_mb=64,
                    find_unused_parameters=False, broadcast_buffers=True,
                    static_graph=True)
    try:
        # Scaled gradients exercise the GradScaler dispatch used by the AMP
        # branch, without claiming CUDA/autocast numerical coverage on CPU.
        for compiled, accumulation, scaled in (
                (False, 1, False), (False, 2, False),
                (True, 2, False), (False, 2, True)):
            model = make_model(compiled)
            with torch.no_grad():
                next(model.parameters()).add_(rank)
            ddp = LossDistributedDataParallel(model, **settings)
            underlying = model._orig_mod if compiled else model
            reference = copy.deepcopy(underlying)
            opt, reference_opt = optimizer(ddp), optimizer(reference)
            scaler = torch.amp.GradScaler('cpu', enabled=scaled, init_scale=128.0)
            reference_scaler = torch.amp.GradScaler('cpu', enabled=scaled,
                                                  init_scale=128.0)

            for step in range(2):
                global_batches = []
                for microstep in range(accumulation):
                    batch = local_batch(rank, step, microstep)
                    loss, _ = compute_training_loss(ddp, batch)
                    scaler.scale(loss / accumulation).backward()
                    global_batches.extend(local_batch(r, step, microstep)
                                          for r in range(2))
                combined = {key: torch.cat([batch[key] for batch in global_batches])
                            for key in ('x', 'target')}
                reference_loss, _ = reference.compute_loss(combined)
                reference_scaler.scale(reference_loss).backward()
                scaler.unscale_(opt)
                reference_scaler.unscale_(reference_opt)
                for parameter, expected in zip(ddp.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter.grad, expected.grad,
                                               rtol=1e-6, atol=1e-6)
                torch.nn.utils.clip_grad_norm_(ddp.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
                reference_scaler.step(reference_opt)
                reference_scaler.update()
                opt.zero_grad()
                reference_opt.zero_grad()
                for parameter, expected in zip(ddp.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter, expected, rtol=1e-6, atol=1e-7)
                    copies = [torch.zeros_like(parameter) for _ in range(2)]
                    dist.all_gather(copies, parameter.detach())
                    torch.testing.assert_close(copies[0], copies[1], rtol=0, atol=0)

            # DDP and compiled prefixes match legacy checkpoints exactly;
            # neither a wrapper-owned policy prefix nor new parameters appear.
            ordinary_ddp = DistributedDataParallel(make_model(compiled), **settings)
            assert set(ddp.state_dict()) == set(ordinary_ddp.state_dict())
            ordinary_ddp.load_state_dict(ddp.state_dict(), strict=True)
            ddp.load_state_dict(ordinary_ddp.state_dict(), strict=True)
            for key, value in ddp.state_dict().items():
                torch.testing.assert_close(value, ordinary_ddp.state_dict()[key])

            # Rank-zero-only validation remains a direct, no-grad policy call.
            # Calling the DDP forward here would introduce a collective that
            # rank one does not participate in.
            if rank == 0:
                with torch.no_grad():
                    model.compute_loss(local_batch(rank, 0, 0))
            dist.barrier()
    finally:
        dist.destroy_process_group()


class V1DDPTests(unittest.TestCase):
    def test_single_process_entry_point(self):
        model = ToyPolicy()
        batch = local_batch(0, 0, 0)
        actual = compute_training_loss(model, batch)
        expected = model.compute_loss(batch)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(),
                         'PyTorch distributed Gloo is required')
    def test_two_process_training_matches_combined_batch(self):
        with tempfile.TemporaryDirectory(prefix='hipolicy-ddp-') as directory:
            mp.spawn(distributed_worker,
                     args=(str(Path(directory) / 'rendezvous'),),
                     nprocs=2, join=True)


if __name__ == '__main__':
    unittest.main()
