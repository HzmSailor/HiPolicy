"""Run the original policy loss through DistributedDataParallel's forward path."""
from torch.nn.parallel import DistributedDataParallel


class LossDistributedDataParallel(DistributedDataParallel):
    """Keep the policy/checkpoint layout while exposing its loss as DDP forward.

    The release pins PyTorch 2.4.1. This override follows that version's
    ``_run_ddp_forward`` hook, including its reducer and Dynamo context. DDP's
    public forward still performs buffer broadcasts, backward preparation and
    static-graph setup. Only the wrapped module's entry point changes.

    In particular, the existing ``torch.compile`` wrapper and its mode selection
    are left intact: compute_loss retains its existing execution behavior.
    """

    def _run_ddp_forward(self, *inputs, **kwargs):
        if self._use_python_reducer:
            return self.module.compute_loss(*inputs, **kwargs)
        with self._inside_ddp_forward():
            return self.module.compute_loss(*inputs, **kwargs)


def compute_training_loss(model, batch):
    """Enter DDP for training; leave the single-process loss path unchanged."""
    if isinstance(model, DistributedDataParallel):
        return model(batch)
    return model.compute_loss(batch)
