from torch.optim.lr_scheduler import _LRScheduler

class TransformerLR(_LRScheduler):
    """Implements the learning rate schedule described in the Transformer paper.

    Initial learning rate increases linearly for the first 'warmup_steps' training steps.
    After that, the learning rate decreases proportionally to the inverse square root
    of the step number.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer to schedule the learning rate of.
        warmup_steps (int): The number of steps during which the learning rate increases linearly.
        d_model (int): The dimensionality of the model's embeddings. This is used to scale the learning rate.
        last_epoch (int): The index of the last epoch when resuming a training. Default: -1.
        verbose (bool): If ``True``, prints a message to stdout for each update in learning rate. Default: ``False``.

    Example:
        >>> # Assuming optimizer has been initialized
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=0.0)
        >>> scheduler = TransformerLR(optimizer, warmup_steps=4000, d_model=512)
        >>> for epoch in range(num_epochs):
        >>>     for step in range(steps_per_epoch):
        >>>         optimizer.zero_grad()
        >>>         output = model(input_data)
        >>>         loss = criterion(output, target)
        >>>         loss.backward()
        >>>         optimizer.step()
        >>>         scheduler.step()
    """

    def __init__(self, optimizer, warmup_steps, d_model, last_epoch=-1, verbose=False):
        self.warmup_steps = warmup_steps
        self.d_model = d_model
        self._step = 0  # Internal step counter
        super().__init__(optimizer, last_epoch, verbose)

    def get_lr(self):
        self._step += 1
        lr_factor = self._lr_factor()
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def _lr_factor(self):
        """Compute learning rate factor according to the Transformer schedule."""
        if self._step <= self.warmup_steps:
            return self._step / self.warmup_steps
        else:
            return (self.d_model ** -0.5) * (self._step ** -0.5)

    def step(self, epoch=None):
        """Step could be called after every batch update"""
        super().step(epoch=epoch)

    def _get_closed_form_lr(self):
        return [base_lr * self._lr_factor() for base_lr in self.base_lrs]