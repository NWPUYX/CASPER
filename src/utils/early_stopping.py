"""Early stopping utility."""

from typing import Optional


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Supports:
      - patience (number of epochs with no improvement after which training stops)
      - min_delta (minimum change to qualify as an improvement)
      - mode ('min' or 'max')
      - optional minimum epoch count before checking (warmup_epochs)
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min',
        warmup_epochs: int = 0,
    ):
        if patience <= 0:
            raise ValueError("patience must be positive")
        if mode not in ('min', 'max'):
            raise ValueError("mode must be 'min' or 'max'")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.warmup_epochs = warmup_epochs

        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False

    def __call__(self, score: float, epoch: int) -> bool:
        """Return True if training should stop."""
        if epoch < self.warmup_epochs:
            return False

        if self.best_score is None:
            self.best_score = score
            return False

        if self._improved(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True

        return self.early_stop

    def _improved(self, score: float) -> bool:
        if self.mode == 'min':
            return score < self.best_score - self.min_delta
        return score > self.best_score + self.min_delta

    def state_dict(self) -> dict:
        return {
            'patience': self.patience,
            'min_delta': self.min_delta,
            'mode': self.mode,
            'warmup_epochs': self.warmup_epochs,
            'counter': self.counter,
            'best_score': self.best_score,
            'early_stop': self.early_stop,
        }

    def load_state_dict(self, state: dict):
        self.patience = state.get('patience', self.patience)
        self.min_delta = state.get('min_delta', self.min_delta)
        self.mode = state.get('mode', self.mode)
        self.warmup_epochs = state.get('warmup_epochs', self.warmup_epochs)
        self.counter = state.get('counter', 0)
        self.best_score = state.get('best_score', None)
        self.early_stop = state.get('early_stop', False)
