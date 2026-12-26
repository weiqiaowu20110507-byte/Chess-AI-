"""Engine-owned search state and per-search deadlines/cancellation."""

from ._dependencies import (
    contextmanager,
    threading,
    time,
)
from .config import (
    TIME_LIMIT,
)


class SearchContext(dict):
    """Counters, cancellation, and a monotonic deadline for one root search."""
    def __init__(self, time_limit, max_depth, cancel_event):
        started = time.perf_counter()
        super().__init__(
            started=started, main_nodes=0, qnodes=0,
            pvs_null_window_searches=0, pvs_researches=0, lmr_researches=0,
            requested_time_seconds=time_limit, requested_max_depth=max_depth,
            cancel_event=cancel_event)
        self.deadline = started + max(0.0, time_limit)

    def check_limits(self):
        cancel = self['cancel_event']
        if cancel is not None and cancel.is_set():
            raise SearchCancelled()
        if time.perf_counter() >= self.deadline:
            raise TimeoutError()


class Engine:
    """Own persistent search tables; independent instances can search safely.

    Module-level functions use a default instance for existing callers. A
    supplied network is private to this instance; otherwise it uses the shared
    read-only network. Calls on the same instance are serialized.
    """
    def __init__(self, network=None):
        self.tt = {}
        self.move_hints = {}
        self.hint_generation = 0
        self.killers = [[None, None] for _ in range(64)]
        self.history = {
            color: [[[[0] * 8 for _ in range(8)] for _ in range(8)] for _ in range(8)]
            for color in ('w', 'b')}
        self.classical_eval_cache = {}
        self.network = network
        self._evaluation_network = None
        self._evaluation_token = None
        self.search_local = threading.local()
        self.search_lock = threading.RLock()

    @contextmanager
    def activate(self):
        previous = getattr(_ENGINE_LOCAL, 'current', None)
        _ENGINE_LOCAL.current = self
        try:
            yield self
        finally:
            _ENGINE_LOCAL.current = previous

    def best_move_id(self, board, color, time_limit=TIME_LIMIT, max_depth=None,
                     return_info=False, cancel_event=None, progress_callback=None):
        from .search import _best_move_id
        with self.search_lock, self.activate():
            return _best_move_id(
                board, color, time_limit, max_depth, return_info,
                cancel_event, progress_callback)

    def evaluate(self, board, color='w', **kwargs):
        from .evaluation import evaluate
        from .network import _get_net
        with self.search_lock, self.activate():
            self._sync_network(_get_net())
            return evaluate(board, color, **kwargs)

    def _sync_network(self, network):
        token = (getattr(network, '_evaluation_revision', 0),
                 getattr(network, 'eval_blend', 0.0))
        if self._evaluation_network is not network or token != self._evaluation_token:
            self.tt.clear()
            self.move_hints.clear()
            self._evaluation_network = network
            self._evaluation_token = token

    def last_search_info(self):
        info = getattr(self.search_local, 'last_info', None)
        return dict(info) if info is not None else None

    def reset_search(self):
        """Reset this instance without replacing tables held by legacy callers."""
        with self.search_lock:
            self.tt.clear()
            self.move_hints.clear()
            self.hint_generation = 0
            self.classical_eval_cache.clear()
            for ply in range(len(self.killers)):
                self.killers[ply] = [None, None]
            for color in ('w', 'b'):
                for r0 in range(8):
                    for c0 in range(8):
                        for r1 in range(8):
                            self.history[color][r0][c0][r1] = [0] * 8


_ENGINE_LOCAL = threading.local()


_DEFAULT_ENGINE = Engine()


def _active_engine():
    return getattr(_ENGINE_LOCAL, 'current', None) or _DEFAULT_ENGINE


def reset_search_state():
    """Reset the active/default engine between independent games or benchmarks."""
    _active_engine().reset_search()


class SearchCancelled(Exception):
    """Raised internally when a caller invalidates an in-flight search."""
