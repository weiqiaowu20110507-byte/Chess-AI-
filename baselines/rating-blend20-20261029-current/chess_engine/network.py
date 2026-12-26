"""NNUE inference, feature encoding, checkpoints, and replay validation."""

from ._dependencies import (
    _TORCH_OK,
    datetime,
    hashlib,
    json,
    nn,
    np,
    optim,
    os,
    pickle,
    random,
    sys,
    tempfile,
    threading,
    timezone,
    torch,
    uuid,
)
from .board import (
    _NNUEAccumulator,
)
from .config import (
    CHECKPOINT_SCHEMA_VERSION,
    DEFAULT_SELFPLAY_SEED,
    MATE_THRESHOLD,
    NNUE_N_FEATURES,
    NNUE_OUTPUT_CP_SCALE,
    NN_BLEND_CAP,
    REPLAY_FILE,
    REPLAY_SCHEMA_VERSION,
    TRAINING_LOG_FILE,
    TRAIN_DEPTH,
    TRAIN_OUTCOME_WEIGHT,
    TRAIN_TARGET_SCORE_SCALE,
    VALIDATION_FRACTION,
    VALIDATION_MAX_SAMPLES,
    VALIDATION_SPLIT_SEED,
    WEIGHTS_FILE,
    _NNUE_ORDER,
)
from .state import (
    _active_engine,
)


def _persp_features(board, persp):
    """Active HalfKP feature indices for perspective `persp` ('w'/'b').
    The board is oriented so the perspective side is 'us'; black mirrors ranks."""
    g = board.grid
    ksq = None
    pieces = []
    for r in range(8):
        row = g[r]
        for c in range(8):
            p = row[c]
            if not p:
                continue
            sq = (7 - r) * 8 + c            # a1=0 … h8=63
            if persp == 'b':
                sq ^= 56                    # mirror ranks for black's view
            if p.kind == 'K':
                if p.color == persp:
                    ksq = sq
                continue
            pieces.append((sq, p.kind, p.color))
    if ksq is None:
        return np.zeros(0, dtype=np.int64)
    base = ksq * 640
    out  = np.empty(len(pieces), dtype=np.int64)
    for i, (sq, kind, pc) in enumerate(pieces):
        out[i] = base + sq * 10 + (_NNUE_ORDER[kind] + (0 if pc == persp else 5))
    return out


def nnue_features(board, color):
    """(stm_indices, nstm_indices) for the position from `color`'s perspective."""
    other = 'b' if color == 'w' else 'w'
    return (_persp_features(board, color), _persp_features(board, other))


def encode_board(board, color):
    return nnue_features(board, color)


def score_to_training_value(score, scale=TRAIN_TARGET_SCORE_SCALE):
    """Convert a side-to-move centipawn search score to a bounded value target."""
    if score is None:
        return None
    score = float(score)
    if not np.isfinite(score):
        return 1.0 if score > 0 else -1.0
    if abs(score) >= MATE_THRESHOLD:
        return 1.0 if score > 0 else -1.0
    return float(np.tanh(score / float(scale)))


def neural_value_to_cp(value, scale=NNUE_OUTPUT_CP_SCALE):
    """Apply the exact raw-network-value to centipawn conversion used in play."""
    return int(float(value) * int(scale))


def runtime_evaluation_score(classical_cp, neural_cp, blend,
                             post_blend_cp=0, forced_cp=None):
    """Combine evaluation terms exactly as ``evaluate()`` does at runtime.

    Inputs and the result are White-positive centipawns. ``classical_cp`` is
    the hand-written score before the NNUE blend. Endgame technique remains a
    post-blend term, and a forced score represents exact dead-draw handling.
    """
    weight = float(blend)
    if not 0.0 <= weight <= 1.0:
        raise ValueError('NNUE evaluation blend must be between 0 and 1')
    if forced_cp is not None:
        return int(forced_cp)
    score = int(classical_cp)
    if weight > 0.0:
        score = int(score * (1.0 - weight) + int(neural_cp) * weight)
    return score + int(post_blend_cp)


def combine_training_target(outcome_target, search_target,
                            outcome_weight=TRAIN_OUTCOME_WEIGHT):
    """Mix side-relative outcome and search targets, using either when alone."""
    if outcome_target is None and search_target is None:
        return None
    if outcome_target is None:
        return float(np.clip(search_target, -1.0, 1.0))
    if search_target is None:
        return float(np.clip(outcome_target, -1.0, 1.0))
    weight = float(outcome_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError('outcome_weight must be between 0 and 1')
    target = weight * float(outcome_target) + (1.0 - weight) * float(search_target)
    return float(np.clip(target, -1.0, 1.0))


def training_sample_encoding(sample):
    return sample['encoding'] if isinstance(sample, dict) else sample[0]


def training_sample_target(sample, outcome_weight=TRAIN_OUTCOME_WEIGHT):
    if not isinstance(sample, dict):
        return float(sample[1])
    if 'outcome_target' in sample or 'search_target' in sample:
        return combine_training_target(sample.get('outcome_target'),
                                       sample.get('search_target'), outcome_weight)
    target = sample.get('target')
    return None if target is None else float(target)


def validation_game_split(game_id, fraction=VALIDATION_FRACTION,
                          seed=VALIDATION_SPLIT_SEED):
    """Assign every position from one game to the same deterministic split."""
    if game_id is None:
        return 'train'
    if not 0.0 <= fraction < 1.0:
        raise ValueError('validation fraction must be in [0, 1)')
    digest = hashlib.sha256(f'{seed}:{game_id}'.encode('utf-8')).digest()
    bucket = int.from_bytes(digest[:8], 'big') / float(1 << 64)
    return 'validation' if bucket < fraction else 'train'


def _checkpoint_path(path=None):
    raw = os.fspath(path or WEIGHTS_FILE)
    return raw[:-4] + '.pt' if raw.endswith('.npz') else raw


def _fsync_parent(path):
    """Best-effort directory sync after an atomic replacement."""
    try:
        descriptor = os.open(os.path.dirname(path) or '.', os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def _atomic_torch_save(payload, path):
    """Write a checkpoint beside its destination, then replace atomically."""
    path = os.path.abspath(path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix='.' + os.path.basename(path) + '.', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_parent(path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_pickle_dump(payload, path):
    path = os.path.abspath(path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix='.' + os.path.basename(path) + '.', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_parent(path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _capture_rng_state():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
    }
    if _TORCH_OK:
        state['torch_cpu'] = torch.get_rng_state()
        if torch.cuda.is_available():
            state['torch_cuda'] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    if not state:
        return False
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    if _TORCH_OK and state.get('torch_cpu') is not None:
        torch.set_rng_state(state['torch_cpu'].cpu())
        if torch.cuda.is_available() and state.get('torch_cuda') is not None:
            torch.cuda.set_rng_state_all(state['torch_cuda'])
    return True


def append_training_event(event, path=None):
    """Durably append one small, JSON-serializable training event."""
    record = dict(event)
    record.setdefault('recorded_utc', datetime.now(timezone.utc).isoformat())
    data = (json.dumps(record, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    destination = os.path.abspath(path or TRAINING_LOG_FILE)
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    descriptor = os.open(destination, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return record


_DEVICE = None
_NNUE = None

if _TORCH_OK:
    # PyTorch device for batched training. Search always uses a CPU NumPy
    # snapshot to avoid GPU transfers and Torch dispatch at every position.
    # On this M5, a real 1,024-position replay batch measured 0.070 s on CPU
    # versus 0.115 s on warm MPS, so Apple-GPU training remains disabled.
    if torch.cuda.is_available():
        _DEVICE = torch.device('cuda')
    else:
        _DEVICE = torch.device('cpu')

    class _NNUE(nn.Module):
        """
        NNUE-style evaluator (HalfKP features) — built for CPU alpha-beta.
          Feature transformer : EmbeddingBag(40960 → 256), shared across both
                                perspectives (sparse: only ~30 features active)
          Accumulator         : concat(stm, nstm) = 512, clipped-ReLU
          Head                : 512 → 32 → 32 → 1, tanh output (-1..+1)
        Training uses PyTorch; search uses equivalent float32 NumPy inference
        with lazy incremental accumulators. Checkpoint shapes are unchanged.
        """
        def __init__(self, n_features=NNUE_N_FEATURES, acc=256):
            super().__init__()
            self.ft  = nn.EmbeddingBag(n_features, acc, mode='sum')
            self.ftb = nn.Parameter(torch.zeros(acc))
            self.l1  = nn.Linear(2 * acc, 32)
            self.l2  = nn.Linear(32, 32)
            self.out = nn.Linear(32, 1)
            nn.init.normal_(self.ft.weight, std=0.01)
            for m in (self.l1, self.l2, self.out):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

        def forward(self, stm_idx, stm_off, nstm_idx, nstm_off):
            a_stm  = self.ft(stm_idx,  stm_off)  + self.ftb
            a_nstm = self.ft(nstm_idx, nstm_off) + self.ftb
            x = torch.clamp(torch.cat([a_stm, a_nstm], dim=1), 0.0, 1.0)
            x = torch.clamp(self.l1(x), 0.0, 1.0)
            x = torch.clamp(self.l2(x), 0.0, 1.0)
            return torch.tanh(self.out(x))


class ChessNet:
    """
    Chess evaluation network.
    PyTorch training with replay samples and CPU NumPy search inference.
    """
    def __init__(self):
        self._evaluation_revision = 0
        self.games_trained = 0
        self.lam           = 0.7
        self._inference = None
        self.model_version = 0
        self.training_steps = 0
        self.training_run_id = uuid.uuid4().hex
        self.selfplay_seed = DEFAULT_SELFPLAY_SEED
        self.selfplay_seed_counter = 0
        self.worker_version_counts = {}
        self.selfplay_result_counts = {}
        self.last_selfplay = None
        self.target_outcome_weight = TRAIN_OUTCOME_WEIGHT
        self.eval_blend = 0.0
        self.eval_blend_evidence = None
        self.last_validation = None
        self.checkpoint_schema_version = 0
        self.checkpoint_config = {}
        self.last_load_error = None
        self._checkpoint_rng_state = None
        self._last_checkpoint_metadata = None

        if _TORCH_OK:
            self._nnue  = _NNUE().to(_DEVICE)
            self._opt   = optim.Adam(self._nnue.parameters(), lr=1e-3,
                                     weight_decay=1e-5)
            self._sched = optim.lr_scheduler.StepLR(self._opt,
                                                     step_size=500, gamma=0.5)
            self._use_torch = True
            self._prev_v = None
        else:
            # Numpy fallback (same as before)
            self._use_torch = False
            self._build_numpy()
            self._init_velocity()

    # ── Numpy fallback ────────────────────────────────────────────────────
    def _build_numpy(self):
        s1=np.sqrt(2.0/776); s2=np.sqrt(2.0/256); s3=np.sqrt(2.0/128)
        self.W1=np.random.randn(776,256)*s1; self.b1=np.zeros(256)
        self.W2=np.random.randn(256,128)*s2; self.b2=np.zeros(128)
        self.W3=np.random.randn(128,  1)*s3; self.b3=np.zeros(1)

    def _init_velocity(self):
        self.vW1=np.zeros_like(self.W1); self.vb1=np.zeros_like(self.b1)
        self.vW2=np.zeros_like(self.W2); self.vb2=np.zeros_like(self.b2)
        self.vW3=np.zeros_like(self.W3); self.vb3=np.zeros_like(self.b3)

    def _np_forward(self, x):
        self._x  = x
        self._h1 = np.maximum(0, x @ self.W1 + self.b1)
        self._h2 = np.maximum(0, self._h1 @ self.W2 + self.b2)
        out = np.tanh(self._h2 @ self.W3 + self.b3)
        self._out = out; return float(out[0])

    def _np_backward(self, delta):
        d3=delta*(1-self._out**2); gW3=np.outer(self._h2,d3); gb3=d3
        d2=(d3@self.W3.T)*(self._h2>0); gW2=np.outer(self._h1,d2); gb2=d2
        d1=(d2@self.W2.T)*(self._h1>0); gW1=np.outer(self._x,d1);  gb1=d1
        return gW1,gb1,gW2,gb2,gW3,gb3

    def _np_update(self, gW1,gb1,gW2,gb2,gW3,gb3, lr=0.001):
        m=0.9
        self.vW1=m*self.vW1+lr*gW1; self.W1+=self.vW1
        self.vb1=m*self.vb1+lr*gb1; self.b1+=self.vb1
        self.vW2=m*self.vW2+lr*gW2; self.W2+=self.vW2
        self.vb2=m*self.vb2+lr*gb2; self.b2+=self.vb2
        self.vW3=m*self.vW3+lr*gW3; self.W3+=self.vW3
        self.vb3=m*self.vb3+lr*gb3; self.b3+=self.vb3

    # ── Public API ────────────────────────────────────────────────────────
    def _inference_weights(self):
        """CPU snapshot shared by all searches until training/loading changes it."""
        if self._inference is None:
            self._inference = {
                name: param.detach().cpu().numpy().copy()
                for name, param in self._nnue.named_parameters()
            }
        return self._inference

    def _accumulators(self, board, weights):
        state = getattr(board, '_nnue_acc', None)
        if state is None or state.token is not weights:
            state = _NNUEAccumulator()
            state.token = weights
            board._nnue_acc = state
        if state.values is not None:
            return state.values

        pending = []
        base = state
        while base is not None and base.values is None:
            pending.append(base)
            base = base.parent
        changes = [change for node in pending for change in node.changes]
        values = []
        for index, side in enumerate(('w', 'b')):
            if (base is None or len(changes) > 30
                    or any(node.refresh == side for node in pending)):
                # Moving this perspective's king changes every HalfKP index.
                features = _persp_features(board, side)
                acc = weights['ft.weight'][features].sum(axis=0) + weights['ftb']
            else:
                acc = base.values[index].copy()
                kr, kc = board.find_king(side)
                king_sq = (7 - kr) * 8 + kc
                if side == 'b':
                    king_sq ^= 56
                for kind, color, r, c, sign in changes:
                    piece_sq = (7 - r) * 8 + c
                    if side == 'b':
                        piece_sq ^= 56
                    feature = (king_sq * 640 + piece_sq * 10 + _NNUE_ORDER[kind]
                               + (0 if color == side else 5))
                    if sign > 0:
                        acc += weights['ft.weight'][feature]
                    else:
                        acc -= weights['ft.weight'][feature]
            values.append(acc)
        state.values = tuple(values)
        # A computed position no longer needs its pending update chain.
        state.parent = None
        state.changes = ()
        return state.values

    def _predict_value(self, board, color):
        """Raw side-relative network output, without per-node Torch overhead."""
        weights = self._inference_weights()
        white, black = self._accumulators(board, weights)
        x = np.concatenate((white, black) if color == 'w' else (black, white))
        np.clip(x, 0.0, 1.0, out=x)
        for layer in ('l1', 'l2'):
            x = weights[layer + '.weight'] @ x + weights[layer + '.bias']
            np.clip(x, 0.0, 1.0, out=x)
        return float(np.tanh(weights['out.weight'] @ x + weights['out.bias'])[0])

    def predict(self, board, color):
        """Return centipawn score (+ve = white better)."""
        val = self._predict_value(board, color)
        cp = neural_value_to_cp(val)              # stm-relative → white-positive
        return cp if color == 'w' else -cp

    # ── TD hooks (kept for API compatibility; NNUE learns via batch_train) ──
    def td_step(self, board, color, reward=None):
        return

    def td_reset(self):
        self._prev_v = None

    def td_finish(self, board, outcome):
        self.games_trained += 1
        self.save()

    # ── Batch training from replay buffer / teacher distillation ──────────
    def batch_train(self, samples):
        """Train on (encoding, target) pairs. encoding = (stm_idx, nstm_idx);
        target in [-1,1] (game outcome, or the old engine's eval for distillation)."""
        if not samples:
            return
        self._inference = None
        _active_engine().tt.clear()
        _active_engine().move_hints.clear()
        self._evaluation_revision += 1
        def collate(arrs):
            offs = np.zeros(len(arrs), dtype=np.int64)
            acc  = 0
            for i, a in enumerate(arrs):
                offs[i] = acc; acc += len(a)
            flat = np.concatenate(arrs) if acc > 0 else np.zeros(0, dtype=np.int64)
            return (torch.from_numpy(flat).to(_DEVICE),
                    torch.from_numpy(offs).to(_DEVICE))
        pairs = [(training_sample_encoding(sample),
                  training_sample_target(sample, self.target_outcome_weight))
                 for sample in samples]
        pairs = [(encoding, target) for encoding, target in pairs if target is not None]
        if not pairs:
            return
        si, so = collate([pair[0][0] for pair in pairs])
        ni, no = collate([pair[0][1] for pair in pairs])
        y = torch.tensor([pair[1] for pair in pairs], dtype=torch.float32,
                         device=_DEVICE).unsqueeze(1)
        for _ in range(4):
            self._opt.zero_grad()
            pred = self._nnue(si, so, ni, no)
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self._nnue.parameters(), 1.0)
            self._opt.step()
        self._sched.step()
        self.training_steps += 1
        self.model_version += 1

    def predict_training_samples(self, samples, batch_size=1024):
        """Return side-to-move network values for replay encodings."""
        if not samples:
            return np.zeros(0, dtype=np.float64)

        def collate(arrs):
            offsets = np.zeros(len(arrs), dtype=np.int64)
            count = 0
            for index, array in enumerate(arrs):
                offsets[index] = count
                count += len(array)
            flat = np.concatenate(arrs) if count else np.zeros(0, dtype=np.int64)
            return (torch.from_numpy(flat).to(_DEVICE),
                    torch.from_numpy(offsets).to(_DEVICE))

        predictions = []
        with torch.inference_mode():
            for start in range(0, len(samples), batch_size):
                encodings = [training_sample_encoding(sample)
                             for sample in samples[start:start + batch_size]]
                si, so = collate([encoding[0] for encoding in encodings])
                ni, no = collate([encoding[1] for encoding in encodings])
                values = self._nnue(si, so, ni, no).squeeze(1)
                predictions.extend(values.detach().cpu().numpy().astype(np.float64))
        return np.asarray(predictions, dtype=np.float64)

    def restore_training_rng(self, consume=True):
        """Restore main-process RNG state captured by the loaded checkpoint."""
        state = self._checkpoint_rng_state
        restored = _restore_rng_state(state)
        if restored and consume:
            self._checkpoint_rng_state = None
        return restored

    def record_selfplay_game(self, worker_id, model_version, seed_index,
                             seed, outcome, positions, result=None,
                             termination=None):
        version_key = str(int(model_version))
        self.worker_version_counts[version_key] = (
            self.worker_version_counts.get(version_key, 0) + 1)
        if result is None:
            result = ('white_win' if outcome is not None and outcome > 0 else
                      'black_win' if outcome is not None and outcome < 0 else 'draw')
        self.selfplay_result_counts[result] = self.selfplay_result_counts.get(result, 0) + 1
        event = {
            'event': 'selfplay_game',
            'run_id': self.training_run_id,
            'game': int(self.games_trained),
            'worker_id': int(worker_id),
            'model_version': int(model_version),
            'current_model_version': int(self.model_version),
            'seed_index': int(seed_index),
            'seed': int(seed),
            'result': result,
            'termination': termination,
            'completed': result in ('white_win', 'black_win', 'draw'),
            'outcome': None if outcome is None else float(outcome),
            'positions': int(positions),
        }
        self.last_selfplay = event
        return event

    # ── Save / Load ───────────────────────────────────────────────────────
    def save(self, path=None, extra_metadata=None):
        pt_file = _checkpoint_path(path)
        saved_at = datetime.now(timezone.utc).isoformat()
        config = {
            'nnue_features': NNUE_N_FEATURES,
            'accumulator_size': 256,
            'hidden_sizes': [32, 32],
            'optimizer': 'Adam',
            'scheduler': 'StepLR',
            'scheduler_step_size': 500,
            'scheduler_gamma': 0.5,
            'train_depth': TRAIN_DEPTH,
            'nn_blend_cap': NN_BLEND_CAP,
            'training_target_score_scale': TRAIN_TARGET_SCORE_SCALE,
            'validation_fraction': VALIDATION_FRACTION,
            'validation_split_seed': VALIDATION_SPLIT_SEED,
        }
        metadata = {
            'format': 'python-chess-nnue',
            'schema_version': CHECKPOINT_SCHEMA_VERSION,
            'saved_at_utc': saved_at,
            'run_id': self.training_run_id,
            'model_version': int(self.model_version),
            'training_steps': int(self.training_steps),
            'games_trained': int(self.games_trained),
            'selfplay_seed': int(self.selfplay_seed),
            'selfplay_seed_counter': int(self.selfplay_seed_counter),
            'worker_version_counts': dict(self.worker_version_counts),
            'selfplay_result_counts': dict(self.selfplay_result_counts),
            'last_selfplay': self.last_selfplay,
            'target_outcome_weight': float(self.target_outcome_weight),
            'eval_blend': float(self.eval_blend),
            'eval_blend_evidence': self.eval_blend_evidence,
            'last_validation': self.last_validation,
            'learning_rates': [float(group['lr']) for group in self._opt.param_groups],
            'config': config,
            'versions': {
                'python': sys.version,
                'numpy': np.__version__,
                'torch': torch.__version__,
            },
        }
        if extra_metadata:
            metadata['extra'] = dict(extra_metadata)
        payload = {
            'schema_version': CHECKPOINT_SCHEMA_VERSION,
            'metadata': metadata,
            'model': self._nnue.state_dict(),
            'opt': self._opt.state_dict(),
            'sched': self._sched.state_dict(),
            'games': int(self.games_trained),       # legacy reader compatibility
            'model_version': int(self.model_version),
            'training_steps': int(self.training_steps),
            'rng_state': _capture_rng_state(),
        }
        _atomic_torch_save(payload, pt_file)
        self.checkpoint_schema_version = CHECKPOINT_SCHEMA_VERSION
        self.checkpoint_config = config
        self._last_checkpoint_metadata = metadata
        return dict(metadata)

    def load(self, path=None, restore_rng=False, load_optimizer=True):
        pt_file = _checkpoint_path(path)
        if os.path.exists(pt_file):
            try:
                try:
                    ck = torch.load(pt_file, map_location=_DEVICE, weights_only=False)
                except TypeError:
                    ck = torch.load(pt_file, map_location=_DEVICE)
                self._nnue.load_state_dict(ck['model'])
                self._inference = None
                _active_engine().tt.clear()
                _active_engine().move_hints.clear()
                self._evaluation_revision += 1
                if load_optimizer and ck.get('opt') is not None:
                    self._opt.load_state_dict(ck['opt'])
                if load_optimizer and ck.get('sched') is not None:
                    self._sched.load_state_dict(ck['sched'])
                metadata = ck.get('metadata') or {}
                self.games_trained = int(metadata.get('games_trained', ck.get('games', 0)))
                self.training_steps = int(metadata.get(
                    'training_steps', ck.get('training_steps', 0)))
                self.model_version = int(metadata.get(
                    'model_version', ck.get('model_version', self.training_steps)))
                self.training_run_id = metadata.get('run_id', self.training_run_id)
                self.selfplay_seed = int(metadata.get('selfplay_seed', DEFAULT_SELFPLAY_SEED))
                self.selfplay_seed_counter = int(metadata.get('selfplay_seed_counter', 0))
                self.worker_version_counts = dict(metadata.get('worker_version_counts', {}))
                self.selfplay_result_counts = dict(metadata.get('selfplay_result_counts', {}))
                self.last_selfplay = metadata.get('last_selfplay')
                self.target_outcome_weight = float(metadata.get(
                    'target_outcome_weight', TRAIN_OUTCOME_WEIGHT))
                if 'eval_blend' in metadata:
                    self.eval_blend = float(metadata['eval_blend'])
                else:
                    # Preserve the legacy engine's effective playing strength
                    # when migrating its game-count ramp to an explicit value.
                    self.eval_blend = min(NN_BLEND_CAP, self.games_trained / 500.0)
                self.eval_blend_evidence = metadata.get('eval_blend_evidence')
                self.last_validation = metadata.get('last_validation')
                self.checkpoint_schema_version = int(
                    ck.get('schema_version', metadata.get('schema_version', 0)))
                self.checkpoint_config = dict(metadata.get('config', {}))
                self._checkpoint_rng_state = ck.get('rng_state')
                self._last_checkpoint_metadata = metadata
                self.last_load_error = None
                if restore_rng:
                    self.restore_training_rng()
                return True
            except Exception as exc:
                self.last_load_error = f'{type(exc).__name__}: {exc}'
        return False


class TDTrainer:
    """Thin wrapper kept for compatibility — delegates to ChessNet."""
    def __init__(self, net): self.net = net
    def reset(self):          self.net.td_reset()
    def step(self, b, c, reward=None): self.net.td_step(b, c, reward)
    def finish(self, b, outcome):      self.net.td_finish(b, outcome)


class ReplayBuffer:
    """
    Experience replay buffer — stores (encoding, outcome) pairs.

    Backed by a ring buffer: once it reaches maxlen, a new position overwrites
    the oldest slot in place (O(1)) instead of pop(0) on a list, which shifts
    every element down by one (O(n)) on every single push.  `pos` is the write
    pointer — the index of the current oldest entry.
    """
    def __init__(self, maxlen=100000):
        self.buf    = []        # grows to maxlen, then fixed-size + overwritten
        self.maxlen = maxlen
        self.pos    = 0         # ring write pointer (index of the oldest entry)
        self.schema_version = 0
        self.metadata = {}
        self.last_load_error = None

    def push(self, enc, outcome, **metadata):
        if metadata:
            item = {'encoding': enc, 'target': float(outcome), **metadata}
        else:
            item = (enc, float(outcome))
        self.push_sample(item)

    def push_sample(self, item):
        """Insert either a metadata-rich sample or a legacy (encoding, target)."""
        if isinstance(item, dict):
            if 'encoding' not in item:
                raise ValueError('training sample is missing encoding')
            item = dict(item)
        if len(self.buf) < self.maxlen:
            self.buf.append(item)                 # still filling — O(1)
        else:
            self.buf[self.pos] = item             # overwrite oldest — O(1)
            self.pos = (self.pos + 1) % self.maxlen

    def split(self, validation_fraction=VALIDATION_FRACTION,
              split_seed=VALIDATION_SPLIT_SEED):
        """Return leakage-safe train/validation samples grouped by game ID."""
        train = []
        validation = []
        excluded = []
        for item in self.buf:
            if isinstance(item, dict) and not item.get('trainable', True):
                excluded.append(item)
                continue
            target = training_sample_target(item, TRAIN_OUTCOME_WEIGHT)
            if target is None:
                excluded.append(item)
                continue
            game_id = item.get('game_id') if isinstance(item, dict) else None
            destination = validation if validation_game_split(
                game_id, validation_fraction, split_seed) == 'validation' else train
            destination.append(item)
        return train, validation, excluded

    def sample(self, n=1024, partition=None, validation_fraction=VALIDATION_FRACTION,
               split_seed=VALIDATION_SPLIT_SEED):
        pool = self.buf
        if partition is not None:
            train, validation, _ = self.split(validation_fraction, split_seed)
            if partition == 'train':
                pool = train
            elif partition == 'validation':
                pool = validation
            else:
                raise ValueError("partition must be 'train', 'validation', or None")
        if not pool:
            return []
        idx = np.random.choice(len(pool), min(n, len(pool)), replace=False)
        return [pool[i] for i in idx]

    def save(self, path=None, metadata=None):
        destination = os.fspath(path or REPLAY_FILE)
        # Persist oldest→newest so load() can treat index 0 as the oldest.
        items = self.buf if self.pos == 0 else self.buf[self.pos:] + self.buf[:self.pos]
        payload = {
            'schema_version': REPLAY_SCHEMA_VERSION,
            'saved_at_utc': datetime.now(timezone.utc).isoformat(),
            'maxlen': self.maxlen,
            'items': items,
            'metadata': dict(metadata or {}),
        }
        _atomic_pickle_dump(payload, destination)
        self.schema_version = REPLAY_SCHEMA_VERSION
        self.metadata = payload['metadata']
        return {'schema_version': REPLAY_SCHEMA_VERSION, 'items': len(items)}

    def load(self, path=None):
        source = os.fspath(path or REPLAY_FILE)
        if os.path.exists(source):
            try:
                with open(source, 'rb') as f:
                    payload = pickle.load(f)
                self.buf = payload.get('items', []) if isinstance(payload, dict) else payload
                self.schema_version = int(payload.get('schema_version', 0)) \
                    if isinstance(payload, dict) else 0
                self.metadata = dict(payload.get('metadata', {})) \
                    if isinstance(payload, dict) else {}
                # Enforce the cap: a buffer saved under a larger maxlen is
                # trimmed to the most recent maxlen positions (drops oldest).
                if len(self.buf) > self.maxlen:
                    self.buf = self.buf[-self.maxlen:]
                # File is stored oldest→newest, so the oldest slot is index 0.
                self.pos = 0
                self.last_load_error = None
                return True
            except Exception as exc:
                self.last_load_error = f'{type(exc).__name__}: {exc}'
        return False


def regression_metrics(predictions, targets):
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(predictions) != len(targets):
        raise ValueError('prediction and target counts differ')
    if not len(targets):
        return {'positions': 0, 'mse': None, 'mae': None,
                'bias': None, 'correlation': None}
    errors = predictions - targets
    correlation = None
    if len(targets) >= 2 and np.std(predictions) > 0 and np.std(targets) > 0:
        correlation = float(np.corrcoef(predictions, targets)[0, 1])
    return {
        'positions': len(targets),
        'mse': float(np.mean(errors * errors)),
        'mae': float(np.mean(np.abs(errors))),
        'bias': float(np.mean(errors)),
        'correlation': correlation,
    }


def validation_report(net, replay, outcome_weight=None, blend_grid=None,
                      max_samples=VALIDATION_MAX_SAMPLES,
                      validation_fraction=VALIDATION_FRACTION,
                      split_seed=VALIDATION_SPLIT_SEED):
    """Measure held-out value quality using the evaluation used during play.

    Schema-v2 samples retain the pre-blend classical score and post-blend
    endgame term, so every candidate blend follows ``evaluate()`` exactly.
    Older samples only retained a transformed final classical value; those are
    reported explicitly as approximations and are used only when no exact
    validation samples are available.
    """
    weight = (net.target_outcome_weight if outcome_weight is None
              else float(outcome_weight))
    train, validation, excluded = replay.split(validation_fraction, split_seed)
    selected = list(validation)
    if max_samples is not None and len(selected) > max_samples:
        rng = random.Random(split_seed)
        indices = sorted(rng.sample(range(len(selected)), max_samples))
        selected = [selected[index] for index in indices]

    targets = [training_sample_target(sample, weight) for sample in selected]
    neural = net.predict_training_samples(selected) if selected else np.zeros(0)
    neural_metrics = regression_metrics(neural, targets)

    if blend_grid is None:
        blend_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    blends = sorted({round(float(value), 6)
                     for value in (*blend_grid, float(net.eval_blend))
                     if 0.0 <= float(value) <= 1.0})
    blend_rows = []
    blend_samples = []
    for index, sample in enumerate(selected):
        if not isinstance(sample, dict) or sample.get('classical_target') is None:
            continue
        # Very early metadata-rich samples did not record perspective. They
        # were encoded from White's perspective by the old import path.
        color = sample.get('color', 'w')
        if color not in ('w', 'b'):
            continue
        exact = (sample.get('evaluation_contract') == 'runtime_cp_v1'
                 and sample.get('runtime_classical_cp') is not None)
        if exact:
            classical_cp = int(sample['runtime_classical_cp'])
            post_blend_cp = int(sample.get('runtime_post_blend_cp') or 0)
            forced_cp = sample.get('runtime_forced_cp')
        else:
            # Legacy data stored tanh(final classical score / scale). Inverting
            # recovers that score to rounding precision, but cannot separate
            # the post-blend endgame term, so non-zero blends are approximate.
            bounded = float(np.clip(sample['classical_target'],
                                    -1.0 + 1e-12, 1.0 - 1e-12))
            side_cp = int(round(np.arctanh(bounded) * TRAIN_TARGET_SCORE_SCALE))
            classical_cp = side_cp if color == 'w' else -side_cp
            post_blend_cp = 0
            forced_cp = None
        neural_side_cp = neural_value_to_cp(neural[index])
        neural_white_cp = neural_side_cp if color == 'w' else -neural_side_cp
        blend_samples.append({
            'target': targets[index],
            'color': color,
            'classical_cp': classical_cp,
            'neural_cp': neural_white_cp,
            'post_blend_cp': post_blend_cp,
            'forced_cp': forced_cp,
            'exact': exact,
        })

    exact_count = sum(item['exact'] for item in blend_samples)
    approximate_count = len(blend_samples) - exact_count
    for blend in blends:
        exact_predictions, exact_targets = [], []
        approximate_predictions, approximate_targets = [], []
        for item in blend_samples:
            white_cp = runtime_evaluation_score(
                item['classical_cp'], item['neural_cp'], blend,
                item['post_blend_cp'], item['forced_cp'])
            side_cp = white_cp if item['color'] == 'w' else -white_cp
            prediction = score_to_training_value(side_cp)
            if item['exact']:
                exact_predictions.append(prediction)
                exact_targets.append(item['target'])
            else:
                approximate_predictions.append(prediction)
                approximate_targets.append(item['target'])
        exact_metrics = regression_metrics(exact_predictions, exact_targets)
        approximate_metrics = regression_metrics(
            approximate_predictions, approximate_targets)
        primary = exact_metrics if exact_count else approximate_metrics
        row = {
            'blend': blend,
            **primary,
            'scope': ('exact_runtime' if exact_count else 'legacy_approximation'),
            'exact_runtime': exact_metrics,
            'legacy_approximation': approximate_metrics,
        }
        blend_rows.append(row)
    measurable_rows = [row for row in blend_rows if row['mse'] is not None]
    best_blend = min(measurable_rows, key=lambda row: row['mse']) \
        if measurable_rows else None
    current_blend_metrics = next(
        (row for row in blend_rows
         if abs(row['blend'] - float(net.eval_blend)) < 1e-6), None)

    def game_count(samples):
        return len({sample.get('game_id') for sample in samples
                    if isinstance(sample, dict) and sample.get('game_id') is not None})

    return {
        'split_seed': int(split_seed),
        'validation_fraction': float(validation_fraction),
        'outcome_weight': weight,
        'train_positions': len(train),
        'validation_positions': len(validation),
        'evaluated_validation_positions': len(selected),
        'excluded_positions': len(excluded),
        'train_games': game_count(train),
        'validation_games': game_count(validation),
        'legacy_train_positions': sum(not isinstance(sample, dict) for sample in train),
        'neural': neural_metrics,
        'evaluation_contract': 'runtime_cp_v1',
        'blend_evaluable_positions': len(blend_samples),
        'exact_runtime_positions': exact_count,
        'legacy_approximate_positions': approximate_count,
        'blend_candidates': blend_rows,
        'best_blend': best_blend,
        'current_blend': float(net.eval_blend),
        'current_blend_metrics': current_blend_metrics,
    }


def _batch_train(net, replay, **kwargs):
    """Train only on the training-game partition and report held-out quality."""
    batch_size = 1024 if net._use_torch else 256
    samples = replay.sample(batch_size, partition='train')
    if len(samples) < 256:
        return None
    net.batch_train(samples)
    net.last_validation = validation_report(net, replay, max_samples=1024)
    return net.last_validation


_CHESS_NET  = None


_REPLAY_BUF = None


_NET_INIT_LOCK = threading.Lock()


def _get_net():
    """Publish the shared network only after construction and loading finish."""
    supplied = _active_engine().network
    if supplied is not None:
        return supplied
    global _CHESS_NET
    if _CHESS_NET is None:
        with _NET_INIT_LOCK:
            if _CHESS_NET is None:
                net = ChessNet()
                net.load()
                _CHESS_NET = net
    return _CHESS_NET


def _get_replay():
    global _REPLAY_BUF
    if _REPLAY_BUF is None:
        _REPLAY_BUF = ReplayBuffer()
        _REPLAY_BUF.load()
    return _REPLAY_BUF


def nn_games_trained():
    return _get_net().games_trained
