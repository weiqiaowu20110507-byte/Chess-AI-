"""Self-play workers, training orchestration, and PGN import."""

from ._dependencies import (
    _TORCH_OK,
    hashlib,
    importlib,
    mp,
    np,
    os,
    pickle,
    queue,
    random,
    sys,
    time,
    torch,
    uuid,
)
from .board import (
    Board,
    _mix64,
    _piece_hash,
    apply_move,
    draw_status,
    is_in_check,
    legal_moves,
    move_parts,
    move_uci,
    zobrist_hash,
)
from .book import (
    _move_uci_to_internal,
    get_opening_book,
    parse_pgn_file,
)
from .config import (
    CHECKPOINT_SCHEMA_VERSION,
    COOLDOWN_MINUTES,
    DEFAULT_SELFPLAY_SEED,
    NUM_WORKERS,
    OPENING_BOOK_FILE,
    SELFPLAY_DEDUPLICATE_POSITIONS,
    SELFPLAY_INCLUDE_START_POSITION,
    SELFPLAY_OPENING_FILE,
    SELFPLAY_OPENING_MAX_PLIES,
    SELFPLAY_QUIET_ONLY,
    TEACHER_FILE,
    TEACHER_MATCH_GAMES,
    TEACHER_MOVE_TIME,
    TRAINING_SAMPLE_SCHEMA_VERSION,
    TRAIN_DEPTH,
    TRAIN_OUTCOME_WEIGHT,
    WEIGHTS_FILE,
    WORK_MINUTES,
)
from .evaluation import (
    evaluate,
)
from .network import (
    _DEVICE,
    _batch_train,
    _checkpoint_path,
    _get_net,
    _get_replay,
    append_training_event,
    combine_training_target,
    encode_board,
    score_to_training_value,
)
from .search import (
    best_move_id,
)


_teacher_engine = None


def _load_teacher_engine():
    """Load the stronger classical engine from chess.py without executing it as a script."""
    global _teacher_engine
    if _teacher_engine is not None:
        return _teacher_engine
    if not os.path.exists(TEACHER_FILE):
        return None
    try:
        spec = importlib.util.spec_from_file_location('teacher_chess', TEACHER_FILE)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _teacher_engine = mod
        return mod
    except Exception:
        sys.modules.pop('teacher_chess', None)
        return None


def teacher_best_move(board, color, time_limit=TEACHER_MOVE_TIME, max_depth=6):
    """Return the classical engine move for `board` and `color`."""
    mod = _load_teacher_engine()
    if mod is None:
        return None
    try:
        return mod.best_move_id(board.copy(), color, time_limit=time_limit, max_depth=max_depth)
    except Exception:
        return None


def teacher_eval(board, color):
    """Classical engine evaluation, normalized to [-1, 1]."""
    mod = _load_teacher_engine()
    if mod is None:
        return 0.0
    try:
        val = mod.evaluate(board.copy())
        if color == 'b':
            val = -val
        return float(np.clip(val / 2000.0, -1.0, 1.0))
    except Exception:
        return 0.0


def teacher_target(board, color, outcome=None):
    """Create a training target from actual outcome or teacher eval."""
    if outcome is not None:
        return float(outcome if color == 'w' else -outcome)
    return teacher_eval(board, color)


def _play_one_desk_match(nn_color='w', teacher_color='b', nn_time=0.35, teacher_time=0.5, max_depth=6):
    """Play a single game with NNUE as `nn_color`, teacher as `teacher_color`."""
    board = Board()
    turn = 'w'
    opp = {'w': 'b', 'b': 'w'}
    MAX_MOVES = 200

    for _ in range(MAX_MOVES):
        legal = legal_moves(board, turn)
        if not legal:
            if is_in_check(board, turn):
                winner = opp[turn]
                return 1.0 if winner == nn_color else -1.0
            return 0.0
        if draw_status(board, turn, legal):
            return 0.0

        if turn == nn_color:
            move = best_move_id(board, turn, time_limit=nn_time, max_depth=max_depth)
            if move is None:
                return -1.0 if nn_color == 'w' else 1.0
        else:
            move = teacher_best_move(board, turn, time_limit=teacher_time, max_depth=max_depth)
            if move is None:
                return 1.0 if nn_color == 'w' else -1.0

        r0, c0, r1, c1, flag, promotion = move_parts(move)
        board = apply_move(board, r0, c0, r1, c1, flag, promotion)
        if board is None:
            return 0.0
        turn = opp[turn]

    return 0.0


def teacher_match_summary(num_games=TEACHER_MATCH_GAMES, nn_time=0.35, teacher_time=0.5, max_depth=6):
    """Run a small duel and return the tactical verdict: NNUE wins, teacher wins, or draw."""
    if _load_teacher_engine() is None:
        return {'nn_wins': 0, 'teacher_wins': 0, 'draws': 0, 'total': 0, 'nn_win_rate': 0.0}

    nn_wins = 0
    teacher_wins = 0
    draws = 0
    total = 0

    for game_idx in range(num_games):
        nn_color = 'w' if game_idx % 2 == 0 else 'b'
        teacher_color = 'b' if nn_color == 'w' else 'w'
        score = _play_one_desk_match(nn_color, teacher_color, nn_time, teacher_time, max_depth)
        total += 1
        if score > 0.0:
            nn_wins += 1
        elif score < 0.0:
            teacher_wins += 1
        else:
            draws += 1

    win_rate = (nn_wins / total) if total else 0.0
    return {
        'nn_wins': nn_wins,
        'teacher_wins': teacher_wins,
        'draws': draws,
        'total': total,
        'nn_win_rate': win_rate,
    }


def should_continue_teacher_training(teacher_gate_value):
    """Teacher supervision is intentionally disabled. Keep self-play training only."""
    return False


def import_pgn(path, max_games=None, add_to_book=True, add_to_replay=True):
    """
    Load games from a PGN file and feed them into the system:
      - Positions go into the NN replay buffer (so it learns from masters)
      - Opening positions (first 12 moves) extend the opening book
    """
    if not _TORCH_OK:
        print("  PyTorch not available — replay training will be slow.")

    net    = _get_net()
    replay = _get_replay()
    book   = get_opening_book() if add_to_book else None

    print(f"\n  Importing PGN: {path}")
    print(f"  This may take a while for large files...\n")

    games_done = positions_added = book_added = 0
    start      = time.time()

    for moves, outcome in parse_pgn_file(path, max_games):
        try:
            games_done += 1
            game_signature = f"{outcome}|{' '.join(move_uci(item[2]) for item in moves)}"
            game_id = 'pgn:' + hashlib.sha256(
                game_signature.encode('utf-8')).hexdigest()[:24]
            game_result = ('white_win' if outcome > 0 else
                           'black_win' if outcome < 0 else 'draw')
            for ply, (snap, color, mv) in enumerate(moves):
                if add_to_replay:
                    enc = encode_board(snap, color)
                    signed = outcome if color == 'w' else -outcome
                    classical_cp, eval_details = evaluate(
                        snap, color, nn_weight_override=0.0, return_details=True)
                    classical_stm = classical_cp if color == 'w' else -classical_cp
                    replay.push(
                        enc, signed, game_id=game_id, source='pgn', ply=ply,
                        sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
                        color=color, game_status=game_result, trainable=True,
                        outcome_target=float(signed), search_target=None,
                        classical_target=score_to_training_value(classical_stm),
                        evaluation_contract=eval_details['contract'],
                        runtime_classical_cp=eval_details['classical_cp'],
                        runtime_post_blend_cp=eval_details['post_blend_cp'],
                        runtime_forced_cp=eval_details['forced_cp'],
                        target_outcome_weight=1.0)
                    positions_added += 1
                # First 12 ply go in opening book
                if add_to_book and ply < 24:
                    key = _piece_hash(snap, color)
                    mv_key = tuple(mv)
                    entries = book.setdefault(key, [])
                    # Increment weight if move already present
                    for i, (m, w) in enumerate(entries):
                        if m == mv_key:
                            entries[i] = (m, w + 1)
                            break
                    else:
                        entries.append((mv_key, 1))
                        book_added += 1
        except Exception:
            # Skip any game that causes processing errors — don't spam output
            continue

        if games_done % 50 == 0:
            elapsed = time.time() - start
            rate    = games_done / max(elapsed, 0.001)
            print(f"  {games_done:>5} games  |  "
                  f"{positions_added:>6} positions  |  "
                  f"{book_added:>5} new book moves  |  "
                  f"{rate:.1f} games/sec", flush=True)

        # Train periodically so a large import teaches the net throughout the
        # import — not just on the final 100k positions left in the buffer.
        if games_done % 500 == 0:
            for _ in range(2):
                _batch_train(net, replay)

    # Save everything
    save_training_state(net, replay, reason='pgn_import_positions')
    if add_to_book:
        try:
            with open(OPENING_BOOK_FILE, 'wb') as f:
                pickle.dump(book, f)
        except Exception:
            pass

    # Train NN on the new positions
    print(f"\n  Imported {games_done} games. Training NN on replay buffer...")
    for _ in range(20):
        _batch_train(net, replay)
    save_training_state(net, replay, reason='pgn_import_complete')

    print(f"  Done!")
    print(f"  Games imported   : {games_done}")
    print(f"  Positions added  : {positions_added}")
    print(f"  Book entries new : {book_added}")
    print(f"  Total replay     : {len(replay.buf)}")


def refresh_worker_model(net, published_version, checkpoint_path=None):
    """Reload an atomically published checkpoint at a game boundary."""
    expected = int(published_version.value)
    if net.model_version == expected:
        return False
    if not net.load(checkpoint_path, restore_rng=False):
        raise RuntimeError(f'worker checkpoint reload failed: {net.last_load_error}')
    if net.model_version != expected:
        raise RuntimeError(
            f'worker loaded model version {net.model_version}, expected {expected}')
    return True


def publish_model_version(net, published_version):
    """Publish only after save() has atomically replaced the checkpoint."""
    with published_version.get_lock():
        published_version.value = int(net.model_version)


def save_training_state(net, replay, seed_counter=None, **extra_metadata):
    """Atomically persist each training artifact with a shared state identifier."""
    if seed_counter is not None:
        net.selfplay_seed_counter = int(seed_counter.value)
    state_id = uuid.uuid4().hex
    common = {
        'state_id': state_id,
        'run_id': net.training_run_id,
        'model_version': int(net.model_version),
        'training_steps': int(net.training_steps),
        'games_trained': int(net.games_trained),
        'selfplay_seed_counter': int(net.selfplay_seed_counter),
        'replay_positions': len(replay.buf),
    }
    common.update(extra_metadata)
    checkpoint = net.save(extra_metadata=common)
    replay_summary = replay.save(metadata=common)
    return checkpoint, replay_summary


def next_selfplay_seed(seed_counter, base_seed):
    """Claim a unique, reproducible game seed from a shared counter."""
    with seed_counter.get_lock():
        index = int(seed_counter.value)
        seed_counter.value = index + 1
    seed = _mix64(int(base_seed) ^ ((index + 1) * 0x9e3779b97f4a7c15))
    return index, seed


def load_selfplay_openings(path=None):
    """Load named UCI opening lines used for reproducible self-play starts."""
    source = os.fspath(path or SELFPLAY_OPENING_FILE)
    openings = []
    try:
        with open(source, encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                name, separator, moves = line.partition('|')
                if not separator or not moves.strip():
                    continue
                openings.append((name.strip(), tuple(moves.split())))
    except OSError:
        return []
    return openings


def select_selfplay_opening(game_seed, openings=None,
                            max_plies=SELFPLAY_OPENING_MAX_PLIES,
                            include_start=SELFPLAY_INCLUDE_START_POSITION):
    """Choose an opening locally so worker scheduling cannot change the result."""
    choices = list(load_selfplay_openings() if openings is None else openings)
    if include_start:
        choices.insert(0, ('Start position', ()))
    if not choices:
        return 'Start position', ()
    rng = random.Random(_mix64(int(game_seed) ^ 0xa0761d6478bd642f))
    name, moves = choices[rng.randrange(len(choices))]
    limit = max(0, int(max_plies))
    return name, tuple(moves[:limit])


def is_quiet_training_position(board, color, moves=None):
    """True when the position is outside check and has no capture/promotion."""
    if is_in_check(board, color):
        return False
    moves = legal_moves(board, color) if moves is None else moves
    for move in moves:
        r0, c0, r1, c1, flag, _promotion = move_parts(move)
        piece = board.get(r0, c0)
        if (board.get(r1, c1) is not None or flag == 'ep'
                or (piece.kind == 'P' and r1 in (0, 7))):
            return False
    return True


def selfplay_search_target(search_info, classical_target):
    """Keep exact tablebase labels instead of silently replacing them."""
    target = score_to_training_value(search_info.get('score'))
    if target is None:
        return classical_target, 'classical_fallback'
    source = 'tablebase' if search_info.get('source') == 'tablebase' else 'search'
    return target, source


def finalize_selfplay_samples(samples, outcome, game_result,
                              outcome_weight=TRAIN_OUTCOME_WEIGHT):
    """Attach a game's result without turning unfinished games into draws."""
    completed = game_result in ('white_win', 'black_win', 'draw')
    finalized = []
    for raw in samples:
        sample = dict(raw)
        color = sample['color']
        outcome_target = None
        if completed and outcome is not None:
            outcome_target = float(outcome if color == 'w' else -outcome)
        sample['game_status'] = game_result
        sample['outcome_target'] = outcome_target
        sample['target_outcome_weight'] = float(outcome_weight)
        sample['target'] = combine_training_target(
            outcome_target, sample.get('search_target'), outcome_weight)
        sample['trainable'] = (game_result != 'aborted' and sample['target'] is not None)
        finalized.append(sample)
    return finalized


def _selfplay_worker(worker_id, result_queue, stop_event, pause_event=None,
                     teacher_gate=None, published_model_version=None,
                     seed_counter=None, selfplay_seed=DEFAULT_SELFPLAY_SEED):
    """Pure self-play training worker. Teacher guidance is fully disabled."""
    if _TORCH_OK:
        torch.set_num_threads(1)

    opp_map   = {'w': 'b', 'b': 'w'}
    MAX_MOVES = 200

    while not stop_event.is_set():
        if pause_event is not None and pause_event.is_set():
            time.sleep(1.0)
            continue

        worker_net = _get_net()
        refreshed = (refresh_worker_model(worker_net, published_model_version)
                     if published_model_version is not None else False)
        if seed_counter is not None:
            seed_index, game_seed = next_selfplay_seed(seed_counter, selfplay_seed)
        else:
            seed_index = 0
            game_seed = _mix64(selfplay_seed ^ (worker_id + 1))
        random.seed(game_seed)
        np.random.seed(game_seed & 0x7fffffff)
        used_model_version = worker_net.model_version
        game_id = f'{worker_net.training_run_id}:{seed_index}'

        board    = Board()
        turn     = 'w'
        opening_name, opening_moves = select_selfplay_opening(game_seed)
        opening_applied = []
        for uci in opening_moves:
            opening_move = _move_uci_to_internal(board, turn, uci)
            if opening_move is None:
                # A malformed external suite must not poison a game. Return to
                # the normal initial position and record the fallback.
                board = Board()
                turn = 'w'
                opening_name = 'Start position (invalid suite fallback)'
                opening_applied = []
                break
            board = apply_move(board, *move_parts(opening_move))
            turn = opp_map[turn]
            opening_applied.append(uci)
        outcome  = None
        game_result = None
        termination = None
        positions = []
        seen_training_positions = set()

        for game_ply in range(len(opening_applied), MAX_MOVES):
            if stop_event.is_set():
                return
            moves = legal_moves(board, turn)
            if not moves:
                if is_in_check(board, turn):
                    outcome = -1.0 if turn == 'w' else 1.0
                    game_result = 'white_win' if outcome > 0 else 'black_win'
                    termination = 'checkmate'
                else:
                    outcome = 0.0
                    game_result = 'draw'
                    termination = 'stalemate'
                break

            draw = draw_status(board, turn, moves)
            if draw:
                outcome = 0.0
                game_result = 'draw'
                termination = draw[1]
                break

            move, search_info = best_move_id(
                board, turn, time_limit=8.0, max_depth=TRAIN_DEPTH, return_info=True)
            if not move:
                game_result = 'aborted'
                termination = 'search_returned_no_move'
                break

            quiet = is_quiet_training_position(board, turn, moves)
            position_key = zobrist_hash(board, turn)
            duplicate = position_key in seen_training_positions
            should_record = not (SELFPLAY_DEDUPLICATE_POSITIONS and duplicate)
            should_record = should_record and (quiet or not SELFPLAY_QUIET_ONLY)
            if should_record:
                seen_training_positions.add(position_key)
                classical_cp, eval_details = evaluate(
                    board, turn, nn_weight_override=0.0, return_details=True)
                classical_stm = classical_cp if turn == 'w' else -classical_cp
                classical_target = score_to_training_value(classical_stm)
                search_target, target_source = selfplay_search_target(
                    search_info, classical_target)
                positions.append({
                    'sample_schema_version': TRAINING_SAMPLE_SCHEMA_VERSION,
                    'encoding': encode_board(board, turn),
                    'game_id': game_id,
                    'source': 'selfplay',
                    'ply': game_ply,
                    'color': turn,
                    'model_version': int(used_model_version),
                    'search_target': search_target,
                    'search_score_cp': search_info.get('score'),
                    'search_depth': int(search_info.get('completed_depth') or 0),
                    'search_source': search_info.get('source'),
                    'target_source': target_source,
                    'classical_target': classical_target,
                    'evaluation_contract': eval_details['contract'],
                    'runtime_classical_cp': eval_details['classical_cp'],
                    'runtime_post_blend_cp': eval_details['post_blend_cp'],
                    'runtime_forced_cp': eval_details['forced_cp'],
                    'quiet': quiet,
                    'opening': opening_name,
                })

            board = apply_move(board, *move_parts(move))
            if not board:
                game_result = 'aborted'
                termination = 'move_application_failed'
                break
            turn = opp_map[turn]

        if game_result is None:
            game_result = 'truncated'
            termination = 'maximum_plies'
        positions = finalize_selfplay_samples(
            positions, outcome, game_result, worker_net.target_outcome_weight)

        result = {
            'schema_version': 2,
            'outcome': outcome,
            'result': game_result,
            'termination': termination,
            'positions': positions,
            'worker_id': worker_id,
            'model_version': used_model_version,
            'seed_index': seed_index,
            'seed': game_seed,
            'refreshed': refreshed,
            'game_id': game_id,
            'opening': opening_name,
            'opening_moves': list(opening_applied),
        }
        while not stop_event.is_set():
            try:
                result_queue.put(result, timeout=1.0)
                break
            except queue.Full:
                continue


def normalize_selfplay_result(result):
    """Accept Phase-4 dictionaries and legacy Phase-3 worker tuples."""
    if isinstance(result, dict):
        required = {'outcome', 'positions', 'worker_id', 'model_version',
                    'seed_index', 'seed', 'refreshed', 'result'}
        missing = required - result.keys()
        if missing:
            raise ValueError(f'self-play result missing fields: {sorted(missing)}')
        return dict(result)
    (outcome, positions, worker_id, model_version,
     seed_index, seed, refreshed) = result
    game_result = ('white_win' if outcome > 0 else
                   'black_win' if outcome < 0 else 'draw')
    return {
        'schema_version': 1,
        'outcome': outcome,
        'result': game_result,
        'termination': 'legacy_worker_result',
        'positions': positions,
        'worker_id': worker_id,
        'model_version': model_version,
        'seed_index': seed_index,
        'seed': seed,
        'refreshed': refreshed,
        'game_id': None,
    }


def train_forever():
    """
    Parallel self-play training.
    NUM_WORKERS child processes generate games in parallel.
    Main process collects results, trains the network, saves weights.
    Press Ctrl+C to stop. Games are journaled individually and the full state
    is saved after each training batch, at cooldowns, and on every exit path.
    """
    net    = _get_net()
    replay = _get_replay()
    rng_restored = net.restore_training_rng()
    checkpoint_state_id = ((net._last_checkpoint_metadata or {}).get('extra') or {}).get(
        'state_id')
    replay_state_id = replay.metadata.get('state_id')

    ctx = mp.get_context('spawn')
    teacher_gate = ctx.Value('b', False)

    # Decide worker count
    if NUM_WORKERS == 0:
        workers = max(1, mp.cpu_count() - 1)   # leave 1 core for main+save
    else:
        workers = max(1, NUM_WORKERS)

    BATCH_EVERY  = 5
    REPORT_EVERY = 1   # report after every game by default

    print("\n" + "═" * 56)
    print("  ♟  Chess Self-Play Trainer  ♟")
    print("═" * 56)
    if _TORCH_OK:
        dev_name = torch.cuda.get_device_name(0) if _DEVICE.type == 'cuda' else str(_DEVICE).upper()
        print(f"  Device   : {dev_name}")
    else:
        print( "  Device   : CPU (numpy fallback — install PyTorch for GPU)")
    wf = WEIGHTS_FILE.replace('.npz', '.pt') if _TORCH_OK else WEIGHTS_FILE
    print(f"  Weights  : {wf}")
    print(f"  Games    : {net.games_trained} trained so far")
    print(f"  Replay   : {len(replay.buf)} positions stored")
    print(f"  Resume   : model v{net.model_version}, step {net.training_steps}, "
          f"seed #{net.selfplay_seed_counter}, RNG {'restored' if rng_restored else 'fresh'}")
    print(f"  Run ID   : {net.training_run_id}")
    if net.checkpoint_schema_version < CHECKPOINT_SCHEMA_VERSION:
        print("  Resume   : legacy checkpoint; scheduler/RNG history starts with this run")
    if (checkpoint_state_id or replay_state_id) and checkpoint_state_id != replay_state_id:
        print("  Warning  : checkpoint and replay are from different saved states")
    print(f"  Depth    : {TRAIN_DEPTH} (per move)")
    print(f"  Workers  : {workers} parallel self-play processes")
    if WORK_MINUTES > 0:
        print(f"  Schedule : work {WORK_MINUTES} min, cooldown {COOLDOWN_MINUTES} min, repeat")
    print("  Press Ctrl+C to stop — every game is journaled; state saves at batches and exit.")
    print("═" * 56 + "\n")

    # Launch worker processes
    result_queue = ctx.Queue(maxsize=workers * 4)
    stop_event   = ctx.Event()
    pause_event  = ctx.Event()   # set during cooldown break
    published_model_version = ctx.Value('Q', net.model_version)
    seed_counter = ctx.Value('Q', net.selfplay_seed_counter)

    procs = []
    game_num = 0
    w_wins   = b_wins = draws = unfinished = 0
    start_t  = time.time()
    work_start = time.time()   # when current work session began

    interrupted = False
    shutdown_reason = 'all_workers_exited'
    try:
        # Publish a schema-v2 checkpoint before workers launch. This also makes
        # brand-new training runs share the main process's exact initialization.
        save_training_state(net, replay, seed_counter, reason='trainer_start')
        publish_model_version(net, published_model_version)
        try:
            append_training_event({
                'event': 'trainer_start',
                'run_id': net.training_run_id,
                'model_version': int(net.model_version),
                'training_steps': int(net.training_steps),
                'games_trained': int(net.games_trained),
                'selfplay_seed_counter': int(net.selfplay_seed_counter),
                'checkpoint_schema_version': CHECKPOINT_SCHEMA_VERSION,
            })
        except OSError as exc:
            print(f"  Warning: could not append training journal: {exc}", flush=True)

        for i in range(workers):
            p = ctx.Process(target=_selfplay_worker,
                            args=(i, result_queue, stop_event, pause_event, teacher_gate,
                                  published_model_version, seed_counter, net.selfplay_seed),
                            daemon=True)
            p.start()
            procs.append(p)

        while True:
            # ── Cooldown check: pause every WORK_MINUTES for COOLDOWN_MINUTES ──
            if WORK_MINUTES > 0 and time.time() - work_start >= WORK_MINUTES * 60:
                pause_event.set()
                cooldown_secs = COOLDOWN_MINUTES * 60
                # Workers finish at most their current game, then wait at the
                # boundary. Keep queued games for processing after cooldown.
                save_training_state(net, replay, seed_counter, reason='cooldown')
                publish_model_version(net, published_model_version)
                print(f"\n  ⏸  Cooldown break — pausing {COOLDOWN_MINUTES} min "
                      f"(CPU rest, weights saved).", flush=True)
                end_break = time.time() + cooldown_secs
                while time.time() < end_break:
                    remain = int(end_break - time.time())
                    mins, secs = remain // 60, remain % 60
                    print(f"  ⏳  Resuming in {mins:02d}:{secs:02d}", end='\r', flush=True)
                    time.sleep(1.0)
                print("\n  ▶  Resuming training…\n", flush=True)
                pause_event.clear()
                work_start = time.time()   # reset clock for next work session

            # Pull a finished game from any worker
            try:
                result = normalize_selfplay_result(result_queue.get(timeout=60.0))
                outcome = result['outcome']
                positions = result['positions']
                wid = result['worker_id']
                used_model_version = result['model_version']
                seed_index = result['seed_index']
                game_seed = result['seed']
                refreshed = result['refreshed']
                game_result = result['result']
                termination = result.get('termination')
            except queue.Empty:
                # No result in 60s — workers may have died
                alive = sum(p.is_alive() for p in procs)
                if alive == 0:
                    print("  All workers died — exiting.")
                    break
                continue

            game_num += 1
            net.games_trained += 1
            net.selfplay_seed_counter = max(
                net.selfplay_seed_counter, int(seed_counter.value))
            event = net.record_selfplay_game(
                wid, used_model_version, seed_index, game_seed,
                outcome, len(positions), game_result, termination)
            event['game_id'] = result.get('game_id')
            try:
                append_training_event(event)
            except OSError as exc:
                print(f"  Warning: could not append training journal: {exc}", flush=True)

            # Push experience to replay buffer
            for sample in positions:
                if isinstance(sample, dict):
                    replay.push_sample(sample)
                else:
                    enc, color = sample
                    signed = outcome if color == 'w' else -outcome
                    replay.push(enc, signed)

            # Train NN on a batch
            if game_num % BATCH_EVERY == 0:
                validation = _batch_train(net, replay)
                save_training_state(net, replay, seed_counter, reason='batch')
                publish_model_version(net, published_model_version)
                if validation and validation['neural']['mse'] is not None:
                    best = validation.get('best_blend')
                    blend_text = (f", best blend {best['blend']:.2f} "
                                  f"(MSE {best['mse']:.5f})" if best else '')
                    print(f"  Validation: {validation['evaluated_validation_positions']} "
                          f"positions, neural MSE {validation['neural']['mse']:.5f}"
                          f"{blend_text}", flush=True)

            # Teacher supervision is intentionally off: the network trains by pure
            # self-play and stores its own improving experience.
            if False:
                pass

            # Tally results
            if game_result == 'white_win':   w_wins += 1
            elif game_result == 'black_win': b_wins += 1
            elif game_result == 'draw':      draws += 1
            else:                            unfinished += 1

            # Report
            if game_num % REPORT_EVERY == 0:
                t      = w_wins + b_wins + draws + unfinished
                rate   = game_num / max(1, time.time() - start_t) * 3600
                teacher_status = 'teacher-off'
                print(f"  Game {net.games_trained:>5}  │  "
                      f"W {w_wins/t*100:4.0f}%  "
                      f"B {b_wins/t*100:4.0f}%  "
                      f"D {draws/t*100:4.0f}%  "
                      f"U {unfinished/t*100:4.0f}%  │  "
                      f"Replay {len(replay.buf):>6}  │  "
                      f"{rate:5.0f} games/hr  │  "
                      f"{teacher_status}  │  worker #{wid} model v{used_model_version}"
                      f"{' refreshed' if refreshed else ''}", flush=True)

    except KeyboardInterrupt:
        interrupted = True
        shutdown_reason = 'keyboard_interrupt'
        print("\n  Stopping workers…", flush=True)
    except Exception:
        shutdown_reason = 'runtime_error'
        raise
    finally:
        pause_event.clear()
        stop_event.set()
        for p in procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        saved = False
        try:
            save_training_state(net, replay, seed_counter,
                                reason=shutdown_reason, interrupted=interrupted)
            saved = True
        except Exception as exc:
            print(f"  ERROR: final training state could not be saved: {exc}", flush=True)
        if saved:
            try:
                append_training_event({
                    'event': 'trainer_stop',
                    'run_id': net.training_run_id,
                    'model_version': int(net.model_version),
                    'training_steps': int(net.training_steps),
                    'games_trained': int(net.games_trained),
                    'selfplay_seed_counter': int(net.selfplay_seed_counter),
                    'reason': shutdown_reason,
                    'interrupted': interrupted,
                })
            except OSError as exc:
                print(f"  Warning: could not append training journal: {exc}", flush=True)
            print(f"  Stopped. Total games: {net.games_trained}")
            print(f"  Weights → {_checkpoint_path()}")
        result_queue.cancel_join_thread()
        result_queue.close()
