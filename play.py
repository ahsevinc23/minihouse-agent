"""Play Minihouse against a saved network in a local browser."""

import argparse
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from action_generator import (
    ACTION_DROP_PIECE,
    ACTION_FROM_SQUARE,
    ACTION_PROMOTES_TO,
    ACTION_TO_SQUARE,
    get_legal_actions,
    get_next_state,
    has_check,
)
from board_state import Piece
from evaluation import load_checkpoint
from game_state import GameState
from mcts import action_outcome, search
from network import network_fn


SOURCES, TARGETS, PROMOTIONS, DROPS = map(
    np.asarray, (ACTION_FROM_SQUARE, ACTION_TO_SQUARE, ACTION_PROMOTES_TO, ACTION_DROP_PIECE)
)
legal_actions = jax.jit(get_legal_actions)


@jax.jit
def apply_action(game, action):
    state = get_next_state(game.State, action)
    done, reward, _ = action_outcome(game, state)
    return game.play(state), done, reward


class Match:
    def __init__(self, checkpoint, simulations, max_depth):
        self.variables, _, self.model_step = load_checkpoint(checkpoint)
        self.simulations = simulations
        self.max_depth = max_depth
        self.reset()

    def reset(self):
        self.game = GameState.init()
        self.key = jax.random.key(secrets.randbits(32))
        self.result = None
        self.last_move = []

    def state(self):
        state = self.game.State
        black_to_move = bool(state.PlayerTurn)
        board = np.asarray(state.Board)
        if black_to_move:
            board = -board[::-1, ::-1]
            white_bank, black_bank = state.OpponentBank, state.PlayerBank
        else:
            white_bank, black_bank = state.PlayerBank, state.OpponentBank

        moves = []
        if not self.result and not black_to_move:
            for action in np.flatnonzero(np.asarray(legal_actions(state))):
                source, target, drop = int(SOURCES[action]), int(TARGETS[action]), int(DROPS[action])
                promotion = 0
                if drop < 0 and board.flat[source] == Piece.P and target < 6:
                    promotion = int(PROMOTIONS[action])
                moves.append({"id": int(action), "from": source, "to": target,
                              "drop": drop, "promotion": promotion})

        return {
            "board": board.ravel().tolist(),
            "white_bank": np.asarray(white_bank).tolist(),
            "black_bank": np.asarray(black_bank).tolist(),
            "moves": moves,
            "last_move": self.last_move,
            "ply": int(self.game.MovesCount),
            "check": bool(has_check(state.Board)) if not self.result else False,
            "turn": "black" if black_to_move else "white",
            "result": self.result,
            "model_step": self.model_step,
            "simulations": self.simulations,
        }

    def advance(self, action):
        black_to_move = bool(self.game.State.PlayerTurn)
        source, target, drop = int(SOURCES[action]), int(TARGETS[action]), int(DROPS[action])
        convert = (lambda square: 35 - square) if black_to_move else (lambda square: square)
        self.last_move = [convert(target)] if drop >= 0 else [convert(source), convert(target)]
        self.game, done, reward = apply_action(self.game, jnp.int32(action))
        if bool(done):
            if int(reward):
                self.result = "Model kazandı." if black_to_move else "Kazandın!"
            else:
                self.result = "Berabere."

    def human_move(self, action):
        if self.result or bool(self.game.State.PlayerTurn):
            raise ValueError("Şu anda hamle yapamazsın.")
        legal = np.asarray(legal_actions(self.game.State))
        if not 0 <= action < len(legal) or not legal[action]:
            raise ValueError("Geçersiz hamle.")
        self.advance(action)

    def model_move(self):
        if self.result or not bool(self.game.State.PlayerTurn):
            raise ValueError("Modelin sırası değil.")
        self.key, move_key = jax.random.split(self.key)
        batch = jax.tree.map(lambda x: x[None, ...], self.game)
        policy = search(self.variables, move_key, batch, network_fn,
                        self.simulations, self.max_depth)
        self.advance(int(policy.action[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Path to the saved .npz weights")
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.simulations < 1:
        parser.error("--simulations must be positive")
    checkpoints = list(Path(__file__).parent.glob("minihouse_*_step_*.npz"))
    checkpoint = args.checkpoint or (max(checkpoints, key=lambda p: p.stat().st_mtime) if checkpoints else None)
    if checkpoint is None:
        parser.error("No checkpoint found. Use --checkpoint PATH.")
    match = Match(checkpoint, args.simulations, 32)
    lock = threading.Lock()
    html = Path(__file__).with_name("play.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, status, data, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, value):
            self.send_data(status, json.dumps(value).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path == "/":
                self.send_data(200, html, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with lock:
                    self.send_json(200, match.state())
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                with lock:
                    if self.path == "/api/move":
                        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                        match.human_move(int(body["action"]))
                    elif self.path == "/api/model":
                        match.model_move()
                    elif self.path == "/api/reset":
                        match.reset()
                    else:
                        self.send_error(404)
                        return
                    self.send_json(200, match.state())
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                self.send_json(400, {"error": str(exc)})

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Model step {match.model_step:,} · {checkpoint.name}", flush=True)
    print(f"Minihouse hazır: http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
