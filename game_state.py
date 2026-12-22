from typing import NamedTuple
import jax
import jax.numpy as jnp
from board_state import BoardState

MAX_MOVES = 300


class GameState(NamedTuple):
    State: BoardState
    MovesSeen: jax.Array
    MovesCounter: jax.Array
    MovesCount: jax.Array

    @staticmethod
    def init() -> "GameState":
        s = BoardState.init()
        seen = jnp.zeros((MAX_MOVES + 1, 2), jnp.uint32).at[0].set(s.hash())
        return GameState(s, seen, jnp.zeros(MAX_MOVES + 1, jnp.bool_), jnp.int32(0))

    def _find(self, hash: jax.Array) -> tuple[jax.Array, jax.Array]:
        m = jnp.all(self.MovesSeen == hash, -1) & (jnp.arange(MAX_MOVES + 1) <= self.MovesCount)
        i = jnp.argmax(m)
        return m[i], i

    def times_seen(self, hash: jax.Array) -> jax.Array:
        found, i = self._find(hash)
        return found.astype(jnp.int32) + (found & self.MovesCounter[i])

    def play(self, s: BoardState) -> "GameState":
        '''returns GameState resulting from playing a move'''
        hash = s.hash()
        found, i = self._find(hash)
        k = self.MovesCount + 1
        return GameState(s, self.MovesSeen.at[k].set(hash), self.MovesCounter.at[i].set(self.MovesCounter[i] | found), k)
