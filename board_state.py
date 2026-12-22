from enum import IntEnum
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp


class Piece(IntEnum):
    EMPTY = 0
    K = 1
    R = 2
    R_PROMOTED = 3
    N = 4
    N_PROMOTED = 5
    B = 6
    B_PROMOTED = 7
    P = 8


class Bank(IntEnum):
    R = 0
    N = 1
    B = 2
    P = 3

#used for hashing
_Z = jnp.asarray(np.random.default_rng(0).integers(0, 2**32, (2, 36 * 17 + 24 + 1), dtype=np.uint64).astype(np.uint32))


class BoardState(NamedTuple):
    Board: jax.Array
    PlayerBank: jax.Array
    OpponentBank: jax.Array
    PlayerTurn: jax.Array

    @staticmethod
    def init() -> "BoardState":
        b = np.zeros((6, 6), np.int8)
        b[5, :4] = [Piece.K, Piece.R, Piece.N, Piece.B]
        b[4, 0] = Piece.P
        b -= np.rot90(b, 2)
        z = jnp.zeros(4, jnp.int8)
        return BoardState(jnp.asarray(b), z, z, jnp.bool_(False))

    def flip(self) -> "BoardState":
        return BoardState(-jnp.rot90(self.Board, 2), self.OpponentBank, self.PlayerBank, ~self.PlayerTurn)

    def hash(self) -> jax.Array:
        sq = jnp.arange(36) * 17 + self.Board.ravel() + 8
        bk = 612 + jnp.arange(8) * 3 + jnp.concatenate([self.PlayerBank, self.OpponentBank])
        return _Z[:, sq].sum(-1) + _Z[:, bk].sum(-1) + _Z[:, 636] * self.PlayerTurn
