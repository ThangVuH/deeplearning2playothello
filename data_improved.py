
import h5py
import numpy as np
import torch

from torch.utils.data import Dataset


class OthelloAllMovesDataset(Dataset):
    """
    Uses every move from every complete game.

    Input:
        Board state from current player's perspective.

    Target:
        Actual move played (0-63).

    The original data.py remains unchanged.
    """

    def __init__(
        self,
        h5_path,
        game_list,
        augment=False
    ):

        self.h5_path = h5_path
        self.augment = augment

        with open(game_list, "r") as f:
            self.game_names = [
                line.strip().replace(".h5", "")
                for line in f
                if line.strip()
            ]

        self.samples = []

        with h5py.File(self.h5_path, "r") as h5:

            for game_name in self.game_names:

                game = np.asarray(h5[game_name])

                boards = game[0]
                moves = game[1]

                for t in range(60):

                    # Black plays at even indices.
                    # White plays at odd indices.
                    player = 1 if t % 2 == 0 else -1

                    # Normalize from current player's perspective.
                    board = boards[t].astype(np.float32) * player

                    target = int(np.argmax(moves[t]))

                    self.samples.append((board, target))

        print(
            f"Loaded {len(self.samples)} samples "
            f"from {len(self.game_names)} games."
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        board, target = self.samples[index]

        board = board.copy()

        if self.augment:

            # Randomly apply one of the 8 board symmetries.
            rotation = np.random.randint(4)
            board = np.rot90(board, rotation)

            target_board = np.zeros((8, 8), dtype=np.float32)
            target_board.flat[target] = 1.0

            target_board = np.rot90(target_board, rotation)

            if np.random.rand() < 0.5:
                board = np.fliplr(board)
                target_board = np.fliplr(target_board)

            target = int(np.argmax(target_board))

        board = torch.tensor(
            np.ascontiguousarray(board),
            dtype=torch.float32
        )

        target = torch.tensor(target, dtype=torch.long)

        return board, target
