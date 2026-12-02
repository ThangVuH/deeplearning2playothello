# DeepLearning2PlayOthello


## Installation

To install the required dependencies, run the following command:

```bash
pip install scikit-learn pandas tabulate matplotlib h5py scipy tqdm torch torchvision
```
Or
```bash
pip install -r requirements.txt
```

This package contains files as follows:

- **networks_[your_student_number].py**: This file contains your networks. You can define and compare several models with different class names in this file. You should change the name of this file to your student number, which is unique, so that several students' networks files can sit in the same directory (for example for the champion league) without overwriting one another.
- **training_[x].py**: This code is provided as an example training script. `train_all` saves each improved checkpoint with `torch.jit.script(self).save(...)`: a TorchScript checkpoint embeds the model's code together with its weights, so `game.py` can load anyone's checkpoint and play a match without importing that student's `networks_[student_number].py`.
- **data.py**: This file is responsible for handling data loading and preprocessing tasks. It includes functions to prepare datasets for training and evaluation, ensuring compatibility with the models defined in the networks file. `dataset_conf["path_dataset"]` now points to a single `.h5` file holding every game (built with `build_dataset.py`), rather than a directory of one `.h5` file per game.
- **build_dataset.py**: Utility that consolidates a directory of one-file-per-game `.h5` logs into the single `.h5` file `data.py` expects, so a dataset build no longer has to open thousands of small files.
- **game.py**: This code is used for playing the Othello game between two models. The game will be run twice with different colors for each player (different starting player), and it generates a GIF file as the log of each game. Player checkpoints are loaded with `torch.jit.load`.
- **utile.py**: This file contains functions that will be used as the rules and different steps of the games.

## How to run

All commands are run from inside the `deeplearning2playothello/` directory.

### 1. Build the dataset (once)

`data.py` reads one consolidated `.h5` file. Build it from the directory of per-game files:

```bash
python build_dataset.py ../dataset ../dataset/othello_games.h5
```

### 2. Train a model

```bash
python training_One2One.py     # MLP, one board -> one move
python training_Many2One.py    # LSTM, sequence of boards -> one move
```

Each improved checkpoint is saved as a TorchScript file `save_models_<MODEL>/model_<epoch>.pt` (for example `save_models_MLP/model_5.pt`).

### 3. Play a game between two models

```bash
python game.py <path_to_player1.pt> <path_to_player2.pt>
```

Example:

```bash
python game.py save_models_MLP/model_5.pt save_models_LSTM/model_9.pt
```

Two games are played so that each model plays once as Black (Black always starts). Moves are printed in the terminal, the winner and its margin are printed at the end of each game, and the games are saved as `games/game_0.gif` and `games/game_1.gif` (the GIF export needs ImageMagick installed). You can play a model against itself, or against a classmate's checkpoint: no code from their `networks_*.py` file is needed.

### 4. Run a league between several models

Put every checkpoint in one directory, named `model_<student_number>.pt`, then run:

```bash
python ENSIM_champions_league.py <models_dir>/ [group]
```

Note the trailing `/` on the directory. Every pair of models plays both colours, and the final ranking is printed. `group` is optional (default `all`) and only matters when a `../students_num.csv` roster exists.

## Project rules

1. **No pretrained Othello models.** You may not use any model, weights, or checkpoint that was already trained to play Othello/Reversi (or trained on Othello game data), wherever it comes from (Hugging Face, GitHub, papers, other students, ...). Pretrained models that are task-agnostic or trained on another domain (for example ImageNet CNNs/ViTs or general-purpose language/sequence models) are allowed, as long as you fine-tune them yourself on the provided data. Say in your report which pretrained model you used and where it came from.
2. **Model size limit: 50 MB.** The saved model file you submit (the TorchScript `.pt` checkpoint loaded by `game.py`, including any pretrained backbone) must not exceed **50 MB** on disk, i.e. roughly 12 million parameters stored in float32 (4 bytes per parameter). Report the file size and the number of parameters of every submitted model. You can check the size with `ls -lh <model>.pt`.
