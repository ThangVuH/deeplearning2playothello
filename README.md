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