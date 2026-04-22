"""Self-play training: run this to train the AI."""
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shogi_ai.network.model import ShogiNet
from shogi_ai.training.self_play import run_self_play
from shogi_ai.training.trainer import Trainer
from shogi_ai.training.replay_buffer import ReplayBuffer

# ---- Config ----
GAMES_PER_ITER   = 5      # self-play games per iteration
NUM_SIMULATIONS  = 200    # MCTS simulations per move
BATCH_SIZE       = 256
NUM_BATCHES      = 50     # gradient steps per iteration
MIN_BUFFER_SIZE  = 1000   # start training when buffer has this many positions
MAX_ITERATIONS   = 1000   # set to 0 for infinite
MODELS_DIR       = Path(__file__).parent / 'models'
DATA_DIR         = Path(__file__).parent / 'data'


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training on: {device}")

    model = ShogiNet(num_res_blocks=10, channels=128).to(device)
    trainer = Trainer(model, device=device, models_dir=str(MODELS_DIR))
    buffer = ReplayBuffer(max_size=200_000, data_dir=str(DATA_DIR))

    # Resume if checkpoint exists
    if trainer.load_latest():
        buffer.load()

    iteration = 0
    try:
        while MAX_ITERATIONS == 0 or iteration < MAX_ITERATIONS:
            iteration += 1
            trainer.iteration = iteration
            print(f"\n===== Iteration {iteration} =====")

            # 1. Self-play
            print(f"Generating {GAMES_PER_ITER} self-play games...")
            game_data = run_self_play(model, num_games=GAMES_PER_ITER,
                                      num_simulations=NUM_SIMULATIONS, device=device)
            buffer.add_game(game_data)
            print(f"Buffer size: {len(buffer)}")

            # 2. Train
            if len(buffer) >= MIN_BUFFER_SIZE:
                print("Training network...")
                metrics = trainer.train_step(buffer, batch_size=BATCH_SIZE,
                                             num_batches=NUM_BATCHES)
                if metrics:
                    print(f"  Loss: {metrics['loss']:.4f}  "
                          f"Policy: {metrics['policy_loss']:.4f}  "
                          f"Value: {metrics['value_loss']:.4f}")
            else:
                print(f"Buffer too small for training ({len(buffer)}/{MIN_BUFFER_SIZE})")

            # 3. Save
            if iteration % 5 == 0:
                trainer.save()
                buffer.save()

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving...")
        trainer.save(tag='interrupted')
        buffer.save()
        print("Saved. Goodbye!")


if __name__ == '__main__':
    main()
