"""Self-play training: run this to train the AI."""
import sys
import faulthandler
import traceback
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# C-level crash log (segfault, CUDA abort, etc.)
_fault_log_path = Path(__file__).parent / 'fault.log'
_fault_log = open(_fault_log_path, 'w', encoding='utf-8')
faulthandler.enable(file=_fault_log)

# Redirect stderr to file so CUDA driver errors are captured
_stderr_log_path = Path(__file__).parent / 'stderr.log'
sys.stderr = open(_stderr_log_path, 'w', encoding='utf-8')

import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:False'

from shogi_ai.network.model import ShogiNet
from shogi_ai.training.self_play import run_self_play
from shogi_ai.training.trainer import Trainer
from shogi_ai.training.replay_buffer import ReplayBuffer

# ---- Config ----
GAMES_PER_ITER      = 5      # self-play games per iteration
NUM_SIMULATIONS     = 50     # MCTS simulations per move
BATCH_SIZE          = 256
NUM_BATCHES         = 50     # gradient steps per iteration
MIN_BUFFER_SIZE     = 500    # start training when buffer has this many positions
MAX_ITERATIONS      = 1000   # set to 0 for infinite
USE_MATERIAL_EVAL   = True    # use material score to break draws; set False once AI learns to win
MODELS_DIR       = Path(__file__).parent / 'models'
DATA_DIR         = Path(__file__).parent / 'data'


import threading
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def _gpu_info() -> str:
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024 / 1024
        reserv = torch.cuda.memory_reserved() / 1024 / 1024
        total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        return f"GPU alloc={alloc:.0f}MB reserved={reserv:.0f}MB total={total:.0f}MB"
    return "CPU"


def _thread_info() -> str:
    threads = threading.enumerate()
    names = [t.name for t in threads]
    return f"Threads: {len(threads)} {names}"


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training on: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}  {_gpu_info()}", flush=True)

    model = ShogiNet(num_res_blocks=10, channels=128).to(device)
    model.eval()
    trainer = Trainer(model, device=device, models_dir=str(MODELS_DIR))
    buffer = ReplayBuffer(max_size=50_000, data_dir=str(DATA_DIR))

    # Resume if checkpoint exists
    if trainer.load_latest():
        buffer.load()
    model.eval()  # ensure eval mode after load

    # CPU model for self-play inference — keeps GPU context isolated from self-play
    if device == 'cpu':
        cpu_model = model
    else:
        cpu_model = ShogiNet(num_res_blocks=10, channels=128)
        cpu_model.eval()

    iteration = 0
    try:
        while MAX_ITERATIONS == 0 or iteration < MAX_ITERATIONS:
            iteration += 1
            trainer.iteration = iteration
            print(f"\n===== Iteration {iteration} =====  {_gpu_info()}", flush=True)
            print(f"  {_thread_info()}", flush=True)
            model.log_bn_stats()

            # Sync CPU model weights from GPU model before self-play
            if device != 'cpu':
                cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
                cpu_model.eval()

            # 1. Self-play (CPU inference — isolates GPU context from self-play crashes)
            print(f"Generating {GAMES_PER_ITER} self-play games...")
            game_data = run_self_play(cpu_model, num_games=GAMES_PER_ITER,
                                      num_simulations=NUM_SIMULATIONS, device='cpu',
                                      use_material_eval=USE_MATERIAL_EVAL)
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
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                torch.cuda.empty_cache()
            else:
                print(f"Buffer too small for training ({len(buffer)}/{MIN_BUFFER_SIZE})")

            # 3. Save (every iteration to minimize loss on crash)
            trainer.save()
            if iteration % 5 == 0:
                buffer.save()

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving...")
        trainer.save(tag='interrupted')
        buffer.save()
        print("Saved. Goodbye!")
    except Exception:
        error_msg = traceback.format_exc()
        print(f"\n[ERROR] Crash at iteration {iteration}:\n{error_msg}", flush=True)
        log_path = Path(__file__).parent / 'train_error.log'
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"Iteration: {iteration}\n{error_msg}")
        print(f"Error saved to: {log_path}", flush=True)
        try:
            trainer.save(tag='error')
            buffer.save()
        except Exception:
            pass
        raise


if __name__ == '__main__':
    main()
