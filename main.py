"""Human vs AI: entry point."""
import sys
import os
import torch
from pathlib import Path

# Add parent to path so package imports work
sys.path.insert(0, str(Path(__file__).parent.parent))

from shogi_ai.network.model import ShogiNet
from shogi_ai.mcts.search import MCTS
from shogi_ai.gui.game_ui import ShogiGUI
from shogi_ai.shogi.pieces import BLACK, WHITE

MODELS_DIR = Path(__file__).parent / 'models'
NUM_SIMULATIONS = 200  # Lower = faster AI response; raise for stronger play


def load_model(device: str) -> ShogiNet:
    model = ShogiNet(num_res_blocks=10, channels=128).to(device)
    latest = MODELS_DIR / 'latest.pt'
    if latest.exists():
        data = torch.load(latest, map_location=device)
        if isinstance(data, dict) and 'model_state' in data:
            model.load_state_dict(data['model_state'])
        else:
            model.load_state_dict(data)
        print(f"Loaded model from {latest}")
    else:
        print("No trained model found. AI will play randomly (untrained network).")
        print("Run  python -m shogi_ai.train  to start self-play training.")
    model.eval()
    return model


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model = load_model(device)
    mcts = MCTS(model, num_simulations=NUM_SIMULATIONS, device=device)

    def ai_callback(board):
        print("AI thinking...")
        move = mcts.select_move(board, temperature=0)
        print(f"AI plays: {move}")
        return move

    # Human plays Black (first player) by default
    gui = ShogiGUI(human_color=BLACK)
    gui.run(ai_callback)


if __name__ == '__main__':
    main()
