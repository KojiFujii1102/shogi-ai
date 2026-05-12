"""棋譜による事前学習スクリプト。

使い方:
  python shogi_ai/pretrain.py <棋譜ディレクトリ> [オプション]

例:
  python shogi_ai/pretrain.py data/kifu --max-games 50000 --epochs 20

流れ:
  1. CSA棋譜を読み込み → (state, policy, value) に変換
  2. ShogiNet を教師あり学習 (policy: 指し手の一致, value: 勝敗)
  3. 保存したモデルは train.py の自己対局でそのまま使える
"""

import sys
import argparse
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shogi_ai.network.model import ShogiNet
from shogi_ai.training.trainer import Trainer
from shogi_ai.training.replay_buffer import ReplayBuffer
from shogi_ai.training.csa_parser import load_csa_directory

MODELS_DIR = Path(__file__).parent / 'models'
DATA_DIR   = Path(__file__).parent / 'data'


def main():
    parser = argparse.ArgumentParser(
        description='CSA棋譜からShogiNetを事前学習する',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('kifu_dir',
                        help='.csa ファイルが入ったディレクトリ（サブディレクトリも再帰検索）')
    parser.add_argument('--max-games',  type=int,   default=0,
                        help='読み込むゲーム数上限 (0=全件)')
    parser.add_argument('--epochs',     type=int,   default=10,
                        help='エポック数')
    parser.add_argument('--batch-size', type=int,   default=512,
                        help='ミニバッチサイズ')
    parser.add_argument('--lr',         type=float, default=2e-4,
                        help='学習率 (自己対局より低めが安定)')
    parser.add_argument('--resume',     action='store_true',
                        help='既存の latest.pt から継続学習する')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}", flush=True)
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print(f"GPU: {gpu.name}  VRAM={gpu.total_memory // 1024 // 1024} MB", flush=True)

    # モデル
    model = ShogiNet(num_res_blocks=10, channels=128).to(device)
    model.eval()
    trainer = Trainer(model, device=device, lr=args.lr,
                      models_dir=str(MODELS_DIR))
    if args.resume:
        loaded = trainer.load_latest()
        if not loaded:
            print("チェックポイントが見つかりません。ゼロから開始します。", flush=True)

    # 棋譜読み込み
    print(f"\n棋譜ディレクトリ: {args.kifu_dir}", flush=True)
    all_data = load_csa_directory(
        args.kifu_dir,
        max_games=args.max_games,
        verbose=True,
    )
    if not all_data:
        print("データが読み込めませんでした。ディレクトリとCSAファイルを確認してください。")
        return

    # ReplayBuffer に投入
    buffer = ReplayBuffer(max_size=len(all_data) + 1, data_dir=str(DATA_DIR))
    buffer.add_game(all_data)
    print(f"バッファ: {len(buffer):,} 局面\n", flush=True)

    # 学習設定
    batches_per_epoch = max(1, len(buffer) // args.batch_size)
    print(f"学習: {args.epochs}エポック × "
          f"{batches_per_epoch}バッチ × "
          f"{args.batch_size}サンプル/バッチ", flush=True)

    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===", flush=True)
        trainer.iteration = epoch
        metrics = trainer.train_step(
            buffer,
            batch_size=args.batch_size,
            num_batches=batches_per_epoch,
        )
        if metrics:
            loss = metrics['loss']
            print(f"  Loss={loss:.4f}  "
                  f"Policy={metrics['policy_loss']:.4f}  "
                  f"Value={metrics['value_loss']:.4f}", flush=True)

            tag = f'kifu_ep{epoch:02d}'
            if loss < best_loss:
                best_loss = loss
                tag += '_best'
            trainer.save(tag=tag)

    print(f"\n事前学習完了！best_loss={best_loss:.4f}", flush=True)
    print("次のステップ: python shogi_ai/train.py で自己対局を続ける", flush=True)


if __name__ == '__main__':
    main()
