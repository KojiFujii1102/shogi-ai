# shogi-ai

AlphaZero 方式の将棋AI実装です。人間の棋譜データを使わず、自己対局だけで学習します。

Claude Code の `feature-dev` プラグインで生成しました。

## アーキテクチャ

```
shogi_ai/
├── shogi/        # 将棋エンジン（盤面・駒・合法手生成）
├── network/      # ShogiNet（ResNet 10ブロック・128ch）
├── mcts/         # モンテカルロ木探索（MCTS / PUCT）
├── training/     # 自己対局・リプレイバッファ・学習ループ
├── gui/          # 人間 vs AI 対局 GUI（pygame）
├── main.py       # 対局起動
└── train.py      # 学習起動
```

## セットアップ

```bash
pip install torch pygame numpy
```

## 使い方

### 学習（自己対局を繰り返す）

```bash
python -m shogi_ai.train
```

学習済みモデルが `models/latest.pt` に保存されます。`Ctrl+C` で中断しても再開できます。

### 対局（人間 vs AI）

```bash
python -m shogi_ai.main
```

人間が先手（下側）で指します。AI は MCTS 200 シミュレーションで応答します。

## 実装されている将棋ルール

- 二歩（同列に歩を2枚打てない）
- 打ち歩詰め（歩を打って即詰みにする手は禁止）
- 強制成り（香・桂・歩が最奥段に入ったら必ず成る）
- 千日手（512手超えで引き分け）

## コードレビュー

`review_2026-04-22.md` に AI Engineer エージェントによるレビュー報告書があります。主な課題：

- **B-1** MCTS の合法手生成が多重呼び出しされている（速度ボトルネック）
- **B-2** GUI の AI 思考中に画面がフリーズする
- **B-3** 訓練再開時に optimizer state がリセットされる
- **B-4** 千日手（repetition）を状態表現に含められていない

## ライセンス

MIT
