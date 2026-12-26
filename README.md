# Key Lock Checker

サムターンの向きから施錠方向・解錠方向を判定します。

```bash
uv run python check_lock.py --file original.jpg
uv run python -m unittest -v
```

判定処理は CLI と Lambda で `check_lock.py` を共有しています。Lambda 専用のコード、テスト、デプロイ設定は [lambda/](lambda/README.md) にあります。Docker のビルド対象はルートの `.dockerignore` で制限しています。
