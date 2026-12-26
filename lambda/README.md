# SORACOM Flux からの Lambda 呼び出し

Python 3.13 と OpenCV headless を含む x86_64 コンテナを AWS SAM でビルドします。Docker、SAM CLI、デプロイ先の AWS 認証情報を用意します。

```bash
cd lambda
sam build
sam deploy
```

通常の `sam deploy` では SAM が ECR リポジトリを自動解決します。名前付きプロファイルを使う場合は、作業するシェルで `export AWS_PROFILE="プロファイル名"` を実行するか、デプロイのたびに `sam deploy --profile プロファイル名` を実行してください。`--guided` で設定を保存すると、プロファイル名やアカウント ID を含む ECR URI が samconfig.toml に書き戻される場合があります。

## Flux Webhook の AWS Signature V4 設定

デプロイ時の SoracomCoverage は日本カバレッジなら Japan（既定）、グローバルなら Global を選びます。IAM 作成を許可してください（CAPABILITY_IAM）。コンテナには自宅の基準画像が含まれるため非公開で管理してください。

1. CloudFormation の出力で FluxRoleArn、FluxExternalId、FluxInvokeUrl を確認します。
2. SORACOM の認証情報ストアに AWS IAM ロール認証情報を登録します。ロール ARN に FluxRoleArn、外部 ID に FluxExternalId を入力します。
3. Flux の Webhook アクションで POST、URL に FluxInvokeUrl、認証に AWS Signature V4 を設定します。登録した認証情報を選び、サービス名は lambda、リージョンはデプロイ先（例 ap-northeast-1）を指定します。
4. HTTP ボディに application/json を選び、入力イベントが下記形式なら `${payload}` を渡します。既定の同期呼び出しで判定結果を受け取れます。

外部 ID はスタック ID 末尾の UUID です。スタックを再作成した場合は出力を再確認してください。ロールの権限はこの関数の呼び出しに限定しています。Flux 側の設定は手動です。

参考 [SORACOM の IAM ロール設定](https://users.soracom.io/ja-jp/guides/other-services/aws/iam/) / [Flux の SigV4 設定例](https://users.soracom.io/ja-jp/docs/flux/aws-iot/) / [Lambda Invoke API](https://docs.aws.amazon.com/lambda/latest/api/API_Invoke.html)

## 入力

以下の JSON を直接渡します。imageUrl は有効な署名付き URL に置き換えてください。許可するホストは j.flux-objects.soracom.io のみです。deviceId と harvestFilesPath は省略可能です。パスからの画像取得は行いません。

```json
{
  "deviceId": "7CDDE90386CB",
  "imageUrl": "https://j.flux-objects.soracom.io/example?Signature=REPLACE",
  "harvestFilesPath": "/flux-key-lock-check/ATOM Cam 2.jpg"
}
```

## 出力

```json
{
  "output": {
    "status": "unlocked",
    "orientation": "vertical",
    "reason": "サムターンの縦方向の類似度が0.851でした"
  },
  "usage": {"model": "OpenCV"}
}
```

後続の処理では `output.status` で分岐します。locked（横）、unlocked（縦）、unknown（判定不能）のいずれかです。輪郭で判定した場合は `output.reason` に判定方法と方向を記載します。入力不備や通信失敗時は status と orientation がともに unknown になり、reason に原因が入ります。deviceId と harvestFilesPath は返しません。撮影時点のつまみの向きだけを判定します。

## テスト

プロジェクトルートで実行します。

```bash
uv run python -m unittest -v
```

通信をモックし、実画像のテストにはローカルの original.jpg を使用します。ファイルがない場合は該当テストをスキップします。署名付き URL を含むイベントはリポジトリに保存しないでください。

## Flux の 10 秒タイムアウト対策

デプロイ後、既存の Webhook も最新の FluxInvokeUrl に更新します。末尾の `?Qualifier=live` を含めて指定してください。従来の URL は互換性のため呼び出せますが、事前確保した環境は使われません。

### 手動で切り分ける場合

通常のデプロイ後、Lambda コンソールの live エイリアスにテストイベント `{"warmup": true}` を送信し、完了直後に Flux を再実行します。外部通信せずに基準画像で初回処理を実行します。出力は unknown です。同じ実行環境の再利用は保証されません。通常の呼び出し料金が適用されます。

### 継続的に実行環境を確保する場合

Provisioned Concurrency は既定で無効です。有効化すると 2,048 MB の環境を 1 つ確保し、リクエストがない間も追加料金が発生します。lambda ディレクトリで以下を実行します。グローバルカバレッジの場合は Japan を Global に変更してください。

```bash
sam build
sam deploy --parameter-overrides EnableProvisionedConcurrency=true SoracomCoverage=Japan
```

無効化するには同じコマンドで true を false に変更して再デプロイします。以後もデプロイ時は希望するパラメーター値を指定してください。事前確保した環境では初期化時に warmup_ms が記録されます。CloudWatch の START 行でバージョン番号を確認します。並行リクエストや通信遅延によるタイムアウトは起こり得ます。

## 解錠時だけ Flux から Slack に通知する

1. Lambda を呼び出す Webhook アクションの OUTPUT で、レスポンス全体を判定結果用のチャネルに送ります。JSON の構造は変更しません。
2. その出力先チャネルに「Slack 通知」アクションを追加します。CONDITION の「アクションの実行条件」に次の式を入力します。

```text
payload.output.status == "unlocked"
```

3. CONFIG の URL に通知先 Slack チャンネルの Incoming Webhook URL を設定し、Simple モードで次のメッセージを指定します。URL はリポジトリに保存しないでください。

```text
🔓 撮影時の玄関の鍵は解錠方向です。
判定理由：${payload.output.reason}
```

解錠と判定するたびに通知します。locked、unknown、Webhook のタイムアウト時には解錠通知は届きません。通知がない場合も施錠済みとは限りません。

[Flux の Slack 通知設定](https://users.soracom.io/ja-jp/docs/flux/action-slack/)
