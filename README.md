# optflow

**日本語** | [English](#english)

土の模型実験の画像や動画から、画素ごとの変位とひずみを求めるアプリです。

## 起動する
インストーラーはありません。zip を展開して実行します。

- **Windows(64 ビット):** `optflow-app.exe` を起動します。警告が出たら「詳細情報」→「実行」を選びます(署名していないためです)。
- **Mac(Apple Silicon):** ターミナルで次を実行します(署名していないため、実行の許可が必要です)。
  ```
  cd ~/Downloads/optflow-macos
  xattr -dr com.apple.quarantine .
  ./optflow-app
  ```
- **動画を使うとき:** `ffmpeg` と `ffprobe` が必要です。アプリと同じフォルダーに置くか、`PATH` を通してください。

## 基本の流れ
1. **開く:** 画像、画像フォルダー、動画のどれかを画面にドラッグ&ドロップします。「ファイル」メニューからも開けます。連番画像は番号の順に並びます。
2. **範囲を決める:** 画像の上で、追跡する範囲(ROI)を囲みます。
3. **フレームを選ぶ:** タイムラインの 2 つの取っ手で、最初と最後のフレームを決めます。その間のどのフレームを計算するかは、画像の動きに合わせて自動で決まります。動きが大きい所は細かく、小さい所は粗くなり、最後のフレームは必ず計算します。
4. **設定を選ぶ:** 右の「設定」で「推奨」「標準」「高速(試行用)」のどれかを選びます。
5. **解析する:** 右の欄の下にある「解析開始」を押します。
6. **見る、書き出す:** 結果を画面で確かめ、「書き出し」から CSV、PNG、動画にします。

2 回目からは、設定が前回の解析のものから始まります。前に解析した入力を開くと、ROI と計算する範囲も前回と同じになります。大きさが同じ別の入力では、「前回の ROI」ボタンで同じ ROI を使えます。

画面の丸い「?」をクリックすると、その項目の説明が出ます。

## ROI の操作
| したいこと | 操作 |
|---|---|
| 矩形で囲む | 「矩形」(M キー)を選び、画像の上をドラッグ |
| 多角形で囲む | 「多角形」(L キー)を選び、頂点を順にクリック。最初の点のクリックか Enter で閉じる |
| 形を変える | 角か、辺の中央の点をドラッグ |
| 全体を動かす | 内側をドラッグ |
| 頂点を足す | 辺をダブルクリック |
| 頂点を消す | 頂点を選んで Backspace、または右クリック |
| 1 手戻す | ⌘Z(Windows は Ctrl+Z) |
| 拡大鏡の入 / 切 | Z キー |

## 設定の選び方
| 設定 | 使うとき |
|---|---|
| 推奨 | 通常の解析 |
| 標準 | 亀裂を測るとき、「推奨」と比べたいとき |
| 高速(試行用) | 条件や ROI を試すとき。誤差が大きいので、**報告する値には使わないでください** |

- **計算装置(Mac だけ):** GPU を選ぶと速くなります。結果は CPU と完全には一致しません。
- **信頼度フィルター:** ON では、信頼度の低い画素を除きます。OFF では、ROI の中の全画素を出力します。
- **亀裂モデル(試験的):** 亀裂の開口(COD)と滑り(CSD)を求めます。「標準」と組み合わせてください。「高速」と GPU は使えません。

## 中止と再開
「中止」を押すと、処理中のフレームが終わってから止まり、途中経過を保存します。同じ入力を開くと「続きから再開」が出て、中断したときの ROI、範囲、設定のまま続けられます。解析中も自動で保存します。ディスクの空きが足りなくなりそうなときも、保存して止まります。亀裂モデルの解析は再開できません。

以前の結果は、「ファイル」メニューの「過去の結果を開く…」で `run_001` などのフォルダーを選ぶと、もう一度表示して書き出せます。

## 結果の見方
← → キーで前後の結果に、Home と End キーで最初と最後の結果に移ります。スペースキーか画像の下の再生ボタンで、結果を順に表示します。

画像の上にポインターを置くと、画像の右上に、その画素の位置、最初のフレームでの位置、gmax、ux、uy、信頼度が出ます。

| 表示 | 内容 |
|---|---|
| gmax | 最大せん断ひずみ(工学ひずみ、単位なし) |
| ux、uy | 最初のフレームからの変位(px)。ux は右、uy は下が正 |
| 有効 / 信頼度 | 追跡の確かさ(0〜1) |
| COD、CSD | 亀裂の開口と滑り(px)。亀裂モデルの解析だけ |

| 画像の拡大と移動 | 操作 |
|---|---|
| 拡大、縮小 | トラックパッドのピンチ、⌘(Windows は Ctrl)+ スクロール、+ と - キー |
| 動かす | ドラッグかスクロール。ROI を描いている間は、スペースキーを押しながらドラッグ |
| 全体に戻す | 0 キー |

タイムラインには、有効率(ROI の中で追跡できた画素の割合)と gmax の時間変化が出ます。**有効率が下がった区間では、残った画素だけの値になっていないか確かめてください。**

## 書き出すファイル
| ファイル | 内容 |
|---|---|
| `fields_grid10px.csv` | 10 px おきの点の値 |
| `timeseries.csv` | フレームごとの有効率、変位、gmax |
| `crack_lines.csv` | 亀裂の線に沿った COD と CSD(亀裂モデルだけ) |
| `first_last/` | 最後の結果の画像、CSV、要約。解析が終わると自動で作られる |
| MP4 | 表示中の量を全フレーム分まとめた動画 |

`fields_grid10px.csv` の列:

| 列 | 内容 |
|---|---|
| `frame_index` | 結果の番号 |
| `time_s` | 時刻(秒)。画像フォルダーではフレーム番号 |
| `x0_px`、`y0_px` | 最初のフレームでの位置(px) |
| `ux_px`、`uy_px` | 変位(px) |
| `x_px`、`y_px` | 動いた後の位置(px) |
| `gmax` | 最大せん断ひずみ |
| `vol_detF_minus_1` | 体積ひずみ(膨張が正) |
| `conf` | 信頼度(0〜1) |
| `n_fallback` | 補助の追跡でつないだ連続フレーム数(0 は通常の追跡) |
| `cod_px`、`csd_px` | 亀裂の開口と滑り(px。亀裂モデルだけ) |

「Finder で表示」(Windows は「エクスプローラーで表示」)で、結果のフォルダーと書き出したファイルを開けます。

## 主なキー
Windows では、⌘ の代わりに Ctrl を使います。

| キー | 操作 |
|---|---|
| ⌘O / ⌘⇧O | 動画 / 画像フォルダーを開く |
| ⌘⇧R | 過去の結果を開く |
| ⌘Enter / ⌘. | 解析開始 / 中止 |
| ⌘E / ⌘⇧E / ⌘S | CSV / 動画 / 表示中の画像(PNG)を書き出す |
| ⌘⇧F | 結果のフォルダーを開く |

## 更新
画面の右上の「新着情報」で版ごとの変更点を、「アプリの設定」で更新の状態を見られます。自動更新は「アプリの設定」で止められます。

## 困ったとき
- **動画が開けない:** `ffmpeg` と `ffprobe` があるか確かめてください。
- **Windows で画面が開かない:** OpenGL 2.0 以上が必要です。リモートデスクトップや仮想マシンでは開かないことがあります。Windows の画面は、実機ではまだ確認していません。
- **自動で更新できない:** アプリを、書き込めるフォルダーに置いてください。
- **COD と CSD が選べない:** 「亀裂モデル」を ON にして解析し直してください。

## コマンドで使う
同じフォルダーの `optflow`(Windows は `optflow.exe`)で、画面を使わずに解析できます。結果は `.npy` で保存します。
```
./optflow seq --frames 画像フォルダーか動画 --roi roi.json --out 出力先
```
`roi.json` は `{"polygon": [[x, y], ...]}`(元の画像の画素)です。ほかの指定は `./optflow --help` で見られます。

## ライセンス
PolyForm Noncommercial License 1.0.0(非商用に限る)。全文は [LICENSE](LICENSE)、使っているライブラリは [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) にあります。

---

## English
An app that measures the displacement and the strain of every pixel in pictures and videos of soil model tests. Its window is in Japanese.

**Start.** Unzip and run; there is no installer. Windows (64-bit): `optflow-app.exe`; at the warning choose "More info", then "Run anyway" (the build is unsigned). Mac (Apple Silicon), in a terminal: `cd ~/Downloads/optflow-macos && xattr -dr com.apple.quarantine . && ./optflow-app`. Videos need `ffmpeg` and `ffprobe` beside the app or on `PATH`.

**Use.**
1. Drop pictures, a folder of pictures or a video on the window.
2. Mark the region (ROI) on the picture: 矩形 (rectangle, key M) or 多角形 (polygon, key L; close it with Enter).
3. Set the first and the last frame with the two handles of the timeline. The app chooses the frames to compute between them by how much the picture moves: close together where it moves much, far apart where it moves little, and always the last one.
4. Choose a preset: 推奨 (recommended), 標準 (standard; for cracks) or 高速 (fast; for trials only, **not for values you report**).
5. Press 解析開始 (start). 中止 stops and saves the progress; 続きから再開 resumes it.
6. Look at the results and write them with 書き出し (export) as CSV, PNG or MP4.

A click on a round "?" explains its item (in Japanese).

**Results.** `gmax`: maximum shear strain (engineering). `ux`, `uy`: displacement from the first frame in pixels (right and down are positive). `vol`: volumetric strain (expansion is positive). `conf`: confidence, 0 to 1. `COD`, `CSD`: opening and sliding of a crack in pixels (crack model 亀裂モデル only, experimental; use it with 標準). The pointer on the picture reads the values of its pixel; pinch or ⌘/Ctrl + scroll enlarges the picture, 0 shows all of it. Watch the valid fraction (有効率) over time: where it drops, the values are those of the remaining pixels only.

**Command line.** `./optflow seq --frames FOLDER_OR_VIDEO --roi roi.json --out OUTPUT`; see `./optflow --help`.

**License.** PolyForm Noncommercial License 1.0.0, noncommercial use only; see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
