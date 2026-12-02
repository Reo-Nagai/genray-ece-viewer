# GENRAY ECE デスクトップ解析ツール 導入＆アップデートマニュアル (`SETUP_GUIDE.md`)

トカマク型核融合炉（DEMO / ITER 等）の **GENRAY ECE 計測シミュレーション** 向けネイティブ・デスクトップGUI＆CLIツールです。
Webサーバやブラウザは不要で、Python標準ライブラリ（`tkinter`）＋ `numpy`, `scipy`, `matplotlib` だけで動作します。

---

## 1. すでに社用PCで導入済みの場合の「換装（アップデート）」手順（30秒）

既存の `ece_tool/` フォルダ内の **3ファイルだけ上書き** すれば完了です！
（計算済みの出力データフォルダや元の `genray.dat` には一切触れません）

```bash
# 例: ~/ece_work/ece_tool に導入済みの場合
cp ece_core.py ece_gui.py ece_cli.py ~/ece_work/ece_tool/
```
- **新機能 `ece_settings.json`**：今回から、GUIで設定したパス（探索フォルダ、`./xgenray`、`genray.dat`、出力先、並列数、タイムアウト、`eqdsk` パス）が自動で `ece_settings.json` に保存されます。**次回の換装からはパス再設定すら不要**です！

---

## 2. 新規セットアップ手順（社用PC Ubuntu）

### パターンA：`.zip` が届いた場合
```bash
mkdir -p ~/ece_work
unzip ~/Downloads/ece_tool.zip -d ~/ece_work/
cd ~/ece_work/ece_tool
pip install -r requirements.txt
python3 ece_gui.py
```

### パターンB：`.zip` がメールで弾かれ、`_py.txt` 保険版を使う場合
```bash
mkdir -p ~/ece_work/ece_tool
mv ~/Downloads/ece_gui_py.txt      ~/ece_work/ece_tool/ece_gui.py
mv ~/Downloads/ece_core_py.txt     ~/ece_work/ece_tool/ece_core.py
mv ~/Downloads/ece_cli_py.txt      ~/ece_work/ece_tool/ece_cli.py
mv ~/Downloads/SETUP_GUIDE_md.txt  ~/ece_work/ece_tool/SETUP_GUIDE.md
mv ~/Downloads/requirements.txt    ~/ece_work/ece_tool/requirements.txt
cd ~/ece_work/ece_tool
pip install -r requirements.txt
python3 ece_gui.py
```
> もし `ModuleNotFoundError: No module named 'tkinter'` と出たら：
> `sudo apt update && sudo apt install -y python3-tk`

---

## 3. 主な機能とアップデート内容

1. **Tab 1 (`1. R-f Map`)**：凡例と一体化したチェックボックスでデータ系列ごとにON/OFF切替、非対称FWHMエラーバー、多峰性（高調波重なり）警告。
2. **Tab 2 (`2. Emission Profile`)**：デフォルトで OK の全周波数を重ね描き。右リストから周波数ごとに個別ON/OFF可能（`OK` / `NG (no emission)` / `NG (st=...)` と理由を明示）。
3. **Tab 3 (`3. Ray Trajectory (R-Z)`)**：
   - 正しい `(Z, R)` 向きでD型磁気面コンターを描画（転置バグ修正済）。
   - `eqdsk` ファイルが同じフォルダにあれば **最外殻磁気面 LCFS（緑太線）と真空容器／リミタ壁（黒太線）を自動描画**（別場所にある場合は上部 **`Load eqdsk...`** ボタンで指定可能）。
   - 左：全体図（赤いズーム枠つき）＋ 右：ビーム周辺自動ズーム（太線＝FWHM発光区間）＋ `Pick 5` 間引きボタン。
4. **Tab 4 (`4. Spectra`)**：$T_{\text{rad}}$ vs $T_e$・光学的厚さ $\tau$・空間分解能 FWHM の周波数スペクトル。
5. **Tab 5 (`5. Status & Data`)**：`iray_status_nc` の内訳と **明確な合否理由**（`OK` / `NG (no emission)` / `NG (tau<...)` / `NG (st=...)`）＋ CSV出力。
6. **Tab 6 (`6. Run GENRAY`)**：
   - **並列実行 (`Parallel Workers`: 1 / 2 / 4 / 6 / 8)**：周波数帯を分割して並列 `./xgenray` 実行 → 1本の標準 `genray.nc` へ自動結合（4コアで約3.5〜4倍高速化！）。
   - **リアルタイムログ＆プログレスバー＋ETA＋Abortボタン**。
   - **自由なタイムアウト設定 (`0`=無制限)＋進捗ベース自動延長 (Auto-extend)＋無応答 (Stall) 検知**。
   - ベース `genray.dat` から現在の `rst/zst/alfast/betast/istart/raypatt` を自動読み込み＆編集時に自動で Override チェックON。
   - `i_emission_spectrum = 0` を自動適用して不要な高負荷計算を回避。

---

## 4. `iray_status_nc` とフィルタ判定の見方

デフォルトでは **`iray_status_nc ∈ {2, 3, 4}`** を正常ステータスとして許容しています：
- `2`: 正常（プラズマ内で十分吸収完了）
- `3`: 正常（境界到達・反射回数上限）
- `4`: 正常（リミタ壁到達）
- **注意**：ステータスが `3` でも、カットオフ反射や共鳴層不在で**発光強度が完全ゼロ (`ymax == 0`)** の周波数は `NG (no emission)` と明示して $R$-$f$ プロットから除外します（発光がある `status=3` はそのまま `OK` で採用されます）。
