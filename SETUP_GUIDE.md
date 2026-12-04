# GENRAY ECE & Reflectometry デスクトップ解析ツール マニュアル (`SETUP_GUIDE.md` — v2)

トカマク型核融合炉（DEMO / ITER 等）の **GENRAY ECE・反射計シミュレーション** 向けネイティブ・デスクトップGUI＆CLIツールです。
Webサーバやブラウザは不要で、Python標準ライブラリ（`tkinter`）＋ `numpy`, `scipy`, `matplotlib` だけで動作します。

---

## 1. クイック導入・アップデート手順（Git 推奨）

### 初回セットアップ（Ubuntu / macOS）
```bash
git clone https://github.com/Reo-Nagai/genray-ece-viewer.git ece_tool
cd ece_tool
pip install -r requirements.txt
python3 ece_gui.py
```
> Ubuntu で `ModuleNotFoundError: No module named 'tkinter'` が出た場合：
> `sudo apt update && sudo apt install -y python3-tk`

### 既存環境のアップデート（`git pull` 1行のみ）
```bash
cd ece_tool
git pull
```
- GUIで設定した各種パス（探索フォルダ、`xgenray`、`genray.dat`、出力先、並列数、タイムアウト、`eqdsk` / 壁CSV）は `.gitignore` 対象の `ece_settings.json` にローカル保存されるため、**`git pull` しても設定は消えません**。

### メール添付（`.zip` / `_py.txt`）でのバックアップ導入
- `.zip`：`unzip ece_tool.zip -d <作業フォルダ>`
- `_py.txt`：`*_py.txt` を `*.py` にリネームして `ece_tool/` 内に配置

---

## 2. v2 の 7タブ構成と主な機能

1. **Tab 1 (`1. R-f Map`)**
   - 凡例一体型のスクロール可能チェックボックス（縦横スクロール対応）＋非対称FWHMエラーバー＋多峰性（高調波重なり）検出。
   - **厳密な冷たいプラズマ理論値 $n f_{ce}(B_{\text{LOS}})$**（`wdye_nc` から視線上の実磁場を再構成）と、**有限温度相対論理論帯 $n f_{ce}/\gamma(T_e)$**（$\langle\gamma\rangle = 1 + 1.5 T_e/mc^2$ 〜 $\gamma_{\text{peak},n} = 1 + (n+0.5) T_e/mc^2$）を同時に重ね描きし、冷/熱理論値のズレを可視化。
2. **Tab 2 (`2. Emission Profile`)**
   - 縦横スクロール＆ホイール対応の周波数リスト（120ch以上でも快適操作）、`All OK` / `Pick 5` / `Pick 10` / `None` ボタン付き。
3. **Tab 3 (`3. Ray Geometry (R-Z / X-Y)`)**
   - **表示切替**：ポロイダル断面（`Poloidal (R-Z)`）、トーラス上面図（`Toroidal Top-Down (X-Y)`）、同時表示（`Both (R-Z & X-Y)`）。
   - **比較モード**：単一ケース多周波数（`Single Case / Multi-Freq`）に加え、**複数ケース同一周波数重ね描き（`Multi-Case / Same Freq`）** に対応（例：$\alpha = 0, 10, 20^\circ$ を同周波数で比較）。
   - **真空容器壁 4ソース自動読み込み**：CSV指定 → `genray.nc` (`r_wall/z_wall`) → `genray.dat` (`&tokamak` の `r_wall/z_wall`) → `eqdsk` (`rlim/zlim`) の順で自動読込。LCFS・壁の個別ON/OFF可能。
   - **アンテナ／反射計 LOS 設計バー**：`Enable LOS Designer` をONにすると、ポロイダル断面クリックで `(rst, zst)` 設定（壁スナップ対応）、`Shift+クリック` で `betast` 照準、Spinbox微調整、`Apply to Tab 7 (Run)` で即実行設定へ反映。
4. **Tab 4 (`4. Te(rho) & Profiles`)**
   - **`Te(rho) Accuracy & Error`**：設定 $T_e(\rho)$（黒実線）と推定 $T_{\text{rad}}(\rho)$ を比較。`Signed rho [-1..+1]`（HFS < 0 < LFS）と `|rho| [0..1]` を1クリック切替、相対誤差 `[%]` / 絶対誤差 `[keV]` プロット、RMSE / MAE 集計テーブル、`rho_cold(f)` 比較オプション付き。
   - **`Input Plasma Profiles`**：$T_e(\rho), n_e(\rho), T_e(R), n_e(R), p_e(R), Z_{\text{eff}}(R)$ および特性周波数（$f_{pe}, f_R, f_L, f_{UH}, n f_{ce}$）を 2×2 一覧表示。
5. **Tab 5 (`5. Cutoff & Spectra`)**
   - **`Cutoff & Refractive Index`**：アクセシビリティ／カットオフマップ（$f_{pe}, f_R, f_L, f_{UH}$ ＋遮断帯シェード＋OK/NG点）、解析的 Stix $N_\perp^2(R)$ & GENRAY `wnray_nc`、および $N_\parallel(R)$ を表示。
   - GENRAY 本体の既知バグ（`netcdfr3d.f:5631` での `cnr = wcnz_em(i)` タイポによる `wcnper_em_nc` / `wcnpar_em_nc` 破損）を自動検知し警告バナーを表示。
   - **`Spectra (T_rad / tau / FWHM)`**：$T_{\text{rad}}$ vs $T_e(\text{peak})$・光学的厚さ $\tau$・FWHM の周波数スペクトル。
6. **Tab 6 (`6. Status & Data`)**
   - 各周波数の `iray_status_nc`・合否理由・$R_{\text{peak}}$・符号付き $\rho$・FWHM・$T_{\text{rad}}$・$T_e$・$\tau$ の一覧表示＆CSV出力。
7. **Tab 7 (`7. Run GENRAY`)**
   - `id`（1〜15）および `iabsorp`（1〜12）の全組み合わせを自由選択可能（`Rec. pair` 補助ボタン付き）。
   - **フォルダ名自動生成（`Auto-name`）**：条件変更に応じて `O_id2_iab7_f100-300_df5` のように自動命名（手入力で編集すると自動でロック解除）。既存フォルダへの上書き防止確認ダイアログ付き。
   - **インターリーブ並列実行（`Workers (Interleaved)`）**：低周波〜高周波を全ワーカーに均等配分して負荷偏りを解消し、昇順ソート結合＆アトミック書き込み。異常終了・0バイト`.nc`破損からの完全クラッシュ保護対応。

---

## 3. `iray_status_nc` とフィルタ判定の見方

デフォルトでは **`iray_status_nc ∈ {2, 3, 4}`** を正常ステータスとして許容しています：
- `2`: 正常（プラズマ内で十分吸収完了）
- `3`: 正常（境界到達・反射回数上限）
- `4`: 正常（リミタ壁到達）
- `-1`: 初期条件エラー（発射位置でのカットオフ等）。GENRAY が `wfreq_nc=0` のまま残す点も、本ツールではスイープグリッドから自動で元の周波数を復元してカットオフマップ・表に正確に表示します。
- ステータスが `3` でも発光強度が完全ゼロ (`ymax == 0`) の周波数は `NG (no emission)` と明示して $R$-$f$ プロットから除外します。
