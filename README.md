# LDA 中文主題模型分析工具

本工具為以下學術論文所提出研究方法的 GUI 實作：

> Shaw, F. F.-T., **Yu, Y.-T.**, Yang, L.-X., Wong, S.-H., & Hsu, W.-Y. (2025). 潛在狄利克雷分布技術於文本主題分析之應用：以三位自殺死亡個案的協談內容為例。*中華心理學刊，67*(4)，335–360。https://doi.org/10.6129/CJP.202512_67(4).0003

論文以三位自殺死亡個案的協談逐字稿為語料，將 LDA 應用於繁體中文質性文本的主題分析，並結合四項指標（Arun 2010、Cao 2009、Deveaud 2014、Griffiths & Steyvers 2004）選擇最佳主題數，再透過「段落主題命名程序」保留原始語境以提升詮釋深度。本工具將該完整流程包裝為四步驟 GUI，使研究者無需撰寫程式碼即可重現論文方法。

---

基於潛在狄利克雷分布（Latent Dirichlet Allocation）的繁體中文文本主題分析 GUI 工具，整合 [CKIP 中文斷詞](https://github.com/ckiplab/ckip-transformers)與 [tomotopy](https://github.com/bab2min/tomotopy) 進行 LDA 模型適配，提供四步驟完整分析流程。

## 功能概覽

| 步驟 | 功能 | 說明 |
|------|------|------|
| 步驟 1 | 下載斷詞模型 | 自動從 HuggingFace 下載 CKIP BERT 模型 |
| 步驟 2 | 執行中文斷詞 | 對 `.xlsx` 的 `content` 欄進行繁體中文斷詞 |
| 步驟 3 | 選擇最佳 K | 計算四項 LDA 指標，繪製折線圖輔助選定主題數 |
| 步驟 4 | LDA 適配 | 以選定的 K 值適配模型，輸出三份結果檔案 |

---

## 快速開始（預編譯版本，免安裝 Python）

已透過 [PyInstaller](https://pyinstaller.org/) 編譯為獨立執行檔，無需安裝 Python 或任何依賴套件，下載即可使用：

| 平台 | 檔案 | 說明 |
|------|------|------|
| macOS (Apple Silicon) | `LDA工具_MacOSarm64.app.zip` | 解壓縮後雙擊 `.app` 執行 |
| Windows 10/11 (64-bit) | `LDA工具_Windows.exe` | 雙擊 `.exe` 執行 |

> **從 [Releases](../../releases/latest) 頁面下載最新版本。**

### macOS 注意事項

本工具未向 Apple 申請開發者簽章，首次開啟時 macOS Gatekeeper 會顯示安全警告，請擇一處理：

**方法一：終端機移除隔離標記（最推薦）**

```bash
xattr -dr com.apple.quarantine /path/to/LDA分析工具.app
```

**方法二：右鍵開啟**

1. **右鍵**（或 Control + 點擊）`.app`
2. 選「**開啟**」
3. 彈出警告後「**開啟**」
4. 雙擊讓它失敗一次
5. 前往「**系統設定 → 隱私權與安全性**」
6. 找到「已封鎖...」的提示，點選「**仍要打開**」

---

## 從原始碼執行

### 環境需求

- Python 3.12+
- 建議使用 [uv](https://github.com/astral-sh/uv) 管理虛擬環境

### 安裝依賴

```bash
uv sync
```

或使用 pip：

```bash
pip install -e .
```

### 啟動應用程式

```bash
uv run main.py
python main.py
```

### 自行打包執行檔

先安裝依賴：

```bash
uv sync
```

再依平台執行（輸出與暫存檔依平台分開存放）：

```bash
# macOS → dist/macos/LDA分析工具.app
uv run python -m PyInstaller LDA_App.spec --distpath dist/macos --workpath build/macos

# Windows → dist/windows/LDA分析工具.exe
uv run python -m PyInstaller LDA_App.spec --distpath dist/windows --workpath build/windows
```

- PyInstaller 無法跨平台編譯，需分別在 macOS 與 Windows 上各自打包
- 版本號自動讀取 `pyproject.toml` 的 `version`，發布新版時只需修改該處
- 打包時會自動將 `LICENSE` 與所有套件的授權檔收入執行檔（`third_party_licenses/` 資料夾）

---

## 資料格式要求

輸入資料為 **Excel 檔案（`.xlsx`）**，需符合以下規格：

| 欄位 | 必要 | 說明 |
|------|------|------|
| `id` | 建議 | 段落或句子的識別編號 |
| `content` | **必要** | 中文文本內容（斷詞對象） |
| 其他欄位 | 可選 | 分析時不影響結果 |

**資料單位**：每一列（row）代表一段落或一句話。

**範例：**

| id | content |
|----|---------|
| 1 | 我覺得最近情緒很不穩定，常常… |
| 2 | 那你平常有沒有想到什麼方法來… |
| 3 | 我有試過跟家人說，但他們不太… |

---

## 操作步驟

### 步驟 1：下載 CKIP 中文斷詞模型

CKIP（中研院中文斷詞系統）使用 BERT 深度學習模型進行繁體中文斷詞，**模型只需下載一次**。

1. 按「瀏覽」選取一個資料夾作為模型存放位置（建議固定路徑，如 `~/models`）
2. 按「開始下載」，程式會自動下載：
   - `ckiplab/bert-base-chinese-ws`（斷詞模型）
   - `ckiplab/bert-base-chinese-pos`（詞性標記模型）
3. 等待下方文字框顯示「=== 全部下載完成 ===」

> 首次下載約需 1–2 GB，請確保網路連線穩定且可連接 HuggingFace。

---

### 步驟 2：執行中文斷詞

1. 確認模型資料夾路徑（與步驟 1 相同）
2. 按「載入模型」，等待狀態顯示綠色**「已載入」**（首次約需 30 秒至 2 分鐘）
3. 選擇**輸入資料夾**（含 `.xlsx` 檔案），此資料夾可以包含不只一個xlsx，每一xlsx都會被視為一篇文章
4. 選擇**輸出資料夾**（不可與輸入資料夾相同）
5. 按「執行斷詞」，等待 Log 顯示完成訊息

#### 輸出欄位說明

| 欄位 | 說明 |
|------|------|
| `sent_seq` | 第幾筆文字（`content` 空白的列會略過） |
| `word` | CKIP 斷詞後的單一詞彙 |
| `pos` | 詞性標註（CKIP POS Tags） |
| `sentsword_seq` | 該詞在該筆文字中的位置序號（從 1 起） |

**輸出範例**（輸入兩列：「我真的不想活了。」「沒有人在乎我。」）：

| sent_seq | word | pos | sentsword_seq |
|----------|------|-----|---------------|
| 1 | 我 | Nh | 1 |
| 1 | 真的 | D | 2 |
| 1 | 不 | D | 3 |
| 1 | 想 | VE | 4 |
| 1 | 活 | VH | 5 |
| 1 | 了 | T | 6 |
| 1 | 。 | PERIODCATEGORY | 7 |
| 2 | 沒有 | VJ | 1 |
| 2 | 人 | Na | 2 |
| 2 | 在乎 | VK | 3 |
| 2 | 我 | Nh | 4 |
| 2 | 。 | PERIODCATEGORY | 5 |

> 只讀取 `content` 欄；`id` 等其他欄位不會帶到輸出。標點符號也會被切出（詞性結尾為 `CATEGORY`），步驟 3、4 會自動排除。

---

### 步驟 3：計算指標，選擇最佳主題數 K

#### 參數設定

| 參數 | 預設值 | 說明 |
|------|--------|------|
| SEED | 777 | 隨機種子，確保結果可重現 |
| Burn In | 500 | MCMC 暖機次數，讓模型穩定 |
| Iteration | 1000 | 抽樣迭代次數，越大越穩定但越慢 |
| Thin Interval | 100 | 間隔多少次抽樣保留一次，降低自相關性 |
| TopicK (F/T/B) | 2 / 10 / 2 | 搜尋最佳 K 的範圍（最小值 / 最大值 / 間隔） |
| 排除單字詞（詞長=1） | 否 | 預設保留單字詞。勾選可排除詞長為 1 的詞彙（**原始論文未排除單字詞**） |

#### 自動排除的詞彙

步驟 3、4 進行 LDA 分析前，會依步驟 2 標註的詞性（`pos` 欄）**固定排除**以下詞彙，不受「排除單字詞」選項影響：

| 類型 | 詞性標記 | 例子 |
|------|----------|------|
| 標點符號 | 結尾為 `CATEGORY` 者 | `PERIODCATEGORY`（。）、`COMMACATEGORY`（，）、`QUESTIONCATEGORY`（？）等 |
| 結構助詞 | `DE` | 的、之、得、地 |
| 「是」 | `SHI` | 是 |
| 「有」 | `V_2` | 有 |
| 語助詞 | `T` | 了、嗎、吧、呢 |
| 感嘆詞 | `I` | 啊、唉 |
| 外文 | `FW` | 英文等非中文詞彙 |
| 空白 | `WHITESPACE` | 空格 |

> 此排除只影響 LDA 計算；步驟 2 的斷詞結果仍保留所有詞彙，步驟 4 `TopicPart` 的 `raw_text` 也仍顯示原文標點，方便閱讀。

#### 評估指標

| 指標 | 方向 | 說明 |
|------|------|------|
| Griffiths 2004 | 越高越好 ↑ | 模型對語料庫的解釋能力（對數概似） |
| Cao 2009 | 越低越好 ↓ | 主題間相似程度；越低代表主題越獨立 |
| Arun 2010 | 越低越好 ↓ | 文章主題分配與詞彙分配的對稱 KL 散度 |
| Deveaud 2014 | 越高越好 ↑ | 主題間平均 Jensen-Shannon 散度；越高代表主題越多樣 |

執行完成後產生 `LDA_Metrics_rm1char.xlsx` 及指標折線圖（`.png`；未排除單字詞時檔名為 `keep1char`）。觀察四個指標的**公約數**（同時達到最佳值的 K）作為最佳主題數。

> 四項指標的計算方式對齊 R [`ldatuning`](https://github.com/nikita-moor/ldatuning) 套件的原始碼實作，LDA 超參數亦對齊 R `topicmodels`（Gibbs）的預設值（α = 50/K、δ = 0.1、訓練期間固定），因此結果可與 R 版工具直接比較（因 Gibbs 抽樣的隨機性，數值不會完全相同，但曲線形狀與建議的 K 值一致）。

---

### 步驟 4：LDA 適配與主題分配

1. 選擇「輸入資料夾」（步驟 2 的斷詞結果）
2. 選擇「輸出資料夾」
3. 填入步驟 3 建議的 K 值
4. 設定 LDA 參數（與步驟 3 同步）及「排除單字詞」選項
5. 按「LDA 模型適配」，等待完成

#### 參數設定

| 參數 | 預設值 | 說明 |
|------|--------|------|
| SEED / Burn In / Iteration / Thin | 與步驟 3 共享 | 步驟 3/4 使用相同 LDA 超參數 |
| LDA Topic Number (K) | — | 自步驟 3 指標圖選擇的最佳主題數 |
| 每段落詞數 | 50 | 將各文件切成固定詞數的段落進行推論 |
| 排除單字詞（詞長=1） | 否 | 與步驟 3 同步。勾選可排除詞長為 1 的詞彙（**原始論文未排除單字詞**） |

標點符號與功能詞的自動排除規則與步驟 3 相同（見上方「[自動排除的詞彙](#自動排除的詞彙)」）。

#### 輸出檔案說明

**`TopicPart_t{K}_w{N}_rm1char.xlsx`** — 段落主題分布

| 欄位 | 說明 |
|------|------|
| `document` | 段落編號：`檔名_起始列@起始詞-結束列@結束詞`（例：`session10.xlsx_5@13-10@7`） |
| `topic_1` … `topic_n` | 各主題的機率值（加總 ≈ 1） |
| `raw_text` | 對應的原始文字片段 |

檔案內另有 `TopicPart_Long`（長格式）與 `TopK_Results` 工作表：在 `TopK_Results` 的 B3 輸入主題編號、B4 輸入筆數，即可依機率列出該主題的代表段落。

**`WordTopic_t{K}_w{N}_rm1char.xlsx`** — 詞彙-主題分布

| 欄位 | 說明 |
|------|------|
| `topic` | 主題編號（從 1 起） |
| `word` | 代表性詞彙 |
| `log_probability` | 機率取自然對數（負值） |
| `probability` | 詞彙在該主題的機率值 |

檔案內另有 `TopK_Results` 工作表，可依主題列出機率最高的詞彙。

**`TopicDoc_t{K}_w{N}_rm1char.xlsx`** — 文章主題分配

每篇文章（每個輸入 `.xlsx`）一列，`topic_1` … `topic_n` 為該文章在各主題的機率；機率最高者即為該文章的主要主題。另有 `TopicDoc_Long`（長格式）工作表。

> 檔名中 `t{K}` 為主題數、`w{N}` 為每段落詞數，結尾 `rm1char`／`keep1char` 表示是否排除單字詞。例如 K=7、每段落 50 詞、排除單字詞時為 `TopicPart_t7_w50_rm1char.xlsx`。若輸出資料夾已有同名檔案，會在檔名後加上時間戳記，不會覆蓋舊檔。

---

## 完整操作流程

```
原始資料 (.xlsx)
    │
    ▼ 步驟 1
下載 CKIP BERT 模型（一次性，約 1~2 GB）
    │
    ▼ 步驟 2
執行中文斷詞 → 斷詞結果 (.xlsx)
    │
    ├──▶ 步驟 3：計算 4 種指標 → 折線圖 → 選定 K 值
    │
    └──▶ 步驟 4：輸入 K 值，適配 LDA 模型
              │
              ├── TopicPart_t{K}_w{N}_(rm1char/keep1char).xlsx（段落主題分布）
              ├── WordTopic_t{K}_w{N}_(rm1char/keep1char).xlsx（詞彙-主題分布）
              └── TopicDoc_t{K}_w{N}_(rm1char/keep1char).xlsx（文章主題分配）
```

---

## 常見問題

**Q：模型下載很慢或失敗怎麼辦？**
需要穩定的網路連線並能連接 HuggingFace。若速度緩慢可嘗試使用 VPN 或等待後重試。中途失敗可以重新按「開始下載」繼續。

**Q：模型下載卡住不動（無錯誤訊息、無進度）怎麼辦？**
自 v1.2.1 起已預設關閉 `hf_xet` 加速下載後端（該後端在不穩定網路或 Windows 環境下有已知 hang 住問題），並將 `snapshot_download` 平行下載數限制為 1，改善此問題。若仍卡住，請確認防火牆/代理未阻擋連線，並嘗試重新按「開始下載」。

**Q：步驟 2「執行斷詞」按鈕是灰色的？**
需確認三個條件都滿足：① 模型已成功載入（狀態顯示綠色「已載入」）② 已選擇輸入資料夾 ③ 已選擇輸出資料夾。

**Q：步驟 3 要選哪個 K 值？**
觀察指標折線圖，找尋「肘部」（Elbow）位置。Griffiths／Deveaud 取曲線上升趨緩點；Cao／Arun 取曲線下降趨緩點。也可結合研究目的主觀判斷。

**Q：執行時間很長正常嗎？**
是正常現象。步驟 2 斷詞依資料量約需數分鐘至數十分鐘；步驟 3/4 的 LDA 計算會依 K 值範圍和 Iteration 數目而不同，請耐心等待。

---

## 技術架構

| 元件 | 用途 |
|------|------|
| [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) | GUI 框架 |
| [CKIP Transformers](https://github.com/ckiplab/ckip-transformers) | 繁體中文斷詞與詞性標記 |
| [tomotopy](https://github.com/bab2min/tomotopy) | LDA 模型訓練與推論 |
| pandas / openpyxl | Excel 資料讀寫 |
| matplotlib / scipy | 指標計算與折線圖繪製 |
| mpmath | 高精度運算，避免 Griffiths 2004 指標於大型語料庫下溢位 |

---

## 版本記錄

### v1.2.2 — 2026-12-07（授權說明與打包設定）

程式功能與 v1.2.1 相同，本版主要釐清授權並調整打包流程。

- 新增「授權」章節：本專案因使用 CKIP（GPL-3.0）採 GPL-3.0-only 授權，其餘第三方套件授權皆相容
- 執行檔內自動附上 `LICENSE` 及各相依套件的授權檔（`third_party_licenses/`），取代手動維護的 `THIRD_PARTY_LICENSES.md`
- 新增「自行打包執行檔」說明；macOS 與 Windows 分別輸出至 `dist/macos`、`dist/windows`
- 版本號改由 `pyproject.toml` 統一讀取

### v1.2.1 — 2026-07-25（穩定性修正）

修正步驟 1 模型下載在不穩定網路或 Windows 環境下偶發卡住（hang）、無錯誤訊息也無進度的問題。

#### 問題原因

huggingface_hub 若偵測到 `hf_xet`（Rust 加速下載後端）已安裝，會自動改用該後端下載。`hf_xet` 在不穩定網路或 Windows 環境下有已知 hang 問題（[huggingface/xet-core#446](https://github.com/huggingface/xet-core/issues/446)）。

#### 修正內容

- 於 `workers/download_worker.py` 模組載入時設定環境變數 `HF_HUB_DISABLE_XET=1`，強制退回標準 HTTP 下載後端
- `snapshot_download` 加入 `max_workers=1`，限制平行連線數以提升下載穩定性

### v1.2.0 — 2026-07-15（對齊 R topicmodels / ldatuning）

本版本將 LDA 超參數與四項指標的計算方式全面對齊 R `topicmodels`（Gibbs）與 `ldatuning` 套件，使結果可與舊版 R 工具直接比較。

#### LDA 超參數對齊（步驟 3 與步驟 4）

- **α = 50/K、δ (η) = 0.1**：改用 R `topicmodels` Gibbs 的預設先驗（tomotopy 原預設為 α = 0.1、η = 0.01）
- **關閉超參數自動優化**：設定 `optim_interval = 0`，訓練期間 α、η 固定不變（tomotopy 預設每 10 輪自動重新估計，`topicmodels` 則全程固定）
- **Iteration 預設值 2000 → 1000**：與舊版 R 工具預設一致

#### Griffiths 2004 指標修正

tomotopy 的 `ll_per_word` 為完整聯合概似 log P(w, z | α, η)，其中 document-topic 先驗項 log P(z|α) 的量級隨 K 與 α 平移，會將小 K 的概似灌高，導致 Griffiths 曲線形狀扭曲（K=2 出現假性最大值）。R `topicmodels` 的 `@logLiks` 記錄的是 Griffiths & Steyvers (2004) 式 (2) 的 **log P(w|z)**（僅含 topic-word 項），調和平均估計在數學上也只對此量成立。已改為由模型的 φ 與各主題 token 計數還原 log P(w|z)，修正後曲線恢復「隨 K 上升後趨於飽和」的正確形態。

#### Arun 2010 指標修正

`ldatuning` 的 R 原始碼與 Arun et al. (2010) 論文描述不同：**不將** 奇異值向量（cm1）與文件長度加權主題分配（cm2）正規化為機率分布，而是直接以未正規化向量計算對稱 KL 散度——R 版數值 ~200 的量級即來自於此。原實作將兩向量各自正規化，導致數值縮至個位數且曲線方向翻轉。已照 `ldatuning` 原始碼逐行對齊，並將文件長度改為取自模型訓練時實際使用的 token 數（對應 R 的 `slam::row_sums(dtm)`），同時修正「排除單字詞」時文件長度偏大、以及空文件與 γ 矩陣列錯位的問題。

### v1.1.1 — 2026-07-14（錯誤修正）

修正步驟 3 Griffiths 2004 指標於大型語料庫下計算結果為 `-inf` 的問題。

#### 問題原因

Griffiths 2004 採用調和平均數估計法，計算過程需對「語料庫總對數概似」取 `exp()`。當語料庫 token 數較多時，MCMC 各抽樣間的總對數概似差距可能達數千甚至數萬，超過 float64 的 `exp()` 溢位上限（約 709），導致計算結果變成 `-inf`，指標折線圖與 `LDA_Metrics.xlsx` 中的 Griffiths 2004 欄位因而失真。

#### 修正內容

- 改用 [mpmath](https://mpmath.org/) 任意精度運算計算調和平均數（作法對應 R `ldatuning` 套件以 `Rmpfr` 避免溢位的實作），避免 `exp()` 溢位
- 於程式碼中同時保留 log-sum-exp 版本作為註解替代方案（數學上等價，皆已驗證與 mpmath 版本結果一致），可視需求手動切換

### v1.1.0 — 2026-03-21（新增功能）

允許研究者根據語料特性自由選擇語料前處理策略。

#### 新增功能

單字詞過濾選項：Step3（選擇最佳 K）與 Step4（LDA 適配）新增「排除單字詞（詞長=1）」勾選框，預設保留單字詞以與原始論文方法一致；使用者可靈活選擇是否排除
輸出檔名標注：Step3 與 Step4 輸出檔案自動附加過濾模式標籤（rm1char 表示排除單字詞、keep1char 表示保留），便於追蹤分析條件與結果對應關係


### v1.0.0 — 2026-03-20（初始發布）

**首次公開發布。** 本版本為配合《中華心理學刊》67 卷 4 期論文（Shaw et al., 2025）之 LDA 主題分析工作坊所發布，提供研究者一套無需撰寫程式碼即可重現論文方法的 GUI 工具。

#### 功能

- **四步驟 GUI 流程**：整合下載斷詞模型、執行中文斷詞、選擇最佳主題數 K、LDA 模型適配，全程圖形化操作
- **CKIP 中文斷詞整合**：自動從 HuggingFace 下載 `ckiplab/bert-base-chinese-ws` 與 `ckiplab/bert-base-chinese-pos` 模型，支援繁體中文詞彙切分與詞性標記
- **四項 LDA 指標計算**：同時計算 Griffiths & Steyvers (2004)、Cao et al. (2009)、Arun et al. (2010)、Deveaud et al. (2014) 四項指標，輸出折線圖輔助選定最佳 K 值
- **LDA 模型適配與主題分配**：基於 tomotopy，輸出段落主題分布（`TopicPart`）、詞彙主題分布（`WordTopic`）及文章主題分配（`TopicDoc`）三份結果 `.xlsx`
- **預編譯獨立執行檔**：透過 PyInstaller 編譯，提供 macOS `.app` 與 Windows `.exe`，免安裝 Python 即可使用

---

## 授權

本專案以 **[GNU General Public License v3.0（GPL-3.0）](LICENSE)** 釋出，免費提供學術與研究使用。

- **為何採用 GPL-3.0**：本工具使用 [CKIP Transformers](https://github.com/ckiplab/ckip-transformers) 及其斷詞／詞性標記模型（`ckiplab/bert-base-chinese-ws`、`ckiplab/bert-base-chinese-pos`），兩者皆以 GPL-3.0 授權，因此本專案依其規定採用相同授權。
- **您可以**：自由使用、研究、修改及再散布本程式（包含預編譯執行檔）。
- **再散布時須**：以 GPL-3.0 釋出、保留版權與授權聲明，並提供（或附上取得方式的）對應原始碼。
- **原始碼**：每個預編譯版本皆對應本 repo 中同版號的 tag。
- **第三方套件**：所用套件（PyTorch、Transformers、tomotopy、pandas、matplotlib 等）皆為 MIT、BSD、Apache-2.0 等與 GPL-3.0 相容之授權，依其各自條款使用。預編譯執行檔內附 `LICENSE`，以及各套件授權全文（位於 `third_party_licenses/` 資料夾）。

本程式不附任何擔保（詳見 GPL-3.0 第 15、16 條）。

---

## 引用

若您使用本工具於研究中，請引用原始論文：

```
Shaw, F. F.-T., Yu, Y.-T., Yang, L.-X., Wong, S.-H., & Hsu, W.-Y. (2025).
潛在狄利克雷分布技術於文本主題分析之應用：以三位自殺死亡個案的協談內容為例。
中華心理學刊，67(4)，335–360.
https://doi.org/10.6129/CJP.202512_67(4).0003
```
