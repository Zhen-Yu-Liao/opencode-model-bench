# OpenCode Model Bench

以同一版 OpenCode 比較模型的正確率、端到端時間與用量，另用獨立探針測相容端點的串流效能。從零製作，未使用舊 runner。Python 3.11+；CPU 分析和合成測試只用標準函式庫。

## 快速上手：在 Colab 從零跑完一輪

1. **打開 notebook**：PR 合併進 main 之後，按下方「Open In Colab」徽章。合併前改開分支版 <https://colab.research.google.com/github/Zhen-Yu-Liao/opencode-model-bench/blob/feat/ollama-progress/notebooks/eval.ipynb>。第 1 格已經設好這個分支和五個模型（gemma4-26b-a4b、qwen3.8-27b、muse-glimmer-1.5、用 Ollama 跑的 qwen4-35b-a3b、inkling-2-mini），五份模型 JSON 在 `configs/models/`；Colab 不能隔離網路，所以預設不跑 agent 題包，第一次會複製到你的 Drive，所以搶到 GPU 後可以直接從上跑到下。
2. **選 GPU**：「執行階段 > 變更執行階段類型」選 GPU。Qwen3-8B 這類 8B 模型（bf16 約 16 GB 權重）用 L4 或 A100；T4 只有 16 GB，只放得下約 4B 以下或量化過的模型。放不下時第 6 格會在開跑前說明並跳過，不會跑到一半才失敗。
3. **HF_TOKEN（要跑 GPQA、HLE 才需要）**：先到 Hugging Face 的 GPQA 與 HLE 資料集頁面同意條款，再到 Colab 左側「密鑰」新增 `HF_TOKEN`，並打開「筆記本存取權」。沒有 token 時這兩個題包會略過，其他照跑。
4. **題庫不用自己放**：第 5 格會把公開 benchmark 下載、整理成題包，存到 `MyDrive/LLMBench/suites/<題包>/<版本>/`；已經在 Drive 上的不會重抓。原創 agent 題包 `agentic-core` 在 repo 裡。
5. **模型 JSON**：每個要測的模型一份，放在 `MyDrive/LLMBench/models/`。第一次執行第 3 格會從 `configs/models/` 的同名檔複製（沒有同名檔時會從 `example-vllm.json`，檔名含 ollama 時從 `example-ollama.json` 建一份，然後停下來請你先把裡面的模型改掉，不會拿範例的模型去跑；Drive 上的檔案若還是沒改過的範例、而 repo 有同名設定，會自動換成 repo 的）。自己寫一份時最少要有：

   ```json
   {"hf_repo": "Qwen/Qwen3-8B", "max_tokens": 16384, "reasoning_parser": "qwen3", "tool_parser": "hermes"}
   ```

   `tool_parser` 是 agent 題（OpenCode）需要的；採樣參數寫在 `sampling`，不寫就用模型自己的 generation_config。已經在別處開好的服務用 `example-endpoint.json` 的格式（`"engine": "endpoint"`、`base_url`）。
6. **要換模型或題包才改第 1 格**：`MODELS = {'名稱': '檔名.json', ...}` 依序測（A 跑完才換 B）；`PACKS` 刪掉不想跑的題包；其他（`CONCURRENCY`、`SPEED_SAMPLE`、`AIME_REPEATS`、`BASELINE`）先用預設值即可。
7. **先試跑**：`SMOKE_TEST = True`，從上到下全部執行，只跑 repo 內建的 12 題，確認 GPU、vLLM 和報表都正常（第一次要下載模型權重，會花一點時間）。
8. **正式跑**：改回 `SMOKE_TEST = False`，再從上到下執行。第 6 格印出每個模型會接續、開始或開新版本，以及 GPU 放不放得下；第 7 格開始評測，進度直接顯示在輸出裡。
9. **斷線或中斷後續跑**：重新連上後從第 1 格依序執行到第 7 格即可，已經寫進 Drive 的題目會跳過。改了會影響答案的設定（採樣、max_tokens、量化、vLLM 版本、context）會自動開新版本資料夾，不會跟舊結果混在一起。
10. **看結果**：第 8 格在 notebook 裡顯示 dashboard，檔案存在 `MyDrive/LLMBench/reports/latest/dashboard.html`（同資料夾有 `summary.json` 與 `attempts.csv`）。只想重出報表時，執行第 1、2、3、5、6、8 格就好（第 6 格只做檢查），不會再呼叫模型；原始作答在 `MyDrive/LLMBench/store/`。

### 用 Ollama 跑 GGUF 模型

模型 JSON 寫 `"engine": "ollama"`，Ollama 會在這個執行階段裡安裝、下載模型、載入，評測完就關掉。範例是 `configs/models/example-ollama.json`（Qwen4 35B-A3B 的 Q4_K_M），MODELS 的檔名含 `ollama` 時第 3 格會從它複製。

- `engine_version`：要安裝的 Ollama 版本（必填，固定版本才能重現）；`ollama_model`：模型 tag，量化等級就在 tag 裡。
- `think`：Ollama 的 think 值（`false`、`low`、`high`、`xhigh`…）；`context` 是 num_ctx、`max_tokens` 是 num_predict（要比 context 小，留位置給題目）；採樣參數照常寫在 `sampling`。
- `ollama_options`：其他請求參數，例如 `{"draft_num_predict": 2}`；`ollama_env`：`OLLAMA_*` 伺服器設定，例如 `{"OLLAMA_KV_CACHE_TYPE": "q8_0"}`。`concurrency` 就是 `OLLAMA_NUM_PARALLEL`。
- 只影響速度的設定（`draft_num_predict`、平行數、`OLLAMA_KEEP_ALIVE` 等）不會開新版本；KV cache 精度、think、tag、context 會。會影響答案的 `OLLAMA_*` 只認模型 JSON 裡寫的，Colab 環境變數裡的同名設定不會帶進伺服器。
- 請求經過一個本機轉接層送到 Ollama 原生的 `/api/chat`，因為 Ollama 自己的 OpenAI 相容端點會丟掉 think 等級、top_k 和 Ollama 參數；單輪題和 OpenCode 的 agent 題（含工具呼叫）都走這條。
- 載入後會檢查模型有多少在 GPU 上；不到 100% 時進度面板會用警告顏色標出來，因為放在 CPU 的部分會明顯變慢。

### 進度面板

第 4、5、7、8 格都有即時面板：每個階段一列，顯示進度條、數量、已用時間、預估剩餘時間和目前狀態。第 7 格依序顯示：整體（第幾個模型）、下載權重（GB）、啟動引擎（vLLM 會顯示它最新的一行記錄，例如正在編譯 CUDA graph）、作答（本次完成、截斷、錯誤各幾題）、速度量測、評分、報表。剩餘時間只用這次看到的進度估算，接續上次的題目不會讓它看起來比較快。第 1 格的 `FREE_DISK = True` 會在一個 vLLM 模型評測完後刪掉它的權重，避免多個大模型塞滿磁碟。

### Colab 不允許隔離環境時

Colab 連 root 都不能用 `unshare`，所以原本的隔離（網路、掛載、PID namespace）在那裡建不起來。這時程式題評分、agent 題的最後檢查和建 Polyglot 題包會自動改用另一種隔離：每個工作資料夾配一個臨時的低權限 uid，拿掉所有 capability，用 seccomp 拒絕建立網路連線，私人資料夾（Drive、`/root`、repo）靠權限關閉，`/tmp` 和 `/dev/shm` 不讓它寫入（改用各自的暫存資料夾），結束後殺掉那個 uid 的所有程序。用之前一樣先跑自我檢查，沒通過就不評分。

agent 題的作答過程（OpenCode）需要透過本機網路連到模型，這種隔離沒辦法只開放那一條連線，所以在這種環境會記為 skipped，不會在沒有網路限制的情況下執行。

## v0.3：從空白 Colab 開始

```python
!git clone https://github.com/Zhen-Yu-Liao/opencode-model-bench.git /content/opencode-model-bench
%cd /content/opencode-model-bench
!python -m bench demo --out runs/demo
```

真實評測：先用你自己的 notebook／腳本把 Ollama 或 vLLM 啟動，確認 API 可達並裝好 OpenCode 2.5.1。複製 `configs/experiment.example.json` 與需要的 `*.local.json`，改主檔的 `models` 路徑及各模型參數；啟動在不同 VM 的模型不能填 `localhost`。在可信的 Colab notebook 掛載自己的 Drive，再跑：

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
python -m bench run --config configs/experiment.json --profile qwen-t4-default \
  --store /content/drive/MyDrive/OpenCodeBench-private --out runs/current
```

`--store` 是私人的版本帳本和原始資料；`--out` 是報表輸出。Notebook 的 `USE_PRIVATE_DRIVE=True` 會使用上述路徑。重新開 Colab 後用相同 store 和設定，會跳過已寫入檢查點的題；要同設定完整再跑，才加 `--new-run`。不要同時開兩個 writer。硬斷線可能遺失正在執行／尚未寫完的那題；Drive 自身同步或配額失敗也不保證保存。

- 同一 model ID 改權重、請求參數、量化或引擎版本，會另建 `models/<model-id>/v2/`；改回已知設定會回到原版。GPU、runner、題序、repeat 等是 run 的識別，不是模型版號。報表以版本、硬體及 run ID 分開，不把 T4 和 L4 的速度混算。只有使用者宣告的遠端生效值不標成已驗證。
- 每次有未完成題目才暖機一次，暖機不計分。托管 vLLM 另記啟動至 API 可用時間，接外部已啟動的服務則沒有這個值。答錯與逾時留在紀錄；驗證、額度、基礎設施錯誤或手動中斷用 `--retry-infra`，舊結果和 trace 不覆寫。只改 grader 就下 `report`，不呼叫模型。
- HTML 不放 prompt、答案和 trace。每次的 `events.jsonl`、prompt、答案、stderr、硬體取樣及可取得的 OpenCode `session.json` 在私有結果目錄。匯出已遮罩已知環境憑證，但仍可能有敏感內容，不要分享完整 store 或 telemetry 路徑。CLI 第一個可見文字事件含 harness 延遲，**不是模型 TTFT**。引擎階段 tok/s 等用獨立探針，將其 JSON 用 `report --probe path.json` 加進報告。
- 重建報告時用同一套 `--config`、`--store`、`--out`，把 `run` 換成 `report` 即可。可從舊平面結果目錄讀舊紀錄，但 v0.3 不將舊 run 自動改寫成新版本。

### 進度與結果命名（v0.3.1）

執行時直接看 Colab cell 輸出，例如 `qwen3.8-27b-v2-t4 [##########..........] 6/12`。暖機單列；斷線續跑先顯示已有檢查點的數量，基礎設施錯誤會明確停住。每輪另存 `progress.jsonl`（起訖、題號、重試／停止狀態），可和逐題的原生 session、prompt、答案、事件與 stderr 一起留在私人 Drive。強制斷線時，尚未存好的當題 trace 仍可能遺失。

報告標籤與新 run 資料夾使用 `model-version-gpu`，例如 `qwen3.8-27b-v2-t4`；同配置重跑只用短 run ID 區別，不升版。硬體未回報時固定寫 `gpu-unknown`。舊資料夾不搬、不改名，重新出報告時套用新標籤，也不用重跑題目。

### Colab Compute Units（選用）

先在已登入、可信的機器執行 [Google 官方 Colab CLI 的 `colab usage`](https://github.com/googlecolab/google-colab-cli/blob/main/docs/04_automation_and_utility.md#5-compute-unit-usage-colab-usage)，核對帳戶餘額與 Web UI 相符。能在執行 benchmark 的同個環境讀取時，給 `run` 或 `bench.managed` 加 `--cu`。基準跑題前後會自動保存帳戶快照。Web Colab 不會自動拿到你本機 CLI 的登入狀態，別把憑證搬進 VM；無法讀取時 benchmark 照跑，CU 顯示 N/A。

在本機操作官方 CLI 的情況，也能用 `python -m bench.cu --store /path/to/private-results --scope colab -- colab exec -s SESSION -f run_benchmark.py` 從外部包住明確指定的 Colab 命令。這條指令只在本機私有目錄留下 `billing/`，若要合進 Web 報表，只需搬該目錄的計量 JSON，不搬憑證。

CU 快照包含的是帳戶餘額、匯總速率與 VM 數，不是單次扣帳。只有前後都見到一台 VM、正的穩定費率、帳戶差額無明顯矛盾時，才用「費率 × 區間」估算。可能延遲扣帳，也無法排除區間內短暫變動；多模型同窗只列整窗。安裝、首次下載請在計量前做完，暖機含在內；管控 vLLM 另記啟動到 API 可用時間（包含服務準備工作，非引擎純載入計時）。

## v1：在 Colab 一鍵跑（建議從這裡開始）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zhen-Yu-Liao/opencode-model-bench/blob/main/notebooks/eval.ipynb)

1. 執行階段選 GPU；GPQA 與 HLE 需要在 Colab「密鑰」存 `HF_TOKEN`（帳號要先同意兩個資料集的條款）。
2. 打開 `notebooks/eval.ipynb`，只改第 1 格：`MODELS = {'名稱': '檔名.json'}`、要跑的 `PACKS`、`CONCURRENCY`。模型 JSON 放在 `MyDrive/LLMBench/models/`，第一次會從 `configs/models/` 的同名檔複製；沒有同名檔時從 `example-vllm.json` 建一份並停下來，請你先改成要測的模型。
3. 從上到下執行。第 6 格會先估算每個模型在這張 GPU 上的權重與 KV cache：放得下就自動決定併發上限（約為 KV cache 能放的完整長度請求數的兩倍，因為多數回答遠短於上限；真的都很長時 vLLM 會排隊），放不下、或 GPU 已被別的程式占用就在開跑前說明原因並跳過。這個估算把每一層都當完整注意力層算，對有滑動視窗或線性注意力層的模型（例如 Gemma 4）會偏保守，所以 vLLM 啟動後改用它自己報的「能放幾個完整長度請求」再乘 2 當同時答題數，上限是 `CONCURRENCY`。第 7 格依序跑完 A 再跑 B；斷線後重跑會接續。第 8 格顯示並保存 `dashboard.html`。
4. 想先確認環境，把 `SMOKE_TEST = True`，只跑內建的 12 題。

模型 JSON 常用欄位：`hf_repo`、`revision`、`quantization`、`dtype`、`max_tokens`、`context`（不寫時取 max_tokens 加最長題目，進位到 4096）、`sampling`（不寫的值讀模型的 generation_config）、`chat_template_kwargs`、`reasoning_parser`、`vllm_args`（例如 `["--kv-cache-dtype", "fp8"]`）、`concurrency`。已經在別處啟動的服務用 `"engine": "endpoint"` 和 `base_url`。

## v1：直連 API 的多模型評測（`bench.eval`）

一般題目直接打 OpenAI 相容 API（vLLM 或已啟動的端點），不經 OpenCode。每個模型一份 JSON，`experiment` 設定檔的 `models` 寫「名稱 → JSON」；也可以在指令加 `--model 名稱=路徑`。

```bash
python -m bench.eval plan --config configs/eval.example.json --store /content/drive/MyDrive/LLMBench/store
python -m bench.eval run  --config configs/eval.example.json --store /content/drive/MyDrive/LLMBench/store
```

- 評分用 `concurrency` 併發跑；另外抽 `speed_sample` 題用單併發量 TTFT、每題秒數與 tok/s。
- 結果在 `<store>/results/<模型>_<GPU>_v<N>/`。會改變答案的設定（權重、revision、量化、dtype、採樣參數、生成上限、thinking、chat template、reasoning／tool parser、引擎版本、context 上限）變了就開新版本；GPU 不同就換資料夾；併發數、顯存比例、port、timeout、新增題目都接著做。改回舊設定會回到舊版本。
- `--speculative-config`（例如 qwen3.8 用的 MTP）是 vLLM 的拒絕取樣加速，答案分布不變，所以不開新版本；只寫 `method`、`num_speculative_tokens`、`model` 這類鍵才算，其他鍵（例如換接受方式）會開新版本。vLLM 帶著它啟動失敗時會自動拿掉再啟動一次，每題的紀錄有 `speculative` 欄位標出有沒有用到。
- Drive 上的模型 JSON 若和 repo 某個舊版設定相同（不管 notes、欄位順序和排版，也就是複製後沒改過），第 3 格會換成 repo 最新版；改過的保留不動。
- 沒寫在模型 JSON 的採樣參數，會讀該模型在 Hugging Face 的 `generation_config.json`，報表記錄每個值的來源；讀不到（斷網）而 JSON 也沒寫採樣參數時直接停下，不會默默換成伺服器預設。
- vLLM 模型沒寫 `revision`（或寫的是分支名）時，啟動前會查出該分支當下的 commit 並固定使用，所以 Hub 上的權重更新會開新版本；查不到就停下，請在 JSON 寫 commit hash。
- 同一個 store 一次只能有一個 `run` 或 `report`（`results/.writer.lock`），第二個會直接停下並說明。
- `plan` 只印出每個模型會接續、開始或開新版本，以及哪些欄位變了，不寫任何檔案。

### Agentic 軌：多輪 bash agent

`agent` 類題目用固定版本的 OpenCode（2.5.1，`bench/ocagent.py`）當 agent 殼：OpenCode 在任務的工作目錄裡用自己的工具（shell、讀寫檔、搜尋）完成任務，結束（完成、時間或 context 用完）後在獨立的評分程序裡跑隱藏測試，通過才算對；隱藏測試不會放進工作目錄，改掉那裡的測試檔沒有用。

- 全部在 Colab 內：notebook 從 npm 下載 OpenCode 的 linux-x64 執行檔（核對官方 sha512，不需要 Node.js），放在 `/opt/opencode`。
- OpenCode 在沙盒裡跑（uid nobody、沒有網路、Drive／家目錄／repo 被蓋住），只能透過主機端的 relay（Unix socket）連到模型；relay 只轉送 chat completions（不跟隨轉址、請求上限 16 MiB），API key 留在沙盒外，模型 JSON 的採樣參數與 system prompt 照樣套用。OpenCode 和它執行的每個指令各有 4 GiB 的 heap 上限；能建 cgroup 時（cgroup v1，或已委派 memory 控制器的 v2）所有程序加總再限 8 GiB，結果的 `memory_cap` 欄會寫明實際用的是哪一種，建不了時只剩每程序上限。問使用者的 `question` 工具和網路工具關閉，專案層級設定檔不讀。
- vLLM 模型的 JSON 要有 `tool_parser`（例如 Qwen3 用 `hermes`），vLLM 才會開 tool calling。
- 設定失敗和模型失敗分開記：沒有 `tool_parser`、OpenCode 沒裝或啟動失敗、整場沒有打到模型，狀態是 `setup_error`，不計分、下次重跑；模型有被呼叫過，就依檢查結果算對錯。模型服務本身出錯是 `infra_error`。

| 題包 | 內容 | 題數 |
|---|---|---|
| `agentic-core`（在 repo） | 原創的跨領域任務：除錯、髒資料報表、log 事故分析、SQLite 遷移、依規格做 CLI | 5 |
| `aider-polyglot-python`（建在 Drive） | Aider polyglot benchmark 的 Python 題（Exercism，固定 commit）；建包時每題用官方參考解跑一次隔離評分，參考解沒過或起始程式碼就過的題不收 | 32 |

```bash
python -m bench.agentpack polyglot --out /content/drive/MyDrive/LLMBench/suites
python -m bench.agentpack suites/src/agentic-core --out suites/packs   # 修改原創任務後重建
```

- 與 Aider 原始流程不同：測試檔一開始就在工作目錄，模型可以自己跑測試、看錯誤再修改；不限步數，以時間上限（`timeout_s`）為準。
- 對話會越來越長；context 不夠時該回合結束並照當下的工作目錄評分。要測長流程，模型 JSON 的 `context` 可以設大一點。
- 舊的 15 個 OpenCode 案例（qwen38benchmark.zip）還沒轉進來：壓縮檔太大，這次讀不到內容。轉換方式是每案放成 `suites/src/<題包>/<案名>/`（`task.json`、`prompt.md`、`workspace/`、`hidden/`）再用上面的指令建置。
- agent 題一次只跑一題（所有回合都用同一個沙盒帳號，同時跑可能互相干擾），併發設定只影響單輪題。repo 目錄本身在沙盒裡也被蓋住，模型讀不到題目原始檔裡的隱藏檢查。agent 題只在 root 下跑（Colab 就是 root）；非 root 時記為 skipped 並寫明原因，因為那時模型下的指令會和你同一個 uid，碰得到你其他沒被蓋住的檔案。
- 評分程序（`bench/checkrun.py`）在沙盒裡從自己的暫存資料夾跑 pytest，不把工作目錄放進 `sys.path`、不載入那裡的 conftest.py 或 pytest.ini。題目要 import 的解答模組（task.json 的 `remote`）由另一個行程載入，評分程序只透過 `bench/rpc.py` 呼叫它，傳回來的只有數字、字串、串列這類純資料；所有測試檔讀完之後才會啟動模型的程式碼。評分程序設成不可 dump，同 uid 的模型行程讀不到它的記憶體；它先殺掉沙盒裡其他行程，再印出帶有 nonce 的結果行，只有這一行算數，所以模型的程式碼可以讓測試失敗，但無法回報通過。
- 仍由模型決定的部分：測試拿模型自己定義的類別互相比較時，用的是模型寫的 `__eq__`（例如 dot-dsl、zipper 這類題目），這和原本的 Exercism 測試相同；Polyglot 的測試檔本來就在工作目錄裡，模型可以照著期望值硬寫答案，這是 Aider 原設計的限制。
- 速度抽樣只取單輪題，不含 agent 題。agent 題的 OpenCode 事件紀錄（最後 200 筆）存在各題的 attempt JSON（`transcript`），另記模型呼叫次數與 token。

### 報表：`dashboard.html`

`run` 或 `report` 結束後，`--out` 資料夾會有 `summary.json`、`attempts.csv` 和單檔的 `dashboard.html`（不需網路，可直接下載打開）。內容：總表（各題組正確率與 95% 區間、整體、速度）、各題組正確率點圖、品質對速度散佈圖與 Pareto 前緣、相對基準的同題配對差（bootstrap 區間）、各類別熱圖、單題耗時累積分布、作答結果組成、逐題對錯矩陣，以及各版本的設定。設定檔加 `"baseline": "模型名稱"` 可指定配對差的基準（同一模型有多個版本時取最新版本）；指定的基準沒有結果時不顯示配對差，不會拿別的模型代替。「整體」是各題組平均，某個模型缺一整個題組的計分時整體留空，避免和其他模型比錯基礎。同一模型的不同版本會以不同的設定值命名，例如 `qwen3-8b v2（temperature=1.0）`。報表只含題目編號、分數與時間，不含題目或作答內容。

### 難題題包（題目放 Drive，不進 GitHub）

```bash
export HF_TOKEN=...   # GPQA 與 HLE 是 gated，帳號要先在 Hugging Face 頁面同意條款
python -m bench.packbuild all --out /content/drive/MyDrive/LLMBench/suites
python -m bench.eval run --config configs/eval.hard.json --store /content/drive/MyDrive/LLMBench/store
```

| 題包 | 來源（固定 revision） | 題數 | 評分 |
|---|---|---|---|
| `gpqa-diamond` | Idavidrein/gpqa | 198 | 選項字母，選項順序以 seed 固定打亂 |
| `aime-2025` | math-ai/aime25 | 30（設定檔 ×4 次） | 0–999 整數 |
| `livecodebench-v6` | livecodebench/code_generation_lite test6 | 100（medium/hard） | 在沙盒跑公開＋私有測試 |
| `hle-text` | cais/hle，只取純文字題 | 150 | 選擇題比字母，其餘正規化後比對 |
| `ifbench` | allenai/IFBench（PyPI `nvidia-ifbench` 26.3 內附） | 294 | 官方檢查程式，prompt 層級 strict |
| `ifeval`（選用） | google/IFEval | 全部可判定題 | 本 repo 重寫的 24 條規則 |
| `mmlu-pro` | TIGER-Lab/MMLU-Pro | 140（依科目分層） | 選項字母 A–J |

- 程式題只在 `bench/sandbox.py` 執行：無網路、獨立 PID namespace（逾時整組殺掉）、Drive 與家目錄被空的 tmpfs 蓋住、CPU／記憶體／檔案大小受限。root 時子程序改用 uid nobody；非 root 時在無特權 user namespace 裡清空所有 capability（同一個 uid，但碰不到被蓋住的資料夾）。評分前先探測，子程序若還讀得到 Drive 或連得上網路，程式題就不計分並印出原因。判定結果快取在 `<store>/cache/code/`。
- IFBench 的題目與檢查程式都來自 `pip install --no-deps nvidia-ifbench==26.3`（notebook 會裝），每題所有指令都遵守才算對；用官方範例輸出比對，294 題判定與官方 `evaluation_lib` 完全一致。沒裝時 IFBench 題不計分。檢查程式第一次會下載 nltk 與 spaCy 的小型語言資料。IFEval 已接近飽和，預設改用 IFBench；IFEval 題包仍可建立（`language:response_language` 跳過）。
- `--take` 可改題數，`--seed` 改抽題與選項順序；改了會成為新的題包內容，舊作答因題目雜湊不同不會被混用。

## 60 秒：本機或 Colab CPU

```bash
python -m unittest discover -s tests -v
python -m bench demo --out runs/demo
```

開啟 `runs/demo/report.html`；另有 `attempts.csv`、`summary.json`。Demo 是固定假回答，用於驗證軟體，不是任何模型的分數。Colab 可先 clone 公開 repo，再開 `notebooks/benchmark.ipynb` 並檢查 notebook 的 `ROOT`。不需把帳密放進 cell、網址或 Drive。

## 用 OpenCode 跑模型

1. 安裝固定 [OpenCode CLI](https://opencode.ai/docs/cli/commands) 2.5.1，例如 `npm install -g @opencode/cli@2.5.1`。若你的 Linux 主套件安裝不到原生執行檔，可安裝同版本對應架構的官方套件，將執行檔路徑加到 `BENCH_OPENCODE`。
2. 複製 `configs/live.example.json` 成 `configs/live.json`，修改真正使用的 profile。相容端點填 `bench-local/<served-name>`、`base_url_env`，需要時用 `api_key_env` 指向環境變數；只允許 HTTPS 和本機 loopback HTTP。地端 vLLM、Ollama 都以相容 API 連入，不必共用 VM，但必須可達。請記下 `deployment_requested`，換硬體、權重版本、量化、cache 時不要覆用未更新的 profile。
3. ChatGPT 訂閱路線在要執行的可信 Linux／WSL runtime 用互動終端 `opencode auth login openai`，選 ChatGPT 登入，再由 `opencode models` 取 `openai/...`，支援時以 `#variant` 指定推理強度。先確認沒有 API key 或其他帳戶造成混用；本 repo 不搬憑證，也不回退至 API 計費。API 路線用 `native_api` 和 provider 的原生登入／金鑰，不與訂閱混算。[OpenCode provider 文件](https://opencode.ai/docs/providers/)
4. 可在 compatible profile 以 `request_body` 設 `temperature`、`max_tokens`、`chat_template_kwargs` 等支援的欄位。這些是送出的設定，並不是後端已證實採用。以各版本實際回傳或服務端記錄驗證。禁止隨意注入 API 欄位。

```bash
export BENCH_MODEL_A_URL=http://127.0.0.1:8000/v1
python -m bench plan --config configs/live.json --profile model-a
python -m bench doctor --config configs/live.json --profile model-a
python -m bench run --config configs/live.json --profile model-a --out runs/current
python -m bench report --config configs/live.json --out runs/current --baseline model-a
```

每次嘗試做原子存檔；相同實驗重下同一指令會跳過已完成的題。額度、驗證或其他服務錯誤會停下，排除障礙後用 `--retry-infra`。先從一題測通，`max_attempts` 限制計畫次數，不是 provider 呼叫或美元硬上限。不同 suite 用不同輸出目錄；同一輸出目錄勿同時執行兩個 writer。不同機器改用同一個私人 store，共用版本帳本而不混合硬體；只分析無須重新連線。修改評分後用 `report`，不會再消耗模型額度。

v0 預設禁止工具，僅對可信、合成或公開題目使用。OpenCode permissions 不是 OS sandbox；不要掛載整個個人 Drive，也不要用公司裝置的管理設定去做可公開的實驗。不執行模型生成的程式。相容端點的 key 由環境讀取，trace 仍可能包含敏感資料；只分享審查過的報表及 CSV。

## A／B 的 GPU 工作流

- `model_a.ipynb`／`model_b.ipynb`：將 `configs/model_a.example.json`／`model_b.example.json` 複製去掉 `.example`，各自改權重版本、KV cache、context、vLLM 參數；預設只是配置範例，請先按實際 GPU 安裝適用的 vLLM。
- 如果兩個範例用同一款模型，是為了健檢；要比較 A/B 請把其中一個改成另一款模型或部署條件。
- `benchmark.ipynb` 的 `managed_vllm`（`PROFILE = None` 時） 會在同一個 runtime 依序啟動 A、評測、確實清掉服務，再啟動 B。這三個 notebook 使用同一份 Python 模組，不複製 runner。
- 不同 Colab VM 的 localhost 不共用。只分析時可用 CPU，將結果目錄搬進 notebook，設 `report_only`。長實驗可在 `OUT` 指向自己允許的持久目錄或定期存檔，Colab 斷線時不會把已完成資料留在一台消失的 VM。

## 公開題目、探針和統計

```bash
python -m bench fetch-ifeval --take 12 --seed 42 --out suites/imported/ifeval.jsonl
python -m bench.probe --config configs/live.json --profile model-a \
  --prompt-file input.txt --requests 12 --concurrency 4 --out runs/probe.json
```

將實驗設定的 `suite` 指向匯入檔，另外選輸出目錄。IFEval 由 [原始資料](https://huggingface.co/datasets/google/IFEval) 鎖版、核對 SHA-256 後分層抽樣；只挑單條、支援的四類機器可驗證指令。checker 為本地嚴格子集，不是官方 IFEval score。沒有把資料集或原題重新發佈。BFCL、LiveCodeBench 與會呼叫工具／執行模型程式的評測不是此 v0 的已實作功能。

探針是普通相容 API SSE，只量首個事件、首個可見文字、總耗時、穩定收尾及 provider 有回傳時的吞吐。它不把 tool-driven OpenCode 端到端耗時當作 TTFT，也不直連訂閱。報告以同題配對、題目層 bootstrap；不報少於 100 次正常完成的 p95。API 僅在使用量與所有費率齊全時估算；訂閱成本不假裝為零。

速度圖表是特定部署組合的實測，換了硬體／路徑便不是純模型速度。預設 12 題是煙霧測試，不足以證明模型勝負。

專案內附 [Ponytail 技能](https://github.com/DietrichGebert/ponytail) 和原授權；不依賴外部 agent hooks。CI 對第一方程式檔和 notebook 檢查 150 行限制。

## 設定參考：每個模型一份 JSON

複製 `configs/experiment.example.json` 為 `configs/experiment.json`。主檔放題包、`repeats`、題序 `seed`、timeout 和 `models` 對照表。模型 JSON 路徑相對主檔位置；對照表的 key 就是結果上的 profile ID。可把範例模型檔複製成 `*.local.json` 再改。v0.1 的 `profiles` 陣列仍可跑，不需重做舊報告。

| 每份模型 JSON | 意思 |
|---|---|
| `route`、`engine`、`model` | OpenCode 連線路線、推論引擎、API 的模型 ID。相容端點仍用 `bench-local/<model-id>`。 |
| `base_url` 或 `base_url_env`、`api_key_env` | URL 或環境變數名。若兩者都設，非空環境變數優先；金鑰只用環境變數。 |
| `revision`、`deployment_requested` | 自己記下模型版號、權重、量化、最高 context 或引擎啟動參數。連既有端點不會替你改伺服器。 |
| `request_body` | 相容路線的每次請求欄位，例如 temperature、max_tokens、reasoning_effort。端點不支援時可能拒絕或忽略，並非對所有模型通用。 |
| `capture_visible_reasoning` | 選擇是否要求 OpenCode 輸出 provider 可見的 reasoning 事件。沒有回傳就沒有紀錄，不會擷取隱藏思考。 |

```bash
python -m bench plan --config configs/experiment.json
python -m bench run --config configs/experiment.json --profile qwen-t4-default --out runs/qwen-v02
python -m bench.archive runs/qwen-v02
```

要同時比較兩份設定可用兩個 ID；如果想沿同一個 ID 累積版本，依序修改同一份 JSON 並沿用相同的私人 store。若同時設定已啟動的兩組端點，兩組都可達時可省略 `--profile`；同一張 GPU 要依序開關模型時，跑一次一個 profile。vLLM 的可選自動啟動是 `python -m bench.managed --config configs/experiment.json --profile gemma-vllm --out runs/qwen-v02`，需先裝相容 vLLM、替換範例權重。Ollama 仍接已經開好的服務，不會幫你安裝或下載模型。

版本帳本保留標準化的模型設定，run manifest 記錄各題識別、硬體與 runner。可取得時另取 Ollama 版本／模型 digest、vLLM 版本和本機 GPU 型號；這些會納入重跑識別。雲端未提供模型 revision 或量化等生效值就不猜。v0.3 的新 run 與歷史 v0.2 跑法分開。原始答案、prompt、stderr 和 OpenCode events 可在各次 trace 讀回；同一次重試以前的結果和 trace 不會被覆寫。

`telemetry.csv` 匯出各 token 類別、OpenCode 完成步數、抽樣峰值和 trace 路徑；報告給每類 token 的加總與資料覆蓋率。不要把 reasoning／cache 類重複加進 input/output，只有 OpenCode 明確回報的 total 才列 provider total。集成硬體記錄只對 loopback 端點，抽樣來源是整台主機 RAM、整卡 VRAM 與 GPU 忙碌率；共享機器可能包含別人的負載，取樣間也可能漏掉瞬間尖峰。遠端硬體留空。

```bash
printf '用一段話解釋什麼是樣本平均。\n' > /tmp/bench-prompt.txt
python -m bench.probe --config configs/experiment.json --profile qwen-t4-default \
  --transport ollama-native --prompt-file /tmp/bench-prompt.txt --requests 12 \
  --concurrency 1 --max-tokens 128 --out runs/qwen-v02/ollama-probe.json
```

獨立 probe 不和正式題目一起計分。Ollama 原生 probe 用引擎回報的時間，算 evaluate/decode tok/s；只有能確認 uncached token 數時才給 uncached prefill tok/s。Ollama 原生 probe 的參數用 `ollama_native_options`／`ollama_native_think`，和 OpenAI 相容路線的 `request_body` 不互相冒用。vLLM 以預設 `openai` transport，在伺服器支援且打開 `--enable-per-request-metrics` 時保留回報的 queue、TTFT、decode 與 engine throughput；不把 TTFT 當 prefill 時間。OpenCode 的題目實測仍和直接端點 probe 分開。[Ollama 欄位](https://docs.ollama.com/api/chat)｜[vLLM per-request metrics](https://docs.vllm.ai/en/v0.35.0/features/per_request_metrics/)

封存命令不會自行上傳，但可用 `--dest` 寫到你已掛載並授權的 Drive 路徑。封存含完整回答、prompt 和 trace，請先檢查才分享。不要把 Colab runtime 當成永久儲存位置。

## A100 80GB：三模型、各跑一組

`configs/experiment.a100.json` 是正式測試入口：三款各 12 題、各跑一次。全部開 thinking、使用各模型官方建議的 sampling，256K 總上下文、16K 生成（含思考）、單併發。Gemma 4 與 Qwen3.8 用原廠 BF16 權重和 vLLM；Qwen4 用 Ollama 官方 Q4_K_M（MTP=2、auto batch、Flash Attention、q8_0 KV）。這是部署組合比較，不是固定量化與引擎的模型比較。

先裝 OpenCode 2.5.1、vLLM 0.29.0（CUDA 12.9）及 Ollama 0.40.21。從 repo 根目錄執行；`--store` 指向已掛載的私人 Drive，不用把 log 上傳 GitHub。首次下載大模型，全部快取約需 150 GB，另留套件及執行空間。

```bash
python -m bench plan --config configs/experiment.a100.json
python -m bench.a100 --store /content/drive/MyDrive/OpenCodeBench-private
```

只跑特定模型可以加 `--profile gemma4-26b-a4b`、`--profile qwen3.8-27b` 或 `--profile qwen4-35b-a3b`。啟動器一次只載入一款，保留引擎 log，且 Qwen4 先做一次約 230K token 的預檢，不計入分數。若 256K 載入、thinking 或 Qwen4 GPU placement 驗證失敗會停下，不會自動降低上下文或更換權重。A100 上的實機驗證以啟動日誌與預檢檔為準；`plan` 或單元測試成功不代表模型已部署。

### A100 報表獨立重建（不用 GPU）

既有 Notebook 不用重建。更新其 checkout 後，用指定 run ID 產生報表，舊 run 不會刪除：

```bash
python -m bench.a100_report --store /content/drive/MyDrive/OpenCodeBench-private --list-runs
python -m bench.a100_report --store /content/drive/MyDrive/OpenCodeBench-private --out /content/opencode-a100-report \
  --run-id RUN_ID_1 --run-id RUN_ID_2
```

新評測在 Drive 的 `batches/` 記錄本次收錄的 run，終端會印出 batch ID。用 `--batch BATCH_ID` 可以原樣重建；手動比較歷史版本才重複傳入 `--run-id`。若使用不同題包，重建時指定原來的 `--config`；只會計入題號及 prompt 雜湊相符的作答。
`--private-review` 會在私人 store 的 `reviews/` 另外產生含原始回答的 HTML；公開用的報表和 CSV 不含原文。

既有 Notebook 第四格保留原來的 `cmd` 和錯誤處理，只把 `subprocess.run(...)` 換成下列三行。第二格若會 checkout 固定舊版，更新後不要再執行舊的 checkout，或直接更新該格的固定 commit。

```python
sys.path.insert(0, str(REPO))
from bench.colab import stream
result = stream(cmd, cwd=REPO, env=env)
```

[匯入私有 Qwen3.8 舊題庫](docs/legacy-qwen38.md)（保留原題、材料與能力分組）。
