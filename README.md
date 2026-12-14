# OpenCode Model Bench

以同一版 OpenCode 比較模型的正確率、端到端時間與用量，另用獨立探針測相容端點的串流效能。從零製作，未使用舊 runner。Python 3.11+；CPU 分析和合成測試只用標準函式庫。

## 60 秒：本機或 Colab CPU

```bash
python -m unittest discover -s tests -v
python -m bench demo --out runs/demo
```

開啟 `runs/demo/report.html`；另有 `attempts.csv`、`summary.json`。Demo 是固定假回答，用於驗證軟體，不是任何模型的分數。Colab 可開 `notebooks/benchmark.ipynb`；在 runtime clone 私人 repo（用自己的 GitHub 驗證），或解壓程式碼 ZIP，再檢查 notebook 的 `ROOT`。不需把帳密放進 cell、網址或 Drive。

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

每次嘗試做原子存檔；相同實驗重下同一指令會跳過已完成的題。額度、驗證或其他服務錯誤會停下，排除障礙後用 `--retry-infra`。先從一題測通，`max_attempts` 限制計畫次數，不是 provider 呼叫或美元硬上限。不同 suite 用不同輸出目錄；同一輸出目錄勿同時執行兩個 writer。可以把不同機器的 `attempts/` 和 `manifests/` 複製到同一結果目錄（profile ID、題庫、邏輯與執行條件須對應）；只分析無須重新連線。修改評分後用 `report`，不會再消耗模型額度。

v0 預設禁止工具，僅對可信、合成或公開題目使用。OpenCode permissions 不是 OS sandbox；不要掛載整個個人 Drive，也不要用公司裝置的管理設定去做可公開的實驗。不執行模型生成的程式。相容端點的 key 由環境讀取，trace 仍可能包含敏感資料；只分享審查過的報表及 CSV。

## A／B 的 GPU 工作流

- `model_a.ipynb`／`model_b.ipynb`：將 `configs/model_a.example.json`／`model_b.example.json` 複製去掉 `.example`，各自改權重版本、KV cache、context、vLLM 參數；預設只是配置範例，請先按實際 GPU 安裝適用的 vLLM。
- 如果兩個範例用同一款模型，是為了健檢；要比較 A/B 請把其中一個改成另一款模型或部署條件。
- `benchmark.ipynb` 的 `sequential_gpu` 會在同一個 runtime 依序啟動 A、評測、確實清掉服務，再啟動 B。這三個 notebook 使用同一份 Python 模組，不複製 runner。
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

## v0.2：每個模型一份設定，實驗只選檔案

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

A/B 版本請用不同 ID（例如 `qwen-fp16-v1`、`qwen-int4-v1`）並固定其他條件。不同版本不要混用同一組名稱。若同時設定已啟動的兩組端點，兩組都可達時可省略 `--profile`；同一張 GPU 要依序開關模型時，跑一次一個 profile。vLLM 的可選自動啟動是 `python -m bench.managed --config configs/experiment.json --profile gemma-vllm --out runs/qwen-v02`，需先裝相容 vLLM、替換範例權重。Ollama 仍接已經開好的服務，不會幫你安裝或下載模型。

Manifest 保留實際解開後的模型設定。可取得時另取 Ollama 版本／模型 digest、vLLM 版本和本機 GPU 型號；這些會納入重跑識別。雲端未提供模型 revision 或量化等生效值就不猜。新 runner 識別和 v0.1 不同；要保留基準，先使用新結果目錄。原始答案、prompt、stderr 和 OpenCode events 可在各次 trace 讀回；同一次重試以前的結果和 trace 不會被覆寫。

`telemetry.csv` 匯出各 token 類別、OpenCode 完成步數、抽樣峰值和 trace 路徑；報告給每類 token 的加總與資料覆蓋率。不要把 reasoning／cache 類重複加進 input/output，只有 OpenCode 明確回報的 total 才列 provider total。集成硬體記錄只對 loopback 端點，抽樣來源是整台主機 RAM、整卡 VRAM 與 GPU 忙碌率；共享機器可能包含別人的負載，取樣間也可能漏掉瞬間尖峰。遠端硬體留空。

```bash
printf '用一段話解釋什麼是樣本平均。\n' > /tmp/bench-prompt.txt
python -m bench.probe --config configs/experiment.json --profile qwen-t4-default \
  --transport ollama-native --prompt-file /tmp/bench-prompt.txt --requests 12 \
  --concurrency 1 --max-tokens 128 --out runs/qwen-v02/ollama-probe.json
```

獨立 probe 不和正式題目一起計分。Ollama 原生 probe 用引擎回報的時間，算 evaluate/decode tok/s；只有能確認 uncached token 數時才給 uncached prefill tok/s。Ollama 原生 probe 的參數用 `ollama_native_options`／`ollama_native_think`，和 OpenAI 相容路線的 `request_body` 不互相冒用。vLLM 以預設 `openai` transport，在伺服器支援且打開 `--enable-per-request-metrics` 時保留回報的 queue、TTFT、decode 與 engine throughput；不把 TTFT 當 prefill 時間。OpenCode 的題目實測仍和直接端點 probe 分開。[Ollama 欄位](https://docs.ollama.com/api/chat)｜[vLLM per-request metrics](https://docs.vllm.ai/en/v0.35.0/features/per_request_metrics/)

封存命令不會自行上傳，但可用 `--dest` 寫到你已掛載並授權的 Drive 路徑。封存含完整回答、prompt 和 trace，請先檢查才分享。不要把 Colab runtime 當成永久儲存位置。
