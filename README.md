# OpenCode Model Bench

在同一批題目、同一套規則下比較開放權重的語言模型：答對幾題、多快、能不能自己用工具把事情做完。所有題目都由程式評分，不靠人工，也不靠另一個模型當裁判。

這個 repo 可以重跑[五模型實驗](experiments/five-models/README.md)：215 題，包含 145 題直接作答（程式、數學、邏輯、科學、看圖、遵守指令）和 70 題 agent 任務（OpenCode 在隔離的容器裡操作檔案、終端機、試算表）。

| 215 題答對數 | Muse Glimmer 1.5 | Qwen3.8-27B | Inkling 2 Mini | Qwen4-35B-A3B | Gemma 4 26B-A4B |
|---|---|---|---|---|---|
| 輸出上限 256K | **175** | 169 | 159 | 151 | 124 |

## 一台機器跑完全部

需要：Linux x86-64、root、一張 80 GB 的 NVIDIA GPU（原實驗用 A100）、Docker、約 200 GB 可用磁碟；跑 Qwen4 時主記憶體要另外容納約 41 GB 的查詢表。還要一個 Hugging Face token，帳號先同意 [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) 和 [HLE](https://huggingface.co/datasets/cais/hle) 的條款。

```bash
git clone https://github.com/Zhen-Yu-Liao/opencode-model-bench.git && cd opencode-model-bench
```

```bash
export BENCH_HOME=/data/five-models HF_TOKEN=你的token
```

```bash
deploy/setup.sh all && source /opt/bench/env/bin/activate
```

```bash
python -m bench.reproduce all
```

結果在 `$BENCH_HOME/report/`：`scorecard.md` 是成績與兩兩檢定，`dashboard.html` 可以逐題查看。中斷了就再下一次同一個指令，已完成的下載、題包和答案都會保留。

想先試一個模型，或只跑其中一步：

| 指令 | 做什麼 |
|---|---|
| `python -m bench.reproduce fetch` | 下載 14 份公開資料，版本固定並核對雜湊 |
| `python -m bench.reproduce images` | 準備 agent 任務的容器和 OpenCode 2.5.1 |
| `python -m bench.reproduce build` | 建立 18 個題包，並核對和原實驗相同 |
| `python -m bench.reproduce run --only qwen3.8-27b` | 只跑一個模型 |
| `python -m bench.reproduce run --pick "*-01"` | 只跑題號符合的題目，用來試車；之後跑完整的會沿用這些答案。`score`、`images` 要加同樣的 `--pick` |
| `python -m bench.reproduce score --cap 60000` | 計分；`--cap` 把寫超過這個長度的答案算成沒寫完 |

## 繁中 240 題

同一套流程也能跑繁體中文題組：96 題直接作答加 144 題 agent 任務，全部翻譯自公開題庫，組成與規則見[實驗說明](experiments/zh-240/README.md)。部分來源禁止公開題目，所以題組是兩個私有壓縮檔，repo 只存題號和雜湊；沒有檔案的人無法重跑。

```bash
export BENCH_HOME=/data/zh-240 && python -m bench.reproduce all --experiment zh-240 --packages 放壓縮檔的資料夾
```

不給 `--packages` 就直接從 Google Drive 讀，不用掛載：先下 `gcloud auth login --enable-gdrive-access`，或把存取權杖放在 `BENCH_DRIVE_TOKEN`。程式依檔名找檔案，雜湊相符才使用。

## 兩台機器（例如 Colab 加一台有 Docker 的電腦）

Colab 不能開容器，所以 GPU 和 agent 任務分開跑，原實驗就是這樣做的。

1. GPU 端：在 Colab 開 [`notebooks/five_models.ipynb`](https://colab.research.google.com/github/Zhen-Yu-Liao/opencode-model-bench/blob/main/notebooks/five_models.ipynb)，把 `HOLD_HOURS` 設成例如 12；自己的 GPU 機器則用 `deploy/setup.sh gpu`，再下 `run --part direct --hold 12`。模型答完直接題後會繼續開著，位址寫在 `store/results/<模型>_…/agent_url.json`。
2. Docker 端：`deploy/setup.sh cpu`，依序跑 `fetch`、`images`、`build`。用 SSH 等方式把 GPU 端的 8000 port 接到本機的 18000，然後：

   ```bash
   python -m bench.reproduce run --part agent --only qwen3.8-27b --endpoint http://127.0.0.1:18000/v1
   ```

3. 跑完後在 GPU 端下 `python -m bench.reproduce release --only qwen3.8-27b`，它就會換下一個模型。
4. 把兩邊的 `store` 放到同一台，一起計分：`python -m bench.reproduce score --store GPU端的store --store Docker端的store`。

通道斷線時，受影響的任務會標成基礎設施錯誤而不計分；重跑同一個指令就會補做。

## 測自己的模型

複製 `experiments/five-models/models/` 裡最接近的一份 JSON，改 `hf_repo`、`revision` 和 parser，再加進 `experiment.json` 的 `models`。模型 JSON 的所有欄位、Ollama、已有的 API 端點、其他題包（AIME、MMLU-Pro 等）和舊版流程都在[參考手冊](docs/reference.md)。

答案寫到一半被輸出上限切斷時，`python -m bench.longer` 可以從原本的 token 接著寫，不用整題重來。

## 安全與資料

- 模型寫的程式只在沒有網路、沒有權限的沙箱或容器裡執行；隱藏的測試在模型停下來之後才放進去。因此安裝和評分都要用 root。
- 題目、答案和完整結果不進 Git。GPQA 與 HLE 禁止公開題目，repo 只存題號和雜湊；自己跑出來的 `store` 也不要公開。
- 各資料集有自己的授權（寫在每個題包的 `pack.json`），例如 HMMT 題目不可商用。

## 開發

```bash
python -m unittest discover -s tests -v
```

規則見 [AGENTS.md](AGENTS.md)。測試只需要 Python 3.11 以上和 pytest，不需要 GPU。
