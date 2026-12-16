# 私有 Qwen3.8 舊題庫

`python -m bench.import_legacy --zip /path/to/qwen38benchmark.zip --out /path/to/private-qwen38`
只搬指定題目、材料及評分檔，不啟動原 Runner，不搬 credentials、累積日誌或歷史模型輸出。
請放在私人目錄（例如原本 Drive store 下）；不要把題目原件或 evaluator-only 檔案 push。
`inventory.json` 記錄 10 組 15 個案例、逐輪附件、原始 ZIP 和逐檔 SHA-256 及執行相容狀態。
原始題目不改寫。已有獨立判分器的 Task 1 三案可用 `experiment.task1.a100.json` 先
跑 `python -m bench plan --config CONFIG`，再把 `--config CONFIG` 加到現有 Notebook 第四格。
重建這輪報表時也要提供同一份 config。其他 12 案仍需相應工具／多模態／逐輪隔離或人工判分，
不會混入 Task 1 成績，不會以缺功能當作模型答錯，也不會執行模型產生的程式碼。
