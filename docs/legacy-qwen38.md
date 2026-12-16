# 私有 Qwen3.8 舊題庫

`python -m bench.import_legacy --zip /path/to/qwen38benchmark.zip --out /path/to/private-qwen38`
只搬指定題目、材料及評分檔，不啟動原 Runner，不搬 credentials、累積日誌或歷史模型輸出。
請放在私人目錄（例如原本 Drive store 下）；不要把題目原件或 evaluator-only 檔案 push。
`inventory.json` 記錄 10 組 15 個案例、逐輪附件、原始 ZIP 和逐檔 SHA-256 及執行相容狀態。
原始題目不改寫。已有獨立判分器的 Task 1 三案可用 `experiment.task1.a100.json` 先
跑 `python -m bench plan --config CONFIG`，再把 `--config CONFIG` 加到現有 Notebook 第四格。
重建這輪報表時也要提供同一份 config。其他 12 案仍需相應工具／多模態／逐輪隔離或人工判分，
不會混入 Task 1 成績，不會以缺功能當作模型答錯，也不會執行模型產生的程式碼。

## Full runner preview: exact task inputs, isolate Python before any model

The new runner enables only the tools assigned to each original case (no general shell).
It loads image files natively, connects the scoped local tools through MCP, changes the
visible evidence by turn, and preserves the OpenCode session across Task 8. Objective
grades are separate from the original tasks' human review. Code/XML/PDF supplied by
the model stays in the case sandbox; the trusted parent copies declared files only.

Use `python -m bench.legacy_a100 --zip ZIP --store PRIVATE --sandbox-only` to check
kernel isolation before installing optional grading dependencies. It neither starts
OpenCode nor starts GPU engines. If this check fails, do not run model Python
elsewhere in the mounted Colab VM or relax namespace requirements.

A complete run uses `--execute` only after the preflight is green. It requires
Linux `bwrap`, `prlimit`, Poppler `pdftotext`, and a curated local
`--deps` folder containing PyMuPDF, python-docx, openpyxl, reportlab
and their runtime dependencies installed for `/usr/bin/python3`. Engine and OpenCode
setup is still done by the existing Notebook. Engine vision/tool parsers are enabled
only for this suite; do not use the old text-only startup flags for it.

The full runner is not accepted until kernel isolation passes in the destination
runtime and the actual model endpoints accept their image and tool requests.
No GPU launch is used as a substitute for the positive/negative isolation check.
