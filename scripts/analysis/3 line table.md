# 三線表產生（`A_3line_table.py`，位於 `scripts/analysis/`）

從 `A_compare_human_likeness.py` 的輸出（`comparison_per_task.csv` / `comparison_report.txt`）產生 LaTeX 三線表（booktabs 風格）。

```bash
# 基本用法：labels 從 CSV 標頭自動讀取
python analysis/A_3line_table.py --input_dir result/hl_compare_2

# 手動指定 labels + success rate
python analysis/A_3line_table.py \
  --input_dir result/report/hl_compare_all_libero_10 \
  --labels "Original" "Pure IK" "Liu-IK" "HRR-IK" "TH-IK(Ours)" \
  --success_rates <rate_1> <rate_2> <rate_3> <rate_4> <rate_5> \
  --output result/report/table/all5_paper_table_libero_10.tex

# 自動從 cycle-test JSON 讀取 success rate
python analysis/A_3line_table.py \
  --input_dir result/hl_compare_2 \
  --labels "Original" "Ours (TH-IK)" \
  --cycle_dirs result/cycle_test_orig result/cycle_test_humanized \
  --threshold 3

# 跨 suite 一次產生
python analysis/A_3line_table.py \
  --suite libero_10 libero_spatial libero_goal libero_object \
  --input_dir \
    result/report/hl_compare_all_libero_10 \
    result/report/hl_compare_all_libero_spatial \
    result/report/hl_compare_all_libero_goal \
    result/report/hl_compare_all_libero_object \
  --success_rate_key success_rate_average \
  --labels "Original" "Pure IK" "Liu-IK" "HRR-IK" "TH-IK(Ours)" \
  --output result/report/table/all5_paper_table_4tasks.tex

# 產生 LaTeX 後直接編譯 PDF
pdflatex -interaction=nonstopmode \
  -output-directory=result/report/table \
  result/report/table/all5_paper_table_libero_10_doc.tex
```

## 常用參數

| 參數 | 說明 |
|---|---|
| `--input_dir` | 一個或多個 `A_compare_human_likeness.py` 的輸出目錄 |
| `--labels` | 各方法顯示名稱，預設從 CSV 標頭讀取 |
| `--success_rates` | 手動指定各方法成功率（百分比） |
| `--success_rate_key` | 改用 CSV 內既有欄位（如 `success_rate_average`）自動取得成功率，不用手動輸入 |
| `--cycle_dirs` / `--cycle_compare_dir` | 自動從 cycle-test 結果 JSON 讀取成功率 |
| `--retry`／`--retry_custom` | cycle-test 的重試次數設定（可對個別方法覆蓋） |
| `--suite` | 跨多個 suite 合併成單一表格 |
| `--table_mode` | `full` / `compact` / `both` |
| `--decimals` | 小數位數 |
| `--output` | 輸出 `.tex` 路徑 |