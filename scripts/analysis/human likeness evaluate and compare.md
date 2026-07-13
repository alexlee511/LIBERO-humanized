# 人性化程度評估與比較

## `A_human_likeness_evaluate.py`（核心流程，位於 `scripts/` 頂層）

計算 5 個人性化指標（HJL、MJE、SOAq、SOAx、EEA），輸出統一分數（`UNIFIED` / `UNIFIED_noMJE`）及 CSV / TXT / 圖表。

- **2-way**（只給 `--npz`）：`eval_demo/` + `eval_human/` + `compare_human/`（demo vs human）
- **3-way**（`--npz` + `--sim_npz`）：`eval_demo/` + `eval_human/` + `eval_sim/`，`compare_human/`（demo vs human）、`compare_sim/`（demo vs sim）、`compare_all/`（demo vs human vs sim）

```bash
python A_human_likeness_evaluate.py --npz humanized.npz --out_dir eval_out
python A_human_likeness_evaluate.py --npz humanized.npz --sim_npz humanized_sim.npz --out_dir eval_out
```

## `A_compare_human_likeness.py`（分析工具，位於 `scripts/analysis/`）

彙總多個結果目錄的 `all_scores.csv`，產生跨方法比較的長條圖與報表。

```bash
python analysis/A_compare_human_likeness.py \
  --dirs <result_dir_1> <result_dir_2> ... \
  --labels <label_1> <label_2> ... \
  --success_rates <rate_1> <rate_2> ... \
  --output_dir <output_dir>
```

### 現行五方法標準比較範例（以 `libero_10` 為例）

```bash
python analysis/A_compare_human_likeness.py \
  --dirs \
    result/original_npz/libero_10 \
    result/humanized_npz/libero_10_humanized_vbasep23 \
    result/humanized_npz/libero_10_humanized_vbasep21 \
    result/humanized_npz/libero_10_humanized_vbasep22 \
    result/humanized_npz/libero_10_humanized \
  --labels \
    "Original" \
    "Pure IK" \
    "Liu-IK" \
    "HRR-IK" \
    "TH-IK(Ours)" \
  --success_rates <original_rate> <pure_ik_rate> <liu_ik_rate> <hrr_ik_rate> <th_ik_rate> \
  --output_dir result/report/hl_compare_all_libero_10
```

其餘 suite（`libero_spatial`／`libero_goal`／`libero_object`）依樣把 `--dirs`／`--output_dir` 換成對應 suite 的路徑即可。五個 `--dirs` 依序對應：Original（`original_npz`）、Pure-IK（`_vbasep23`）、Liu-IK（`_vbasep21`）、HRR-IK（`_vbasep22`）、TH-IK/Ours（無版本後綴，即 `--preprocessor_version 19 --projector 27` 的預設輸出目錄名）。

> 舊版文件中出現過的 `SCAE`、`TPHC` 標籤對應的方法已從程式碼中移除，其結果目錄不會再被重新產生，比較時請勿沿用。
