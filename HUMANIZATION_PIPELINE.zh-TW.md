# 人性化流程（HUMANIZATION PIPELINE）— 繁體中文版

> 本文為 `HUMANIZATION_PIPELINE.md`（正式版，英文）的繁體中文翻譯，內容應保持同步。若兩者有出入，以英文版為準。此文件取代已刪除的 `humanization_methods_formulation.md`、`humanization_pipeline_explanation.txt`、`scripts/HUMANIZATION_PIPELINE_OLD.md`。

## 一、總覽

本專案的目標是為下游的政策學習建構一套人性化示範資料流程。從成功的 LIBERO 示範出發，用 TH-IK 將手臂軌跡人性化，回放產生的動作以驗證任務是否仍能完成並收集觀測資料，同時評估任務成功率與人性化程度。核心設計目標是「在不犧牲任務有效性的前提下提升手臂動作的人性化程度」——人性化階段是模仿學習資料產生流程的前端，不是一個獨立的 IK 模組。

```text
原始 LIBERO 示範
    │
    ▼
TH-IK 人性化（preprocess_19 + projector_27）
    │
    ▼
回放 + collect_obs
    │
    ▼
評估成功率 + 人性化程度
    │
    ▼
人性化的關節控制資料集 → 提供給 openvla-oft_human 使用（見第七節）
```

## 二、TH-IK 公式

$$
\text{TH-IK} = \texttt{preprocess\_19} + \texttt{projector\_27}.
$$

**`preprocess_19`** 從物理層面的線索（夾爪狀態轉換、關節機構變化、物體移動片段）建構一個純量的關鍵階段訊號 $b_t \in [0,1]$（`approach_blend`），透過約束式時間平滑，讓關鍵峰值被保留同時整條曲線穩定。$b_t \approx 0$ 代表自由運動，$b_t \approx 1$ 代表接觸密集／任務關鍵動作。

**`projector_27`** 每一幀求解一次 SLSQP 問題：

$$
q_t^{\mathrm{TH}} = \arg\min_q H_t^{\mathrm{TH}}(q) \quad\text{s.t.}\quad x(q)=x_t^\star,\ \ \|\varepsilon_R(q)\| \le \delta_t.
$$

$H_t^{\mathrm{TH}}$ 包含 Soechting 手肘目標匹配、人類關節限制懲罰、時間連續性、朝原始示範的姿勢先驗。TCP 位置被精確保留（等式約束），姿態則被限制在隨時間變化的容差 $\delta_t$ 內。

**動態姿態硬化**：`projector_27` 透過 Hill 函數把 `approach_blend` 映射成 $\delta_t$：$\alpha_t = b_t^p/(b_t^p+\beta_0^p)$，$\delta_t = \delta_{\max}(1-\alpha_t)$。自由運動時 $\delta_t$ 大（有空間人性化）；接近接觸時 $\delta_t \to 0$（近乎硬性姿態保留）。這是本方法的核心貢獻：由任務階段估計驅動、動態排程的姿態約束，而非固定強度約束或單純的開關切換。

**為何不用兩階段 Jacobian／零空間 IK 求解器**（較舊的基準結構：先滿足 TCP 位置，再用零空間自由度做人性化）：因為 TH-IK 的姿態容差隨時間變化，可行集合逐幀改變，任務與人性化目標不再能乾淨分離。分解式的零空間更新無法在單一步驟中聯合決定 TCP 位置、隨時間變化的姿態容差、人性化程度、關節邊界、時間平滑性之間的權衡——這正是下方 Liu-IK、HRR-IK 兩個基準方法的作法，也是為何 TH-IK 改用 SLSQP 把目標函數與所有約束聯合求解的原因。

## 三、五種比較方法

`A_humanized_libero_suite.py` 純粹透過 `--preprocessor_version` 與 `--projector` 選擇方法：

| 方法 | `--preprocessor_version` | `--projector` | 檔案 |
|---|---|---|---|
| 原始示範 | — | — | `A_original_libero_suite.py`（無人性化） |
| Pure-IK | `base` | `23` | `A_preprocess_human_demo_base.py` + `A_elbow_projector_23.py` — 硬位置＋姿態 IK，**完全沒有人性化項**；用來衡量「原始 IK 解本身有多像人」的基準 |
| Liu-IK | `base` | `21` | `A_preprocess_human_demo_base.py` + `A_elbow_projector_21.py` — 硬位置＋姿態 IK，透過 Soechting 迴歸做 1 自由度手肘擺動搜尋（兩階段：先滿足任務，再挑像人的解） |
| HRR-IK | `base` | `22` | `A_preprocess_human_demo_base.py` + `A_elbow_projector_22.py` — 硬位置 IK，Jacobian 零空間投影下降，人類關節限制作為軟梯度 |
| **TH-IK（本研究方法）** | `19` | `27` | `A_preprocess_human_demo_19.py` + `A_elbow_projector_27.py` — 單次聯合 SLSQP 求解，詳見第二節 |

`A_preprocess_human_demo_base.py` 是三個基準方法共用、簡化過的骨幹（跳過關鍵階段偵測與偏差限幅，只做逐幀 projector 呼叫＋抖動最小化平滑）。

**建議啟動方式**：`bash A_run_humanized_ik.sh --method {original,pure-ik,liu-ik,hrr-ik,th-ik} --suite <suite>` 會自動代入上表對應的參數（完整用法見腳本自身開頭註解,包含 `--preprocess-args "..."` 可以再往下一層,觸及這支腳本沒有專屬 flag 的前處理／projector 內部參數）。精簡的指令與參數速查見 [`make humanized dataset command.md`](make%20humanized%20dataset%20command.md)。也可以直接呼叫：

```bash
python A_humanized_libero_suite.py --suite libero_10 \
  --preprocessor_version 19 --projector 27 \
  --replay_mode both --collect_obs --no_save_views --no_original_sim_npz \
  --max_reprocess_cycles 1 --max_replay_retries 3 --parallel 10
```

**輸出命名**：`A_humanized_libero_suite.py`（與各 suite 主控腳本）透過 `method_label(preprocessor_version, projector)` 自動把輸出目錄命名為 `result/humanized_npz/{suite}_humanized_{method}`——`pure-ik`、`liu-ik`、`hrr-ik`、`th-ik`（projector 28 則是 `th-ik-jacobian`），例如 `libero_10_humanized_th-ik`，取代舊的 `libero_10_humanized_v19p27`。消融實驗後綴（`_pd-...`/`_cs-...`，見第四節）會接在方法名稱後面，例如 `libero_10_humanized_th-ik_cs-cap`。沒有對應命名方法的組合（已淘汰的前處理／projector 版本）會退回舊的 `v{pv}p{proj}` 命名。這個命名方式也是 `openvla-oft_human/scripts/rebuild_libero_rlds_from_npz.sh` 的 `[method]` 參數所預期的格式——見 `openvla-oft_human/Humanized_training_pipeline.md`。

## 四、消融實驗

消融開關（`--phase_detect`、`--control_smooth`）只存在於 `A_preprocess_human_demo_20.py`——功能上是 `preprocess_19` 加上這兩個 CLI 開關，不是另一套演算法。

| 消融實驗 | 觸發方式 | 分析檔案 |
|---|---|---|
| 關鍵訊號偵測（gripper／object／articulation） | `--preprocessor_version 20 --projector 27 --phase_detect gripper object articulation`（任意子集） | 無專屬腳本；透過 `analysis/A_compare_human_likeness.py` 比較 `*_pd-*` 結果目錄 |
| 控制器追蹤（delta cap／smoothing） | `--preprocessor_version 20 --projector 27 --control_smooth cap smooth`（任意子集，`--no_control_smooth` 兩者皆關） | `analysis/A_controller_track_analyze.py`（硬編 `none`/`cap`/`smooth`/`cap_smooth` 比較） |
| SLSQP vs. Jacobian 求解器 | `--preprocessor_version 20 --projector 28`（取代 `27`；目標函數／容差排程相同，改用迭代阻尼偽逆 Jacobian IK 而非單次聯合 SLSQP） | `analysis/A_critical_phase_comparison.py` + `analysis/A_critical_phase_report_table.py`；`analysis/A_slsqp_itermax.py` 另外分析 projector 27 的求解器迭代次數 |

**建議啟動方式**：`bash A_run_humanized_ik.sh --method ablation --suite <suite> --ablation {critical-signal,controller-tracking,slsqp} [--phase-detect "..."] [--control-smooth "..."]`。

## 五、流程檔案

| 階段 | 檔案 | 角色 |
|---|---|---|
| Suite 層級調度 | `A_humanized_libero_suite.py` | 若 `--suite` 有對應的專屬腳本就分派過去——**目前 5 個 suite（`libero_10/90/goal/object/spatial`）全部都有**，所以這是永遠會走的路徑。只有在某 suite 沒有專屬腳本時才會退回 `helpers/A_run_batch_demo.py` → `helpers/A_run_pipeline.py`，但目前所有合法的 `--suite` 值都不會觸發這條退回路徑——這也是為什麼這兩個檔案現在放在 `scripts/helpers/` 而不是頂層。 |
| 各 suite 主控腳本 | `A_humanized_libero_10.py`、`A_humanized_libero_90.py`、`A_humanized_libero_generic.py`（＋薄包裝 `A_humanized_libero_{goal,object,spatial}.py`） | 直接對每個 demo subprocess 呼叫前處理腳本、`A_libero_joint_replay.py`、`A_human_likeness_evaluate.py`——實際的前處理／回放／評估都在這裡發生。 |
| 模擬回放 | `A_libero_joint_replay.py` | 回放（人性化或原始的）關節軌跡，寫出 `humanized_sim.npz`／`original_sim.npz`；加 `--collect_obs` 時也存訓練用的觀測—動作資料流。 |
| 人性化程度評分 | `A_human_likeness_evaluate.py` | 從 `humanized.npz`（＋可選 `humanized_sim.npz`）算出 `HJL`、`MJE`、`SOAq`、`SOAx`、`EEA` 及 `UNIFIED`/`UNIFIED_noMJE`。 |
| 比較影片 | `A_compare_video.py` | 由各 suite 主控腳本呼叫，產生原始 vs 人性化的並排比較影片。 |

## 六、`scripts/` 目錄結構

- **`scripts/`**（頂層）— 第三～五節提到的檔案：主動生成流程，會被自動呼叫。
- **`scripts/analysis/`** — 比較／報表／消融分析工具，生成完成後手動執行（`A_compare_human_likeness.py`、`A_3line_table.py`、`A_critical_phase_comparison.py`、`A_critical_phase_report_table.py`、`A_controller_track_analyze.py`、`A_slsqp_itermax.py`、`A_projector28_orientation_activation.py`、`A_find_demo.py`、`A_soechting_arm_video.py`、`A_replay_demonstration.py`、`A_libero_sim_view.py`、`A_human_joint_snapshot.py`）。
- **`scripts/helpers/`** — 不在主呼叫鏈中的重試／監控／報表工具（`A_task_eval_summary.py`、`A_thesis_gap_plots.py`、`A_rerun_missing_humanized_npz.py`、`A_retry_orig_failed.py`、`A_monitor_libero90_retry.py`、`A_cycle_test_orig.py`、`A_compare_cycle_tests.py`、`A_rollout_human_likeness.py`、兩個平行啟動腳本、`A_run_batch_demo.py`／`A_run_pipeline.py`——無法觸發的 suite.py 退回路徑，見第五節），以及參數／任務筆記（`.txt`）。
- **`scripts/backup/`** — 已淘汰的前處理／projector 版本（14–18、16–20/24–26），保留供結果重現。
- **`scripts/backup/diagnosis/`** — 沒有被 pipeline 其他部分呼叫的獨立診斷工具。

## 七、輸出

本流程的最終產出是每個任務、每種方法、每種消融設定的 `humanized.npz`／`humanized_sim.npz`（關節軌跡、夾爪指令、回放觀測、人性化分數）。這批人性化資料集是 `openvla-oft_human` repo 的**輸入**，在那邊被轉成 RLDS 格式，用來微調與評估關節控制版本的 OpenVLA-OFT 政策——該側流程請見 `openvla-oft_human/Humanized_training_pipeline.md`。
