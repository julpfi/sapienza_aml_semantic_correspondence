# Graph Report - advance  (2026-12-13)

## Corpus Check
- 59 files · ~63,506 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 11 file(s) not represented in the graph (top: .ipynb 5, (none) 4, .example 1)

## Summary
- 897 nodes · 2120 edges · 50 communities (28 shown, 22 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 56 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Coordinate Mapping Utils
- Test Harness Imports
- Image Transforms
- Query Dataset Loading
- Project Docs And Decisions
- LoRA EMA Checks
- Dataset Readers
- Run Entry Point
- Part2 Metric And Submission
- Latent Diff Editor
- Part2 Localizer
- SD Fusion Checks
- Paired Run Comparison
- Edit Transfer Strategies
- Part2 Edit Driver
- Part2 Evaluator CLIP LPIPS
- VLM Input Crops
- Ensemble Model
- Training Schedule Helpers
- Masked FlowEdit
- Model Package Modules
- IP-Adapter And Lab Transfer
- DINO Backbone
- Correspondence Model
- Validation Splits
- SD Feature Extractor
- PCK Metrics
- DINO Extractor Part2
- Hyper Bottleneck Norm
- Fusion Bottleneck
- Feature Store Cache
- Mask Morphology Heuristics
- Qwen Image Edit
- W&B Diagnostics Plots
- FLUX Kontext Editor
- VLM Edit Describer
- Cross Image Transform
- Error Type Geometry
- Environment Spec
- W&B Init
- FLUX Fill Redux
- SD Stop Forward
- Background Score
- Transforms Doc Node
- Loss Chart Doc
- Checkpoint Doc

## God Nodes (most connected - your core abstractions)
1. `train()` - 44 edges
2. `get_config()` - 28 edges
3. `run_edit_pass()` - 25 edges
4. `main()` - 23 edges
5. `main()` - 19 edges
6. `Part2Evaluator` - 18 edges
7. `build_dataset()` - 17 edges
8. `clean_source_mask()` - 17 edges
9. `dilate_mask()` - 17 edges
10. `CorrespondenceModel` - 17 edges

## Surprising Connections (you probably didn't know these)
- `Stable Diffusion 2.1 features (DIFT recipe, frozen UNet up-block 1)` --conceptually_related_to--> `SD3.5-Medium masked FlowEdit backend`  [AMBIGUOUS]
  docs/PLAN.md → part2/results.md
- `Part 2 score s = 0.30 L + 0.50 E + 0.20 B` --semantically_similar_to--> `Semantic edit score cos(dS, dT) x magnitude factor (CLIP ViT-B/32)`  [INFERRED] [semantically similar]
  part2/results.md → docs/visual-edit-transfer-strategies.md
- `Strict pixel compositing inside MT_pred (B 0.96-1.00)` --semantically_similar_to--> `Compositing original T pixels outside predicted mask`  [INFERRED] [semantically similar]
  part2/results.md → docs/visual-edit-transfer-strategies.md
- `train()` --uses--> `QueryDataset`  [INFERRED]
  src/train.py → data/datasets.py
- `train()` --indirect_call--> `collate_samples()`  [INFERRED]
  src/train.py → data/datasets.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **v3 additions on branch sd (pair batch, hard negatives, LoRA, EMA, SD fusion)** — docs_plan_pair_batched_training, docs_plan_hard_negatives, docs_plan_lora, docs_plan_ema, docs_plan_sd_features, docs_plan_fusion_adapter [EXTRACTED 1.00]
- **Five edit-transfer strategies** — docs_visual_edit_transfer_strategies_strategy_1_analytic, docs_visual_edit_transfer_strategies_strategy_2_analogy_inpainting, docs_visual_edit_transfer_strategies_strategy_3_text_bridge, docs_visual_edit_transfer_strategies_strategy_4_latent_diff, docs_visual_edit_transfer_strategies_strategy_5_hybrid [EXTRACTED 1.00]
- **Part 2 editing backends benchmarked** — part2_results_sd35_flowedit, part2_results_ip_adapter_sdxl, part2_results_visualcloze, part2_results_flux_kontext, part2_results_flux_fill_redux, part2_results_qwen_image_edit, part2_results_qwen_latent_diff [EXTRACTED 1.00]

## Communities (50 total, 22 thin omitted)

### Community 0 - "Coordinate Mapping Utils"
Cohesion: 0.05
Nodes (36): to_original(), to_resized(), _sinusoidal_2d(), _cell_distances(), hard_negative_cells(), matching_loss(), pair_matching_loss(), _pos_radius() (+28 more)

### Community 1 - "Test Harness Imports"
Cohesion: 0.06
Nodes (24): check(), main(), install(), load_colab_secrets(), main(), mount_drive(), pip_requirements(), pull() (+16 more)

### Community 2 - "Image Transforms"
Cohesion: 0.08
Nodes (21): clip_point(), flip_points(), flip_sample(), preprocess_image(), main(), _augment_image(), augment_pair(), augment_sample() (+13 more)

### Community 3 - "Query Dataset Loading"
Cohesion: 0.08
Nodes (21): collate_samples(), _open_rgb(), QueryDataset, base_cfg(), cell_xy(), check_augment_pair(), run(), check_hard_negatives() (+13 more)

### Community 4 - "Project Docs And Decisions"
Cohesion: 0.06
Nodes (26): csv_columns mapping (id, pair_id, source/target image, target_points, scale, category), Data folder (dataset code + raw data), Lang notebook (reference pipeline), QueryDataset (one CSV row = one query), Decisions log, sd2-community/stable-diffusion-2-1 mirror (pinned), Proposed agent team (lead, trainer, lora-ema, sd-fusion, tools-docs, reviewer), scripts/compare_runs.py paired bootstrap comparison (+18 more)

### Community 5 - "LoRA EMA Checks"
Cohesion: 0.10
Nodes (11): check(), main(), make_cfg(), raises(), randomise_B(), wrap_once(), apply_lora(), lora_parameters() (+3 more)

### Community 6 - "Dataset Readers"
Cohesion: 0.13
Nodes (9): build_dataset(), load_pair_source_xy(), read_queries(), data_path(), evaluate(), validation_loss(), official_score(), format_xy() (+1 more)

### Community 7 - "Run Entry Point"
Cohesion: 0.12
Nodes (15): _apply_cli_overrides(), load_config(), main(), parse_args(), preflight(), detect_runtime(), resolve_paths(), check_submission() (+7 more)

### Community 8 - "Part2 Metric And Submission"
Cohesion: 0.13
Nodes (12): build_submission(), decode_png(), _default_data_dir(), encode_png(), list_examples(), load_example(), load_mask(), load_rgb() (+4 more)

### Community 9 - "Latent Diff Editor"
Cohesion: 0.12
Nodes (7): affine_sampling_grid(), bbox_in_box_normalized(), LatentDiffEditor, LatentDiffState, mask_bbox(), soft_mask_in_box(), square_box()

### Community 10 - "Part2 Localizer"
Cohesion: 0.12
Nodes (14): _resolve_preset_ids(), connected_components(), _default_data_dir(), filter_prob_components(), LocalizationResult, main(), Part2Localizer, run_localize() (+6 more)

### Community 11 - "SD Fusion Checks"
Cohesion: 0.12
Nodes (13): load_trained_weights(), check(), head_model_class(), main(), make_cfg(), _rng_state(), save_last(), checkpoint_path() (+5 more)

### Community 12 - "Paired Run Comparison"
Cohesion: 0.13
Nodes (13): check_runs(), compare(), CompareError, fake_frame(), load_side(), main(), make_fake_run(), _message_has() (+5 more)

### Community 13 - "Edit Transfer Strategies"
Cohesion: 0.09
Nodes (13): One-shot visual edit transfer strategies, Semantic edit score cos(dS, dT) x magnitude factor (CLIP ViT-B/32), bench16 controlled benchmark (16 train examples), Competition rules (diffusion only, no LLM annotation of T, no external data), FLUX.1-Fill + Redux v1/v2/v3 (LB 0.53327), FLUX.1-Kontext-dev backend, IP-Adapter-Plus + SDXL-Inpaint backend, Part 2: experiments, results and lessons learned (+5 more)

### Community 14 - "Part2 Edit Driver"
Cohesion: 0.14
Nodes (10): _add_half_split_metrics(), _default_data_dir(), _load_loc_prediction(), main(), run_edit_pass(), run_ensemble_pass(), run_prompt_pass(), _score_candidates_robust() (+2 more)

### Community 15 - "Part2 Evaluator CLIP LPIPS"
Cohesion: 0.19
Nodes (3): clip_edit_score_from_deltas(), masked_gray_crop(), Part2Evaluator

### Community 16 - "VLM Input Crops"
Cohesion: 0.17
Nodes (4): make_vlm_inputs(), _masked_context_crop(), _tight_crop_square(), _VisualClozeEditor

### Community 18 - "Training Schedule Helpers"
Cohesion: 0.12
Nodes (9): augmentation_enabled(), averaged_weights(), effective_batch_for(), loss_temperature_at(), plan_updates(), _set_rng_state(), train(), updates_in_epochs() (+1 more)

### Community 20 - "Model Package Modules"
Cohesion: 0.17
Nodes (3): resolved_device(), build_model(), _load()

### Community 21 - "IP-Adapter And Lab Transfer"
Cohesion: 0.18
Nodes (5): _IpAdapterInpaintEditor, lab_color_transfer_candidate(), _lab_to_rgb_approx(), _rgb_to_lab_approx(), smart_reference_crop()

### Community 24 - "Validation Splits"
Cohesion: 0.20
Nodes (6): disjoint_folds_path(), load_disjoint_folds(), load_val_pair_ids(), make_disjoint_folds(), make_val_pair_ids(), split_path()

### Community 26 - "PCK Metrics"
Cohesion: 0.23
Nodes (3): confidence_interval(), is_correct(), PCKMeter

### Community 28 - "Hyper Bottleneck Norm"
Cohesion: 0.17
Nodes (3): _HyperBottleneck, _LayerNorm2d, SDHyperfeatureAdapter

### Community 29 - "Fusion Bottleneck"
Cohesion: 0.18
Nodes (3): _Bottleneck, Fusion, ProjectionHead

### Community 31 - "Mask Morphology Heuristics"
Cohesion: 0.25
Nodes (4): _draw_mask_outline(), _erode_mask(), is_pixel_removal_candidate(), dilate_mask()

### Community 33 - "W&B Diagnostics Plots"
Cohesion: 0.29
Nodes (3): log_evaluation(), plot_worst_predictions(), _thumbnail()

### Community 37 - "Error Type Geometry"
Cohesion: 0.33
Nodes (3): edge_distance(), normalized_distance(), target_group()

### Community 38 - "Environment Spec"
Cohesion: 0.40
Nodes (4): channels, dependencies, pip, name

## Ambiguous Edges - Review These
- `Stable Diffusion 2.1 features (DIFT recipe, frozen UNet up-block 1)` → `SD3.5-Medium masked FlowEdit backend`  [AMBIGUOUS]
  part2/results.md · relation: conceptually_related_to

## Knowledge Gaps
- **18 isolated node(s):** `colab/run.ipynb thin Colab runner`, `Checkpoints last.pt / best.pt and W&B artifact <run_id>-best`, `Frozen DINOv2 baseline (val PCK 41.1)`, `Data folder (dataset code + raw data)`, `QueryDataset (one CSV row = one query)` (+13 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 372 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **22 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `get_config()` connect `Test Harness Imports` to `Image Transforms`, `Query Dataset Loading`, `LoRA EMA Checks`, `Run Entry Point`, `Part2 Metric And Submission`, `Part2 Localizer`, `SD Fusion Checks`, `Paired Run Comparison`, `Part2 Edit Driver`?**
  _High betweenness centrality (0.055) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `train()` (e.g. with `collate_samples()` and `QueryDataset`) actually correct?**
  _`train()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `colab/run.ipynb thin Colab runner`, `Checkpoints last.pt / best.pt and W&B artifact <run_id>-best`, `Frozen DINOv2 baseline (val PCK 41.1)` to the rest of the system?**
  _18 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Coordinate Mapping Utils` be split into smaller, more focused modules?**
  _Cohesion score 0.05052125100240577 - nodes in this community are weakly interconnected._
- **Why does `train()` connect `Training Schedule Helpers` to `Coordinate Mapping Utils`, `W&B Diagnostics Plots`, `Image Transforms`, `Query Dataset Loading`, `Error Type Geometry`, `Dataset Readers`, `Run Entry Point`, `LoRA EMA Checks`, `W&B Init`, `SD Fusion Checks`, `Feature Store Cache`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **Should `Test Harness Imports` be split into smaller, more focused modules?**
  _Cohesion score 0.06327683615819209 - nodes in this community are weakly interconnected._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Stable Diffusion 2.1 features (DIFT recipe, frozen UNet up-block 1)` and `SD3.5-Medium masked FlowEdit backend`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._