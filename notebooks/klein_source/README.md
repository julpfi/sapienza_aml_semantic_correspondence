# FLUX.2 Klein 4B: metric-aware candidate selector

Run [the self-contained notebook](../klein_metric_aware_selector.ipynb) in Kaggle with the Part 2 competition attached, internet enabled and two T4 GPUs. The Python files here are a readable snapshot of its embedded code, not imports from the repository root. Editing this snapshot does not change the notebook.

For the standalone run (Option B), leave `SOURCES = {}` and `GENERATE = 'AUTO'`. The notebook generates guided crop and full-frame candidates and ranks them using a proxy for the competition metric. Set `PILOT = True` for a four-example audit without a submission.

With `PILOT = False`, the full run exports `submission.csv` and `selector_audit.zip`. It does not submit to Kaggle. With existing predictions in `SOURCES`, AUTO ranks those instead of running Klein.
