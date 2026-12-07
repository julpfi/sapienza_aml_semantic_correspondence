# Edit-direction discovery for AML Part 2

Finds the implicit edit types hidden in unlabelled five-element folders (`S, Sp, T, MS, MT`), with no text labels. It does this in a diffusion latent space, checks the groups in CLIP space and trains a flow-matching editor that applies each discovered direction to a new target part.

## Layout

```
edit_directions/
  run_pipeline.py              # end-to-end CLI
  make_synthetic.py            # 99-folder sanity set with hidden edit types
  edit_directions/
    data.py                    # folder loader, canonical part crops, metric-exact masked_gray_crop
    encoders.py                # SD VAE latent codec, CLIP ViT-B/32, metric E formula
    align.py                   # latent edit field, entropic-OT S->T alignment, common editing vector
    cluster.py                 # spherical k-means, auto-k, CLIP cohesion, permutation null
    flow.py                    # cluster-conditioned conditional flow matching (rectified flow)
    viz.py                     # charts
    dataset_template.py        # copied to <out>/edit_direction_dataset.py
```

## Run on the real data

```bash
pip install -r requirements.txt
python run_pipeline.py --data-root /content/data/part2 --split train --out outputs/part2_train
```

On a Colab T4 this takes a few minutes. On a 2-core CPU it takes about 15 minutes for 99 folders, and decoding the five transfer variants is the slowest part.

Useful flags:

- `--cluster-space latent|clip|joint`: `latent` is the default. It keeps CLIP fully held out, so the cohesion numbers are a real test.
- `--k 8`: fixes the number of directions. By default it is chosen by cosine silhouette over `--k-min..--k-max`.
- `--vae stabilityai/sdxl-vae`: use any `AutoencoderKL`. 16-channel SD3/FLUX VAEs also work if you have access.
- `--ot-eps`, `--ot-pos`: entropic-OT temperature and spatial prior for the S to T alignment.
- `--flow-steps`, `--ode-steps`, `--guidance`: flow-matching training and sampling.

## Method

1. Canonical frames. S, S′ and T are cropped to a square box around their part masks, resized to 128 px and encoded with the SD VAE into latents of shape 4×16×16.
2. Source edit field. \(\Delta z_S = (z_{S'} - z_S)\odot m_S\). S′ equals S outside the part, so this field is the demonstrated edit.
3. Unsupervised latent alignment. An entropic OT plan \(P\) is computed between source-part and target-part latent tokens, using local 3×3 patch cosine cost plus a spatial prior, with mask marginals. The edit is moved onto the target by the barycentric map \(\Delta z_T = \Delta z_S P / \mathbf{1}^\top P\).
4. Common editing vector. For both frames the pipeline computes the per-channel shift, contrast gain, high-frequency energy change and the 4×4 layout of the edit. It averages the two frames and L2-normalises each block, giving a unit vector of 76 dimensions with the 4-channel VAE.
5. Directions. Spherical k-means runs on the common editing vectors. Each centroid is one discovered edit direction.
6. Cohesion in CLIP space. Using \(u_i = \Delta S_i/\lVert\Delta S_i\rVert\) with \(\Delta S = \phi(S'[M_S]) - \phi(S[M_S])\), which is the same crop and model as `part2/metric.py`, the pipeline reports per-cluster distance to the centroid, silhouette, the inter/intra ratio, Davies–Bouldin and a 1000-permutation null.
7. Flow-matching editor. \(v_\theta(z_t, t \mid z_0, m, c)\) is trained with \(z_t=(1-t)z_S+t z_{S'}\) and target \(z_{S'}-z_S\), where \(c\) is the direction centroid. For transfer, the ODE is integrated from \(z_T\) with the same \(c\), decoded and composited strictly inside \(M_T\), so B = 1. The result is scored with the metric's E term on a stratified held-out split.

## Outputs (`--out`)

| File | Content |
|---|---|
| `edit_directions.pt` | All latents, edit fields, edit vectors, CLIP deltas, labels, centroids, boxes, split |
| `edit_direction_dataset.py` | `EditDirectionDataset`, `DirectionBalancedSampler`, `collate`; run it on the `.pt` to inspect |
| `flow_editor.pt` | Flow-matching velocity network weights |
| `folder_assignments.csv` | One row per folder: direction, centroid cosine, CLIP silhouette, E per method |
| `metrics.json` | k sweep, cohesion, permutation test, E table, hidden-label ARI/NMI when available |
| `charts/*.png` | 11 charts (k selection, PCA in both spaces, cohesion, null, heatmap, exemplars, fields, loss, E, examples) |

```python
from edit_direction_dataset import EditDirectionDataset, DirectionBalancedSampler, collate
ds = EditDirectionDataset("outputs/part2_train/edit_directions.pt", split="train",
                          folders_root="/content/data/part2/train")   # optional raw images
dl = torch.utils.data.DataLoader(ds, batch_size=16, sampler=DirectionBalancedSampler(ds), collate_fn=collate)
```

## Course-rule note

The editor is a diffusion/flow model in the SD latent space and no text or LLM annotation is used. CLIP is used only for evaluation, and DINOv2 is not used.
