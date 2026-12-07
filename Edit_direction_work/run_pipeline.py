"""Discover implicit edit directions across unlabelled five-element folders.

    python run_pipeline.py --data-root /path/to/part2_data --split train --out outputs/run1

Stages
    1. Load folders (S, S', T, M_S, M_T); build canonical square part crops.
    2. Encode crops into the diffusion VAE latent space.
    3. Per folder: latent edit field dz_S, entropic-OT alignment onto the target part, and a
       label-free common editing vector.
    4. Spherical k-means over the common editing vectors, k chosen by cosine silhouette.
    5. Cohesion of the discovered directions measured independently in CLIP ViT-B/32 space
       (dS = e(S'[M_S]) - e(S[M_S])), with a permutation null.
    6. Cluster-conditioned flow matching in latent space; transfer to T on a held-out split and
       score with the competition's CLIP edit term E.
    7. Export edit_directions.pt, a PyTorch dataset script, CSV/JSON tables and charts.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
from AML_part_2.Edit_direction_pipeline.edit_directions import align, cluster, flow
import torch

from AML_part_2.Edit_direction_pipeline.edit_directions import viz
from AML_part_2.Edit_direction_pipeline.edit_directions.data import (Part2Folders, crop_canonical, downsample_mask, mask_box,
                                  masked_gray_crop, paste_canonical, to_pil)
from AML_part_2.Edit_direction_pipeline.edit_directions.encoders import (CLIP_ID, VAE_ID, ClipImageEncoder, LatentCodec,
                                      clip_edit_score, resolve_device)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default=None, help="sub-folder such as 'train'; omit if folders are directly under data-root")
    ap.add_argument("--out", default="outputs/edit_directions")
    ap.add_argument("--vae", default=VAE_ID)
    ap.add_argument("--clip", default=CLIP_ID)
    ap.add_argument("--canon", type=int, default=128, help="canonical crop size (latent = canon/8)")
    ap.add_argument("--k", type=int, default=None, help="fix the number of directions (default: auto)")
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--cluster-space", choices=["latent", "clip", "joint"], default="latent",
                    help="'latent' keeps CLIP fully held out for evaluation")
    ap.add_argument("--ot-eps", type=float, default=0.05)
    ap.add_argument("--ot-pos", type=float, default=2.0)
    ap.add_argument("--holdout-frac", type=float, default=0.2)
    ap.add_argument("--flow-steps", type=int, default=3000)
    ap.add_argument("--ode-steps", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--hidden-labels", default=None, help="optional JSON {folder_id: type} for sanity checks only")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def stratified_holdout(labels: np.ndarray, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    split = np.zeros(len(labels), dtype=np.int64)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        n_h = int(round(frac * len(idx)))
        if len(idx) >= 3 and n_h > 0:
            split[rng.choice(idx, n_h, replace=False)] = 1
    return split


def main() -> None:
    a = parse()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    dev = resolve_device(a.device)
    log(f"device = {dev}")

    # 1. folders and canonical crops ---------------------------------------------------------
    ds = Part2Folders(a.data_root, a.split, strict=False)
    N = len(ds)
    log(f"{N} folders found")
    items = [ds[i] for i in range(N)]
    ids = [it["id"] for it in items]
    boxes_s = [mask_box(it["MS"]) for it in items]
    boxes_t = [mask_box(it["MT"]) for it in items]
    cS = torch.stack([crop_canonical(it["S"], b, a.canon) for it, b in zip(items, boxes_s)])
    cSp = torch.stack([crop_canonical(it["Sp"], b, a.canon) for it, b in zip(items, boxes_s)])
    cT = torch.stack([crop_canonical(it["T"], b, a.canon) for it, b in zip(items, boxes_t)])
    cMS = torch.stack([crop_canonical(it["MS"], b, a.canon, is_mask=True) for it, b in zip(items, boxes_s)])
    cMT = torch.stack([crop_canonical(it["MT"], b, a.canon, is_mask=True) for it, b in zip(items, boxes_t)])

    # 2. diffusion latents ---------------------------------------------------------------------
    codec = LatentCodec(a.vae, dev)
    log(f"encoding {3 * N} crops with {a.vae}")
    zS, zSp, zT = codec.encode(cS), codec.encode(cSp), codec.encode(cT)
    hw = zS.shape[-2:]
    mS = torch.stack([downsample_mask(m, hw) for m in cMS])
    mT = torch.stack([downsample_mask(m, hw) for m in cMT])

    # 3. alignment + common editing vectors -----------------------------------------------------
    log("aligning source edits onto target parts (entropic OT) and extracting edit vectors")
    dzS = (zSp - zS) * mS
    dzT, vecs, consist = [], [], []
    for i in range(N):
        d_t, _ = align.transport_edit(zS[i], zT[i], dzS[i], mS[i, 0], mT[i, 0], eps=a.ot_eps, lam_pos=a.ot_pos)
        dzT.append(d_t)
        ds_src = align.edit_descriptor(zS[i], zSp[i], mS[i])
        ds_tgt = align.edit_descriptor(zT[i], zT[i] + d_t, mT[i])
        vecs.append(align.common_edit_vector(ds_src, ds_tgt))
        consist.append(align.alignment_consistency(dzS[i], d_t, mS[i], mT[i]))
    dzT = torch.stack(dzT)
    edit_vec = torch.stack(vecs)
    consist = np.array(consist)

    # 5a. CLIP source deltas (evaluation space) -------------------------------------------------
    clip = ClipImageEncoder(a.clip, dev)
    log("computing CLIP dS for every folder")
    embS = clip.embed([masked_gray_crop(it["S"], it["MS"]) for it in items])
    embSp = clip.embed([masked_gray_crop(it["Sp"], it["MS"]) for it in items])
    dS = embSp - embS
    uS = dS / dS.norm(dim=1, keepdim=True).clamp_min(1e-8)

    # 4. clustering -----------------------------------------------------------------------------
    feats = {"latent": edit_vec, "clip": uS,
             "joint": torch.cat([edit_vec, uS], 1) / np.sqrt(2)}[a.cluster_space]
    k_range = list(range(a.k_min, min(a.k_max, N - 1) + 1))
    best_k, table = cluster.select_k(feats, k_range, seed=a.seed)
    k = a.k or best_k
    clip_sil = {}
    for kk in k_range:
        lab_kk, _, _ = cluster.spherical_kmeans(feats, kk, seed=a.seed)
        clip_sil[kk] = cluster.clip_cohesion(uS, lab_kk)["silhouette_cosine"]
    labels_t, cent, _ = cluster.spherical_kmeans(feats, k, seed=a.seed)
    # renumber directions by size (D0 = largest)
    order = torch.bincount(labels_t, minlength=k).argsort(descending=True)
    remap = torch.empty_like(order)
    remap[order] = torch.arange(k)
    labels_t = remap[labels_t]
    labels = labels_t.numpy()
    log(f"k = {k} (auto-selected {best_k}); sizes = {np.bincount(labels).tolist()}")

    cent_lat = torch.stack([torch.nn.functional.normalize(edit_vec[labels_t == c].mean(0), dim=0) for c in range(k)])
    score = (edit_vec * cent_lat[labels_t]).sum(1).numpy()
    fields = torch.stack([dzS[labels_t == c].mean(0) for c in range(k)])
    shift_k = torch.stack([((dzS[labels_t == c]).sum((2, 3)) / mS[labels_t == c].sum((2, 3)).clamp_min(1e-6)).mean(0)
                           for c in range(k)])  # mean per-channel latent shift of each direction

    # 5b. cohesion ------------------------------------------------------------------------------
    coh = cluster.clip_cohesion(uS, labels_t)
    null = cluster.permutation_null(uS, labels_t, n_perm=a.n_perm, seed=a.seed)
    log(f"CLIP cohesion: intra = {coh['weighted_intra_dist']:.3f}, null = {null['null_mean']:.3f}, "
        f"z = {null['z_score']:.1f}, p = {null['p_value']:.4f}, silhouette = {coh['silhouette_cosine']:.3f}")
    agreement = None
    if a.hidden_labels and Path(a.hidden_labels).is_file():
        hidden = json.loads(Path(a.hidden_labels).read_text())
        names = sorted(set(hidden.values()))
        truth = np.array([names.index(hidden[i]) for i in ids])
        agreement = cluster.external_agreement(labels, truth)
        agreement["contingency"] = {n: np.bincount(labels[truth == j], minlength=k).tolist() for j, n in enumerate(names)}
        log(f"agreement with hidden types: ARI = {agreement['ARI']:.3f}, NMI = {agreement['NMI']:.3f}")

    # 6. flow matching + transfer -----------------------------------------------------------------
    split = stratified_holdout(labels, a.holdout_frac, a.seed)
    tr = torch.from_numpy(split == 0)
    log(f"training flow matching on {int(tr.sum())} folders, {int((~tr).sum())} held out")
    res = flow.train_flow(zS[tr], zSp[tr], mS[tr], cent_lat[labels_t[tr]], steps=a.flow_steps,
                          seed=a.seed, device=str(dev))
    net = res["model"]
    z_flow = flow.apply_flow(net, zT, mT, cent_lat[labels_t], steps=a.ode_steps, guidance=a.guidance)
    candidates = {
        "VAE recon": zT,
        "Naive dz_S": zT + dzS,
        "OT-aligned dz": zT + dzT,
        "Direction shift": zT + shift_k[labels_t][:, :, None, None] * mT,
        "Flow (direction)": z_flow,
    }
    log("decoding transfers and scoring with the CLIP edit term")
    embT = clip.embed([masked_gray_crop(it["T"], it["MT"]) for it in items])
    E, preview = {}, {}
    for name, z in candidates.items():
        dec = codec.decode(z)
        full = [paste_canonical(it["T"], dec[i], boxes_t[i], it["MT"]) for i, it in enumerate(items)]
        embP = clip.embed([masked_gray_crop(f, it["MT"]) for f, it in zip(full, items)])
        E[name] = clip_edit_score(dS, embP - embT).numpy()
        preview[name] = full
    hold = split == 1
    e_table = {n: {"all": float(v.mean()), "train": float(v[~hold].mean()),
                   "holdout": float(v[hold].mean()) if hold.any() else float("nan")} for n, v in E.items()}
    for n, v in e_table.items():
        log(f"  E[{n:>16}]  all {v['all']:.3f}  train {v['train']:.3f}  holdout {v['holdout']:.3f}")

    # 7. export -----------------------------------------------------------------------------------
    log("writing artifacts")
    half = torch.float16
    blob = {
        "meta": {"num_folders": N, "num_directions": k, "auto_k": best_k, "cluster_space": a.cluster_space,
                 "vae": a.vae, "clip": a.clip, "canonical_size": a.canon, "latent_shape": list(zS.shape[1:]),
                 "vae_scaling_factor": codec.scale, "ot_eps": a.ot_eps, "ot_pos": a.ot_pos,
                 "edit_vec_blocks": list(align.BLOCK_WEIGHTS), "created": time.strftime("%Y-%m-%d %H:%M:%S")},
        "ids": ids, "labels": labels_t, "split": torch.from_numpy(split),
        "boxes_S": torch.tensor([b.as_list() for b in boxes_s]), "boxes_T": torch.tensor([b.as_list() for b in boxes_t]),
        "z_S": zS.to(half), "z_Sp": zSp.to(half), "z_T": zT.to(half), "m_S": mS.to(half), "m_T": mT.to(half),
        "dz_S": dzS.to(half), "dz_T_aligned": dzT.to(half), "edit_vec": edit_vec, "clip_delta_S": dS,
        "cluster_score": torch.from_numpy(score), "alignment_consistency": torch.from_numpy(consist),
        "centroids_latent": cent_lat, "centroids_clip": coh["centroids"], "direction_fields": fields,
        "direction_shift": shift_k,
    }
    torch.save(blob, out / "edit_directions.pt")
    torch.save(net.state_dict(), out / "flow_editor.pt")
    shutil.copy(Path(__file__).parent / "edit_directions" / "dataset_template.py", out / "edit_direction_dataset.py")

    with open(out / "folder_assignments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "direction", "centroid_cosine", "clip_silhouette", "alignment_consistency",
                    "split"] + [f"E_{n}" for n in E])
        for i in range(N):
            w.writerow([ids[i], int(labels[i]), f"{score[i]:.4f}", f"{coh['silhouette_samples'][i]:.4f}",
                        f"{consist[i]:.4f}", "holdout" if split[i] else "train"] + [f"{E[n][i]:.4f}" for n in E])

    metrics = {
        "k": k, "auto_k": best_k, "k_selection": table, "clip_silhouette_by_k": clip_sil,
        "cohesion": {kk: v for kk, v in coh.items() if kk not in ("centroids", "silhouette_samples")},
        "permutation_null": {kk: v for kk, v in null.items() if kk != "null"},
        "alignment_consistency_mean": float(consist.mean()),
        "edit_score_E": e_table, "hidden_label_agreement": agreement,
        "flow_final_loss": res["history"][-1]["ema_loss"],
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    ch = out / "charts"
    viz.k_selection(table, clip_sil, k, ch / "01_k_selection.png")
    viz.embedding_2d(edit_vec, labels, "Common editing vectors (PCA), coloured by direction", ch / "02_latent_edit_vectors_pca.png")
    viz.embedding_2d(uS, labels, "CLIP edit directions dS (PCA), same colours", ch / "03_clip_directions_pca.png")
    viz.cohesion_bars(coh["per_cluster"], null["null_mean"], ch / "04_cluster_cohesion.png")
    viz.null_histogram(null["null"], null["observed"], ch / "05_cohesion_vs_null.png")
    viz.similarity_heatmap(dS, labels, ch / "06_clip_similarity_heatmap.png")
    viz.exemplar_grid(cS, cSp, labels, score, ch / "07_direction_exemplars.png")
    viz.direction_fields(fields, ch / "08_direction_latent_fields.png")
    viz.flow_loss(res["history"], ch / "09_flow_matching_loss.png")
    viz.transfer_scores({n: v[hold] if hold.any() else v for n, v in E.items()}, ch / "10_transfer_edit_scores.png",
                        "CLIP edit score E on held-out folders")
    hidx = np.where(hold)[0][:5] if hold.any() else np.arange(min(5, N))
    rows = [{"S": items[i]["S"], "S'": items[i]["Sp"], "T": items[i]["T"],
             "OT-aligned": preview["OT-aligned dz"][i], "Flow": preview["Flow (direction)"][i]} for i in hidx]
    viz.transfer_examples(rows, ch / "11_transfer_examples.png")
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
