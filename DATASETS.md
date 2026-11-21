# DATASETS.md — Data sources and licenses

**Rule:** every dataset used by this project must be listed here before any code
reads from it. If a license is unclear, stop and ask the human before proceeding.

---

## Decision model training data

| Name | Source | License | Status |
|---|---|---|---|
| Synthetic grow-cycle simulator | `decision/sim_data.py` (this repo) | N/A – generated | In use. Clearly labelled SYNTHETIC everywhere. No real plant data. |

**Planned (not yet fetched):**

| Name | Intended use | Licence check needed |
|---|---|---|
| Own tower logs (`logs.csv`) | Real training data for the decision model | N/A – own data |
| Wageningen Autonomous Greenhouse Challenge | Climate and crop log study | Must verify: which crops, open licence? Ask human before download. |

---

## Vision model training data

| Name | Source | License | Status |
|---|---|---|---|
| PlantVillage (tomato subset) | [Mendeley Data](https://data.mendeley.com/datasets/tywbtsjrjv/1) / [GitHub](https://github.com/spMohanty/PlantVillage-Dataset) | To be confirmed by the user on the download page | **Downloaded 2026-10-28.** Trained in Colab (T4 GPU). 10 tomato classes (14,532 train / 3,628 val images). Results in `results/vision/`. Same-source split upper bound. |
| PlantDoc | [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset) | Research / non-commercial only | **Check before commercial use.** Planned for domain-shift testing; not yet downloaded. |

**Attribution (PlantVillage):**
> Hughes, D.P. and Salathé, M. (2016). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*. CC BY 4.0.

**Attribution (PlantDoc):**
> Singh, D. et al. (2020). PlantDoc: A Dataset for Visual Plant Disease Detection. *CODS-COMAD 2020*. Check repo licence for commercial use restrictions.

---

## Notes

- Never use a dataset whose licence is unclear without explicit human approval.
- Record the date of download and the commit/version of the source.
- Split by **plant or date**, never randomly across frames of the same plant (spec §9).
- PlantVillage has multiple photos of the same leaf; report both intra-split accuracy and domain-shift accuracy on a separate folder.
