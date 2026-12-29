# From Synthetic Noise to Real Clouds: Predictive Uncertainty and Ensemble Reliability in Land-Cover Transition Monitoring

Code, results and figures for the paper by Srinivas Vulli, Zhenyu Huang and Ming Liu.

The study trains a temporal U-Net on Sentinel-1/2 time series and asks whether heteroscedastic modelling, deep ensembles and uncertainty-based ranking make land-cover transition maps more reliable under synthetic noise, synthetic clouds and real clouds.

## What is here

| Path | Content |
|---|---|
| `notebooks/01_data_preparation_and_training.ipynb` | builds the inputs and trains the 50 models |
| `notebooks/02_evaluation_and_figures.ipynb` | every evaluation, results table and figure |
| `figures/` | all figures (PNG and PDF) and results tables (CSV), as the evaluation notebook wrote them |
| `results/results.zip` | main evaluation: 120 files `{arm}_r{repeat}_{condition}.json` (4 arms × 5 repeats × 6 conditions) |
| `results/results_extra.zip` | MC dropout, per-site metrics, transition-level selective prediction (140 files) |
| `results/results_calib_v2.zip` | calibration and labelled real clouds, cloud mask v2 (45 files) |
| `results/results_dose_v2.zip` | cloud-cover analysis, cloud mask v2 (20 files) |
| `results/results_calib.zip`, `results/results_dose.zip` | the same with cloud mask v1 (sensitivity analysis, Section 3.4) |
| `tools/paper_tests.py` | per-site tests and Holm corrections in the form used in the paper |

**Software:** Python 3.13, PyTorch 2.14.1, s2cloudless 1.7.3, NumPy 2.4.6, SciPy 1.16.3 and Matplotlib 3.10.0, on Google Colab with a T4 GPU.

## Names used in the files

| In the files | In the paper | Models in repeat r (r = 0–4) |
|---|---|---|
| `baseline` | softmax baseline | `softmax_s{5r}` |
| `aleatoric` | heteroscedastic single model | `hetero_s{5r}` |
| `epistemic` | softmax ensemble | `softmax_s{5r}` to `softmax_s{5r+4}` |
| `combined` | heteroscedastic ensemble | `hetero_s{5r}` to `hetero_s{5r+4}` |
| `mcdropout` | MC dropout | `softmax_s{5r}`, 20 dropout passes |

| Condition | Meaning |
|---|---|
| `clean` | test sites without added corruption |
| `clouds0.1`, `clouds0.3`, `clouds0.5` | synthetic clouds over 10%, 30% or 50% of each Sentinel-2 frame |
| `noise0.05` | Gaussian noise on Sentinel-2, σ = 0.05 reflectance |
| `crts` | SEN12MS-CR-TS, clearest against cloudiest date of each month |

## Main results

Clean DynamicEarthNet test sites, 22 sites pooled, mean of five repeats:

| | Softmax baseline | Heteroscedastic single model | Softmax ensemble | Heteroscedastic ensemble |
|---|---|---|---|---|
| mIoU | 0.327 | 0.321 | 0.333 | 0.338 |
| False-transition rate | 0.076 | 0.072 | 0.054 | 0.057 |
| Transition F1 | 0.150 | 0.134 | 0.164 | 0.153 |
| NLL | 0.950 | 0.989 | 0.870 | 0.884 |
| ECE | 0.071 | 0.097 | 0.035 | 0.044 |

- The softmax ensemble lowered the false-transition rate at all 22 test sites, and on cloudy pixels at all 21 evaluable sites, at some cost in transition recall.
- The heteroscedastic head and MC dropout showed no significant improvement.
- On SEN12MS-CR-TS, predictions differed between clear and cloudy dates on 41–49% of clouded pixels while confidence increased.
- No uncertainty measure located cloudy pixels reliably (AUROC ≤ 0.67).

## Data

The datasets are not copied here. Download them from mediaTUM:

| Dataset | Link | Used for |
|---|---|---|
| DynamicEarthNet (Toker et al., CVPR 2022) | https://mediatum.ub.tum.de/1650201 and https://mediatum.ub.tum.de/1738088 | training and main evaluation |
| SEN12MS-CR-TS (Ebel et al., IEEE TGRS 2022) | https://mediatum.ub.tum.de/1659251 | real-cloud stress test, no labels |

Site 2029_3764_13 has no Sentinel-1/2 data and is excluded. The random validation draw depended on file order as well as on the seed, so use the site list in Table S3 of the paper's Supplementary Materials, not the seed, to reproduce the split.

## How to run

1. Put the downloaded data in a Google Drive folder called `rs_2_data`, or change `BASE` at the top of each notebook.
2. Open `notebooks/01_data_preparation_and_training.ipynb` in Google Colab with a T4 GPU and run all cells. Finished work is skipped after a disconnect.
3. Open `notebooks/02_evaluation_and_figures.ipynb` and run all cells in order. It needs the 50 models trained in step 2.

The notebook writes figures and tables to `rs_2_data/results/figures`. Here they are in `figures/`.

To check the statistics without a GPU: unzip the files in `results/` into that folder and run `python tools/paper_tests.py results`.

## Figures in the paper

| Paper | File in `figures/` | What it shows |
|---|---|---|
| Figure 1 | [`fig8_per_site_false_transitions`](figures/fig8_per_site_false_transitions.png) | false-transition rate per test site, difference from the baseline |
| Figure 2 | [`fig10_site_maps`](figures/fig10_site_maps.png) | site 5195_3388_13: image, label, predictions, epistemic uncertainty |
| Figure 3 | [`fig1_synthetic_clouds`](figures/fig1_synthetic_clouds.png) | mIoU, false-transition rate and calibration error against synthetic cloud cover |
| Figure 4 | [`fig11_reliability`](figures/fig11_reliability.png) | reliability diagrams |
| Figure 5 | [`fig4_selective_accuracy`](figures/fig4_selective_accuracy.png) | accuracy after excluding the most uncertain pixels |
| Figure 6 | [`fig7_transition_selective`](figures/fig7_transition_selective.png) | transition precision after excluding uncertain detections |
| Figure 7 | [`fig12_den_real_clouds`](figures/fig12_den_real_clouds.png) | labelled real clouds, clear against cloudy pixels |
| Figure 8 | [`fig13_cloud_dose_within_site`](figures/fig13_cloud_dose_within_site.png) | change with real cloud cover within each site |
| Figure 9 | [`fig2_uncertainty_shift`](figures/fig2_uncertainty_shift.png) | change in uncertainty under clouds |
| Figure 10 | [`fig9_predicted_class_under_clouds`](figures/fig9_predicted_class_under_clouds.png) | predicted class shares on clear dates and under cloud |
| Figure S1 | [`figS1_cloud_mask_check`](figures/figS1_cloud_mask_check.png) | cloud-mask check |
| Figure S2 | [`fig3_training_curves`](figures/fig3_training_curves.png) | validation mIoU during training |
| Figure S3 | [`fig5_per_class_iou`](figures/fig5_per_class_iou.png) | IoU per class |
| Figure S4 | [`fig13_cloud_dose`](figures/fig13_cloud_dose.png) | pooled cloud-cover analysis |

`fig6_real_cloud_transitions` is not used in the paper.

## Tables in the paper

| Paper | Where the values are |
|---|---|
| Tables 2 and 4, Table S2 | `figures/table_all_conditions.csv` |
| Table 3, Table S4 | `figures/table_tests_over_sites.csv` |
| Table 5 | `figures/table_calibration_over_sites.csv` |
| Table 6 | precision: `figures/table_transition_selective.csv`; recall: `results/results_extra.zip` |
| Table 7 | `figures/table_real_cloud_classes.csv`, `table_real_clouds.csv` and `table_uncertainty_shift.csv`; the *p* values are paired t-tests over the five repeats |
| Section 3.4 | `figures/table_den_*.csv`; Holm-corrected *p* values: `tools/paper_tests.py` |
| Table S1 | `figures/table_tests_over_repeats.csv` |
| Table S3 | site list, printed in the Supplementary Materials |
| Table S5 | `results/results_calib_v2.zip`, per-site values averaged over the five repeats |

For labelled real clouds, the Holm values in the CSV files are larger than in the paper. The notebook corrects over all metrics and also counts MC dropout; the paper corrects over the 22 tests of family 3 (Section 2.8). `tools/paper_tests.py` prints the paper's values.

## Citation and licence

Please cite the paper (details will be added on publication) and the two datasets. Code: MIT licence. Results and figures: CC BY 4.0. The datasets keep their own licences.
