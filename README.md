# Grasp Detection When Depth Measurements Are Incomplete

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25448244.svg)](https://doi.org/10.5281/zenodo.25448244)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Can a robot still find a good place to grab an object when its depth camera fails?**
This project trains convolutional neural networks (CNNs) to find grasps on everyday objects, then deliberately deletes
parts of the depth image to see which models keep working.

Pattern Recognition course project (Project 15 of the IEEE SEA 2027 CNN project catalogue),
University of Europe for Applied Sciences, by **Uttam Muthukrishnan** and **Sai Krishna Nadakuduru**.

| 📄 Final report | 🎞️ Slides | 📓 Notebook (Kaggle) | 💾 Archived code (Zenodo DOI) |
|---|---|---|---|
| [`report/Final_Report.pdf`](report/Final_Report.pdf) | [`presentation/Final_Presentation.pptx`](presentation/Final_Presentation.pptx) | [Uttam's notebook](https://www.kaggle.com/code/uttammuthukrishnan/grasp-detection-with-incomplete-depth-cornell) · [Sai's notebook](https://www.kaggle.com/code/krishna389/grasp15-incomplete-depth) | [10.5281/zenodo.25448244](https://doi.org/10.5281/zenodo.25448244) (this repo) · [10.5281/zenodo.25396165](https://doi.org/10.5281/zenodo.25396165) (course submission) |

---

## Contents

1. [The problem in plain words](#1-the-problem-in-plain-words)
2. [What we did](#2-what-we-did)
3. [Key results](#3-key-results)
4. [Try it yourself](#4-try-it-yourself)
5. [What is in this repository](#5-what-is-in-this-repository)
6. [Method details](#6-method-details)
7. [Limitations and future work](#7-limitations-and-future-work)
8. [Authors, citation and license](#8-authors-citation-and-license)

---

## 1. The problem in plain words

A robot arm with a two-finger gripper needs to know **where** to put its fingers, at **what angle**, and **how wide** to open them.
This is called a *grasp*, and it is usually drawn as a rotated rectangle on the image.

Most grasp detectors look at two pictures of the scene:

* a normal **colour (RGB) image**, and
* a **depth image**, where every pixel says how far away that point is.

Depth cameras are cheap, but they often **return nothing** on transparent, shiny, dark or very thin objects
(think glasses, metal cutlery, black plastic). The depth image then has holes exactly where the robot needs to grab.

So we asked four questions:

| | Research question | Our hypothesis |
|---|---|---|
| **RQ1** | With complete depth, is an RGB-D model better than an RGB-only model on objects it has never seen? | Yes |
| **RQ2** | How fast does an RGB-D model get worse as depth disappears, and does the *pattern* of missing depth matter? | It falls below RGB-only; holes on the object hurt most |
| **RQ3** | Can a cheap training trick make RGB-D models robust to missing depth? | Yes, without losing accuracy on clean data |
| **RQ4** | Does transfer learning (ImageNet-pretrained ResNet-18) beat a CNN trained from scratch on this small dataset? | Yes |

## 2. What we did

![Project pipeline](docs/pipeline.png)

1. **Data.** The [Cornell Grasp Dataset](https://www.kaggle.com/datasets/oneoneliu/cornell-grasp): 885 RGB-D images of 244 objects
   (93 categories), each with hand-labelled good and bad grasp rectangles.
2. **Fair testing on unseen objects.** We split the data **by object**, not by image, using 5-fold cross-validation.
   A model is always tested on objects it never saw during training.
3. **Two tasks.**
   * **Classification:** given a small patch cut along a candidate rectangle, say *graspable* or *not graspable*.
   * **Detection (main task):** given the whole image, predict the single best grasp rectangle.
4. **Two kinds of model for each task:** a small CNN trained **from scratch**, and an **ImageNet-pretrained ResNet-18** (transfer learning).
5. **Breaking the depth on purpose.** At test time we remove 0 % to 100 % of the depth pixels with four realistic patterns,
   then fill the holes by inpainting (as a real system would):

   ![Depth masking strategies](figures/fig03_masking_strategies.png)

   * `random`: scattered missing pixels (sensor noise)
   * `block`: rectangular holes (occlusion, reflections)
   * `edge`: depth lost along object borders (a typical stereo/structured-light failure)
   * `object`: depth lost on the object itself (transparent or shiny objects)

6. **The robustness recipe we tested (RQ3).** During training, randomly delete depth (*masking augmentation*) **and**
   give the network an extra input channel that says which depth pixels are real and which were filled in (*validity mask*).

A grasp counts as correct when it overlaps a labelled rectangle by more than 25 % (IoU) and its angle is within 30°
(the standard *Cornell rectangle criterion*).

## 3. Key results

### Detection on unseen objects (5 folds, mean accuracy %)

| Model | Full depth | All depth removed | Worst-case average over masking levels |
|---|---|---|---|
| RGB only (no depth at all) | 87.8 ± 3.5 | 87.8 | 87.8 |
| RGB-D | 87.0 ± 3.1 | 86.8 | 86.0 (object masking) |
| RGB-D + masking augmentation | 86.8 ± 2.6 | 85.3 | 86.3 (object masking) |
| **RGB-D + masking augmentation + validity mask** | **88.0 ± 3.4** | **88.4** | **87.7 (edge masking)** |

![Accuracy vs. missing depth](results/masking_curves.png)

### Classification and transfer learning (fold 0, test accuracy %)

| Model | Classification | Detection |
|---|---|---|
| CNN from scratch, RGB | 95.5 | 88.6 |
| CNN from scratch, RGB-D + validity mask | 94.7 | 86.4 |
| ResNet-18 (ImageNet), RGB | 96.7 | not run |
| ResNet-18 (ImageNet), RGB-D + validity mask | **97.7** | **89.8** |

**Independent re-run (Uttam's Kaggle account, T4 GPU).** The same notebook was run again from scratch on
[Uttam's Kaggle](https://www.kaggle.com/code/uttammuthukrishnan/grasp-detection-with-incomplete-depth-cornell):
classification 95.3 / 94.2 / 96.9 / 97.6 % and detection 89.8 / 89.8 / not run / 92.0 % (same row order as above;
McNemar ResNet-18 vs. scratch CNN p = 0.54, not significant). The numbers move by about 1–3 points between runs, but every
conclusion below stays the same. Notebook with outputs: [`notebooks/grasp15_kaggle_run_uttam.ipynb`](notebooks/grasp15_kaggle_run_uttam.ipynb),
tables: [`results/kaggle_run_uttam/`](results/kaggle_run_uttam/).

### What this means

* **RQ1, not supported.** On Cornell (one object on a plain white table) colour alone is enough; depth gave no measurable gain.
* **RQ2, partly supported.** The RGB-D model never collapsed. It was hurt most by *partial* holes (down to 85.0 %),
  because inpainted depth looks real but is wrong, and less by complete loss of depth. Holes on the object hurt most.
* **RQ3, tentatively supported, but only with the full recipe.** Masking augmentation *plus* the validity channel kept accuracy
  flat at 87.2–88.4 % for every pattern and level. Augmentation *alone* did not help.
* **RQ4, partly supported.** ResNet-18 scored higher than the scratch CNN, but on one fold only and the detection gain is not
  statistically significant (McNemar test with Holm correction, p = 0.72).
* **Honest caveat.** The spread between folds (3–4 points) is larger than most differences, so these are **trends, not proven effects**.

Some predictions on unseen objects (green = human-labelled good grasps, red = the model's top grasp; bottom row = the network's grasp-quality map):

![Qualitative detection results](figures/fig15_det_qualitative.png)

All raw numbers are CSV files in [`results/`](results/); every figure is in [`figures/`](figures/). The full analysis is in the
[final report](report/Final_Report.pdf).

## 4. Try it yourself

### Option A: no installation, run on Kaggle (easiest)

Open the [Kaggle notebook](https://www.kaggle.com/code/uttammuthukrishnan/grasp-detection-with-incomplete-depth-cornell), click **Copy & Edit**,
add the dataset `oneoneliu/cornell-grasp` with **Add Input**, set **Accelerator: GPU** and **Internet: on**, then **Run All**.
The fold-0 experiments take about 1–2 hours on a free T4 GPU.

### Option B: run on your own computer

```bash
git clone https://github.com/Uttam-Muthukrishnan/grasp-detection-incomplete-depth.git
cd grasp-detection-incomplete-depth
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the Cornell dataset from Kaggle and unzip it into `data/cornell/` (details in [`data/README.md`](data/README.md)).
Works on NVIDIA GPUs (CUDA), Apple Silicon (MPS) and CPU (slow).

```bash
# quick check that everything works (tiny synthetic dataset, under a minute)
python -m pytest tests/

# the whole study in one notebook
jupyter notebook notebooks/grasp15_phase2.ipynb

# the full 5-fold detection experiment from the command line (overnight)
bash run_all.sh data/cornell
python plot_results.py results/obj_fold?.csv --out results/masking_curves.png
```

### Option C: interactive web demo

```bash
python app/app.py --ckpt outputs/det_CNN_RGB-Dmask.pt     # any trained checkpoint (*.pt) works
```

Open <http://127.0.0.1:7860>, upload a Cornell image (`pcdXXXXr.png`, optionally with its depth file), choose a masking
pattern and drag the *depth removed* slider to watch the predicted grasp change.

![Web front end](docs/images/frontend.png)

## 5. What is in this repository

```
├── README.md                     you are here
├── report/
│   ├── Final_Report.pdf          10-page final report (IEEE format)
│   └── latex/                    LaTeX source, bibliography and figures of the report
├── presentation/
│   └── Final_Presentation.pptx   project presentation slides
├── docs/
│   ├── Phase2_Proposal.docx      project proposal
│   ├── Phase2_Proposal.pdf       project proposal (PDF)
│   ├── pipeline.png              pipeline diagram
│   └── images/frontend.png       screenshot of the web demo
├── notebooks/
│   ├── grasp15_phase2.ipynb      main notebook, with the outputs of the reported Kaggle run
│   └── grasp15_kaggle_run_uttam.ipynb   independent re-run on Uttam's Kaggle account
├── grasp15/                      the Python package
│   ├── data.py                   loading Cornell, cropping, normalisation, object-wise splits
│   ├── masking.py                the four depth-masking patterns + inpainting
│   ├── geometry.py               grasp rectangles and the rectangle criterion
│   ├── model.py                  detectors: GR-ConvNet-style CNN and ResNet-18 U-Net
│   ├── post.py                   turns the network's output maps into a grasp rectangle
│   ├── patches.py, classifiers.py   classification task: patches, SmallCNN, ResNet-18
│   ├── evaluation.py             accuracy, McNemar test, Holm correction
│   ├── gradcam.py                Grad-CAM heat maps (what the network looks at)
│   └── inference.py              single-image prediction (used by the web demo)
├── train.py, evaluate.py         command-line training and evaluation
├── run_all.sh, plot_results.py   full 5-fold experiment and its plot
├── app/app.py                    web demo (Gradio)
├── results/                      all result tables (CSV) + main figure
├── figures/                      all figures produced by the notebook
├── data/                         dataset instructions and z.txt (image → object map); images are not included
├── tests/, tools/                smoke tests on a small synthetic dataset
└── LICENSE, CITATION.cff, .zenodo.json, requirements.txt
```

## 6. Method details

* **Split:** object-wise 5-fold cross-validation using `data/z.txt`; 10 % of the training images are kept for model selection.
* **No label leakage:** a fixed 320×320 centre crop, resized to 224×224 (not a crop around the true grasp).
* **Detection network:** predicts three maps (grasp quality, angle, gripper width) for every pixel; the best pixel becomes the grasp
  (GR-ConvNet / GG-CNN style). Transfer-learning version: ResNet-18 encoder with a U-Net decoder.
* **Classification network:** 96×96 patches; SmallCNN (1.2 M parameters) vs. ResNet-18 (11.2 M).
* **Inputs:** `rgb` (3 channels), `rgbd` (4), `rgbdm` (5 = RGB + depth + validity mask).
* **Augmentation:** rotation, zoom, shift (detection); crops, flips, brightness/contrast (classification); random depth masking for the robust models.
* **Training:** Adam optimiser, 20 epochs for detection, best epoch chosen on validation data.
* **Evaluation:** rectangle criterion (detection); accuracy, precision, recall, F1, ROC-AUC and confusion matrix (classification);
  McNemar's paired test with Holm correction; Grad-CAM and error analysis.

## 7. Limitations and future work

* Cornell is small and easy (one object, plain background), so depth has little to add. Cluttered datasets such as
  Jacquard or GraspNet-1Billion would be a stronger test.
* The missing-depth patterns are simulated; real transparent objects also give *wrong* depth, not just missing depth.
* Transfer-learning experiments ran on one fold only.
* Masking augmentation sees all four patterns during training, so the test patterns are not completely new to it.
* Ideas: depth completion networks, real sensor failures, and search methods (e.g. genetic algorithms) for hyper-parameters.

## 8. Authors, citation and license

| | Email | GitHub | Kaggle |
|---|---|---|---|
| **Uttam Muthukrishnan** | uttam.muthukrishnan@ue-germany.de | [this repository](https://github.com/Uttam-Muthukrishnan/grasp-detection-incomplete-depth) | [notebook](https://www.kaggle.com/code/uttammuthukrishnan/grasp-detection-with-incomplete-depth-cornell) |
| **Sai Krishna Nadakuduru** | sai.nadakuduru@ue-germany.de | [course repository](https://github.com/saikrishna389/grasp15-incomplete-depth) | [notebook](https://www.kaggle.com/code/krishna389/grasp15-incomplete-depth) |

Course: Pattern Recognition, University of Europe for Applied Sciences (Potsdam), 2026.

If you use this code, please cite it with the DOI [10.5281/zenodo.25448244](https://doi.org/10.5281/zenodo.25448244) (see [`CITATION.cff`](CITATION.cff)). The version submitted for the course is archived under [10.5281/zenodo.25396165](https://doi.org/10.5281/zenodo.25396165).

**Main references:** Jiang et al., ICRA 2011 (Cornell dataset, rectangle representation); Lenz et al., IJRR 2015;
Redmon & Angelova, ICRA 2015; Morrison et al., RSS 2018 (GG-CNN); Kumra et al., IROS 2020 (GR-ConvNet);
He et al., CVPR 2016 (ResNet); Sajjan et al., ICRA 2020 (ClearGrasp); Neverova et al., TPAMI 2016 (ModDrop);
Selvaraju et al., ICCV 2017 (Grad-CAM). Full list in the [report](report/Final_Report.pdf).

**License:** code under the [MIT License](LICENSE). The Cornell Grasp Dataset is not included and has its own terms.
