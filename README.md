# 🔩 Bolts & Nuts: Automated Visual Inspection

[![Tests](https://img.shields.io/github/actions/workflow/status/jrafa1607/Bolts_And_Nuts_Solution_CV/tests.yml?label=Tests&style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/jrafa1607/Bolts_And_Nuts_Solution_CV/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/jrafa1607/Bolts_And_Nuts_Solution_CV/blob/main/FullSolution_Bolts_Nuts.ipynb)

*Computer vision quality check that counts bolts and nuts in a photo of each packaged set, approves or rejects it, and reports exactly which items are missing or extra.*

![Inspection samples](Attachments/inspection_samples.jpg)

---

#### 📝 Problem

**Bolts & Nuts**, a manufacturer of metal parts, packs sets that must contain exactly **10 bolts and 10 nuts**. In the semi-automated line, visual fatigue lets incomplete sets reach customers. The inspection step must:

| Requirement | How it is met |
| --- | --- |
| Count bolts and nuts | Segmentation and shape classification |
| Approve or reject the set | Exact match with 10 + 10 |
| Explain a rejection | Lists missing **and** extra items |
| Work under real lighting | Top-hat removes glare and shadows |

---

#### ⚙️ Pipeline

| Step | Technique | Why |
| --- | --- | --- |
| 1. Background | White top-hat (31 px) | Removes glare and shadows |
| 2. Segmentation | Otsu, opening, closing | Automatic, noise-free |
| 3. Measurement | Minimum-area rectangle | Length, width, and area per part |
| 4. Classification | Length / width ≥ 2 → bolt | Independent of camera distance |
| 5. Cleanup | Drop small fragments | Ignores reflections and specks |
| 6. Validation | Compare with 10 + 10 | Missing and extra items |

---

#### 📊 Results

`Dataset/labels.csv` holds the manually labeled count of each image. The pipeline matches **20 of 20** images; the first version of this project, based on fixed pixel-area ranges, matched **14 of 20**.

| Image | Expected (bolts / nuts) | Detected | Decision |
| --- | :---: | :---: | --- |
| img01.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img02.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img03.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img04.jpg | 5 / 10 | 5 / 10 | ❌ 5 bolt(s) missing |
| img05.jpg | 9 / 9 | 9 / 9 | ❌ 1 bolt(s) missing, 1 nut(s) missing |
| img06.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img07.jpg | 7 / 10 | 7 / 10 | ❌ 3 bolt(s) missing |
| img08.jpg | 7 / 10 | 7 / 10 | ❌ 3 bolt(s) missing |
| img09.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img10.jpg | 10 / 9 | 10 / 9 | ❌ 1 nut(s) missing |
| img11.jpg | 10 / 0 | 10 / 0 | ❌ 10 nut(s) missing |
| img12.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img13.jpg | 10 / 9 | 10 / 9 | ❌ 1 nut(s) missing |
| img14.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img15.jpg | 9 / 10 | 9 / 10 | ❌ 1 bolt(s) missing |
| img16.jpg | 0 / 10 | 0 / 10 | ❌ 10 bolt(s) missing |
| img17.jpg | 7 / 7 | 7 / 7 | ❌ 3 bolt(s) missing, 3 nut(s) missing |
| img18.jpg | 10 / 10 | 10 / 10 | ✅ Approved |
| img19.jpg | 7 / 9 | 7 / 9 | ❌ 3 bolt(s) missing, 1 nut(s) missing |
| img20.jpg | 10 / 10 | 10 / 10 | ✅ Approved |

> [!NOTE]
> The parameters were chosen on these 20 images, so 20/20 is not an accuracy estimate for new photos. The tests check that nearby values give the same results; new images from the line are needed for a real validation.

---

#### 🚀 How to Run

| Option | Command |
| --- | --- |
| Google Colab | Click the **Open in Colab** badge and run `Runtime > Run all` |
| All images | `python inspection.py` |
| One image | `python inspection.py Dataset/img04.jpg` |
| Annotated output | `python inspection.py --annotate output/` |
| Tests | `pytest` |

Install the dependencies with `pip install -r requirements.txt`. The CI runs the 43 tests and executes the notebook on every push.

---

#### 🗂️ Repository

| Path | Content |
| --- | --- |
| `inspection.py` | Pipeline and command-line tool |
| `FullSolution_Bolts_Nuts.ipynb` | Step-by-step explanation with outputs |
| `Dataset/` | 20 images and `labels.csv` |
| `tests/` | Regression and robustness tests |

---

#### ⚖️ License

This work is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). You may share and adapt it for non-commercial purposes, such as study, teaching and research, as long as you give appropriate credit (see [`CITATION.cff`](CITATION.cff)). Commercial use requires prior written permission from the author. See [`LICENSE`](LICENSE).

The problem statement and the 20 images in `Dataset/` come from a PhD course in the Graduate Program in Informatics and Knowledge Management (PPGI) at UNINOVE and are used here for education and research.

**Copyright © 2026 [João Rafael Gonçalves Evangelista](https://www.linkedin.com/in/jrafa1607/).**
