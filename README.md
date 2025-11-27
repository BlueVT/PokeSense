# Pokémon TCG Card Tracker — YOLO + ResNet Pipeline

This repository contains the complete implementation of a real-time Pokémon Trading Card Game (TCG) tracker using a multi-stage computer vision pipeline: YOLOv8 for detection and ResNet-18 for fine-grained classification, integrated into a Tkinter GUI.

The system can detect Pokémon, Energy, Trainer, and Marker/Dice cards on a playmat, track the game state, and provide a live visualization for gameplay analysis.

---

## Contributors

| Author              | Contributions                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|---------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **David Rajwan**    | **Wrote, Reviewed, Edited (W, R, E):** Final Report and Project Proposal<br>**System Architecture & Implementation:** YOLO + ResNet pipeline, Tkinter GUI, overlap-based attachment logic, integration of detection and classification<br>**Dataset Collection & Labeling:** Collected and labeled YOLO dataset, captured ResNet crops<br>**Data Analysis & Evaluation:** Calculated metrics (precision, recall, mAP, accuracy), interpreted results, identified failure and success cases<br>**Overall:** Led project and full design, implementation, dataset creation, and evaluation |
| **Awida Neji**      | **W, R, E:** Project Proposal<br>**R, E:** Final Report<br>**Data Contribution:** Assisted in labeling YOLO dataset<br>**Research & Design Support:** Classifier research and design                                                                                                                                                                                                                                                                                                                                                                                                     |
| **Abigial Dillard** | **W, R, E:** Project Proposal<br>**R, E:** Final Report<br>**Data Contribution:** Assisted in labeling YOLO dataset<br>**Research Support:** Classifier research                                                                                                                                                                                                                                                                                                                                                                                                                         |

---

## Repository Structure

```
├── card_images/                       # Images of a small subset of Pokémon cards (not a dataset)
├── classifier/                        # Code and datasets for ResNet classifiers
│   ├── collect_classifier_dataset.py
│   ├── hybrid_multi_net.py
│   ├── rename.py
│   ├── train_multiple_classifiers.py
│   ├── classifier/                     # Nested folder holding datasets and models
│       ├── cnn_dataset/               # Dataset collected via YOLO crops for ResNet training
│       └── models/                     # Trained ResNet-18 models
├── dataset/                            # YOLO dataset and training scripts
│   ├── dataset_yolo/                  # Split dataset for YOLO (train/val/test)
│   ├── pokemon_dataset/               # Original manually collected images
│   ├── camera_inference.py            # Run YOLO inference on a live camera
│   ├── collect_card_data.py           # Custom data collection script
│   ├── pokemon.yaml                   # YOLO class definitions
│   ├── prepare_yolo_dataset.py
│   ├── split_yolo_dataset.py
│   └── train_yolo.py                  # YOLO training script
├── Final_Report/                       # Final report website (HTML + images)
├── Proposal/                           # Project proposal website (HTML + images)
├── runs/                               # YOLO trained models and output runs
├── game.py                             # Main program: runs YOLO + ResNet pipeline with GUI
└── requirements.txt                    # Python dependencies for the project
```

---

## Getting Started

1. **Install Dependencies**
   The project requires Python 3.11+ and the dependencies listed in `requirements.txt`. Install them with:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Final Application**
   The main program `game.py` integrates YOLO detection, ResNet classification, and the Tkinter GUI.

   ```bash
   python game.py
   ```

   Ensure your camera is connected and accessible by OpenCV.

3. **Training YOLO Model**
   All scripts for training YOLO are in the `dataset/` folder.

   * Prepare your dataset using `prepare_yolo_dataset.py` and `split_yolo_dataset.py`.
   * Train the model using:

     ```bash
     python train_yolo.py
     ```
   * Trained weights will be saved in `runs/`.

4. **Training ResNet Classifiers**
   ResNet-18 classifiers are managed in the `classifier/` folder.

   * Collect cropped images for your card subset using `collect_classifier_dataset.py`.
   * Train all classifiers with:

     ```bash
     python train_multiple_classifiers.py
     ```
   * Trained models are saved in `classifier/classifier/models/`.

---

## Data

* **YOLO Dataset:** Custom dataset with 1,053 annotated images covering Pokémon, Energy, Trainer, and Marker/Dice cards. Split into 70% train, 20% validation, 10% test.
* **ResNet Dataset:** Cropped YOLO images for 4 separate classifiers (Pokémon, Energy, Trainer, Markers). Each class has ~1,000 images.

> Note: `card_images/` contains only example images of a small card subset used for demonstration. The full training datasets are in `dataset/pokemon_dataset/` and `classifier/classifier/cnn_dataset/`.

---

## AI Usage & Academic Integrity

* All core architectural logic (YOLO + ResNet pipeline, GUI, dataset creation, attachment logic) was independently designed.
* ChatGPT was used as an assistance tool for generating and refining small code snippets, debugging, and layout templates. All AI-generated code was manually reviewed, adapted, and integrated.
* No external repositories or third-party code were copied verbatim.
* Full disclosure is provided in the final report and references sections in accordance with academic integrity guidelines.

---

## References

Please refer to `Final_Report/` for the full list of references used in this project, including YOLO and ResNet documentation, computer vision tutorials, and TCG rules.

---

## License

This project is intended for academic and research purposes. Please credit the authors if used in derivative works.
