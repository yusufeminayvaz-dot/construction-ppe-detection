# Construction PPE Object Detection

## Project Overview

This project is an AI-powered construction safety detection application developed for Lab Assignment 2. It uses a fine-tuned YOLO11 Nano model to detect construction workers, personal protective equipment (PPE), and missing safety equipment.

## Live Application

https://construction-ppe-detectionn.streamlit.app/

## Technologies

- Python
- YOLO11 Nano
- Ultralytics
- PyTorch
- Google Colab
- Streamlit
- GitHub
- Streamlit Community Cloud

## Dataset

The Construction-PPE dataset contains:

- 1,000 images
- 14,863 bounding-box annotations
- 12 object categories
- 800 training images
- 100 validation images
- 100 independent test images

Dataset source:
https://docs.ultralytics.com/datasets/detect/construction-ppe/

Dataset license: CC BY 4.0

## Training Configuration
 
| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Epochs | 30 |
| Image size | 640 x 640 |
| Batch size | 16 |
| GPU | NVIDIA Tesla T4 |
| Random seed | 42 |

## Model Evaluation

| Metric | Result |
|---|---:|
| Precision | 88.19% |
| Recall | 67.73% |
| F1-score | 76.62% |
| mAP@0.5 | 75.20% |
| mAP@0.5:0.95 | 54.03% |
| Inference time | 9.51 ms/image |

The F1-score is calculated using mean precision and recall. Inference time was measured on the Tesla T4 GPU.

## Application Features

- Image upload
- Original image visualization
- Object detection with bounding boxes
- Object labels and confidence scores
- Adjustable confidence threshold
- Total detected object count
- Object distribution chart
- Downloadable detection results
- Warning message when no relevant objects are detected

## Application Testing

The deployed application was tested using five different images, including construction workers, a forklift, and an unrelated landscape image.

The unrelated image produced zero detections and displayed an appropriate warning message.

## Installation

Clone the repository:

```bash
git clone https://github.com/yusufeminayvaz-dot/construction-ppe-detection.git
cd construction-ppe-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

On Linux, install the system dependencies listed in packages.txt.

Run the application:

```bash
streamlit run app.py
```

## Project Files

- app.py: Streamlit application
- best.pt: Fine-tuned YOLO11 model
- Construction_PPE_Detection.ipynb: Training and evaluation notebook
- requirements.txt: Python dependencies
- packages.txt: Linux system dependencies

## Limitations

The model may miss small or partially visible objects and may produce incorrect or conflicting PPE predictions. A confidence threshold does not guarantee rejection of all unrelated images.

This application is an educational prototype and should not replace professional workplace safety inspections.

## References

- https://docs.ultralytics.com/models/yolo11/
- https://github.com/ultralytics/ultralytics
- https://docs.ultralytics.com/datasets/detect/construction-ppe/
- https://streamlit.io/

## License

GNU Affero General Public License v3.0.
