# Wildfire Drone Detector

A deep learning application for wildfire detection in drone aerial imagery. Built with PyTorch and MobileNetV2 transfer learning, it classifies drone photos as wildfire or non-wildfire and displays georeferenced alerts on an interactive map.

## Dataset

The model is trained on a labeled dataset of drone aerial images organized into two classes:

| Folder | Description | Images |
|---|---|---|
| `wildfire/` | Aerial photos containing active wildfires | 3,480 |
| `nowildfire/` | Aerial photos without fire | 2,820 |

Image filenames encode GPS coordinates in the format `longitude,latitude.jpg`, which are parsed automatically for map visualization.

## Architecture

- **Base model:** MobileNetV2 pretrained on ImageNet
- **Training strategy:** Two-phase transfer learning
  - Phase 1: Train classification head only (frozen base)
  - Phase 2: Full fine-tuning with reduced learning rate
- **Input size:** 224x224 RGB
- **Output:** Binary classification (wildfire / no wildfire) with confidence score

## Requirements

- Python 3.10 or higher
- PyTorch 2.11+
- torchvision 0.26+

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the model

```bash
python train.py
```

Optional arguments:

```bash
python train.py --epochs 20 --batch_size 32 --learning_rate 0.0001
```

Training saves the best model to `wildfire_model.pt` and a loss/accuracy plot to `training_history.png`.

### 2. Detect wildfires via CLI

```bash
# Single image
python detect.py path/to/image.jpg

# Entire folder
python detect.py path/to/folder/

# With interactive map output
python detect.py path/to/folder/ --map alerts.html

# Export results to JSON
python detect.py path/to/folder/ --json results.json --threshold 0.6
```

### 3. Web application

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

The interface allows you to:
- Upload one or multiple drone photos via drag and drop
- Adjust the confidence threshold
- View individual predictions with confidence scores
- Visualize fire alerts on an interactive OpenStreetMap map

## Project Structure

```
wildfire-drone-detector/
├── train.py              # Model training script
├── detect.py             # CLI inference script
├── app.py                # Flask web application
├── requirements.txt      # Python dependencies
└── templates/
    └── index.html        # Web interface
```

## Results

After training on the full dataset (15 epochs + fine-tuning), the model achieves over 93% validation accuracy from the first epoch due to ImageNet pretrained weights.

## License

This project is licensed under the GNU Affero General Public License v3.0. See the [LICENSE](LICENSE) file for details.
