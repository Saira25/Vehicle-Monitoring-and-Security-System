# Car Anomaly Detection System

## Project Title
Car Anomaly Detection Using Convolutional Autoencoder

## Project Overview / Description
This project develops an intelligent video-based anomaly detection system for monitoring parked cars and identifying suspicious or abnormal behavior. The system uses a convolutional autoencoder trained on normal behavior data to reconstruct frames and detect anomalies through high reconstruction error.

The approach is designed for smart surveillance, parking lot monitoring, and real-time safety applications where unusual activity needs to be detected automatically.

## Objectives
- Detect abnormal activity in video footage around parked cars.
- Train a model using only normal behavior data.
- Reduce dependency on large labeled anomaly datasets.
- Develop a practical pipeline for frame extraction, training, threshold calibration, and detection.
- Build an end-to-end prototype suitable for demonstration and future deployment.

## Key Features
- Video-based anomaly detection
- Frame extraction from input videos
- Synthetic dataset generation for training
- Autoencoder-based reconstruction model
- Threshold-based anomaly classification
- Support for image and video inference
- Live detection and alert-ready workflow

## System Workflow
1. Record or input a normal video.
2. Extract frames at a fixed FPS.
3. Generate a synthetic normal-only dataset.
4. Train the autoencoder model on normal data.
5. Calibrate an anomaly threshold.
6. Run detection on new videos or frames.
7. Save results and generate labeled output videos.

```text
Video Input -> Frame Extraction -> Dataset Generation -> Model Training -> Threshold Calibration -> Anomaly Detection
```

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- scikit-learn
- Matplotlib
- Flask
- Ultralytics

## Tools & Frameworks
- Visual Studio Code
- Jupyter / Python scripts
- Git for version control
- TensorBoard for training monitoring
- OpenCV for image and video processing

## Dataset Information
- Normal behavior videos were used for model training.
- Frames were extracted at 5 FPS.
- Synthetic augmentation was applied to expand the training set.
- Dataset summary from the current project evaluation:
  - Normal video frames: 142
  - Synthetic dataset size: 1136
  - Augmentation factor: 8
  - Input resolution: 128x128x3

## Model Architecture
The project uses a Convolutional Autoencoder (CAE) architecture.

- Encoder: multiple convolutional layers with ReLU activation and pooling
- Bottleneck: compressed latent representation
- Decoder: upsampling and convolutional layers to reconstruct the input
- Loss function: Mean Squared Error (MSE)
- Output: reconstruction error used to classify anomalies

## Project Structure
```text
AI Model FYP/
├── anomaly_detector.py
├── inference.py
├── main_pipeline.py
├── parking_lot_anomaly_cli.py
├── video_to_frames.py
├── synthetic_data_generator.py
├── requirements.txt
├── evaluation_results.json
├── anomaly_detector_model.keras
├── extracted_frames/
├── synthetic_dataset/
├── trained_grayscale_model/
├── trained_grayscale_model_v2/
├── fyp_live_project/
└── deck_assets/
```

## Installation & Setup
1. Clone or open the project folder.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure Python 3.9+ is available.
4. If needed, download the required model weights or run the training pipeline first.

## How to Run the Project
### Option 1: Full pipeline
```bash
python main_pipeline.py
```

### Option 2: CLI workflow
```bash
python parking_lot_anomaly_cli.py extract --input-dir normal_videos --output-dir extracted_frames --fps 5
python parking_lot_anomaly_cli.py synthetic --input-dir extracted_frames --output-dir synthetic_dataset
python parking_lot_anomaly_cli.py train --data-dir synthetic_dataset --epochs 50
python parking_lot_anomaly_cli.py calibrate --model-path anomaly_detector_model.keras --data-dir synthetic_dataset --percentile 99.5
python parking_lot_anomaly_cli.py detect-video --video-path path_to_test_video.mp4
```

### Option 3: Individual scripts
```bash
python video_to_frames.py
python synthetic_data_generator.py
python anomaly_detector.py
python inference.py
```

## Results
The project produced successful anomaly detection outputs on sample test videos and generated labeled video results.

### Available output examples
- [anomaly_output_labeled.mp4](anomaly_output_labeled.mp4)
- [normal_output_labeled.mp4](normal_output_labeled.mp4)
- [detection_output.mp4](detection_output.mp4)
- [deck_assets/normal_confirmed_frame.jpg](deck_assets/normal_confirmed_frame.jpg)
- [deck_assets/anomaly_confirmed_frame.jpg](deck_assets/anomaly_confirmed_frame.jpg)

### Notes on results
- Normal behavior shows low reconstruction error.
- Suspicious or abnormal behavior produces significantly higher reconstruction error.
- The model can be used for both offline video analysis and future real-time monitoring.

## Performance Metrics
Based on the current evaluation results:
- Accuracy: 1.00
- Precision: 1.00
- Recall: 1.00
- F1 Score: 1.00
- False Positive Rate: 0.00
- Threshold Separation Factor: 8.00
- Final Training Loss: 0.0022
- Final Validation Loss: 0.0023

## Future Work
- Improve real-time detection speed and efficiency.
- Add alert notifications and dashboard integration.
- Expand the dataset with more diverse normal and abnormal scenarios.
- Compare autoencoder performance with YOLO-based or hybrid approaches.
- Deploy the system for live surveillance and smart parking applications.

## Team Members
- Hasnain Thahiem (Project Author)
- Additional team members can be added here

## Supervisor
- Supervisor name to be added

## Demo Video Link
- Demo videos are available in the project folder:
  - [anomaly_output_labeled.mp4](anomaly_output_labeled.mp4)
  - [normal_output_labeled.mp4](normal_output_labeled.mp4)

## Project Report PDF
- Report PDF not available in the workspace yet.
- If available, add it to the project root and update this section.

## References / Acknowledgements
- TensorFlow and Keras documentation
- OpenCV documentation
- scikit-learn documentation
- Research work on unsupervised anomaly detection using autoencoders
- Thanks to the project supervisor and all contributors involved in the development of this system
