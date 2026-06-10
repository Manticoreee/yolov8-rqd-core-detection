# YOLOv8 RQD Core Detection

This repository contains the dataset, trained YOLOv8m model, calibration configuration, and RQD evaluation scripts for automatic rock core detection and Rock Quality Designation estimation.

## Project task

The project detects intact rock core segments from tray images using YOLOv8 and estimates RQD from the detected bounding-box lengths.

## Main model

- Model: YOLOv8m
- Input image size: 640 x 640
- Detection class: core
- Inference weight: weights/yolov8m_best.pt

## Dataset

The dataset used for the main experiment is stored in:

dataset/dataset_core_yolov8_no_houtman_aug_val50

## RQD evaluation

RQD evaluation outputs are stored in:

results/rqd_eval.csv  
results/rqd_eval_metrics.txt

## Main scripts

- tools/build_augmented_val50_dataset.py
- tools/calc_rqd_from_yolo.py
- tools/compare_rqd.py
