# Vision-Based Autonomous Surface Vessels (ASV) Navigation System Using YOLOv5

This project presents a **vision-based navigation system** that utilizes **YOLOv5** for real-time object detection to support autonomous navigation. The system detects **red and green marker objects** as visual references and computes a **center navigation path** between them.

The generated navigation information is then translated into **maneuver commands** and transmitted to an external controller (Arduino) via serial communication.

---

## 🎯 Project Objectives
- To develop a vision-based autonomous navigation system using deep learning
- To replace conventional color-threshold-based detection with robust object detection
- To generate stable and adaptive maneuver commands from visual cues
- To support autonomous navigation in outdoor or open-path environments

---

## 🧠 System Overview
1. A camera captures real-time visual data from the environment
2. YOLOv5 detects navigation marker objects (red and green)
3. The system calculates the center line between detected markers
4. Path deviation relative to the camera center is analyzed
5. Maneuver commands are sent to the control unit via serial communication

---

## ✨ Key Features
- Real-time object detection using **YOLOv5**
- Region of Interest (ROI) to focus on navigation area
- Visual feedback including bounding boxes, center path, and reference lines
- Direct integration with external control systems (Arduino)

---

## 📌 Notes
This project is intended for **research and development purposes** and can be extended with additional sensors such as IMU, GPS, or advanced control algorithms for improved navigation robustness.
