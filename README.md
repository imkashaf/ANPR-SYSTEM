# PlateVision // Netrunner Ingestion Deck

An asynchronous, end-to-end Automatic Number Plate Recognition (ANPR) desktop application designed for real-time video stream telemetry processing.

## ⚡ Tech Stack & Architecture
* **Inference Core:** YOLOv8 (Object Detection) + EasyOCR (Text Extraction)
* **Backend:** Python with strict multi-threading isolation to prevent GUI lockup
* **Frontend Container:** `pywebview` utilizing a custom HTML5/CSS3 canvas layer
* **Analytics Layer:** Chart.js for real-time confidence distributions and anomaly classification splitting

## 🛠️ Key Features
* **Thread Safety:** Python background processing loops feed real-time frames to the frontend via Base64 encoding.
* **Live Dashboards:** Dynamic UI mapping for tracked objects, target registration tables, and model telemetry.
* **Automated Logging:** Automatic serialization of arrays into Excel (`.xlsx`) and `.csv` tracking logs.# ANPR-SYSTEM
Asynchronous ANPR desktop application using YOLOv8, EasyOCR, and pywebview.
