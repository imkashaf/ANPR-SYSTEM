import os         #file handlin
import cv2       #img and vid process
import numpy as np         #array calc
import pandas as pd        #excel files
import easyocr        #read text frm img
from ultralytics import YOLO          #detect no plate


class ANPRSystem:

    def __init__(
            self,
            model_path=r"D:\ANPR\best.pt",
            frame_callback=None,
            plate_callback=None,
            log_callback=None,
            progress_callback=None
    ):

        self.model_path = model_path

        self.frame_callback = frame_callback
        self.plate_callback = plate_callback
        self.log_callback = log_callback
        self.progress_callback = progress_callback

        self.frame_skip = 3
        self.detection_conf = 0.4
        self.ocr_conf_thresh = 0.5
        self.min_plate_len = 4
        self.max_plate_len = 12
        self.min_text_prob = 0.10
        self.min_box_width_ratio = 0.04

        self.char_replacements = {
            'O': '0',
            'S': '5',
            'I': '1',
            'Z': '2'
        }

        self.plate_detector = None

        self.log("Loading OCR...")

        try:
            self.ocr_reader = easyocr.Reader(
                ['en'],
                gpu=False
            )

            self.log("OCR Ready")

        except Exception as e:

            self.log(f"OCR Error: {e}")
            self.ocr_reader = None

    # ---------------------------------------------------------
    def log(self, msg):

        print(msg)

        if self.log_callback:
            self.log_callback(msg)

    # ---------------------------------------------------------
    def load_model(self):

        if self.plate_detector:
            return True

        if not os.path.exists(self.model_path):

            self.log(f"Model not found:\n{self.model_path}")
            return False

        try:

            self.log("Loading YOLO model...")

            self.plate_detector = YOLO(self.model_path)

            self.log("YOLO Ready")

            return True

        except Exception as e:

            self.log(f"Model Error: {e}")
            return False

    # ---------------------------------------------------------
    def draw_box_with_label(
            self,
            frame,
            x1,
            y1,
            x2,
            y2,
            label,
            color=(0, 255, 0)
    ):

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        if label and label != "?":

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
            ty = max(y1 - 5, th + 2)
            cv2.rectangle(frame, (x1 - 2, ty - th - 2), (x1 + tw + 4, ty + 2), (0, 0, 0), -1)
            cv2.putText(frame, label, (x1, ty), font, font_scale, color, thickness)

    # ---------------------------------------------------------
    def read_license_plate_fast(self, crop):

        if crop is None or crop.size == 0:
            return None, None

        try:
            big = cv2.resize(crop, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
            dets = self.ocr_reader.readtext(big)
            for _, text, score in dets:
                if score < self.ocr_conf_thresh:
                    continue
                text = text.upper().replace(' ', '').replace('-', '').strip()
                clean = ''.join(c for c in text if c.isalnum())
                if len(clean) >= 3:
                    return clean, score
        except Exception as e:
            print(f"OCR error in video crop: {e}")
            
        return None, None

    # ---------------------------------------------------------
    def clean_and_zoom(self, img, bbox):
        try:
            coords = np.array(bbox).astype(int)
            x_min, y_min = np.min(coords, axis=0)
            x_max, y_max = np.max(coords, axis=0)
            h, w = img.shape[:2]
            crop = img[max(0, y_min-10):min(h, y_max+10), max(0, x_min-10):min(w, x_max+10)]
            if crop.size == 0:
                return None
            zoomed = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(zoomed, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            return thresh
        except Exception as e:
            print(f"Image preprocessing error: {e}")
            return None

    # ---------------------------------------------------------
    def score_plate(self, text):
        score = 0
        if any(c.isalpha() for c in text):
            score += 1
        if any(c.isdigit() for c in text):
            score += 1
        if self.min_plate_len <= len(text) <= self.max_plate_len:
            score += 1
        return score

    # ---------------------------------------------------------
    def process_video(self, video_path):

        if not self.load_model():
            return

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():

            self.log("Cannot open video")
            return

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        output_video = os.path.join(
            os.path.dirname(video_path),
            "out_fast.mp4"
        )

        writer = cv2.VideoWriter(
            output_video,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps,
            (width, height)
        )

        frame_no = 0
        processed = 0
        detected_plates = {}

        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_no += 1

                if frame_no % self.frame_skip:
                    writer.write(frame)
                    continue

                processed += 1
                display = frame.copy()
                results = self.plate_detector(frame, conf=self.detection_conf, verbose=False)[0]

                for plate in results.boxes.data.tolist():
                    x1, y1, x2, y2, det_score, _ = plate
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    pad = 3
                    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                    cx2, cy2 = min(width, x2 + pad), min(height, y2 + pad)
                    crop = frame[cy1:cy2, cx1:cx2]
                    if crop.size == 0:
                        continue

                    plate_text, plate_score = self.read_license_plate_fast(crop)
                    
                    if plate_text:
                        if plate_text not in detected_plates:
                            detected_plates[plate_text] = {
                                "frame": frame_no,
                                "confidence": plate_score
                            }
                            if self.plate_callback:
                                self.plate_callback(plate_text, plate_score, frame_no)
                        self.draw_box_with_label(display, x1, y1, x2, y2, plate_text)
                    else:
                        self.draw_box_with_label(display, x1, y1, x2, y2, "?", (0, 200, 200))

                writer.write(display)

                if self.frame_callback:
                    self.frame_callback(display)

                if self.progress_callback:
                    percent = (frame_no / total_frames) * 100
                    self.progress_callback(percent)

        finally:

            cap.release()
            writer.release()

        if detected_plates:

            excel_file = os.path.join(
                os.path.dirname(video_path),
                "license_plates_fast.xlsx"
            )

            pd.DataFrame([
                {
                    "License Plate": p,
                    "Confidence": round(info["confidence"], 3),
                    "First Frame": info["frame"]
                }
                for p, info in detected_plates.items()
            ]).to_excel(
                excel_file,
                index=False
            )

            self.log(f"{len(detected_plates)} plates saved.")
            for p in detected_plates:
                self.log(f"  {p}")

    # ---------------------------------------------------------
    def process_image(self, image_path):

        try:
            img = cv2.imread(image_path)
            if img is None:
                self.log("Cannot open image")
                return
        except Exception as e:
            self.log(f"Image read error: {e}")
            return

        h_orig, w_orig = img.shape[:2]
        
        try:
            results = self.ocr_reader.readtext(img)
        except Exception as e:
            self.log(f"OCR error: {e}")
            return

        best_candidate = None
        best_score = -1

        for (bbox, text, prob) in results:
            if prob < self.min_text_prob:
                continue
            
            box_w = abs(bbox[1][0] - bbox[0][0])
            if box_w < (w_orig * self.min_box_width_ratio):
                continue

            enhanced = self.clean_and_zoom(img, bbox)
            if enhanced is None:
                continue

            try:
                refined = self.ocr_reader.readtext(enhanced)
            except:
                refined = []

            final_text = refined[0][1] if refined else text
            final_text = final_text.upper()
            for old, new in self.char_replacements.items():
                final_text = final_text.replace(old, new)
            final_text = "".join(e for e in final_text if e.isalnum())

            if len(final_text) < self.min_plate_len:
                continue

            score = self.score_plate(final_text)
            if score > best_score:
                best_score = score
                best_candidate = (bbox, final_text, prob)

        result_img = img.copy()
        
        if best_candidate:
            bbox, final_text, prob = best_candidate
            tl = tuple(map(int, bbox[0]))
            br = tuple(map(int, bbox[2]))
            cv2.rectangle(result_img, tl, br, (0, 255, 0), 3)
            cv2.putText(result_img, final_text, (tl[0], tl[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

            output_dir = os.path.dirname(image_path) or '.'
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            excel_path = os.path.join(output_dir, f"plates_{base_name}.xlsx")
            df = pd.DataFrame([{'Plate Number': final_text, 'Confidence': round(prob, 3), 'Score': best_score}])
            df.to_excel(excel_path, index=False)
            
            self.log(f"Plate: {final_text} ({round(prob*100,1)}%)")
            
            if self.plate_callback:
                self.plate_callback(final_text, prob, 0)

        else:
            self.log("No plate detected")

        output_path = os.path.join(os.path.dirname(image_path) or '.', f"result_{os.path.basename(image_path)}")
        cv2.imwrite(output_path, result_img)

        if self.frame_callback:
            self.frame_callback(result_img)