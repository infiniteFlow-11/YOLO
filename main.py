import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import argparse
import os

def parse_arguments():
    """Parses user-provided command-line arguments."""
    parser = argparse.ArgumentParser(description="License Plate Recognition using YOLOv8 and EasyOCR.")
    parser.add_argument("--source", required=True, help="Path to the input image or video file, or '0' for webcam.")
    return parser.parse_args()

def initialize_models():
    """Initializes and returns the YOLOv8 and EasyOCR models."""
    print("Initializing models...")
    # For this project, we'll use a general pre-trained YOLOv8 nano model.
    # For better accuracy, you should fine-tune this on a license plate dataset.
    yolo_model = YOLO('yolov8n.pt')
    
    # Initialize EasyOCR with English language support.
    # Add 'ch_sim' or other languages if needed.
    ocr_reader = easyocr.Reader(['en'], gpu=True) # Set gpu=False if you don't have a CUDA-enabled GPU
    print("Models initialized successfully.")
    return yolo_model, ocr_reader

def draw_annotations(frame, detections, ocr_results):
    """Draws bounding boxes and OCR text on the frame."""
    if detections is None or detections.boxes is None:
        return frame

    # Create a copy to avoid modifying the original frame
    annotated_frame = frame.copy()
    
    # Define font and colors
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    text_color = (255, 255, 255) # White
    box_color = (0, 255, 0) # Green
    box_thickness = 2
    
    for i, box in enumerate(detections.boxes.xyxy):
        x1, y1, x2, y2 = map(int, box)
        
        # Draw the bounding box
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, box_thickness)
        
        # Get the corresponding OCR text
        plate_text = ocr_results.get(i, "Reading...")

        # Prepare text for display
        label = f"LP: {plate_text}"
        
        # Get text size to draw a filled rectangle as a background for the text
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, 1)
        
        # Position the text background
        text_bg_y1 = y1 - text_height - baseline
        # Ensure the background doesn't go off-screen
        if text_bg_y1 < 0:
            text_bg_y1 = y1 + baseline

        cv2.rectangle(annotated_frame, (x1, text_bg_y1), (x1 + text_width, text_bg_y1 + text_height + baseline), box_color, -1)
        
        # Put the text on the background
        cv2.putText(annotated_frame, label, (x1, text_bg_y1 + text_height + baseline//2), font, font_scale, text_color, 2)
        
    return annotated_frame

def process_frame(frame, yolo_model, ocr_reader):
    """Processes a single frame for license plate detection and OCR."""
    
    # We are looking for objects of class 'car' and 'truck' to find license plates.
    # Note: A model fine-tuned specifically on license plates would detect the plate directly.
    # This example uses a general model, so we detect vehicles first.
    # You can get class IDs from the model's names attribute.
    # Example: print(yolo_model.names) -> {2: 'car', 7: 'truck'}
    vehicle_classes = [2, 7] 
    
    # Perform detection
    detections = yolo_model(frame, classes=vehicle_classes, verbose=False)[0]

    ocr_results = {}
    
    if detections.boxes is not None:
        for i, box in enumerate(detections.boxes.xyxy):
            x1, y1, x2, y2 = map(int, box)
            
            # Crop the detected vehicle region
            vehicle_roi = frame[y1:y2, x1:x2]
            
            # In a real-world scenario, you would now run a second-stage detector
            # on `vehicle_roi` to find the license plate with high precision.
            # For simplicity, we will assume a fixed region or run OCR on a part of it.
            # Let's assume the license plate is in the lower half of the vehicle ROI.
            h, w, _ = vehicle_roi.shape
            plate_roi = vehicle_roi[h//2:, :]

            if plate_roi.size == 0:
                continue

            # Convert to grayscale for better OCR performance
            gray_plate = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
            
            # Perform OCR on the grayscale plate region
            result = ocr_reader.readtext(gray_plate, detail=0, paragraph=False)
            
            if result:
                # Join recognized text parts and clean it up
                plate_text = " ".join(result).upper().replace(" ", "")
                ocr_results[i] = plate_text
            else:
                ocr_results[i] = "N/A"

    # Annotate the original frame with detections and OCR results
    annotated_frame = draw_annotations(frame, detections, ocr_results)
    
    return annotated_frame


def main():
    """Main function to run the ALPR pipeline."""
    args = parse_arguments()
    yolo_model, ocr_reader = initialize_models()

    source = args.source
    if source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open source: {args.source}")
        return
        
    # Create directory to save results if it doesn't exist
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # Check if the source is an image or video
    is_video = True
    if isinstance(source, str) and source.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
        is_video = False

    if is_video:
        # Video processing loop
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            processed_frame = process_frame(frame, yolo_model, ocr_reader)
            
            cv2.imshow("License Plate Recognition", processed_frame)
            
            # Save frame to results folder
            cv2.imwrite(os.path.join(output_dir, f"frame_{frame_count:04d}.jpg"), processed_frame)
            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    else:
        # Single image processing
        ret, frame = cap.read()
        if ret:
            processed_frame = process_frame(frame, yolo_model, ocr_reader)
            cv2.imshow("License Plate Recognition", processed_frame)
            
            # Save the result image
            base_name = os.path.basename(source)
            file_name, file_ext = os.path.splitext(base_name)
            output_path = os.path.join(output_dir, f"{file_name}_processed.jpg")
            cv2.imwrite(output_path, processed_frame)
            print(f"Processed image saved to: {output_path}")

            cv2.waitKey(0) # Wait indefinitely for a key press

    cap.release()
    cv2.destroyAllWindows()
    print("Processing finished.")

if __name__ == "__main__":
    main()
