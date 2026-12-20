import argparse
import json
import cv2
import numpy as np

def draw_box(frame, corners, name, color):
    """Draw a single bounding box on the frame"""
    # Convert corners to integer points
    pts = np.array([[int(x), int(y)] for x, y, _ in corners], np.int32)
    
    # Draw box
    cv2.polylines(frame, [pts], True, color, 2)
    
    # Add label
    x, y = pts[3]  # Top-left corner
    cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def main(args):
    # Load tracking data
    with open(args.tracks, 'r') as f:
        track_data = json.load(f)
    
    # Open input video
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.input}")
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
    
    # Colors for different classes (BGR format)
    colors = {
        'left': (0, 255, 0),   # Green for left hand
        'right': (0, 0, 255)   # Red for right hand
    }
    
    # Group boxes by frame number
    frame_boxes = {}
    for box in track_data['boxes']:
        # Extract frame number from box name (e.g., "left_000042" → 42)
        class_name, frame_num = box['name'].split('_')
        frame_num = int(frame_num)
        
        if frame_num not in frame_boxes:
            frame_boxes[frame_num] = []
        
        frame_boxes[frame_num].append((box['corners'], box['name'], class_name))
    
    # Process each frame
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Draw boxes for this frame if any
        if frame_idx in frame_boxes:
            for corners, name, class_name in frame_boxes[frame_idx]:
                draw_box(frame, corners, name, colors[class_name])
        
        # Write frame
        out.write(frame)
        
        # Progress update
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{total_frames} frames")
        
        frame_idx += 1
    
    # Cleanup
    cap.release()
    out.release()
    print(f"Done! Output saved to: {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize tracking results on video')
    parser.add_argument('--input', required=True, help='Path to input video')
    parser.add_argument('--tracks', required=True, help='Path to byte_track_output.json')
    parser.add_argument('--output', required=True, help='Path for output video')
    args = parser.parse_args()
    
    main(args)
