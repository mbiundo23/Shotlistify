import os
import cv2
import pandas as pd
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from shotClassifier import ShotClassifier

def detect_scenes(video_path, output_dir='shots', threshold=20.0):
    os.makedirs(output_dir, exist_ok=True)

    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    shot_classifier = ShotClassifier()

    video_manager.set_downscale_factor()
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)

    scene_list = scene_manager.get_scene_list()
    print(f"Detected {len(scene_list)} shots.")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    shotlist = []

    for i, (start_time, end_time) in enumerate(scene_list):
        start_frame = start_time.get_frames()
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        success, frame = cap.read()
        if not success:
            continue

        # Save frame as image
        timestamp = start_time.get_seconds()
        img_filename = f"shot_{i+1:03}.jpg"
        img_path = os.path.join(output_dir, img_filename)
        cv2.imwrite(img_path, frame)

        shotlist.append({
            'Shot Number': i + 1,
            'Start Time': f"{timestamp:.2f} sec",
            'Image': img_filename,
            'ShotType': shot_classifier.classify(img_path)
        })

    cap.release()

    # Save shotlist to CSV
    df = pd.DataFrame(shotlist)
    csv_path = os.path.join(output_dir, 'shotlist.csv')
    df.to_csv(csv_path, index=False)
    print(f"Shotlist saved to {csv_path}")
    for element in sorted(os.listdir(output_dir)):
        print(element)

    return scene_list

# Example usage
if __name__ == '__main__':
    video_path = 'PiPhiRushRevisions.mp4'  # Replace with your video file
    detect_scenes(video_path)
