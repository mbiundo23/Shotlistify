import cv2
from ultralytics import YOLO



class ShotClassifier:

    def __init__(self):
        self.keypoints = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle"
        ]
        self.model = YOLO("yolov8n-pose.pt")

    def get_label(self,keypoints):
        visible = {name: False for name in self.keypoints}
        
        for i, (x, y, conf) in enumerate(keypoints):
            if conf > 0.3:  # confidence threshold
                visible[self.keypoints[i]] = True
        
        # Heuristic rules
        if visible["nose"] and not visible["left_shoulder"] and not visible["right_shoulder"]:
            if visible["left_ear"] or visible["right_ear"]:
                return "Close UP"
            else:
                return "Extreme Close UP"
        elif visible["left_shoulder"] or visible["right_shoulder"]:
            if visible["left_hip"] or visible["right_hip"]:
                if visible["left_ankle"] or visible["right_ankle"]:
                    return "Full body"
                else:
                    return "Waist-up"
            else:
                return "Head and Shoulders"
        return "Unknown"

    # Draw results
    # Load image
    def classify(self, filepath):
        image = cv2.imread(filepath)
        label = []
        # Run inference
        results = self.model(image)
        if results:
            for person in results[0].keypoints:
                keypoints = person.data[0].tolist()  # [ [x, y, conf], ... ]
                label.append(self.get_label(keypoints))
            return label
        else:
            return None

        # # Draw keypoints
        # for x, y, conf in keypoints:
        #     if conf > 0.3:
        #         cv2.circle(image, (int(x), int(y)), 3, (255, 255, 0), 1)

        # # Draw label (near nose)
        # nose_x, nose_y, _ = keypoints[0]
        # cv2.putText(image, label, (int(nose_x), int(nose_y - 10)),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Show result
    #cv2.imshow("Person Visibility Classification", image)
    #cv2.waitKey(0)
    #cv2.destroyAllWindows()
