from ultralytics import YOLO
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="runs/train/exp/weights/best.pt")
    parser.add_argument("--source", default="military_object_dataset/test/images")
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.predict(source=args.source, imgsz=640, conf=0.25, save=True)

if __name__ == "__main__":
    main()
