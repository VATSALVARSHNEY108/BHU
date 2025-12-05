from ultralytics import YOLO

def main():
    model = YOLO("runs/train/exp/weights/vatsal.pt")
    metrics = model.val(data="military_dataset.yaml")
    print(metrics)

if __name__ == "__main__":
    main()
