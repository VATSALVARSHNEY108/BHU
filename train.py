from ultralytics import YOLO

def main():
    model = YOLO("vatsal.pt")
    model.train(
        data="military_dataset.yaml",
        epochs=50,
        imgsz=640,
        batch=4,
        device="cpu" # gpu hai toh 0 likh lo
    )

if __name__ == "__main__":
    main()
