from ultralytics import YOLO

def train():
    model = YOLO('yolov8n.yaml')  

    model.train(
        data='Dataset_Deddos_Berwarna/data.yaml',   
        epochs=300,
        imgsz=720,
        batch=16,
        name='hasil_deddos_berwarna_nano_300',
        project='runs/train',
        device=0
    )

if __name__ == "__main__":
    train()
