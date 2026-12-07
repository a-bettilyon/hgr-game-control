#use if using xpu insted of gpu to format weights 
from ultralytics import YOLO
model = YOLO(r"D:\YOLOv8n\weights\best.pt")
export_path = model.export(format="openvino", imgsz=640)
print(export_path)



