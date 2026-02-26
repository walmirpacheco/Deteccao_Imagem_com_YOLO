import cv2
import numpy as np
from ultralytics import YOLO
import torch
from config import Config

class YOLODetector:
    def __init__(self, model_path=Config.YOLO_MODEL):
        """
        Inicializa o detector YOLO
        
        Args:
            model_path: Caminho para o modelo YOLO pré-treinado
        """
        self.model_path = model_path
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.classes = Config.COCO_CLASSES
        self.colors = Config.COLORS
        
        self.load_model()
        
    def load_model(self):
        """Carrega o modelo YOLO"""
        try:
            print(f"🔄 Carregando modelo YOLO: {self.model_path}")
            print(f"📱 Dispositivo: {self.device.upper()}")
            
            self.model = YOLO(self.model_path)
            
            print("✅ Modelo carregado com sucesso!")
            
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
            raise
    
    def detect(self, image, conf_threshold=Config.CONFIDENCE_THRESHOLD, 
               iou_threshold=Config.IOU_THRESHOLD):
        """
        Detecta objetos em uma imagem
        
        Args:
            image: Imagem em formato numpy array (RGB)
            conf_threshold: Limiar de confiança
            iou_threshold: Limiar de IoU para NMS
            
        Returns:
            results: Resultados da detecção
            detections: Lista de detecções [x1, y1, x2, y2, confidence, class_id]
        """
        if self.model is None:
            raise ValueError("Modelo não carregado!")
        
        # Realizar detecção
        results = self.model(
            image, 
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device
        )[0]
        
        # Processar resultados
        detections = []
        if len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confidences = results.boxes.conf.cpu().numpy()
            class_ids = results.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                detections.append({
                    'bbox': box.tolist(),
                    'confidence': float(conf),
                    'class_id': int(cls_id),
                    'class_name': self.classes[cls_id] if cls_id < len(self.classes) else f'class_{cls_id}'
                })
        
        return results, detections
    
    def draw_detections(self, image, detections):
        """
        Desenha as bounding boxes na imagem
        
        Args:
            image: Imagem original
            detections: Lista de detecções
            
        Returns:
            image_with_boxes: Imagem com as bounding boxes desenhadas
        """
        img_copy = image.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            class_id = detection['class_id']
            
            # Extrair coordenadas
            x1, y1, x2, y2 = map(int, bbox)
            
            # Escolher cor baseada na classe
            color = self.colors[class_id % len(self.colors)]
            
            # Desenhar bounding box
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
            
            # Preparar label
            label = f"{class_name}: {confidence:.2f}"
            
            # Calcular tamanho do texto
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            
            # Desenhar fundo do label
            cv2.rectangle(
                img_copy, 
                (x1, y1 - label_height - 10), 
                (x1 + label_width, y1), 
                color, 
                -1
            )
            
            # Desenhar texto
            cv2.putText(
                img_copy, 
                label, 
                (x1, y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (255, 255, 255), 
                2
            )
        
        return img_copy
    
    def print_detection_summary(self, detections):
        """Imprime um resumo das detecções"""
        if not detections:
            print("📭 Nenhum objeto detectado.")
            return
        
        print(f"\n📊 Resumo das Detecções ({len(detections)} objetos):")
        print("-" * 50)
        
        # Agrupar por classe
        class_counts = {}
        for det in detections:
            class_name = det['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        for class_name, count in class_counts.items():
            print(f"   • {class_name}: {count}")
        
        print("-" * 50)
        
        # Detalhes das detecções
        for i, det in enumerate(detections, 1):
            print(f"   {i}. {det['class_name']}: {det['confidence']:.2f}")