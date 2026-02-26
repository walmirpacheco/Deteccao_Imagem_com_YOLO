
import os
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from config import config

def create_directories():
    """Cria os diretórios necessários se não existirem"""
    os.makedirs(config.IMAGES_DIR, exist_ok=True)
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    
    print(f"✅ Diretórios criados/verificados:")
    print(f"   - Imagens: {config.IMAGES_DIR}")
    print(f"   - Outputs: {config.OUTPUTS_DIR}")

def load_image(image_path):
    """Carrega uma imagem do caminho especificado"""
    # Converter para string se for um objeto Path
    if isinstance(image_path, Path):
        image_path = str(image_path)
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")
    
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Não foi possível carregar a imagem: {image_path}")
    
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def save_detection_image(image, filename, output_dir=None):
    """Salva a imagem com as detecções"""
    if output_dir is None:
        output_dir = config.OUTPUTS_DIR
    
    # Garantir que output_dir seja string
    output_dir = str(output_dir)
    
    # Converter RGB para BGR para salvar com OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    output_path = os.path.join(output_dir, f"detected_{filename}")
    cv2.imwrite(output_path, image_bgr)
    
    print(f"✅ Imagem salva: {output_path}")
    return output_path

def get_image_files(directory=None):
    """Retorna lista de imagens no diretório"""
    if directory is None:
        directory = config.IMAGES_DIR
    
    # Garantir que directory seja string
    directory = str(directory)
    
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    # Usar glob com strings em vez de objetos Path
    for ext in extensions:
        # Procurar arquivos com a extensão em minúsculas
        pattern = f"*{ext}"
        image_files.extend([str(p) for p in Path(directory).glob(pattern)])
        
        # Procurar arquivos com a extensão em maiúsculas
        pattern_upper = f"*{ext.upper()}"
        image_files.extend([str(p) for p in Path(directory).glob(pattern_upper)])
    
    return sorted(image_files)

def display_results(image, detections, classes):
    """Exibe os resultados usando matplotlib"""
    plt.figure(figsize=(12, 8))
    plt.imshow(image)
    plt.axis('off')
    plt.title(f"Detecções: {len(detections)} objetos encontrados")
    plt.show()

def get_filename_from_path(path):
    """Extrai o nome do arquivo de um caminho (string ou Path)"""
    if isinstance(path, Path):
        return path.name
    else:
        return os.path.basename(path)