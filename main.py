import os
import argparse
from pathlib import Path
from detector import YOLODetector
from utils import (
    create_directories, load_image, save_detection_image,
    display_results, get_image_files, get_filename_from_path
)
from config import config

def process_single_image(detector, image_path, show_result=True, save_result=True):
    """
    Processa uma única imagem
    
    Args:
        detector: Detector YOLO inicializado
        image_path: Caminho da imagem
        show_result: Mostrar resultado na tela
        save_result: Salvar resultado
    """
    # Converter para string se for Path
    if isinstance(image_path, Path):
        image_path = str(image_path)
    
    print(f"\n🔍 Processando: {image_path}")
    
    try:
        # Carregar imagem
        image = load_image(image_path)
        
        # Detectar objetos
        results, detections = detector.detect(image)
        
        # Mostrar resumo
        detector.print_detection_summary(detections)
        
        if detections:
            # Desenhar detecções
            image_with_boxes = detector.draw_detections(image, detections)
            
            # Salvar resultado
            if save_result:
                filename = get_filename_from_path(image_path)
                save_detection_image(image_with_boxes, filename)
            
            # Mostrar resultado
            if show_result:
                display_results(image_with_boxes, detections, detector.classes)
        else:
            print("📭 Nenhum objeto detectado na imagem.")
        
        return detections
        
    except Exception as e:
        print(f"❌ Erro ao processar imagem: {e}")
        return []

def process_multiple_images(detector, image_paths, show_result=False, save_result=True):
    """
    Processa múltiplas imagens
    
    Args:
        detector: Detector YOLO inicializado
        image_paths: Lista de caminhos das imagens
        show_result: Mostrar resultado na tela
        save_result: Salvar resultado
    """
    print(f"\n🔄 Processando {len(image_paths)} imagens...")
    
    total_detections = 0
    processed_images = 0
    
    for image_path in image_paths:
        detections = process_single_image(
            detector, 
            image_path, 
            show_result=show_result, 
            save_result=save_result
        )
        
        if detections:
            total_detections += len(detections)
        processed_images += 1
    
    print(f"\n✅ Processamento concluído!")
    print(f"   • Imagens processadas: {processed_images}")
    print(f"   • Total de objetos detectados: {total_detections}")

def main():
    # Configurar argumentos de linha de comando
    parser = argparse.ArgumentParser(description='Detecção de objetos com YOLO')
    parser.add_argument('--image', type=str, help='Caminho para uma imagem específica')
    parser.add_argument('--dir', type=str, help='Diretório com imagens para processar')
    parser.add_argument('--model', type=str, default=config.YOLO_MODEL, 
                       help='Modelo YOLO a ser usado')
    parser.add_argument('--conf', type=float, default=config.CONFIDENCE_THRESHOLD,
                       help='Limiar de confiança')
    parser.add_argument('--no-save', action='store_true', 
                       help='Não salvar resultados')
    parser.add_argument('--show', action='store_true',
                       help='Mostrar resultados na tela')
    
    args = parser.parse_args()
    
    # Criar diretórios necessários
    create_directories()
    
    # Inicializar detector
    print("\n🚀 Inicializando sistema de detecção YOLO...")
    detector = YOLODetector(model_path=args.model)
    
    # Processar imagens
    if args.image:
        # Processar imagem específica
        if os.path.exists(args.image):
            process_single_image(
                detector, 
                args.image, 
                show_result=args.show, 
                save_result=not args.no_save
            )
        else:
            print(f"❌ Imagem não encontrada: {args.image}")
    
    elif args.dir:
        # Processar diretório
        if os.path.exists(args.dir):
            image_files = get_image_files(args.dir)
            if image_files:
                process_multiple_images(
                    detector, 
                    image_files, 
                    show_result=args.show, 
                    save_result=not args.no_save
                )
            else:
                print(f"📭 Nenhuma imagem encontrada em: {args.dir}")
        else:
            print(f"❌ Diretório não encontrado: {args.dir}")
    
    else:
        # Processar imagens do diretório padrão
        image_files = get_image_files()
        
        if image_files:
            print(f"\n📸 Encontradas {len(image_files)} imagens para processar:")
            for img in image_files:
                # img já é string agora
                print(f"   • {os.path.basename(img)}")
            
            response = input("\nDeseja processar todas? (s/N): ")
            
            if response.lower() == 's':
                process_multiple_images(
                    detector, 
                    image_files, 
                    show_result=args.show, 
                    save_result=not args.no_save
                )
            else:
                print("Operação cancelada.")
        else:
            print(f"\n📭 Nenhuma imagem encontrada em: {config.IMAGES_DIR}")
            print(f"Por favor, adicione imagens em: {config.IMAGES_DIR}")

if __name__ == "__main__":
    main()