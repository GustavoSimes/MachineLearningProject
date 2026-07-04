import cv2
import numpy as np
import requests
import json
import time
from hand_landmark_extractor import HandLandmarkExtractor
from collections import deque
import tkinter as tk
from tkinter import ttk

class SignLanguageClient:
    """Cliente para classificação de língua gestual em tempo real."""
    
    def __init__(self, api_url='http://localhost:5000', 
                 camera_index=0,
                 frame_width=640,
                 frame_height=480):
        """
        Args:
            api_url: URL base da API Flask
            camera_index: Índice da câmara
            frame_width: Largura do frame
            frame_height: Altura do frame
        """
        self.api_url = api_url
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Inicializar extrator de landmarks
        self.extractor = HandLandmarkExtractor(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            suppress_warnings=True
        )
        
        # Histórico de previsões para suavização
        self.prediction_history = deque(maxlen=5)
        
        # Estado
        self.running = False
        self.show_landmarks = True
        self.show_info = True
        
    def check_api_connection(self):
        """Verifica se a API está acessível."""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=2)
            if response.status_code == 200:
                data = response.json()
                print("="*60)
                print("CONEXÃO COM API ESTABELECIDA")
                print("="*60)
                print(f"Status: {data.get('status')}")
                print(f"Modelo: {data.get('model')}")
                print(f"Classes: {data.get('classes')}")
                print("="*60)
                return True
            else:
                print(f"ERRO: API retornou status {response.status_code}")
                return False
        except requests.exceptions.RequestException as e:
            print(f"ERRO: Não foi possível conectar à API: {e}")
            print(f"Verifique se o servidor Flask está rodando em {self.api_url}")
            return False
    
    def predict_gesture(self, landmarks_normalized):
        """
        Envia landmarks para a API e obtém Previsão.
        
        Args:
            landmarks_normalized: Array numpy (21, 3) com coordenadas normalizadas
            
        Returns:
            Dicionário com resultado ou None em caso de erro
        """
        try:
            # Preparar dados para envio
            payload = {
                'landmarks_normalized': landmarks_normalized.tolist()
            }
            
            # Fazer request
            response = requests.post(
                f"{self.api_url}/predict",
                json=payload,
                timeout=1
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"Erro na API: {response.status_code}")
                return None
                
        except requests.exceptions.RequestException as e:
            print(f"Erro ao comunicar com API: {e}")
            return None
    
    def get_smoothed_prediction(self, current_prediction):
        """
        Suaviza previsões usando histórico.
        
        Args:
            current_prediction: Letra predita atualmente
            
        Returns:
            Letra mais frequente no histórico
        """
        self.prediction_history.append(current_prediction)
        
        if len(self.prediction_history) < 3:
            return current_prediction
        
        # Retornar letra mais frequente
        from collections import Counter
        counter = Counter(self.prediction_history)
        return counter.most_common(1)[0][0]
    
    def draw_ui(self, frame, prediction_result, fps, hands_detected):
        """
        Desenha interface no frame.
        
        Args:
            frame: Frame do vídeo
            prediction_result: Resultado da API
            fps: FPS atual
            hands_detected: Número de mãos detectadas
        """
        height, width = frame.shape[:2]
        
        # Fundo semi-transparente para texto
        overlay = frame.copy()
        
        if self.show_info:
            # Painel superior
            cv2.rectangle(overlay, (0, 0), (width, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            # FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Mãos detectadas
            color = (0, 255, 0) if hands_detected > 0 else (0, 0, 255)
            cv2.putText(frame, f"Maos detectadas: {hands_detected}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Ajuda
            cv2.putText(frame, "Q: Sair | L: Landmarks | I: Info | S: Screenshot", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Previsão
        if prediction_result and prediction_result.get('success'):
            prediction = prediction_result.get('prediction', '?')
            confidence = prediction_result.get('confidence', 0.0)
            
            # Previsão suavizada
            smoothed = self.get_smoothed_prediction(prediction)
            
            # Painel lateral direito
            panel_width = 250
            overlay = frame.copy()
            cv2.rectangle(overlay, (width - panel_width, 0), 
                         (width, height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            # Letra grande
            cv2.putText(frame, smoothed, 
                       (width - panel_width + 50, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 5, (0, 255, 0), 10)
            
            # Confiança
            conf_text = f"{confidence*100:.1f}%"
            cv2.putText(frame, conf_text,
                       (width - panel_width + 60, 200),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Top 3 previsões
            probabilities = prediction_result.get('probabilities', {})
            y_pos = 280
            cv2.putText(frame, "Top 3:",
                       (width - panel_width + 10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            for i, (letter, prob) in enumerate(list(probabilities.items())[:3]):
                y_pos += 30
                text = f"{i+1}. {letter}: {prob*100:.1f}%"
                cv2.putText(frame, text,
                           (width - panel_width + 10, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """Executa a aplicação cliente."""
        
        # Verificar conexão com API
        if not self.check_api_connection():
            print("\nERRO: Não é possível iniciar sem conexão com a API.")
            print("Inicie o servidor Flask primeiro:")
            print("  python flask_api.py")
            return
        
        # Abrir câmara
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("ERRO: Não foi possível abrir a câmara")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        print("\n" + "="*60)
        print("APLICAÇÃO INICIADA")
        print("="*60)
        print("Controles:")
        print("  Q: Sair")
        print("  L: Mostrar/ocultar landmarks")
        print("  I: Mostrar/ocultar informações")
        print("  S: Salvar screenshot")
        print("="*60 + "\n")
        
        self.running = True
        prev_time = time.time()
        prediction_result = None
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Espelhar para experiência mais natural
                frame = cv2.flip(frame, 1)
                
                # Extrair landmarks
                hands_data = self.extractor.process_image_landmarks(frame)
                
                # Processar se mão detectada
                if hands_data:
                    hand_data = hands_data[0]  # Primeira mão
                    landmarks_norm = hand_data.get('landmarks_normalized')
                    
                    if landmarks_norm is not None:
                        # Fazer Previsão via API
                        prediction_result = self.predict_gesture(landmarks_norm)
                        
                        # Desenhar landmarks se ativado
                        if self.show_landmarks:
                            frame = self.extractor.draw_landmarks(frame, hands_data)
                else:
                    # Limpar histórico se não há detecção
                    if len(self.prediction_history) > 0:
                        self.prediction_history.clear()
                    prediction_result = None
                
                # Calcular FPS
                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time
                
                # Desenhar UI
                frame = self.draw_ui(frame, prediction_result, fps, len(hands_data))
                
                # Mostrar frame
                cv2.imshow('Sign Language Detector', frame)
                
                # Processar teclas
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                elif key == ord('l'):
                    self.show_landmarks = not self.show_landmarks
                    print(f"Landmarks: {'ON' if self.show_landmarks else 'OFF'}")
                elif key == ord('i'):
                    self.show_info = not self.show_info
                    print(f"Info: {'ON' if self.show_info else 'OFF'}")
                elif key == ord('s'):
                    filename = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Screenshot salvo: {filename}")
                    
        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário")
        finally:
            self.running = False
            cap.release()
            self.extractor.close()
            cv2.destroyAllWindows()
            print("\nAplicação encerrada")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Cliente para Detecção de Língua Gestual')
    parser.add_argument('--api-url', type=str, default='http://localhost:5000',
                       help='URL da API Flask')
    parser.add_argument('--camera', type=int, default=0,
                       help='Índice da câmara')
    parser.add_argument('--width', type=int, default=640,
                       help='Largura do frame')
    parser.add_argument('--height', type=int, default=480,
                       help='Altura do frame')
    
    args = parser.parse_args()
    
    # Criar e executar cliente
    client = SignLanguageClient(
        api_url=args.api_url,
        camera_index=args.camera,
        frame_width=args.width,
        frame_height=args.height
    )
    
    client.run()