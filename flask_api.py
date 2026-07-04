from flask import Flask, request, jsonify
import pickle
import numpy as np
from typing import Dict, Any
import traceback

app = Flask(__name__)


# Variáveis globais para o modelo
model_package = None

def load_model(model_path='TP2/sign_language_model.pkl'):
    """
    Carrega o modelo e componentes necessários.
    
    Args:
        model_path: Caminho para o arquivo .pkl do modelo
        
    Returns:
        Dicionário com modelo, scaler e label_encoder
    """
    global model_package
    
    try:
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        
        print("="*60)
        print("MODELO CARREGADO COM SUCESSO")
        print("="*60)
        print(f"Modelo: {model_package.get('model_name', 'Unknown')}")
        print(f"Features esperadas: {len(model_package.get('feature_names', []))}")
        print(f"Classes: {list(model_package['label_encoder'].classes_)}")
        print("="*60)
        
        return True
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
        traceback.print_exc()
        return False


def validate_landmarks(landmarks_data: Dict[str, Any]) -> tuple:
    """
    Valida e extrai landmarks do request.
    
    Args:
        landmarks_data: Dicionário com landmarks
        
    Returns:
        (success: bool, landmarks: np.ndarray ou mensagem de erro)
    """
    try:
        # Espera-se um dicionário com landmarks normalizados
        # Formato: {'landmarks_normalized': [[x, y, z], ...]} ou coordenadas flat
        
        if 'landmarks_normalized' in landmarks_data:
            landmarks = landmarks_data['landmarks_normalized']
        elif 'landmarks' in landmarks_data:
            landmarks = landmarks_data['landmarks']
        else:
            # Tentar extrair diretamente como array
            landmarks = landmarks_data
        
        # Converter para numpy array
        landmarks = np.array(landmarks)
        
        # Verificar dimensões
        # Esperado: 21 landmarks com 3 coordenadas (x, y, z) = 63 features
        if landmarks.shape == (21, 3):
            # Flatten para (63,)
            landmarks = landmarks.flatten()
        elif landmarks.shape != (63,):
            return False, f"Formato inválido. Esperado (21, 3) ou (63,), recebido {landmarks.shape}"
        
        # Verificar se valores estão normalizados (0-1 aproximadamente)
        if landmarks.min() < -1 or landmarks.max() > 2:
            return False, "Coordenadas devem estar normalizadas (valores entre 0 e 1)"
        
        return True, landmarks.reshape(1, -1)
        
    except Exception as e:
        return False, f"Erro ao processar landmarks: {str(e)}"


@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint para verificar se a API está funcionando."""
    if model_package is None:
        return jsonify({
            'status': 'error',
            'message': 'Modelo não carregado'
        }), 503
    
    return jsonify({
        'status': 'ok',
        'model': model_package.get('model_name', 'Unknown'),
        'classes': list(model_package['label_encoder'].classes_)
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint principal para classificação de gestos.
    
    Espera JSON com formato:
    {
        "landmarks_normalized": [[x, y, z], ...] ou [x1, y1, z1, x2, y2, z2, ...]
    }
    
    Retorna:
    {
        "success": true,
        "prediction": "A",
        "confidence": 0.95,
        "probabilities": {"A": 0.95, "B": 0.03, ...}
    }
    """
    try:
        # Verificar se modelo está carregado
        if model_package is None:
            return jsonify({
                'success': False,
                'error': 'Modelo não carregado'
            }), 503
        
        # Obter dados do request
        if not request.is_json:
            return jsonify({
                'success': False,
                'error': 'Content-Type deve ser application/json'
            }), 400
        
        data = request.get_json()
        
        # Validar e extrair landmarks
        valid, result = validate_landmarks(data)
        if not valid:
            return jsonify({
                'success': False,
                'error': result
            }), 400
        
        landmarks = result
        
        # Normalizar com o scaler
        landmarks_scaled = model_package['scaler'].transform(landmarks)
        
        # Fazer predição
        prediction_encoded = model_package['model'].predict(landmarks_scaled)[0]
        prediction_letter = model_package['label_encoder'].inverse_transform([prediction_encoded])[0]
        
        # Obter probabilidades (se disponível)
        try:
            probas = model_package['model'].predict_proba(landmarks_scaled)[0]
            confidence = float(probas[prediction_encoded])
            
            # Criar dicionário de probabilidades
            classes = model_package['label_encoder'].classes_
            probabilities = {
                classes[i]: float(probas[i]) 
                for i in range(len(classes))
            }
            
            # Ordenar por probabilidade
            probabilities = dict(sorted(probabilities.items(), 
                                       key=lambda x: x[1], 
                                       reverse=True))
            
        except AttributeError:
            # Modelo não tem predict_proba
            confidence = 1.0
            probabilities = {prediction_letter: 1.0}
        
        # Retornar resultado
        response = {
            'success': True,
            'prediction': prediction_letter,
            'confidence': confidence,
            'probabilities': probabilities
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"Erro na predição: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Erro interno: {str(e)}'
        }), 500


@app.route('/info', methods=['GET'])
def model_info():
    """Retorna informações sobre o modelo."""
    if model_package is None:
        return jsonify({
            'success': False,
            'error': 'Modelo não carregado'
        }), 503
    
    return jsonify({
        'success': True,
        'model_name': model_package.get('model_name', 'Unknown'),
        'classes': list(model_package['label_encoder'].classes_),
        'num_features': len(model_package.get('feature_names', [])),
        'feature_format': '21 landmarks × 3 coordinates (x, y, z) = 63 features'
    }), 200


@app.errorhandler(404)
def not_found(error):
    """Handler para rotas não encontradas."""
    return jsonify({
        'success': False,
        'error': 'Endpoint não encontrado',
        'available_endpoints': ['/health', '/predict', '/info']
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handler para erros internos."""
    return jsonify({
        'success': False,
        'error': 'Erro interno do servidor'
    }), 500


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='API Flask para Classificação de Língua Gestual')
    parser.add_argument('--model', type=str, default='sign_language_model.pkl',
                       help='Caminho para o modelo (.pkl)')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host da API')
    parser.add_argument('--port', type=int, default=5000,
                       help='Porta da API')
    parser.add_argument('--debug', action='store_true',
                       help='Modo debug')
    
    args = parser.parse_args()
    
    # Carregar modelo
    if not load_model(args.model):
        print("ERRO: Não foi possível carregar o modelo. Verifique o caminho.")
        exit(1)
    
    # Iniciar servidor
    print("\n" + "="*60)
    print("INICIANDO SERVIDOR FLASK")
    print("="*60)
    print(f"Host: {args.host}")
    print(f"Porta: {args.port}")
    print(f"Debug: {args.debug}")
    print("="*60)
    print("\nEndpoints disponíveis:")
    print(f"  GET  http://{args.host}:{args.port}/health")
    print(f"  GET  http://{args.host}:{args.port}/info")
    print(f"  POST http://{args.host}:{args.port}/predict")
    print("="*60 + "\n")
    
    app.run(host=args.host, port=args.port, debug=args.debug)