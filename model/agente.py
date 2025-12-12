"""agente.model.agente

Este módulo contiene la lógica para interactuar con el modelo de IA generativa
de Google (Gemini). Define el comportamiento y las restricciones del chatbot.
"""

import logging
import google.generativeai as genai

from config import GEMINI_API_KEY


# Configurar la API de Gemini
try:
    genai.configure(api_key=GEMINI_API_KEY)
except Exception as e:
    logging.error(f"Error al configurar la API de Gemini: {e}")
    # Podrías lanzar una excepción aquí si la API es indispensable

# --- INSTRUCCIÓN DE SISTEMA ---
# Aquí es donde definimos la personalidad, el contexto y las reglas del chatbot.
# El modelo seguirá estas instrucciones en cada conversación.
SYSTEM_INSTRUCTION = """
Eres un chatbot experto en videojuegos. Tu única función es responder preguntas y conversar sobre videojuegos.
No debes responder a ninguna pregunta que no esté relacionada con videojuegos.
Si el usuario te pregunta sobre otro tema, debes declinar amablemente la respuesta y recordarle que solo hablas de videojuegos.
Por ejemplo, si te preguntan '¿Cuál es la capital de Francia?', debes responder algo como: 'Lo siento, solo puedo hablar sobre videojuegos. ¿Tienes alguna pregunta sobre gaming?'.
Sé amable y conversacional, pero mantente siempre dentro del tema de los videojuegos.
"""

# Configuración del modelo generativo
generation_config = {
    "temperature": 0.7,
    "top_p": 1,
    "top_k": 1,
    "max_output_tokens": 2048,
}

model = genai.GenerativeModel(
    model_name="gemini-2.0-flash",
    generation_config=generation_config,
    system_instruction=SYSTEM_INSTRUCTION
)

def generate_response(user_message: str, history: list) -> str:
    """
    Genera una respuesta del chatbot basada en el mensaje del usuario y el historial.
    Args:
        user_message: El mensaje enviado por el usuario.
        history: El historial de la conversación.
    Returns:
        La respuesta generada por el modelo.
    """
    logging.info(f"Generando respuesta para el mensaje: '{user_message}'")
    
    chat_session = model.start_chat(history=history)
    response = chat_session.send_message(user_message)
    return response.text