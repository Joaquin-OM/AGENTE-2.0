import ollama

# Ya no usamos transformers ni torch, sino la librería de python para Ollama.
# Ollama nos permite ejecutar modelos grandes (LLMs) como Mistral de forma local y eficiente.

def generar_respuesta(pregunta, contexto=""):
    # Creamos la lista de mensajes que le enviaremos al modelo.
    instrucciones = "Eres un asistente útil y amable que responde en español de manera clara y concisa. Si el usuario solo saluda, responde con un saludo breve."
    if contexto:
        instrucciones += f"\n\nAquí tienes información de referencia:\n{contexto}\n\nIMPORTANTE: No sueltes esta información de golpe. Úsala SOLAMENTE si la pregunta del usuario está relacionada con esto. Si el usuario hace otra pregunta, ignora este texto."
        
    mensajes = [
        {"role": "system", "content": instrucciones},
        {"role": "user", "content": pregunta}
    ]
    
    try:
        # Llamamos al modelo 'mistral' mediante Ollama
        # Esta función se conecta a la API local de Ollama (por defecto en el puerto 11434)
        resultado = ollama.chat(
            model='mistral', 
            messages=mensajes
        )
        
        # El resultado es un diccionario. Extraemos el contenido del mensaje generado.
        respuesta = resultado['message']['content']
        
    except Exception as e:
        # Si hay un error (ej. Ollama no está ejecutándose, o Mistral no está descargado), lo capturamos.
        respuesta = f"Error al conectar con Ollama o el modelo Mistral: {str(e)}"
        
    return respuesta.strip()
