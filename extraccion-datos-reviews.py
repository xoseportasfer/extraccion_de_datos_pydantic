import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv())
openai_api_key = os.environ["OPENAI_API_KEY"]

from langchain_openai import ChatOpenAI

from langchain_ollama import ChatOllama

llm = ChatOllama(model="mistral", temperature=0)

#llm = ChatOpenAI(model="gpt-3.5-turbo-0125")

from typing import Optional

from langchain_core.pydantic_v1 import BaseModel, Field

reviews_prensa = [
    "Soy Mateo Hernández, de México, y considero que este diario es la mejor fuente para entender la geopolítica actual con objetividad.",
    "Mi nombre es Aiko Tanaka, soy japonesa y aprecio mucho la sección de economía internacional; es muy detallada y precisa.",
    "Elena Rossi desde Italia informa: La suscripción digital vale cada céntimo, especialmente por sus reportajes de investigación profunda.",
    "Soy el francés Jean-Pierre Dubois; aunque el enfoque cultural es excelente, a veces la interfaz web resulta un poco lenta en París.",
    "Me llamo Svetlana Ivanova, soy rusa y valoro que traduzcan las noticias más importantes, facilitando el acceso a información global.",
    "Liam O'Connor de Irlanda reporta que la cobertura de conflictos internacionales es valiente, aunque la app móvil se cierra ocasionalmente.",
    "Soy Fatima Al-Sayed de Egipto y este es el único diario internacional que ofrece una perspectiva equilibrada sobre el Medio Oriente.",
    "Habla Hans Schmidt, de Alemania: El rigor periodístico de este medio es impecable, especialmente en sus análisis de la Unión Europea.",
    "Soy la brasileña Sofia Silva y me encanta la sección de fotografía documental; las imágenes transmiten la realidad del mundo de forma única.",
    "William Smith, estadounidense, comenta que los editoriales ofrecen una visión global que rara vez encuentro en la prensa local de mi país.",
    "Soy Mei Ling desde China y confirmo que la velocidad con la que notifican las noticias de última hora es impresionante.",
    "Me llamo Arjun Patel, soy indio y me gustaría destacar la calidad de los podcasts del diario; son ideales para mi trayecto al trabajo.",
    "Isabella García, de nacionalidad española, opina que el diseño de las infografías ayuda muchísimo a entender datos económicos complejos.",
    "Soy Lars Jensen de Dinamarca; el muro de pago es un poco restrictivo, pero entiendo que el buen periodismo debe ser financiado.",
    "Amara Diop de Senegal menciona que la cobertura de noticias de África es más completa aquí que en cualquier otro medio europeo.",
    "Soy el polaco Piotr Nowak y agradezco que el diario mantenga un archivo histórico digital tan fácil de consultar para mis investigaciones.",
    "Ji-Hoon Kim desde Corea destaca que la sección de tecnología y futuro es visionaria y siempre está un paso por delante.",
    "Soy Youssef Mansour, de Marruecos; la calidad de los artículos de opinión es altísima, invitando siempre a la reflexión profunda.",
    "Clara Müller, de nacionalidad suiza, afirma que la neutralidad con la que se tratan los temas de política internacional es ejemplar.",
    "Grace Thompson desde Australia comenta que, a pesar de la diferencia horaria, siempre encuentro contenido fresco y actualizado al despertar."
]

class Persona(BaseModel):
    """Información sobre una persona extraída de una reseña o comentario."""

    # El docstring anterior se envía al LLM para explicar qué es este esquema.
    # Una buena descripción aquí mejora drásticamente la precisión.

    nombre: Optional[str] = Field(
        default=None, 
        description="El nombre de pila de la persona"
    )
    
    apellido: Optional[str] = Field(
        default=None, 
        description="El apellido o apellidos de la persona, si se mencionan"
    )
    
    pais: Optional[str] = Field(
        default=None, 
        description="El país de origen o nacionalidad de la persona, convertido a nombre de país"
    )
    
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.pydantic_v1 import BaseModel, Field

# Define a custom prompt to provide instructions and any additional context.
# 1) You can add examples into the prompt template to improve extraction quality
# 2) Introduce additional parameters to take context into account (e.g., include metadata
#    about the document from which the text was extracted.)
"""
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Eres un algoritmo experto en extracción de datos. "
            "Extrae solo la información relevante del texto. "
            "Si no conoces el valor de un atributo que se te pide extraer, "
            "devuelve null para el valor de dicho atributo.",
        ),
        ("human", "{text}"),
    ]
)
chain = prompt | llm.with_structured_output(schema=Persona)
"""

from langchain_core.output_parsers import JsonOutputParser

# 1. Instanciamos el parser con tu clase de datos
parser = JsonOutputParser(pydantic_object=Persona)

# 2. Actualizamos el prompt para que incluya las instrucciones de formato
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Eres un algoritmo experto en extracción de datos. "
            "Extrae la información siguiendo estrictamente este formato JSON.\n"
            "{format_instructions}" # Esto inyectará el esquema de Persona/DatosExtraidos
        ),
        ("human", "{text}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# 3. La cadena ahora usa el parser al final
chain = prompt | llm | parser



# Suponiendo que tu matriz se llama reviews_prensa
respuestas = []

for review in reviews_prensa:
    print(f"Procesando reseña de: {review[:30]}...") # Imprime el inicio para seguimiento
    
    # Invocamos la cadena con el texto actual de la matriz
    response = chain.invoke({"text": review})
    
    # Guardamos el resultado (que será un objeto con nombre, nacionalidad, etc.)
    respuestas.append(response)
    
    print(f"Extracción: {response}")
    print("-" * 20)

print("\n----------\n")

print("Key data extraction:")

print("\n----------\n")
for respuesta in respuestas:
    print(respuesta)

print("\n----------\n")

from typing import List, Optional

from langchain_core.pydantic_v1 import BaseModel, Field


from typing import List, Optional
from langchain_core.pydantic_v1 import BaseModel, Field

class Persona(BaseModel):
    """Información sobre una persona física identificada en el texto."""

    nombre: Optional[str] = Field(
        default=None, 
        description="El nombre de pila de la persona"
    )
    apellido: Optional[str] = Field(
        default=None, 
        description="El apellido o apellidos de la persona"
    )
    pais: Optional[str] = Field(
        default=None, 
        description="El país de origen o nacionalidad, normalizado a nombre de país"
    )

class DatosExtraidos(BaseModel):
    """Conjunto de datos extraídos sobre todas las personas encontradas."""

    # Esta lista permite que el modelo extraiga varias personas si el texto las menciona
    personas: List[Persona] = Field(
        description="Lista de personas encontradas en el texto"
    )
    
chain = prompt | llm.with_structured_output(schema=DatosExtraidos)

comment = "I'm so impressed with this product! It has truly transformed how I approach my daily tasks. The quality exceeds my expectations, and the customer support is truly exceptional. I've already suggested it to all my colleagues and relatives. - Emily Clarke, Canada"

response = chain.invoke({"text": comment})

print("\n----------\n")

print("Key data extraction of a list of entities:")

print("\n----------\n")
print(response)

print("\n----------\n")

# Example input text that mentions multiple people
text_input = """
Alice Johnson from Canada recently reviewed a book she loved. Meanwhile, Bob Smith from the USA shared his insights on the same book in a different review. Both reviews were very insightful.
"""

# Invoke the processing chain on the text
response = chain.invoke({"text": text_input})

# Output the extracted data
print("\n----------\n")

print("Key data extraction of a review with several users:")

print("\n----------\n")
print(response)

print("\n----------\n")
