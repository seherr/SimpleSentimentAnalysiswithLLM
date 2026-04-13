import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import logging 
from enum import Enum
from pydantic import BaseModel, Field

#################### LogLAMA #######################################
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    fh = logging.FileHandler("02_chat_model.log")


formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
ch.setFormatter(formatter)
fh.setFormatter(formatter)

logger.addHandler(ch)
logger.addHandler(fh)

logger.info("uygulama baaşladı")

####################_API_ KEY _################################################
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if api_key:
    logger.info("api key okunuyor")
else:
    logger.error("error, bir sıkıntı var")
    
###########################_ chat _ model _ ##########################################
    
chat_model = ChatGoogleGenerativeAI(

    api_key = api_key, 
    temperature = 0.7,
    model = "gemini-2.5-flash"
)

logger.info("Chat model kuruldu. ")

##########################################################################

class SimpleSentiment(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"


class SimpleSentimentAnalysis(BaseModel):
    sentiment: SimpleSentiment = Field(
        description="The overall sentiment of the text: POSITIVE, NEGATIVE, or NEUTRAL."
    )
    reason: str = Field(
        description="A brief explanation for the determined sentiment."
    )
    confidence_score: float = Field(
        description="A score between 0.0 and 1.0 indicating confidence in the sentiment classification."
    )


model_with_structured_output = chat_model.with_structured_output(SimpleSentimentAnalysis)
logger.info("sentiment hatasız çalışıyor")

############################# --TEST -- #############################################

 # --- Test Cases ---
texts_to_analyze = [
        "I absolutely love this product! It's fantastic.",          # Positive
        "The service was terrible and the food was cold.",          # Negative
        "The sky is blue today.",                                   # Neutral
        "What a wonderful surprise, I'm so happy!",                 # Positive
        "I'm very disappointed with the outcome.",                  # Negative
        "The book is exactly 300 pages long.",                      # Neutral
        "This news has made my day so much better!",                # Positive
        "I'm truly upset by the constant delays.",                  # Negative
    ]



for i, text in enumerate(texts_to_analyze):
    logger.info(f"\n--- Analysis {i+1} ---")
    logger.info(f'Input Text: "{text}"')

    messages = [
        (
            "system",
            "You are an expert sentiment analysis AI. Classify the sentiment of the following text "
            "as POSITIVE, NEGATIVE, or NEUTRAL. "
            "Provide a brief reason for your classification and a confidence score between 0.0 and 1.0."
        ),
        ("human", f"Analyze the sentiment of this text: {text}"),
    ]

    try:
        response: SimpleSentimentAnalysis = model_with_structured_output.invoke(messages)
        logger.info(f"Sentiment: {response.sentiment}")
        logger.info(f"Reason: {response.reason}")
        logger.info(f"Confidence: {response.confidence_score}")
        print(response)

    except Exception as e:
        logger.error(f"Hata oluştu: {e}")

