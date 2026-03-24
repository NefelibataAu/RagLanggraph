from langchain_openai import OpenAIEmbeddings
from utils.env_utils import OPENAI_API_KEY

from langchain_huggingface import HuggingFaceEmbeddings


# openai_embedding = OpenAIEmbeddings(
#     openai_api_key=OPENAI_API_KEY,
#     openai_api_base="https://xiaoai.plus/v1"
# )

model_name = "BAAI/bge-small-zh-v1.5"
# model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
model_kwargs = {"device": "cpu" }
encode_kwargs = {"normalize_embeddings": True}
bge_embedding = HuggingFaceEmbeddings(
    model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
)