import json
import os

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from typing import Optional
import chromadb

# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------
#
# FastAPI automatically generates Swagger/OpenAPI
# documentation from this metadata.
#
# Swagger:
#
# http://127.0.0.1:8000/docs
#
app = FastAPI(

    title="Titanic AI API",

    description="""
    Retrieval-Augmented Generation (RAG) API
    that answers Titanic questions using:

    - JSON Knowledge Base
    - Retrieval Logic
    - OpenAI GPT
    """,

    version="1.0.0"
)

# Load environment variables from .env
load_dotenv()

# Create OpenAI client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# --------------------------------------------------
# CHROMADB CONNECTION
# --------------------------------------------------
#
# Connect to the existing vector database.
#
# The database was created by:
#
# build_vector_store.py
#
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_collection(
    name="titanic_facts"
)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------
#
# Loads Titanic facts from the JSON file.
#
# This keeps our Titanic knowledge separate from our code.
# That makes the app easier to update later.
#
def load_facts():
    with open("titanic_facts.json", "r") as file:
        return json.load(file)

# --------------------------------------------------
# RETRIEVAL LOGIC WITH SCORING
# --------------------------------------------------
#
# Searches Titanic facts and ranks them by relevance.
#
# Instead of treating every match equally, this function
# gives each fact a score based on how well it matches
# the user's question.
#
def search_facts(question, facts):

    question = question.lower()

    stop_words = [
        "the", "was", "is", "a", "an", "of", "to", "and",
        "where", "what", "when", "who", "how", "many", "titanic"
    ]

    # --------------------------------------------------
    # SYNONYM EXPANSION
    # --------------------------------------------------
    #
    # Some users may ask the same question using
    # different words.
    #
    # Example:
    #
    # lifeboats = rescue boats
    # survivors = people saved
    #
    # This dictionary helps expand user questions
    # into related search terms.

    synonyms = {
        "captain": ["smith"],
        "survived": ["survivors", "saved"],
        "survivors": ["survived", "saved"],
        "lifeboats": ["boats", "rescue"],
        "boats": ["lifeboats"],
        "died": ["deaths", "casualties"],
        "deaths": ["died", "casualties"],
        "going": ["destination", "route"],
        "headed": ["destination", "route"],
        "built": ["construction", "builder"],
        "made": ["construction", "builder"]
    }

    # Extract meaningful keywords from the question.
    question_keywords = [
        word.strip("?.!,")
        for word in question.split()
        if word.strip("?.!,") not in stop_words
    ]

    # Expand keywords using synonyms.
    expanded_keywords = []

    for keyword in question_keywords:

        expanded_keywords.append(keyword)

        if keyword in synonyms:
            expanded_keywords.extend(synonyms[keyword])

    # Store facts with their relevance scores.
    scored_results = []

    for fact in facts:
        topic = fact["topic"].lower()
        content = fact["content"].lower()
        topic_keywords = topic.split()

        score = 0

        for keyword in expanded_keywords:

            # Topic matches are weighted higher because
            # the topic field is designed for retrieval.
            if keyword in topic_keywords:
                score += 2

            # Content matches still matter, but they are
            # weighted slightly lower.
            if keyword in content:
                score += 1

        # Only keep facts that matched at least once.
        if score > 0:
            scored_results.append(
                {
                    "score": score,
                    "content": fact["content"]
                }
            )

    # Sort facts by score from highest to lowest.
    scored_results.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    # Return only the top 3 most relevant facts.
    top_results = scored_results[:3]

    return [
        result["content"]
        for result in top_results
    ]


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------
#
# Defines the structure of data the API expects
# when a user asks a question.
#
# Example request:
#
# {
#   "question": "Where was the Titanic going?"
# }
#
class QuestionRequest(BaseModel):
    question: str

# --------------------------------------------------
# GPT RESPONSE GENERATION
# --------------------------------------------------
#
# Sends the user's question and retrieved Titanic facts
# to GPT so it can generate a natural language answer.
#
def ask_gpt(question, context):

    prompt = f"""
You are a Titanic history assistant.

Use ONLY the context below to answer the user's question.
If the answer is not in the context, say:
"I don't have enough information in my Titanic data to answer that."

Context:
{context}

Question:
{question}
"""

    response = client.responses.create(
        model="gpt-4.1",
        input=prompt
    )

    return response.output_text

# --------------------------------------------------
# RESPONSE MODEL
# --------------------------------------------------
#
# Defines the structure returned by the API.
#
class QuestionResponse(BaseModel):

    question: str

    answer: str

    context: Optional[str] = None

# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------
#
# @app.get("/")
#
# This is called a decorator.
#
# It tells FastAPI:
#
# "When someone sends a GET request to the root URL (/),
# execute the function directly below."
#
# Example:
#
# http://127.0.0.1:8000/
#
# GET is one of the standard HTTP methods.
#
# Common HTTP methods:
#
# GET    -> Retrieve data
# POST   -> Create data
# PUT    -> Update data
# DELETE -> Remove data
#
@app.get("/")
def home():

    # Return a Python dictionary.
    #
    # FastAPI automatically converts Python dictionaries
    # into JSON responses.
    #
    # Python:
    #
    # {"message": "Titanic AI API is running"}
    #
    # becomes JSON:
    #
    # {
    #   "message": "Titanic AI API is running"
    # }
    #
    return {
        "message": "Titanic AI API is running"
    }

# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------
#
# Used by monitoring systems to verify that
# the API is running.
#
# Example:
#
# GET /health
#
# Response:
#
# {
#   "status": "healthy"
# }
#
@app.get("/health")
def health():

    return {
        "status": "healthy"
    }



# --------------------------------------------------
# ASK ENDPOINT
# --------------------------------------------------
#
# Receives a question from the user.
#
# Example:
#
# POST /ask
#
# {
#   "question": "Where was the Titanic going?"
# }
#
# Returns:
#
# {
#   "answer": "You asked: Where was the Titanic going?"
# }
#
@app.post(
    "/ask",
    response_model=QuestionResponse
)
def ask_question(request: QuestionRequest):

    facts = load_facts()

    matching_facts = search_vectors(request.question)

    if not matching_facts:
        return {
            "question": request.question,
            "answer": "I don't have enough information in my Titanic data to answer that.",
            "context": None
        }

    context = "\n".join(matching_facts)

    answer = ask_gpt(request.question, context)

    return {
        "question": request.question,
        "answer": answer,
        "context": context
    }

# --------------------------------------------------
# VECTOR SEARCH
# --------------------------------------------------
#
# Uses ChromaDB semantic search instead of
# keyword matching.
#
# Returns the most relevant Titanic facts.
#
def search_vectors(question):

    results = collection.query(
        query_texts=[question],
        # Return the 5 most similar facts
        n_results=5
    )

    return results["documents"][0]

#Debugging - delete for prod
def search_vectors(question):

    results = collection.query(
        query_texts=[question],
        n_results=5
    )

    print("\nQUESTION:")
    print(question)

    print("\nCHROMA RESULTS:")
    for doc in results["documents"][0]:
        print("-", doc)

    return results["documents"][0]