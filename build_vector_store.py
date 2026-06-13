# --------------------------------------------------
# IMPORTS
# --------------------------------------------------

# json allows us to read data from our
# titanic_facts.json knowledge base.
import json

# ChromaDB is a vector database.
#
# Unlike traditional databases that store rows and columns,
# vector databases store embeddings.
#
# Embeddings are numerical representations of meaning.
#
# This allows us to perform semantic search instead
# of simple keyword matching.
import chromadb


# --------------------------------------------------
# CREATE CHROMADB CLIENT
# --------------------------------------------------
#
# A client is our connection to the vector database.
#
# PersistentClient stores data on disk so that the
# database remains available even after the application
# is stopped and restarted.
#
# The database files will be stored in:
#
# ./chroma_db
#
client = chromadb.PersistentClient(
    path="./chroma_db"
)


# --------------------------------------------------
# CREATE OR LOAD COLLECTION
# --------------------------------------------------
#
# A collection is similar to a table in a relational
# database such as PostgreSQL.
#
# This collection will store Titanic facts and
# their embeddings.
#
# If the collection already exists:
#
#     Load it
#
# Otherwise:
#
#     Create it
#
collection = client.get_or_create_collection(
    name="titanic_facts"
)


# --------------------------------------------------
# LOAD TITANIC KNOWLEDGE BASE
# --------------------------------------------------
#
# Read Titanic facts from the JSON file.
#
# Example:
#
# {
#     "topic": "lifeboats",
#     "content": "The Titanic carried 20 lifeboats."
# }
#
# These facts will become searchable documents
# inside the vector database.
#
with open("titanic_facts.json", "r") as file:
    facts = json.load(file)
    #Temp 
    print(f"Loaded {len(facts)} Titanic facts.")


# --------------------------------------------------
# STORE FACTS IN CHROMADB
# --------------------------------------------------
#
# Loop through every fact in the knowledge base.
#
# enumerate() gives us:
#
# index = unique numeric identifier
# fact  = current Titanic fact
#
for index, fact in enumerate(facts):

    # Add the fact to the collection.
    #
    # ChromaDB will automatically generate an
    # embedding for the document.
    #
    # Example:
    #
    # "The Titanic carried 20 lifeboats."
    #
    # becomes something similar to:
    #
    # [0.123, 0.845, 0.217, ...]
    #
    # We do not see the embedding directly,
    # but ChromaDB stores it internally.
    #
    collection.add(

        # Every document needs a unique ID.
        #
        # ChromaDB expects IDs as strings.
        ids=[
            str(index)
        ],

        # The actual text that will be searched.
        #
        # This is the document that will be
        # converted into an embedding.
        documents=[
            fact["content"]
        ],

        # Metadata is additional information
        # associated with the document.
        #
        # Metadata can later be used for:
        #
        # filtering
        # categorization
        # debugging
        #
        metadatas=[
            {
                "topic": fact["topic"]
            }
        ]
    )


# --------------------------------------------------
# COMPLETION MESSAGE
# --------------------------------------------------
#
# Indicates that all Titanic facts were successfully
# loaded into the vector database.
#
# After this step we can perform semantic searches
# against the collection.
#
print("Vector database created.")