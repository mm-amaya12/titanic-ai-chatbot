# --------------------------------------------------
# IMPORTS
# --------------------------------------------------

# Streamlit builds the frontend user interface.
import streamlit as st

# requests lets this frontend send HTTP requests
# to the FastAPI backend.
import requests


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

# This is the FastAPI endpoint that receives questions.
# The backend handles retrieval and GPT response generation.
API_URL = "http://127.0.0.1:8000/ask"


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

# The sidebar is useful for app information,
# settings, controls, and developer tools.
with st.sidebar:

    # App information section.
    st.header("About")

    st.write(
        """
        This Titanic AI Chatbot demonstrates:

        - Streamlit frontend
        - FastAPI backend
        - OpenAI GPT integration
        - JSON knowledge base
        - Retrieval-Augmented Generation (RAG)
        - REST API communication
        """
    )

    # Visual divider to separate sections.
    st.divider()

    # Developer tools section.
    st.subheader("Developer Tools")

    # Checkbox that lets us decide whether to show
    # the retrieved context used by GPT.
    #
    # Why?
    # Developers need to inspect retrieved context,
    # but regular users usually only want the answer.
    show_context = st.checkbox(
        "Show Retrieved Context",
        value=False
    )

    # Button to clear the chat history.
    #
    # Streamlit stores chat history in session_state.
    # Clearing this list resets the conversation.
    if st.button("Clear Chat"):

        st.session_state.messages = []

        # Rerun the app so the cleared chat history
        # immediately disappears from the page.
        st.rerun()


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

# Main page title.
st.title("Titanic AI Chatbot")

# Short app description.
st.write(
    "Ask questions about the Titanic. "
    "This app uses a Streamlit frontend, FastAPI backend, and GPT."
)


# --------------------------------------------------
# CHAT HISTORY INITIALIZATION
# --------------------------------------------------

# Session state lets Streamlit remember data
# between user interactions.
#
# Without this, the chat would disappear every time
# the user submits a new question.
if "messages" not in st.session_state:

    # Store messages as a list of dictionaries.
    #
    # Example:
    # {
    #   "role": "user",
    #   "content": "Where was the Titanic going?"
    # }
    st.session_state.messages = []


# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------

# Loop through all stored messages and render them.
for message in st.session_state.messages:

    # Streamlit displays different chat styling based
    # on the role: "user" or "assistant".
    with st.chat_message(message["role"]):

        # Display message text.
        st.write(message["content"])


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

# Chat-style input box fixed near the bottom of the page.
question = st.chat_input("Ask a Titanic question...")


# --------------------------------------------------
# PROCESS USER QUESTION
# --------------------------------------------------

# Only run when the user submits a question.
if question:

    # Save the user's message to chat history.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    # Display the user's message immediately.
    with st.chat_message("user"):
        st.write(question)

    # Create the JSON payload expected by FastAPI.
    #
    # This matches our backend Pydantic model:
    #
    # class QuestionRequest(BaseModel):
    #     question: str
    payload = {
        "question": question
    }

    try:

        # --------------------------------------------------
        # CALL FASTAPI BACKEND
        # --------------------------------------------------

        # Show a loading spinner while waiting for the API.
        #
        # Why?
        # GPT calls can take a few seconds, and users need
        # feedback that the app is working.
        with st.spinner("Researching Titanic records..."):

            # Send the question to the FastAPI backend.
            response = requests.post(
                API_URL,
                json=payload
            )

            # Raise an error if the API returns a failure code.
            response.raise_for_status()

            # Convert JSON response into a Python dictionary.
            data = response.json()

        # Extract answer and context from the API response.
        answer = data["answer"]
        context = data["context"]

        # Save assistant answer to chat history.
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        # Display assistant answer.
        with st.chat_message("assistant"):
            st.write(answer)

        # Only show retrieved context if the sidebar checkbox
        # is enabled.
        if show_context:

            with st.expander("Retrieved Context"):
                st.write(context)

    except requests.exceptions.ConnectionError:

        # Show this error when FastAPI is not running.
        st.error(
            "Could not connect to the FastAPI backend. "
            "Make sure it is running on http://127.0.0.1:8000."
        )

    except requests.exceptions.RequestException as error:

        # Catch other API-related errors.
        st.error(
            f"API request failed: {error}"
        )