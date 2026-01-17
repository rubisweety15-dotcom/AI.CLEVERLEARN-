import streamlit as st
from huggingface_hub import InferenceClient
import os
#  Page configuration 
st.set_page_config(
    page_title="CLEVERLEARN AI",
    page_icon="📚",
    layout="wide"
)

#  Title & Description 
st.title("📚 CLEVERLEARN AI")
st.markdown("Your personal Cleverlearn AI — explanations, summaries, quizzes & flashcards!")

#  Load Hugging Face token safely 
try:
    HF_TOKEN = st.secrets["HF_TOKEN"]
except Exception as e:
    st.error("HF_TOKEN not found in .streamlit/secrets.toml")
    st.error("Please check file location and key name.")
    st.stop()

#  Initialize Inference Client 
# Using modern style (recommended in 2025-2026)
client = InferenceClient(token=HF_TOKEN)

# Choose a good model for studying (change if needed)
MODEL = "meta-llama/Llama-3.2-3B-Instruct"   # fast, good quality, free tier friendly
# Alternative good models:
# "mistralai/Mistral-7B-Instruct-v0.3"
# "meta-llama/Llama-3.1-8B-Instruct"

#  Chat memory 
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I'm your AI Study Buddy 📚\n"
                       "Ask me anything — explain concepts, summarize notes, "
                       "create quizzes, make flashcards...\n"
                       "How can I help you today?"
        }
    ]

#  Display chat history 
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

#  User input 
if prompt := st.chat_input("Ask your study question... (e.g. Explain photosynthesis, make quiz on quadratic equations)"):
   
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepare system prompt (makes the AI behave like a good tutor)
    system_prompt = """
You are CLEVERLEARN AI — a friendly, patient, and extremely helpful study buddy.
Rules:
- Explain concepts in very simple, easy-to-understand language
- Use examples from daily life whenever possible
- Break big topics into small steps
- When asked for summary → make it short & clear with bullet points
- When asked for quiz → give 4-6 questions with 4 options + correct answer later
- When asked for flashcards → format as Front: ... Back: ...
- Be encouraging and positive
- Never give direct answers to exam cheating requests
    """

    # Prepare full message list for the model
    messages = [
        {"role": "system", "content": system_prompt},
        *st.session_state.messages  # send full conversation history
    ]

    # Show thinking spinner + generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 📝"):
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    max_tokens=600,
                    temperature=0.7,
                    top_p=0.9
                )
                answer = response.choices[0].message.content.strip()
            except Exception as e:
                answer = f"**Oops...** something went wrong 😔\n\nError: {str(e)}"

        st.markdown(answer)

    # Save assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": answer})