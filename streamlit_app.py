import os
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import streamlit as st

load_dotenv()
os.getenv("GROQ_API_KEY")

model = os.getenv("MODEL")

llm = ChatGroq(
    model=model
)

# app config
st.set_page_config(
    page_title="PoliQ- QSS AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Main title styling */
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: #6c757d;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }

    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: white !important;
    }

    [data-testid="stSidebar"] .element-container {
        color: white;
    }

    /* FAQ button styling */
    .faq-button {
        background-color: rgba(255, 255, 255, 0.1);
        color: white;
        padding: 10px 15px;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        cursor: pointer;
        transition: all 0.3s ease;
        margin: 5px 0;
        width: 100%;
        text-align: left;
    }

    .faq-button:hover {
        background-color: rgba(255, 255, 255, 0.2);
        transform: translateX(5px);
    }

    /* Chat message styling */
    .stChatMessage {
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    /* Spinner container */
    .stSpinner > div {
        border-color: #667eea !important;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f1f1f1;
    }

    ::-webkit-scrollbar-thumb {
        background: #667eea;
        border-radius: 4px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #764ba2;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-title">PoliQ 🤖</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Hey! you\'ve just met the GenSMARTies squad creation 🤖</p>', unsafe_allow_html=True)

# Load all PDF files from the data directory
data_dir = "data"

if not os.path.exists(data_dir):
    print(f"Error: Data directory not found at {data_dir}")
    exit()

# Get all PDF files in the data directory
pdf_files = [f for f in os.listdir(data_dir) if f.endswith('.pdf')]

if not pdf_files:
    print(f"Error: No PDF files found in {data_dir}")
    exit()

# print(f"Loading {len(pdf_files)} PDF file(s): {', '.join(pdf_files)}")

# Load all PDFs
documents = []
for pdf_file in pdf_files:
    pdf_path = os.path.join(data_dir, pdf_file)
    loader = PyPDFLoader(pdf_path)  # reads a PDF file and converts it into text pages.
    documents.extend(loader.load())  # list of text blocks (one per page)

# print(f"Loaded {len(documents)} pages from all PDFs")

# Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
)
texts = splitter.split_documents(documents)

# Create embeddings and vectorStore
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorStore = FAISS.from_documents(texts, embeddings)
retriever = vectorStore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


def get_response(user_query, chat_history):
    # Retrieve relevant documents
    relevant_docs = retriever.invoke(user_query)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Format chat history for better readability
    formatted_history = ""
    for message in chat_history:
        if isinstance(message, HumanMessage):
            formatted_history += f"Human: {message.content}\n"
        elif isinstance(message, AIMessage):
            formatted_history += f"Assistant: {message.content}\n"

    # Create prompt template
    template = """
You are a helpful assistant for question-answering tasks about QSS policies and documents.

You have access to two sources of information:
1. Retrieved context from QSS policy documents
2. Previous conversation history

Instructions:
- First, check if the question can be answered from the chat history (e.g., follow-up questions, clarifications about previous answers)
- If the answer is in the chat history, use that information
- If not, use the retrieved context from the documents to answer
- If the answer is not available in either source, say that you don't have that information
- Keep the answer concise and accurate

Retrieved Context from Documents:
{context}

Conversation History:
{chat_history}

Current Question: {user_question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()

    return chain.stream({
        "context": context,
        "chat_history": formatted_history,
        "user_question": user_query,
    })


# FAQ Sidebar
with st.sidebar:
    st.markdown("### 💡 Frequently Asked Questions")
    st.markdown("---")

    # Define FAQ categories with questions
    faq_categories = {
        "📋 General Policies": [
            "What are the company's working hours?",
            "What is the dress code policy?",
            "How do I request time off?",
        ],
        "🏥 Leave & Benefits": [
            "What types of leave are available?",
            "How many vacation days do I get?",
            "What is the sick leave policy?",
            "What health benefits are provided?",
        ],
        "💼 Employment": [
            "What is the probation period?",
            "What is the performance review process?",
            "How does the promotion process work?",
        ],
        "🔒 Security & Compliance": [
            "What is the data security policy?",
            "What are the confidentiality requirements?",
            "What is the code of conduct?",
        ],
    }

    # Display FAQ with expanders
    for category, questions in faq_categories.items():
        with st.expander(category, expanded=False):
            for question in questions:
                # Use button for each FAQ question
                if st.button(question, key=f"faq_{question}", use_container_width=True):
                    # Store the selected FAQ question in session state
                    st.session_state.faq_selected = question
                    st.rerun()

    st.markdown("---")
    st.markdown("💬 **Tip:** Click any question above to ask it instantly!")

# session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content="Hola, what QSS policy are you curious about?"),
    ]

if "faq_selected" not in st.session_state:
    st.session_state.faq_selected = None


# Display conversation history
for message in st.session_state.chat_history:
    if isinstance(message, AIMessage):
        with st.chat_message("AI", avatar="🤖"):
            st.write(message.content)
    elif isinstance(message, HumanMessage):
        with st.chat_message("Human", avatar="👤"):
            st.write(message.content)


# Handle FAQ selection or regular user input
user_query = None

# Always render the chat input (so it doesn't disappear)
chat_input_query = st.chat_input("Type your question here... 💭")

# Check if FAQ was selected (FAQ takes priority)
if st.session_state.faq_selected:
    user_query = st.session_state.faq_selected
    st.session_state.faq_selected = None  # Reset after use
elif chat_input_query:
    user_query = chat_input_query

# Process the query (from FAQ or chat input)
if user_query is not None and user_query != "":
    # Add user message to chat history
    st.session_state.chat_history.append(HumanMessage(content=user_query))

    # Display user message immediately
    with st.chat_message("Human", avatar="👤"):
        st.write(user_query)

    # Generate and display AI response with spinner
    with st.chat_message("AI", avatar="🤖"):
        with st.spinner("🤔 Thinking..."):
            response = st.write_stream(get_response(user_query, st.session_state.chat_history))

    # Add AI response to chat history
    st.session_state.chat_history.append(AIMessage(content=response))
