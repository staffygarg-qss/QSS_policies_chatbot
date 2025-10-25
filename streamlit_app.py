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

# Initialize theme in session state
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# Custom CSS for modern UI with theme support
theme = st.session_state.theme

if theme == "dark":
    sidebar_bg = "linear-gradient(180deg, #667eea 0%, #764ba2 100%)"
    sidebar_text = "white"
    main_bg = "#0e1117"
    card_bg = "rgba(255, 255, 255, 0.05)"
    text_color = "white"
    border_color = "rgba(255, 255, 255, 0.2)"
else:
    sidebar_bg = "linear-gradient(180deg, #a8b8ff 0%, #c9a9e8 100%)"
    sidebar_text = "#1f1f1f"
    main_bg = "#ffffff"
    card_bg = "rgba(102, 126, 234, 0.1)"
    text_color = "#1f1f1f"
    border_color = "rgba(102, 126, 234, 0.3)"

st.markdown(f"""
<style>
    /* Main title styling */
    .main-title {{
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }}

    .subtitle {{
        text-align: center;
        color: #6c757d;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }}

    /* Sidebar styling */
    [data-testid="stSidebar"] {{
        background: {sidebar_bg};
    }}

    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{
        color: {sidebar_text} !important;
    }}

    [data-testid="stSidebar"] .element-container {{
        color: {sidebar_text};
    }}

    [data-testid="stSidebar"] label {{
        color: {sidebar_text} !important;
    }}

    [data-testid="stSidebar"] p {{
        color: {sidebar_text} !important;
    }}

    /* Sidebar header card */
    .sidebar-header {{
        background: rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
        border: 2px solid rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(10px);
    }}

    .sidebar-logo {{
        font-size: 3rem;
        margin-bottom: 10px;
    }}

    .sidebar-title {{
        font-size: 1.5rem;
        font-weight: 700;
        color: white;
        margin-bottom: 5px;
    }}

    .sidebar-tagline {{
        font-size: 0.9rem;
        color: rgba(255, 255, 255, 0.8);
    }}

    /* Stats card styling */
    .stats-card {{
        background: {card_bg};
        border-radius: 12px;
        padding: 15px;
        margin: 10px 0;
        border: 1px solid {border_color};
        backdrop-filter: blur(10px);
    }}

    .stat-number {{
        font-size: 2rem;
        font-weight: 700;
        color: {sidebar_text};
        margin: 0;
    }}

    .stat-label {{
        font-size: 0.85rem;
        color: {sidebar_text};
        opacity: 0.8;
        margin: 0;
    }}

    /* FAQ button styling */
    .faq-button {{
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
    }}

    .faq-button:hover {{
        background-color: rgba(255, 255, 255, 0.2);
        transform: translateX(5px);
    }}

    /* Chat message styling */
    .stChatMessage {{
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
    }}

    /* Recommended questions section */
    .stButton > button {{
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 20px !important;
        font-weight: 500 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
    }}

    .stButton > button:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4) !important;
    }}

    /* Spinner container */
    .stSpinner > div {{
        border-color: #667eea !important;
    }}

    /* Hide Streamlit branding */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* Custom scrollbar */
    ::-webkit-scrollbar {{
        width: 8px;
        height: 8px;
    }}

    ::-webkit-scrollbar-track {{
        background: #f1f1f1;
    }}

    ::-webkit-scrollbar-thumb {{
        background: #667eea;
        border-radius: 4px;
    }}

    ::-webkit-scrollbar-thumb:hover {{
        background: #764ba2;
    }}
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


def generate_recommended_questions(user_query, ai_response):
    """Generate 3 recommended follow-up questions based on user's query and AI response"""
    template = """Based on the user's question and the answer provided, suggest 3 short, relevant follow-up questions they might want to ask about QSS policies.

User Question: {user_question}
Answer Provided: {ai_response}

Generate exactly 3 concise follow-up questions (each question should be under 15 words). Return only the questions, one per line, without numbering or bullet points.

Example format:
What is the application process for remote work?
How many days notice is required?
Are there any exceptions to this policy?"""

    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "user_question": user_query,
        "ai_response": ai_response
    })

    # Split the result into individual questions and clean them
    questions = [q.strip() for q in result.strip().split('\n') if q.strip()]
    return questions[:3]  # Ensure we only return 3 questions


# Initialize session state variables
if "search_query" not in st.session_state:
    st.session_state.search_query = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content="Hola, what QSS policy are you curious about?"),
    ]

if "faq_selected" not in st.session_state:
    st.session_state.faq_selected = None

if "current_question" not in st.session_state:
    st.session_state.current_question = None

if "recommended_questions" not in st.session_state:
    st.session_state.recommended_questions = []

if "recommendation_selected" not in st.session_state:
    st.session_state.recommendation_selected = None

# Detect user input early (before sidebar renders)
chat_input_query = st.chat_input("Type your question here... 💭")

# Determine if there's a question to process
user_query_to_process = None
if st.session_state.faq_selected:
    user_query_to_process = st.session_state.faq_selected
    st.session_state.faq_selected = None  # Reset after use
elif st.session_state.recommendation_selected:
    user_query_to_process = st.session_state.recommendation_selected
    st.session_state.recommendation_selected = None  # Reset after use
    st.session_state.recommended_questions = []  # Clear recommendations
elif chat_input_query:
    user_query_to_process = chat_input_query
    st.session_state.recommended_questions = []  # Clear previous recommendations when new input

# Add question to chat history immediately if there is one
if user_query_to_process is not None and user_query_to_process != "":
    st.session_state.current_question = user_query_to_process
    st.session_state.chat_history.append(HumanMessage(content=user_query_to_process))

# FAQ Sidebar
with st.sidebar:
    # Cool Header Section
    st.markdown("""
    <div class="sidebar-header">
        <div class="sidebar-logo">🤖</div>
        <div class="sidebar-title">PoliQ Assistant</div>
        <div class="sidebar-tagline">Your QSS Policy Expert</div>
    </div>
    """, unsafe_allow_html=True)

    # Theme Toggle & Clear Chat Section
    col1, col2 = st.columns(2)

    with col1:
        theme_icon = "🌙" if st.session_state.theme == "dark" else "☀️"
        if st.button(f"{theme_icon} Theme", key="theme_toggle", use_container_width=True):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()

    with col2:
        if st.button("🗑️ Clear", key="clear_chat", use_container_width=True):
            st.session_state.chat_history = [
                AIMessage(content="Hola, what QSS policy are you curious about?"),
            ]
            st.rerun()

    st.markdown("---")

    # Statistics Section
    st.markdown("### 📊 Quick Stats")

    # Calculate stats
    total_questions = len([msg for msg in st.session_state.chat_history if isinstance(msg, HumanMessage)])
    total_policies = len(pdf_files)
    total_documents = len(documents)

    # Display stats in cards
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="stats-card">
            <p class="stat-number">{total_policies}</p>
            <p class="stat-label">📄 Policies</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stats-card">
            <p class="stat-number">{total_questions}</p>
            <p class="stat-label">💬 Questions</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="stats-card">
        <p class="stat-number">{total_documents}</p>
        <p class="stat-label">📚 Document Pages Loaded</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # FAQ Section with Search
    st.markdown("### 💡 Frequently Asked Questions")

    # Search bar for FAQs
    search_query = st.text_input("", key="faq_search", placeholder="Type to search FAQs...")

   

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

    # Filter FAQs based on search query
    if search_query:
        filtered_categories = {}
        for category, questions in faq_categories.items():
            filtered_questions = [q for q in questions if search_query.lower() in q.lower()]
            if filtered_questions:
                filtered_categories[category] = filtered_questions
        faq_categories = filtered_categories

    # Display FAQ with expanders
    if faq_categories:
        for category, questions in faq_categories.items():
            with st.expander(category, expanded=False):
                for question in questions:
                    # Use button for each FAQ question
                    if st.button(question, key=f"faq_{question}", use_container_width=True):
                        # Store the selected FAQ question in session state
                        st.session_state.faq_selected = question
                        st.rerun()
    else:
        st.info("No FAQs match your search.")

    st.markdown("---")
    st.markdown("💬 **Tip:** Click any question above to ask it instantly!")

# Display conversation history (exclude the current question being processed)
for i, message in enumerate(st.session_state.chat_history):
    # Skip displaying the current question if it's being processed
    if st.session_state.current_question and i == len(st.session_state.chat_history) - 1 and isinstance(message, HumanMessage):
        continue

    if isinstance(message, AIMessage):
        with st.chat_message("AI", avatar="🤖"):
            st.write(message.content)
    elif isinstance(message, HumanMessage):
        with st.chat_message("Human", avatar="👤"):
            st.write(message.content)

# Display recommended questions if available (after the last AI response)
if st.session_state.recommended_questions and not st.session_state.current_question:
    st.markdown("---")
    st.markdown("### 💡 You might also want to ask:")

    # Create columns for the recommendation buttons
    cols = st.columns(len(st.session_state.recommended_questions))

    for idx, (col, question) in enumerate(zip(cols, st.session_state.recommended_questions)):
        with col:
            if st.button(question, key=f"rec_{idx}", use_container_width=True):
                st.session_state.recommendation_selected = question
                st.rerun()

# Process the current question if there is one
if st.session_state.current_question:
    user_query = st.session_state.current_question

    # Display user message
    with st.chat_message("Human", avatar="👤"):
        st.write(user_query)

    # Generate and display AI response with spinner
    with st.chat_message("AI", avatar="🤖"):
        with st.spinner("🤔 Thinking..."):
            response = st.write_stream(get_response(user_query, st.session_state.chat_history))

    # Add AI response to chat history
    st.session_state.chat_history.append(AIMessage(content=response))

    # Generate recommended follow-up questions
    with st.spinner("💡 Generating recommendations..."):
        try:
            recommended = generate_recommended_questions(user_query, response)
            st.session_state.recommended_questions = recommended
        except Exception as e:
            st.session_state.recommended_questions = []

    # Clear the current question flag
    st.session_state.current_question = None

    # Rerun to display recommendations
    st.rerun()
