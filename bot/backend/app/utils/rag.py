import os
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RAGSystem:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.llm = ChatGroq(model=os.getenv("MODEL", "mixtral-8x7b-32768"))
        self.retriever = None
        self._initialize_vectorstore()

    def _initialize_vectorstore(self):
        """Initialize the vector store from PDF documents"""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Data directory not found at {self.data_dir}")

        # Get all PDF files
        pdf_files = [f for f in os.listdir(self.data_dir) if f.endswith('.pdf')]

        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {self.data_dir}")

        # Load all PDFs
        documents = []
        for pdf_file in pdf_files:
            pdf_path = os.path.join(self.data_dir, pdf_file)
            loader = PyPDFLoader(pdf_path)
            documents.extend(loader.load())

        # Split documents into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        texts = splitter.split_documents(documents)

        # Create embeddings and vectorstore
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectorstore = FAISS.from_documents(texts, embeddings)
        self.retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )

    def get_response(self, user_query, chat_history):
        """Generate response using RAG"""
        # Retrieve relevant documents
        relevant_docs = self.retriever.invoke(user_query)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # Format chat history
        formatted_history = ""
        for message in chat_history:
            if message.get('type') == 'human':
                formatted_history += f"Human: {message.get('content')}\n"
            elif message.get('type') == 'ai':
                formatted_history += f"Assistant: {message.get('content')}\n"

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
        chain = prompt | self.llm | StrOutputParser()

        response = chain.invoke({
            "context": context,
            "chat_history": formatted_history,
            "user_question": user_query,
        })

        return response

    def generate_recommended_questions(self, user_query, ai_response):
        """Generate 3 recommended follow-up questions"""
        template = """Based on the user's question and the answer provided, suggest 3 short, relevant follow-up questions they might want to ask about QSS policies.

User Question: {user_question}
Answer Provided: {ai_response}

Generate exactly 3 concise follow-up questions (each question should be under 15 words). Return only the questions, one per line, without numbering or bullet points.

Example format:
What is the application process for remote work?
How many days notice is required?
Are there any exceptions to this policy?"""

        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()

        result = chain.invoke({
            "user_question": user_query,
            "ai_response": ai_response
        })

        # Split into individual questions
        questions = [q.strip() for q in result.strip().split('\n') if q.strip()]
        return questions[:3]
