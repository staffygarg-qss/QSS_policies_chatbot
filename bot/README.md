# PoliQ - QSS AI Assistant

A modern chat application for QSS policy inquiries built with FastAPI backend and React frontend, featuring PostgreSQL-based chat history persistence.

## Features

- 🤖 AI-powered policy Q&A using RAG (Retrieval Augmented Generation)
- 💬 Multiple chat sessions support
- 🔄 Persistent chat history with PostgreSQL
- ➕ Create new chat sessions
- 🗑️ Delete or clear chat sessions
- 📱 Responsive design
- 🎨 Modern UI with gradient themes

## Tech Stack

### Backend
- **FastAPI** - Modern Python web framework
- **LangChain** - LLM orchestration
- **PostgreSQL** - Database for chat persistence
- **SQLAlchemy** - ORM
- **Groq** - LLM provider
- **FAISS** - Vector store for document retrieval
- **HuggingFace** - Embeddings

### Frontend
- **React** - UI library
- **Vite** - Build tool
- **Axios** - HTTP client
- **Lucide React** - Icons
- **React Markdown** - Message rendering

## Project Structure

```
qss_bot/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── chat.py          # API endpoints
│   │   ├── models/
│   │   │   └── database.py      # Database models
│   │   ├── schemas/
│   │   │   └── chat.py          # Pydantic schemas
│   │   ├── utils/
│   │   │   └── rag.py           # RAG system
│   │   └── main.py              # FastAPI app
│   ├── requirements.txt
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── components/
    │   │   ├── Sidebar.jsx      # Session list sidebar
    │   │   └── ChatWindow.jsx   # Main chat interface
    │   ├── services/
    │   │   └── api.js           # API client
    │   ├── App.jsx
    │   └── main.jsx
    ├── package.json
    └── index.html
```

## Setup Instructions

### Prerequisites
- Python 3.8+
- Node.js 16+
- PostgreSQL 12+

### 1. Database Setup

Create a PostgreSQL database:

```sql
CREATE DATABASE poliq_chatbot;
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd qss_bot/backend
```

Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
GROQ_API_KEY="your_groq_api_key"
MODEL="mixtral-8x7b-32768"

DB_HOST=localhost
DB_PORT=5433
DB_NAME=poliq_chatbot
DB_USER=postgres
DB_PASSWORD="your_password"

ALLOWED_ORIGINS=http://localhost:3000,http://localhost:5173
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Copy your PDF documents to a `data` folder:

```bash
mkdir data
# Copy your PDF files to this directory
```

Run the backend:

```bash
uvicorn app.main:app --reload --port 8000
```

Backend will be available at: `http://localhost:8000`

### 3. Frontend Setup

Navigate to the frontend directory:

```bash
cd qss_bot/frontend
```

Install dependencies:

```bash
npm install
```

Run the development server:

```bash
npm run dev
```

Frontend will be available at: `http://localhost:3000`

## API Endpoints

### Sessions
- `POST /api/sessions` - Create new chat session
- `GET /api/sessions` - Get all sessions
- `DELETE /api/sessions/{session_id}` - Delete session

### Messages
- `GET /api/sessions/{session_id}/messages` - Get chat history
- `POST /api/chat` - Send message and get AI response
- `DELETE /api/sessions/{session_id}/messages` - Clear session messages

### Recommendations
- `POST /api/recommendations` - Get recommended follow-up questions

## Usage

1. **Start a New Chat**: Click "New Chat" button in the sidebar
2. **Ask Questions**: Type your policy question in the input field
3. **Switch Chats**: Click on any chat in the sidebar to switch sessions
4. **Delete Chat**: Click the trash icon next to a chat to delete it
5. **Clear Chat**: Click the clear button in the chat header to clear all messages

## Development

### Backend Development

Run with auto-reload:
```bash
cd backend
uvicorn app.main:app --reload
```

### Frontend Development

Run development server:
```bash
cd frontend
npm run dev
```

Build for production:
```bash
npm run build
```

## Environment Variables

### Backend (.env)
- `GROQ_API_KEY` - Your Groq API key
- `MODEL` - LLM model name
- `DB_HOST` - PostgreSQL host
- `DB_PORT` - PostgreSQL port
- `DB_NAME` - Database name
- `DB_USER` - Database user
- `DB_PASSWORD` - Database password
- `ALLOWED_ORIGINS` - CORS allowed origins

## Troubleshooting

### Database Connection Issues
- Ensure PostgreSQL is running
- Verify database credentials in `.env`
- Check if the database exists

### Frontend Can't Connect to Backend
- Ensure backend is running on port 8000
- Check CORS settings in backend
- Verify API base URL in frontend

### PDF Loading Issues
- Ensure PDF files are in the `backend/data` directory
- Check file permissions
- Verify PDF files are not corrupted

## License

MIT

## Credits

Built by GenSMARTies Squad 🤖
