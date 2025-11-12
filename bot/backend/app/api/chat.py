from fastapi import APIRouter, HTTPException
from app.schemas.chat import (
    MessageRequest,
    MessageResponse,
    ChatHistoryResponse,
    SessionCreate,
    SessionResponse,
    SessionListResponse,
    RecommendedQuestionsResponse
)
from app.models.database import DatabaseManager
from app.utils.rag import RAGSystem
import uuid
from typing import List
import os

router = APIRouter()

# Initialize database and RAG system
db_manager = DatabaseManager()

# Get the correct path to data directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")

rag_system = RAGSystem(data_dir=DATA_DIR)


@router.post("/sessions", response_model=SessionResponse)
async def create_session(session_data: SessionCreate):
    """Create a new chat session"""
    session_id = str(uuid.uuid4())
    result = db_manager.create_session(session_id, session_data.title)

    # Add welcome message
    welcome_msg = "Hola, what QSS policy are you curious about?"
    db_manager.save_message(session_id, 'ai', welcome_msg)

    return SessionResponse(
        id=result['id'],
        title=result['title']
    )


@router.get("/sessions", response_model=SessionListResponse)
async def get_sessions():
    """Get all chat sessions"""
    sessions = db_manager.get_all_sessions()
    return SessionListResponse(
        sessions=[SessionResponse(**s) for s in sessions]
    )


@router.get("/sessions/{session_id}/messages", response_model=ChatHistoryResponse)
async def get_chat_history(session_id: str):
    """Get chat history for a session"""
    messages = db_manager.get_chat_history(session_id)
    return ChatHistoryResponse(
        session_id=session_id,
        messages=[MessageResponse(**msg) for msg in messages]
    )


@router.post("/chat", response_model=MessageResponse)
async def send_message(request: MessageRequest):
    """Send a message and get AI response"""
    try:
        # Save user message
        db_manager.save_message(request.session_id, 'human', request.message)

        # Get chat history
        chat_history = db_manager.get_chat_history(request.session_id)

        # Generate AI response
        ai_response = rag_system.get_response(request.message, chat_history)

        # Save AI response
        db_manager.save_message(request.session_id, 'ai', ai_response)

        return MessageResponse(
            type='ai',
            content=ai_response,
            timestamp=str(uuid.uuid4())  # This will be replaced with actual timestamp
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/recommendations", response_model=RecommendedQuestionsResponse)
async def get_recommendations(request: MessageRequest):
    """Get recommended follow-up questions"""
    try:
        # Get the last AI response from history
        chat_history = db_manager.get_chat_history(request.session_id)

        if len(chat_history) < 2:
            return RecommendedQuestionsResponse(questions=[])

        # Get last AI response
        last_ai_response = None
        for msg in reversed(chat_history):
            if msg['type'] == 'ai':
                last_ai_response = msg['content']
                break

        if not last_ai_response:
            return RecommendedQuestionsResponse(questions=[])

        # Generate recommendations
        questions = rag_system.generate_recommended_questions(
            request.message,
            last_ai_response
        )

        return RecommendedQuestionsResponse(questions=questions)
    except Exception as e:
        return RecommendedQuestionsResponse(questions=[])


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a chat session"""
    try:
        db_manager.delete_session(session_id)
        return {"message": "Session deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/sessions/{session_id}")
async def update_session_title(session_id: str, title: dict):
    """Update session title"""
    try:
        db_manager.update_session_title(session_id, title.get('title', 'New Chat'))
        return {"message": "Session title updated successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{session_id}/messages")
async def clear_session(session_id: str):
    """Clear all messages in a session"""
    try:
        db_manager.clear_session(session_id)

        # Add welcome message back
        welcome_msg = "Hola, what QSS policy are you curious about?"
        db_manager.save_message(session_id, 'ai', welcome_msg)

        return {"message": "Session cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
