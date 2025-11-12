from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class MessageRequest(BaseModel):
    session_id: str
    message: str


class MessageResponse(BaseModel):
    type: str
    content: str
    timestamp: str


class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: List[MessageResponse]


class SessionCreate(BaseModel):
    title: Optional[str] = "New Chat"


class SessionResponse(BaseModel):
    id: str
    title: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class SessionListResponse(BaseModel):
    sessions: List[SessionResponse]


class RecommendedQuestionsResponse(BaseModel):
    questions: List[str]
