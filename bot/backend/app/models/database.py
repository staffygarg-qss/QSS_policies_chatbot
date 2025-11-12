import os
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

Base = declarative_base()


class ChatSession(Base):
    """Store chat sessions"""
    __tablename__ = 'chat_sessions'

    id = Column(String, primary_key=True)
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ChatMessage(Base):
    """Store individual chat messages"""
    __tablename__ = 'chat_messages'

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=False)
    message_type = Column(String, nullable=False)  # 'human' or 'ai'
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)


class DatabaseManager:
    def __init__(self, connection_string=None):
        """Initialize database connection"""
        if connection_string is None:
            # Get credentials from environment variables
            db_host = os.getenv("DB_HOST", "localhost")
            db_port = os.getenv("DB_PORT", "5432")
            db_name = os.getenv("DB_NAME", "poliq_chatbot")
            db_user = os.getenv("DB_USER", "postgres")
            db_password = os.getenv("DB_PASSWORD", "")

            connection_string = f"postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"

        self.engine = create_engine(connection_string)
        self.Session = sessionmaker(bind=self.engine)

    def create_tables(self):
        """Create all tables if they don't exist"""
        Base.metadata.create_all(self.engine)

    def create_session(self, session_id, title="New Chat"):
        """Create a new chat session"""
        session = self.Session()
        try:
            chat_session = ChatSession(id=session_id, title=title)
            session.add(chat_session)
            session.commit()
            return {"id": session_id, "title": title}
        except Exception as e:
            session.rollback()
            # Session might already exist
            existing = session.query(ChatSession).filter(ChatSession.id == session_id).first()
            if existing:
                return {"id": existing.id, "title": existing.title}
            raise e
        finally:
            session.close()

    def get_all_sessions(self):
        """Get all chat sessions"""
        session = self.Session()
        try:
            sessions = session.query(ChatSession)\
                .order_by(ChatSession.updated_at.desc())\
                .all()
            return [
                {
                    'id': s.id,
                    'title': s.title,
                    'created_at': s.created_at.isoformat(),
                    'updated_at': s.updated_at.isoformat()
                }
                for s in sessions
            ]
        finally:
            session.close()

    def update_session_title(self, session_id, title):
        """Update session title"""
        session = self.Session()
        try:
            chat_session = session.query(ChatSession).filter(ChatSession.id == session_id).first()
            if chat_session:
                chat_session.title = title
                chat_session.updated_at = datetime.utcnow()
                session.commit()
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def save_message(self, session_id, message_type, content):
        """Save a message to the database"""
        session = self.Session()
        try:
            message = ChatMessage(
                session_id=session_id,
                message_type=message_type,
                content=content
            )
            session.add(message)
            session.commit()

            # Update session's updated_at timestamp
            chat_session = session.query(ChatSession).filter(ChatSession.id == session_id).first()
            if chat_session:
                chat_session.updated_at = datetime.utcnow()
                session.commit()
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_chat_history(self, session_id):
        """Retrieve chat history for a session"""
        session = self.Session()
        try:
            messages = session.query(ChatMessage)\
                .filter(ChatMessage.session_id == session_id)\
                .order_by(ChatMessage.timestamp)\
                .all()

            return [
                {
                    'type': msg.message_type,
                    'content': msg.content,
                    'timestamp': msg.timestamp.isoformat()
                }
                for msg in messages
            ]
        finally:
            session.close()

    def delete_session(self, session_id):
        """Delete a session and all its messages"""
        session = self.Session()
        try:
            # Delete messages first
            session.query(ChatMessage)\
                .filter(ChatMessage.session_id == session_id)\
                .delete()

            # Delete session
            session.query(ChatSession)\
                .filter(ChatSession.id == session_id)\
                .delete()

            session.commit()
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def clear_session(self, session_id):
        """Clear all messages for a session"""
        session = self.Session()
        try:
            session.query(ChatMessage)\
                .filter(ChatMessage.session_id == session_id)\
                .delete()
            session.commit()
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
