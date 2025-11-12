import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import ChatWindow from './components/ChatWindow';
import { chatAPI } from './services/api';
import './App.css';

function App() {
  const [sessions, setSessions] = useState([]);
  const [currentSessionId, setCurrentSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  // Load sessions on mount and create new chat if none exist
  useEffect(() => {
    initializeApp();
  }, []);

  const initializeApp = async () => {
    try {
      const data = await chatAPI.getSessions();
      setSessions(data.sessions);

      if (data.sessions.length === 0) {
        // No sessions exist, create a new one automatically
        const newSession = await chatAPI.createSession();
        setSessions([newSession]);
        setCurrentSessionId(newSession.id);
      } else {
        // Select the most recent session
        setCurrentSessionId(data.sessions[0].id);
      }
    } catch (error) {
      console.error('Error initializing app:', error);
    }
  };

  // Load messages when session changes
  useEffect(() => {
    if (currentSessionId) {
      loadMessages(currentSessionId);
    }
  }, [currentSessionId]);

  const loadSessions = async () => {
    try {
      const data = await chatAPI.getSessions();
      setSessions(data.sessions);
    } catch (error) {
      console.error('Error loading sessions:', error);
    }
  };

  const loadMessages = async (sessionId) => {
    try {
      const data = await chatAPI.getChatHistory(sessionId);
      setMessages(data.messages);
    } catch (error) {
      console.error('Error loading messages:', error);
    }
  };

  const handleNewChat = async () => {
    try {
      const newSession = await chatAPI.createSession();
      setSessions([newSession, ...sessions]);
      setCurrentSessionId(newSession.id);
      setMessages([]);
    } catch (error) {
      console.error('Error creating session:', error);
    }
  };

  const handleSelectSession = (sessionId) => {
    setCurrentSessionId(sessionId);
  };

  const handleDeleteSession = async (sessionId) => {
    try {
      await chatAPI.deleteSession(sessionId);
      setSessions(sessions.filter(s => s.id !== sessionId));

      // If deleted session was current, switch to another
      if (sessionId === currentSessionId) {
        const remainingSessions = sessions.filter(s => s.id !== sessionId);
        if (remainingSessions.length > 0) {
          setCurrentSessionId(remainingSessions[0].id);
        } else {
          setCurrentSessionId(null);
          setMessages([]);
        }
      }
    } catch (error) {
      console.error('Error deleting session:', error);
    }
  };

  const handleClearChat = async () => {
    if (!currentSessionId) return;

    try {
      await chatAPI.clearSession(currentSessionId);
      await loadMessages(currentSessionId);
    } catch (error) {
      console.error('Error clearing chat:', error);
    }
  };

  const handleSendMessage = async (message) => {
    if (!currentSessionId || !message.trim()) return;

    // Add user message to UI immediately
    const userMessage = {
      type: 'human',
      content: message,
      timestamp: new Date().toISOString()
    };
    setMessages(prev => [...prev, userMessage]);
    setLoading(true);

    try {
      // Check if this is the first user message in the session
      const isFirstMessage = messages.filter(m => m.type === 'human').length === 0;

      // Send message to backend
      const response = await chatAPI.sendMessage(currentSessionId, message);

      // Add AI response to UI
      setMessages(prev => [...prev, response]);

      // If first message, update session title with first few words
      if (isFirstMessage) {
        const title = message.split(' ').slice(0, 5).join(' ');
        await chatAPI.updateSessionTitle(currentSessionId, title);
      }

      // Reload sessions to update timestamp and title
      await loadSessions();
    } catch (error) {
      console.error('Error sending message:', error);
      // Remove user message if failed
      setMessages(prev => prev.slice(0, -1));
    } finally {
      setLoading(false);
    }
  };

  const handleFAQClick = async (question) => {
    // Create new chat and send the FAQ question
    try {
      const newSession = await chatAPI.createSession();
      setSessions([newSession, ...sessions]);
      setCurrentSessionId(newSession.id);
      setMessages([]);

      // Wait a bit for the session to be set, then send the question
      setTimeout(() => {
        handleSendMessage(question);
      }, 100);
    } catch (error) {
      console.error('Error handling FAQ click:', error);
    }
  };

  const handleUpdateTitle = async (sessionId, newTitle) => {
    try {
      await chatAPI.updateSessionTitle(sessionId, newTitle);
      await loadSessions();
    } catch (error) {
      console.error('Error updating title:', error);
    }
  };

  return (
    <div className="app">
      <Sidebar
        sessions={sessions}
        currentSessionId={currentSessionId}
        onNewChat={handleNewChat}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
        onFAQClick={handleFAQClick}
        onUpdateTitle={handleUpdateTitle}
      />
      <ChatWindow
        messages={messages}
        currentSessionId={currentSessionId}
        loading={loading}
        onSendMessage={handleSendMessage}
        onClearChat={handleClearChat}
      />
    </div>
  );
}

export default App;
