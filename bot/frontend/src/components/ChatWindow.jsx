import { useState, useEffect, useRef } from 'react';
import { Send, Trash2, Loader } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import './ChatWindow.css';

function ChatWindow({ messages, currentSessionId, loading, onSendMessage, onClearChat }) {
  const [input, setInput] = useState('');
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (input.trim() && !loading) {
      onSendMessage(input);
      setInput('');
    }
  };

  return (
    <div className="chat-window">
      <div className="chat-header">
        <h2>PoliQ Assistant</h2>
        <button className="clear-btn" onClick={onClearChat} title="Clear chat">
          <Trash2 size={20} />
        </button>
      </div>

      <div className="messages-container">
        {messages.map((message, index) => (
          <div
            key={index}
            className={`message ${message.type === 'human' ? 'user-message' : 'ai-message'}`}
          >
            <div className="message-avatar">
              {message.type === 'human' ? '👤' : '🤖'}
            </div>
            <div className="message-content">
              <ReactMarkdown>{message.content}</ReactMarkdown>
            </div>
          </div>
        ))}

        {loading && (
          <div className="message ai-message">
            <div className="message-avatar">🤖</div>
            <div className="message-content loading">
              <Loader className="spinner" size={20} />
              <span>Thinking...</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      <form className="input-container" onSubmit={handleSubmit}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Type your question here... 💭"
          disabled={loading}
          className="message-input"
        />
        <button
          type="submit"
          disabled={loading || !input.trim()}
          className="send-btn"
        >
          <Send size={20} />
        </button>
      </form>
    </div>
  );
}

export default ChatWindow;
