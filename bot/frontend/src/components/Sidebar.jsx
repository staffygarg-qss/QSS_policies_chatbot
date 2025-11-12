import { Plus, MessageSquare, Trash2, Moon, Sun, Search, Pencil, Check, X } from 'lucide-react';
import { useState } from 'react';
import './Sidebar.css';

function Sidebar({ sessions, currentSessionId, onNewChat, onSelectSession, onDeleteSession, onFAQClick, onUpdateTitle }) {
  const [theme, setTheme] = useState('dark');
  const [searchQuery, setSearchQuery] = useState('');
  const [expandedCategory, setExpandedCategory] = useState(null);
  const [editingSessionId, setEditingSessionId] = useState(null);
  const [editingTitle, setEditingTitle] = useState('');

  // FAQ Categories (matching Streamlit app)
  const faqCategories = {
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
  };

  // Filter FAQs based on search
  const getFilteredFAQs = () => {
    if (!searchQuery) return faqCategories;

    const filtered = {};
    Object.entries(faqCategories).forEach(([category, questions]) => {
      const matchedQuestions = questions.filter(q =>
        q.toLowerCase().includes(searchQuery.toLowerCase())
      );
      if (matchedQuestions.length > 0) {
        filtered[category] = matchedQuestions;
      }
    });
    return filtered;
  };

  const handleFAQClick = (question) => {
    if (onFAQClick) {
      onFAQClick(question);
    }
  };

  const toggleTheme = () => {
    setTheme(theme === 'dark' ? 'light' : 'dark');
    document.body.setAttribute('data-theme', theme === 'dark' ? 'light' : 'dark');
  };

  const handleStartEdit = (session) => {
    setEditingSessionId(session.id);
    setEditingTitle(session.title);
  };

  const handleCancelEdit = () => {
    setEditingSessionId(null);
    setEditingTitle('');
  };

  const handleSaveEdit = async (sessionId) => {
    if (editingTitle.trim() && onUpdateTitle) {
      await onUpdateTitle(sessionId, editingTitle.trim());
    }
    setEditingSessionId(null);
    setEditingTitle('');
  };

  const filteredFAQs = getFilteredFAQs();

  return (
    <div className="sidebar">
      {/* Header Section */}
      <div className="sidebar-header">
        <div className="logo">
          <span className="logo-icon">🤖</span>
          <h1 className="logo-text">PoliQ</h1>
        </div>
        <p className="tagline">Your QSS Policy Expert</p>
      </div>

      {/* Theme Toggle & New Chat */}
      <div className="sidebar-controls">
        <button className="theme-toggle-btn" onClick={toggleTheme} title="Toggle theme">
          {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
        </button>
        <button className="new-chat-btn-main" onClick={onNewChat}>
          <Plus size={20} />
          New Chat
        </button>
      </div>

      {/* Recent Chats Section */}
      <div className="sessions-section">
        <h3 className="section-title">Recent Chats</h3>
        <div className="sessions-list">
          {sessions.length === 0 ? (
            <p className="no-sessions">No chats yet. Start a new one!</p>
          ) : (
            sessions.map((session) => (
              <div
                key={session.id}
                className={`session-item ${session.id === currentSessionId ? 'active' : ''}`}
              >
                {editingSessionId === session.id ? (
                  // Edit Mode
                  <div className="session-edit-mode">
                    <input
                      type="text"
                      value={editingTitle}
                      onChange={(e) => setEditingTitle(e.target.value)}
                      onKeyPress={(e) => {
                        if (e.key === 'Enter') handleSaveEdit(session.id);
                        if (e.key === 'Escape') handleCancelEdit();
                      }}
                      autoFocus
                      className="session-edit-input"
                    />
                    <button
                      className="edit-action-btn save-btn"
                      onClick={() => handleSaveEdit(session.id)}
                      title="Save"
                    >
                      <Check size={14} />
                    </button>
                    <button
                      className="edit-action-btn cancel-btn"
                      onClick={handleCancelEdit}
                      title="Cancel"
                    >
                      <X size={14} />
                    </button>
                  </div>
                ) : (
                  // View Mode
                  <>
                    <div className="session-content" onClick={() => onSelectSession(session.id)}>
                      <MessageSquare size={18} />
                      <span className="session-title">{session.title}</span>
                    </div>
                    <div className="session-actions">
                      <button
                        className="edit-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleStartEdit(session);
                        }}
                        title="Edit name"
                      >
                        <Pencil size={14} />
                      </button>
                      <button
                        className="delete-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteSession(session.id);
                        }}
                        title="Delete"
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </>
                )}
              </div>
            ))
          )}
        </div>
      </div>

      <div className="divider"></div>

      {/* FAQ Section */}
      <div className="faq-section">
        <h3 className="section-title">💡 Frequently Asked</h3>

        {/* Search Bar */}
        <div className="search-bar">
          <Search size={16} />
          <input
            type="text"
            placeholder="Search FAQs..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
          />
        </div>

        {/* FAQ Categories */}
        <div className="faq-list">
          {Object.keys(filteredFAQs).length === 0 ? (
            <p className="no-results">No FAQs match your search.</p>
          ) : (
            Object.entries(filteredFAQs).map(([category, questions]) => (
              <div key={category} className="faq-category">
                <button
                  className="category-header"
                  onClick={() => setExpandedCategory(expandedCategory === category ? null : category)}
                >
                  {category}
                  <span className={`arrow ${expandedCategory === category ? 'expanded' : ''}`}>▼</span>
                </button>
                {expandedCategory === category && (
                  <div className="category-questions">
                    {questions.map((question, idx) => (
                      <button
                        key={idx}
                        className="faq-question"
                        onClick={() => handleFAQClick(question)}
                      >
                        {question}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

export default Sidebar;
