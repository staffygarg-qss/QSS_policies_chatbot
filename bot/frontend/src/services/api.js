import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const chatAPI = {
  // Create new session
  createSession: async (title = 'New Chat') => {
    const response = await api.post('/sessions', { title });
    return response.data;
  },

  // Get all sessions
  getSessions: async () => {
    const response = await api.get('/sessions');
    return response.data;
  },

  // Get chat history for a session
  getChatHistory: async (sessionId) => {
    const response = await api.get(`/sessions/${sessionId}/messages`);
    return response.data;
  },

  // Send message
  sendMessage: async (sessionId, message) => {
    const response = await api.post('/chat', {
      session_id: sessionId,
      message: message,
    });
    return response.data;
  },

  // Get recommended questions
  getRecommendations: async (sessionId, message) => {
    const response = await api.post('/recommendations', {
      session_id: sessionId,
      message: message,
    });
    return response.data;
  },

  // Delete session
  deleteSession: async (sessionId) => {
    const response = await api.delete(`/sessions/${sessionId}`);
    return response.data;
  },

  // Clear session messages
  clearSession: async (sessionId) => {
    const response = await api.delete(`/sessions/${sessionId}/messages`);
    return response.data;
  },

  // Update session title
  updateSessionTitle: async (sessionId, title) => {
    const response = await api.patch(`/sessions/${sessionId}`, { title });
    return response.data;
  },
};

export default api;
