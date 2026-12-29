
const API_BASE_URL = 'http://127.0.0.1:8000/api'

async function apiRequest(endpoint) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`)

  if (!response.ok) {
    throw new Error(`API request failed: ${response.status}`)
  }

  return response.json()
}

export const getHealth = () => apiRequest('/health')

export const getHorizons = () => apiRequest('/horizons')

export const getPrediction = (horizon) =>
  apiRequest(`/predict/${horizon}`)

export const getHistory = (limit = 100) =>
  apiRequest(`/history?limit=${limit}`)
