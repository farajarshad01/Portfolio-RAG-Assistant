// Talks to the FastAPI backend. In development Vite proxies /api to it (see vite.config.js).
const BASE = import.meta.env.VITE_API_URL || ''

const failure = (answer) => ({ answer, refused: true, reason: 'error', citations: [] })

export async function askAssistant(question) {
  let res
  try {
    res = await fetch(`${BASE}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    })
  } catch {
    return failure('I could not reach the assistant. Check your connection and try again.')
  }
  try {
    const data = await res.json()
    // answers, refusals, rate limits and daily limits all carry a friendly `answer` text
    if (typeof data.answer === 'string') return data
  } catch {
    /* the body was not JSON */
  }
  return failure(res.status === 422 ? 'Please keep your question short and try again.' : 'Something went wrong. Please try again.')
}
