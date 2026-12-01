import { useEffect, useRef, useState } from 'react'
import Orb from './Orb.jsx'
import { askAssistant } from '../api.js'
import { site } from '../data.js'

const MAX_CHARS = 300 // matches the API's limit
const shorten = (s) => (s.length > 52 ? s.slice(0, 51) + '…' : s)

export default function Chat() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const logRef = useRef(null)

  // keep the newest message in view, scrolling only the chat log (never the page)
  useEffect(() => {
    const log = logRef.current
    if (log && (messages.length > 0 || busy)) log.scrollTo({ top: log.scrollHeight, behavior: 'smooth' })
  }, [messages, busy])

  const send = async (text) => {
    const question = text.trim()
    if (!question || busy) return
    setMessages((m) => [...m, { role: 'user', text: question }])
    setInput('')
    setBusy(true)
    const res = await askAssistant(question)
    setMessages((m) => [...m, { role: 'assistant', text: res.answer, citations: res.citations || [], refused: res.refused }])
    setBusy(false)
  }

  return (
    <section id="assistant" className="assistant">
      <Orb size={170} state={busy ? 'thinking' : 'idle'} />
      <h2>Ask the Assistant</h2>
      <p className="sub">Answers come only from Faraj&apos;s resume, write-ups and code, with sources.</p>
      <div className="chips">
        {site.suggestions.map((q) => (
          <button key={q} className="chip" disabled={busy} onClick={() => send(q)}>{q}</button>
        ))}
      </div>
      <div className="panel">
        <div className="log" ref={logRef} data-lenis-prevent aria-live="polite">
          {messages.length === 0 && <p className="hint">Try one of the questions above, or ask your own.</p>}
          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}${m.refused ? ' refused' : ''}`}>
              <p>{m.text}</p>
              {m.citations && m.citations.length > 0 && (
                <div className="sources">
                  {m.citations.map((c) =>
                    c.url ? (
                      <a key={c.id} className="src" href={c.url} target="_blank" rel="noreferrer">{shorten(c.label)} ↗</a>
                    ) : (
                      <span key={c.id} className="src">{shorten(c.label)}</span>
                    ),
                  )}
                </div>
              )}
            </div>
          ))}
          {busy && (
            <div className="msg assistant">
              <span className="typing" aria-label="Thinking"><i /><i /><i /></span>
            </div>
          )}
        </div>
        <form className="inputbar" onSubmit={(e) => { e.preventDefault(); send(input) }}>
          <input value={input} maxLength={MAX_CHARS} placeholder="Ask about projects, skills or code…" aria-label="Your question" onChange={(e) => setInput(e.target.value)} />
          <button type="submit" disabled={busy || !input.trim()} aria-label="Send">↑</button>
        </form>
      </div>
    </section>
  )
}
