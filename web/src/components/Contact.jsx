import { useState } from 'react'
import { contact, site } from '../data.js'

export default function Contact() {
  const [open, setOpen] = useState(false)
  return (
    <footer id="contact" className="contact">
      <div className="contact-card">
        <p className="eyebrow">Get in touch</p>
        <h2>{contact.heading}</h2>
        <p className="line">{contact.line}</p>
        <ul className="roles">
          {contact.roles.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
        <button className="sayhello" aria-expanded={open} aria-controls="contact-buttons" onClick={() => setOpen((o) => !o)}>
          {contact.cta}
        </button>
        <div id="contact-buttons" className={`contact-links${open ? ' open' : ''}`} aria-hidden={!open}>
          {contact.links.map((l, i) => (
            <a
              key={l.label}
              className="cbtn"
              style={{ '--i': i }}
              href={l.href}
              tabIndex={open ? 0 : -1}
              target={l.href.startsWith('http') ? '_blank' : undefined}
              rel="noreferrer"
            >
              {l.label}
            </a>
          ))}
        </div>
      </div>
      <p className="legal">© {new Date().getFullYear()} {site.name}</p>
    </footer>
  )
}
