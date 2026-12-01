import { useEffect, useRef, useState } from 'react'
import groups from '../skills.json'
import { lockScroll } from '../smoothScroll.js'

// The skills themselves come from knowledge/stack.yaml (scripts/export_skills.py). This file only decides how
// each group looks: its title, colour and one line of description.
const META = {
  'AI and machine learning': { title: 'AI / ML', color: '#3d63dd', blurb: 'Forecasting, LLM apps and retrieval, from features and models to evaluation.' },
  'Backend and data': { title: 'Backend and data', color: '#8fa98a', blurb: 'APIs, databases and data pipelines that keep running on their own.' },
  Frontend: { title: 'Frontend', color: '#1b9ce8', blurb: 'React and Next.js interfaces, motion and responsive layouts.' },
  'Automation and deployment': { title: 'CI/CD', color: '#e8552b', blurb: 'Git workflows, scheduled pipelines, testing and shipping to the web.' },
}
const metaFor = (g) => META[g.group] || { title: g.group, color: '#3d63dd', blurb: '' }

function Dialog({ group, onClose }) {
  const meta = metaFor(group)
  const closeRef = useRef(null)
  useEffect(() => {
    if (closeRef.current) closeRef.current.focus()
  }, [])
  return (
    <div className="dlg-back" onClick={onClose}>
      <div className="dlg" role="dialog" aria-modal="true" aria-label={`${meta.title} skills`} style={{ '--c': meta.color }} data-lenis-prevent onClick={(e) => e.stopPropagation()}>
        <div className="dlg-head">
          <div>
            <b>Skills</b>
            <span>{group.skills.length} used in real projects</span>
          </div>
          <button ref={closeRef} className="dlg-close" onClick={onClose}>Close</button>
        </div>
        <div className="dlg-body">
          <h3>{meta.title}</h3>
          <ul className={group.skills.length > 8 ? 'cols' : undefined}>
            {group.skills.map((s) => (
              <li key={s.name}>{s.name}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  )
}

export default function Skills() {
  const [open, setOpen] = useState(null)
  const opener = useRef(null)

  const close = () => {
    setOpen(null)
    if (opener.current) opener.current.focus()
  }

  useEffect(() => {
    if (open === null) return undefined
    lockScroll(true)
    const onKey = (e) => {
      if (e.key === 'Escape') close()
    }
    window.addEventListener('keydown', onKey)
    return () => {
      lockScroll(false)
      window.removeEventListener('keydown', onKey)
    }
  }, [open])

  return (
    <section id="skills" className="skills">
      <div className="section-head">
        <h2>Skills</h2>
        <p className="sub">Tap a circle to see what is inside.</p>
      </div>
      <div className="skill-path">
        <svg className="path-line" viewBox="0 0 100 400" preserveAspectRatio="none" aria-hidden="true">
          <path d="M72 50 C72 100 28 100 28 150 S72 200 72 250 S28 300 28 350" />
        </svg>
        {groups.map((g, i) => {
          const meta = metaFor(g)
          return (
            <div key={g.group} className={`skill-row ${i % 2 === 0 ? 'right' : 'left'}`} style={{ '--c': meta.color }}>
              <button
                className="skill-orb"
                aria-haspopup="dialog"
                aria-label={`${meta.title}: show ${g.skills.length} skills`}
                onClick={(e) => {
                  opener.current = e.currentTarget
                  setOpen(i)
                }}
              >
                <b>{g.skills.length}</b>
                <span>skills</span>
              </button>
              <div className="skill-text">
                <h3>{meta.title}</h3>
                <p>{meta.blurb}</p>
              </div>
            </div>
          )
        })}
      </div>
      {open !== null && <Dialog group={groups[open]} onClose={close} />}
    </section>
  )
}
