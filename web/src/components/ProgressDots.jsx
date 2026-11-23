import { useEffect, useState } from 'react'
import { scrollToId } from '../smoothScroll.js'

export default function ProgressDots({ sections }) {
  const [active, setActive] = useState(0)

  useEffect(() => {
    const update = () => {
      let current = 0
      sections.forEach((s, i) => {
        const el = document.getElementById(s.id)
        if (el && el.getBoundingClientRect().top <= window.innerHeight * 0.45) current = i
      })
      setActive(current)
    }
    update()
    window.addEventListener('scroll', update, { passive: true })
    window.addEventListener('resize', update)
    return () => {
      window.removeEventListener('scroll', update)
      window.removeEventListener('resize', update)
    }
  }, [sections])

  return (
    <nav className="dots" aria-label="Page progress">
      {sections.map((s, i) => (
        <button
          key={s.id}
          className={'dot' + (i <= active ? ' on' : '')}
          aria-label={s.label}
          aria-current={i === active ? 'true' : undefined}
          onClick={() => scrollToId(s.id)}
        />
      ))}
    </nav>
  )
}
