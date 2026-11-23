import { useEffect } from 'react'
import Landing from './components/Landing.jsx'
import Projects from './components/Projects.jsx'
import ProgressDots from './components/ProgressDots.jsx'
import Orb from './components/Orb.jsx'
import { useTheme } from './theme.js'
import { projects } from './data.js'
import { startSmoothScroll } from './smoothScroll.js'

// One dot per section: the page's length at a glance.
const SECTIONS = [
  { id: 'top', label: 'Home' },
  ...projects.map((p) => ({ id: p.id, label: p.name })),
  { id: 'assistant', label: 'Assistant' },
]

export default function App() {
  const [theme, toggleTheme] = useTheme()
  useEffect(() => startSmoothScroll(), [])
  return (
    <>
      <ProgressDots sections={SECTIONS} />
      <Landing theme={theme} onToggleTheme={toggleTheme} />
      <Projects />
      <section id="assistant" className="assistant">
        <Orb size={210} />
        <h2>Ask the assistant</h2>
        <p>The chat arrives in the next step.</p>
      </section>
    </>
  )
}
