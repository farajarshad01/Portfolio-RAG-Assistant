import { useEffect } from 'react'
import Landing from './components/Landing.jsx'
import Projects from './components/Projects.jsx'
import Skills from './components/Skills.jsx'
import Chat from './components/Chat.jsx'
import Contact from './components/Contact.jsx'
import ProgressDots from './components/ProgressDots.jsx'
import { useTheme } from './theme.js'
import { projects } from './data.js'
import { startSmoothScroll } from './smoothScroll.js'
import { startHaptics } from './haptics.js'

// One dot per section: the page's length at a glance.
const SECTIONS = [
  { id: 'top', label: 'Home' },
  ...projects.map((p) => ({ id: p.id, label: p.name })),
  { id: 'skills', label: 'Skills' },
  { id: 'assistant', label: 'Assistant' },
  { id: 'contact', label: 'Contact' },
]

export default function App() {
  const [theme, toggleTheme] = useTheme()
  useEffect(() => startSmoothScroll(), [])
  useEffect(() => startHaptics(), [])
  return (
    <>
      <ProgressDots sections={SECTIONS} />
      <Landing theme={theme} onToggleTheme={toggleTheme} />
      <Projects />
      <Skills />
      <Chat />
      <Contact />
    </>
  )
}
